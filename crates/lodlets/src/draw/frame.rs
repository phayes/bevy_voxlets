//! Draws every model for one camera and its shadow maps.
use super::{
    bounds::{Bounds, Shape},
    draw::{self, ENTRIES, Lists, Material},
    gpu::{Bindings, Canvas, Targets, binding_limit},
    groups::Groups,
    handoff,
    hidden::Pyramid,
    ids::{Key, ObjectId, ViewId},
    model::{DrawModel, Pipelines},
    plan::{Fades, Movement, Object as MeshObject, Plan},
    report::{Report, Totals},
    scene::Scene,
    shadow::{self, Layer, Shadows},
    streamer::Wants,
    table::{Parts, Tables},
    view::{FrameView, Frustum, Lens, Seen},
    voxels::{self, Eye, Want},
};
use crate::ViewQuality;
use anyhow::{Result, ensure};
use glam::{DMat4, Mat4};
use lodlets_core::rules::HandoffMode;
use std::{
    collections::HashMap,
    ops::Deref,
    sync::Arc,
    time::{Duration, Instant},
};
use wgpu as w;

/// How to draw a camera's models.
#[derive(Clone, Copy, Debug)]
pub struct FrameSettings {
    /// Pass the result of [`ViewQuality::checked`].
    pub quality: ViewQuality,
    /// Added to the mip level of textures.
    pub sharpness: f32,
    /// Skip meshlets hidden behind others. The image stays the same.
    pub skip_hidden: bool,
    /// Draw meshlets, voxels and far meshes in different colours.
    pub paint: bool,
    /// Keep the shadows of models that stay still, instead of drawing them every frame.
    pub store_shadows: bool,
    /// Target bytes for each list of meshlets. Larger scenes are drawn in several rounds.
    pub list_bytes: u64,
}

/// A model and what to draw its meshes with. Objects with the same look are drawn together.
pub struct Look {
    pub model: Arc<DrawModel>,
    /// One material per mesh, or none to use the shader in [`Pipelines`]. That one never moves
    /// anything, so [`Object::reach`] has no effect then.
    pub materials: Vec<Material>,
    /// Change this number whenever the materials could change the model's shadow.
    pub version: u64,
}

/// A model placed in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    pub id: ObjectId,
    /// Index into the list of looks that you pass to [`Renderer::prepare`]. Give a look the same
    /// number in every frame. An object without a look isn't drawn.
    pub look: Option<usize>,
    /// Must be finite and invertible. Leave out objects with a scale of zero.
    pub world: Mat4,
    pub mode: HandoffMode,
    /// Varies the pattern of samples between objects.
    pub seed: u32,
    pub shadows: bool,
    /// Multiplies [`ViewQuality::triangle_error`].
    pub error_scale: f32,
    /// Multiplies [`ViewQuality::voxel_size`].
    pub voxel_scale: f32,
    /// The furthest that your shader moves any vertex with `moved_corner`, in world units. Zero
    /// if it moves none. Nothing moves if it's negative or not finite.
    ///
    /// Larger values draw more meshlets than are in view, so keep it small. Voxels don't move,
    /// so the movement gets weaker and stops before any part of the object turns into them.
    /// Shadows of moving triangles are never stored.
    pub reach: f32,
    /// Multiplies the movement, from 0 to 1. You can change it from frame to frame, for example
    /// when the wind dies down.
    pub strength: f32,
    /// Two unsigned integers for your shaders. For example, store an object ID to identify
    /// what the user clicked. Use `[0, 0]` if unused.
    ///
    /// Triangle shaders read `in.custom` and voxel shaders read `items[in.item].custom`.
    /// You can change both values every frame without baking again.
    ///
    /// Far meshes combine objects and receive `[0, 0]`. Bake colour differences that should
    /// remain visible at any distance. If changing these values affects shadows, also
    /// update [`Look::version`] to refresh cached shadows.
    pub custom: [u32; 2],
}

/// An object that a camera or one of its shadow maps might see.
struct Shown<'a> {
    /// Its slot in the scene and row in the scene's table.
    slot: u32,
    /// Index of its look among those that are ready.
    look: usize,
    /// Replaces [`Object::reach`].
    reach: f32,
    previous: Mat4,
    seen: Seen,
    object: &'a Object,
}

impl Deref for Shown<'_> {
    type Target = Object;

    fn deref(&self) -> &Object {
        self.object
    }
}

/// How much a frame draws.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counts {
    /// Draw calls for the camera and its shadows.
    pub draws: usize,
    /// How many of these draw meshlets with a material.
    pub material_draws: usize,
    pub far_draws: usize,
    /// Rounds of choosing meshlets.
    pub rounds: usize,
    /// Bytes copied to the GPU to prepare the frame.
    pub uploaded: u64,
}

/// Times the steps of [`Renderer::prepare`].
struct Clock {
    last: Instant,
    stages: Vec<(&'static str, Duration)>,
}

impl Clock {
    fn start() -> Self {
        Self {
            last: Instant::now(),
            stages: vec![],
        }
    }

    /// Notes the time since the last step ended.
    fn lap(&mut self, done: &'static str) {
        let now = Instant::now();
        self.stages.push((done, now - self.last));
        self.last = now;
    }
}

/// One camera's buffers and stored shadows, kept from frame to frame.
#[derive(Default)]
struct Uploads {
    meshlets: draw::Uploads,
    voxels: voxels::Uploads,
    shadows: Shadows,
    /// How much of its movement each moving object made in the last frame.
    strengths: HashMap<Key, f32>,
    /// Set when this camera has drawn models since the previous check.
    drawn: bool,
}

/// Everything that stays from frame to frame, for all cameras.
#[derive(Default)]
pub struct Renderer {
    bounds: Bounds,
    tables: Tables,
    /// Far meshes. Update them once per frame before drawing.
    pub groups: Groups,
    /// The voxels that cameras want, for [`Loader::update`](super::Loader::update).
    pub wants: Wants,
    lists: Lists,
    uploads: HashMap<ViewId, Uploads>,
    reports: Vec<Report>,
}

/// A camera's models, uploaded and ready to record.
pub struct Frame {
    camera: ViewId,
    voxels: voxels::Frame,
    meshlets: Option<draw::Frame>,
    /// Optional shadow layer per view, with the camera's empty entry first.
    layers: Vec<Option<Layer>>,
    /// Bindings of the camera's current and last view.
    views: w::BindGroup,
    depth: w::TextureView,
    /// World-to-view and view-to-clip matrices of the camera.
    seen: (DMat4, Mat4),
    /// Whether any meshlets are drawn for the camera.
    has_meshlets: bool,
    /// Voxels that the camera will want soon, until the frame is recorded.
    soon: Vec<Want>,
    counts: Counts,
    stages: Vec<(&'static str, Duration)>,
}

impl Renderer {
    /// Returns what the GPU reported about earlier frames, usually a few frames late. Call this
    /// once per frame. It also updates [`Self::wants`].
    ///
    /// Frees the buffers of cameras for which `exists` is false. Cameras that drew no models
    /// since the last call lose their stored shadows. After 30 such calls, they want no voxels
    /// either.
    pub fn collect(&mut self, exists: impl Fn(ViewId) -> bool) -> Vec<Totals> {
        let mut totals = vec![];
        let wants = &mut self.wants;
        self.reports.retain_mut(|report| match report.take(wants) {
            Ok(None) => true,
            Ok(Some(own)) => {
                totals.push(own);
                false
            }
            // Discard reports that can't be read.
            Err(_) => false,
        });
        totals
            .iter()
            .for_each(|own| self.lists.learn(&own.meshlets));
        self.tables.trim();
        self.uploads.retain(|&view, _| exists(view));
        // A report can arrive after its camera has stopped drawing.
        let uploads = &self.uploads;
        wants.retain(|view| uploads.get(&view).is_some_and(|own| own.drawn));
        for uploads in self.uploads.values_mut() {
            // Only cameras that draw models keep anything from the last frame.
            if !std::mem::take(&mut uploads.drawn) {
                uploads.strengths.clear();
                uploads.shadows = Default::default();
                uploads.meshlets.last = Default::default();
            }
        }
        totals
    }

    /// Bytes allocated for lists of meshlets and voxels to draw.
    pub fn list_bytes(&self) -> u64 {
        let voxels = self.uploads.values().map(|u| u.voxels.list_bytes());
        self.lists.bytes() + voxels.sum::<u64>()
    }

    /// Bytes in stored shadows.
    pub fn shadow_bytes(&self) -> u64 {
        self.uploads.values().map(|u| u.shadows.bytes()).sum()
    }

    /// Bytes used to find hidden meshlets.
    pub fn hidden_bytes(&self) -> u64 {
        let last = self.uploads.values().map(|u| &u.meshlets.last);
        let pyramids = last.filter_map(|last| last.pyramid.as_ref());
        pyramids.map(Pyramid::bytes).sum()
    }

    /// Chooses what to draw and uploads it. Pass the camera first in `views`, then its shadow
    /// maps, and then the result to [`Self::record`]. Prepare each camera at most once per
    /// submission, because its next frame overwrites the same buffers.
    ///
    /// Call [`Scene::advance`] and [`Groups::update`] once per frame before preparing any camera,
    /// and not again before you submit, because all cameras share the same rows for objects and
    /// far meshes. For the same reason, pass the same models in `looks` for all cameras. Objects
    /// whose look is `None` aren't drawn. Use that for looks that aren't ready.
    ///
    /// For each camera and shadow map, the device needs 8 bytes per part of every object in the
    /// scene, all in one binding, to remember voxel sizes.
    ///
    /// The device must be able to bind 208 bytes for every slot of the scene, even for objects
    /// out of view. With wgpu's default limits, that is enough for about 640,000.
    ///
    /// Returns an error if a list is too long for the device. Panics without a camera, or if
    /// an object's look is outside the list. Returns an error too if the scene has changes since
    /// its last frame started.
    pub fn prepare(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        views: &[FrameView],
        settings: &FrameSettings,
        (looks, scene): (Vec<Option<Look>>, &Scene),
        targets: Targets,
    ) -> Result<Frame> {
        ensure!(
            !scene.pending(),
            "call Scene::advance after changing a scene and before drawing it"
        );
        let mut clock = Clock::start();
        let (mut models, mut materials, mut versions) = (vec![], vec![], vec![]);
        // Where each look is in these lists.
        let mut rows = vec![];
        for look in looks {
            rows.push(look.as_ref().map(|_| models.len()));
            let Some(look) = look else { continue };
            models.push(look.model);
            materials.push(look.materials);
            versions.push(look.version);
        }
        let quality = &settings.quality;
        let error = |object: &Object| (object.error_scale * quality.triangle_error).max(0.);
        let voxel_size = |object: &Object| (object.voxel_scale * quality.voxel_size).max(0.);
        // Use the same voxels for the whole frame.
        let fields: Vec<_> = models.iter().map(|model| model.voxels.current()).collect();

        let phase = views[0].pattern.phase();
        let (mut all, mut eyes, mut ids, mut viewports) = (vec![], vec![], vec![], vec![]);
        for view in views {
            let sizes = (quality.shadow_scale, quality.voxel_switch);
            all.push(view.view(quality.shadow_scale));
            eyes.push(Eye::new(view, sizes, pipelines.meshlets.formats.words));
            ids.push(view.id);
            viewports.push(view.camera.viewport);
        }
        if settings.paint {
            eyes[0].paint();
        }

        // From here on, look only at objects that any of the views might see.
        let shapes = rows.iter().map(|&row| {
            let model = &models[row?];
            let spheres = [
                (model.meshes.center, model.meshes.radius),
                (model.coarse.center, model.coarse.radius),
            ];
            Some(Shape { spheres })
        });
        self.bounds.update(scene, shapes.collect());
        let frusta: Vec<_> = all.iter().map(Frustum::new).collect();
        let look = |object: &Object| object.look.and_then(|look| rows[look]);
        let shown = self
            .bounds
            .seen(&frusta)
            .into_iter()
            .filter_map(|(slot, seen)| {
                let own = scene.get(slot)?;
                let look = look(&own.object)?;
                // The built-in shader doesn't move anything.
                let still = materials[look].is_empty();
                Some(Shown {
                    slot,
                    look,
                    reach: if still { 0. } else { own.object.reach },
                    previous: own.previous,
                    seen,
                    object: &own.object,
                })
            });
        let objects: Vec<_> = shown.collect();
        let far = self.groups.rows();
        let parts = rows.iter().map(|&row| {
            let model = &models[row?];
            Some(Parts {
                model: model.id,
                count: model.coarse.parts() as u32,
            })
        });
        let parts: Vec<_> = parts.collect();
        let table = self.tables.update((device, queue), (scene, &parts), &far)?;
        let places = table.homes.stamp();
        let key = |own: &Shown| -> Key { (own.id, models[own.look].id) };
        let (camera, viewport) = (ids[0], viewports[0]);
        let most = settings.list_bytes.min(binding_limit(device));
        let others = self.uploads.iter().filter(|(other, _)| **other != camera);
        let stored = others.map(|(_, uploads)| uploads.shadows.bytes()).sum();
        let uploads = self.uploads.entry(camera).or_default();

        let last = &mut uploads.meshlets.last;
        let checked = settings.skip_hidden.then_some(viewport);
        last.fit(device, &pipelines.meshlets.hidden, checked);
        all[0].last = last.view;
        let seen = (all[0].view_from_world, all[0].clip_from_view);
        clock.lap("prepare: poses");

        // Assign pixels first so parts drawn entirely as voxels can skip meshlet selection.
        let placed = objects.iter().map(|object| handoff::Object {
            handoff: &models[object.look].handoff,
            voxels: &models[object.look].coarse,
            world: object.world,
            mode: object.mode,
        });
        let placed: Vec<_> = placed.collect();
        let mut shares = handoff::shares(&placed, &eyes[0]);
        clock.lap("prepare: shares");

        // Ask for voxels a little early for objects in view that will soon turn into them.
        let lens = Lens::new(&all[0]);
        let near = objects.iter().zip(&placed).filter(|(_, own)| {
            let view_from_object = all[0].view_from_world * own.world.as_dmat4();
            lens.sees_inside(view_from_object, own.voxels.center, own.voxels.radius)
        });
        let soon = near.flat_map(|(object, own)| own.soon(&eyes[0], voxel_size(object)));
        let soon = soon.collect();
        clock.lap("prepare: wanted soon");

        // Objects that had no strength in the last frame start with this one.
        let last_strengths = std::mem::take(&mut uploads.strengths);
        let movements = objects.iter().zip(&placed).map(|(object, own)| {
            if object.reach <= 0. {
                return Movement::default();
            }
            let now = object.strength.clamp(0., 1.) * own.strength(&eyes[0]);
            let key = key(object);
            let last = last_strengths.get(&key).copied().unwrap_or(now);
            uploads.strengths.insert(key, now);
            Movement {
                reach: object.reach,
                strengths: [now, last],
            }
        });
        let movements: Vec<_> = movements.collect();
        clock.lap("prepare: movement");

        // Only switch to a far mesh after voxels have fully replaced the triangles.
        let members = objects
            .iter()
            .map(|own| (key(own), own.mode, &models[own.look]));
        let members: Vec<_> = members.collect();
        let seer = (&all[0], &eyes[0], quality);
        // Members that no view sees must have turned into voxels too.
        let away = |(id, model): Key| {
            let Some(own) = scene.slot(id).and_then(|slot| scene.get(slot)) else {
                return false;
            };
            let Some(look) = look(&own.object).filter(|&look| models[look].id == model) else {
                return false;
            };
            handoff::Object {
                handoff: &models[look].handoff,
                voxels: &models[look].coarse,
                world: own.object.world,
                mode: own.object.mode,
            }
            .far(&eyes[0])
        };
        let choice = self.groups.choose(seer, &members, &shares, away);
        for mesh in &choice.meshes {
            shares.push([mesh.left_out]);
        }
        shares.room = u64::from(places.end) + choice.meshes.len() as u64;
        clock.lap("prepare: far meshes");

        let placed = objects.iter().map(|object| voxels::Object {
            row: object.slot,
            model: object.look,
            voxels: &fields[object.look],
            world: object.world,
            voxel_size: voxel_size(object),
            shadows: object.shadows,
            seen: object.seen,
            since: table.homes.of(object.slot).expect("has a model").since,
        });
        let own_views =
            draw::bind_views(device, &pipelines.meshlets, targets.view, targets.previous);
        let depth = targets.depth.clone();
        let mut voxels = voxels::Frame::new(
            (device, queue),
            &pipelines.voxels,
            &mut uploads.voxels,
            (&all, &eyes, &ids),
            (&table.buffer, places),
            (
                fields.clone(),
                &placed.collect::<Vec<_>>(),
                shares,
                &choice.tags,
            ),
            targets,
        )?;
        clock.lap("prepare: voxels");
        let far_model = models.len();
        let meshes = models.iter().map(|model| &model.meshes);
        let meshes: Vec<_> = meshes.chain(&choice.shared).cloned().collect();
        materials.resize_with(meshes.len(), Vec::new);

        // Fade tiny triangle placements unless the model requests full detail.
        let faders = objects.iter().map(|object| {
            let model = &meshes[object.look];
            let world = object.world.as_dmat4();
            (
                &model.sections[..],
                &model.limits[..],
                world,
                error(object) > 0.,
            )
        });
        let fades = Fades::new(&all[0], quality.fade_out, faders);

        let placed = objects.iter().enumerate().map(|(i, object)| {
            let (shares, first_share) = voxels.shares(i);
            let (gauge, fades) = fades.of(i);
            let model = &meshes[object.look];
            MeshObject {
                row: object.slot,
                model: object.look,
                sections: &model.sections,
                limits: &model.limits,
                center: model.center,
                radius: model.radius,
                world: object.world.as_dmat4(),
                previous: object.previous.as_dmat4(),
                shadows: object.shadows,
                seen: object.seen,
                error: error(object),
                shares,
                first_share,
                fades,
                gauge,
                movement: movements[i],
                seed: object.seed,
                first_group: 0,
                first_vertex: 0,
            }
        });
        let mut placed: Vec<_> = placed.collect();
        clock.lap("prepare: fades");

        // Skip redraws for shadow views with a reusable layer.
        if !settings.store_shadows || voxels.forgot() {
            uploads.shadows = Default::default();
        }
        let layers = if settings.store_shadows {
            let casters = objects.iter().zip(&placed);
            let casters = casters.map(|(object, own)| shadow::Object {
                model: &models[object.look],
                values: shadow::Values {
                    key: key(object),
                    world: object.world,
                    seed: object.seed,
                    error: error(object),
                    voxel_size: voxel_size(object),
                    fade_out: quality.fade_out,
                    look: versions[object.look],
                    voxels: fields[object.look].version(),
                    moves: own.movement.moves(),
                },
                shares: own.shares,
                fades: own.fades,
                shadows: object.shadows,
                seen: object.seen,
            });
            uploads.shadows.update(
                (device, pipelines.meshlets.formats.depth),
                (&all, &eyes, &ids),
                viewports[1..].iter().copied(),
                &casters.collect::<Vec<_>>(),
                stored,
            )
        } else {
            vec![None; all.len()]
        };
        clock.lap("prepare: stored shadows");
        let drawn = |view: usize| !layers[view].as_ref().is_some_and(|l| l.ready);

        // Draw far meshes only for the camera. Their members still cast the shadows.
        for (i, mesh) in (objects.len()..).zip(&choice.meshes) {
            placed.push(mesh.object(table.first_extra, far_model, voxels.shares(i)));
        }

        let most = ENTRIES.map(|bytes| (most / bytes).max(1));
        // Moving objects need new shadows even where the others are stored.
        let views = all.iter().enumerate();
        let mut views: Vec<_> = views.map(|(v, view)| (v, view, !drawn(v))).collect();
        // Process the camera last so its lists survive until the voxel pass.
        views.rotate_left(1);
        let plan = Plan::new(views, &placed, most);
        clock.lap("prepare: plan meshlets");
        let meshlets = draw::Frame::new(
            (device, queue),
            &pipelines.meshlets,
            (&mut uploads.meshlets, &mut self.lists),
            &plan,
            (&meshes, &materials),
            &table.buffer,
            (voxels.state(), settings.sharpness, phase, settings.paint),
        )?;
        clock.lap("prepare: upload meshlets");
        voxels.draw_only(drawn);

        let far = plan.pairs.iter().map(|pair| pair.row);
        let uploaded = meshlets.as_ref().map_or(0, draw::Frame::uploaded);
        let mut counts = Counts {
            draws: (0..all.len()).map(|v| voxels.draws(v)).sum(),
            far_draws: far.filter(|&row| row >= table.first_extra).count(),
            rounds: plan.rounds.len(),
            uploaded: table.uploaded + voxels.uploaded() + uploaded,
            ..Default::default()
        };
        let calls = meshlets.iter().flat_map(draw::Frame::draw_calls);
        for (batch, calls) in plan.batches.iter().zip(calls) {
            let material = materials[batch.model].get(batch.mesh);
            counts.draws += calls;
            counts.material_draws += if material.is_some() { calls } else { 0 };
        }

        Ok(Frame {
            camera,
            has_meshlets: plan.batches.iter().any(|b| b.view == 0),
            voxels,
            meshlets,
            layers,
            views: own_views,
            depth,
            seen,
            soon,
            counts,
            stages: clock.stages,
        })
    }

    /// Records the frame's draws. Then add each of [`Frame::layers`] to its shadow map.
    ///
    /// Set `clip` to stop voxel rays at surfaces that are already drawn, which is faster.
    /// Before this, [`Targets::depth`] must contain the depth of everything your app has
    /// drawn in this frame.
    ///
    /// Panics if [`Bindings::lights`] has fewer entries than there are shadow maps.
    pub fn record(
        &mut self,
        (device, pipelines): (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        frame: &mut Frame,
        (bindings, clip): (Bindings, bool),
        canvas: &impl Canvas,
    ) {
        let uploads = self.uploads.entry(frame.camera).or_default();
        let choosing = (&pipelines.voxels, Some(&pipelines.share));
        frame.voxels.choose(choosing, encoder, &mut uploads.voxels);
        canvas.mark(encoder, "choose voxels");
        for layer in frame.layers.iter().flatten().filter(|l| !l.ready) {
            drop(layer.begin(encoder, w::LoadOp::Clear(0.)));
        }

        // Shadows that may be stored go to their own layer first.
        let Frame {
            voxels,
            meshlets,
            layers,
            ..
        } = &*frame;
        let target = (canvas, &layers[..]);

        // Refresh the depth copy before building the pyramid for this frame and the next.
        let see = |encoder: &mut w::CommandEncoder| {
            if let Some(pyramid) = &uploads.meshlets.last.pyramid {
                let hidden = &pipelines.meshlets.hidden;
                pyramid.update(device, hidden, encoder, &frame.depth);
            }
        };
        let views = draw::Views {
            own: &frame.views,
            bindings,
        };
        if let Some(meshlets) = meshlets {
            meshlets.record(
                (device, &pipelines.meshlets),
                encoder,
                views,
                |e, view, moves| begin(target, e, view, moves),
                |e| {
                    canvas.copy_depth(e);
                    see(e);
                },
            );
            if frame.has_meshlets {
                canvas.copy_depth(encoder);
            }
            canvas.mark(encoder, "choose and draw meshlets");
        }

        // Draw meshlets first so voxel rays can stop at their depth.
        for view in 0..layers.len() {
            if voxels.draws(view) == 0 {
                continue;
            }
            let offsets = match view.checked_sub(1) {
                Some(light) => [bindings.lights[light], 0],
                None => bindings.offsets,
            };
            let mut pass = begin(target, encoder, view, false);
            voxels.draw(&pipelines.voxels, &mut pass, view, offsets, clip);
            drop(pass);
            if view == 0 {
                canvas.copy_depth(encoder);
            }
            let names = ["draw camera voxels", "draw shadow voxels"];
            canvas.mark(encoder, names[usize::from(view > 0)]);
        }

        // Recheck hidden meshlets against this frame's depth after drawing everything else.
        let skips = meshlets.as_ref().filter(|m| m.skips());
        if let Some(meshlets) = skips {
            see(encoder);
            let own = (device, &pipelines.meshlets);
            meshlets.record_hidden(own, encoder, views, |e, view, moves| {
                begin(target, e, view, moves)
            });
            canvas.copy_depth(encoder);
            canvas.mark(encoder, "draw meshlets that were hidden");
        }
        // Without fresh depth the previous view is no longer valid for visibility checks.
        uploads.meshlets.last.view = skips.map(|_| frame.seen);

        uploads.shadows.stored();
        uploads.drawn = true;
        let own = (frame.camera, std::mem::take(&mut frame.soon));
        let (voxels, meshlets) = (&frame.voxels, frame.meshlets.as_ref());
        let report = Report::record(device, encoder, own, meshlets, voxels);
        self.reports.extend(report);
    }
}

/// Starts a pass for a view's stored shadows if it has any, or else on the canvas. Shadows of
/// things that move always go on the canvas.
fn begin<'e>(
    (canvas, layers): (&impl Canvas, &[Option<Layer>]),
    encoder: &'e mut w::CommandEncoder,
    view: usize,
    moves: bool,
) -> w::RenderPass<'e> {
    let Some(layer) = layers[view].as_ref().filter(|_| !moves) else {
        return canvas.begin(encoder, view);
    };
    let mut pass = layer.begin(encoder, w::LoadOp::Load);
    let [width, height] = layer.size.as_vec2().to_array();
    pass.set_viewport(0., 0., width, height, 0., 1.);
    pass
}

impl Frame {
    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// The CPU time that [`Renderer::prepare`] took for each of its steps, in order.
    pub fn stages(&self) -> &[(&'static str, Duration)] {
        &self.stages
    }

    /// Shadows kept apart from their shadow map. Combine their depths after
    /// [`Renderer::record`]. The index counts shadow maps only, so 0 is the first one after
    /// the camera.
    pub fn layers(&self) -> impl Iterator<Item = (usize, &Layer)> {
        let layers = self.layers[1..].iter().enumerate();
        layers.filter_map(|(i, layer)| Some((i, layer.as_ref()?)))
    }
}

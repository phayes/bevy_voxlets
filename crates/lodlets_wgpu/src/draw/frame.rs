//! Draws every model for one camera and its shadow maps.
use super::{
    bounds::Shape,
    covers,
    draw::{self, ENTRIES, Lists, Material},
    gpu::{Bindings, Canvas, Growing, Targets, binding_limit},
    groups::{Away, Groups, Subject},
    handoff::{self, Fill, FillLimits},
    hidden::Pyramid,
    ids::{Key, ViewId},
    model::{DrawModel, Pipelines},
    plan::{Fader, Fades, Many, Movement, Object as MeshObject, Plan, Subset},
    report::{Report, Totals},
    scene::{Entry, Scene},
    shadow::{self, Layer, Shadows},
    streamer::Wants,
    table::{Parts, Tables},
    tiles::Tile,
    view::{FrameView, Frustum, Lens, Seen, ViewUniform},
    voxels::{self, Eye, Want},
    walk::{self, Scale, Views},
};
use crate::ViewQuality;
use anyhow::{Result, ensure};
use glam::{DMat4, Mat4};
use lodlets::rules::ALL;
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
    /// Reuse shadows of stationary models to save drawing time. When the camera moves,
    /// shadows may briefly lag behind models that fade or switch to voxels (3D pixels).
    pub store_shadows: bool,
    /// Let the GPU list distant objects, which saves a lot of CPU time in large scenes. The image
    /// stays the same, apart from tiny rounding errors.
    pub crowds: bool,
    /// Maximum number of passes to draw voxels in the camera's view. Start with 4. Values above 8
    /// have no further effect. The image stays the same apart from tiny rounding errors.
    ///
    /// Enable `clip` in [`Renderer::record`] to use multiple passes. Drawing nearby voxels first
    /// lets later passes skip voxels hidden behind them. More passes can speed up dense crowds but
    /// slow down other scenes, especially on Apple GPUs. Try 1 there.
    ///
    /// Set this to 1 to draw voxels from near to far in one pass. Set it to 0 to draw them in no
    /// particular order, including in shadow maps.
    pub voxel_passes: usize,
    /// Target bytes for each list of meshlets. Larger scenes are drawn in several rounds.
    pub list_bytes: u64,
}

/// A model and what to draw its meshes with. Objects with the same look are drawn together.
pub struct Look {
    pub model: Arc<DrawModel>,
    /// One material per mesh, or none to use the shader in [`Pipelines`]. Supply a positive
    /// [`Object::reach`] for a shader that moves vertices.
    pub materials: Vec<Material>,
    /// Change this number whenever the materials could change the model's shadow.
    pub version: u64,
}

pub use lodlets::scene::Object;

/// An object that a camera or one of its shadow maps might see.
struct Shown<'a> {
    /// Its slot in the scene and row in the scene's table.
    slot: u32,
    /// Index of its look among those that are ready.
    look: usize,
    /// Replaces [`Object::reach`].
    reach: f32,
    entry: &'a Entry,
    seen: Seen,
    object: &'a Object,
    /// How these shadow maps draw the object. Views that use different voxels can have separate
    /// entries for the same object.
    fill: Fill,
}

impl Deref for Shown<'_> {
    type Target = Object;

    fn deref(&self) -> &Object {
        self.object
    }
}

/// Objects in one tile that the listed views can draw together using the same settings.
struct Crowd<'a> {
    /// The number of its tile.
    number: u32,
    tile: &'a Tile,
    /// Index of their look among those that are ready.
    look: usize,
    many: Many,
    /// The share of each part.
    shares: Vec<u32>,
    movement: Movement,
    seen: Seen,
    /// Whether the camera remembers the voxel sizes from the last frame.
    known: bool,
    /// True if only the earlier camera lets us draw these objects as a group.
    earlier: bool,
    /// How these shadow maps draw the group. See [`Shown::fill`].
    fill: Fill,
    /// One of the objects. The others have the same settings.
    object: &'a Object,
}

/// Drawing settings shared by all objects in a [`Crowd`].
struct Alike {
    look: usize,
    shares: Vec<u32>,
    movement: Movement,
    known: bool,
    earlier: bool,
    fill: Fill,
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
    /// Objects that the CPU handled one by one, and groups of objects that it left to the GPU.
    /// An object or group counts twice if shadow maps need a separate entry to draw it differently.
    pub objects: usize,
    pub crowds: usize,
    /// Passes that draw the camera's voxels. It's always one if [`Renderer::record`] doesn't stop
    /// rays at other surfaces.
    pub passes: usize,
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
    /// GPU buffer with the cameras used to draw shadow layers, including widened views.
    views: Growing,
    /// The camera in the last frame, which decides how much things moved then.
    last_eye: Option<Eye>,
    /// Set when this camera has drawn models since the previous check.
    drawn: bool,
}

/// Everything that stays from frame to frame, for all cameras.
#[derive(Default)]
pub struct Renderer {
    tables: Tables,
    /// Far meshes. Update them once per frame before drawing.
    pub groups: Groups,
    /// The voxels that cameras want, for [`Loader::update`](super::Loader::update).
    pub wants: Wants,
    lists: Lists,
    uploads: HashMap<ViewId, Uploads>,
    reports: Vec<Report>,
}

/// Points where the application may record commands in a prepared frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// Decisions and voxel lists are ready. Attachments are unchanged.
    Selected,
    /// Initial meshlet draws are complete. Opaque draws here participate in
    /// voxel depth clipping and in the final visibility retest.
    Meshlets,
    /// The refreshed depth snapshot is ready, before any camera voxel pass.
    DepthReady,
    /// The voxel passes have finished. Previously hidden meshlets may be drawn next.
    Voxels,
    /// Visibility retests and feedback copies are recorded. Merge stored layers now.
    Complete,
}

type StageCallback<'a> = &'a mut (dyn FnMut(Stage, &mut w::CommandEncoder) + 'a);

/// A camera's models, uploaded and ready to record.
pub struct Frame {
    camera: ViewId,
    shares: handoff::Shares,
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
                uploads.last_eye = None;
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
    /// This immediately submits GPU copies for newly loaded models and finer voxels. You still
    /// submit the frame's draw commands.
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
        let fill_limits = |object: &Object| FillLimits {
            switching: (object.voxel_scale * quality.shadow_switch).max(0.),
            voxel_size: voxel_size(object),
        };
        // Use the same voxels for the whole frame.
        let fields: Vec<_> = models.iter().map(|model| model.voxels.current()).collect();

        let phase = views[0].pattern.phase();
        let ids: Vec<_> = views.iter().map(|view| view.id).collect();
        let (camera, viewport) = (ids[0], views[0].camera.viewport);
        let others = self.uploads.iter().filter(|(other, _)| **other != camera);
        let stored = others.map(|(_, uploads)| uploads.shadows.bytes()).sum();
        let uploads = self.uploads.entry(camera).or_default();

        // Choose the coverage of stored layers before testing which objects they can see.
        let maps = settings.store_shadows.then(|| {
            let widest = device.limits().max_texture_dimension_2d;
            uploads.shadows.place(views, widest, stored)
        });
        let drawn_views: Vec<_> = match &maps {
            Some(maps) => maps.iter().map(|own| own.view).collect(),
            None => views.to_vec(),
        };
        let [coarser_triangles, coarser_voxels] = quality.shadow_scales();
        let app_views = views.iter().map(|view| view.view(coarser_triangles));
        let app_views: Vec<_> = app_views.collect();
        let (mut all, mut eyes) = (vec![], vec![]);
        for view in &drawn_views {
            let sizes = (coarser_voxels, quality.voxel_switch);
            all.push(view.view(coarser_triangles));
            eyes.push(Eye::new(view, sizes, pipelines.meshlets.formats.words));
        }
        if settings.paint {
            eyes[0].paint();
        }

        let shapes = rows.iter().map(|&row| {
            let model = &models[row?];
            let spheres = [
                (model.meshes.center, model.meshes.radius),
                (model.coarse.center, model.coarse.radius),
            ];
            Some(Shape { spheres })
        });
        let shapes: Vec<_> = shapes.collect();
        let far = self.groups.rows();
        let parts = rows.iter().map(|&row| {
            let model = &models[row?];
            Some(Parts {
                model: model.id,
                count: model.coarse.parts() as u32,
            })
        });
        let parts: Vec<_> = parts.collect();
        let own = (scene, &parts[..], &shapes[..]);
        let table = self.tables.update((device, queue), own, &far)?;
        let places = table.homes.stamp();
        let key = |own: &Shown| -> Key { (own.id, models[own.look].id) };
        let most = settings.list_bytes.min(binding_limit(device));

        let last = &mut uploads.meshlets.last;
        let checked = settings.skip_hidden.then_some(viewport);
        last.fit(device, &pipelines.meshlets.hidden, checked);
        all[0].last = last.view;
        let camera_view = (all[0].view_from_world, all[0].clip_from_view);
        let last_eye = uploads.last_eye.replace(eyes[0]);
        clock.lap("prepare: poses");

        // Start with the largest tiles each view might see. If their objects can't be drawn
        // together, try smaller tiles and finally individual objects.
        let frusta: Vec<_> = all.iter().map(Frustum::new).collect();
        let scales = eyes.iter().map(|eye| {
            let (clip_from_world, _, origin) = eye.place();
            Scale::new(clip_from_world, origin)
        });
        let scales: Vec<_> = scales.collect();
        let look = |object: &Object| object.look.and_then(|look| rows[look]);
        // An application can move vertices in either its default or per-mesh shader.
        let reach = |object: &Object| object.reach;
        let known_models = rows.iter().map(|&row| Some(models[row?].id)).collect();
        self.groups.cover((scene, table.tiles), known_models);
        // What the objects of a tile have in common, and one of them.
        let whole = |tile: &Tile| {
            let object = &scene.get(*tile.slots.first()?)?.object;
            let look = look(object)?;
            let stretches = tile.common.stretches?;
            let own = handoff::Tile {
                handoff: &models[look].handoff,
                mode: object.mode,
                sphere: tile.common.sphere,
                stretch: [stretches.least, stretches.most],
            };
            Some((own, object, look))
        };
        let groups = &self.groups;
        // Keep tile choices stable for stored shadows as the camera moves a little.
        let hold = settings.store_shadows.then(|| {
            let hold = uploads.shadows.hold((&all[0], &eyes[0]), &ids);
            hold.filter(|(eye, _)| eye.place() != eyes[0].place())
        });
        let hold = hold.flatten();
        // Find maps whose pixels are large enough to use voxels up close. Skip the last bit of
        // `Seen` because several maps can share it.
        let last = if quality.switches() { 62 } else { 0 };
        let coarse = |views: Seen, fills: &dyn Fn(&Eye) -> bool| {
            let own = |v: usize| (1..=last).contains(&v) && views.by(v) && fills(&eyes[v]);
            Seen::which(eyes.len(), own)
        };
        // Find which views can draw the entire tile as one group.
        let alike = |number: u32, tile: &Tile, views: Seen| {
            if !settings.crowds {
                return None;
            }
            let (rules, object, look) = whole(tile)?;
            let common = &tile.common;
            let known = common
                .since
                .map(|since| uploads.voxels.knows(places, since));
            if known[0] != known[1] {
                return None;
            }

            // Use the current camera for moving objects so their shadows follow them.
            let reach = reach(object);
            let fills = |map: &Eye| rules.fills(map, fill_limits(object));
            let views_that = |expected: Option<Fill>| match object.shadows {
                true => coarse(views, &|map| fills(map) == expected),
                false => Seen::NONE,
            };
            let still = || reach <= 0. || rules.alike(&eyes[0]).is_some_and(|own| own.1 <= 0.);
            for fill in [Fill::Shared, Fill::Own] {
                let filled = views_that(Some(fill));
                if filled.is_empty() || !still() {
                    continue;
                }
                // Share one entry below if all views can use the same voxel shares.
                let full = models[look].handoff.full(fill);
                let same = |eye: &Eye| rules.alike(eye).is_some_and(|own| own.0 == full);
                let others = !groups.splits(number)
                    && same(&eyes[0])
                    && hold.as_ref().is_none_or(|(eye, _)| same(eye));
                if !others {
                    let own = Alike {
                        look,
                        shares: full.to_vec(),
                        movement: Movement::default(),
                        known: known[0],
                        earlier: false,
                        fill,
                    };
                    return Some((filled, own));
                }
            }
            // Retry smaller tiles for maps where object sizes vary too much.
            let views = views.without(views_that(None));
            if views.is_empty() {
                return None;
            }
            // Split the crowd if a far mesh would replace only some members.
            if groups.splits(number) {
                return None;
            }
            let strengths = common.strengths;
            let movement = |now: f32| {
                if reach <= 0. {
                    return Some(Movement::default());
                }
                if common.moved {
                    return None;
                }
                let strengths = strengths?.map(|strength| strength.clamp(0., 1.));
                let last = match &last_eye {
                    Some(eye) => rules.alike(eye)?.1 * strengths[1],
                    None => now * strengths[0],
                };
                Some(Movement {
                    reach,
                    strengths: [now * strengths[0], last],
                })
            };
            let now = rules.alike(&eyes[0]);
            let now = now.and_then(|(shares, now)| Some((shares, movement(now)?)));
            let own = |earlier, (shares, movement)| Alike {
                look,
                shares,
                movement,
                known: known[0],
                earlier,
                fill: Fill::Never,
            };

            // A far mesh needs each object's current mix of triangles and voxels.
            let hold = hold.as_ref().filter(|_| !groups.touches(number));
            let hold = hold.map(|(eye, stored)| (eye, views.and(*stored)));
            let Some((eye, stored)) = hold.filter(|(_, stored)| !stored.is_empty()) else {
                return Some((views, own(false, now?)));
            };
            let then = rules.alike(eye);
            if reach > 0. && then.as_ref().is_some_and(|then| then.1 > 0.) {
                return Some((views, own(false, now?)));
            }
            match (now, then) {
                (Some(now), Some(then)) if now.0 == then.0 => Some((views, own(false, now))),
                (Some(now), _) => {
                    let views = views.without(stored);
                    (!views.is_empty()).then(|| (views, own(false, now)))
                }
                (None, Some((shares, _))) => {
                    let still = Movement {
                        reach,
                        strengths: [0.; 2],
                    };
                    Some((stored, own(true, (shares, still))))
                }
                (None, None) => None,
            }
        };
        let views = Views {
            frusta: &frusta,
            scales: &scales,
        };
        let found = walk::find(table.tiles, views, alike);
        let crowds = found.crowds.into_iter().map(|(number, seen, own)| {
            let tile = table.tiles.get(number).expect("just found");
            let stretches = tile.common.stretches.expect("checked above");
            let object = scene.get(tile.slots[0]).expect("tiles have objects");
            let Alike {
                look,
                shares,
                movement,
                known,
                earlier,
                fill,
            } = own;
            Crowd {
                number,
                tile,
                look,
                many: Many {
                    crowd: tile.crowd(),
                    stretch: [stretches.least, stretches.most],
                    uneven: stretches.uneven,
                },
                shares,
                movement,
                seen,
                known,
                earlier,
                fill,
                object: &object.object,
            }
        });
        let crowds: Vec<_> = crowds.collect();
        let part_rules = |object: &Shown| handoff::Object {
            handoff: &models[object.look].handoff,
            voxels: models[object.look].coarse.as_ref(),
            world: object.world,
            mode: object.mode,
            fill: object.fill,
        };
        let mut objects = vec![];
        for (number, views) in found.others {
            let tile = table.tiles.get(number).expect("just found");
            for &slot in &tile.slots {
                // Skip views that already draw this object as part of a crowd.
                let seen = table.bounds.seen(&frusta, slot).and(views);
                let Some(own) = scene.get(slot).filter(|_| !seen.is_empty()) else {
                    continue;
                };
                let Some(look) = look(&own.object) else {
                    continue;
                };
                let shown = Shown {
                    slot,
                    look,
                    reach: reach(&own.object),
                    entry: own,
                    seen,
                    object: &own.object,
                    fill: Fill::Never,
                };

                // Only still objects can use separate voxels for coarse shadow maps. Moving objects
                // must follow the camera.
                let rules = part_rules(&shown);
                let still = || shown.reach <= 0. || rules.strength(&eyes[0]) <= 0.;
                let limits = fill_limits(&own.object);
                let fills = [Fill::Shared, Fill::Own].map(|fill| {
                    let filled = match own.object.shadows {
                        true => coarse(seen, &|map| rules.fills(map, limits) == fill),
                        false => Seen::NONE,
                    };
                    let differs = || rules.decide(&eyes[0]) != rules.handoff.full(fill);
                    match !filled.is_empty() && still() && differs() {
                        true => (fill, filled),
                        false => (fill, Seen::NONE),
                    }
                });
                let others = fills.iter().fold(seen, |rest, own| rest.without(own.1));
                if !others.is_empty() {
                    objects.push(Shown {
                        seen: others,
                        ..shown
                    });
                }
                for (fill, seen) in fills.into_iter().filter(|own| !own.1.is_empty()) {
                    objects.push(Shown {
                        reach: 0.,
                        seen,
                        fill,
                        ..shown
                    });
                }
            }
        }
        clock.lap("prepare: tiles");

        // Assign pixels first so parts drawn entirely as voxels can skip meshlet selection.
        let placed: Vec<_> = objects.iter().map(part_rules).collect();
        let mut shares = handoff::shares(&placed, &eyes[0]);
        // Crowds follow the objects in every list.
        for crowd in &crowds {
            shares.push(crowd.shares.iter().copied());
        }
        clock.lap("prepare: shares");

        // Ask for voxels a little early for objects in view that will soon turn into them.
        let lens = Lens::new(&all[0]);
        let near = objects.iter().zip(&placed).filter(|(object, own)| {
            if object.fill != Fill::Never {
                return false;
            }
            let view_from_object = all[0].view_from_world * own.world.as_dmat4();
            lens.sees_inside(
                view_from_object,
                models[object.look].coarse.center,
                models[object.look].coarse.radius,
            )
        });
        let soon = near.flat_map(|(object, own)| own.soon(&eyes[0], voxel_size(object)));
        let mut soon: Vec<_> = soon.collect();
        let follows = |own: &&Crowd| own.seen.by(0) && own.fill == Fill::Never;
        for crowd in crowds.iter().filter(follows) {
            if let Some((tile, object, look)) = whole(crowd.tile) {
                soon.extend(tile.soon(&eyes[0], models[look].coarse.as_ref(), voxel_size(object)));
            }
        }
        clock.lap("prepare: wanted soon");

        // New objects and cameras start with the current strength.
        let movements = objects.iter().zip(&placed).map(|(object, own)| {
            if object.reach <= 0. {
                return Movement::default();
            }
            let now = object.strength.clamp(0., 1.) * own.strength(&eyes[0]);
            let last_eye = last_eye.filter(|_| object.entry.born != scene.frame());
            let last = last_eye.map_or(now, |eye| {
                let own = handoff::Object {
                    world: object.entry.previous,
                    mode: object.entry.last_mode,
                    ..*own
                };
                object.entry.last_strength.clamp(0., 1.) * own.strength(&eye)
            });
            Movement {
                reach: object.reach,
                strengths: [now, last],
            }
        });
        let movements: Vec<_> = movements.collect();
        clock.lap("prepare: movement");

        // Only switch to a far mesh after voxels have fully replaced the triangles.
        let members = objects.iter().map(|own| {
            let subject = (own.fill == Fill::Never).then(|| Subject::Object(key(own)));
            (subject, own.mode, &models[own.look])
        });
        let tiles = crowds.iter().map(|own| {
            let subject = (own.fill == Fill::Never).then_some(Subject::Tile(own.number));
            (subject, own.object.mode, &models[own.look])
        });
        let members: Vec<_> = members.chain(tiles).collect();
        let seer = (&all[0], &eyes[0], quality);
        // Whether an object draws every part that can be in far meshes as voxels.
        let far = |(id, model): Key| {
            let Some(own) = scene.slot(id).and_then(|slot| scene.get(slot)) else {
                return false;
            };
            let Some(look) = look(&own.object).filter(|&look| models[look].id == model) else {
                return false;
            };
            handoff::Object {
                handoff: &models[look].handoff,
                voxels: models[look].coarse.as_ref(),
                world: own.object.world,
                mode: own.object.mode,
                fill: Fill::Never,
            }
            .far(&eyes[0])
        };
        // Members that no view sees must have turned into voxels too. Tiles that aren't crowds can
        // be in view, so don't answer for their objects unless no view sees the tile.
        let away = |subject: Subject| {
            let number = match subject {
                Subject::Object(key) if far(key) => return Away::Voxels,
                Subject::Object(_) => return Away::Other,
                Subject::Tile(number) => number,
            };
            let Some(tile) = table.tiles.get(number) else {
                return Away::Other;
            };
            let Some(look) = scene.get(tile.slots[0]).and_then(|own| look(&own.object)) else {
                return Away::Other;
            };
            let model = &models[look];
            let certain = whole(tile).is_some_and(|(own, object, _)| {
                let mut parts = model.far_parts(object.mode);
                let hidden = Seen::new(&frusta, tile.common.sphere).is_empty();
                let shares = own.alike(&eyes[0]).filter(|_| hidden);
                shares.is_some_and(|(shares, _)| parts.all(|part| shares[part.number] == ALL))
            });
            if certain {
                return Away::Voxels;
            }
            Away::Members(covers::keys(scene, &tile.slots, model.id).collect())
        };
        let choice = self.groups.choose(seer, &members, &shares, away);
        for mesh in &choice.meshes {
            shares.push([mesh.left_out]);
        }
        // Reserve separate sample shares for each way the same object can appear, on its own, in a
        // crowd or as voxels in a coarse shadow map.
        let filled = objects.iter().filter(|own| own.fill != Fill::Never);
        let filled = filled.map(|own| models[own.look].handoff.full(own.fill).len());
        let crowded = crowds.iter().map(|own| own.shares.len());
        let more: usize = crowded.chain(filled).sum();
        shares.room = u64::from(places.end) + (more + choice.meshes.len()) as u64;
        clock.lap("prepare: far meshes");

        let placed = objects
            .iter()
            .zip(&placed)
            .map(|(object, own)| voxels::Object {
                row: object.slot,
                crowd: None,
                model: object.look,
                voxels: &fields[object.look],
                world: object.world,
                voxel_size: voxel_size(object),
                shadows: object.shadows,
                seen: object.seen,
                known: {
                    let place = table.homes.of(object.slot).expect("has a model");
                    uploads.voxels.knows(places, place.since)
                },
                pieces: {
                    let (loaded, seen) = (&fields[object.look], object.seen.by(0));
                    own.pieces(&eyes[0], loaded.as_ref(), voxel_size(object), seen)
                },
            });
        let more = crowds.iter().map(|own| voxels::Object {
            row: 0,
            crowd: Some(voxels::Many {
                crowd: own.many.crowd,
                sphere: own.tile.common.sphere,
                stretch: own.many.stretch[1],
            }),
            model: own.look,
            voxels: &fields[own.look],
            world: Mat4::IDENTITY,
            voxel_size: voxel_size(own.object),
            shadows: own.object.shadows,
            seen: own.seen,
            known: own.known,
            pieces: match whole(own.tile).filter(|_| own.fill == Fill::Never) {
                Some((tile, object, look)) => {
                    let (loaded, seen) = (&fields[look], own.seen.by(0));
                    tile.pieces(&eyes[0], loaded.as_ref(), voxel_size(object), seen)
                }
                None => voxels::Pieces::Skip,
            },
        });
        let placed: Vec<_> = placed.chain(more).collect();
        let pieces: Vec<_> = placed.iter().map(|own| own.pieces).collect();
        let own_views =
            draw::bind_views(device, &pipelines.meshlets, targets.view, targets.previous);
        let depth = targets.depth.clone();
        // Trace voxel rays with the same widened views used to draw triangles.
        let widened = |own: &shadow::Placed| own.shift.is_some();
        let wide_views = if maps.iter().flatten().any(widened) {
            let rows = drawn_views.iter().map(|own| ViewUniform::new(&own.camera));
            let rows: Vec<_> = rows.collect();
            let rows: &[u8] = bytemuck::cast_slice(&rows);
            let usage = w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST;
            let buffer = uploads.views.fit(device, rows.len() as u64, usage)?;
            queue.write_buffer(&buffer, 0, rows);
            Some(buffer)
        } else {
            None
        };
        let mut voxels = voxels::Frame::new(
            (device, queue),
            &pipelines.voxels,
            &mut uploads.voxels,
            (&all, &eyes, &ids),
            (&table.buffer, Some(&table.members), places),
            (fields.clone(), &placed, &shares, &choice.tags),
            (targets, wide_views.as_ref(), settings.voxel_passes),
        )?;
        let base = voxels.share_base();
        let ownership = |object| (shares.of(object), base + shares.start(object));
        clock.lap("prepare: voxels");
        let far_model = models.len();
        let meshes = models.iter().map(|model| &model.meshes);
        let meshes: Vec<_> = meshes.chain(&choice.shared).cloned().collect();
        materials.resize_with(meshes.len(), Vec::new);

        // Fade tiny triangle placements unless the model requests full detail.
        let faders = objects.iter().map(|object| {
            let model = &meshes[object.look];
            Fader {
                sections: &model.sections,
                limits: &model.limits,
                world: object.world.as_dmat4(),
                fading: error(object) > 0.,
                many: None,
            }
        });
        let more = crowds.iter().map(|own| {
            let model = &meshes[own.look];
            let sphere = own.tile.common.sphere;
            Fader {
                sections: &model.sections,
                limits: &model.limits,
                world: DMat4::IDENTITY,
                fading: error(own.object) > 0.,
                many: Some((own.many, sphere.truncate(), sphere.w)),
            }
        });
        let fades = Fades::new(&all[0], quality.fade_out, faders.chain(more));

        let placed = objects.iter().enumerate().map(|(i, object)| {
            let (shares, first_share) = ownership(i);
            let (gauge, fades) = fades.of(i);
            let model = &meshes[object.look];
            MeshObject {
                row: object.slot,
                many: None,
                model: object.look,
                sections: &model.sections,
                limits: &model.limits,
                center: model.center,
                radius: model.radius,
                world: object.world.as_dmat4(),
                previous: object.entry.previous.as_dmat4(),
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
        let more = (objects.len()..).zip(&crowds).map(|(i, own)| {
            let (shares, first_share) = ownership(i);
            let (gauge, fades) = fades.of(i);
            let model = &meshes[own.look];
            MeshObject {
                row: 0,
                many: Some(own.many),
                model: own.look,
                sections: &model.sections,
                limits: &model.limits,
                center: own.tile.common.sphere.truncate(),
                radius: own.tile.common.sphere.w,
                world: DMat4::IDENTITY,
                previous: DMat4::IDENTITY,
                shadows: own.object.shadows,
                seen: own.seen,
                error: error(own.object),
                shares,
                first_share,
                fades,
                gauge,
                movement: own.movement,
                seed: 0,
                first_group: 0,
                first_vertex: 0,
            }
        });
        let mut placed: Vec<_> = placed.chain(more).collect();
        clock.lap("prepare: fades");

        // Skip redraws for shadow views with a reusable layer.
        if !settings.store_shadows || voxels.forgot() {
            uploads.shadows.clear();
        }
        let layers = if let Some(maps) = &maps {
            // Identify maps that could show a scene change so their redraws won't wait.
            let looks = rows.iter().map(|&row| {
                let row = row?;
                Some((models[row].id, versions[row]))
            });
            let stamp = shadow::Stamp {
                scene: scene.id(),
                frame: scene.frame(),
                looks: looks.collect(),
                quality: *quality,
            };
            let see = |object: &Object, world| table.bounds.seen_at(&frusta, object, world);
            let touched = if uploads.shadows.follows(stamp) {
                scene.touched(see)
            } else {
                Seen::ALL
            };

            let one = |own: &Shown| shadow::Who::One {
                key: key(own),
                born: own.entry.born,
                seed: own.seed,
            };
            let ones = objects.iter();
            let ones = ones.map(|own| {
                let shape = own.object.look.and_then(|look| shapes[look]);
                (one(own), own.object, own.world, shape, false)
            });
            let many = crowds.iter().map(|own| {
                let sphere = own.tile.common.sphere;
                let sphere = (sphere.truncate(), sphere.w);
                let who = shadow::Who::Tile {
                    scene: scene.id(),
                    version: own.tile.version,
                };
                let shape = Shape {
                    spheres: [sphere; 2],
                };
                (who, own.object, Mat4::IDENTITY, Some(shape), own.earlier)
            });

            // Find maps that can reuse this shadow when finer voxels load.
            let unfinished = fields.iter().map(|own| own.unfinished().collect());
            let unfinished: Vec<Vec<_>> = unfinished.collect();
            let sums = models.iter().map(|own| own.handoff.sums().collect());
            let sums: Vec<Vec<_>> = sums.collect();
            let tiles = crowds.iter().map(|own| whole(own.tile));
            let tiles: Vec<_> = tiles.collect();
            let scale = |i: usize, map: &Eye| match i.checked_sub(objects.len()) {
                Some(i) => tiles[i].as_ref()?.0.scale(map),
                None => part_rules(&objects[i]).scale(map),
            };
            let settled = |i: usize, own: &MeshObject, voxel_size: f32| {
                // New voxels could replace the individual pieces with a merged part.
                if pieces[i] == voxels::Pieces::Draw {
                    return Seen::NONE;
                }
                let rules = &models[own.model].handoff;
                let width = rules.unfinished(&unfinished[own.model], own.shares);
                if width == 0. {
                    return Seen::ALL;
                }
                // Match `levels.wesl`, which keeps voxels up to 10% wider than requested.
                let small = |scale: f32| width * scale <= 0.89 * voxel_size;
                Seen::which(eyes.len().min(63), |v| {
                    scale(i, &eyes[v]).is_some_and(small)
                })
            };

            let casters = ones.chain(many).zip(&placed).enumerate();
            let casters = casters.map(|(i, ((who, object, world, shape, earlier), own))| {
                let values = shadow::Values {
                    who,
                    world,
                    mode: object.mode,
                    error: error(object),
                    voxel_size: voxel_size(object),
                    fade_out: quality.fade_out,
                    look: versions[own.model],
                    voxels: shadow::Loading::Version(fields[own.model].version()),
                    moves: own.movement.moves(),
                };
                shadow::Object {
                    spheres: shape.expect("has a model").spheres,
                    values,
                    shares: own.shares,
                    sums: &sums[own.model],
                    fades: own.fades,
                    earlier,
                    shadows: object.shadows,
                    seen: own.seen,
                    settled: settled(i, own, values.voxel_size),
                }
            });
            uploads.shadows.update(
                (device, pipelines.meshlets.formats.depth),
                (&all, &eyes, &ids),
                maps,
                (&casters.collect::<Vec<_>>(), touched),
                stored,
            )
        } else {
            vec![None; all.len()]
        };
        clock.lap("prepare: stored shadows");
        let drawn = |view: usize| !layers[view].as_ref().is_some_and(|l| l.ready);

        // Draw far meshes only for the camera. Their members still cast the shadows.
        for (i, mesh) in (objects.len() + crowds.len()..).zip(&choice.meshes) {
            placed.push(mesh.object(table.first_extra, far_model, ownership(i)));
        }

        let most = ENTRIES.map(|bytes| (most / bytes).max(1));
        // Draw moving triangles directly into the current shadow map every frame.
        // Use the app's camera for that map, even if the stored layer covers a larger area.
        let mut plan_views = vec![];
        for v in 1..all.len() {
            match &layers[v] {
                None => plan_views.push((v, &all[v], Subset::All)),
                Some(layer) => {
                    if !layer.ready {
                        plan_views.push((v, &all[v], Subset::Still));
                    }
                    plan_views.push((v, &app_views[v], Subset::Moving));
                }
            }
        }
        // Process the camera last so its lists survive until the voxel pass.
        plan_views.push((0, &all[0], Subset::All));
        let plan = Plan::new(plan_views, &placed, most);
        clock.lap("prepare: plan meshlets");
        let meshlets = draw::Frame::new(
            (device, queue),
            &pipelines.meshlets,
            (&mut uploads.meshlets, &mut self.lists),
            &plan,
            (&meshes, &materials),
            (&table.buffer, Some(&table.members)),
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
            uploaded: table.uploaded + table.listed + voxels.uploaded() + uploaded,
            objects: objects.len(),
            crowds: crowds.len(),
            passes: voxels.passes(0, true),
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
            shares,
            has_meshlets: plan.batches.iter().any(|b| b.view == 0),
            voxels,
            meshlets,
            layers,
            views: own_views,
            depth,
            seen: camera_view,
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
        self.record_inner(
            (device, pipelines),
            encoder,
            frame,
            (bindings, clip),
            canvas,
            None,
        );
    }

    /// Like [`Self::record`], with a callback after each stage, even if it had no work.
    /// Only [`Stage::Meshlets`] permits changing the camera depth before the frame ends.
    /// The renderer refreshes the depth copy after that callback. All work must go into
    /// this encoder. Submit it before preparing another frame for the same camera.
    #[allow(clippy::too_many_arguments)]
    pub fn record_staged(
        &mut self,
        (device, pipelines): (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        frame: &mut Frame,
        (bindings, clip): (Bindings, bool),
        canvas: &impl Canvas,
        mut after: impl FnMut(Stage, &mut w::CommandEncoder),
    ) {
        self.record_inner(
            (device, pipelines),
            encoder,
            frame,
            (bindings, clip),
            canvas,
            Some(&mut after),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_inner(
        &mut self,
        (device, pipelines): (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        frame: &mut Frame,
        (bindings, clip): (Bindings, bool),
        canvas: &impl Canvas,
        mut after: Option<StageCallback<'_>>,
    ) {
        let uploads = self.uploads.entry(frame.camera).or_default();
        let choosing = (&pipelines.voxels, &pipelines.share);
        frame.voxels.choose(choosing, encoder, &mut uploads.voxels);
        canvas.mark(encoder, "choose voxels");
        if let Some(f) = &mut after {
            f(Stage::Selected, encoder);
        }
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
            canvas.mark(encoder, "choose and draw meshlets");
        }

        if let Some(f) = &mut after {
            f(Stage::Meshlets, encoder);
        }
        if frame.has_meshlets || after.is_some() {
            canvas.copy_depth(encoder);
        }

        if let Some(f) = &mut after {
            f(Stage::DepthReady, encoder);
        }
        // Draw meshlets first so voxel rays can stop at their depth.
        for view in 0..layers.len() {
            if voxels.draws(view) == 0 {
                continue;
            }
            let wide = layers[view].as_ref().is_some_and(Layer::is_wide);
            let offsets = match view.checked_sub(1) {
                Some(_) if wide => None,
                Some(light) => Some([bindings.lights[light], 0]),
                None => Some(bindings.offsets),
            };
            for number in 0..voxels.passes(view, clip) {
                let mut pass = begin(target, encoder, view, false);
                voxels.draw(&pipelines.voxels, &mut pass, (view, number), offsets, clip);
                drop(pass);
                if view == 0 {
                    canvas.copy_depth(encoder);
                }
            }
            let names = ["draw camera voxels", "draw shadow voxels"];
            canvas.mark(encoder, names[usize::from(view > 0)]);
        }

        if let Some(f) = &mut after {
            f(Stage::Voxels, encoder);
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
        if let Some(f) = after {
            f(Stage::Complete, encoder);
        }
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
    layer.begin(encoder, w::LoadOp::Load)
}

impl Frame {
    /// The CPU decision for each rendered object or crowd in draw order. A value of
    /// `UNDECIDED` is resolved on the GPU once, before drawing any representation.
    pub fn shares(&self) -> &handoff::Shares {
        &self.shares
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// The CPU time that [`Renderer::prepare`] took for each of its steps, in order.
    pub fn stages(&self) -> &[(&'static str, Duration)] {
        &self.stages
    }

    /// Returns each stored layer with its shadow map index. Index 0 is the first shadow map
    /// after the main camera. After [`Renderer::record`], merge each layer into its map.
    ///
    /// A layer can cover more than the map. Use [`Layer::shift`] to find the stored texel and
    /// convert its depth to the map's range, as in this WGSL fragment.
    ///
    /// ```wgsl
    /// let stored = textureLoad(layer, vec2i(pixel.xy) + shift.texels, 0);
    /// // Leave existing shadows untouched where the layer is empty.
    /// if stored == 0. { discard; }
    /// return clamp(stored * shift.scale + shift.add, 0., 1.);
    /// ```
    pub fn layers(&self) -> impl Iterator<Item = (usize, &Layer)> {
        let layers = self.layers[1..].iter().enumerate();
        layers.filter_map(|(i, layer)| Some((i, layer.as_ref()?)))
    }
}

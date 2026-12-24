//! Draws every model for one camera and its shadow maps.
use super::{
    draw::{self, ENTRIES, Lists, Material, Pose},
    gpu::binding_limit,
    groups::Groups,
    handoff,
    hidden::Pyramid,
    ids::{Key, ObjectId, ViewId},
    model::{DrawModel, Pipelines},
    plan::{Batch, Fade, Gauge, Object as MeshObject, Plan},
    report::{Report, Totals},
    shadow::{self, Layer, Shadows},
    view::{Lens, View},
    voxels::{self, Eye, Targets},
};
use crate::ViewQuality;
use anyhow::Result;
use glam::{DMat4, Mat4, UVec4};
use lodlets_core::rules::VoxletHandoffMode;
use std::{collections::HashMap, sync::Arc};
use wgpu as w;

/// A camera or one of its shadow maps.
pub struct FrameView {
    pub view: View,
    pub eye: Eye,
    pub id: ViewId,
    /// Left, top, width and height in pixels.
    pub viewport: UVec4,
}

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
    /// One material per mesh, or none to use the shader in [`Pipelines`].
    pub materials: Vec<Material>,
    /// Change this number whenever the materials could change the model's shadow.
    pub version: u64,
}

/// A model placed in the world.
pub struct Object {
    pub id: ObjectId,
    /// Index into the list of looks.
    pub look: usize,
    /// Must be finite and invertible. Leave out objects with a scale of zero.
    pub world: Mat4,
    /// Where the object was in the last frame.
    pub previous: Mat4,
    pub mode: VoxletHandoffMode,
    /// Varies the pattern of samples between objects.
    pub seed: u32,
    pub shadows: bool,
    /// Multiplies [`ViewQuality::triangle_error`].
    pub error_scale: f32,
    /// Multiplies [`ViewQuality::voxel_size`].
    pub voxel_scale: f32,
}

/// What a [`Renderer`] draws to.
pub trait Canvas {
    /// Starts a pass that keeps what is already there. Set the pass's viewport to the view's
    /// [`FrameView::viewport`]. View 0 is the camera, followed by its shadow maps. Can be
    /// called several times for each view.
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, view: usize) -> w::RenderPass<'e>;

    /// Copies the camera's depth to [`Targets::depth`].
    fn copy_depth(&self, encoder: &mut w::CommandEncoder);
}

/// Bindings that change with the view.
#[derive(Clone, Copy)]
pub struct Bindings<'a> {
    /// Offsets of the camera's current and last view in the buffers of [`Targets`].
    pub offsets: [u32; 2],
    /// Offset of each shadow view, in the order of the views given to [`Renderer::prepare`].
    pub lights: &'a [u32],
    /// Bevy's prepass bindings for the camera and for shadow maps, used by materials.
    pub bevy: [&'a w::BindGroup; 2],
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
}

/// One camera's buffers and stored shadows, kept from frame to frame.
#[derive(Default)]
struct Uploads {
    meshlets: draw::Uploads,
    voxels: voxels::Uploads,
    shadows: Shadows,
    /// Set when this camera has drawn models since the previous check.
    drawn: bool,
}

/// Everything that stays from frame to frame, for all cameras.
#[derive(Default)]
pub struct Renderer {
    /// Far meshes. Update them once per frame before drawing.
    pub groups: Groups,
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
    counts: Counts,
}

impl Renderer {
    /// Returns what the GPU reported about earlier frames, usually a few frames late. Call this
    /// once per frame before [`Self::prepare`].
    ///
    /// Frees the buffers of cameras for which `exists` is false, and the stored shadows of
    /// cameras that drew no models since the last call.
    pub fn collect(&mut self, exists: impl Fn(ViewId) -> bool) -> Vec<Totals> {
        let mut totals = vec![];
        self.reports.retain_mut(|report| match report.take() {
            Ok(None) => true,
            Ok(Some(own)) => {
                totals.push(own);
                false
            }
            // Discard reports that can't be read.
            Err(_) => false,
        });
        self.uploads.retain(|&view, _| exists(view));
        for uploads in self.uploads.values_mut() {
            // Only cameras that draw models keep stored shadows and depth.
            if !std::mem::take(&mut uploads.drawn) {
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
    /// Returns an error if a list is too long for the device. Panics without a camera, or if
    /// an object's look doesn't exist.
    pub fn prepare(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        views: Vec<FrameView>,
        settings: &FrameSettings,
        (looks, objects): (Vec<Look>, &[Object]),
        targets: Targets,
    ) -> Result<Frame> {
        let quality = &settings.quality;
        let error = |object: &Object| (object.error_scale * quality.triangle_error).max(0.);
        let voxel_size = |object: &Object| (object.voxel_scale * quality.voxel_size).max(0.);
        let mut poses: Vec<_> = objects
            .iter()
            .map(|object| Pose {
                world: object.world,
                previous: object.previous,
            })
            .collect();
        let (mut models, mut materials, mut versions) = (vec![], vec![], vec![]);
        for look in looks {
            models.push(look.model);
            materials.push(look.materials);
            versions.push(look.version);
        }
        let key = |object: &Object| -> Key { (object.id, models[object.look].id) };

        let (mut all, mut eyes, mut ids, mut viewports) = (vec![], vec![], vec![], vec![]);
        for view in views {
            all.push(view.view);
            eyes.push(view.eye);
            ids.push(view.id);
            viewports.push(view.viewport);
        }
        if settings.paint {
            eyes[0].paint();
        }
        let (camera, viewport) = (ids[0], viewports[0]);
        let most = settings.list_bytes.min(binding_limit(device));
        let others = self.uploads.iter().filter(|(other, _)| **other != camera);
        let stored = others.map(|(_, uploads)| uploads.shadows.bytes()).sum();
        let uploads = self.uploads.entry(camera).or_default();

        // Reuse previous depth only if the camera still uses the same viewport.
        let last = &mut uploads.meshlets.last;
        let skip = settings.skip_hidden && viewport.z > 0 && viewport.w > 0;
        if last.pyramid.as_ref().map(Pyramid::viewport) != skip.then_some(viewport) {
            *last = Default::default();
            let hidden = &pipelines.meshlets.hidden;
            last.pyramid = skip.then(|| Pyramid::new(device, hidden, viewport));
        }
        all[0].last = last.view;
        let seen = (all[0].view_from_world, all[0].clip_from_view);

        // Assign pixels first so parts drawn entirely as voxels can skip meshlet selection.
        let placed = objects.iter().map(|object| handoff::Object {
            handoff: &models[object.look].handoff,
            voxels: &models[object.look].voxels,
            world: object.world,
            mode: object.mode,
        });
        let mut shares = handoff::shares(&placed.collect::<Vec<_>>(), &eyes[0]);

        // Only switch to a far mesh after voxels have fully replaced the triangles.
        let members = objects
            .iter()
            .map(|object| (key(object), object.mode, &models[object.look]));
        let members: Vec<_> = members.collect();
        let seer = (&all[0], &eyes[0], quality);
        let choice = self.groups.choose(seer, &members, &shares);
        for mesh in &choice.meshes {
            shares.push([mesh.left_out]);
        }

        let placed = objects.iter().map(|object| voxels::Object {
            model: object.look,
            voxels: &models[object.look].voxels,
            world: object.world,
            previous: object.previous,
            seed: object.seed,
            voxel_size: voxel_size(object),
            shadows: object.shadows,
            key: key(object),
        });
        let own_views =
            draw::bind_views(device, &pipelines.meshlets, targets.view, targets.previous);
        let depth = targets.depth.clone();
        let mut voxels = voxels::Frame::new(
            (device, queue),
            &pipelines.voxels,
            &mut uploads.voxels,
            (&all, &eyes, &ids),
            (&placed.collect::<Vec<_>>(), shares, &choice.tags),
            models.iter().map(|model| model.voxels.clone()).collect(),
            targets,
        )?;
        let far_model = models.len();
        let meshes = models.iter().map(|model| &model.meshes);
        let meshes: Vec<_> = meshes.chain(&choice.shared).cloned().collect();
        materials.resize_with(meshes.len(), Vec::new);

        // Fade tiny triangle placements unless the model requests full detail.
        let lens = Lens::new(&all[0]);
        let mut fades = vec![];
        let gauges = objects.iter().map(|object| {
            let (model, world) = (&meshes[object.look], object.world.as_dmat4());
            let start = fades.len();
            let gauge = Gauge::new(&all[0], &lens, world, quality.fade_out);
            if error(object) > 0. {
                let camera = (&all[0], &lens);
                gauge.fades(camera, world, &model.sections, &model.limits, &mut fades);
            } else {
                let chunks = model.sections.iter().map(|s| s.chunks.len()).sum::<usize>();
                fades.resize(start + chunks, Fade::None);
            }
            (gauge, start..fades.len())
        });
        let gauges: Vec<_> = gauges.collect();

        let placed = objects.iter().enumerate().map(|(i, object)| {
            let (shares, first_share) = voxels.shares(i);
            let (gauge, own_fades) = gauges[i].clone();
            let model = &meshes[object.look];
            MeshObject {
                model: object.look,
                sections: &model.sections,
                limits: &model.limits,
                center: model.center,
                radius: model.radius,
                world: object.world.as_dmat4(),
                previous: object.previous.as_dmat4(),
                shadows: object.shadows,
                error: error(object),
                shares,
                first_share,
                fades: &fades[own_fades],
                gauge,
                seed: object.seed,
                first_group: 0,
                first_vertex: 0,
            }
        });
        let mut placed: Vec<_> = placed.collect();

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
                },
                shares: own.shares,
                fades: own.fades,
                shadows: object.shadows,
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
        let drawn = |view: usize| !layers[view].as_ref().is_some_and(|l| l.ready);

        // Draw far meshes only for the camera. Their members still cast the shadows.
        let first_far = objects.len();
        for (i, mesh) in (first_far..).zip(&choice.meshes) {
            placed.push(mesh.object(far_model, voxels.shares(i)));
            let (world, previous) = (mesh.world, mesh.world);
            poses.push(Pose { world, previous });
        }

        let most = ENTRIES.map(|bytes| (most / bytes).max(1));
        let mut views: Vec<_> = all.iter().enumerate().filter(|(v, _)| drawn(*v)).collect();
        // Process the camera last so its lists survive until the voxel pass.
        views.rotate_left(1);
        let plan = Plan::new(views, &placed, most);
        let meshlets = draw::Frame::new(
            (device, queue),
            &pipelines.meshlets,
            (&mut uploads.meshlets, &mut self.lists),
            &plan,
            (&meshes, &materials),
            &poses,
            (
                voxels.state(),
                settings.sharpness,
                eyes[0].phase(),
                settings.paint,
            ),
        )?;
        voxels.draw_only(drawn);

        // The camera's batches are drawn twice when some of their meshlets may be hidden.
        let late = meshlets.as_ref().is_some_and(draw::Frame::skips);
        let calls = |batch: &Batch| if late && batch.view == 0 { 2 } else { 1 };
        let far = plan.pairs.iter().map(|pair| pair.object as usize);
        let mut counts = Counts {
            draws: (0..all.len()).map(|v| voxels.draws(v)).sum(),
            far_draws: far.filter(|&o| o >= first_far).count(),
            rounds: plan.rounds.len(),
            ..Default::default()
        };
        for batch in &plan.batches {
            // Materials without shadows draw nothing in shadow maps.
            let material = materials[batch.model].get(batch.mesh);
            let calls = match material {
                Some(material) if material.pass(batch.view).is_none() => 0,
                _ => calls(batch),
            };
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
            counts,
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
            offsets: bindings.offsets,
            bevy: bindings.bevy,
            lights: bindings.lights,
        };
        if let Some(meshlets) = meshlets {
            meshlets.record(
                (device, &pipelines.meshlets),
                encoder,
                views,
                |e, view| begin(target, e, view),
                |e| {
                    canvas.copy_depth(e);
                    see(e);
                },
            );
            if frame.has_meshlets {
                canvas.copy_depth(encoder);
            }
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
            let mut pass = begin(target, encoder, view);
            voxels.draw(&pipelines.voxels, &mut pass, view, offsets, clip);
            drop(pass);
            if view == 0 {
                canvas.copy_depth(encoder);
            }
        }

        // Recheck hidden meshlets against this frame's depth after drawing everything else.
        let skips = meshlets.as_ref().filter(|m| m.skips());
        if let Some(meshlets) = skips {
            see(encoder);
            let own = (device, &pipelines.meshlets);
            meshlets.record_hidden(own, encoder, views, |e, view| begin(target, e, view));
            canvas.copy_depth(encoder);
        }
        // Without fresh depth the previous view is no longer valid for visibility checks.
        uploads.meshlets.last.view = skips.map(|_| frame.seen);

        uploads.shadows.stored();
        uploads.drawn = true;
        let report = Report::record(device, encoder, meshlets.as_ref(), voxels);
        self.reports.extend(report);
    }
}

/// Starts a pass for a view's stored shadows if it has any, or else on the canvas.
fn begin<'e>(
    (canvas, layers): (&impl Canvas, &[Option<Layer>]),
    encoder: &'e mut w::CommandEncoder,
    view: usize,
) -> w::RenderPass<'e> {
    let Some(layer) = &layers[view] else {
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

    /// Shadows kept apart from their shadow map. Combine their depths after
    /// [`Renderer::record`]. The index counts shadow maps only, so 0 is the first one after
    /// the camera.
    pub fn layers(&self) -> impl Iterator<Item = (usize, &Layer)> {
        let layers = self.layers[1..].iter().enumerate();
        layers.filter_map(|(i, layer)| Some((i, layer.as_ref()?)))
    }
}

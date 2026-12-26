//! Draws meshlets for one camera and its shadow maps.
use crate::{
    draw::{self, ENTRIES, Lists, Material, Pipelines, Totals, Uploads, Views},
    meshes::Meshes,
    plan::{self, Fades, Movement, Plan, Subset},
};
use anyhow::Result;
use glam::{DMat4, Mat4};
use lodlets_core::view::Seen;
pub use lodlets_core::{
    gpu::{Bindings, Canvas, Formats, Resources, Targets},
    ids::ViewId,
    view::{Camera, FrameView, Pattern, PreviousUniform, ViewUniform},
};
use lodlets_core::{
    gpu::{Growing, Row},
    readback::Readback,
};
use std::sync::Arc;
use wgpu as w;

/// How to draw a camera's meshlets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Allowed distance in pixels between simplified triangles and the original surface.
    /// Zero keeps every triangle and turns off [`Self::fade_out`]. The default is 1.
    pub error: f32,
    /// Multiplies `error` in shadow maps. Must be positive. The default is 1.
    pub shadow_scale: f32,
    /// Multiplies [`PartSource::fade_out`](crate::meshes::PartSource::fade_out). Must be
    /// positive. The default is 1.
    pub fade_out: f32,
    /// Added to the mip level of textures. The default is 0.
    pub sharpness: f32,
    /// Skip meshlets hidden behind others. The image stays the same. This saves time when
    /// large objects hide many others, and costs a little otherwise. Off by default.
    pub skip_hidden: bool,
    /// Tint meshlets orange. Off by default.
    pub paint: bool,
    /// Target bytes for each list of meshlets. Larger scenes are drawn in several rounds. The
    /// default is 64 MiB.
    pub list_bytes: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            error: 1.,
            shadow_scale: 1.,
            fade_out: 1.,
            sharpness: 0.,
            skip_hidden: false,
            paint: false,
            list_bytes: 64 << 20,
        }
    }
}

/// Meshes and what to draw them with. Objects with the same look are drawn together.
pub struct Look {
    pub meshes: Arc<Meshes>,
    /// One material per mesh, or none to use the shader in [`Pipelines`].
    pub materials: Vec<Material>,
}

/// Something placed in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    /// Index into the list of looks.
    pub look: usize,
    /// Must be finite and invertible. Leave out objects with a scale of zero.
    pub world: Mat4,
    /// Where the object was in the last frame.
    pub previous: Mat4,
    /// Varies the pattern of fading pixels between objects.
    pub seed: u32,
    pub shadows: bool,
    /// The furthest that your shader moves any vertex with `moved_corner`, in world units. Zero
    /// if it moves none. Nothing moves if it's negative or not finite. Larger values draw more meshlets than are in view, so keep it small.
    pub reach: f32,
    /// Two unsigned integers for your shaders, such as an object ID and a table index.
    /// Read `in.custom` in the fragment shader or the `custom` field returned by `rest` in
    /// the vertex shader. Use `[0, 0]` if unused.
    pub custom: [u32; 2],
}

/// One camera's buffers, kept from frame to frame. Use a renderer for each camera.
#[derive(Default)]
pub struct Renderer {
    uploads: Uploads,
    lists: Lists,
    /// All zero, because meshlets give no pixels to anything else.
    shares: Growing,
    rows: Growing,
    reports: Vec<(Readback, Vec<bool>)>,
}

/// One frame, uploaded and ready to record.
pub struct Frame {
    meshlets: Option<draw::Frame>,
    views: w::BindGroup,
    depth: w::TextureView,
    /// World-to-view and view-to-clip matrices of the camera.
    seen: (DMat4, Mat4),
}

impl Renderer {
    /// Chooses what to draw and uploads it. Pass the camera first in `views`, then its shadow
    /// maps, and then the result to [`Self::record`]. Prepare one frame per submission, because
    /// the next one overwrites the same buffers.
    ///
    /// Returns an error if a list is too long for the device. Panics without a camera, or if
    /// an object's look doesn't exist.
    pub fn prepare(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        views: &[FrameView],
        settings: &Settings,
        (looks, objects): (Vec<Look>, &[Object]),
        targets: Targets,
    ) -> Result<Frame> {
        let (meshes, materials): (Vec<_>, Vec<_>) = looks
            .into_iter()
            .map(|look| (look.meshes, look.materials))
            .unzip();
        let camera = &views[0];
        let mut all: Vec<_> = views
            .iter()
            .map(|v| v.view(settings.shadow_scale))
            .collect();

        let last = &mut self.uploads.last;
        let checked = settings.skip_hidden.then_some(camera.camera.viewport);
        last.fit(device, &pipelines.hidden, checked);
        all[0].last = last.view;

        // Meshlets own every pixel, so each part gives up nothing.
        let parts = meshes.iter().flat_map(|m| m.sections.iter());
        let parts = parts.map(|s| s.part + 1).max().unwrap_or(1);
        let shares = vec![0; parts];
        let bytes = 4 * parts as u64;
        let zeros = self.shares.fit(device, bytes, w::BufferUsages::empty())?;

        let faders = objects.iter().map(|object| {
            let own = &meshes[object.look];
            plan::Fader {
                sections: &own.sections,
                limits: &own.limits,
                world: object.world.as_dmat4(),
                fading: settings.error > 0.,
                many: None,
            }
        });
        let fades = Fades::new(&all[0], settings.fade_out, faders);
        let placed = objects.iter().enumerate().map(|(i, object)| {
            let own = &meshes[object.look];
            let (gauge, fades) = fades.of(i);
            plan::Object {
                row: i as u32,
                many: None,
                model: object.look,
                sections: &own.sections,
                limits: &own.limits,
                center: own.center,
                radius: own.radius,
                world: object.world.as_dmat4(),
                previous: object.previous.as_dmat4(),
                shadows: object.shadows,
                seen: Seen::ALL,
                error: settings.error.max(0.),
                shares: &shares,
                first_share: 0,
                fades,
                gauge,
                movement: Movement::new(object.reach),
                seed: object.seed,
                first_group: 0,
                first_vertex: 0,
            }
        });
        let placed: Vec<_> = placed.collect();

        // Shadow maps come first, as the plan requires.
        let order = all.iter().enumerate();
        let mut order: Vec<_> = order.map(|(v, view)| (v, view, Subset::All)).collect();
        order.rotate_left(1);
        let most = settings
            .list_bytes
            .min(lodlets_core::gpu::binding_limit(device));
        let plan = Plan::new(order, &placed, ENTRIES.map(|bytes| (most / bytes).max(1)));
        let own = objects.iter();
        let own = own.map(|o| Row::new(o.world, o.previous, o.custom, o.seed));
        let own: Vec<_> = own.collect();
        let own: &[u8] = bytemuck::cast_slice(&own);
        let usage = w::BufferUsages::COPY_DST;
        let rows = self.rows.fit(device, own.len() as u64, usage)?;
        queue.write_buffer(&rows, 0, own);
        let phase = camera.pattern.phase();
        let meshlets = draw::Frame::new(
            (device, queue),
            pipelines,
            (&mut self.uploads, &mut self.lists),
            &plan,
            (&meshes, &materials),
            (&rows, None),
            (&zeros, settings.sharpness, phase, settings.paint),
        )?;
        Ok(Frame {
            meshlets,
            views: draw::bind_views(device, pipelines, targets.view, targets.previous),
            depth: targets.depth.clone(),
            seen: (all[0].view_from_world, all[0].clip_from_view),
        })
    }

    /// Records the frame's draws. Pass the pipelines given to [`Self::prepare`]. Draw your own
    /// objects first, because they can hide meshlets too.
    ///
    /// Panics if [`Bindings::lights`] has fewer entries than there are shadow maps.
    pub fn record(
        &mut self,
        (device, pipelines): (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        frame: &Frame,
        bindings: Bindings,
        canvas: &impl Canvas,
    ) {
        // An empty frame leaves no depth to compare the next one with.
        self.uploads.last.view = None;
        let Some(meshlets) = &frame.meshlets else {
            return;
        };
        let pyramid = &self.uploads.last.pyramid;
        let see = |encoder: &mut w::CommandEncoder| {
            canvas.copy_depth(encoder);
            if let Some(pyramid) = pyramid {
                pyramid.update(device, &pipelines.hidden, encoder, &frame.depth);
            }
        };
        let views = Views {
            own: &frame.views,
            bindings,
        };
        let own = (device, pipelines);
        meshlets.record(own, encoder, views, |e, view, _| canvas.begin(e, view), see);

        // Check hidden meshlets again against what this frame has drawn.
        if meshlets.skips() {
            see(encoder);
            meshlets.record_hidden(own, encoder, views, |e, view, _| canvas.begin(e, view));
            self.uploads.last.view = Some(frame.seen);
        }

        let (counts, bytes) = meshlets.counts();
        let read = Readback::record_with(device, encoder, bytes, |encoder, staging| {
            encoder.copy_buffer_to_buffer(counts, 0, staging, 0, bytes);
        });
        self.reports.push((read, meshlets.shadows()));
    }

    /// Returns how much earlier frames drew, usually a few frames late. Call this once per
    /// frame. The device must be polled in between, which presenting a frame does.
    pub fn collect(&mut self) -> Vec<Totals> {
        let mut totals = vec![];
        self.reports
            .retain_mut(|(read, shadows)| match read.take::<u32>() {
                Ok(None) => true,
                Ok(Some(words)) => {
                    totals.push(Totals::read(&words, shadows).0);
                    false
                }
                // Discard reports that can't be read.
                Err(_) => false,
            });
        totals.iter().for_each(|own| self.lists.learn(own));
        totals
    }
}

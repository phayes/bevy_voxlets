//! Draws voxels for one camera and its shadow maps.
use crate::{
    draw::{self, Eye, ModelVoxels, NONE, Pipelines, Shares, Tally, Uploads},
    places::{Place, Places},
    streamer::Wants,
};
use anyhow::Result;
use glam::Mat4;
pub use lodlets_core::{
    gpu::{Bindings, Canvas, Formats, Resources, Targets},
    ids::{ObjectId, ViewId},
    view::{Camera, FrameView, Pattern, PreviousUniform, ViewUniform},
};
use lodlets_core::{
    gpu::{Growing, Row},
    ids::Key,
    readback::Readback,
    rules::ALL,
    view::Seen,
};
use std::{collections::HashMap, sync::Arc};
use wgpu as w;

/// How to draw a camera's voxels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Allowed width of a voxel in pixels. Voxels get larger than this only close up, when a
    /// model has none that are small enough. The default is 1.
    pub voxel_size: f32,
    /// Multiplies `voxel_size` in shadow maps. Must be positive. The default is 1.
    pub shadow_scale: f32,
    /// Tint voxels. Off by default.
    pub paint: bool,
    /// Maximum number of passes to draw voxels in the camera's view. The default is 4. Values above
    /// 8 have no further effect. The image stays the same apart from tiny rounding errors.
    ///
    /// Enable `clip` in [`Renderer::record`] to use multiple passes. Drawing nearby voxels first
    /// lets later passes skip voxels hidden behind them. More passes can speed up dense crowds but
    /// slow down other scenes, especially on Apple GPUs. Try 1 there.
    ///
    /// Set this to 1 to draw voxels from near to far in one pass. Set it to 0 to draw them in no
    /// particular order, including in shadow maps.
    pub passes: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            voxel_size: 1.,
            shadow_scale: 1.,
            paint: false,
            passes: 4,
        }
    }
}

/// Something placed in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Object {
    /// Keep this the same from frame to frame. Pick a new number when the object changes to
    /// another model.
    pub id: ObjectId,
    /// Index into the list of models.
    pub model: usize,
    /// Must be finite and invertible. Leave out objects with a scale of zero.
    pub world: Mat4,
    /// Where the object was in the last frame.
    pub previous: Mat4,
    /// Varies the pattern of soft edges between objects.
    pub seed: u32,
    pub shadows: bool,
    /// Two unsigned integers for your shaders, such as an object ID and a table index.
    /// Read them as `items[in.item].custom` in voxel shaders. Use `[0, 0]` if unused.
    pub custom: [u32; 2],
}

/// One camera's buffers, kept from frame to frame. Use a renderer for each camera.
#[derive(Default)]
pub struct Renderer {
    uploads: Uploads,
    rows: Growing,
    places: Places,
    /// The places of the last frame's objects.
    owners: HashMap<Key, Place>,
    reports: Vec<(Readback, Tally, ViewId)>,
}

/// One frame, uploaded and ready to record.
pub struct Frame {
    voxels: draw::Frame,
    camera: ViewId,
    views: usize,
}

impl Frame {
    /// Returns the number of passes [`Renderer::record`] will use to draw the camera's voxels. Pass
    /// the same `clip` value you use when recording. With `clip` off, this always returns 1.
    pub fn passes(&self, clip: bool) -> usize {
        self.voxels.passes(0, clip)
    }
}

impl Renderer {
    /// Uploads what a frame needs. Pass the camera first in `views`, then its shadow maps, and
    /// then the result to [`Self::record`]. Prepare one frame per submission, because the next
    /// one overwrites the same buffers.
    ///
    /// Returns an error if a list is too long for the device. Panics without a camera, or if
    /// an object's model doesn't exist.
    pub fn prepare(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        views: &[FrameView],
        settings: &Settings,
        (models, objects): (&[Arc<ModelVoxels>], &[Object]),
        targets: Targets,
    ) -> Result<Frame> {
        let (mut all, mut eyes, mut ids) = (vec![], vec![], vec![]);
        for view in views {
            all.push(view.view(settings.shadow_scale));
            eyes.push(Eye::new(
                view,
                (settings.shadow_scale, 1.),
                pipelines.words(),
            ));
            ids.push(view.id);
        }
        if settings.paint {
            eyes[0].paint();
        }

        // Voxels own every pixel.
        let mut shares = Shares::default();
        for object in objects {
            shares.push((0..models[object.model].parts()).map(|_| ALL));
        }
        self.settle(models, objects);
        let place = |o: &Object| &self.owners[&(o.id, models[o.model].id())];
        let own = objects.iter().map(|o| {
            let row = Row::new(o.world, o.previous, o.custom, o.seed);
            row.with_place(place(o).first)
        });
        let own: Vec<_> = own.collect();
        let own: &[u8] = bytemuck::cast_slice(&own);
        let usage = w::BufferUsages::COPY_DST;
        let rows = self.rows.fit(device, own.len() as u64, usage)?;
        queue.write_buffer(&rows, 0, own);
        let placed = (0..).zip(objects).map(|(row, object)| draw::Object {
            row,
            crowd: None,
            model: object.model,
            voxels: &models[object.model],
            world: object.world,
            voxel_size: settings.voxel_size.max(0.),
            shadows: object.shadows,
            seen: Seen::ALL,
            known: self.uploads.knows(self.places.stamp(), place(object).since),
            pieces: draw::Pieces::Skip,
        });
        let placed: Vec<_> = placed.collect();
        let voxels = draw::Frame::new(
            (device, queue),
            pipelines,
            &mut self.uploads,
            (&all, &eyes, &ids),
            (&rows, None, self.places.stamp()),
            (models.to_vec(), &placed, shares, &vec![NONE; objects.len()]),
            (targets, None, settings.passes),
        )?;
        Ok(Frame {
            voxels,
            camera: ids[0],
            views: views.len(),
        })
    }

    /// Gives each object a place, which it keeps while it's drawn with the same model in every
    /// frame. Objects with the same ID and model share one.
    fn settle(&mut self, models: &[Arc<ModelVoxels>], objects: &[Object]) {
        self.places.advance();
        let mut old = std::mem::take(&mut self.owners);
        for object in objects {
            let model = &models[object.model];
            let key = (object.id, model.id());
            let own = self.owners.entry(key);
            own.or_insert_with(|| {
                let kept = old.remove(&key);
                kept.unwrap_or_else(|| self.places.take(model.parts() as u32))
            });
        }
        old.into_values().for_each(|place| self.places.give(place));
    }

    /// Records the frame's draws. Pass the pipelines given to [`Self::prepare`].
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
        let voxels = &mut frame.voxels;
        voxels.choose((pipelines, None), encoder, &mut self.uploads);
        for view in 0..frame.views {
            if voxels.draws(view) == 0 {
                continue;
            }
            let offsets = match view.checked_sub(1) {
                Some(light) => [bindings.lights[light], 0],
                None => bindings.offsets,
            };
            for number in 0..voxels.passes(view, clip) {
                if number > 0 {
                    canvas.copy_depth(encoder);
                }
                let mut pass = canvas.begin(encoder, view);
                voxels.draw(pipelines, &mut pass, (view, number), Some(offsets), clip);
            }
        }

        // A buffer can't be empty.
        let (counts, bytes) = voxels.counts();
        let read = Readback::record_with(device, encoder, bytes.max(4), |encoder, staging| {
            if bytes > 0 {
                encoder.copy_buffer_to_buffer(counts, 0, staging, 0, bytes);
            }
        });
        self.reports.push((read, voxels.tally(), frame.camera));
    }

    /// Returns how many boxes of voxels earlier frames drew for the camera and for shadows,
    /// usually a few frames late. Call this once per frame. The device must be polled in
    /// between, which presenting a frame does.
    ///
    /// Also puts the voxels that those frames wanted into `wants`, for
    /// [`Streamer::update`](crate::streamer::Streamer::update).
    pub fn collect(&mut self, wants: &mut Wants) -> Vec<[u64; 2]> {
        let mut totals = vec![];
        self.reports
            .retain_mut(|(read, tally, view)| match read.take::<u32>() {
                Ok(None) => true,
                Ok(Some(words)) => {
                    totals.push(tally.drawn(&words));
                    wants.replace(*view, tally.wants(&words).collect());
                    false
                }
                // Discard reports that can't be read.
                Err(_) => false,
            });
        totals
    }
}

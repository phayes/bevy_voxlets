//! Keeps a row on the GPU for every object of a scene, and uploads only those that change.
use super::{draw::Pose, gpu::Growing, scene::Scene};
use anyhow::Result;
use std::{collections::HashMap, ops::Range};
use wgpu::{self as w, BufferUsages as U};

/// Upload rows that stay the same if there are at most this many between two that change. One
/// longer copy is faster than two short ones.
const GAP: u32 = 16;

/// The tables of all scenes, by the scenes' numbers. All cameras share them.
#[derive(Default)]
pub struct Tables(HashMap<u64, Table>);

#[derive(Default)]
struct Table {
    rows: Growing,
    /// The frame of the scene that the rows belong to.
    frame: Option<u64>,
    /// Whether a camera has drawn the scene since the last call to [`Tables::trim`].
    used: bool,
}

/// A scene's rows, ready for drawing.
pub struct Rows {
    /// Has the row of each object at the number of its slot.
    pub buffer: w::Buffer,
    /// Where the additional rows start.
    pub first_extra: u32,
    /// Bytes copied to the GPU.
    pub uploaded: u64,
}

impl Tables {
    /// Brings a scene's rows up to date. Rows in `extra` follow those of the objects. Pass the
    /// same ones for all cameras that draw the scene in one submission, because they share them.
    ///
    /// Returns an error if the rows don't fit in one binding.
    pub fn update(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        scene: &Scene,
        extra: &[Pose],
    ) -> Result<Rows> {
        let table = self.0.entry(scene.id()).or_default();
        table.used = true;
        let stride = size_of::<Pose>() as u64;
        let slots = scene.slots() as u32;
        let size = table.rows.size();
        let bytes = stride * (u64::from(slots) + extra.len() as u64);
        let buffer = table.rows.fit(device, bytes, U::COPY_DST | U::COPY_SRC)?;

        let now = scene.frame();
        let kept = table.frame.filter(|_| buffer.size() == size);
        let changes = match kept {
            Some(frame) if frame == now => vec![],
            Some(frame) if frame + 1 == now => runs(scene.changed()),
            // A new buffer is empty, and only the changes of the current frame are known.
            _ => std::iter::once(0..slots).collect(),
        };
        table.frame = Some(now);

        let mut uploaded = 0;
        let mut write = |first: u32, rows: &[Pose]| {
            if !rows.is_empty() {
                let bytes: &[u8] = bytemuck::cast_slice(rows);
                queue.write_buffer(&buffer, stride * u64::from(first), bytes);
                uploaded += bytes.len() as u64;
            }
        };
        for run in changes {
            // Nothing reads the rows of empty slots.
            let row = |slot| {
                scene.get(slot).map_or(bytemuck::Zeroable::zeroed(), |own| {
                    Pose::new(own.object.world, own.previous, own.object.custom)
                })
            };
            let first = run.start;
            write(first, &run.map(row).collect::<Vec<_>>());
        }
        write(slots, extra);
        Ok(Rows {
            buffer,
            first_extra: slots,
            uploaded,
        })
    }

    /// Frees the rows of scenes that no camera has drawn since the last call.
    pub fn trim(&mut self) {
        let used = |table: &mut Table| std::mem::take(&mut table.used);
        self.0.retain(|_, table| used(table));
    }
}

/// Joins numbers that are close together. Pass them in increasing order.
fn runs(numbers: &[u32]) -> Vec<Range<u32>> {
    let runs = numbers.chunk_by(|a, b| b - a <= GAP + 1);
    runs.map(|run| run[0]..run[run.len() - 1] + 1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::{Object, ObjectId};
    use glam::{Mat4, Vec3};
    use lodlets_core::{
        readback::{Readback, wait_for},
        rules::HandoffMode,
    };

    const STRIDE: u64 = size_of::<Pose>() as u64;

    fn at(x: f32) -> Mat4 {
        Mat4::from_translation(Vec3::new(x, 1., 2.))
    }

    fn object(id: u64) -> Object {
        Object {
            id: ObjectId(id),
            look: None,
            world: at(id as f32),
            mode: HandoffMode::Auto,
            seed: 0,
            shadows: true,
            error_scale: 1.,
            voxel_scale: 1.,
            reach: 0.,
            strength: 0.,
            custom: [id as u32, 7],
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn only_rows_that_change_are_copied() {
        let options = w::InstanceDescriptor::new_without_display_handle_from_env();
        let instance = w::Instance::new(options);
        let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None);
        let adapter = pollster::block_on(adapter).unwrap();
        eprintln!("{:?}", adapter.get_info());
        let device = adapter.request_device(&Default::default());
        let (device, queue) = pollster::block_on(device).unwrap();

        // Draws a scene with one far mesh, checks every row and returns the bytes copied.
        let draw = |tables: &mut Tables, scene: &Scene| {
            let extra = [Pose::new(at(-5.), at(-5.), [0; 2])];
            let rows = tables.update((&device, &queue), scene, &extra).unwrap();
            assert_eq!(rows.first_extra as usize, scene.slots());
            let mut encoder = device.create_command_encoder(&Default::default());
            let read = Readback::record(&device, &mut encoder, &rows.buffer);
            let submission = queue.submit([encoder.finish()]).unwrap();
            wait_for(&device, &submission).unwrap();
            let found: Vec<u32> = read.wait().unwrap();
            let words = STRIDE as usize / 4;
            let row = |i: usize| &found[i * words..(i + 1) * words];
            for (slot, own) in scene.iter() {
                let pose = Pose::new(own.object.world, own.previous, own.object.custom);
                assert_eq!(row(slot as usize), bytemuck::cast_slice::<_, u32>(&[pose]));
            }
            let last = row(scene.slots());
            assert_eq!(last, bytemuck::cast_slice::<_, u32>(&extra));
            rows.uploaded / STRIDE - 1
        };

        let mut tables = Tables::default();
        let mut scene = Scene::default();
        (0..100).for_each(|id| scene.insert(object(id)));
        scene.advance();
        assert_eq!(draw(&mut tables, &scene), 100);
        // Another camera uses the same rows, and still objects need no new ones.
        assert_eq!(draw(&mut tables, &scene), 0);
        for _ in 0..100 {
            scene.advance();
            assert_eq!(draw(&mut tables, &scene), 0);
        }

        // A move changes the row once more in the next frame, when the object stands still.
        scene.edit(ObjectId(3), |own| own.world = at(50.));
        scene.edit(ObjectId(90), |own| own.custom = [1, 2]);
        for copied in [2, 1, 0] {
            scene.advance();
            assert_eq!(draw(&mut tables, &scene), copied);
        }

        // New objects take the slots of removed ones, and then the far mesh's old row.
        scene.remove(ObjectId(40));
        scene.advance();
        draw(&mut tables, &scene);
        (200..202).for_each(|id| scene.insert(object(id)));
        scene.advance();
        assert_eq!(draw(&mut tables, &scene), 2);

        // Changes in a frame that wasn't drawn aren't lost, nor are rows in a new buffer.
        scene.edit(ObjectId(5), |own| own.world = at(60.));
        scene.advance();
        scene.advance();
        scene.advance();
        assert_eq!(draw(&mut tables, &scene), 101);
        (300..600).for_each(|id| scene.insert(object(id)));
        scene.advance();
        assert_eq!(draw(&mut tables, &scene), 401);

        // Scenes don't share rows, and only those in use stay.
        let mut other = Scene::default();
        other.insert(object(1));
        other.advance();
        tables.trim();
        assert_eq!(draw(&mut tables, &other), 1);
        tables.trim();
        assert_eq!(tables.0.len(), 1);
        assert_eq!(draw(&mut tables, &other), 0);
        assert_eq!(draw(&mut tables, &scene), 401);
    }

    #[test]
    fn close_rows_are_copied_together() {
        let found = |numbers: &[u32]| {
            let runs = runs(numbers).into_iter();
            runs.map(|run| (run.start, run.end)).collect::<Vec<_>>()
        };
        assert_eq!(found(&[]), []);
        assert_eq!(found(&[7]), [(7, 8)]);
        let far = 5 + GAP + 2;
        assert_eq!(found(&[3, 4, 5, far]), [(3, 6), (far, far + 1)]);
        assert_eq!(found(&[3, 4, 5, far - 1]), [(3, far)]);
    }
}

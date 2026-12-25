//! Keeps a row on the GPU for every object of a scene, and uploads only those that change.
use super::{
    bounds::{Bounds, Shape},
    gpu::{Growing, Row},
    ids::Key,
    scene::Scene,
    tiles::Tiles,
};
use anyhow::{Result, ensure};
use std::{collections::HashMap, ops::Range};
use voxlets::places::{Place, Places, Stamp};
use wgpu::{self as w, BufferUsages as U};

/// Upload rows that stay the same if there are at most this many between two that change. One
/// longer copy is faster than two short ones.
const GAP: u32 = 16;

/// The tables of all scenes, by the scenes' numbers. All cameras share them.
#[derive(Default)]
pub struct Tables(HashMap<u64, Table>);

/// Side length of the smallest tile in world units.
const TILE: f32 = 32.;
/// Number of tile sizes. Doubling the width at each level gives a maximum of 4,096 world units.
const SIZES: u8 = 8;

struct Table {
    rows: Growing,
    homes: Homes,
    bounds: Bounds,
    tiles: Tiles,
    /// The slots of the objects in each tile.
    members: Growing,
    /// The frame of the scene that the rows belong to.
    frame: Option<u64>,
    /// Whether a camera has drawn the scene since the last call to [`Tables::trim`].
    used: bool,
}

impl Default for Table {
    fn default() -> Self {
        Self {
            rows: Growing::default(),
            homes: Homes::default(),
            bounds: Bounds::default(),
            tiles: Tiles::new(TILE, SIZES),
            members: Growing::default(),
            frame: None,
            used: false,
        }
    }
}

/// The number of a look's model and how many parts it has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parts {
    pub model: u64,
    pub count: u32,
}

/// Where cameras remember the voxel sizes of each object.
#[derive(Default)]
pub struct Homes {
    places: Places,
    /// By slot, with the object's [`Entry::born`](super::Entry::born). Objects that draw nothing
    /// have none.
    owners: Vec<Option<((Key, u64), Place)>>,
    looks: Vec<Option<Parts>>,
}

impl Homes {
    /// Follows a scene and returns the slots with another place than before, in increasing
    /// order. `last` is the frame of the scene in the previous call.
    fn update(&mut self, scene: &Scene, last: Option<u64>, looks: &[Option<Parts>]) -> Vec<u32> {
        self.places.advance();
        self.owners.resize_with(scene.slots(), || None);
        let now = scene.frame();
        let known = self.looks == looks;
        if !known {
            self.looks = looks.to_vec();
        }
        match last.filter(|_| known) {
            Some(last) if last == now => vec![],
            Some(last) if last + 1 == now => {
                let slots = scene.changed().iter().copied();
                slots.filter(|&slot| self.settle(scene, slot)).collect()
            }
            _ => {
                let slots = 0..scene.slots() as u32;
                slots.filter(|&slot| self.settle(scene, slot)).collect()
            }
        }
    }

    /// Gives the object in a slot a place of its own. Returns false if it already had one.
    fn settle(&mut self, scene: &Scene, slot: u32) -> bool {
        let object = scene.get(slot);
        let parts = object.and_then(|own| self.looks[own.object.look?]);
        let next = object.zip(parts);
        let next = next.map(|(own, parts)| {
            let key = (own.object.id, parts.model);
            ((key, own.born), parts.count)
        });
        let own = &mut self.owners[slot as usize];
        if own.as_ref().map(|(key, place)| (*key, place.parts())) == next {
            return false;
        }
        if let Some((_, place)) = own.take() {
            self.places.give(place);
        }
        *own = next.map(|(key, parts)| (key, self.places.take(parts)));
        true
    }

    /// The place of the object in a slot, or `None` if it draws nothing.
    pub fn of(&self, slot: u32) -> Option<&Place> {
        let own = self.owners.get(slot as usize)?.as_ref();
        own.map(|(_, place)| place)
    }

    pub fn stamp(&self) -> Stamp {
        self.places.stamp()
    }

    fn row(&self, scene: &Scene, slot: u32) -> Row {
        // Nothing reads the rows of empty slots.
        let Some(own) = scene.get(slot) else {
            return bytemuck::Zeroable::zeroed();
        };
        let object = &own.object;
        let row = Row::new(object.world, own.previous, object.custom, object.seed);
        row.with_place(self.of(slot).map_or(0, |place| place.first))
    }
}

/// A scene's rows, ready for drawing.
pub struct Rows<'a> {
    pub homes: &'a Homes,
    pub bounds: &'a Bounds,
    pub tiles: &'a Tiles,
    /// Has the slots of the objects of each tile, from [`Tile::first`](super::tiles::Tile::first).
    pub members: w::Buffer,
    /// Has the row of each object at the number of its slot.
    pub buffer: w::Buffer,
    /// Where the additional rows start.
    pub first_extra: u32,
    /// Bytes copied to the GPU for rows, and those for the members of tiles.
    pub uploaded: u64,
    pub listed: u64,
}

impl Tables {
    /// Brings a scene's rows up to date. `looks` describes the model of each look, or is `None`
    /// for those that draw nothing, and `shapes` must be `None` for the same ones. Rows in `extra`
    /// follow those of the objects. Pass the same for all cameras that draw the scene in one
    /// submission, because they share the rows.
    ///
    /// Returns an error if the rows don't fit in one binding, or if `looks` changes within a frame
    /// of the scene.
    pub fn update(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        (scene, looks, shapes): (&Scene, &[Option<Parts>], &[Option<Shape>]),
        extra: &[Row],
    ) -> Result<Rows<'_>> {
        let table = self.0.entry(scene.id()).or_default();
        table.used = true;
        ensure!(
            table.frame != Some(scene.frame()) || table.homes.looks == looks,
            "cameras that draw the same frame of a scene need the same models"
        );
        // Start again in the next call if this one fails halfway.
        let last = table.frame.take();
        let stride = size_of::<Row>() as u64;
        let slots = scene.slots() as u32;
        let size = table.rows.size();
        let bytes = stride * (u64::from(slots) + extra.len() as u64);
        let buffer = table.rows.fit(device, bytes, U::COPY_DST | U::COPY_SRC)?;

        let now = scene.frame();
        let mut moved = table.homes.update(scene, last, looks);

        // Sort the objects into tiles again where anything about them has changed.
        let mut redrawn = table.bounds.update(scene, last, shapes);
        redrawn.extend(&moved);
        let everything: Vec<_>;
        let changed = match last {
            Some(frame) if frame == now => &[],
            Some(frame) if frame + 1 == now => {
                redrawn.extend(scene.redrawn());
                scene.changed()
            }
            _ => {
                everything = (0..slots).collect();
                redrawn.clone_from(&everything);
                &everything
            }
        };
        let (homes, bounds) = (&table.homes, &table.bounds);
        let about = |slot| Some((bounds.of(slot)?, homes.of(slot)?.since));
        let listed = table.tiles.update(scene, (changed, &redrawn), about);
        let old_size = table.members.size();
        let bytes = 4 * u64::from(table.tiles.listed());
        let usage = U::COPY_DST | U::COPY_SRC;
        let members = table.members.fit(device, bytes, usage)?;
        let mut listed_bytes = 0;
        let mut write_members = |first: u32, slots: &[u32]| {
            queue.write_buffer(&members, 4 * u64::from(first), bytemuck::cast_slice(slots));
            listed_bytes += 4 * slots.len() as u64;
        };
        if last.is_none() || members.size() != old_size {
            // A new buffer is empty.
            let mut all = vec![0; table.tiles.listed() as usize];
            for (_, tile) in table.tiles.iter() {
                let first = tile.first() as usize;
                all[first..first + tile.slots.len()].copy_from_slice(&tile.slots);
            }
            write_members(0, &all);
        } else {
            for run in listed.chunk_by(|a, b| a.0 + 1 == b.0) {
                let slots: Vec<_> = run.iter().map(|own| own.1).collect();
                write_members(run[0].0, &slots);
            }
        }

        let kept = last.filter(|_| buffer.size() == size);
        let changes = match kept {
            Some(frame) if frame == now => runs(&moved),
            Some(frame) if frame + 1 == now => {
                moved.extend(scene.redrawn());
                moved.sort_unstable();
                runs(&moved)
            }
            // A new buffer is empty, and only the changes of the current frame are known.
            _ => std::iter::once(0..slots).collect(),
        };
        table.frame = Some(now);
        let homes = &table.homes;

        let mut uploaded = 0;
        let mut write = |first: u32, rows: &[Row]| {
            if !rows.is_empty() {
                let bytes: &[u8] = bytemuck::cast_slice(rows);
                queue.write_buffer(&buffer, stride * u64::from(first), bytes);
                uploaded += bytes.len() as u64;
            }
        };
        for run in changes {
            let first = run.start;
            let rows = run.map(|slot| homes.row(scene, slot));
            write(first, &rows.collect::<Vec<_>>());
        }
        write(slots, extra);
        Ok(Rows {
            homes,
            bounds: &table.bounds,
            tiles: &table.tiles,
            members,
            buffer,
            first_extra: slots,
            uploaded,
            listed: listed_bytes,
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

    const STRIDE: u64 = size_of::<Row>() as u64;

    fn at(x: f32) -> Mat4 {
        Mat4::from_translation(Vec3::new(x, 1., 2.))
    }

    fn object(id: u64) -> Object {
        Object {
            id: ObjectId(id),
            look: None,
            world: at(id as f32),
            mode: HandoffMode::Auto,
            seed: 9 * id as u32,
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
            let extra = [Row::new(at(-5.), at(-5.), [0; 2], 3)];
            let parts = [Some(Parts { model: 1, count: 3 })];
            let shapes = [Some(Shape {
                spheres: [(Vec3::ZERO, 1.); 2],
            })];
            let own = (scene, &parts[..], &shapes[..]);
            let rows = tables.update((&device, &queue), own, &extra).unwrap();
            assert_eq!(rows.first_extra as usize, scene.slots());
            let mut encoder = device.create_command_encoder(&Default::default());
            let read = Readback::record(&device, &mut encoder, &rows.buffer);
            let members = Readback::record(&device, &mut encoder, &rows.members);
            let submission = queue.submit([encoder.finish()]).unwrap();
            wait_for(&device, &submission).unwrap();
            let found: Vec<u32> = read.wait().unwrap();
            let members: Vec<u32> = members.wait().unwrap();
            for (_, tile) in rows.tiles.iter() {
                let first = tile.first() as usize;
                assert_eq!(members[first..first + tile.slots.len()], tile.slots);
            }
            let mut places = HashMap::new();
            let words = STRIDE as usize / 4;
            let at = |i: usize| &found[i * words..(i + 1) * words];
            for (slot, own) in scene.iter() {
                let object = &own.object;
                let row = Row::new(object.world, own.previous, object.custom, object.seed);
                let place = rows.homes.of(slot).unwrap().first;
                assert_eq!(places.insert(place, slot), None);
                let expected = [row.with_place(place)];
                assert_eq!(at(slot as usize), bytemuck::cast_slice::<_, u32>(&expected));
            }
            let last = at(scene.slots());
            assert_eq!(last, bytemuck::cast_slice::<_, u32>(&extra));
            rows.uploaded / STRIDE - 1
        };

        let object = |id| Object {
            look: Some(0),
            ..object(id)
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

        // Shaders read nothing of these from the row.
        scene.edit(ObjectId(8), |own| (own.strength, own.reach) = (0.5, 1.));
        for _ in 0..2 {
            scene.advance();
            assert_eq!(draw(&mut tables, &scene), 0);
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
    fn objects_keep_their_places_until_they_change_models() {
        let shown = |id, look| Object {
            look: Some(look),
            ..object(id)
        };
        let parts = |model, count| Some(Parts { model, count });
        let mut looks = vec![parts(5, 2), parts(6, 2), parts(7, 3), None];
        let mut scene = Scene::default();
        let mut homes = Homes::default();
        let mut last = None;
        let mut update = |scene: &mut Scene, looks: &[_]| {
            scene.advance();
            let moved = homes.update(scene, last.replace(scene.frame()), looks);
            let places = (0..scene.slots() as u32).map(|slot| {
                let place = homes.of(slot)?;
                Some((place.first, place.since))
            });
            (moved, places.collect::<Vec<_>>())
        };
        for (id, look) in [(0, 0), (1, 1), (2, 2), (3, 3)] {
            scene.insert(shown(id, look));
        }
        let first = [Some((0, 1)), Some((2, 1)), Some((4, 1)), None];
        assert_eq!(update(&mut scene, &looks), (vec![0, 1, 2], first.to_vec()));
        scene.edit(ObjectId(1), |own| own.world = at(80.));
        assert_eq!(update(&mut scene, &looks), (vec![], first.to_vec()));

        // Another object in the same slot and place, and the same object with another model.
        scene.remove(ObjectId(0));
        scene.insert(shown(9, 0));
        scene.edit(ObjectId(2), |own| own.look = Some(1));
        let next = [Some((0, 3)), Some((2, 1)), Some((4, 3)), None];
        assert_eq!(update(&mut scene, &looks), (vec![0, 2], next.to_vec()));

        // The same ID again, but another object. Cameras must forget what they know.
        scene.remove(ObjectId(9));
        scene.insert(shown(9, 0));
        let again = [Some((0, 4)), Some((2, 1)), Some((4, 3)), None];
        assert_eq!(update(&mut scene, &looks), (vec![0], again.to_vec()));

        // A model that is replaced, one that becomes ready and a frame that wasn't drawn.
        scene.remove(ObjectId(1));
        scene.advance();
        looks[0] = parts(8, 2);
        looks[3] = parts(9, 3);
        let (moved, places) = update(&mut scene, &looks);
        assert_eq!(moved, [0, 1, 3]);
        assert_eq!(places[1], None);
        assert_eq!(places[2..], [Some((4, 3)), Some((6, 5))]);
        assert_eq!(places[0], Some((0, 5)));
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

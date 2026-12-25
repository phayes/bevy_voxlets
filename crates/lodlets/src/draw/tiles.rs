//! Sorts the objects of a scene into tiles, so that distant ones can be handled together.
use super::{frame::Object, ids::ObjectId, scene::Scene, view::stretch};
use glam::{IVec3, Mat3A, Vec3, Vec4};
use lodlets_core::gpu::Crowd;
use std::{
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
};
use voxlets::places::{Place, Places};

/// No tile has this number.
const NONE: u32 = u32::MAX;

/// Objects can only share a tile if all of this is the same for them.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    cell: IVec3,
    look: usize,
    mode: u8,
    shadows: bool,
    /// The bits of the numbers that change how much detail the object gets, or how far it moves.
    numbers: [u32; 3],
}

impl Key {
    fn new(object: &Object, look: usize, size: f32) -> Self {
        let numbers = [object.error_scale, object.voxel_scale, object.reach];
        Self {
            cell: (object.world.w_axis.truncate() / size).floor().as_ivec3(),
            look,
            mode: object.mode as u8,
            shadows: object.shadows,
            numbers: numbers.map(f32::to_bits),
        }
    }
}

/// How transforms stretch things, over all objects of a tile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stretches {
    pub least: f32,
    pub most: f32,
    /// The largest ratio between the directions of a single object.
    pub uneven: f32,
}

/// Objects with the same look and settings whose origins are close together.
pub struct Tile {
    key: Key,
    /// The slots of the objects, in no particular order.
    pub slots: Vec<u32>,
    /// Encloses all of the objects, with the radius in W.
    pub sphere: Vec4,
    /// `None` if one of the transforms can't be inverted. Handle those objects one by one then,
    /// and don't trust the sphere.
    pub stretches: Option<Stretches>,
    /// The strength of all objects, now and in the last frame, or `None` if they differ.
    pub strengths: Option<[f32; 2]>,
    /// Whether any object has moved or changed its mode since the last frame.
    pub moved: bool,
    /// The oldest and newest [`Place::since`] of the objects' voxel sizes.
    pub since: [u64; 2],
    /// Changes whenever an object of the tile is replaced or drawn in another way. No two tiles
    /// have the same version.
    pub version: u64,
    /// Where the list of slots is on the GPU.
    place: Place,
}

impl Tile {
    /// Where the list of slots starts on the GPU.
    pub fn first(&self) -> u32 {
        self.place.first
    }

    pub fn crowd(&self) -> Crowd {
        Crowd {
            first: self.first(),
            count: self.slots.len() as u32,
        }
    }
}

/// All tiles of a scene.
pub struct Tiles {
    /// The width of a tile in world units.
    size: f32,
    /// By number. Those without objects are free.
    tiles: Vec<Option<Tile>>,
    free: Vec<u32>,
    numbers: HashMap<Key, u32>,
    /// By slot, the number of the object's tile and its position in the tile.
    homes: Vec<(u32, u32)>,
    /// By slot, the object that was there in the last update.
    ids: Vec<Option<ObjectId>>,
    places: Places,
    /// See [`Self::lists`].
    lists: u64,
}

/// Returns a number that no other call returns.
fn new_version() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Tiles {
    /// Panics if the width isn't a positive number.
    pub fn new(size: f32) -> Self {
        assert!(size > 0. && size.is_finite(), "a tile needs a width");
        Self {
            size,
            tiles: vec![],
            free: vec![],
            numbers: HashMap::new(),
            homes: vec![],
            ids: vec![],
            places: Places::default(),
            lists: new_version(),
        }
    }

    /// Changes whenever an object enters or leaves a tile. No other tiles ever have this number.
    pub fn lists(&self) -> u64 {
        self.lists
    }

    /// Follows the objects in the slots of `changed`. Those in `redrawn` get a new
    /// [`Tile::version`] too. Slots may repeat. `about` returns the sphere around an object and
    /// the [`Place::since`] of its voxel sizes, or `None` if it draws nothing.
    ///
    /// Returns the numbers of tiles with another list of slots, in increasing order.
    pub fn update(
        &mut self,
        scene: &Scene,
        (changed, redrawn): (&[u32], &[u32]),
        about: impl Fn(u32) -> Option<(Vec4, u64)>,
    ) -> Vec<u32> {
        self.homes.resize(scene.slots(), (NONE, 0));
        self.ids.resize(scene.slots(), None);
        let (mut dirty, mut listed) = (vec![], vec![]);
        let mut replaced = false;
        for &slot in changed.iter().chain(redrawn) {
            // A new object can get the slot of an old one and stay in its tile.
            let id = scene.get(slot).map(|own| own.object.id);
            replaced |= std::mem::replace(&mut self.ids[slot as usize], id) != id;
            let object = scene.get(slot).map(|own| &own.object);
            let object = object.filter(|_| about(slot).is_some());
            let key = object.and_then(|own| Some(Key::new(own, own.look?, self.size)));
            let (old, _) = self.homes[slot as usize];
            let kept = self.tiles.get(old as usize).and_then(Option::as_ref);
            if let Some(kept) = kept {
                dirty.push(old);
                if Some(kept.key) == key {
                    continue;
                }
                self.leave(slot);
                listed.push(old);
            }
            if let Some(key) = key {
                let new = self.join(slot, key);
                dirty.push(new);
                listed.push(new);
            }
        }
        let redrawn = redrawn.iter().map(|&slot| self.homes[slot as usize].0);
        let redrawn = redrawn.filter(|&number| number != NONE);
        let mut renewed: Vec<_> = redrawn.chain(listed.iter().copied()).collect();
        for list in [&mut dirty, &mut listed, &mut renewed] {
            list.sort_unstable();
            list.dedup();
        }
        for number in dirty {
            self.measure(scene, number, &about);
        }
        for number in renewed {
            if let Some(tile) = &mut self.tiles[number as usize] {
                tile.version = new_version();
            }
        }
        if replaced || !listed.is_empty() {
            self.lists = new_version();
        }
        // Lists that outgrow their place move to another one.
        listed.retain(|&number| {
            let own = &mut self.tiles[number as usize];
            let Some(tile) = own else { return false };
            let room = (tile.slots.len() as u32).next_power_of_two();
            if room != tile.place.parts() {
                let place = self.places.take(room);
                self.places.give(std::mem::replace(&mut tile.place, place));
            }
            true
        });
        listed
    }

    /// All tiles with their numbers.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &Tile)> {
        let tiles = (0..).zip(&self.tiles);
        tiles.filter_map(|(number, tile)| Some((number, tile.as_ref()?)))
    }

    /// The number of the tile that has the object in this slot.
    pub fn tile_of(&self, slot: u32) -> Option<u32> {
        let home = self.homes.get(slot as usize);
        home.map(|own| own.0).filter(|&number| number != NONE)
    }

    /// Returns `None` if no tile has this number.
    pub fn get(&self, number: u32) -> Option<&Tile> {
        self.tiles.get(number as usize)?.as_ref()
    }

    /// The length of the list on the GPU that holds the slots of all tiles.
    pub fn listed(&self) -> u32 {
        self.places.stamp().end
    }

    fn join(&mut self, slot: u32, key: Key) -> u32 {
        let number = *self.numbers.entry(key).or_insert_with(|| {
            let tile = Tile {
                key,
                slots: vec![],
                sphere: Vec4::ZERO,
                stretches: None,
                strengths: None,
                moved: false,
                since: [0; 2],
                version: 0,
                place: self.places.take(1),
            };
            let number = self.free.pop().unwrap_or(self.tiles.len() as u32);
            if number as usize == self.tiles.len() {
                self.tiles.push(None);
            }
            self.tiles[number as usize] = Some(tile);
            number
        });
        let tile = self.tiles[number as usize].as_mut();
        let slots = &mut tile.expect("numbers point to tiles").slots;
        self.homes[slot as usize] = (number, slots.len() as u32);
        slots.push(slot);
        number
    }

    /// Removes the tile too if this was its last object.
    fn leave(&mut self, slot: u32) {
        let (number, at) = std::mem::replace(&mut self.homes[slot as usize], (NONE, 0));
        let own = &mut self.tiles[number as usize];
        let tile = own.as_mut().expect("objects point to their tile");
        tile.slots.swap_remove(at as usize);
        if let Some(&moved) = tile.slots.get(at as usize) {
            self.homes[moved as usize].1 = at;
        }
        if let Some(tile) = own.take_if(|tile| tile.slots.is_empty()) {
            self.numbers.remove(&tile.key);
            self.places.give(tile.place);
            self.free.push(number);
        }
    }

    /// Finds out again what the objects of a tile have in common, if it still exists.
    fn measure(&mut self, scene: &Scene, number: u32, about: impl Fn(u32) -> Option<(Vec4, u64)>) {
        let Some(tile) = &mut self.tiles[number as usize] else {
            return;
        };
        let known: Vec<_> = tile.slots.iter().filter_map(|&slot| about(slot)).collect();
        let since = || known.iter().map(|own| own.1);
        tile.since = [since().min().unwrap_or(0), since().max().unwrap_or(0)];
        let spheres = || known.iter().map(|own| own.0);
        let none = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (low, high) = spheres().fold(none, |(low, high), own| {
            let (center, radius) = (own.truncate(), own.w);
            (low.min(center - radius), high.max(center + radius))
        });
        let center = 0.5 * (low + high);
        let radius = spheres().map(|own| own.truncate().distance(center) + own.w);
        // Allow for rounding.
        let radius = 1.0001 * radius.fold(0., f32::max) + 1e-6 * center.length();
        tile.sphere = center.extend(radius);

        let worlds = tile.slots.iter().filter_map(|&slot| scene.get(slot));
        let mut all = Stretches {
            least: f32::INFINITY,
            most: 0.,
            uneven: 1.,
        };
        let mut valid = tile.sphere.is_finite();
        (tile.strengths, tile.moved) = (None, false);
        let mut alike = true;
        for own in worlds {
            let strengths = [own.object.strength, own.last_strength];
            alike &= *tile.strengths.get_or_insert(strengths) == strengths;
            tile.moved |= own.previous != own.object.world || own.last_mode != own.object.mode;
            let linear = Mat3A::from_mat4(own.object.world);
            let most = stretch(linear);
            let least = stretch(linear.inverse().transpose()).recip();
            valid &= most.is_finite() && least.is_finite() && least > 0.;
            all.least = all.least.min(least);
            all.most = all.most.max(most);
            all.uneven = all.uneven.max(most / least);
        }
        tile.stretches = valid.then_some(all);
        tile.strengths = tile.strengths.filter(|_| alike);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;
    use lodlets_core::rules::HandoffMode;

    fn object(id: u64, x: f32) -> Object {
        Object {
            id: ObjectId(id),
            look: Some(0),
            world: Mat4::from_translation(Vec3::new(x, 0., 0.)),
            mode: HandoffMode::Auto,
            seed: 0,
            shadows: true,
            error_scale: 1.,
            voxel_scale: 1.,
            reach: 0.,
            strength: 0.,
            custom: [0; 2],
        }
    }

    /// Unit spheres around all objects with the first look.
    fn update(tiles: &mut Tiles, scene: &mut Scene) -> Vec<u32> {
        scene.advance();
        let about = |slot| {
            let own = scene.get(slot)?;
            let center = own.object.world.w_axis.truncate();
            (own.object.look == Some(0)).then(|| (center.extend(1.), own.born))
        };
        let changed = tiles.update(scene, (scene.changed(), scene.redrawn()), about);
        check(tiles, scene);
        changed
    }

    /// Checks that every object that draws something is in exactly one tile that encloses it.
    fn check(tiles: &Tiles, scene: &Scene) {
        let mut found = vec![0; scene.slots()];
        let mut ranges = vec![];
        for (number, tile) in tiles.iter() {
            assert!(!tile.slots.is_empty());
            let mut moved = false;
            for (at, &slot) in (0..).zip(&tile.slots) {
                let own = scene.get(slot).unwrap();
                moved |= own.previous != own.object.world;
                assert!((tile.since[0]..=tile.since[1]).contains(&own.born));
                let object = own.object;
                assert!(tile.key == Key::new(&object, 0, tiles.size));
                assert_eq!(tiles.homes[slot as usize], (number, at));
                let apart = object.world.w_axis.truncate() - tile.sphere.truncate();
                assert!(apart.length() + 1. <= tile.sphere.w);
                found[slot as usize] += 1;
            }
            assert_eq!(tile.moved, moved);
            assert!(tile.place.parts() as usize >= tile.slots.len());
            ranges.push(tile.first()..tile.first() + tile.place.parts());
        }
        for (slot, &found) in (0..).zip(&found) {
            let look = scene.get(slot).and_then(|own| own.object.look);
            assert_eq!(found, u32::from(look == Some(0)), "slot {slot}");
        }
        ranges.sort_by_key(|own| own.start);
        assert!(ranges.windows(2).all(|pair| pair[0].end <= pair[1].start));
        assert!(ranges.last().is_none_or(|own| own.end <= tiles.listed()));
    }

    #[test]
    fn objects_that_are_close_and_alike_share_a_tile() {
        let (mut tiles, mut scene) = (Tiles::new(10.), Scene::default());
        for (id, x) in [(0, 1.), (1, 9.), (2, 11.), (3, -1.)] {
            scene.insert(object(id, x));
        }
        scene.insert(Object {
            shadows: false,
            ..object(4, 2.)
        });
        scene.insert(Object {
            look: None,
            ..object(5, 2.)
        });
        assert_eq!(update(&mut tiles, &mut scene), [0, 1, 2, 3]);
        let slots = |tiles: &Tiles, number| tiles.get(number).unwrap().slots.clone();
        assert_eq!(slots(&tiles, 0), [0, 1]);
        assert_eq!(slots(&tiles, 1), [2]);

        // Nothing happens while everything stands still.
        let versions = |tiles: &Tiles| tiles.iter().map(|(_, t)| t.version).collect::<Vec<_>>();
        let old = versions(&tiles);
        assert_eq!(update(&mut tiles, &mut scene), [0; 0]);
        assert_eq!(versions(&tiles), old);

        // A move within a tile changes only its version. The next frame counts too, because the
        // object no longer moves then.
        for _ in 0..2 {
            let old = versions(&tiles);
            scene.edit(ObjectId(1), |own| own.world.w_axis.x = 8.);
            assert_eq!(update(&mut tiles, &mut scene), [0; 0]);
            let new = versions(&tiles);
            assert!(new[0] != old[0] && new[1..] == old[1..]);
        }

        // Strength changes no version, because no stored shadow depends on it.
        let old = versions(&tiles);
        scene.edit(ObjectId(1), |own| own.strength = 0.5);
        for expected in [None, None, None] {
            assert_eq!(update(&mut tiles, &mut scene), [0; 0]);
            assert_eq!(tiles.get(0).unwrap().strengths, expected);
        }
        scene.edit(ObjectId(0), |own| own.strength = 0.5);
        for expected in [None, Some([0.5; 2])] {
            update(&mut tiles, &mut scene);
            assert_eq!(tiles.get(0).unwrap().strengths, expected);
        }
        assert_eq!(versions(&tiles), old);

        // Moving on empties one tile and fills another.
        scene.edit(ObjectId(2), |own| own.world.w_axis.x = 3.);
        assert_eq!(update(&mut tiles, &mut scene), [0]);
        assert_eq!(slots(&tiles, 0), [0, 1, 2]);
        assert!(tiles.get(1).is_none());
        scene.remove(ObjectId(0));
        assert_eq!(update(&mut tiles, &mut scene), [0]);
        assert_eq!(slots(&tiles, 0), [2, 1]);
    }

    #[test]
    fn tiles_know_how_much_their_objects_are_stretched() {
        let (mut tiles, mut scene) = (Tiles::new(10.), Scene::default());
        let scales = [Vec3::ONE, Vec3::new(2., 3., 2.), Vec3::splat(0.5)];
        for (id, scale) in (0..).zip(scales) {
            scene.insert(Object {
                world: Mat4::from_scale(scale),
                ..object(id, 0.)
            });
        }
        update(&mut tiles, &mut scene);
        let own = tiles.get(0).unwrap().stretches.unwrap();
        let expected = [0.5, 3., 1.5];
        let own = [own.least, own.most, own.uneven];
        assert!(own.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5));

        // It can't be inverted, so nothing can be said about the tile.
        scene.edit(ObjectId(1), |own| own.world = Mat4::from_scale(Vec3::X));
        update(&mut tiles, &mut scene);
        assert_eq!(tiles.get(0).unwrap().stretches, None);
    }

    #[test]
    fn tiles_stay_right_through_many_changes() {
        let (mut tiles, mut scene) = (Tiles::new(10.), Scene::default());
        let mut random = 1u32;
        let mut next = |most: u32| {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            (random >> 16) % most
        };
        for _ in 0..300 {
            for _ in 0..next(20) {
                let id = ObjectId(next(200).into());
                match next(4) {
                    0 => drop(scene.remove(id)),
                    1 => scene.insert(Object {
                        look: Some(next(2) as usize),
                        ..object(id.0, next(60) as f32)
                    }),
                    _ => scene.insert(object(id.0, next(60) as f32)),
                }
            }
            update(&mut tiles, &mut scene);
        }
        for id in 0..200 {
            scene.remove(ObjectId(id));
        }
        update(&mut tiles, &mut scene);
        assert_eq!((tiles.iter().count(), tiles.listed()), (0, 0));
    }
}

//! Groups nearby objects with matching drawing settings into nested tiles. A view can draw
//! distant objects in large groups and use smaller groups up close.
use super::{frame::Object, ids::ObjectId, scene::Scene, view::stretch};
use glam::{IVec3, Mat3A, Vec3, Vec4};
use lodlets_core::gpu::Crowd;
use std::{
    collections::{BTreeSet, HashMap},
    sync::atomic::{AtomicU64, Ordering},
};
use voxlets::places::{Place, Places};

/// No tile has this number.
const NONE: u32 = u32::MAX;

/// Objects can only share a tile if all of this is the same for them.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    /// Level 0 is the smallest. Tile width doubles at each higher level.
    level: u8,
    cell: IVec3,
    look: usize,
    mode: u8,
    shadows: bool,
    /// The bits of the numbers that change how much detail the object gets, or how far it moves.
    numbers: [u32; 3],
}

impl Key {
    /// Selects the level 0 tile containing the object's origin for the given look and settings.
    fn new(object: &Object, look: usize, size: f32) -> Self {
        let numbers = [object.error_scale, object.voxel_scale, object.reach];
        Self {
            level: 0,
            cell: (object.world.w_axis.truncate() / size).floor().as_ivec3(),
            look,
            mode: object.mode as u8,
            shadows: object.shadows,
            numbers: numbers.map(f32::to_bits),
        }
    }

    /// Returns the enclosing tile key `levels` steps up with the same drawing settings.
    fn up(self, levels: u8) -> Self {
        Self {
            level: self.level + levels,
            cell: self.cell >> i32::from(levels),
            ..self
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

/// Bounds and drawing properties for a tile's entire group of objects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Common {
    /// World-space sphere enclosing the group, with center in XYZ and radius in W. Use only when
    /// `stretches` is `Some`.
    pub sphere: Vec4,
    /// Bounds on how much the objects scale. If a transform or sphere makes these bounds
    /// unreliable, this is `None` and objects need individual checks.
    pub stretches: Option<Stretches>,
    /// Current and previous strengths, or `None` if objects disagree in either frame.
    pub strengths: Option<[f32; 2]>,
    /// True if any object's world transform or drawing mode changed since the previous frame.
    pub moved: bool,
    /// Minimum and maximum [`Place::since`] values for the objects' voxel sizes.
    pub since: [u64; 2],
}

impl Common {
    /// Builds a summary from one object's world-space sphere and the [`Place::since`] value for
    /// its voxel sizes. Returns `None` for an empty slot.
    fn one(scene: &Scene, slot: u32, (sphere, since): (Vec4, u64)) -> Option<Self> {
        let own = scene.get(slot)?;
        let linear = Mat3A::from_mat4(own.object.world);
        let most = stretch(linear);
        let least = stretch(linear.inverse().transpose()).recip();
        let valid = sphere.is_finite() && most.is_finite() && least.is_finite() && least > 0.;
        Some(Self {
            sphere,
            stretches: valid.then(|| Stretches {
                least,
                most,
                uneven: most / least,
            }),
            strengths: Some([own.object.strength, own.last_strength]),
            moved: own.previous != own.object.world || own.last_mode != own.object.mode,
            since: [since; 2],
        })
    }

    /// Combines summaries of objects or child tiles. Panics if `list` is empty.
    fn all(list: &[Self]) -> Self {
        let none = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (low, high) = list.iter().fold(none, |(low, high), own| {
            let (center, radius) = (own.sphere.truncate(), own.sphere.w);
            (low.min(center - radius), high.max(center + radius))
        });
        let center = 0.5 * (low + high);
        let radius = list.iter().map(|own| {
            let apart = own.sphere.truncate().distance(center);
            apart + own.sphere.w
        });
        // Expand the radius slightly to account for rounding at the edge.
        let radius = 1.0001 * radius.fold(0., f32::max) + 1e-6 * center.length();

        let mut all = list[0];
        all.sphere = center.extend(radius);
        for own in &list[1..] {
            let both = all.stretches.zip(own.stretches);
            all.stretches = both.map(|(a, b)| Stretches {
                least: a.least.min(b.least),
                most: a.most.max(b.most),
                uneven: a.uneven.max(b.uneven),
            });
            all.strengths = all.strengths.filter(|_| all.strengths == own.strengths);
            all.moved |= own.moved;
            all.since[0] = all.since[0].min(own.since[0]);
            all.since[1] = all.since[1].max(own.since[1]);
        }
        all.stretches = all.stretches.filter(|_| all.sphere.is_finite());
        all
    }
}

/// Objects whose origins share a grid cell and whose look and drawing settings match.
pub struct Tile {
    key: Key,
    /// Number of the enclosing tile one level up, or [`NONE`] at the largest level.
    parent: u32,
    /// Direct child tile numbers in ascending order. Level 0 tiles have no children.
    pub children: Vec<u32>,
    /// Scene slots of all objects in this tile, in arbitrary order.
    pub slots: Vec<u32>,
    pub common: Common,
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
    /// Side length of a level 0 grid cell in world units.
    size: f32,
    levels: u8,
    /// By number. Those without objects are free.
    tiles: Vec<Option<Tile>>,
    free: Vec<u32>,
    numbers: HashMap<Key, u32>,
    /// Top-level tile numbers, where each search starts.
    roots: BTreeSet<u32>,
    /// Each scene slot's level 0 tile number, or [`NONE`] if the slot has no tile.
    homes: Vec<u32>,
    /// Index of each object in its tile's slot list, stored by scene slot and then by level.
    positions: Vec<u32>,
    /// By slot, the object that was there in the last update.
    ids: Vec<Option<ObjectId>>,
    places: Places,
    /// See [`Self::lists`].
    lists: u64,
}

/// Pending changes from one update. A tile number may appear more than once or refer to a
/// removed tile.
struct Touched {
    /// Tile numbers grouped by level, each paired with a flag requesting a new version.
    tiles: Vec<Vec<(u32, bool)>>,
    /// Pairs of tile number and changed slot list index. Ignore indices beyond the updated list.
    positions: Vec<(u32, u32)>,
}

/// Returns a number that no other call returns.
fn new_version() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl Tiles {
    /// Creates `levels` nested grids. The smallest tiles are `size` world units wide. Each
    /// successive level doubles the width.
    ///
    /// Panics unless `size` is finite and positive and `levels` is in `1..=31`.
    pub fn new(size: f32, levels: u8) -> Self {
        assert!(size > 0. && size.is_finite(), "a tile needs a width");
        assert!((1..32).contains(&levels), "there must be 1 to 31 levels");
        Self {
            size,
            levels,
            tiles: vec![],
            free: vec![],
            numbers: HashMap::new(),
            roots: BTreeSet::new(),
            homes: vec![],
            positions: vec![],
            ids: vec![],
            places: Places::default(),
            lists: new_version(),
        }
    }

    /// Changes whenever an object enters or leaves a tile. No other tiles ever have this number.
    pub fn lists(&self) -> u64 {
        self.lists
    }

    /// Updates tile membership for slots in `changed` and `redrawn`. Slots may repeat. Tiles
    /// containing a redrawn object also get a new [`Tile::version`].
    ///
    /// For each drawable object, `about` supplies its world-space bounding sphere and the
    /// [`Place::since`] value for its voxel sizes. Return `None` if the object draws nothing.
    ///
    /// Returns GPU writes as `(position, slot)` pairs in strictly increasing position order.
    pub fn update(
        &mut self,
        scene: &Scene,
        (changed, redrawn): (&[u32], &[u32]),
        about: impl Fn(u32) -> Option<(Vec4, u64)>,
    ) -> Vec<(u32, u32)> {
        self.homes.resize(scene.slots(), NONE);
        let positions = scene.slots() * usize::from(self.levels);
        self.positions.resize(positions, 0);
        self.ids.resize(scene.slots(), None);
        let mut touched = Touched {
            tiles: vec![vec![]; self.levels.into()],
            positions: vec![],
        };

        // Process both lists so a redraw can also change tile membership.
        let mut replaced = false;
        let kept = changed.iter().map(|&slot| (slot, false));
        for (slot, renew) in kept.chain(redrawn.iter().map(|&slot| (slot, true))) {
            // Check the ID even when a replacement object reuses the same slot and tile.
            let id = scene.get(slot).map(|own| own.object.id);
            replaced |= std::mem::replace(&mut self.ids[slot as usize], id) != id;
            let object = scene.get(slot).map(|own| &own.object);
            let object = object.filter(|_| about(slot).is_some());
            let new = object.and_then(|own| Some(Key::new(own, own.look?, self.size)));
            let home = self.homes[slot as usize];
            let old = self.get(home).map(|tile| tile.key);
            if old == new {
                if old.is_some() {
                    touched.tiles[0].push((home, renew));
                }
                continue;
            }
            // Stop at the first shared ancestor. Its slot list already includes the object.
            let same = |&level: &u8| old.map(|key| key.up(level)) == new.map(|key| key.up(level));
            let end = (0..self.levels).find(same).unwrap_or(self.levels);
            if old.is_some() {
                self.leave(slot, end, &mut touched);
            }
            if let Some(key) = new {
                self.join(slot, key, end, &mut touched);
            }
        }
        if replaced || !touched.positions.is_empty() {
            self.lists = new_version();
        }
        self.measure(scene, touched.tiles, about);
        self.list(touched.positions)
    }

    /// Yields each occupied tile and its number across all levels.
    pub fn iter(&self) -> impl Iterator<Item = (u32, &Tile)> {
        let tiles = (0..).zip(&self.tiles);
        tiles.filter_map(|(number, tile)| Some((number, tile.as_ref()?)))
    }

    /// Yields top-level tile numbers in ascending order. Each tiled object belongs to one root.
    pub fn roots(&self) -> impl Iterator<Item = u32> {
        self.roots.iter().copied()
    }

    /// Returns the number of the smallest tile for `slot`, or `None` if the slot has no tile.
    pub fn tile_of(&self, slot: u32) -> Option<u32> {
        let home = self.homes.get(slot as usize);
        home.copied().filter(|&number| number != NONE)
    }

    /// Returns the parent tile number, or `None` for a root or an unknown tile.
    pub fn parent_of(&self, number: u32) -> Option<u32> {
        let parent = self.get(number)?.parent;
        (parent != NONE).then_some(parent)
    }

    /// Returns `None` if no tile has this number.
    pub fn get(&self, number: u32) -> Option<&Tile> {
        self.tiles.get(number as usize)?.as_ref()
    }

    /// Length of the GPU slot list in entries, including spare space.
    pub fn listed(&self) -> u32 {
        self.places.stamp().end
    }

    /// Borrows a tile for editing. Panics if `number` has no tile.
    fn get_mut(&mut self, number: u32) -> &mut Tile {
        let tile = self.tiles[number as usize].as_mut();
        tile.expect("numbers point to tiles")
    }

    /// Returns the tile number for `key`, creating the tile and any missing ancestors as needed.
    fn find(&mut self, key: Key) -> u32 {
        if let Some(&number) = self.numbers.get(&key) {
            return number;
        }
        let parent = if key.level + 1 < self.levels {
            self.find(key.up(1))
        } else {
            NONE
        };
        let tile = Tile {
            key,
            parent,
            children: vec![],
            slots: vec![],
            common: Common {
                sphere: Vec4::ZERO,
                stretches: None,
                strengths: None,
                moved: false,
                since: [0; 2],
            },
            version: 0,
            place: self.places.take(1),
        };
        let number = self.free.pop().unwrap_or(self.tiles.len() as u32);
        if number as usize == self.tiles.len() {
            self.tiles.push(None);
        }
        self.tiles[number as usize] = Some(tile);
        self.numbers.insert(key, number);
        if parent == NONE {
            self.roots.insert(number);
        } else {
            let children = &mut self.get_mut(parent).children;
            let at = children.partition_point(|&other| other < number);
            children.insert(at, number);
        }
        number
    }

    /// Adds `slot` to the smallest tile for `key` and its ancestors in levels `0..end`.
    fn join(&mut self, slot: u32, key: Key, end: u8, touched: &mut Touched) {
        let mut number = self.find(key);
        self.homes[slot as usize] = number;
        for level in 0..end {
            let position = self.position(slot, level);
            let tile = self.get_mut(number);
            let at = tile.slots.len() as u32;
            tile.slots.push(slot);
            let parent = tile.parent;
            self.positions[position] = at;
            touched.tiles[usize::from(level)].push((number, true));
            touched.positions.push((number, at));
            number = parent;
        }
    }

    /// Removes `slot` from levels `0..end` and frees any tiles left empty.
    fn leave(&mut self, slot: u32, end: u8, touched: &mut Touched) {
        let mut number = std::mem::replace(&mut self.homes[slot as usize], NONE);
        for level in 0..end {
            let at = self.positions[self.position(slot, level)];
            let tile = self.get_mut(number);
            tile.slots.swap_remove(at as usize);
            let (moved, parent) = (tile.slots.get(at as usize).copied(), tile.parent);
            let empty = tile.slots.is_empty();
            if let Some(moved) = moved {
                let position = self.position(moved, level);
                self.positions[position] = at;
            }
            touched.tiles[usize::from(level)].push((number, true));
            touched.positions.push((number, at));
            if empty {
                self.remove(number);
            }
            number = parent;
        }
    }

    /// Returns the index in `positions` for this scene slot and tile level.
    fn position(&self, slot: u32, level: u8) -> usize {
        slot as usize * usize::from(self.levels) + usize::from(level)
    }

    /// Unlinks an empty tile and frees its number and GPU space for reuse.
    fn remove(&mut self, number: u32) {
        let tile = self.tiles[number as usize].take();
        let tile = tile.expect("numbers point to tiles");
        self.numbers.remove(&tile.key);
        self.places.give(tile.place);
        self.free.push(number);
        if tile.parent == NONE {
            self.roots.remove(&number);
        } else {
            let siblings = &mut self.get_mut(tile.parent).children;
            siblings.retain(|&other| other != number);
        }
    }

    /// Recomputes summaries from the smallest changed tiles up to their ancestors. Propagates
    /// version changes even when the summary stays the same.
    fn measure(
        &mut self,
        scene: &Scene,
        mut touched: Vec<Vec<(u32, bool)>>,
        about: impl Fn(u32) -> Option<(Vec4, u64)>,
    ) {
        for level in 0..self.levels {
            let mut own = std::mem::take(&mut touched[usize::from(level)]);
            own.sort_unstable();
            own.dedup_by(|next, kept| {
                let same = next.0 == kept.0;
                kept.1 |= same && next.1;
                same
            });
            for (number, renew) in own {
                // A removed tile's number may now belong to a tile at another level.
                let tile = self.get(number).filter(|tile| tile.key.level == level);
                let Some(tile) = tile else { continue };
                let parts: Vec<_> = if level == 0 {
                    let slots = tile.slots.iter();
                    let known = slots.filter_map(|&slot| Common::one(scene, slot, about(slot)?));
                    known.collect()
                } else {
                    let children = tile.children.iter();
                    let children = children.filter_map(|&child| self.get(child));
                    children.map(|child| child.common).collect()
                };
                let common = Common::all(&parts);
                if !renew && common == tile.common {
                    continue;
                }

                let tile = self.get_mut(number);
                tile.common = common;
                if renew {
                    tile.version = new_version();
                }
                if tile.parent != NONE {
                    touched[usize::from(level) + 1].push((tile.parent, renew));
                }
            }
        }
    }

    /// Converts changed `(tile number, local index)` pairs into GPU writes for [`Self::update`].
    /// If a list moves, write all its slots at the new location.
    fn list(&mut self, mut touched: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
        touched.sort_unstable();
        touched.dedup();
        let mut changed = vec![];
        for own in touched.chunk_by(|a, b| a.0 == b.0) {
            let tile = &mut self.tiles[own[0].0 as usize];
            let Some(tile) = tile else { continue };
            // Shrink only when at most a quarter full to avoid reallocating on small changes.
            let (count, room) = (tile.slots.len() as u32, tile.place.parts());
            if count > room || 4 * count <= room {
                let place = self.places.take(count.next_power_of_two());
                self.places.give(std::mem::replace(&mut tile.place, place));
                changed.extend((tile.first()..).zip(tile.slots.iter().copied()));
                continue;
            }
            changed.extend(own.iter().filter_map(|&(_, at)| {
                let slot = tile.slots.get(at as usize)?;
                Some((tile.first() + at, *slot))
            }));
        }
        changed.sort_unstable();
        changed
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

    /// Tracks a CPU copy of the GPU slot list so tests can check each update.
    struct Listed {
        tiles: Tiles,
        list: Vec<u32>,
    }

    impl Listed {
        fn new(levels: u8) -> Self {
            let tiles = Tiles::new(10., levels);
            Self {
                tiles,
                list: vec![],
            }
        }

        /// Treats objects with look 0 as spheres of radius one and skips other looks. Returns
        /// the tile numbers whose lists received writes, in ascending order.
        fn update(&mut self, scene: &mut Scene) -> Vec<u32> {
            scene.advance();
            let about = |slot| {
                let own = scene.get(slot)?;
                let center = own.object.world.w_axis.truncate();
                (own.object.look == Some(0)).then(|| (center.extend(1.), own.born))
            };
            let slots = (scene.changed(), scene.redrawn());
            let changed = self.tiles.update(scene, slots, about);
            assert!(changed.windows(2).all(|pair| pair[0].0 < pair[1].0));
            self.list.resize(self.tiles.listed() as usize, NONE);
            for &(at, slot) in &changed {
                self.list[at as usize] = slot;
            }
            self.check(scene);

            let written = |tile: &Tile| {
                let range = tile.first()..tile.first() + tile.slots.len() as u32;
                changed.iter().any(|(at, _)| range.contains(at))
            };
            let tiles = self.tiles.iter().filter(|(_, tile)| written(tile));
            tiles.map(|(number, _)| number).collect()
        }

        /// Checks that each drawable object belongs to exactly one tile per level, fits inside
        /// each bounding sphere and appears in the matching GPU list.
        fn check(&self, scene: &Scene) {
            let tiles = &self.tiles;
            let levels = usize::from(tiles.levels);
            let mut found = vec![0; scene.slots() * levels];
            let mut ranges = vec![];
            for (number, tile) in tiles.iter() {
                assert!(!tile.slots.is_empty());
                let level = tile.key.level;
                let common = &tile.common;
                let mut moved = false;
                let (mut least, mut most) = (f32::INFINITY, 0f32);
                let mut strengths = vec![];
                for (at, &slot) in (0..).zip(&tile.slots) {
                    let own = scene.get(slot).unwrap();
                    moved |= own.previous != own.object.world;
                    assert!((common.since[0]..=common.since[1]).contains(&own.born));
                    let object = own.object;
                    assert!(tile.key == Key::new(&object, 0, tiles.size).up(level));
                    let position = tiles.position(slot, level);
                    assert_eq!(tiles.positions[position], at);
                    let apart = object.world.w_axis.truncate() - common.sphere.truncate();
                    assert!(apart.length() + 1. <= common.sphere.w);
                    // Uniform scaling lets us measure just the X axis.
                    let scale = object.world.x_axis.length();
                    (least, most) = (least.min(scale), most.max(scale));
                    strengths.push([object.strength, own.last_strength]);
                    found[position] += 1;
                    if level == 0 {
                        assert_eq!(tiles.tile_of(slot), Some(number));
                    }
                }
                assert_eq!(common.moved, moved);
                let alike = strengths.iter().all(|own| *own == strengths[0]);
                assert_eq!(common.strengths, alike.then_some(strengths[0]));
                if let Some(own) = common.stretches {
                    assert!(own.least <= 1.001 * least && 1.001 * own.most >= most);
                }

                // Together, the children must account for every parent slot exactly once.
                let mut inside: Vec<u32> = vec![];
                for &child in &tile.children {
                    assert_eq!(tiles.parent_of(child), Some(number));
                    inside.extend(&tiles.get(child).unwrap().slots);
                }
                if level > 0 {
                    let mut slots = tile.slots.clone();
                    slots.sort_unstable();
                    inside.sort_unstable();
                    assert_eq!(inside, slots);
                    assert!(tile.children.is_sorted());
                }
                let root = usize::from(level) + 1 == levels;
                assert_eq!(tiles.parent_of(number).is_none(), root);
                assert_eq!(tiles.roots().any(|own| own == number), root);

                let (first, count) = (tile.first(), tile.slots.len());
                assert!(tile.place.parts() as usize >= count);
                assert_eq!(self.list[first as usize..][..count], tile.slots);
                ranges.push(first..first + tile.place.parts());
            }
            for (i, &found) in found.iter().enumerate() {
                let slot = (i / levels) as u32;
                let look = scene.get(slot).and_then(|own| own.object.look);
                assert_eq!(found, u32::from(look == Some(0)), "slot {slot}");
            }
            ranges.sort_by_key(|own| own.start);
            assert!(ranges.windows(2).all(|pair| pair[0].end <= pair[1].start));
            assert!(ranges.last().is_none_or(|own| own.end <= tiles.listed()));
        }

        fn slots(&self, number: u32) -> Vec<u32> {
            self.tiles.get(number).unwrap().slots.clone()
        }

        fn versions(&self) -> Vec<u64> {
            self.tiles.iter().map(|(_, tile)| tile.version).collect()
        }
    }

    #[test]
    fn objects_that_are_close_and_alike_share_a_tile() {
        let (mut tiles, mut scene) = (Listed::new(1), Scene::default());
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
        assert_eq!(tiles.update(&mut scene), [0, 1, 2, 3]);
        assert_eq!(tiles.slots(0), [0, 1]);
        assert_eq!(tiles.slots(1), [2]);

        // An unchanged scene needs no list writes or new tile versions.
        let old = tiles.versions();
        assert_eq!(tiles.update(&mut scene), [0; 0]);
        assert_eq!(tiles.versions(), old);

        // Moving within a tile changes its version without rewriting its list. The version
        // changes again when the object stops moving in the next frame.
        for _ in 0..2 {
            let old = tiles.versions();
            scene.edit(ObjectId(1), |own| own.world.w_axis.x = 8.);
            assert_eq!(tiles.update(&mut scene), [0; 0]);
            let new = tiles.versions();
            assert!(new[0] != old[0] && new[1..] == old[1..]);
        }

        // Cached shadows ignore strength, so changing it should preserve tile versions.
        let old = tiles.versions();
        let strengths = |tiles: &Listed| tiles.tiles.get(0).unwrap().common.strengths;
        scene.edit(ObjectId(1), |own| own.strength = 0.5);
        for expected in [None, None, None] {
            assert_eq!(tiles.update(&mut scene), [0; 0]);
            assert_eq!(strengths(&tiles), expected);
        }
        scene.edit(ObjectId(0), |own| own.strength = 0.5);
        for expected in [None, Some([0.5; 2])] {
            tiles.update(&mut scene);
            assert_eq!(strengths(&tiles), expected);
        }
        assert_eq!(tiles.versions(), old);

        // Moving the last object out of tile 1 should remove that tile.
        scene.edit(ObjectId(2), |own| own.world.w_axis.x = 3.);
        assert_eq!(tiles.update(&mut scene), [0]);
        assert_eq!(tiles.slots(0), [0, 1, 2]);
        assert!(tiles.tiles.get(1).is_none());
        scene.remove(ObjectId(0));
        assert_eq!(tiles.update(&mut scene), [0]);
        assert_eq!(tiles.slots(0), [2, 1]);
    }

    #[test]
    fn small_tiles_lie_within_larger_ones() {
        let (mut tiles, mut scene) = (Listed::new(3), Scene::default());
        // Place objects on either side of the 10, 20 and 40 unit tile boundaries.
        for (id, x) in [(0, 1.), (1, 2.), (2, 11.), (3, 21.), (4, 41.)] {
            scene.insert(object(id, x));
        }
        tiles.update(&mut scene);
        // Follow the object's parent tiles from level 0 to the root.
        let around = |tiles: &Listed, slot| {
            let home = tiles.tiles.tile_of(slot);
            let all = std::iter::successors(home, |&own| tiles.tiles.parent_of(own));
            all.collect::<Vec<_>>()
        };
        let lists = |tiles: &Listed, slot| {
            let own = around(tiles, slot).into_iter();
            own.map(|number| tiles.slots(number)).collect::<Vec<_>>()
        };
        let expected = [vec![0, 1], vec![0, 1, 2], vec![0, 1, 2, 3]];
        assert_eq!(lists(&tiles, 0), expected);
        assert_eq!(lists(&tiles, 4), [[4]; 3]);
        assert_eq!(tiles.tiles.roots().count(), 2);

        // Only tiles containing the moving object should get new versions.
        let version = |tiles: &Listed, number| tiles.tiles.get(number).unwrap().version;
        let others = [around(&tiles, 0)[0], around(&tiles, 4)[2]];
        let all = around(&tiles, 2);
        let old = [&all[..], &others].map(|own| own.iter().map(|&n| version(&tiles, n)).collect());
        let [old, old_others]: [Vec<_>; 2] = old;
        scene.edit(ObjectId(2), |own| own.world.w_axis.x = 12.);
        assert_eq!(tiles.update(&mut scene), [0; 0]);
        assert!(
            all.iter()
                .zip(old)
                .all(|(&n, old)| version(&tiles, n) != old)
        );
        assert!(
            others
                .iter()
                .zip(old_others)
                .all(|(&n, old)| version(&tiles, n) == old)
        );

        // Moving between siblings leaves their shared ancestors' slot lists unchanged.
        let written = tiles.update(&mut scene);
        assert_eq!(written, [0; 0]);
        scene.edit(ObjectId(1), |own| own.world.w_axis.x = 13.);
        assert_eq!(tiles.update(&mut scene), [around(&tiles, 2)[0]]);
        let expected = [vec![2, 1], vec![0, 1, 2], vec![0, 1, 2, 3]];
        assert_eq!(lists(&tiles, 1), expected);

        // A zero scale on two axes invalidates stretch bounds in every tile containing object 3.
        scene.edit(ObjectId(3), |own| own.world = Mat4::from_scale(Vec3::X));
        tiles.update(&mut scene);
        let known = |tiles: &Listed, slot| {
            let own = around(tiles, slot).into_iter();
            let own = own.map(|n| tiles.tiles.get(n).unwrap().common.stretches.is_some());
            own.collect::<Vec<_>>()
        };
        assert_eq!(known(&tiles, 1), [true, false, false]);
    }

    #[test]
    fn tiles_know_how_much_their_objects_are_stretched() {
        let (mut tiles, mut scene) = (Tiles::new(10., 2), Scene::default());
        let scales = [Vec3::ONE, Vec3::new(2., 3., 2.), Vec3::splat(0.5)];
        // Only the parent tile includes all three scales.
        for (id, (scale, x)) in (0..).zip(scales.into_iter().zip([0., 0., 11.])) {
            let place = Vec3::new(x, 0., 0.);
            scene.insert(Object {
                world: Mat4::from_translation(place) * Mat4::from_scale(scale),
                ..object(id, 0.)
            });
        }
        let update = |tiles: &mut Tiles, scene: &mut Scene| {
            scene.advance();
            let about = |slot| {
                let place = scene.get(slot)?.object.world.w_axis.truncate();
                Some((place.extend(1.), 0))
            };
            tiles.update(scene, (scene.changed(), scene.redrawn()), about);
            let root = tiles.roots().next().unwrap();
            let small = tiles.tile_of(0).unwrap();
            [small, root].map(|own| tiles.get(own).unwrap().common.stretches)
        };
        for (own, expected) in update(&mut tiles, &mut scene)
            .into_iter()
            .zip([[1., 3., 1.5], [0.5, 3., 1.5]])
        {
            let own = own.unwrap();
            let own = [own.least, own.most, own.uneven];
            assert!(own.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5));
        }

        // A noninvertible transform invalidates stretch bounds at both levels.
        scene.edit(ObjectId(1), |own| own.world = Mat4::from_scale(Vec3::X));
        assert_eq!(update(&mut tiles, &mut scene), [None; 2]);
    }

    #[test]
    fn tiles_stay_right_through_many_changes() {
        for levels in [1, 2, 4] {
            let (mut tiles, mut scene) = (Listed::new(levels), Scene::default());
            let mut random = 1u32;
            let mut next = |most: u32| {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                (random >> 16) % most
            };
            for _ in 0..300 {
                for _ in 0..next(20) {
                    let id = ObjectId(next(200).into());
                    let mut own = object(id.0, next(120) as f32 - 60.);
                    let scale = Mat4::from_scale(Vec3::splat(1. + next(3) as f32));
                    own.world *= scale;
                    own.strength = if next(10) == 0 { 1. } else { 0. };
                    match next(4) {
                        0 => drop(scene.remove(id)),
                        1 => {
                            own.look = Some(next(2) as usize);
                            scene.insert(own);
                        }
                        _ => scene.insert(own),
                    }
                }
                tiles.update(&mut scene);
            }
            for id in 0..200 {
                scene.remove(ObjectId(id));
            }
            tiles.update(&mut scene);
            let tiles = tiles.tiles;
            assert_eq!((tiles.iter().count(), tiles.listed()), (0, 0));
            assert_eq!(tiles.roots().count(), 0);
        }
    }
}

//! A far mesh replaces a group of objects at a distance. Track which level 0 tiles it
//! covers in full and which objects need individual handling.
use super::{
    ids::{GroupId, Key, ObjectId},
    scene::Scene,
    tiles::Tiles,
};
use std::collections::HashMap;

/// The objects that a ready far mesh stands for.
#[derive(Debug, Default, PartialEq)]
pub struct Cover {
    /// Numbers of level 0 tiles covered entirely by this far mesh, in ascending order.
    pub tiles: Vec<u32>,
    /// All other objects, whether or not they still exist.
    pub others: Vec<Key>,
}

/// What this depends on. It stays the same while nothing here changes.
#[derive(Debug, Default, PartialEq)]
struct State {
    scene: u64,
    lists: u64,
    /// The model of each look.
    models: Vec<Option<u64>>,
    /// One number per ready far mesh. A new mesh always gets a new one.
    meshes: Vec<(GroupId, u64)>,
}

/// Which far meshes stand for the objects of a scene.
#[derive(Default)]
pub struct Covers {
    state: State,
    /// Tracks tiles containing at least one object in a ready far mesh. Only a level 0 tile
    /// covered entirely by a single mesh gets `true`.
    tiles: HashMap<u32, bool>,
    groups: HashMap<GroupId, Cover>,
}

impl Covers {
    /// Pass the model of each look, and for each ready far mesh its number and members. Those must
    /// be sorted.
    pub fn update<'a, M: Iterator<Item = Key>>(
        &mut self,
        (scene, tiles): (&Scene, &Tiles),
        models: Vec<Option<u64>>,
        ready: impl Iterator<Item = (GroupId, u64, M)> + Clone + 'a,
    ) {
        let state = State {
            scene: scene.id(),
            lists: tiles.lists(),
            models,
            meshes: ready.clone().map(|(id, number, _)| (id, number)).collect(),
        };
        if self.state == state {
            return;
        }
        self.state = state;
        (self.tiles, self.groups) = Default::default();

        // The tile of an object that still has the model in the far mesh.
        let models = &self.state.models;
        let home = |(id, model): Key| {
            let slot = scene.slot(id)?;
            let look = scene.get(slot)?.object.look?;
            let same = models.get(look).copied().flatten() == Some(model);
            tiles.tile_of(slot).filter(|_| same)
        };
        // The group of each tile and how many objects belong to it, or `None` for several groups.
        let mut found: HashMap<u32, Option<(GroupId, usize)>> = HashMap::new();
        let mut members = vec![];
        for (group, _, keys) in ready {
            let start = members.len();
            for key in keys {
                // Count nothing twice, or a tile could seem to be complete.
                if members[start..]
                    .last()
                    .is_some_and(|last: &(_, Key, _)| last.1 == key)
                {
                    continue;
                }
                let tile = home(key);
                members.push((group, key, tile));
                let Some(tile) = tile else { continue };
                let own = found.entry(tile).or_insert(Some((group, 0)));
                *own = own.filter(|own| own.0 == group);
                if let Some((_, count)) = own {
                    *count += 1;
                }
            }
        }
        for (tile, own) in found {
            let slots = tiles.get(tile).map(|tile| tile.slots.len());
            let whole = own.filter(|own| Some(own.1) == slots);
            if let Some((group, _)) = whole {
                self.groups.entry(group).or_default().tiles.push(tile);
            }
            self.tiles.insert(tile, whole.is_some());
            let mut around = tiles.parent_of(tile);
            while let Some(number) = around
                && self.tiles.insert(number, false).is_none()
            {
                around = tiles.parent_of(number);
            }
        }
        for (group, key, tile) in members {
            let own = self.groups.entry(group).or_default();
            if !tile.is_some_and(|tile| self.tiles[&tile]) {
                own.others.push(key);
            }
        }
        for own in self.groups.values_mut() {
            own.tiles.sort_unstable();
        }
    }

    /// Returns `None` if the group has no far mesh yet.
    pub fn of(&self, group: GroupId) -> Option<&Cover> {
        self.groups.get(&group)
    }

    /// Returns whether to check smaller tiles or individual objects. A parent tile must split if
    /// any object belongs to a far mesh. A level 0 tile splits only for partial coverage or
    /// multiple meshes.
    pub fn splits(&self, tile: u32) -> bool {
        self.tiles.get(&tile) == Some(&false)
    }

    /// True if a mesh for distant objects includes any object in this tile.
    pub fn touches(&self, tile: u32) -> bool {
        self.tiles.contains_key(&tile)
    }
}

/// The keys of the objects in a tile.
pub fn keys<'a>(
    scene: &'a Scene,
    slots: &'a [u32],
    model: u64,
) -> impl Iterator<Item = Key> + use<'a> {
    let ids = slots.iter().filter_map(|&slot| scene.get(slot));
    ids.map(move |own| -> (ObjectId, u64) { (own.object.id, model) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::frame::Object;
    use glam::{Mat4, Vec3, Vec4};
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

    #[test]
    fn only_tiles_with_all_objects_in_one_far_mesh_stay_together() {
        let (mut tiles, mut scene, mut covers) =
            (Tiles::new(10., 3), Scene::default(), Covers::default());
        for (id, x) in [(0, 1.), (1, 2.), (2, 11.), (3, 12.), (4, 21.), (5, 22.)] {
            scene.insert(object(id, x));
        }
        let group = |number: u64| GroupId(number);
        let mut update = |scene: &mut Scene, model: u64, meshes: &[(u64, u64, &[u64])]| {
            scene.advance();
            let about = |slot| {
                let place = scene.get(slot)?.object.world.w_axis.truncate();
                Some((Vec4::from((place, 1.)), 0))
            };
            tiles.update(scene, (scene.changed(), scene.redrawn()), about);
            let ready = meshes.iter().map(|&(id, number, members)| {
                let keys = members.iter().map(|&id| (ObjectId(id), 7));
                (group(id), number, keys)
            });
            covers.update((scene, &tiles), vec![Some(model)], ready);
            let own = |id: u64| {
                let cover = covers.of(group(id))?;
                let mut whole = vec![];
                for &tile in &cover.tiles {
                    assert!(!covers.splits(tile));
                    // Both ancestors must split so the renderer reaches the covered tile.
                    let around = tiles.parent_of(tile).unwrap();
                    assert!(covers.splits(around));
                    assert!(covers.splits(tiles.parent_of(around).unwrap()));
                    let slots = &tiles.get(tile).unwrap().slots;
                    whole.extend(keys(scene, slots, 7).map(|key| key.0.0));
                }
                whole.sort_unstable();
                let others = cover.others.iter().map(|key| key.0.0).collect::<Vec<_>>();
                Some((whole, others))
            };
            (own(1), own(2))
        };
        let some = |whole: &[u64], others: &[u64]| Some((whole.to_vec(), others.to_vec()));

        assert_eq!(update(&mut scene, 7, &[]), (None, None));
        // The third tile has another object too.
        let meshes: &[(u64, u64, &[u64])] = &[(1, 1, &[0, 1, 2, 3, 4])];
        assert_eq!(update(&mut scene, 7, meshes).0, some(&[0, 1, 2, 3], &[4]));
        // Two meshes share the second tile.
        let meshes: &[(u64, u64, &[u64])] = &[(1, 2, &[0, 1, 2]), (2, 3, &[3, 4, 5])];
        let expected = (some(&[0, 1], &[2]), some(&[4, 5], &[3]));
        assert_eq!(update(&mut scene, 7, meshes), expected);
        // A repeated member doesn't make up for a missing one.
        assert_eq!(update(&mut scene, 7, &[(1, 4, &[0, 0])]).0, some(&[], &[0]));

        // Members that are gone, moved elsewhere or have another model still count.
        let meshes: &[(u64, u64, &[u64])] = &[(1, 5, &[0, 1, 2, 3])];
        assert_eq!(update(&mut scene, 7, meshes).0, some(&[0, 1, 2, 3], &[]));
        // Another object takes the slot of a member and stays in its tile.
        scene.remove(ObjectId(0));
        scene.insert(object(6, 1.));
        assert_eq!(update(&mut scene, 7, meshes).0, some(&[2, 3], &[0, 1]));
        scene.remove(ObjectId(6));
        scene.insert(object(0, 1.));
        assert_eq!(update(&mut scene, 7, meshes).0, some(&[0, 1, 2, 3], &[]));
        scene.edit(ObjectId(5), |own| own.world.w_axis.x = 3.);
        assert_eq!(update(&mut scene, 7, meshes).0, some(&[2, 3], &[0, 1]));
        scene.remove(ObjectId(3));
        assert_eq!(update(&mut scene, 7, meshes).0, some(&[2], &[0, 1, 3]));
        assert_eq!(update(&mut scene, 8, meshes).0, some(&[], &[0, 1, 2, 3]));
    }
}

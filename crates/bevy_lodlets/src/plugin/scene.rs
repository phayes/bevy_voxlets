//! Keeps the app's models in the render world from frame to frame. Only entities that change cost
//! any time, apart from Bevy's own search for them.
use super::{
    HandoffMode, Id, LodDrawSettings, LodFarGroup, LodModelSettings, LodQuality,
    materials::MaterialSet,
};
use bevy::{
    ecs::entity::{EntityHashMap, EntityIndexSet},
    prelude::*,
};
use lodlets_wgpu::draw::{self, Object, ObjectId};
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    hash::Hash,
};

/// A visible model.
#[derive(Clone, Debug)]
pub(super) struct Placed {
    pub id: Id,
    pub world: Mat4,
    pub shadows: bool,
    pub error_scale: f32,
    pub voxel_scale: f32,
    pub mode: HandoffMode,
    pub seed: u32,
    pub custom: [u32; 2],
    /// The reach and strength of its [`LodMovement`](super::LodMovement), or zeros.
    pub movement: [f32; 2],
    /// Entity holding this model's optional far group.
    pub group: Option<Entity>,
}

/// Which materials a model has, as numbers in [`Scene::sets`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Dress {
    /// `None` until they exist.
    wanted: Option<usize>,
    /// The last ones that were ready for this entity and asset.
    worn: Option<usize>,
    /// The ones to draw with, which is one of the two above.
    drawn: Option<usize>,
}

/// Models, transforms, groups and settings from the main world.
#[derive(Resource, Default)]
pub(super) struct Scene {
    objects: EntityHashMap<(Placed, Dress)>,
    /// The different sets of materials in use. Their numbers are also those of the looks.
    pub sets: Sets<MaterialSet>,
    /// For each set, why the model's meshes can't be drawn with it.
    pub lacks: Vec<Option<String>>,
    /// Entities whose wanted materials were never ready.
    unsettled: HashSet<Entity>,
    /// How many models of each asset have no materials yet.
    bare: HashMap<Id, usize>,
    /// Entities that belong to a far group.
    members: BTreeSet<Entity>,
    /// Entities that changed since [`Kept::update`], in order.
    touched: EntityIndexSet,
    pub groups: HashMap<Entity, LodFarGroup>,
    pub settings: LodModelSettings,
    pub quality: LodQuality,
    pub drawing: LodDrawSettings,
}

/// Whether a model's materials can be drawn.
pub(super) enum Ready {
    Yes,
    Later,
    Never,
}

pub(super) fn object_id(entity: Entity) -> ObjectId {
    ObjectId(entity.to_bits())
}

impl Scene {
    /// Adds a model or replaces the one of the same entity. Its old materials stay in use until
    /// the new ones are ready.
    pub fn insert(&mut self, entity: Entity, placed: Placed, set: Option<MaterialSet>) {
        // Take what the new one needs first, so that a set in use keeps its number.
        let wanted = set.map(|set| self.sets.take(set));
        let old = self.objects.get(&entity);
        let old = old.filter(|(old, _)| old.id == placed.id && wanted.is_some());
        let worn = old.and_then(|(_, dress)| dress.worn);
        if let Some(worn) = worn {
            self.sets.hold(worn);
        }
        self.remove(entity);
        if wanted.is_none() {
            *self.bare.entry(placed.id).or_default() += 1;
        } else if wanted != worn {
            self.unsettled.insert(entity);
        }
        if placed.group.is_some() {
            self.members.insert(entity);
        }
        let mut dress = Dress {
            wanted,
            worn,
            drawn: None,
        };
        self.sets.redraw(&mut dress.drawn, wanted);
        self.touched.insert(entity);
        self.objects.insert(entity, (placed, dress));
    }

    /// Does nothing if the entity has no model.
    pub fn remove(&mut self, entity: Entity) {
        let Some((placed, mut dress)) = self.objects.remove(&entity) else {
            return;
        };
        self.touched.insert(entity);
        self.unsettled.remove(&entity);
        self.members.remove(&entity);
        self.sets.redraw(&mut dress.drawn, None);
        for number in [dress.wanted, dress.worn].into_iter().flatten() {
            self.sets.release(number);
        }
        if dress.wanted.is_none()
            && let Some(count) = self.bare.get_mut(&placed.id)
        {
            *count -= 1;
            if *count == 0 {
                self.bare.remove(&placed.id);
            }
        }
    }

    /// Picks what to draw for models with new materials. Until those are ready, the old ones
    /// stay. `ready` gets the number of a set.
    pub fn settle(&mut self, ready: impl Fn(usize) -> Ready) {
        let (objects, sets) = (&mut self.objects, &mut self.sets);
        self.unsettled.retain(|entity| {
            let Some((_, dress)) = objects.get_mut(entity) else {
                return false;
            };
            let Some(wanted) = dress.wanted else {
                return false;
            };
            let old = dress.worn.filter(|&worn| matches!(ready(worn), Ready::Yes));
            let (drawn, stays) = match ready(wanted) {
                Ready::Yes => (wanted, false),
                Ready::Later => (old.unwrap_or(wanted), true),
                Ready::Never => (wanted, true),
            };
            if dress.drawn != Some(drawn) {
                sets.redraw(&mut dress.drawn, Some(drawn));
                self.touched.insert(*entity);
            }
            if !stays && dress.worn != Some(wanted) {
                sets.hold(wanted);
                if let Some(old) = dress.worn.replace(wanted) {
                    sets.release(old);
                }
            }
            stays
        });
    }

    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    pub fn entities(&self) -> impl Iterator<Item = Entity> {
        self.objects.keys().copied()
    }

    /// Assets with models that have no materials yet.
    pub fn bare(&self) -> impl Iterator<Item = Id> {
        self.bare.keys().copied()
    }

    /// The models that belong to a far group.
    pub fn members(&self) -> impl Iterator<Item = (Entity, &Placed)> {
        let members = self.members.iter();
        members.filter_map(|&entity| Some((entity, &self.objects.get(&entity)?.0)))
    }
}

/// The objects that cameras draw, kept from frame to frame.
#[derive(Default)]
pub(super) struct Kept {
    pub scene: draw::Scene,
    /// The model of each object in the scene.
    ids: HashMap<ObjectId, Id>,
}

impl Kept {
    /// Passes on what changed, once per frame.
    pub fn update(&mut self, scene: &mut Scene) {
        for entity in scene.touched.drain(..) {
            let id = object_id(entity);
            let Some((object, dress)) = scene.objects.get(&entity) else {
                self.scene.remove(id);
                self.ids.remove(&id);
                continue;
            };
            // Another model starts without the old one's motion.
            let old = self.ids.insert(id, object.id);
            if old.is_some_and(|old| old != object.id) {
                self.scene.remove(id);
            }
            // Keep objects without materials too, so that their motion is right from the start.
            self.scene.insert(Object {
                id,
                look: dress.drawn,
                world: object.world,
                mode: object.mode,
                seed: object.seed,
                shadows: object.shadows,
                error_scale: object.error_scale,
                voxel_scale: object.voxel_scale,
                reach: object.movement[0],
                strength: object.movement[1],
                custom: object.custom,
            });
        }
        self.scene.advance();
    }
}

/// Values that several objects share. Each has a number for as long as something holds it.
pub(super) struct Sets<T> {
    all: Vec<Option<Shared<T>>>,
    numbers: HashMap<T, usize>,
    free: BTreeSet<usize>,
}

struct Shared<T> {
    value: T,
    holds: usize,
    /// How many objects are drawn with it.
    drawn: usize,
}

impl<T> Default for Sets<T> {
    fn default() -> Self {
        Self {
            all: vec![],
            numbers: HashMap::new(),
            free: BTreeSet::new(),
        }
    }
}

impl<T: Clone + Eq + Hash> Sets<T> {
    /// Holds a value and returns its number.
    fn take(&mut self, value: T) -> usize {
        if let Some(&number) = self.numbers.get(&value) {
            self.hold(number);
            return number;
        }
        let number = self.free.pop_first().unwrap_or(self.all.len());
        if number == self.all.len() {
            self.all.push(None);
        }
        self.numbers.insert(value.clone(), number);
        self.all[number] = Some(Shared {
            value,
            holds: 1,
            drawn: 0,
        });
        number
    }

    fn used(&mut self, number: usize) -> &mut Shared<T> {
        self.all[number].as_mut().expect("something holds it")
    }

    fn hold(&mut self, number: usize) {
        self.used(number).holds += 1;
    }

    /// Undoes one [`Self::take`] or [`Self::hold`].
    fn release(&mut self, number: usize) {
        let own = self.used(number);
        own.holds -= 1;
        if own.holds == 0 {
            debug_assert_eq!(own.drawn, 0);
            if let Some(own) = self.all[number].take() {
                self.numbers.remove(&own.value);
            }
            self.free.insert(number);
        }
    }

    /// Changes what one object is drawn with.
    fn redraw(&mut self, drawn: &mut Option<usize>, new: Option<usize>) {
        if let Some(old) = std::mem::replace(drawn, new) {
            self.used(old).drawn -= 1;
        }
        if let Some(new) = new {
            self.used(new).drawn += 1;
        }
    }

    /// All numbers are smaller than this.
    pub fn end(&self) -> usize {
        self.all.len()
    }

    /// All values with their numbers.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &T)> {
        let all = self.all.iter().enumerate();
        all.filter_map(|(number, own)| Some((number, &own.as_ref()?.value)))
    }

    /// Those that something is drawn with, and how many objects that is.
    pub fn drawn(&self) -> impl Iterator<Item = (usize, &T, usize)> {
        let all = self.all.iter().enumerate();
        let all = all.filter_map(|(number, own)| Some((number, own.as_ref()?)));
        all.filter(|(_, own)| own.drawn > 0)
            .map(|(number, own)| (number, &own.value, own.drawn))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sets_keep_their_numbers_while_they_are_used() {
        let mut sets = Sets::default();
        let numbers = ["a", "b", "a", "c"].map(|own| sets.take(own));
        assert_eq!(numbers, [0, 1, 0, 2]);
        let mut drawn = None;
        sets.redraw(&mut drawn, Some(0));
        assert_eq!(sets.drawn().collect::<Vec<_>>(), [(0, &"a", 1)]);

        // Only the last holder frees a number, and the lowest free one is used again.
        sets.release(0);
        sets.release(2);
        sets.release(1);
        assert_eq!(sets.iter().collect::<Vec<_>>(), [(0, &"a")]);
        assert_eq!([sets.take("d"), sets.take("a")], [1, 0]);
        sets.redraw(&mut drawn, Some(1));
        assert_eq!(sets.drawn().collect::<Vec<_>>(), [(1, &"d", 1)]);
        assert_eq!(sets.end(), 3);
    }
}

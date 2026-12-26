//! Remembers how much space each object takes up, to find those in view quickly.
use super::{
    frame::Object,
    scene::Scene,
    view::{Frustum, Seen, stretch},
};
use glam::{Mat3A, Mat4, Vec3, Vec4};

/// What [`Bounds`] needs to know about a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// The spheres around the model's triangles and around its voxels, in its own space.
    pub spheres: [(Vec3, f32); 2],
}

/// The sphere of a slot that draws nothing. No view sees it.
const NOTHING: Vec4 = Vec4::new(0., 0., 0., f32::NEG_INFINITY);

/// A sphere around each object of a scene, in world space.
#[derive(Default)]
pub struct Bounds {
    /// By slot, with the radius in W.
    spheres: Vec<Vec4>,
    /// The shape of each look.
    looks: Vec<Option<Shape>>,
}

impl Bounds {
    /// Follows a scene. Pass the shape of each look, or `None` for those that draw nothing. `last`
    /// is the frame of the scene in the previous call. This is quick if little has changed since.
    ///
    /// Returns the slots with other spheres than before, in increasing order.
    pub fn update(
        &mut self,
        scene: &Scene,
        last: Option<u64>,
        looks: &[Option<Shape>],
    ) -> Vec<u32> {
        let known = looks == self.looks;
        let last = last.filter(|_| known);
        if last == Some(scene.frame()) {
            return vec![];
        }
        let measure = |slot: u32| {
            let object = &scene.get(slot)?.object;
            let shape = looks[object.look?].as_ref()?;
            Some(around(object, shape))
        };
        self.spheres.resize(scene.slots(), NOTHING);
        let mut set = |slot: &u32| {
            let new = measure(*slot).unwrap_or(NOTHING);
            std::mem::replace(&mut self.spheres[*slot as usize], new) != new
        };
        let changed = if last.is_some_and(|last| last + 1 == scene.frame()) {
            let slots = scene.changed().iter().copied();
            slots.filter(&mut set).collect()
        } else {
            (0..scene.slots() as u32).filter(&mut set).collect()
        };
        if !known {
            self.looks = looks.to_vec();
        }
        changed
    }

    /// The sphere around an object, or `None` if it draws nothing.
    pub fn of(&self, slot: u32) -> Option<Vec4> {
        let sphere = self.spheres.get(slot as usize);
        sphere.copied().filter(|&sphere| sphere != NOTHING)
    }

    /// Which of these views might see the object in a slot.
    pub fn seen(&self, views: &[Frustum], slot: u32) -> Seen {
        Seen::new(views, self.of(slot).unwrap_or(NOTHING))
    }

    /// Returns views that could see `object` at the given world transform. If its current shape
    /// is unavailable, include all views because the object may have been visible last frame.
    pub fn seen_at(&self, views: &[Frustum], object: &Object, world: Mat4) -> Seen {
        let shape = object.look.and_then(|look| self.looks[look]);
        shape.map_or(Seen::ALL, |shape| {
            Seen::new(views, around(&Object { world, ..*object }, &shape))
        })
    }
}

/// Encloses an object in world space, wherever a shader may move its vertices.
fn around(object: &Object, shape: &Shape) -> Vec4 {
    let most = stretch(Mat3A::from_mat4(object.world));
    let away = object.world.w_axis.truncate().length();
    let [a, b] = shape.spheres.map(|(center, radius)| {
        // Large translations can nearly cancel, which leaves a rounding error.
        let slack = 2e-6 * (most * (center.length() + radius) + away);
        (object.world.transform_point3(center), most * radius + slack)
    });
    let center = 0.5 * (a.0 + b.0);
    let radius = [a, b].map(|(own, radius)| own.distance(center) + radius);
    let reach = if object.reach.is_finite() {
        object.reach.max(0.)
    } else {
        0.
    };
    // Later tests are exact, so this one can be generous.
    center.extend(1.01 * (radius[0].max(radius[1]) + reach))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::{Camera, ObjectId};
    use glam::{
        DVec3, Mat4, Quat, UVec2, camera::rh::proj::directx::perspective_infinite_reverse,
        dcamera::rh::view::look_at_mat4,
    };
    use lodlets_core::rules::HandoffMode;

    const SHAPE: Shape = Shape {
        spheres: [(Vec3::Y, 1.), (Vec3::new(0., 2., 0.), 1.5)],
    };

    fn object(id: u64, look: Option<usize>, world: Mat4) -> Object {
        Object {
            id: ObjectId(id),
            look,
            world,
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

    /// Looks along negative Z from here.
    fn view(eye: DVec3) -> Frustum {
        let lens = perspective_infinite_reverse(1., 1., 0.1);
        let view = look_at_mat4(eye, eye - DVec3::Z, DVec3::Y);
        Frustum::new(&Camera::new(view, lens, UVec2::splat(100)).view(1.))
    }

    /// The slots that any of these views might see.
    fn seen(bounds: &Bounds, views: &[Frustum]) -> Vec<(u32, Seen)> {
        let slots = 0..bounds.spheres.len() as u32;
        let seen = slots.map(|slot| (slot, bounds.seen(views, slot)));
        seen.filter(|(_, seen)| !seen.is_empty()).collect()
    }

    #[test]
    fn spheres_enclose_uneven_and_moving_objects() {
        let scale = Vec3::new(0.3, 2., 1.);
        let turn = Quat::from_rotation_x(0.7);
        let world = Mat4::from_scale_rotation_translation(scale, turn, Vec3::new(50., -3., 9.));
        let object = Object {
            reach: 0.5,
            ..object(0, Some(0), world)
        };
        let sphere = around(&object, &SHAPE);
        for (center, radius) in SHAPE.spheres {
            for i in 0..1000 {
                let (a, b) = (0.1 * i as f32, 2.4 * i as f32);
                let side = Vec3::new(a.sin() * b.cos(), a.cos(), a.sin() * b.sin());
                let point = world.transform_point3(center + radius * side);
                let apart = point.distance(sphere.truncate()) + 0.5;
                assert!(apart <= sphere.w, "{apart} is outside {}", sphere.w);
            }
        }
    }

    #[test]
    fn only_objects_in_view_are_found() {
        let mut scene = Scene::default();
        let places = [
            Vec3::new(0., 0., -20.),
            Vec3::new(0., 0., 20.),
            Vec3::new(90., 0., -20.),
        ];
        for (id, place) in (0..).zip(places) {
            scene.insert(object(id, Some(0), Mat4::from_translation(place)));
        }
        scene.insert(object(3, None, Mat4::from_translation(places[0])));
        scene.advance();
        let mut bounds = Bounds::default();
        bounds.update(&scene, None, &[Some(SHAPE)]);
        let (here, there) = (view(DVec3::ZERO), view(DVec3::new(90., 0., 0.)));
        assert!(seen(&bounds, &[]).is_empty());
        let seen = seen(&bounds, &[here, there]);
        let seen = seen.iter().map(|(slot, own)| (*slot, own.by(0), own.by(1)));
        assert_eq!(
            seen.collect::<Vec<_>>(),
            [(0, true, false), (2, false, true)]
        );
    }

    #[test]
    fn changes_reach_the_spheres() {
        let (near, far) = (Vec3::new(0., 0., -20.), Vec3::new(0., 0., 20.));
        let [near, far] = [near, far].map(Mat4::from_translation);
        let mut scene = Scene::default();
        let mut bounds = Bounds::default();
        let mut last = None;
        let mut found = |scene: &mut Scene, looks: Vec<_>| {
            scene.advance();
            let old = bounds.spheres.clone();
            let changed = bounds.update(scene, last.replace(scene.frame()), &looks);
            let differs =
                |slot: &u32| old.get(*slot as usize) != bounds.spheres.get(*slot as usize);
            let slots = 0..scene.slots() as u32;
            // New slots count as changed only if something is in them.
            let expected = slots
                .filter(differs)
                .filter(|&slot| (slot as usize) < old.len() || bounds.of(slot).is_some());
            assert_eq!(changed, expected.collect::<Vec<_>>());
            let seen = seen(&bounds, &[view(DVec3::ZERO)]);
            seen.iter().map(|(slot, _)| *slot).collect::<Vec<_>>()
        };
        let looks = || vec![Some(SHAPE)];
        scene.insert(object(0, Some(0), near));
        scene.insert(object(1, Some(0), far));
        assert_eq!(found(&mut scene, looks()), [0]);
        scene.edit(ObjectId(1), |own| own.world = near);
        assert_eq!(found(&mut scene, looks()), [0, 1]);
        scene.remove(ObjectId(0));
        assert_eq!(found(&mut scene, looks()), [1]);
        scene.insert(object(2, Some(0), near));
        scene.insert(object(3, Some(0), near));
        assert_eq!(found(&mut scene, looks()), [0, 1, 2]);

        // A look that isn't ready draws nothing.
        assert_eq!(found(&mut scene, vec![None]), [0; 0]);
        assert_eq!(found(&mut scene, looks()), [0, 1, 2]);

        // A frame that this camera didn't draw must not be lost.
        scene.edit(ObjectId(1), |own| own.world = far);
        scene.advance();
        assert_eq!(found(&mut scene, looks()), [0, 2]);
    }
}

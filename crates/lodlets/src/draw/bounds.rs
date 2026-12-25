//! Remembers how much space each object takes up, to find those in view quickly.
use super::{
    frame::Object,
    scene::Scene,
    view::{Frustum, Seen, stretch},
};
use glam::{Mat3A, Vec3, Vec4};

/// What [`Bounds`] needs to know about a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// The spheres around the model's triangles and around its voxels, in its own space.
    pub spheres: [(Vec3, f32); 2],
    /// The number of parts.
    pub parts: u32,
}

/// The sphere of a slot that draws nothing. No view sees it.
const NOTHING: Vec4 = Vec4::new(0., 0., 0., f32::NEG_INFINITY);

/// A sphere around each object of a scene, in world space.
#[derive(Default)]
pub struct Bounds {
    /// By slot, with the radius in W.
    spheres: Vec<Vec4>,
    /// The number of parts of the object in each slot, and their sum.
    parts: Vec<u32>,
    all_parts: u64,
    /// The scene and its frame that the spheres belong to.
    of: Option<(u64, u64)>,
    /// The shape of each look.
    looks: Vec<Option<Shape>>,
}

impl Bounds {
    /// Follows a scene. Pass the shape of each look, or `None` for those that draw nothing. This
    /// is quick if little has changed since the last call.
    pub fn update(&mut self, scene: &Scene, looks: Vec<Option<Shape>>) {
        let now = (scene.id(), scene.frame());
        let known = looks == self.looks;
        if known && self.of == Some(now) {
            return;
        }
        let measure = |slot: u32| {
            let object = &scene.get(slot)?.object;
            let shape = looks[object.look?].as_ref()?;
            Some((around(object, shape), shape.parts))
        };
        let next = self.of.is_some_and(|(id, frame)| (id, frame + 1) == now);
        let update = known && next;
        if !update {
            self.parts.clear();
            self.all_parts = 0;
        }
        self.spheres.resize(scene.slots(), NOTHING);
        self.parts.resize(scene.slots(), 0);
        let mut set = |slot: u32| {
            let (sphere, parts) = measure(slot).unwrap_or((NOTHING, 0));
            let i = slot as usize;
            self.all_parts += u64::from(parts);
            self.all_parts -= u64::from(std::mem::replace(&mut self.parts[i], parts));
            self.spheres[i] = sphere;
        };
        if update {
            scene.changed().iter().copied().for_each(&mut set);
        } else {
            (0..scene.slots() as u32).for_each(&mut set);
        }
        (self.of, self.looks) = (Some(now), looks);
    }

    /// The number of parts of all objects that draw something.
    pub fn parts(&self) -> u64 {
        self.all_parts
    }

    /// Finds the slots of objects that any of these views might see, in increasing order.
    pub fn seen(&self, views: &[Frustum]) -> Vec<(u32, Seen)> {
        let spheres = (0..).zip(&self.spheres);
        let seen = spheres.map(|(slot, &sphere)| (slot, Seen::new(views, sphere)));
        seen.filter(|(_, seen)| !seen.is_empty()).collect()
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
        parts: 3,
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
        bounds.update(&scene, vec![Some(SHAPE)]);
        assert_eq!(bounds.parts(), 9);
        let (here, there) = (view(DVec3::ZERO), view(DVec3::new(90., 0., 0.)));
        assert!(bounds.seen(&[]).is_empty());
        let seen = bounds.seen(&[here, there]);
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
        let mut found = |scene: &mut Scene, looks| {
            scene.advance();
            bounds.update(scene, looks);
            let ready = bounds.looks[0].is_some();
            assert_eq!(
                bounds.parts(),
                if ready { 3 * scene.len() as u64 } else { 0 }
            );
            let seen = bounds.seen(&[view(DVec3::ZERO)]);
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

        let mut other = Scene::default();
        other.insert(object(0, Some(0), near));
        assert_eq!(found(&mut other, looks()), [0]);
        assert_eq!(bounds.parts(), 3);
    }
}

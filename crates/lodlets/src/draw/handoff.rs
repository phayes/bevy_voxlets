//! Splits each part's samples between meshlets and voxels, so every sample has one owner.
use super::voxels::{self, Coarsest, Eye, Finest, ModelVoxels, Shares, Want};
use crate::{Part, SHARE, Use};
use glam::{Mat4, Vec2, Vec4};
use lodlets_core::rules::{ALL, HandoffMode, UNDECIDED, pixel_scale};
use wgpu as w;

/// Transition width as a fraction of the finest voxel's pixel size at the midpoint.
/// Must match `WIDTH` in `share.wesl`.
pub const WIDTH: f32 = 0.42;

/// Sizes of the finest voxels at which movement stops and starts to weaken, as in
/// [`Object::sizes`]. The transition begins at `1 + WIDTH / 2`, so things stop before it.
const STILL: f32 = 1.25;
const FREE: f32 = 2.;
const _: () = assert!(STILL > 1. + 0.5 * WIDTH);

/// Compiles the shader that calculates [`UNDECIDED`] shares, for
/// [`Frame::choose`](voxels::Frame::choose).
pub fn pipeline(device: &w::Device, voxels: &voxels::Pipelines) -> w::ComputePipeline {
    voxels.sharing(device, SHARE, "decide")
}

/// Which representations each part of a model has.
pub struct Handoff {
    /// `None` if the part cannot draw at all.
    uses: Vec<Option<Use>>,
    /// `None` for parts without voxels.
    finest: Vec<Option<Finest>>,
}

/// A part eligible for a far mesh in the current drawing mode.
pub struct FarPart<'a> {
    pub number: usize,
    pub coarsest: &'a Coarsest,
    /// Multiply by [`Eye::voxel_switch`] to get the maximum pixels per model unit at which
    /// the part draws entirely as voxels. Infinity means it always draws as voxels.
    pub pixels_per_unit: f32,
}

impl Handoff {
    /// Pass the model's parts and their voxels in the same order. It doesn't matter which sizes
    /// are loaded.
    pub fn new(parts: &[Part], voxels: &ModelVoxels) -> Self {
        let uses = parts.iter().enumerate().map(|(p, part)| {
            match (part.policy.uses, voxels.finest(p).is_none()) {
                (Use::Voxlets, true) => None,
                (Use::Both, true) => Some(Use::Meshlets),
                (uses, _) => Some(uses),
            }
        });
        Self {
            uses: uses.collect(),
            finest: (0..parts.len()).map(|p| voxels.finest(p)).collect(),
        }
    }

    /// The size on screen of each part's finest voxels, as a fraction of the size at which half
    /// of the part's samples are voxels. Infinite for parts that stay triangles, zero for those
    /// that must turn into voxels, and `None` for those that have only voxels.
    ///
    /// The calculation must match `share` in `share.wesl`.
    fn sizes<'a>(
        &'a self,
        world: Mat4,
        mode: HandoffMode,
        camera: &'a Eye,
    ) -> impl Iterator<Item = Option<f32>> + 'a {
        let (clip_from_world, viewport, origin) = camera.place();
        let image = Vec2::new(viewport.z, viewport.w);
        let inside = world.inverse().transform_point3(origin.truncate());
        let clip = clip_from_world * world;
        self.uses.iter().zip(&self.finest).map(move |own| {
            let finest = match (own, mode) {
                ((None | Some(Use::Meshlets), _), _) => return Some(f32::INFINITY),
                ((Some(Use::Voxlets), _), _) => return None,
                ((Some(Use::Both), _), HandoffMode::Mesh) => return Some(f32::INFINITY),
                ((Some(Use::Both), _), HandoffMode::Voxels) => return Some(0.),
                ((Some(Use::Both), None), HandoffMode::Auto) => return Some(f32::INFINITY),
                ((Some(Use::Both), Some(finest)), HandoffMode::Auto) => finest,
            };
            let mut apart = 1.;
            if origin.w != 0. {
                let nearest = inside.clamp(finest.low, finest.high);
                apart = world.transform_vector3(nearest - inside).length();
            }
            let size = finest.edge * pixel_scale(clip, image, apart);
            Some(size / (finest.switch * camera.voxel_switch()))
        })
    }

    /// Return zero or [`ALL`] for each part, leaving transitions [`UNDECIDED`] for the GPU.
    fn decide<'a>(
        &'a self,
        world: Mat4,
        mode: HandoffMode,
        camera: &'a Eye,
    ) -> impl Iterator<Item = u32> + 'a {
        self.sizes(world, mode, camera).map(|size| {
            let Some(size) = size else {
                return ALL;
            };
            match 0.5 + (1. - size) / WIDTH {
                t if t <= 0. => 0,
                t if t >= 1. => ALL,
                _ => UNDECIDED,
            }
        })
    }

    /// See [`Object::strength`].
    fn strength(&self, world: Mat4, mode: HandoffMode, camera: &Eye) -> f32 {
        let sizes = self.sizes(world, mode, camera).flatten();
        let smallest = sizes.fold(f32::INFINITY, f32::min);
        let t = ((smallest - STILL) / (FREE - STILL)).clamp(0., 1.);
        t * t * (3. - 2. * t)
    }

    /// True when both meshlets and voxels are available for this part's transition.
    /// Panics if the part index is out of range.
    pub fn fades(&self, part: usize) -> bool {
        self.uses[part] == Some(Use::Both)
    }

    /// List parts a far mesh can replace in this mode, with their switch thresholds. Pass the
    /// voxels given to [`Self::new`].
    pub fn far_parts<'a>(
        &'a self,
        voxels: &'a ModelVoxels,
        mode: HandoffMode,
    ) -> impl Iterator<Item = FarPart<'a>> {
        self.uses.iter().enumerate().filter_map(move |(i, uses)| {
            let pixels_per_unit = match ((*uses)?, mode) {
                (Use::Meshlets, _) | (Use::Both, HandoffMode::Mesh) => return None,
                (Use::Voxlets, _) | (Use::Both, HandoffMode::Voxels) => f32::INFINITY,
                (Use::Both, HandoffMode::Auto) => {
                    let finest = voxels.finest(i)?;
                    (1. - 0.5 * WIDTH) * finest.switch / finest.edge
                }
            };
            Some(FarPart {
                number: i,
                coarsest: voxels.coarsest(i)?,
                pixels_per_unit,
            })
        })
    }
}

/// A model placed in the world.
pub struct Object<'a> {
    pub handoff: &'a Handoff,
    /// The voxels given to [`Handoff::new`].
    pub voxels: &'a ModelVoxels,
    pub world: Mat4,
    pub mode: HandoffMode,
}

impl Object<'_> {
    /// Return zero or [`ALL`] for each part, leaving transitions [`UNDECIDED`] for the GPU.
    fn decide<'a>(&'a self, camera: &'a Eye) -> impl Iterator<Item = u32> + 'a {
        self.handoff.decide(self.world, self.mode, camera)
    }

    /// Whether every part that a far mesh can replace is drawn entirely as voxels.
    pub fn far(&self, camera: &Eye) -> bool {
        let mut parts = self.handoff.far_parts(self.voxels, self.mode).peekable();
        parts.peek().is_none() || {
            let shares: Vec<_> = self.decide(camera).collect();
            parts.all(|part| shares[part.number] == ALL)
        }
    }

    /// How much of its movement the model makes, from 0 to 1. Voxels can't move, so this is
    /// zero before any part starts to turn into them. The whole model shares one number to stay
    /// in one piece. Parts that are always voxels don't count.
    pub fn strength(&self, camera: &Eye) -> f32 {
        self.handoff.strength(self.world, self.mode, camera)
    }

    /// The voxels that parts need once they start to turn into them, for parts that are close to
    /// that point. Loading these now avoids showing coarser ones at first. `voxel_size` is the
    /// one in [`voxels::Object`].
    pub fn soon<'a>(&'a self, camera: &'a Eye, voxel_size: f32) -> impl Iterator<Item = Want> + 'a {
        let sizes = self.handoff.sizes(self.world, self.mode, camera);
        sizes.enumerate().filter_map(move |(part, size)| {
            let size = size.filter(|size| (1. + 0.5 * WIDTH..FREE).contains(size))?;
            let finest = self.handoff.finest[part]?;
            // Each level is twice as wide as the one before.
            let pixels = size * finest.switch * camera.voxel_switch();
            Some(Want {
                model: self.voxels.id(),
                part,
                level: (voxel_size / pixels).log2().max(0.) as usize,
            })
        })
    }
}

/// Objects with the same model and mode that are close together.
pub struct Tile<'a> {
    pub handoff: &'a Handoff,
    pub mode: HandoffMode,
    /// Encloses all of the objects, with the radius in W.
    pub sphere: Vec4,
    /// Limits how much any of their transforms scales a vector.
    pub stretch: [f32; 2],
}

impl Tile<'_> {
    /// Returns the share of each part and [`Object::strength`] if they are certain to be the same
    /// for all objects. None of these ever wants voxels soon, as in [`Object::soon`].
    pub fn alike(&self, camera: &Eye) -> Option<(Vec<u32>, f32)> {
        let (clip_from_world, viewport, origin) = camera.place();
        let image = Vec2::new(viewport.z, viewport.w);
        let mut apart = [1.; 2];
        if origin.w != 0. {
            let center = origin.truncate().distance(self.sphere.truncate());
            let slack = self.sphere.w + 1e-4 * center;
            apart = [(center - slack).max(0.), center + slack];
        }
        // Allow for rounding, and stay clear of the exact limits.
        let most = 1.01 * self.stretch[1] * pixel_scale(clip_from_world, image, apart[0]);
        let least = 0.99 * self.stretch[0] * pixel_scale(clip_from_world, image, apart[1]);
        let mut strength = 1.;
        let shares = self.handoff.uses.iter().enumerate().map(|(p, uses)| {
            match (uses, self.mode) {
                // These draw nothing here.
                (None | Some(Use::Meshlets), _) => return Some(0),
                (Some(Use::Voxlets), _) => return Some(ALL),
                (Some(Use::Both), HandoffMode::Mesh) => return Some(0),
                (Some(Use::Both), HandoffMode::Voxels) => {
                    strength = 0.;
                    return Some(ALL);
                }
                (Some(Use::Both), HandoffMode::Auto) => {}
            }
            let Some(finest) = &self.handoff.finest[p] else {
                return Some(0);
            };
            let size = finest.edge / (finest.switch * camera.voxel_switch());
            if size * least >= FREE {
                Some(0)
            } else if size * most <= 1. - 0.5 * WIDTH {
                strength = 0.;
                Some(ALL)
            } else {
                None
            }
        });
        let shares: Option<Vec<_>> = shares.collect();
        shares.map(|shares| (shares, strength))
    }
}

/// Resolve parts outside the transition for a camera and leave the rest for the GPU.
pub fn shares(objects: &[Object], camera: &Eye) -> Shares {
    let mut shares = Shares::default();
    for object in objects {
        shares.push(object.decide(camera));
    }
    shares
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::{
        Camera, FrameView, Object as Placed, ObjectId, Scene, ViewId,
        bounds::{Bounds, Shape},
        tiles::Tiles,
    };
    use glam::{
        DVec3, Quat, UVec2, Vec3,
        camera::rh::proj::directx::{orthographic, perspective_infinite_reverse},
        dcamera::rh::view::look_at_mat4,
    };

    /// Numbers from 0 to 1 that look random.
    struct Numbers(u32);

    impl Numbers {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.0 >> 8) as f32 / (1 << 24) as f32
        }

        fn point(&mut self) -> Vec3 {
            Vec3::new(self.next(), self.next(), self.next())
        }
    }

    /// Compares what tiles say about their objects with each object's own result, for objects of
    /// very different sizes that move between frames.
    #[test]
    fn tiles_only_speak_for_objects_that_agree() {
        let finest = |edge, low: Vec3, high: Vec3| {
            Some(Finest {
                edge,
                low,
                high,
                switch: 1.5,
            })
        };
        let handoff = Handoff {
            uses: vec![
                Some(Use::Both),
                Some(Use::Both),
                Some(Use::Voxlets),
                Some(Use::Meshlets),
                None,
            ],
            finest: vec![
                finest(0.02, Vec3::new(-2., 1., -2.), Vec3::new(2., 6., 1.)),
                finest(0.05, Vec3::new(-0.3, 0., -0.3), Vec3::new(0.3, 3., 0.3)),
                finest(0.1, Vec3::ZERO, Vec3::ONE),
                None,
                None,
            ],
        };
        let sphere = (Vec3::new(0., 3., 0.), 4.5);
        let shapes = [Some(Shape {
            spheres: [sphere; 2],
        })];
        let mut numbers = Numbers(5);
        let (mut agreed, mut larger, mut mixed, mut kinds) = (0, 0, 0, [0; 2]);
        // Huge, tiny, stretched and mirrored objects, and some without any size.
        for (size, uneven, flat) in [
            (1., 0., false),
            (1., 0.5, false),
            (20., 0.9, false),
            (0.01, 0.9, false),
            (1., 0.5, true),
        ] {
            let mut scene = Scene::default();
            let (mut bounds, mut tiles) = (Bounds::default(), Tiles::new(32., 3));
            let mut last = None;
            for step in 0..4 {
                for id in 0..400 {
                    let scale = size * (Vec3::ONE - uneven * numbers.point());
                    let sign = if id % 3 == 0 { -1. } else { 1. };
                    let flat = if flat && id % 50 == 0 { 0. } else { 1. };
                    let turn = Quat::from_scaled_axis(6. * numbers.point());
                    let mut at = 400. * (numbers.point() - 0.5);
                    at.y *= 0.1;
                    // Only some objects move.
                    if step > 0 && id % 4 != 0 {
                        continue;
                    }
                    scene.insert(Placed {
                        id: ObjectId(id),
                        look: Some(0),
                        world: Mat4::from_scale_rotation_translation(
                            scale * Vec3::new(sign, 1., flat),
                            turn,
                            at,
                        ),
                        mode: match id % 10 {
                            0 => HandoffMode::Mesh,
                            1 => HandoffMode::Voxels,
                            _ => HandoffMode::Auto,
                        },
                        seed: 0,
                        shadows: true,
                        error_scale: 1.,
                        voxel_scale: 1.,
                        reach: 0.,
                        strength: 1.,
                        custom: [0; 2],
                    });
                }
                scene.advance();
                let mut changed = bounds.update(&scene, last, &shapes);
                changed.extend(scene.changed());
                let about = |slot| Some((bounds.of(slot)?, 0));
                tiles.update(&scene, (&changed, scene.redrawn()), about);
                last = Some(scene.frame());

                for k in 0..60 {
                    let away = size.max(1.) * 60. * numbers.next().powi(2) + 0.2;
                    let eye = (away * (1. + (k % 6) as f32) * numbers.point()).as_dvec3();
                    let target = eye + numbers.point().as_dvec3() - DVec3::new(0.5, 0.5, 0.2);
                    let lens = match k % 5 {
                        0 => orthographic(-50., 50., -30., 30., 500., 0.),
                        k => perspective_infinite_reverse(0.3 * k as f32, 1.6, 0.1),
                    };
                    let place = look_at_mat4(eye, target, DVec3::Y);
                    let camera = Camera::new(place, lens, UVec2::new(1600, 1000));
                    let view = FrameView::new(ViewId([0; 3]), camera);
                    let eye = Eye::new(&view, (1., 1. + (k % 3) as f32), [0; 2]);
                    for (_, tile) in tiles.iter() {
                        let Some(stretches) = tile.common.stretches else {
                            continue;
                        };
                        let mode = scene.get(tile.slots[0]).unwrap().object.mode;
                        let own = Tile {
                            handoff: &handoff,
                            mode,
                            sphere: tile.common.sphere,
                            stretch: [stretches.least, stretches.most],
                        };
                        let Some((shares, strength)) = own.alike(&eye) else {
                            mixed += 1;
                            continue;
                        };
                        agreed += 1;
                        larger += u32::from(!tile.children.is_empty());
                        kinds[usize::from(shares[0] == ALL)] += 1;
                        for &slot in &tile.slots {
                            let object = &scene.get(slot).unwrap().object;
                            assert_eq!(object.mode, mode);
                            let single = handoff.decide(object.world, mode, &eye);
                            for (p, (tile, single)) in shares.iter().zip(single).enumerate() {
                                assert_eq!(*tile, single, "part {p} of {object:?}");
                            }
                            let single = handoff.strength(object.world, mode, &eye);
                            assert_eq!(strength, single, "{object:?}");
                        }
                    }
                }
            }
        }
        eprintln!("{agreed} tiles agreed ({kinds:?} as triangles and voxels), {mixed} didn't");
        assert!(kinds.iter().all(|&count| count > 1000) && mixed > 1000);
        assert!(larger > 1000, "only {larger} of the larger tiles agreed");
    }
}

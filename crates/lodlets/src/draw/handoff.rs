//! Splits each part's samples between meshlets and voxels, so every sample has one owner.
use super::voxels::{self, Coarsest, Eye, Finest, ModelVoxels, Pieces, Shares, Want};
use crate::{Part, SHARE, Use};
use glam::{Mat4, Vec2, Vec3, Vec4};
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
/// The size at which a merged part starts to load the voxels of its pieces again. They take over
/// from it at `1 - WIDTH / 2`.
const BACK: f32 = 0.5;
/// How much wider than asked for a merged part's voxels can be when it takes over. `fill` in
/// `levels.wesl` can keep voxels 10% wider than that, and those must be fine enough, or objects
/// could change back and forth.
const ENOUGH: f32 = 1.2;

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
    /// The [`Part::merges`] of each part.
    merges: Vec<usize>,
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
            merges: parts.iter().map(|part| part.merges).collect(),
        }
    }

    /// Draws merged parts wherever all parts that they merge are entirely voxels. The other shares
    /// stay the same, so that those parts draw no triangles.
    fn merge(&self, shares: &mut [u32]) {
        for (p, &count) in self.merges.iter().enumerate().filter(|own| *own.1 > 0) {
            let ready = shares[p + 1..=p + count].iter().all(|&share| share == ALL);
            shares[p] = if ready && self.uses[p].is_some() {
                ALL
            } else {
                0
            };
        }
    }

    /// The size on screen of each part's finest voxels, as a fraction of the size at which half
    /// of the part's samples are voxels. Infinite for merged parts and those that stay triangles,
    /// zero for those that must turn into voxels, and `None` for those that have only voxels.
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
        let parts = self.uses.iter().zip(&self.finest).zip(&self.merges);
        parts.map(move |(own, &merges)| {
            let finest = match (own, mode) {
                _ if merges > 0 => return Some(f32::INFINITY),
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
    fn decide(&self, world: Mat4, mode: HandoffMode, camera: &Eye) -> Vec<u32> {
        let shares = self.sizes(world, mode, camera).map(|size| {
            let Some(size) = size else {
                return ALL;
            };
            match 0.5 + (1. - size) / WIDTH {
                t if t <= 0. => 0,
                t if t >= 1. => ALL,
                _ => UNDECIDED,
            }
        });
        let mut shares: Vec<_> = shares.collect();
        self.merge(&mut shares);
        shares
    }

    /// Whether merged parts could soon change back into the parts that they merge.
    fn divides(&self, world: Mat4, mode: HandoffMode, camera: &Eye) -> bool {
        self.merges.iter().any(|&count| count > 0) && {
            let mut sizes = self.sizes(world, mode, camera).flatten();
            sizes.any(|size| size.is_finite() && size > BACK)
        }
    }

    /// Whether a merged part's voxels would be too coarse for a while, although the parts that it
    /// merges have finer ones. `loaded` has the voxels that are there now. `scale` gives the pixels
    /// that one unit of the model covers at a point.
    fn waits(&self, loaded: &ModelVoxels, voxel_size: f32, scale: impl Fn(Vec3) -> f32) -> bool {
        (0..self.merges.len()).any(|part| {
            let finest = self.finest[part].filter(|_| loaded.lags(part));
            finest.is_some_and(|own| {
                let level = loaded.loaded_level(part) as i32;
                let pixels = own.edge * scale(0.5 * (own.low + own.high));
                pixels * 2f32.powi(level) > ENOUGH * voxel_size
            })
        })
    }

    /// See [`Object::strength`].
    fn strength(&self, world: Mat4, mode: HandoffMode, camera: &Eye) -> f32 {
        let sizes = self.sizes(world, mode, camera).flatten();
        let smallest = sizes.fold(f32::INFINITY, f32::min);
        let t = ((smallest - STILL) / (FREE - STILL)).clamp(0., 1.);
        t * t * (3. - 2. * t)
    }

    /// For each part, how many of the next ones it merges. Zero for ordinary parts.
    pub fn merges(&self) -> &[usize] {
        &self.merges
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
        // How large each part can be on screen while it's entirely voxels.
        let limit = move |i: usize| match (self.uses[i]?, mode) {
            (Use::Meshlets, _) | (Use::Both, HandoffMode::Mesh) => None,
            (Use::Voxlets, _) | (Use::Both, HandoffMode::Voxels) => Some(f32::INFINITY),
            (Use::Both, HandoffMode::Auto) => {
                let finest = voxels.finest(i)?;
                Some((1. - 0.5 * WIDTH) * finest.switch / finest.edge)
            }
        };
        self.merges
            .iter()
            .enumerate()
            .filter_map(move |(i, merges)| {
                let mut pixels_per_unit = limit(i)?;
                // A merged part is only drawn while those that it merges are.
                for own in i + 1..=i + merges {
                    pixels_per_unit = pixels_per_unit.min(limit(own)?);
                }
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
    fn decide(&self, camera: &Eye) -> Vec<u32> {
        self.handoff.decide(self.world, self.mode, camera)
    }

    /// Whether every part that a far mesh can replace is drawn entirely as voxels.
    pub fn far(&self, camera: &Eye) -> bool {
        let mut parts = self.handoff.far_parts(self.voxels, self.mode).peekable();
        parts.peek().is_none() || {
            let shares = self.decide(camera);
            parts.all(|part| shares[part.number] == ALL)
        }
    }

    /// How much of its movement the model makes, from 0 to 1. Voxels can't move, so this is
    /// zero before any part starts to turn into them. The whole model shares one number to stay
    /// in one piece. Parts that are always voxels don't count.
    pub fn strength(&self, camera: &Eye) -> f32 {
        self.handoff.strength(self.world, self.mode, camera)
    }

    /// What to do with the parts that merged ones show. Pass the voxels that are loaded now and the
    /// `voxel_size` in [`voxels::Object`]. `seen` is whether the camera might see the object. If
    /// not, nothing asks for finer voxels, so there is no point in waiting for them.
    pub fn pieces(
        &self,
        camera: &Eye,
        loaded: &ModelVoxels,
        voxel_size: f32,
        seen: bool,
    ) -> Pieces {
        let (clip_from_world, viewport, _) = camera.place();
        let clip = clip_from_world * self.world;
        let image = Vec2::new(viewport.z, viewport.w);
        let depth = |at: Vec3| (clip * at.extend(1.)).w;
        let scale = |at| camera.bias() * pixel_scale(clip, image, depth(at));
        if seen && self.handoff.waits(loaded, voxel_size, scale) {
            Pieces::Draw
        } else if self.handoff.divides(self.world, self.mode, camera) {
            Pieces::Load
        } else {
            Pieces::Skip
        }
    }

    /// The voxels that parts need once they start to turn into them, for parts that are close to
    /// that point. The same goes for merged parts that are about to take over. Loading these now
    /// avoids showing coarser ones at first. `voxel_size` is the one in [`voxels::Object`].
    pub fn soon<'a>(&'a self, camera: &'a Eye, voxel_size: f32) -> impl Iterator<Item = Want> + 'a {
        let handoff = self.handoff;
        let sizes = handoff.sizes(self.world, self.mode, camera);
        let sizes: Vec<_> = sizes.collect();
        (0..sizes.len()).filter_map(move |part| {
            let (size, near) = match handoff.merges[part] {
                0 => (sizes[part]?, 1. + 0.5 * WIDTH..FREE),
                // The largest of its parts decides when it takes over.
                merges => {
                    let own = sizes[part + 1..=part + merges].iter().flatten();
                    let most = own.copied().fold(0., f32::max);
                    (most, 1. - 0.5 * WIDTH..1. + 0.5 * WIDTH)
                }
            };
            if !near.contains(&size) {
                return None;
            }
            let finest = handoff.finest[part]?;
            // Each level is twice as wide as the one before.
            let pixels = size * finest.switch * camera.voxel_switch();
            Some(Want {
                model: self.voxels.id(),
                part,
                level: (voxel_size / (camera.bias() * pixels)).log2().max(0.) as usize,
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
    /// Limits how many pixels wide one unit of any object's model is.
    fn scales(&self, camera: &Eye) -> [f32; 2] {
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
        [least, most]
    }

    /// Like [`Object::pieces`], for all of the objects at once. They only wait for voxels that
    /// even the farthest of them needs.
    pub fn pieces(
        &self,
        camera: &Eye,
        loaded: &ModelVoxels,
        voxel_size: f32,
        seen: bool,
    ) -> Pieces {
        let [least, _] = self.scales(camera);
        let least = camera.bias() * least;
        if seen && self.handoff.waits(loaded, voxel_size, |_| least) {
            Pieces::Draw
        } else if self.divides(camera) {
            Pieces::Load
        } else {
            Pieces::Skip
        }
    }

    /// Whether [`Handoff::divides`] is true for any of the objects. It can also be true if it's
    /// close.
    fn divides(&self, camera: &Eye) -> bool {
        let handoff = self.handoff;
        self.mode == HandoffMode::Auto && handoff.merges.iter().any(|&count| count > 0) && {
            let [_, most] = self.scales(camera);
            let mut parts = handoff.uses.iter().zip(&handoff.finest);
            parts.any(|(uses, finest)| {
                let finest = finest.filter(|_| *uses == Some(Use::Both));
                finest.is_some_and(|own| {
                    most * own.edge / (own.switch * camera.voxel_switch()) > BACK
                })
            })
        }
    }

    /// Returns the share of each part and [`Object::strength`] if they are certain to be the same
    /// for all objects. None of these ever wants voxels soon, as in [`Object::soon`].
    pub fn alike(&self, camera: &Eye) -> Option<(Vec<u32>, f32)> {
        let [least, most] = self.scales(camera);
        let mut strength = 1.;
        let shares = self.handoff.uses.iter().enumerate().map(|(p, uses)| {
            match (uses, self.mode) {
                // The other parts decide this below.
                _ if self.handoff.merges[p] > 0 => return Some(0),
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
        let mut shares = shares?;
        self.handoff.merge(&mut shares);
        Some((shares, strength))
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
                // Merges the next two.
                Some(Use::Voxlets),
                Some(Use::Both),
                Some(Use::Both),
                Some(Use::Voxlets),
                Some(Use::Meshlets),
                None,
            ],
            merges: vec![2, 0, 0, 0, 0, 0],
            finest: vec![
                finest(0.02, Vec3::new(-2., 0., -2.), Vec3::new(2., 6., 1.)),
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
        let mut divided = [0; 2];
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
                            let turned = single[1] == ALL && single[2] == ALL;
                            assert_eq!(single[0], if turned { ALL } else { 0 });
                            for (p, (tile, single)) in shares.iter().zip(single).enumerate() {
                                assert_eq!(*tile, single, "part {p} of {object:?}");
                            }
                            let single = handoff.strength(object.world, mode, &eye);
                            assert_eq!(strength, single, "{object:?}");
                            let single = handoff.divides(object.world, mode, &eye);
                            assert!(own.divides(&eye) || !single, "{object:?}");
                            divided[usize::from(own.divides(&eye))] += 1;
                        }
                    }
                }
            }
        }
        eprintln!("{agreed} tiles agreed ({kinds:?} as triangles and voxels), {mixed} didn't");
        assert!(kinds.iter().all(|&count| count > 1000) && mixed > 1000);
        assert!(divided.iter().all(|&count| count > 1000), "{divided:?}");
        assert!(larger > 1000, "only {larger} of the larger tiles agreed");
    }
}

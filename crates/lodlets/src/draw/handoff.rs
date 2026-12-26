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
/// Start reloading individual pieces as the camera approaches, before they replace the merged
/// part at `1 - WIDTH / 2`.
const BACK: f32 = 0.5;
/// Allow merged voxels up to 20% wider than requested. This covers the shader's 10% margin in
/// `levels.wesl` so the two representations don't alternate between frames.
const ENOUGH: f32 = 1.2;
/// For a shadow map to switch independently of the camera, each switching part's finest voxels must
/// fit this many times across the allowed voxel width.
const FINER: f32 = 6.;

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
    /// Number of pieces each part combines, from [`Part::merges`].
    merges: Vec<usize>,
    /// Per-part voxel shares after all eligible parts have switched, including any resulting
    /// merges.
    full: Vec<u32>,
    /// Maximum width of the finest voxels in model units, first for parts that can switch, then
    /// including merged parts. `None` if no part can switch.
    widest: Option<[f32; 2]>,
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
        let finest = (0..parts.len()).map(|p| voxels.finest(p));
        let merges = parts.iter().map(|part| part.merges);
        Self::from_parts(uses.collect(), finest.collect(), merges.collect())
    }

    fn from_parts(uses: Vec<Option<Use>>, finest: Vec<Option<Finest>>, merges: Vec<usize>) -> Self {
        let shares = uses.iter().zip(&merges).map(|(own, &merges)| match own {
            _ if merges > 0 => 0,
            None | Some(Use::Meshlets) => 0,
            Some(Use::Both | Use::Voxlets) => ALL,
        });
        let mut full: Vec<_> = shares.collect();
        let (mut switching, mut merged) = (None, 0f32);
        for ((own, finest), &merges) in uses.iter().zip(&finest).zip(&merges) {
            let Some(edge) = finest.as_ref().map(|own| own.edge) else {
                continue;
            };
            if merges > 0 {
                merged = merged.max(edge);
            } else if *own == Some(Use::Both) {
                switching = Some(edge.max(switching.unwrap_or(0.)));
            }
        }

        let own = Self {
            widest: switching.map(|width| [width, width.max(merged)]),
            uses,
            finest,
            merges,
            full: vec![],
        };
        own.merge(&mut full);
        Self { full, ..own }
    }

    /// Decides whether to use voxels regardless of camera distance. Pass the range of pixels per
    /// model unit across the objects. Returns `None` if the smallest qualifies but the largest
    /// would exceed the map's voxel size limit.
    fn fills(&self, mode: HandoffMode, voxel_size: f32, [least, most]: [f32; 2]) -> Option<bool> {
        let Some([switching, all]) = self.widest.filter(|_| mode == HandoffMode::Auto) else {
            return Some(false);
        };
        let small = |width: f32, scale: f32| width * scale <= voxel_size;
        if !small(FINER * switching, least) || !small(all, least) {
            return Some(false);
        }
        small(all, most).then_some(true)
    }

    /// Voxel shares for a shadow map that switches all eligible parts to voxels.
    pub fn full(&self) -> &[u32] {
        &self.full
    }

    /// Largest width from [`ModelVoxels::unfinished`] among parts drawn as voxels. Returns zero if
    /// none can gain detail. A merged part hides the widths of its pieces.
    pub fn unfinished(&self, widths: &[f32], shares: &[u32]) -> f32 {
        let (mut widest, mut next) = (0f32, 0);
        for (p, &width) in widths.iter().enumerate() {
            if p < next || shares[p] == 0 {
                continue;
            }
            next = p + 1 + self.merges[p];
            widest = widest.max(width);
        }
        widest
    }

    /// Enable a merged part only once every piece uses voxels exclusively. Keep each piece's
    /// full voxel share so it draws no triangles.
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
    /// of its samples use voxels. Merged, empty and triangle-only parts give infinity, as do
    /// forced triangles. Forced voxels give zero and ordinary voxel-only parts give `None`.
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

    /// Whether the camera may soon be close enough to draw individual pieces again.
    fn divides(&self, world: Mat4, mode: HandoffMode, camera: &Eye) -> bool {
        self.merges.iter().any(|&count| count > 0) && {
            let mut sizes = self.sizes(world, mode, camera).flatten();
            sizes.any(|size| size.is_finite() && size > BACK)
        }
    }

    /// Whether a merged part still looks too coarse and all its pieces have finer voxels loaded.
    /// `scale` gives pixels per model unit at the part's center.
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

    /// How many following parts each part replaces. Zero for ordinary parts.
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
        // Maximum pixels per model unit for voxels alone, before camera scaling.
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
                // Every piece must qualify, so use the lowest limit.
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
    /// Set for shadow maps that [use voxels at any camera distance](Self::fills).
    pub filled: bool,
}

impl Object<'_> {
    /// Return zero or [`ALL`] for each part, leaving transitions [`UNDECIDED`] for the GPU.
    pub fn decide(&self, camera: &Eye) -> Vec<u32> {
        if self.filled {
            return self.handoff.full.clone();
        }
        self.handoff.decide(self.world, self.mode, camera)
    }

    /// Quality-adjusted pixels per model unit. Only shadow maps with parallel light rays have a
    /// constant scale.
    pub fn scale(&self, map: &Eye) -> Option<f32> {
        parallel(map, self.world)
    }

    /// Whether this map can use voxels for all eligible parts even close to the camera. Pass the
    /// object's `voxel_size` in pixels.
    pub fn fills(&self, map: &Eye, voxel_size: f32) -> bool {
        self.scale(map).is_some_and(|scale| {
            let fills = self.handoff.fills(self.mode, voxel_size, [scale; 2]);
            fills == Some(true)
        })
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
        if self.filled {
            return 0.;
        }
        self.handoff.strength(self.world, self.mode, camera)
    }

    /// Chooses whether to skip, load or draw the individual pieces. Pass the current voxels and
    /// [`voxels::Object`]'s `voxel_size`. Set `seen` if the camera might see this object.
    /// Otherwise it won't request finer voxels, so we skip the wait.
    pub fn pieces(
        &self,
        camera: &Eye,
        loaded: &ModelVoxels,
        voxel_size: f32,
        seen: bool,
    ) -> Pieces {
        // These maps use merged voxels even up close, so they never need individual pieces.
        if self.filled {
            return Pieces::Skip;
        }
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
    /// that point. Also request merged voxels before the last piece switches to avoid a blurry
    /// first frame. Use the same `voxel_size` as in [`voxels::Object`].
    pub fn soon<'a>(&'a self, camera: &'a Eye, voxel_size: f32) -> impl Iterator<Item = Want> + 'a {
        let handoff = self.handoff;
        let sizes = handoff.sizes(self.world, self.mode, camera);
        let sizes: Vec<_> = sizes.collect();
        (0..sizes.len()).filter_map(move |part| {
            let (size, near) = match handoff.merges[part] {
                0 => (sizes[part]?, 1. + 0.5 * WIDTH..FREE),
                // The last piece to switch determines when the merged part can appear.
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

/// Computes the map's scale for the given transform, or `None` for other views.
fn parallel(map: &Eye, world: Mat4) -> Option<f32> {
    let (clip_from_world, viewport, origin) = map.place();
    let image = Vec2::new(viewport.z, viewport.w);
    let scale = || map.bias() * pixel_scale(clip_from_world * world, image, 1.);
    (map.casts() && origin.w == 0.).then(scale)
}

impl Tile<'_> {
    /// Upper bound on [`Object::scale`] across the tile.
    pub fn scale(&self, map: &Eye) -> Option<f32> {
        // Round the bound up to cover floating-point error.
        Some(1.01 * self.stretch[1] * parallel(map, Mat4::IDENTITY)?)
    }

    /// The smallest object determines whether to switch the tile to voxels. A flattened object counts
    /// as being as small as its shortest axis. If the largest object would then exceed the map's
    /// voxel size limit, return `None` to try smaller tiles or individual objects.
    pub fn fills(&self, map: &Eye, voxel_size: f32) -> Option<bool> {
        let Some(scale) = parallel(map, Mat4::IDENTITY) else {
            return Some(false);
        };
        // Expand both bounds to cover floating-point error.
        let scales = [
            0.99 * self.stretch[0] * scale,
            1.01 * self.stretch[1] * scale,
        ];
        self.handoff.fills(self.mode, voxel_size, scales)
    }

    /// Lower and upper bounds on pixels per model unit across the tile.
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

    /// Like [`Object::pieces`] for the whole tile. Wait for finer merged voxels only if even the
    /// smallest projected scale requires them.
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

    /// Whether any object may soon need its pieces. Tile bounds can trigger loading early.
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

    /// Returns each part's voxel share and [`Object::strength`] when all objects are sure to
    /// agree and none needs advance loading through [`Object::soon`].
    pub fn alike(&self, camera: &Eye) -> Option<(Vec<u32>, f32)> {
        let [least, most] = self.scales(camera);
        let mut strength = 1.;
        let shares = self.handoff.uses.iter().enumerate().map(|(p, uses)| {
            match (uses, self.mode) {
                // Compute the merged share once all piece shares are known.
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
        let handoff = Handoff::from_parts(
            vec![
                // Merges the next two.
                Some(Use::Voxlets),
                Some(Use::Both),
                Some(Use::Both),
                Some(Use::Voxlets),
                Some(Use::Meshlets),
                None,
            ],
            vec![
                finest(0.02, Vec3::new(-2., 0., -2.), Vec3::new(2., 6., 1.)),
                finest(0.02, Vec3::new(-2., 1., -2.), Vec3::new(2., 6., 1.)),
                finest(0.05, Vec3::new(-0.3, 0., -0.3), Vec3::new(0.3, 3., 0.3)),
                finest(0.1, Vec3::ZERO, Vec3::ONE),
                None,
                None,
            ],
            vec![2, 0, 0, 0, 0, 0],
        );
        let sphere = (Vec3::new(0., 3., 0.), 4.5);
        let shapes = [Some(Shape {
            spheres: [sphere; 2],
        })];
        let mut numbers = Numbers(5);
        let (mut agreed, mut larger, mut mixed, mut kinds) = (0, 0, 0, [0; 2]);
        // Try tiles where no objects qualify, all qualify or sizes vary too much to decide
        // together.
        let (mut divided, mut filled) = ([0; 2], [0; 3]);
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
                    // Repeat the check with the same projection in a shadow map.
                    let map = Camera::shadow(place, lens, UVec2::new(1600, 1000));
                    let map = FrameView::new(ViewId([1; 3]), map);
                    let map = Eye::new(&map, (2., 1.), [0; 2]);
                    let voxel_size = 0.5 * 2f32.powi(k / 5);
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
                        let camera = own.fills(&eye, f32::INFINITY);
                        assert_eq!(camera, Some(false), "a camera");
                        assert_eq!(own.scale(&map).is_some(), k % 5 == 0);
                        let fills = own.fills(&map, voxel_size);
                        filled[fills.map_or(2, usize::from)] += u32::from(k % 5 == 0);
                        for &slot in tile.slots.iter().filter(|_| k % 5 == 0) {
                            let world = scene.get(slot).unwrap().object.world;
                            let scale = parallel(&map, world).unwrap();
                            let alone = handoff.fills(mode, voxel_size, [scale; 2]);
                            // A shared decision must respect the size limit and include every
                            // qualifying object.
                            match fills {
                                Some(true) => assert!(0.05 * scale <= voxel_size, "{world:?}"),
                                Some(false) => assert_eq!(alone, Some(false), "{world:?}"),
                                None => {}
                            }
                        }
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
        assert!(filled.iter().all(|&count| count > 100), "{filled:?}");
    }

    #[test]
    fn only_parts_with_small_voxels_fill_a_shadow_map() {
        let finest = |edge| {
            Some(Finest {
                edge,
                low: Vec3::ZERO,
                high: Vec3::ONE,
                switch: 1.,
            })
        };
        let both = Some(Use::Both);
        // At two pixels per unit, one pixel spans 0.5 units. To replace triangles, the finest
        // voxels must be at most one sixth of that width.
        for (uses, edges, merges, shares, fills) in [
            (vec![both], vec![0.08], vec![0], vec![ALL], true),
            (vec![both], vec![0.09], vec![0], vec![ALL], false),
            // Only parts that can switch must meet the stricter limit.
            (
                vec![both, both, Some(Use::Meshlets), Some(Use::Voxlets), None],
                vec![0.08, 0.01, 3., 3., 3.],
                vec![0; 5],
                vec![ALL, ALL, 0, ALL, 0],
                true,
            ),
            (
                vec![both, both],
                vec![0.01, 0.09],
                vec![0; 2],
                vec![ALL; 2],
                false,
            ),
            // Merged voxels replace other voxels, so the ordinary size limit applies.
            (
                vec![Some(Use::Voxlets), both, both],
                vec![0.4, 0.08, 0.08],
                vec![2, 0, 0],
                vec![ALL; 3],
                true,
            ),
            (
                vec![Some(Use::Voxlets), both, both],
                vec![0.6, 0.08, 0.08],
                vec![2, 0, 0],
                vec![ALL; 3],
                false,
            ),
            // No part can switch between triangles and voxels.
            (
                vec![Some(Use::Voxlets), Some(Use::Meshlets)],
                vec![0.01, 0.01],
                vec![0; 2],
                vec![ALL, 0],
                false,
            ),
        ] {
            let what = format!("{uses:?} {edges:?}");
            let handoff =
                Handoff::from_parts(uses, edges.into_iter().map(finest).collect(), merges);
            assert_eq!(handoff.full(), shares, "{what}");
            let auto = |scales| handoff.fills(HandoffMode::Auto, 1., scales);
            assert_eq!(auto([2.; 2]), Some(fills), "{what}");
            // An explicit drawing mode overrides the automatic choice.
            for mode in [HandoffMode::Mesh, HandoffMode::Voxels] {
                assert_eq!(handoff.fills(mode, 1., [2.; 2]), Some(false), "{what}");
            }
            // Split the tile if the largest object's voxels would be too wide.
            assert_eq!(auto([2., 200.]), if fills { None } else { Some(false) });
        }

        // Similar sizes let the smallest object trigger the switch for the whole tile.
        let handoff = Handoff::from_parts(vec![both], vec![finest(0.08)], vec![0]);
        for (scales, fills) in [([2., 12.], Some(true)), ([2., 13.], None)] {
            assert_eq!(handoff.fills(HandoffMode::Auto, 1., scales), fills);
        }
    }

    #[test]
    fn only_voxels_that_are_drawn_count_as_unfinished() {
        // Part 0 combines parts 1 and 2. Part 3 draws independently.
        let handoff = Handoff::from_parts(
            vec![Some(Use::Both); 4],
            (0..4).map(|_| None).collect(),
            vec![2, 0, 0, 0],
        );
        let widths = [0.1, 0.4, 0.2, 0.3];
        for (shares, expected) in [
            ([0; 4], 0.),
            ([ALL, ALL, ALL, 0], 0.1),
            ([ALL; 4], 0.3),
            ([0, UNDECIDED, 0, 0], 0.4),
            ([0, 0, ALL, UNDECIDED], 0.3),
        ] {
            assert_eq!(handoff.unfinished(&widths, &shares), expected, "{shares:?}");
        }
    }
}

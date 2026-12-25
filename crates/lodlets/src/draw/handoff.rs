//! Splits each part's samples between meshlets and voxels, so every sample has one owner.
use super::voxels::{self, Coarsest, Eye, ModelVoxels, Shares, Want};
use crate::{Part, SHARE, Use};
use glam::{Mat4, Vec2};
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
        }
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
        self.sizes(camera).map(|size| {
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
        let smallest = self.sizes(camera).flatten().fold(f32::INFINITY, f32::min);
        let t = ((smallest - STILL) / (FREE - STILL)).clamp(0., 1.);
        t * t * (3. - 2. * t)
    }

    /// The voxels that parts need once they start to turn into them, for parts that are close to
    /// that point. Loading these now avoids showing coarser ones at first. `voxel_size` is the
    /// one in [`voxels::Object`].
    pub fn soon<'a>(&'a self, camera: &'a Eye, voxel_size: f32) -> impl Iterator<Item = Want> + 'a {
        let sizes = self.sizes(camera).enumerate();
        sizes.filter_map(move |(part, size)| {
            let size = size.filter(|size| (1. + 0.5 * WIDTH..FREE).contains(size))?;
            let finest = self.voxels.finest(part)?;
            // Each level is twice as wide as the one before.
            let pixels = size * finest.switch * camera.voxel_switch();
            Some(Want {
                model: self.voxels.id(),
                part,
                level: (voxel_size / pixels).log2().max(0.) as usize,
            })
        })
    }

    /// The size on screen of each part's finest voxels, as a fraction of the size at which half
    /// of the part's samples are voxels. Infinite for parts that stay triangles, zero for those
    /// that must turn into voxels, and `None` for those that have only voxels.
    ///
    /// The calculation must match `share` in `share.wesl`.
    fn sizes<'a>(&'a self, camera: &'a Eye) -> impl Iterator<Item = Option<f32>> + 'a {
        let (clip_from_world, viewport, origin) = camera.place();
        let image = Vec2::new(viewport.z, viewport.w);
        let inside = self.world.inverse().transform_point3(origin.truncate());
        let clip = clip_from_world * self.world;
        self.handoff.uses.iter().enumerate().map(move |(p, uses)| {
            match (uses, self.mode) {
                (None | Some(Use::Meshlets), _) => return Some(f32::INFINITY),
                (Some(Use::Voxlets), _) => return None,
                (Some(Use::Both), HandoffMode::Mesh) => return Some(f32::INFINITY),
                (Some(Use::Both), HandoffMode::Voxels) => return Some(0.),
                (Some(Use::Both), HandoffMode::Auto) => {}
            }
            let Some(finest) = self.voxels.finest(p) else {
                return Some(f32::INFINITY);
            };
            let mut apart = 1.;
            if origin.w != 0. {
                let nearest = inside.clamp(finest.low, finest.high);
                apart = self.world.transform_vector3(nearest - inside).length();
            }
            let size = finest.edge * pixel_scale(clip, image, apart);
            Some(size / (finest.switch * camera.voxel_switch()))
        })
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

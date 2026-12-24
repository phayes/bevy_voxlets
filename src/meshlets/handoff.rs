//! Splits each part's samples between meshlets and voxels, so every sample has one owner.
use super::voxels::{self, Coarsest, Eye, ModelVoxels, Shares};
use glam::{Mat4, Vec2};
use lodlets_core::rules::{ALL, UNDECIDED, VoxletHandoffMode, pixel_scale};
use voxlets_model::{Part, Use};
use wgpu as w;

/// Transition width as a fraction of the finest voxel's pixel size at the midpoint.
/// Must match `WIDTH` in `share.wesl`.
pub(super) const WIDTH: f32 = 0.42;

/// Compiles the shader that calculates [`UNDECIDED`] shares, for
/// [`Frame::choose`](voxels::Frame::choose).
pub(super) fn pipeline(device: &w::Device, voxels: &voxels::Pipelines) -> w::ComputePipeline {
    voxels.sharing(device, voxlets_shaders::SHARE, "decide")
}

/// Which representations each part of a loaded model has.
pub(super) struct Handoff {
    /// `None` if the part cannot draw at all.
    uses: Vec<Option<Use>>,
    /// Number of voxel-only parts with no usable level and no meshlets to fall back on.
    pub missing: usize,
}

/// A part eligible for a far mesh in the current drawing mode.
pub(super) struct FarPart<'a> {
    pub number: usize,
    pub coarsest: &'a Coarsest,
    /// Multiply by [`Eye::voxel_switch`] to get the maximum pixels per model unit at which
    /// the part draws entirely as voxels. Infinity means it always draws as voxels.
    pub pixels_per_unit: f32,
}

impl Handoff {
    /// Pass the model's parts and their loaded voxels in the same order.
    pub fn new(parts: &[Part], voxels: &ModelVoxels) -> Self {
        let uses = parts.iter().enumerate().map(|(p, part)| {
            match (part.policy.uses, voxels.finest(p).is_none()) {
                (Use::Voxlets, true) => None,
                (Use::Both, true) => Some(Use::Meshlets),
                (uses, _) => Some(uses),
            }
        });
        let uses: Vec<_> = uses.collect();
        Self {
            missing: uses.iter().filter(|uses| uses.is_none()).count(),
            uses,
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
        mode: VoxletHandoffMode,
    ) -> impl Iterator<Item = FarPart<'a>> {
        self.uses.iter().enumerate().filter_map(move |(i, uses)| {
            let pixels_per_unit = match ((*uses)?, mode) {
                (Use::Meshlets, _) | (Use::Both, VoxletHandoffMode::Mesh) => return None,
                (Use::Voxlets, _) | (Use::Both, VoxletHandoffMode::Voxels) => f32::INFINITY,
                (Use::Both, VoxletHandoffMode::Auto) => {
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
pub(super) struct Object<'a> {
    pub handoff: &'a Handoff,
    /// The voxels given to [`Handoff::new`].
    pub voxels: &'a ModelVoxels,
    pub world: Mat4,
    pub mode: VoxletHandoffMode,
}

impl Object<'_> {
    /// Return zero or [`ALL`] for each part, leaving transitions [`UNDECIDED`] for the GPU.
    /// The size calculation must match `share` in `share.wesl`.
    fn decide<'a>(&'a self, camera: &'a Eye) -> impl Iterator<Item = u32> + 'a {
        let (clip_from_world, viewport, origin) = camera.place();
        let image = Vec2::new(viewport.z, viewport.w);
        let inside = self.world.inverse().transform_point3(origin.truncate());
        let clip = clip_from_world * self.world;
        self.handoff.uses.iter().enumerate().map(move |(p, uses)| {
            match (uses, self.mode) {
                (None | Some(Use::Meshlets), _) => return 0,
                (Some(Use::Voxlets), _) => return ALL,
                (Some(Use::Both), VoxletHandoffMode::Mesh) => return 0,
                (Some(Use::Both), VoxletHandoffMode::Voxels) => return ALL,
                (Some(Use::Both), VoxletHandoffMode::Auto) => {}
            }
            let Some(finest) = self.voxels.finest(p) else {
                return 0;
            };
            let mut apart = 1.;
            if origin.w != 0. {
                let nearest = inside.clamp(finest.low, finest.high);
                apart = self.world.transform_vector3(nearest - inside).length();
            }
            let size = finest.edge * pixel_scale(clip, image, apart);
            match 0.5 + (1. - size / (finest.switch * camera.voxel_switch())) / WIDTH {
                t if t <= 0. => 0,
                t if t >= 1. => ALL,
                _ => UNDECIDED,
            }
        })
    }
}

/// Resolve parts outside the transition for a camera and leave the rest for the GPU.
pub(super) fn shares(objects: &[Object], camera: &Eye) -> Shares {
    let mut shares = Shares::default();
    for object in objects {
        shares.push(object.decide(camera));
    }
    shares
}

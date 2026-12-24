//! Rules that every way of drawing an object must follow in the same way.
use glam::{Mat4, Vec2};

/// Chooses between triangles and voxels for a [`VoxletHandoff`](crate::VoxletHandoff) or for
/// parts of a `VoxletModel` baked with both.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxletHandoffMode {
    /// Change from triangles to voxels as the object gets smaller on screen.
    #[default]
    Auto,
    /// Always draw triangles.
    Mesh,
    /// Prefer voxels at every distance. Triangles can still appear while voxels load,
    /// when they don't fit in memory or when a handoff camera lacks voxel support.
    Voxels,
}

/// Voxel share when voxels draw every pixel of a part.
#[cfg(feature = "models")]
pub(crate) const ALL: u32 = 65535;
/// The GPU must calculate this part's voxel share during the transition.
#[cfg(feature = "models")]
pub(crate) const UNDECIDED: u32 = u32::MAX;

/// Maximum screen-space scale in pixels per object-space unit at the grid centre.
/// Match the render world's level selection even with shear or nonuniform scaling.
pub(crate) fn pixel_scale(clip: Mat4, viewport: Vec2, depth: f32) -> f32 {
    (clip.row(0).truncate().length() * viewport.x).max(clip.row(1).truncate().length() * viewport.y)
        / (2. * depth.abs().max(1e-5))
}

/// Derives a sampling seed from a number that identifies an object.
pub(crate) fn seed(id: u64) -> u32 {
    (id ^ (id >> 32)) as u32
}

/// Encodes a far mesh's sampling pattern and the fraction left to the individual objects.
#[cfg(feature = "far-mesh")]
pub(crate) fn far_tag(seed: u32, mesh_share: u16) -> u32 {
    let salt = seed.wrapping_mul(31337).wrapping_add(1) & 32767;
    (u32::from(u16::MAX - mesh_share) << 16) | (salt << 1)
}

/// The seed that an object needs to follow the pattern in `tag` while it keeps independent
/// samples. Must match `far_seed` in `scene.wesl`.
#[cfg(feature = "far-mesh")]
pub(crate) fn far_seed(seed: u32, tag: u32) -> u32 {
    let hi = seed.wrapping_mul(0x9e3779b9) >> 16;
    (hi << 16) | (hi ^ ((tag >> 1) & 32767))
}

#[cfg(feature = "far-mesh")]
#[test]
fn far_patterns_survive_the_shader() {
    for seed in [0, 1, 7919, u32::MAX] {
        for salt in 0..32768 {
            let tag = 0xabcd0000 | (salt << 1);
            let s = far_seed(seed, tag);
            assert_eq!(((s ^ (s >> 16)) << 1) & 65534, tag & 65534);
        }
    }
}

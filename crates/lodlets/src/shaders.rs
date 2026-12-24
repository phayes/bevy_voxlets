//! Compute shaders that import models and split pixels between meshlets and voxels.

/// Splits pixels between meshlets and voxels. Run `decide` once per camera before choosing
/// voxels. Both use the same bindings.
pub const SHARE: &str = include_str!(concat!(env!("OUT_DIR"), "/share.wgsl"));
/// Checks generated triangles and groups them into surfaces by material.
pub const GATHER: &str = include_str!(concat!(env!("OUT_DIR"), "/gather.wgsl"));
/// Separates positions from other vertex attributes before simplifying triangles.
pub const SPLIT: &str = include_str!(concat!(env!("OUT_DIR"), "/split.wgsl"));
/// Counts meshlets that failed to decode or contain invalid indices.
pub const UNPACKED: &str = include_str!(concat!(env!("OUT_DIR"), "/unpacked.wgsl"));
/// Copies a texture at full size or filters it to the next smaller mip level.
pub const SHRINK: &str = include_str!(concat!(env!("OUT_DIR"), "/shrink.wgsl"));
/// Combines colour and normal maps into pixels for the voxel baker.
pub const TEXELS: &str = include_str!(concat!(env!("OUT_DIR"), "/texels.wgsl"));

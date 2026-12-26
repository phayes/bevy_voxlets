//! Compute shaders that bake voxels and choose which ones to draw.

/// Groups triangles into a tree for faster ray searches.
pub const TREE: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/tree.wgsl"));
/// Sorts items by key. Use `nibe_gpu::plan::SortPlan` to schedule the dispatches.
pub const SORT: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/sort.wgsl"));
/// Use the first value as the workgroup size for planning and the second as
/// pipeline constants for [`SORT`].
pub const SORT_CONSTANTS: (u32, &[(&str, f64)]) =
    include!(concat!(env!("OUT_DIR"), "/voxels/sort_constants.rs"));
/// Packs baked voxels for drawing.
pub const FIELD: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/field.wgsl"));
/// Converts a packed voxel field to a more compact format.
pub const ENCODE: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/encode.wgsl"));
/// Bakes with a tree built by [`TREE`] to find triangle hits.
pub const BAKE: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/bake.wgsl"));
/// Bakes with hardware ray queries to find triangle hits.
pub const BAKE_RAYS: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/bake_rays.wgsl"));
/// Chooses a voxel size for every part. Run `fill` for a camera and each of its shadow maps
/// to list the voxels to draw.
pub const LEVELS: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/levels.wgsl"));
/// Lists the objects of each crowd for [`LEVELS`].
pub const SPREAD: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/spread.wgsl"));

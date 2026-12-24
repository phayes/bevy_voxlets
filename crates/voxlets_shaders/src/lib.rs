//! WESL modules linked with a pinned Nibe revision at compile time.
/// Compute shader that groups triangles into a tree for faster ray searches.
pub const TREE: &str = include_str!(concat!(env!("OUT_DIR"), "/tree.wgsl"));
/// Sorts items by key. Use `nibe_gpu::plan::SortPlan` to schedule the dispatches.
pub const SORT: &str = include_str!(concat!(env!("OUT_DIR"), "/sort.wgsl"));
/// Use the first value as the workgroup size for planning and the second as
/// pipeline constants for [`SORT`].
pub const SORT_CONSTANTS: (u32, &[(&str, f64)]) =
    include!(concat!(env!("OUT_DIR"), "/sort_constants.rs"));
/// Packs baked voxels for drawing.
pub const FIELD: &str = include_str!(concat!(env!("OUT_DIR"), "/field.wgsl"));
/// Converts a packed voxel field to a more compact format.
pub const ENCODE: &str = include_str!(concat!(env!("OUT_DIR"), "/encode.wgsl"));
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
pub const BAKE: &str = include_str!(concat!(env!("OUT_DIR"), "/bake.wgsl"));
/// Baking shader that uses hardware ray queries to find triangle hits.
pub const BAKE_RAYS: &str = include_str!(concat!(env!("OUT_DIR"), "/bake_rays.wgsl"));

/// Splits pixels between meshlets and voxels. Run `decide` once per camera before [`LEVELS`].
/// Both use the same bindings.
pub const SHARE: &str = include_str!(concat!(env!("OUT_DIR"), "/share.wgsl"));
/// Chooses a voxel size for every part. Run `fill` for a camera and each of its shadow maps
/// to list the voxels to draw.
pub const LEVELS: &str = include_str!(concat!(env!("OUT_DIR"), "/levels.wgsl"));
/// Draws the combined model's voxels using the list from [`LEVELS`].
pub const MODEL: &str = include_str!(concat!(env!("OUT_DIR"), "/model.wgsl"));

/// Selects visible meshlets and checks previously hidden ones again after the first draw.
#[cfg(feature = "meshlets")]
pub const PICK: &str = include_str!(concat!(env!("OUT_DIR"), "/pick.wgsl"));
/// Draws one instance per meshlet selected by [`PICK`].
#[cfg(feature = "meshlets")]
pub const MESHLETS: &str = include_str!(concat!(env!("OUT_DIR"), "/meshlets.wgsl"));
/// Vertex shaders that draw the meshlets selected by [`PICK`] with Bevy's materials.
#[cfg(feature = "meshlets")]
pub const MATERIALS: &str = include_str!(concat!(env!("OUT_DIR"), "/materials.wgsl"));
/// Draws far meshes selected by [`PICK`]. Supply 28 bytes per vertex in the layout
/// of `voxlets_far::ColoredMesh::packed`.
#[cfg(feature = "meshlets")]
pub const FAR: &str = include_str!(concat!(env!("OUT_DIR"), "/far.wgsl"));
/// Builds smaller depth maps for [`PICK`] to detect hidden meshlets. Supply reversed
/// depth, with 1 at the near plane and 0 in the distance.
#[cfg(feature = "meshlets")]
pub const PYRAMID: &str = include_str!(concat!(env!("OUT_DIR"), "/pyramid.wgsl"));

#[test]
fn shaders_validate() {
    for source in [
        #[cfg(feature = "meshlets")]
        PICK,
        #[cfg(feature = "meshlets")]
        MESHLETS,
        #[cfg(feature = "meshlets")]
        MATERIALS,
        #[cfg(feature = "meshlets")]
        FAR,
        #[cfg(feature = "meshlets")]
        PYRAMID,
        TREE,
        SORT,
        FIELD,
        ENCODE,
        GATHER,
        SHRINK,
        TEXELS,
        SPLIT,
        UNPACKED,
        SHARE,
        LEVELS,
        MODEL,
        BAKE,
        BAKE_RAYS,
        BIN,
        MASKS,
        COMPOSITE,
        include_str!(concat!(env!("OUT_DIR"), "/packet_check.wgsl")),
        RENDER,
        COUNTED,
        LISTS,
        LISTS_COUNTED,
        QUERY,
        QUERY_COUNTED,
        CUTS,
        CUTS_COUNTED,
        #[cfg(feature = "cut-study")]
        HIERARCHY,
        #[cfg(feature = "cut-study")]
        HIERARCHY_COUNTED,
    ] {
        let shader = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::RAY_QUERY,
        )
        .validate(&shader)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }
}
pub const MASKS: &str = include_str!(concat!(env!("OUT_DIR"), "/masks.wgsl"));
pub const BIN: &str = include_str!(concat!(env!("OUT_DIR"), "/bin.wgsl"));
pub const COMPOSITE: &str = include_str!(concat!(env!("OUT_DIR"), "/composite.wgsl"));
pub const RENDER: &str = include_str!(concat!(env!("OUT_DIR"), "/render.wgsl"));

/// Shared integer coverage test for the matching Bevy material.
pub const FADE: &str = include_str!("fade.wesl");

pub const COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/counted.wgsl"));

#[cfg(feature = "cut-study")]
pub const HIERARCHY: &str = include_str!(concat!(env!("OUT_DIR"), "/hierarchy.wgsl"));
#[cfg(feature = "cut-study")]
pub const HIERARCHY_COUNTED: &str =
    include_str!(concat!(env!("OUT_DIR"), "/hierarchy_counted.wgsl"));
pub const CUTS: &str = include_str!(concat!(env!("OUT_DIR"), "/cuts.wgsl"));
pub const CUTS_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/cuts_counted.wgsl"));
pub const LISTS: &str = include_str!(concat!(env!("OUT_DIR"), "/lists.wgsl"));
pub const LISTS_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/lists_counted.wgsl"));
pub const QUERY: &str = include_str!(concat!(env!("OUT_DIR"), "/query.wgsl"));
pub const QUERY_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/query_counted.wgsl"));

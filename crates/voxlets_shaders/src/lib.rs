//! WESL modules linked with a pinned Nibe revision at compile time.
/// Compute shader that groups triangles into a tree for faster ray searches.
pub const TREE: &str = include_str!(concat!(env!("OUT_DIR"), "/tree.wgsl"));
/// Compute shader that sorts items by their keys. Plan its steps with
/// `nibe_gpu::plan::SortPlan`.
pub const SORT: &str = include_str!(concat!(env!("OUT_DIR"), "/sort.wgsl"));
/// The number of threads per workgroup to plan for, and the pipeline constants that
/// [`SORT`] needs.
pub const SORT_CONSTANTS: (u32, &[(&str, f64)]) =
    include!(concat!(env!("OUT_DIR"), "/sort_constants.rs"));
/// Compute shader that packs baked voxels into the layout the renderer reads.
pub const FIELD: &str = include_str!(concat!(env!("OUT_DIR"), "/field.wgsl"));
/// Compute shader that stores packed voxels in one of the smaller formats.
pub const ENCODE: &str = include_str!(concat!(env!("OUT_DIR"), "/encode.wgsl"));
/// Compute shader that checks generated triangles and divides them by material.
pub const GATHER: &str = include_str!(concat!(env!("OUT_DIR"), "/gather.wgsl"));
/// Compute shader that prepares vertices for building meshlets.
pub const SPLIT: &str = include_str!(concat!(env!("OUT_DIR"), "/split.wgsl"));
/// Compute shader that checks meshlets after unpacking them.
pub const UNPACKED: &str = include_str!(concat!(env!("OUT_DIR"), "/unpacked.wgsl"));
/// Draws a texture at half its size or at the same size.
pub const SHRINK: &str = include_str!(concat!(env!("OUT_DIR"), "/shrink.wgsl"));
/// Compute shader that converts colour and normal maps for the baker.
pub const TEXELS: &str = include_str!(concat!(env!("OUT_DIR"), "/texels.wgsl"));
pub const BAKE: &str = include_str!(concat!(env!("OUT_DIR"), "/bake.wgsl"));
/// Baking shader that uses hardware ray queries to find triangle hits.
pub const BAKE_RAYS: &str = include_str!(concat!(env!("OUT_DIR"), "/bake_rays.wgsl"));

/// Compute shader that shares pixels between the meshlets and voxels of combined models, and
/// lists the voxels to draw.
pub const SHARE: &str = include_str!(concat!(env!("OUT_DIR"), "/share.wgsl"));
/// Draws the voxels that [`SHARE`] listed.
pub const MODEL: &str = include_str!(concat!(env!("OUT_DIR"), "/model.wgsl"));

/// Compute shader that chooses which meshlets to draw.
#[cfg(feature = "meshlets")]
pub const PICK: &str = include_str!(concat!(env!("OUT_DIR"), "/pick.wgsl"));
/// Draws the meshlets that [`PICK`] chose.
#[cfg(feature = "meshlets")]
pub const MESHLETS: &str = include_str!(concat!(env!("OUT_DIR"), "/meshlets.wgsl"));
/// Draws the meshlets of far meshes that [`PICK`] chose. Each vertex takes 28 bytes, packed
/// like `ColoredMesh::packed` in `voxlets_far`.
#[cfg(feature = "meshlets")]
pub const FAR: &str = include_str!(concat!(env!("OUT_DIR"), "/far.wgsl"));
/// Compute shader that makes the smaller copies of a depth buffer with which [`PICK`] finds
/// hidden meshlets.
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

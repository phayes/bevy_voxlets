//! WESL modules linked with a pinned Nibe revision at compile time.
/// Draws the combined model's voxels using the list from `voxlets::LEVELS`.
pub const MODEL: &str = include_str!(concat!(env!("OUT_DIR"), "/model.wgsl"));

/// Draws one instance per meshlet selected by `meshlets::PICK`.
#[cfg(feature = "meshlets")]
pub const MESHLETS: &str = include_str!(concat!(env!("OUT_DIR"), "/meshlets.wgsl"));
/// Vertex shaders that draw the meshlets selected by `meshlets::PICK` with Bevy's materials.
#[cfg(feature = "meshlets")]
pub const MATERIALS: &str = include_str!(concat!(env!("OUT_DIR"), "/materials.wgsl"));
/// Draws far meshes selected by `meshlets::PICK`. Supply 28 bytes per vertex in the layout
/// of `lodlets::far::ColoredMesh::packed`.
#[cfg(feature = "meshlets")]
pub const FAR: &str = include_str!(concat!(env!("OUT_DIR"), "/far.wgsl"));
/// Draws a far mesh before simplification in Bevy's deferred prepass.
#[cfg(feature = "meshlets")]
pub const DEFERRED_DRAW: &str = include_str!(concat!(env!("OUT_DIR"), "/proxy_deferred.wgsl"));

#[test]
fn shaders_validate() {
    for source in [
        #[cfg(feature = "meshlets")]
        MESHLETS,
        #[cfg(feature = "meshlets")]
        MATERIALS,
        #[cfg(feature = "meshlets")]
        FAR,
        #[cfg(feature = "meshlets")]
        DEFERRED_DRAW,
        MODEL,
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

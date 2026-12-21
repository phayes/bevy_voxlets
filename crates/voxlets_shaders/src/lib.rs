//! WESL modules linked with a pinned Nibe revision at compile time.
pub const BAKE: &str = include_str!(concat!(env!("OUT_DIR"), "/bake.wgsl"));

#[test]
fn shaders_validate() {
    for source in [
        BAKE,
        BIN,
        MASKS,
        COMPOSITE,
        include_str!(concat!(env!("OUT_DIR"), "/packet_check.wgsl")),
        RENDER,
        CULL,
        COUNTED,
        TABLE,
        TABLE_COUNTED,
        LISTS,
        LISTS_COUNTED,
        QUERY,
        QUERY_COUNTED,
        LOCAL,
        LOCAL_COUNTED,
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
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                | naga::valid::Capabilities::RAY_QUERY,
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

pub const CULL: &str = include_str!(concat!(env!("OUT_DIR"), "/cull.wgsl"));

pub const COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/counted.wgsl"));

pub const TABLE: &str = include_str!(concat!(env!("OUT_DIR"), "/table.wgsl"));
#[cfg(feature = "cut-study")]
pub const HIERARCHY: &str = include_str!(concat!(env!("OUT_DIR"), "/hierarchy.wgsl"));
#[cfg(feature = "cut-study")]
pub const HIERARCHY_COUNTED: &str =
    include_str!(concat!(env!("OUT_DIR"), "/hierarchy_counted.wgsl"));
pub const CUTS: &str = include_str!(concat!(env!("OUT_DIR"), "/cuts.wgsl"));
pub const CUTS_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/cuts_counted.wgsl"));
pub const TABLE_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/table_counted.wgsl"));
pub const LISTS: &str = include_str!(concat!(env!("OUT_DIR"), "/lists.wgsl"));
pub const LISTS_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/lists_counted.wgsl"));
pub const QUERY: &str = include_str!(concat!(env!("OUT_DIR"), "/query.wgsl"));
pub const QUERY_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/query_counted.wgsl"));
pub const LOCAL: &str = include_str!(concat!(env!("OUT_DIR"), "/local.wgsl"));
pub const LOCAL_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/local_counted.wgsl"));

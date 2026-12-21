//! WESL modules linked with a pinned Nibe revision at compile time.
pub const BAKE: &str = include_str!(concat!(env!("OUT_DIR"), "/bake.wgsl"));

#[test]
fn shaders_validate() {
    for source in [BAKE, RENDER, CULL, COUNTED, TABLE, TABLE_COUNTED] {
        let shader = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        )
        .validate(&shader)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }
}
pub const RENDER: &str = include_str!(concat!(env!("OUT_DIR"), "/render.wgsl"));

/// Shared integer coverage test for the matching Bevy material.
pub const FADE: &str = include_str!("fade.wesl");

pub const CULL: &str = include_str!(concat!(env!("OUT_DIR"), "/cull.wgsl"));

pub const COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/counted.wgsl"));

pub const TABLE: &str = include_str!(concat!(env!("OUT_DIR"), "/table.wgsl"));
pub const TABLE_COUNTED: &str = include_str!(concat!(env!("OUT_DIR"), "/table_counted.wgsl"));

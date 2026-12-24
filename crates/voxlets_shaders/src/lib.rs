//! WESL modules linked with a pinned Nibe revision at compile time.
/// Draws a combined model's voxels into Bevy's G-buffer.
pub const MODEL: &str = include_str!(concat!(env!("OUT_DIR"), "/model.wgsl"));
/// The same, for voxels that change colour. Append a WGSL function to it:
/// `fn recolor(color: vec3f, world: vec3f, normal: vec3f, values: array<vec4f, 4>) -> vec3f`.
/// It gets the values from a uniform buffer at group 3, binding 0.
pub const RECOLORED_MODEL: &str = include_str!(concat!(env!("OUT_DIR"), "/recolored_model.wgsl"));

/// Draws a combined model's meshlets into Bevy's G-buffer with a plain matte surface.
#[cfg(feature = "meshlets")]
pub const MESHLETS: &str = include_str!(concat!(env!("OUT_DIR"), "/meshlets.wgsl"));
/// Vertex shaders that draw meshlets with Bevy's materials.
#[cfg(feature = "meshlets")]
pub const MATERIALS: &str = include_str!(concat!(env!("OUT_DIR"), "/materials.wgsl"));
/// The same, for meshlets that move. Append a WGSL function to it:
/// `fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f`.
#[cfg(feature = "meshlets")]
pub const MOVING_MATERIALS: &str = include_str!(concat!(env!("OUT_DIR"), "/moving_materials.wgsl"));
/// Draws far meshes into Bevy's G-buffer.
#[cfg(feature = "meshlets")]
pub const FAR: &str = include_str!(concat!(env!("OUT_DIR"), "/far.wgsl"));
/// The same, for far meshes that change colour. Append `recolor` as for [`RECOLORED_MODEL`].
#[cfg(feature = "meshlets")]
pub const RECOLORED_FAR: &str = include_str!(concat!(env!("OUT_DIR"), "/recolored_far.wgsl"));
/// Draws a far mesh before simplification in Bevy's deferred prepass.
#[cfg(feature = "meshlets")]
pub const DEFERRED_DRAW: &str = include_str!(concat!(env!("OUT_DIR"), "/proxy_deferred.wgsl"));

#[test]
fn shaders_validate() {
    // What an app would append.
    #[cfg(feature = "meshlets")]
    const DISPLACE: &str = "
        fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f { return time * (world - root); }
    ";
    const RECOLOR: &str = "
        fn recolor(color: vec3f, world: vec3f, normal: vec3f, values: array<vec4f, 4>) -> vec3f {
            return color * values[3].xyz + world * normal;
        }
    ";
    for source in [
        #[cfg(feature = "meshlets")]
        MESHLETS,
        #[cfg(feature = "meshlets")]
        MATERIALS,
        #[cfg(feature = "meshlets")]
        &(MOVING_MATERIALS.to_owned() + DISPLACE),
        #[cfg(feature = "meshlets")]
        FAR,
        #[cfg(feature = "meshlets")]
        &(RECOLORED_FAR.to_owned() + RECOLOR),
        #[cfg(feature = "meshlets")]
        DEFERRED_DRAW,
        MODEL,
        &(RECOLORED_MODEL.to_owned() + RECOLOR),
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

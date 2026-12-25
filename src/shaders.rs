//! Compiled shaders that draw into Bevy's G-buffer and shadow maps.

macro_rules! shader {
    ($name:literal) => {
        include_str!(concat!(env!("OUT_DIR"), "/", $name, ".wgsl"))
    };
}

/// Draws voxels.
pub(crate) const MODEL: &str = shader!("model");
/// The same, for voxels that change color. Append a WGSL function to it:
/// `fn recolor(color: vec3f, world: vec3f, normal: vec3f, values: array<vec4f, 4>) -> vec3f`.
/// It gets the values from a uniform buffer at group 3, binding 0.
pub(crate) const RECOLORED_MODEL: &str = shader!("recolored_model");
/// Draws meshlets with a plain matte surface.
pub(crate) const MESHLETS: &str = shader!("meshlets");
/// Vertex shaders that draw meshlets with Bevy's materials.
pub(crate) const MATERIALS: &str = shader!("materials");
/// The same, for meshlets that move. Append a WGSL function to it:
/// `fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f`.
pub(crate) const MOVING_MATERIALS: &str = shader!("moving_materials");
/// Draws far meshes.
pub(crate) const FAR: &str = shader!("far");
/// The same, for far meshes that change color. Append `recolor` as for [`RECOLORED_MODEL`].
pub(crate) const RECOLORED_FAR: &str = shader!("recolored_far");
/// Adds a stored shadow layer to a shadow map.
pub(crate) const COMPOSITE: &str = shader!("composite");

#[test]
fn shaders_validate() {
    // What an app would append.
    const DISPLACE: &str = "
        fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f { return time * (world - root); }
    ";
    const RECOLOR: &str = "
        fn recolor(color: vec3f, world: vec3f, normal: vec3f, values: array<vec4f, 4>) -> vec3f {
            return color * values[3].xyz + world * normal;
        }
    ";
    for source in [
        MODEL,
        &(RECOLORED_MODEL.to_owned() + RECOLOR),
        MESHLETS,
        MATERIALS,
        &(MOVING_MATERIALS.to_owned() + DISPLACE),
        FAR,
        &(RECOLORED_FAR.to_owned() + RECOLOR),
        COMPOSITE,
    ] {
        let shader = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), default())
            .validate(&shader)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }

    fn default() -> naga::valid::Capabilities {
        naga::valid::Capabilities::default()
    }
}

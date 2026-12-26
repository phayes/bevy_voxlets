//! Compiled shaders that draw into Bevy's G-buffer and shadow maps.

macro_rules! shader {
    ($name:literal) => {
        include_str!(concat!(env!("OUT_DIR"), "/", $name, ".wgsl"))
    };
}

pub(crate) const EARLY_MODEL: &str = shader!("early_model");
pub(crate) const EARLY_RECOLORED_MODEL: &str = shader!("early_recolored_model");
pub(crate) const PLACEMENT_BYTES: u32 = 176;
/// Selection with Bevy's per-placement mesh writer enabled.
pub(crate) const PICK: &str = shader!("pick");
/// Draws voxels.
pub(crate) const MODEL: &str = shader!("model");
/// Draws voxels with a custom colour function. Append the WGSL `recolor` function
/// described by [`LodColorPlugin`](crate::LodColorPlugin). Its shared values come from
/// the uniform buffer at group 3, binding 0.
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
        fn recolor(
            color: vec3f, world: vec3f, normal: vec3f, custom: vec2u, values: array<vec4f, 4>,
        ) -> vec3f {
            return color * values[custom.x & 3u].xyz + world * normal;
        }
    ";
    let mut boxes = 0;
    for source in [
        MODEL,
        &(RECOLORED_MODEL.to_owned() + RECOLOR),
        PICK,
        MESHLETS,
        MATERIALS,
        &(MOVING_MATERIALS.to_owned() + DISPLACE),
        FAR,
        &(RECOLORED_FAR.to_owned() + RECOLOR),
        COMPOSITE,
    ] {
        let validate = |source: &str, able| {
            let shader = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), able)
                .validate(&shader)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            shader
        };
        // Devices without early depth tests get the shader without them.
        validate(source, default());
        let able = default() | naga::valid::Capabilities::EARLY_DEPTH_TEST;
        let shader = validate(source, able);
        // Each voxel box must fit the 256 bytes reserved for its instance.
        for (_, ty) in shader.types.iter() {
            if let (Some(name), naga::TypeInner::Struct { span, .. }) = (&ty.name, &ty.inner)
                && name.contains("Instance")
            {
                assert_eq!(*span, 256, "{name}");
                boxes += 1;
            }
        }
    }
    assert_eq!(boxes, 2);
    for source in [EARLY_MODEL, &(EARLY_RECOLORED_MODEL.to_owned() + RECOLOR)] {
        let shader = naga::front::wgsl::parse_str(source).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            default() | naga::valid::Capabilities::EARLY_DEPTH_TEST,
        )
        .validate(&shader)
        .unwrap();
    }

    fn default() -> naga::valid::Capabilities {
        naga::valid::Capabilities::default()
    }
}

#[test]
fn placement_rows_match_bevy_mesh_uniforms() {
    use bevy::{
        pbr::MeshUniform,
        prelude::*,
        render::render_resource::{ShaderType, encase::StorageBuffer},
    };

    let shader = naga::front::wgsl::parse_str(PICK).unwrap();
    let (_, table) = shader
        .global_variables
        .iter()
        .find(|(_, v)| {
            v.binding
                .as_ref()
                .is_some_and(|b| b.group == 0 && b.binding == 13)
        })
        .unwrap();
    let naga::TypeInner::Array { base, stride, .. } = shader.types[table.ty].inner else {
        panic!("missing placement table")
    };
    assert_eq!(stride, PLACEMENT_BYTES);
    assert_eq!(MeshUniform::min_size().get(), u64::from(stride));
    let naga::TypeInner::Struct { ref members, .. } = shader.types[base].inner else {
        panic!("missing placement row")
    };

    // Compare named fields, including adjacent u32s that could trade places
    // without changing the stride. Our tint occupies the first lightmap word.
    let mut buffer = StorageBuffer::new(Vec::new());
    buffer
        .write(&MeshUniform {
            world_from_local: [Vec4::splat(1.); 3],
            previous_world_from_local: [Vec4::splat(2.); 3],
            local_from_world_transpose_a: [Vec4::splat(3.); 2],
            local_from_world_transpose_b: 4.,
            flags: 5,
            lightmap_uv_rect: UVec2::new(6, 7),
            first_vertex_index: 8,
            current_skin_index: 9,
            material_and_lightmap_bind_group_slot: 10,
            tag: 11,
            morph_descriptor_index: 12,
            metadata_index: 13,
        })
        .unwrap();
    let bytes = buffer.into_inner();
    let names = [
        "world",
        "previous",
        "turn",
        "turn_last",
        "flags",
        "color",
        "lightmap",
        "first_vertex",
        "skin",
        "material",
        "tag",
        "morph",
        "metadata",
    ];
    assert_eq!(members.len(), names.len());
    for (i, name) in names.into_iter().enumerate() {
        let member = members
            .iter()
            .find(|m| m.name.as_deref() == Some(name))
            .unwrap_or_else(|| panic!("missing {name}"));
        let at = member.offset as usize;
        let word = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let marker = i as u32 + 1;
        assert_eq!(
            word,
            if i < 4 {
                (marker as f32).to_bits()
            } else {
                marker
            },
            "{name}"
        );
    }
}

#[test]
fn shared_view_uniforms_match_bevy_and_the_shaders() {
    use bevy::{
        core_pipeline::prepass::PreviousViewData,
        render::{render_resource::ShaderType, view::ViewUniform},
    };
    use lodlets::view::{PreviousUniform as Previous, ViewUniform as Current};

    let shader = naga::front::wgsl::parse_str(MODEL).unwrap();
    let offsets = |name: &str| {
        shader
            .types
            .iter()
            .find_map(|(_, ty)| {
                let naga::TypeInner::Struct { members, .. } = &ty.inner else {
                    return None;
                };
                ty.name.as_ref()?.ends_with(name).then(|| {
                    members
                        .iter()
                        .map(|m| u64::from(m.offset))
                        .collect::<Vec<_>>()
                })
            })
            .unwrap_or_else(|| panic!("missing {name}"))
    };
    assert_eq!(offsets("View"), Current::OFFSETS);
    assert_eq!(offsets("Previous"), Previous::OFFSETS);
    for (i, offset) in Current::OFFSETS.into_iter().enumerate() {
        assert_eq!(ViewUniform::METADATA.offset(i), offset, "view field {i}");
    }
    for (i, offset) in Previous::OFFSETS.into_iter().enumerate() {
        assert_eq!(
            PreviousViewData::METADATA.offset(i),
            offset,
            "previous field {i}"
        );
    }
}

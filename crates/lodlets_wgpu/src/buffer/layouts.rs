//! Check the example's actual shader interfaces without creating a device.
use super::Row;
use crate::meshlets::meshes::Batch;
use naga::{
    Module, TypeInner,
    valid::{Capabilities, ValidationFlags, Validator},
};
use std::mem::offset_of;
use wesl::{Compiler, resolver::StandardResolver};

fn compile(name: &str, early: bool) -> Module {
    let mut resolver = StandardResolver::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/lodlets_renderer"
    ));
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    compiler.options.features.set("early_depth", early);
    let source = compiler
        .compile_module(&format!("package::{name}").parse().unwrap())
        .unwrap()
        .to_string();
    let shader = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    let mut caps = Capabilities::default();
    if early {
        caps |= Capabilities::EARLY_DEPTH_TEST;
    }
    Validator::new(ValidationFlags::all(), caps)
        .validate(&shader)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    shader
}

fn interface(shader: &Module, groups: &[&[u32]], id: u16) {
    let mut bindings: Vec<_> = shader
        .global_variables
        .iter()
        .filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding)))
        .collect();
    bindings.sort_unstable();
    let expected: Vec<_> = groups
        .iter()
        .enumerate()
        .flat_map(|(group, slots)| slots.iter().map(move |&slot| (group as u32, slot)))
        .collect();
    assert_eq!(bindings, expected);
    let ids: Vec<_> = shader.overrides.iter().map(|(_, value)| value.id).collect();
    assert_eq!(ids, [Some(id)]);
}

fn layout<T>(shader: &Module, name: &str, offsets: &[usize]) {
    let (members, span) = shader
        .types
        .iter()
        .find_map(|(_, ty)| {
            let TypeInner::Struct { members, span } = &ty.inner else {
                return None;
            };
            ty.name.as_ref()?.ends_with(name).then_some((members, span))
        })
        .unwrap_or_else(|| panic!("missing {name}"));
    assert_eq!(*span as usize, size_of::<T>(), "{name}");
    let compiled: Vec<_> = members.iter().map(|m| m.offset as usize).collect();
    assert_eq!(compiled, offsets, "{name}");
}

#[test]
fn triangles_and_far_meshes_share_object_and_batch_layouts() {
    let mesh = compile("meshlets", false);
    let far = compile("far", false);
    let frame = &[0, 1, 2, 3];
    let views = &[0, 1];
    interface(
        &mesh,
        &[frame, &[0, 1, 2, 3, 4, 5, 6, 7], views, &[0, 1]],
        1,
    );
    interface(&far, &[frame, &[0, 1, 2, 3, 4], views, &[0]], 1);

    macro_rules! offsets {
        ($ty:ty, $($field:ident),+) => { &[$(offset_of!($ty, $field)),+] };
    }
    for shader in [&mesh, &far] {
        layout::<Row>(
            shader,
            "Row",
            offsets!(Row, world, inverse, previous, custom, seed, place),
        );
        layout::<Batch>(
            shader,
            "Batch",
            offsets!(
                Batch,
                color,
                sphere,
                low,
                first_placed,
                high,
                most_placed,
                tests,
                first_visible,
                most_visible,
                mesh_groups,
                mesh_meshlets,
                width,
                cutoff,
                normal_scale,
                flags,
                corners,
                words,
                sharpness,
                phase,
                material,
                mesh_flags,
                clip_from_view,
                image,
                near,
                shadow,
                glow,
                roughness,
                metallic,
                reflectance,
                mesh_triangles,
                first_left_out,
                first_vertex_color,
                first_placement_color,
                pad
            ),
        );
    }
}

#[test]
fn voxel_capability_variants_have_the_same_bindings() {
    for early in [false, true] {
        let shader = compile("voxels", early);
        interface(&shader, &[&[0, 1, 2, 4, 18, 19], &[0], &[], &[0]], 2);
        let fragments = shader
            .entry_points
            .iter()
            .filter(|e| e.stage == naga::ShaderStage::Fragment);
        assert_eq!(fragments.clone().count(), 3);
        for entry in fragments {
            assert_eq!(entry.early_depth_test.is_some(), early, "{}", entry.name);
        }
    }
}

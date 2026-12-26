//! Import checks for generated glTF models and optional local tree files.
use glam::{Vec2, Vec3};
use lodlets::voxels::bake::{Fit, Settings, Wrap};
use lodlets::{ModelConfig, ModelPlan, SourceModel, TagOrigin, Use};
use serde_json::{Value, json};
use std::path::Path;

mod glb;
use glb::Glb;

const QUAD: [[f32; 3]; 4] = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
const UVS: [[f32; 2]; 4] = [[0., 1.], [1., 1.], [1., 0.], [0., 0.]];

/// Builds a square with one `Bark` triangle and one `Leaf` triangle. Edit the scene before saving.
fn square(edit: impl FnOnce(&mut Value)) -> Vec<u8> {
    let mut glb = Glb::default();
    let positions = glb.floats(&QUAD);
    let [first, second] = [[0, 1, 2], [0, 2, 3]].map(|f| glb.indices(&f));
    let part = |indices, material| json!({"attributes": {"POSITION": positions}, "indices": indices, "material": material});
    let mut scene = json!({
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "Stump", "mesh": 0}],
        "meshes": [{"name": "Tree", "primitives": [part(first, 0), part(second, 1)]}],
        "materials": [{"name": "Bark"}, {"name": "Leaf"}]
    });
    edit(&mut scene);
    glb.finish(scene)
}

fn config(text: &str) -> ModelConfig {
    ModelConfig::from_yaml(text).unwrap()
}

/// Imports a self-contained file with default settings.
fn import(bytes: &[u8]) -> anyhow::Result<SourceModel> {
    SourceModel::from_gltf(bytes, None, &ModelConfig::default())
}

fn failure(bytes: &[u8]) -> String {
    match import(bytes) {
        Ok(_) => panic!("the import should fail"),
        Err(error) => format!("{error:#}"),
    }
}

#[test]
fn copies_share_a_mesh_and_keep_scene_order() {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let bytes = square(|scene| {
        scene["scenes"][0]["nodes"] = json!([2, 0]);
        scene["nodes"] = json!([
            {"name": "last", "mesh": 0},
            {"name": "inner", "mesh": 0, "translation": [1, 0, 0]},
            {"name": "outer", "children": [3, 1], "translation": [0, 0, 5],
             "rotation": [0, 0, half, half], "scale": [2, 2, 2]},
            {"name": "mirrored", "mesh": 0, "scale": [-1, 1, 1]}
        ]);
    });
    let model = import(&bytes).unwrap();
    assert_eq!(model.meshes.len(), 2);
    let placements = &model.scene.placements;
    let names: Vec<_> = placements
        .iter()
        .map(|p| (p.node_name.as_deref().unwrap(), p.surface))
        .collect();
    assert_eq!(
        names,
        [
            ("mirrored", 0),
            ("mirrored", 1),
            ("inner", 0),
            ("inner", 1),
            ("last", 0),
            ("last", 1)
        ]
    );
    // Scale by two, turn X onto Y, then lift by five.
    let inner = placements[2].transform;
    let moved = inner.transform_point3(Vec3::X);
    assert!((moved - Vec3::new(0., 4., 5.)).length() < 1e-6, "{moved}");
    assert!(placements[0].transform.determinant() < 0.);
}

#[test]
fn tags_follow_the_documented_order() {
    let settings = config(
        "voxlets: { edges: [0.1] }
tags: { a: {}, b: {}, c: {}, d: {}, Stump: {}, Tree: {}, Bark: {} }",
    );
    // Remove the winning tag at each step. The next match should take over for Bark.
    let steps: [(&str, Option<&str>, TagOrigin); 8] = [
        ("", Some("a"), TagOrigin::Object),
        ("/nodes/0/extras", Some("b"), TagOrigin::Primitive),
        ("/meshes/0/primitives/0/extras", Some("c"), TagOrigin::Mesh),
        ("/meshes/0/extras", Some("d"), TagOrigin::Material),
        ("/materials/0/extras", Some("Stump"), TagOrigin::ObjectName),
        ("/nodes/0/name", Some("Tree"), TagOrigin::MeshName),
        ("/meshes/0/name", Some("Bark"), TagOrigin::MaterialName),
        ("/materials/0/name", None, TagOrigin::Default),
    ];
    for (step, (_, tag, origin)) in steps.iter().enumerate() {
        let bytes = square(|scene| {
            scene["nodes"][0]["extras"] = json!({"bake_tag": "a", "other": 3});
            scene["meshes"][0]["primitives"][0]["extras"] = json!({"bake_tag": "b"});
            scene["meshes"][0]["extras"] = json!({"bake_tag": "c"});
            scene["materials"][0]["extras"] = json!({"bake_tag": "d"});
            for (path, _, _) in &steps[1..=step] {
                let (parent, key) = path.rsplit_once('/').unwrap();
                let parent = scene.pointer_mut(parent).unwrap();
                parent.as_object_mut().unwrap().remove(key).unwrap();
            }
        });
        let model = import(&bytes).unwrap();
        let plan = ModelPlan::new(&model.scene, &settings).unwrap();
        assert_eq!(plan.origins[0], *origin);
        let part = plan.parts.iter().find(|p| p.placements.contains(&0));
        assert_eq!(part.unwrap().tag.as_deref(), *tag);
    }
}

#[test]
fn tag_mistakes_name_the_object() {
    let bytes = square(|scene| scene["nodes"][0]["extras"] = json!({"bake_tag": "Wod"}));
    let model = import(&bytes).unwrap();
    let error = ModelPlan::new(&model.scene, &config("tags: { Wood: {} }")).unwrap_err();
    let error = error.to_string();
    assert!(error.contains("Stump") && error.contains("Wod"), "{error}");

    let bytes = square(|scene| scene["nodes"][0]["extras"] = json!({"bake_tag": 7}));
    assert!(failure(&bytes).contains("Stump"));

    let model = import(&square(|_| ())).unwrap();
    let error = ModelPlan::new(
        &model.scene,
        &config("tags: { Leaf: { lod: [meshlets, voxlets] } }"),
    );
    let error = error.unwrap_err().to_string();
    assert!(
        error.contains("Leaf") && error.contains("voxlets.edges"),
        "{error}"
    );
}

#[test]
fn unsupported_features_are_named() {
    type Edit = fn(&mut Value);
    let cases: [(Edit, &[&str]); 7] = [
        (
            |s| {
                s["skins"] = json!([{"joints": [0]}]);
                s["nodes"][0]["skin"] = json!(0);
            },
            &["Stump", "skinning"],
        ),
        (
            |s| s["meshes"][0]["primitives"][0]["targets"] = json!([{"POSITION": 0}]),
            &["Stump", "shape keys"],
        ),
        (
            |s| s["materials"][1]["alphaMode"] = json!("BLEND"),
            &["Stump", "Tree", "transparency"],
        ),
        (
            |s| s["meshes"][0]["primitives"][0]["mode"] = json!(1),
            &["Stump", "Tree", "lines"],
        ),
        (
            |s| s["nodes"][0]["scale"] = json!([1, 0, 1]),
            &["Stump", "flat"],
        ),
        (
            |s| {
                s["scenes"][0]["nodes"] = json!([0, 1]);
                s["nodes"][1] = json!({"children": [0]});
            },
            &["Stump", "twice"],
        ),
        (|s| s["nodes"][0] = json!({}), &["no triangles"]),
    ];
    for (edit, expected) in cases {
        let error = failure(&square(|scene| {
            scene["nodes"].as_array_mut().unwrap().push(json!({}));
            edit(scene);
        }));
        for word in expected {
            assert!(error.contains(word), "{word}: {error}");
        }
    }
}

#[test]
fn a_masked_card_bakes_with_no_special_handling() {
    let mut glb = Glb::default();
    let positions = glb.floats(&QUAD);
    let normals = glb.floats(&[[0., 0., 1.]; 4]);
    let uvs = glb.floats(&UVS);
    let indices = glb.indices(&[0, 1, 2, 0, 2, 3]);
    // The left half of the picture is a hole and the right half is green.
    let hole = [255, 0, 0, 0];
    let leaf = [0, 255, 0, 255];
    let color = glb.png(2, &[hole, leaf, hole, leaf]);
    let normal = glb.png(1, &[[128, 128, 255, 255]]);
    // Moving the texture by half its width swaps the two halves.
    let moved = json!({"KHR_texture_transform": {"offset": [0.5, 0]}});
    let bytes = glb.finish(json!({
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": positions, "NORMAL": normals, "TEXCOORD_0": uvs},
            "indices": indices, "material": 0
        }]}],
        "samplers": [{"magFilter": 9728}],
        "images": [
            {"bufferView": color, "mimeType": "image/png"},
            {"bufferView": normal, "mimeType": "image/png"}
        ],
        "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}],
        "extensionsUsed": ["KHR_texture_transform"],
        "materials": [{
            "extras": {"bake_tag": "card"},
            "alphaMode": "MASK", "alphaCutoff": 0.4, "doubleSided": true,
            "pbrMetallicRoughness": {
                "metallicFactor": 0,
                "baseColorTexture": {"index": 0, "extensions": moved}
            },
            "normalTexture": {"index": 1, "scale": 0.5, "extensions": moved}
        }]
    }));

    let model = import(&bytes).unwrap();
    assert_eq!(model.warnings, Vec::<String>::new());
    let material = &model.scene.materials[0];
    assert_eq!((material.cutoff, material.smooth), (Some(0.4), false));
    assert_eq!(material.wrap, [Wrap::Repeat; 2]);
    let vertices = &model.meshes[0].vertices;
    assert_eq!(vertices[1].uv, Vec2::new(1.5, 1.));
    assert!(vertices.iter().all(|v| (v.tangent.x - 1.).abs() < 1e-5));

    let settings = config(
        "voxlets: { edges: [0.25] }
tags: { card: { lod: [meshlets, voxlets], fit: directional } }",
    );
    let plan = ModelPlan::new(&model.scene, &settings).unwrap();
    assert_eq!(plan.parts[0].policy.fit, Fit::Directional);
    let source = plan.parts[0].source(&model, &settings).unwrap();
    let grid = lodlets::voxels::bake::Grid {
        lower: Vec3::new(0., 0., -0.1),
        edge: 0.25,
        dims: glam::UVec3::splat(4),
    };
    let level = source
        .prepare()
        .unwrap()
        .cpu_level(grid, Settings::default())
        .unwrap();
    // Green moves to the left half, which leaves the hole on the right.
    for (x, solid) in [(0, true), (1, true), (2, false), (3, false)] {
        let cell = level.record(glam::UVec3::new(x, 1, 0));
        assert_eq!(cell.map(|c| c[0] & 0xffffff), solid.then_some(0xff00));
    }
}

/// Builds a square with colour and normal maps. Edit the buffers or scene before saving.
/// Accessor indices follow insertion order.
fn textured(edit: impl FnOnce(&mut Glb, &mut Value)) -> Vec<u8> {
    let mut glb = Glb::default();
    let positions = glb.floats(&QUAD);
    let normals = glb.floats(&[[0., 0., 1.]; 4]);
    let uvs = glb.floats(&UVS);
    let tangents = glb.floats(&[[0., 1., 0., 1.]; 4]);
    let indices = glb.indices(&[0, 1, 2, 0, 2, 3]);
    let colors = glb.floats(&[[0.5, 0.5, 0.5, 1.]; 4]);
    let clear = glb.floats(&[[1., 1., 1., 0.5]; 4]);
    assert_eq!((colors, clear), (5, 6));
    let picture = glb.png(2, &[[255, 0, 0, 0], [0, 0, 255, 255]]);
    let bumps = glb.png(1, &[[128, 128, 255, 255]]);
    let mut scene = json!({
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {
                "POSITION": positions, "NORMAL": normals, "TEXCOORD_0": uvs,
                "TANGENT": tangents
            },
            "indices": indices, "material": 1
        }]}],
        "images": [
            {"bufferView": picture, "mimeType": "image/png"},
            {"bufferView": bumps, "mimeType": "image/png"}
        ],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [
            {"name": "Unused", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
             "normalTexture": {"index": 0, "texCoord": 1}},
            {"name": "Used", "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0}, "metallicFactor": 0},
             "normalTexture": {"index": 1}}
        ]
    });
    edit(&mut glb, &mut scene);
    glb.finish(scene)
}

#[test]
fn unused_materials_are_left_out() {
    // Only the unused material requests different coordinates for its two maps.
    let model = import(&textured(|_, _| ())).unwrap();
    let names: Vec<_> = model.scene.materials.iter().map(|m| &m.name).collect();
    assert_eq!(names, [&Some("Used".to_owned())]);
    assert_eq!(model.scene.surfaces[0].material, 0);
    assert_eq!(model.meshes[0].material, 0);
    assert_eq!(model.images.len(), 2);
}

#[test]
fn opaque_materials_ignore_opacity() {
    for (mode, expected) in [
        ("OPAQUE", glam::Vec4::new(0.5, 0., 0.5, 1.)),
        ("MASK", glam::Vec4::new(0., 0., 1., 0.5)),
    ] {
        let bytes = textured(|_, s| s["materials"][1]["alphaMode"] = json!(mode));
        let model = import(&bytes).unwrap();
        let small = model.bake_material(0, 1).unwrap();
        assert_eq!(small.texels[0].rgba, expected, "{mode}");
    }
}

#[test]
fn stored_tangents_need_stored_normals() {
    let tangent = |bytes: &[u8]| {
        let model = import(bytes).unwrap();
        model.meshes[0].vertices[0].tangent.truncate()
    };
    assert_eq!(tangent(&textured(|_, _| ())), Vec3::Y);
    // Without stored normals, the new tangent should follow the texture along X.
    let flat = textured(|_, s| {
        let attributes = &mut s["meshes"][0]["primitives"][0]["attributes"];
        attributes.as_object_mut().unwrap().remove("NORMAL");
    });
    assert!((tangent(&flat) - Vec3::X).length() < 1e-5);
}

#[test]
fn unreadable_vertex_data_is_an_error() {
    for (accessor, name) in [
        (0, "positions"),
        (1, "normals"),
        (2, "texture positions"),
        (3, "tangents"),
        (4, "triangle list"),
    ] {
        // Try an oversized count, an empty list and an invalid component type.
        for (key, value) in [
            ("count", json!(999_999)),
            ("count", json!(0)),
            ("componentType", json!(5120)),
        ] {
            let error = failure(&textured(|glb, _| glb.accessor(accessor)[key] = value));
            assert!(error.contains(&format!("{name} can't be read")), "{error}");
        }
    }
    let error = failure(&textured(|glb, _| {
        glb.accessor(0)["byteOffset"] = json!(usize::MAX)
    }));
    assert!(error.contains("positions can't be read"), "{error}");
    let error = failure(&textured(|glb, _| {
        glb.accessor(0)["sparse"] = json!({
            "count": 1,
            "indices": {"bufferView": 4, "componentType": 5125},
            "values": {"bufferView": 0},
        });
    }));
    assert!(error.contains("sparse data isn't supported"), "{error}");
    let error = failure(&textured(|glb, _| {
        glb.picture(7)["byteLength"] = json!(999_999)
    }));
    assert!(error.contains("past the end"), "{error}");
}

#[test]
fn a_crown_of_copies_splits_by_position() {
    // A trunk, and 300 copies of one leaf in a row, listed out of order.
    let bytes = square(|scene| {
        let mut nodes = vec![json!({"mesh": 0})];
        nodes.extend((0..300).map(|i| json!({"mesh": 1, "translation": [i * 7 % 300, 0, 0]})));
        scene["scenes"][0]["nodes"] = (0..nodes.len()).collect();
        scene["nodes"] = json!(nodes);
        let mut parts = scene["meshes"][0]["primitives"].take();
        let leaf = parts.as_array_mut().unwrap().pop().unwrap();
        scene["meshes"] = json!([{"primitives": parts}, {"primitives": [leaf]}]);
        scene["materials"][1]["pbrMetallicRoughness"] = json!({"baseColorFactor": [0, 1, 0, 1]});
    });
    let model = import(&bytes).unwrap();
    assert_eq!((model.meshes.len(), model.scene.placements.len()), (2, 301));
    let settings = config(
        "voxlets: { edges: [0.5] }
tags: { Bark: { lod: [meshlets] }, Leaf: { lod: [meshlets, voxlets], split: 64 } }",
    );
    let plan = ModelPlan::new(&model.scene, &settings).unwrap();
    let mut covered = vec![];
    for part in plan.parts.iter().filter(|p| p.policy.lod.own == Use::Both) {
        assert!(part.placements.len() <= 64);
        let source = part.source(&model, &settings).unwrap();
        assert_eq!((source.meshes.len(), source.materials.len()), (1, 1));
        assert_eq!(source.materials[0].texels[0].rgba.truncate(), Vec3::Y);

        // Each part is one unbroken stretch of the row.
        let place = |&i: &usize| model.scene.placements[i].transform.w_axis.x as usize;
        let mut places: Vec<_> = part.placements.iter().map(place).collect();
        places.sort_unstable();
        assert!(places.windows(2).all(|w| w[0] + 1 == w[1]), "{places:?}");
        covered.extend(places);
    }
    covered.sort_unstable();
    assert_eq!(covered, (0..300).collect::<Vec<_>>());

    // The merged part covers all 300 placements.
    let merged = plan.parts.iter().position(|p| p.merges > 0).unwrap();
    let (merged, pieces) = plan.parts[merged..].split_first().unwrap();
    assert_eq!((merged.policy.lod.own, merged.merges), (Use::Voxlets, 5));
    assert!(pieces[..5].iter().all(|p| p.policy.lod.own == Use::Both));
    let places = &merged.source(&model, &settings).unwrap().placements;
    assert_eq!((places.len(), plan.parts.len()), (300, 7));

    // Smaller voxels or a higher `switch` can put this 300-unit row over the merge limit.
    let merges = |edge: f32, switch: f32| {
        let settings = config(&format!(
            "voxlets: {{ edges: [{edge}] }}
tags: {{ Bark: {{ lod: [meshlets] }}, Leaf: {{ lod: [meshlets, voxlets], split: 64, switch: {switch} }} }}"
        ));
        let plan = ModelPlan::new(&model.scene, &settings).unwrap();
        plan.parts.iter().map(|p| p.merges).sum::<usize>()
    };
    assert_eq!([merges(0.32, 1.), merges(0.27, 1.)], [5, 0]);
    assert_eq!([merges(0.5, 1.5), merges(0.5, 1.9)], [5, 0]);

    // Disable merging even though the row fits.
    let settings = config(
        "voxlets: { edges: [0.5] }
defaults: { merge: false }
tags: { Bark: { lod: [meshlets] }, Leaf: { lod: [meshlets, voxlets], split: 64 } }",
    );
    let plan = ModelPlan::new(&model.scene, &settings).unwrap();
    assert_eq!((plan.parts.len(), plan.parts[0].merges), (6, 0));
    assert!(plan.parts.iter().all(|part| part.merges == 0));
}

#[test]
fn groups_too_large_for_one_grid_stay_divided() {
    // Place a leaf at each corner of a cube with 90-unit edges.
    let bytes = square(|scene| {
        let corner = |i: usize| json!([(i & 1) * 90, (i >> 1 & 1) * 90, (i >> 2) * 90]);
        scene["scenes"][0]["nodes"] = (0..8).collect();
        scene["nodes"] = (0..8)
            .map(|i| json!({"mesh": 0, "translation": corner(i)}))
            .collect();
    });
    let model = import(&bytes).unwrap();
    let merges = |edge: f32| {
        let settings = config(&format!(
            "voxlets: {{ edges: [{edge}] }}
defaults: {{ lod: [meshlets, voxlets], split: 4 }}"
        ));
        let plan = ModelPlan::new(&model.scene, &settings).unwrap();
        plan.parts.iter().map(|p| p.merges).sum::<usize>()
    };
    assert_eq!(merges(0.1), 0);
    assert!(merges(0.5) > 0);
}

#[test]
fn vertex_colours_cannot_cut_holes() {
    let paint = |mode: &str, colors: usize| {
        textured(|_, s| {
            s["materials"][1]["alphaMode"] = json!(mode);
            s["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = json!(colors);
        })
    };
    let (solid, clear) = (5, 6);
    let model = import(&paint("MASK", solid)).unwrap();
    assert_eq!(model.warnings, Vec::<String>::new());
    assert_eq!(model.meshes[0].colors, [Vec3::splat(0.5); 4]);
    let model = import(&paint("OPAQUE", clear)).unwrap();
    assert_eq!(model.warnings.len(), 1);
    assert!(model.warnings[0].contains("opacity of its vertex colours"));
    let error = failure(&paint("MASK", clear));
    assert!(error.contains("partly transparent"), "{error}");
}

#[test]
fn vertex_colours_are_read_in_every_format() {
    let paint = |values: &[f32], kind: &str, component: u32, set: &str| {
        textured(|glb, s| {
            // Round to whole numbers before encoding integer channels.
            let bytes: Vec<u8> = match component {
                5121 => values.iter().map(|&v| v as u8).collect(),
                5123 => values
                    .iter()
                    .flat_map(|&v| (v as u16).to_le_bytes())
                    .collect(),
                _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            let colors = glb.raw(&bytes, 4, component, kind);
            s["meshes"][0]["primitives"][0]["attributes"][set] = json!(colors);
        })
    };
    let expected = [
        Vec3::new(1., 0., 0.2),
        Vec3::ZERO,
        Vec3::ONE,
        Vec3::new(0., 1., 0.),
    ];
    let packed = |most: f32, alpha: bool| -> Vec<f32> {
        let all = expected.iter().flat_map(|c| {
            let color = [c.x, c.y, c.z, 1.].map(|v| (most * v).round());
            color.into_iter().take(if alpha { 4 } else { 3 })
        });
        all.collect()
    };
    let bright: Vec<f32> = expected.iter().flat_map(|c| (4. * *c).to_array()).collect();
    for (values, kind, component, scale) in [
        (packed(255., true), "VEC4", 5121, 1.),
        (packed(65535., true), "VEC4", 5123, 1.),
        (packed(65535., false), "VEC3", 5123, 1.),
        (bright.clone(), "VEC3", 5126, 4.),
    ] {
        let model = import(&paint(&values, kind, component, "COLOR_0")).unwrap();
        assert!(model.scene.surfaces[0].vertex_colors);
        assert_eq!(model.meshes[0].colors.len(), 4);
        for (own, expected) in model.meshes[0].colors.iter().zip(expected) {
            assert!(own.distance(scale * expected) < 1e-6, "{kind} {component}");
        }
    }

    // The importer omits all-white colours and ignores sets after `COLOR_0`.
    let model = import(&paint(&[1.; 12], "VEC3", 5126, "COLOR_0")).unwrap();
    assert!(model.meshes[0].colors.is_empty() && !model.scene.surfaces[0].vertex_colors);
    assert_eq!(model.warnings, Vec::<String>::new());
    let model = import(&paint(&bright, "VEC3", 5126, "COLOR_1")).unwrap();
    assert!(model.meshes[0].colors.is_empty());
    assert!(model.warnings[0].contains("first set of vertex colours"));

    let mut bad = bright;
    bad[4] = -0.1;
    let error = failure(&paint(&bad, "VEC3", 5126, "COLOR_0"));
    assert!(error.contains("vertex colour is negative"), "{error}");
}

#[test]
fn objects_can_have_a_colour() {
    let colored = |value: Value| {
        square(|scene| {
            scene["nodes"][0]["children"] = json!([1]);
            scene["nodes"][0]["extras"] = json!({"bake_color": value});
            let nodes = scene["nodes"].as_array_mut().unwrap();
            nodes.push(json!({"name": "Child", "mesh": 0}));
        })
    };
    let model = import(&colored(json!([4.2, 0.5, 0]))).unwrap();
    let colors: Vec<_> = model.scene.placements.iter().map(|p| p.color).collect();
    let own = Some(Vec3::new(4.2, 0.5, 0.));
    assert_eq!(colors, [own, own, None, None]);
    // Check that the voxel baker receives the same placement tints as the imported model.
    let settings = config("voxlets: { edges: [0.5] }\ndefaults: { lod: [meshlets, voxlets] }");
    let plan = ModelPlan::new(&model.scene, &settings).unwrap();
    let source = plan.parts[0].source(&model, &settings).unwrap();
    let colors: Vec<_> = source.placements.iter().map(|p| p.color).collect();
    assert_eq!(colors, [own, own, None, None]);

    for bad in [
        json!([1, 1]),
        json!([1, 1, 1, 1]),
        json!([1, -1, 1]),
        json!([1, 1, 70000]),
        json!("red"),
    ] {
        let error = failure(&colored(bad));
        assert!(
            error.contains("Stump") && error.contains("bake_color"),
            "{error}"
        );
    }
}

#[test]
fn embedded_pictures_need_no_folder() {
    // One pixel of (200, 100, 50, 0).
    let picture = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4\
                   nGM4kWLEAAAEtQFfoI2A0AAAAABJRU5ErkJggg==";
    let bytes = textured(|_, s| s["images"][0] = json!({"uri": picture}));
    let model = import(&bytes).unwrap();
    assert_eq!(model.images[0].rgba, [200, 100, 50, 255]);

    let bytes = textured(|_, s| s["images"][0] = json!({"uri": "elsewhere.png"}));
    assert!(failure(&bytes).contains("reading an image"));
}

#[test]
fn maps_that_disagree_are_rejected() {
    let mut glb = Glb::default();
    let positions = glb.floats(&QUAD);
    let uvs = glb.floats(&UVS);
    let picture = glb.png(1, &[[255; 4]]);
    let bytes = glb.finish(json!({
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": positions, "TEXCOORD_0": uvs, "TEXCOORD_1": uvs},
            "material": 0
        }]}],
        "images": [{"bufferView": picture, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [{
            "name": "Shingles",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
            "normalTexture": {"index": 0, "texCoord": 1}
        }]
    }));
    let error = failure(&bytes);
    assert!(error.contains("Shingles"), "{error}");
}

#[test]
fn ignored_features_are_listed() {
    let bytes = square(|scene| {
        let red = json!({"specularColorFactor": [1, 0, 0]});
        scene["materials"][0]["extensions"] = json!({"KHR_materials_specular": red});
        scene["materials"][1]["emissiveFactor"] = json!([1, 0, 0]);
        scene["extensionsUsed"] = json!(["KHR_materials_clearcoat", "KHR_materials_specular"]);
    });
    let warnings = import(&bytes).unwrap().warnings.join("\n");
    assert!(warnings.contains("Bark") && warnings.contains("reflection colour"));
    assert!(warnings.contains("KHR_materials_clearcoat"));
    assert!(!warnings.contains("Leaf"), "{warnings}");
    assert!(!warnings.contains("specular extension"), "{warnings}");
}

#[test]
fn surface_values_are_read() {
    let bytes = square(|scene| {
        scene["materials"][0]["pbrMetallicRoughness"] =
            json!({"metallicFactor": 0.25, "roughnessFactor": 0.4});
        scene["materials"][0]["emissiveFactor"] = json!([1, 0.5, 0]);
        scene["materials"][0]["extensions"] = json!({
            "KHR_materials_emissive_strength": {"emissiveStrength": 6},
            "KHR_materials_ior": {"ior": 2},
            "KHR_materials_specular": {"specularFactor": 0.36}
        });
        scene["meshes"][0]["primitives"]
            .as_array_mut()
            .unwrap()
            .push(json!({"attributes": {"POSITION": 0}, "indices": 1}));
    });
    let materials = import(&bytes).unwrap().scene.materials;
    let bark = &materials[0];
    assert_eq!((bark.metallic, bark.roughness), (0.25, 0.4));
    assert_eq!(bark.emissive, Vec3::new(6., 3., 0.));
    // An index of 2 reflects 1/9 of the light head-on, times 0.36 is 4%.
    assert!((bark.reflectance - 0.5).abs() < 1e-6);
    // The standard's defaults apply to materials without values and to a missing material.
    for material in &materials[1..] {
        assert_eq!((material.metallic, material.roughness), (1., 1.));
        assert!((material.reflectance - 0.5).abs() < 1e-6);
        assert_eq!(material.emissive, Vec3::ZERO);
    }
    assert_eq!(materials.len(), 3);
}

#[test]
fn surface_maps_are_read_and_shared() {
    // One picture holds occlusion in red, roughness in green and metal in blue.
    let maps = |strength: f32, turned: bool, glow: f32| {
        textured(|glb, s| {
            let packed = glb.png(1, &[[55, 100, 200, 9]]);
            s["images"]
                .as_array_mut()
                .unwrap()
                .push(json!({"bufferView": packed, "mimeType": "image/png"}));
            s["textures"]
                .as_array_mut()
                .unwrap()
                .push(json!({"source": 2}));
            let material = &mut s["materials"][1];
            material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({"index": 2});
            let transform = json!({"KHR_texture_transform": {"scale": [2, 2]}});
            material["occlusionTexture"] = json!({
                "index": 2,
                "strength": strength,
                "extensions": if turned { transform } else { json!({}) }
            });
            material["emissiveTexture"] = json!({"index": 0});
            material["emissiveFactor"] = json!([glow, glow, glow]);
        })
    };

    let model = import(&maps(1., false, 1.)).unwrap();
    assert_eq!(model.warnings, Vec::<String>::new());
    let m = &model.scene.materials[0];
    let packed = m.metallic_roughness_texture.unwrap();
    assert_eq!(m.occlusion_texture, Some(packed));
    assert_eq!(m.emissive_texture, m.color_texture);
    let image = &model.images[packed];
    assert_eq!(
        (image.srgb, &image.rgba[..]),
        (false, &[55, 100, 200, 9][..])
    );
    assert!(model.images[m.emissive_texture.unwrap()].srgb);

    // Half the strength needs its own picture, and black glow needs none.
    let model = import(&maps(0.5, false, 0.)).unwrap();
    let m = &model.scene.materials[0];
    assert_ne!(m.occlusion_texture, m.metallic_roughness_texture);
    assert_eq!(model.images[m.occlusion_texture.unwrap()].rgba[0], 155);
    assert_eq!(m.emissive_texture, None);

    // Only the occlusion map may be placed differently, and is then left out.
    let model = import(&maps(1., true, 1.)).unwrap();
    assert_eq!(model.scene.materials[0].occlusion_texture, None);
    assert!(model.warnings[0].contains("occlusion"));
}

#[test]
fn a_roughness_map_alone_keeps_the_texture_positions() {
    let bytes = textured(|_, s| {
        s["materials"][1] = json!({
            "name": "Used",
            "pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 1}}
        });
    });
    let model = import(&bytes).unwrap();
    assert!(model.scene.materials[0].has_uvs());
    assert_eq!(model.meshes[0].vertices[2].uv, Vec2::from(UVS[2]));
}

#[test]
fn plain_materials_can_keep_their_texture_positions() {
    let plain = |s: &mut Value| s["materials"][1] = json!({"name": "Used"});
    let bytes = textured(|_, s| plain(s));
    let vertex = |config: &str| {
        let model = SourceModel::from_gltf(&bytes, None, &self::config(config)).unwrap();
        let material = &model.scene.materials[0];
        assert_eq!(material.has_uvs(), material.has_tangents());
        let vertex = model.meshes[0].vertices[2];
        (vertex.uv, vertex.tangent.truncate())
    };
    let none = (Vec2::ZERO, Vec3::ZERO);
    assert_eq!(vertex("keep_uvs: [Unused]"), none);
    assert_eq!(vertex("keep_uvs: [Used]"), (Vec2::from(UVS[2]), Vec3::Y));

    // They must be there to be kept.
    let bytes = textured(|_, s| {
        plain(s);
        let attributes = &mut s["meshes"][0]["primitives"][0]["attributes"];
        attributes.as_object_mut().unwrap().remove("TEXCOORD_0");
    });
    let error = SourceModel::from_gltf(&bytes, None, &config("keep_uvs: [Used]")).err();
    let error = format!("{:#}", error.unwrap());
    assert!(error.contains("needs texture positions 0"), "{error}");
}

/// Loads a local tree or prints a skip message and returns `None` if the file is missing.
fn tree(name: &str) -> Option<SourceModel> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/local/rami")
        .join(name);
    if !path.exists() {
        eprintln!("skipping {}, which isn't here", path.display());
        return None;
    }
    Some(SourceModel::load(&path, &ModelConfig::default()).unwrap())
}

#[test]
fn trees_split_into_wood_and_foliage_by_material_name() {
    let Some(pine) = tree("PISY5.glb") else {
        return;
    };
    let settings = config(
        "voxlets: { edges: [0.05, 0.1] }
tags:
  Wood: { lod: [meshlets] }
  Foliage: { lod: [meshlets, voxlets], split: 256 }",
    );
    let plan = ModelPlan::new(&pine.scene, &settings).unwrap();
    let foliage: Vec<_> = plan
        .parts
        .iter()
        .filter(|p| p.policy.lod.own == Use::Both)
        .collect();
    assert_eq!(foliage.len(), 10);
    let text = plan.describe(&pine.scene);
    // Count the wood, individual foliage parts and merged foliage.
    assert_eq!(text.lines().count(), 12);
    let wood = text.lines().find(|l| l.contains("Wood")).unwrap();
    assert!(
        wood.contains("material name") && wood.contains("meshlets"),
        "{wood}"
    );
    assert_eq!(
        foliage.iter().map(|p| p.placements.len()).sum::<usize>(),
        2499
    );

    // All foliage parts should share one shoot mesh and exclude the wood.
    let mut shoots = std::collections::BTreeSet::new();
    for part in foliage {
        let source = part.source(&pine, &settings).unwrap();
        assert_eq!((source.meshes.len(), source.materials.len()), (1, 1));
        let color = source.materials[0].texels[0].rgba.truncate();
        assert_eq!(color, Vec3::new(0.09, 0.3, 0.045));
        shoots.extend(
            part.placements
                .iter()
                .map(|&i| pine.scene.placements[i].surface),
        );
    }
    assert_eq!(shoots.len(), 1);
}

//! Imports small models written here, and the local tree files when present.
use glam::{Vec2, Vec3};
use serde_json::{Value, json};
use std::path::Path;
use voxlets_bake::{Fit, Settings, Wrap};
use voxlets_model::{Model, ModelConfig, ModelPlan, TagOrigin, Use};

mod glb;
use glb::Glb;

const QUAD: [[f32; 3]; 4] = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
const UVS: [[f32; 2]; 4] = [[0., 1.], [1., 1.], [1., 0.], [0., 0.]];

/// One square with two materials, `Bark` and `Leaf`. The test fills in the rest.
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

fn failure(bytes: &[u8]) -> String {
    match Model::from_gltf(bytes, None) {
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
    let model = Model::from_gltf(&bytes, None).unwrap();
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
    // Each step removes the strongest tag left. The bark triangle must fall to the next.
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
        let model = Model::from_gltf(&bytes, None).unwrap();
        let plan = ModelPlan::new(&model.scene, &settings).unwrap();
        assert_eq!(plan.origins[0], *origin);
        let part = plan.parts.iter().find(|p| p.placements.contains(&0));
        assert_eq!(part.unwrap().tag.as_deref(), *tag);
    }
}

#[test]
fn tag_mistakes_name_the_object() {
    let bytes = square(|scene| scene["nodes"][0]["extras"] = json!({"bake_tag": "Wod"}));
    let model = Model::from_gltf(&bytes, None).unwrap();
    let error = ModelPlan::new(&model.scene, &config("tags: { Wood: {} }")).unwrap_err();
    let error = error.to_string();
    assert!(error.contains("Stump") && error.contains("Wod"), "{error}");

    let bytes = square(|scene| scene["nodes"][0]["extras"] = json!({"bake_tag": 7}));
    assert!(failure(&bytes).contains("Stump"));

    let model = Model::from_gltf(&square(|_| ()), None).unwrap();
    let error = ModelPlan::new(&model.scene, &config("tags: { Leaf: { use: both } }"));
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

    let model = Model::from_gltf(&bytes, None).unwrap();
    assert_eq!(model.warnings, Vec::<String>::new());
    let material = &model.scene.materials[0];
    assert_eq!((material.cutoff, material.smooth), (Some(0.4), false));
    assert_eq!(material.wrap, [Wrap::Repeat; 2]);
    let vertices = &model.meshes[0].vertices;
    assert_eq!(vertices[1].uv, Vec2::new(1.5, 1.));
    assert!(vertices.iter().all(|v| (v.tangent.x - 1.).abs() < 1e-5));

    let settings = config(
        "voxlets: { edges: [0.25] }
tags: { card: { use: both, fit: directional } }",
    );
    let plan = ModelPlan::new(&model.scene, &settings).unwrap();
    assert_eq!(plan.parts[0].policy.fit, Fit::Directional);
    let source = plan.parts[0].source(&model, &settings).unwrap();
    let grid = voxlets_bake::Grid {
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

/// Builds a square with every kind of vertex data and both kinds of texture. The test
/// can change the data or the scene. Accessors are numbered in the order added here.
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
    // The unused material disagrees with itself, which would stop the import.
    let model = Model::from_gltf(&textured(|_, _| ()), None).unwrap();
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
        let model = Model::from_gltf(&bytes, None).unwrap();
        let small = model.bake_material(0, 1).unwrap();
        assert_eq!(small.texels[0].rgba, expected, "{mode}");
    }
}

#[test]
fn stored_tangents_need_stored_normals() {
    let tangent = |bytes: &[u8]| {
        let model = Model::from_gltf(bytes, None).unwrap();
        model.meshes[0].vertices[0].tangent.truncate()
    };
    assert_eq!(tangent(&textured(|_, _| ())), Vec3::Y);
    // The texture runs along X, so that is the direction to work out.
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
        // More items than the file holds, none at all, then a type glTF doesn't allow here.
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
    let model = Model::from_gltf(&bytes, None).unwrap();
    assert_eq!((model.meshes.len(), model.scene.placements.len()), (2, 301));
    let settings = config(
        "voxlets: { edges: [0.5] }
tags: { Bark: { use: meshlets }, Leaf: { use: both, split: 64 } }",
    );
    let plan = ModelPlan::new(&model.scene, &settings).unwrap();
    let mut covered = vec![];
    for part in plan.parts.iter().filter(|p| p.policy.uses == Use::Both) {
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
    for bytes in [paint("MASK", solid), paint("OPAQUE", clear)] {
        let model = Model::from_gltf(&bytes, None).unwrap();
        assert!(model.warnings[0].contains("vertex colours"));
    }
    let error = failure(&paint("MASK", clear));
    assert!(error.contains("partly transparent"), "{error}");
}

#[test]
fn embedded_pictures_need_no_folder() {
    // One pixel of (200, 100, 50, 0).
    let picture = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4\
                   nGM4kWLEAAAEtQFfoI2A0AAAAABJRU5ErkJggg==";
    let bytes = textured(|_, s| s["images"][0] = json!({"uri": picture}));
    let model = Model::from_gltf(&bytes, None).unwrap();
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
        scene["materials"][0]["emissiveFactor"] = json!([1, 0, 0]);
        scene["materials"][1]["pbrMetallicRoughness"] = json!({"metallicFactor": 0});
        scene["extensionsUsed"] = json!(["KHR_materials_clearcoat"]);
    });
    let warnings = Model::from_gltf(&bytes, None).unwrap().warnings.join("\n");
    assert!(warnings.contains("Bark") && warnings.contains("glow"));
    assert!(warnings.contains("KHR_materials_clearcoat"));
    assert!(!warnings.contains("Leaf"), "{warnings}");
}

/// The local tree files, or `None` with a note when they aren't there.
fn tree(name: &str) -> Option<Model> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/local/rami")
        .join(name);
    if !path.exists() {
        eprintln!("skipping {}, which isn't here", path.display());
        return None;
    }
    Some(Model::load(&path).unwrap())
}

#[test]
fn trees_split_into_wood_and_foliage_by_material_name() {
    let Some(pine) = tree("PISY5.glb") else {
        return;
    };
    let settings = config(
        "voxlets: { edges: [0.05, 0.1] }
tags:
  Wood: { use: meshlets }
  Foliage: { use: both, split: 256 }",
    );
    let plan = ModelPlan::new(&pine.scene, &settings).unwrap();
    let foliage: Vec<_> = plan
        .parts
        .iter()
        .filter(|p| p.policy.uses == Use::Both)
        .collect();
    assert_eq!(foliage.len(), 10);
    let text = plan.describe(&pine.scene);
    assert_eq!(text.lines().count(), 11);
    let wood = text.lines().find(|l| l.contains("Wood")).unwrap();
    assert!(
        wood.contains("material name") && wood.contains("Meshlets"),
        "{wood}"
    );
    assert_eq!(
        foliage.iter().map(|p| p.placements.len()).sum::<usize>(),
        2499
    );

    // Every shoot is a copy of the same mesh, and none of the wood comes along.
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

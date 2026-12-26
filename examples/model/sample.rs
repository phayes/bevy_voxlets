//! Build a tagged glTF example with a leafy bush and a rock.
#[allow(dead_code)]
#[path = "../../crates/lodlets/tests/glb/mod.rs"]
mod glb;

use bevy::{
    mesh::{Indices, VertexAttributeValues},
    prelude::*,
};
use glb::Glb;
use serde_json::json;

/// Save these settings as `bush.bake.yaml` beside `bush.glb` from [`file`].
pub const CONFIG: &str = "\
voxlets:
  edges: [0.02, 0.04, 0.08, 0.16]
tags:
  Wood: { lod: [meshlets] }
  Leaf: { lod: [meshlets, voxlets], keep_area: 0.8 }
  Rock: { lod: [meshlets] }
";

/// Width and height of the leaf texture in pixels.
pub const LEAF: u32 = 32;

/// Returns RGBA pixels in row order, transparent outside the leaf.
pub fn leaf() -> Vec<[u8; 4]> {
    let pixels = (0..LEAF * LEAF).map(|i| {
        let half = LEAF as f32 / 2.;
        let x = ((i % LEAF) as f32 + 0.5 - half) / half;
        let y = ((i / LEAF) as f32 + 0.5) / LEAF as f32;
        let width = 0.9 * (std::f32::consts::PI * y).sin().powf(0.7);
        let alpha = if x.abs() < width { 255 } else { 0 };
        let vein = if x.abs() < 0.08 { 25 } else { 0 };
        [70 + vein, 125 + vein, 40, alpha]
    });
    pixels.collect()
}

#[derive(Default)]
struct Shape {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u16>,
}

impl Shape {
    fn quad(&mut self, corners: [(Vec3, Vec3); 4]) {
        let start = self.positions.len() as u16;
        self.positions.extend(corners.map(|(p, _)| p.to_array()));
        self.normals.extend(corners.map(|(_, n)| n.to_array()));
        self.uvs.extend([[0., 1.], [1., 1.], [1., 0.], [0., 0.]]);
        self.indices
            .extend([0, 1, 2, 0, 2, 3].map(|corner| start + corner));
    }

    /// Adds a six-sided branch. `width` is the base radius in model units.
    fn branch(&mut self, foot: Vec3, tip: Vec3, width: f32) {
        let (x, y) = (tip - foot).normalize().any_orthonormal_pair();
        let side = |i: u32| {
            let (sin, cos) = (std::f32::consts::FRAC_PI_3 * i as f32).sin_cos();
            cos * x + sin * y
        };
        for i in 0..6 {
            let (n, m) = (side(i), side(i + 1));
            self.quad([
                (foot + width * n, n),
                (foot + width * m, m),
                (tip + 0.4 * width * m, m),
                (tip + 0.4 * width * n, n),
            ]);
        }
    }

    fn add(&self, glb: &mut Glb, material: usize) -> serde_json::Value {
        json!({
            "attributes": {
                "POSITION": glb.floats(&self.positions),
                "NORMAL": glb.floats(&self.normals),
                "TEXCOORD_0": glb.floats(&self.uvs)
            },
            "indices": glb.indices(&self.indices),
            "material": material
        })
    }
}

/// Keeps wood and leaves separate so each can have its own material and tag.
fn bush() -> [Shape; 2] {
    let mut state = 7u32;
    let mut random = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    let [mut wood, mut leaves] = [Shape::default(), Shape::default()];
    for i in 0..26 {
        // Turn each stem around the same root and vary how far it leans.
        let turn = 2.4 * i as f32;
        let lean = 0.15 + 0.85 * random();
        let out = Vec3::new(lean * turn.cos(), 1.1, lean * turn.sin()).normalize();
        let tip = (0.8 + 0.4 * random()) * out;
        wood.branch(Vec3::ZERO, tip, 0.014);
        for k in 0..6 {
            let start = tip * (0.4 + 0.1 * k as f32);
            let mut wild = || Vec3::new(random(), random(), random()) - 0.5;
            let away = (out + 2. * wild()).normalize();
            let end = start + 0.22 * away;
            wood.branch(start, end, 0.005);
            for j in 0..11 {
                let at = start.lerp(end, 0.2 + 0.08 * j as f32);
                let y = (away + 1.6 * wild()).normalize();
                let x = y.cross(wild()).normalize();
                let n = x.cross(y);
                let (x, y) = (0.026 * x, 0.075 * y);
                leaves.quad([at - x, at + x, at + x + y, at - x + y].map(|p| (p, n)));
            }
        }
    }
    [wood, leaves]
}

fn rock() -> Shape {
    let mut mesh = Sphere::new(0.4).mesh().ico(12).unwrap();
    let positions = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION).unwrap();
    let VertexAttributeValues::Float32x3(positions) = positions else {
        unreachable!()
    };
    for p in positions {
        let [x, y, z] = *p;
        let bump = 0.07 * (11. * z + 6. * x).sin() + 0.05 * (13. * y - 7. * x).sin();
        // Flatten the bottom of the sphere at ground level.
        *p = [x, 0.7 * y.max(0.), z].map(|v| v * (1. + bump));
    }
    mesh.compute_normals();

    let floats = |attribute| match mesh.attribute(attribute) {
        Some(VertexAttributeValues::Float32x3(values)) => values.clone(),
        _ => unreachable!(),
    };
    let indices = match mesh.indices() {
        Some(Indices::U16(own)) => own.clone(),
        Some(Indices::U32(own)) => own.iter().map(|&i| i as u16).collect(),
        None => unreachable!(),
    };
    let positions = floats(Mesh::ATTRIBUTE_POSITION);
    Shape {
        uvs: vec![[0.; 2]; positions.len()],
        normals: floats(Mesh::ATTRIBUTE_NORMAL),
        positions,
        indices,
    }
}

/// Returns the bytes of `bush.glb`, including the leaf texture.
pub fn file() -> Vec<u8> {
    let mut glb = Glb::default();
    let [wood, leaves] = bush();
    let bush = [wood.add(&mut glb, 0), leaves.add(&mut glb, 1)];
    let rock = rock().add(&mut glb, 2);
    let picture = glb.png(LEAF, &leaf());
    let plain = |color: [f32; 3]| {
        let [r, g, b] = color;
        json!({"baseColorFactor": [r, g, b, 1.], "metallicFactor": 0})
    };
    // Wood and Leaf use bake_tag on their materials. The Rock node gets its settings
    // by name because it matches the Rock tag in CONFIG.
    glb.finish(json!({
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "Bush", "mesh": 0},
            {"name": "Rock", "mesh": 1, "translation": [0.75, 0, 0.35]}
        ],
        "meshes": [{"primitives": bush}, {"primitives": [rock]}],
        "images": [{"bufferView": picture, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "extras": {"bake_tag": "Wood"},
                "pbrMetallicRoughness": plain([0.16, 0.1, 0.06])
            },
            {
                "extras": {"bake_tag": "Leaf"}, "alphaMode": "MASK", "doubleSided": true,
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0}, "metallicFactor": 0
                }
            },
            {"pbrMetallicRoughness": plain([0.3, 0.28, 0.25])}
        ]
    }))
}

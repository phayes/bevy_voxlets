//! Makes a tree out of triangles, so that the example needs no files.
use anyhow::Result;
use glam::{Mat4, Quat, Vec2, Vec3};
use lodlets::{
    Image, Material, Mesh, Model, ModelBaker, ModelConfig, ModelPlan, Placement, Surface, Vertex,
    Wrap, draw::Source,
};
use std::f32::consts::{PI, TAU};
use wgpu as w;

/// Width and height of the leaf's image.
const PIXELS: u32 = 64;
/// The trunk and branches stay triangles, and the leaves turn into voxels.
pub const CONFIG: &str = "
voxlets: { edges: [0.02, 0.04, 0.08, 0.16, 0.32] }
tags:
  Wood: { lod: [meshlets] }
  Leaf: { lod: [meshlets, voxlets], keep_area: 0.8 }
";

/// Turns the tree into meshlets and voxels. An app would do this ahead of time.
pub fn bake(gpu: (&w::Device, &w::Queue)) -> Result<Source> {
    bake_split(gpu, None)
}

/// Like [`bake`], but divides the leaves into parts with up to `twigs` twigs each. Every part can
/// change to voxels on its own.
pub fn bake_split(gpu: (&w::Device, &w::Queue), twigs: Option<u32>) -> Result<Source> {
    let split = twigs.map_or(String::new(), |twigs| format!(", split: {twigs}"));
    let own = "keep_area: 0.8";
    bake_with(gpu, &CONFIG.replace(own, &format!("{own}{split}")))
}

/// Bakes the same tree as [`bake`] with custom YAML settings. Start from [`CONFIG`].
pub fn bake_with((device, queue): (&w::Device, &w::Queue), config: &str) -> Result<Source> {
    let config = ModelConfig::from_yaml(config)?;
    let baker = ModelBaker::new(device, queue)?;
    let source = baker.importer().upload(&tree())?.finish()?;
    let plan = ModelPlan::new(&source.scene, &config)?;
    Ok(Source::Gpu(baker.bake(&source, &plan, &config)?))
}

/// Returns a tree that is about 5 units high. Its trunk has the tag `Wood`, and its leaves have
/// the tag `Leaf`.
pub fn tree() -> Model {
    let mut model = Model::default();
    model.scene.materials = vec![
        Material {
            tag: Some("Wood".into()),
            color: Vec3::new(0.24, 0.15, 0.09).extend(1.),
            ..Default::default()
        },
        Material {
            tag: Some("Leaf".into()),
            color_texture: Some(0),
            cutoff: Some(0.5),
            double_sided: true,
            wrap: [Wrap::Clamp; 2],
            ..Default::default()
        },
    ];
    model.images = vec![picture()];

    let mut random = Random(1);
    let mut wood = Mesh {
        vertices: vec![],
        colors: vec![],
        faces: vec![],
        material: 0,
    };
    let mut twigs = vec![];
    branch(&mut wood, [Vec3::ZERO, 3.8 * Vec3::Y], [0.17, 0.05]);
    for i in 0..56 {
        // Turn by the golden angle so that branches spread evenly.
        let height = i as f32 / 55.;
        let (sin, cos) = (2.399963 * i as f32).sin_cos();
        let foot = (1.3 + 2.4 * height) * Vec3::Y;
        let out = Vec3::new(cos, 0.35 + 0.5 * height, sin);
        let tip = foot + (1.7 - 1.2 * height) * out;
        branch(&mut wood, [foot, tip], [0.035, 0.012]);
        for k in 0..9 {
            let place = foot.lerp(tip, 0.3 + 0.7 * k as f32 / 8.);
            let turn = Quat::from_rotation_y(TAU * random.next())
                * Quat::from_rotation_x(0.8 * random.next() - 0.4);
            twigs.push(Mat4::from_rotation_translation(turn, place));
        }
    }
    add(&mut model, "Wood", wood, &[Mat4::IDENTITY]);
    add(&mut model, "Leaf", twig(&mut random), &twigs);

    // Tint each copy of the same twig mesh so leaves near the trunk look darker.
    for twig in &mut model.scene.placements[1..] {
        let away = twig.transform.w_axis.truncate().with_y(0.).length();
        twig.color = Some(Vec3::splat(0.5 + 0.4 * away));
    }
    model
}

/// Adds a mesh to the model and places copies of it.
fn add(model: &mut Model, name: &str, mesh: Mesh, places: &[Mat4]) {
    let points = || mesh.vertices.iter().map(|v| v.position);
    let low = points().fold(Vec3::INFINITY, Vec3::min);
    let high = points().fold(Vec3::NEG_INFINITY, Vec3::max);
    let surface = model.scene.surfaces.len();
    let places = places.iter().map(|&transform| Placement {
        surface,
        transform,
        color: None,
        node: surface,
        node_name: Some(name.into()),
        node_tag: None,
    });
    model.scene.placements.extend(places);
    model.scene.surfaces.push(Surface {
        name: Some(name.into()),
        tag: None,
        mesh_tag: None,
        material: mesh.material,
        vertex_colors: !mesh.colors.is_empty(),
        triangles: mesh.faces.len() as u32,
        bounds: (low, high),
    });
    model.meshes.push(mesh);
}

/// Adds a round branch between two points, with its radius at each end.
fn branch(mesh: &mut Mesh, [foot, tip]: [Vec3; 2], [wide, narrow]: [f32; 2]) {
    const AROUND: u32 = 12;
    const ALONG: u32 = 12;
    let first = mesh.vertices.len() as u32;
    let ahead = (tip - foot).normalize();
    let side = ahead.any_orthonormal_vector();
    let up = ahead.cross(side);
    for i in 0..=ALONG {
        let t = i as f32 / ALONG as f32;
        for k in 0..AROUND {
            let (sin, cos) = (TAU * k as f32 / AROUND as f32).sin_cos();
            let normal = cos * side + sin * up;
            let radius = wide + t * (narrow - wide);
            mesh.vertices.push(Vertex {
                normal,
                ..Vertex::at(foot.lerp(tip, t) + radius * normal)
            });
        }
    }
    for i in 0..ALONG {
        for k in 0..AROUND {
            let at = |i: u32, k: u32| first + i * AROUND + k % AROUND;
            let [a, b, c, d] = [at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)];
            mesh.faces.extend([[a, b, c], [a, c, d]]);
        }
    }
}

/// Makes a bunch of leaves around the origin, each one a flat card.
fn twig(random: &mut Random) -> Mesh {
    let mut mesh = Mesh {
        vertices: vec![],
        colors: vec![],
        faces: vec![],
        material: 1,
    };
    for i in 0..14 {
        // Give all four vertices of a leaf the same shade.
        let shade = 0.8 + 0.1 * (i % 5) as f32;
        mesh.colors.extend([Vec3::new(shade, 1., shade); 4]);

        let mut signed = || 2. * random.next() - 1.;
        let place = 0.22 * Vec3::new(signed(), 0.7 * signed(), signed());
        let along = (place.normalize() + 0.4 * Vec3::new(signed(), signed(), signed())).normalize();
        let normal = along.cross(Vec3::new(signed(), 0.2, signed())).normalize();
        let normal = if normal.y < 0. { -normal } else { normal };
        let across = along.cross(normal);
        let first = mesh.vertices.len() as u32;
        for uv in [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y] {
            let point = 0.09 * (uv.x - 0.5) * across + 0.17 * uv.y * along;
            mesh.vertices.push(Vertex {
                uv,
                normal,
                ..Vertex::at(place + point)
            });
        }
        let faces = [[0, 1, 2], [0, 2, 3]];
        mesh.faces.extend(faces.map(|face| face.map(|i| first + i)));
    }
    mesh
}

/// Paints one leaf. Pixels outside its outline are transparent.
fn picture() -> Image {
    let pixels = (0..PIXELS * PIXELS).flat_map(|i| {
        let at = Vec2::new((i % PIXELS) as f32, (i / PIXELS) as f32) + 0.5;
        let uv = at / PIXELS as f32;
        let half_width = 0.42 * (PI * uv.y).sin();
        // Fade over about one pixel, so that the edge stays smooth.
        let inside = PIXELS as f32 * (half_width - (uv.x - 0.5).abs());
        let alpha = (0.5 + inside).clamp(0., 1.);
        [88, 134, 46, (255. * alpha).round() as u8]
    });
    Image {
        width: PIXELS,
        height: PIXELS,
        rgba: pixels.collect(),
        srgb: true,
    }
}

/// A simple random number generator, so that the tree is the same every time.
struct Random(u32);

impl Random {
    /// Returns a number from 0 up to 1.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / (1 << 24) as f32
    }
}

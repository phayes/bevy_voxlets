//! Makes the models of the ridge. Each one is saved in a `.lodlets` file, so only the first
//! start has to bake them.
use super::terrain::{self, GROUND_STEPS, Surface as Shape};
use anyhow::{Context, Result};
use bevy::{
    color::{Color, ColorToComponents, ColorToPacked},
    ecs::world::World,
    math::{Mat2, Mat4, Vec2, Vec3, Vec4},
    render::renderer::{RenderDevice, RenderQueue},
    utils::default,
};
use bevy_lodlets::LodModelAsset;
use lodlets::{
    Image, Material, Mesh, ModelConfig, ModelFile, ModelPlan, Placement, SourceModel, Surface,
    Vertex, Wrap, file_identity,
};
use lodlets_wgpu::ModelBaker;
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
use twox_hash::XxHash3_128;

/// Trunks and branches stay triangles. Leaves turn into voxels in the distance.
const TREES: &str = "
voxlets:
  edges: [0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
tags:
  Wood: { lod: [meshlets] }
  Foliage:
    lod: [meshlets, voxlets]
    split: 256
    solid: true
    compact: true
    keep_area: 0.8
    grow: 0.9
";

/// Each patch of grass or shrubs is a part of its own, so that it can change by itself.
const SCENERY: &str = "
voxlets:
  edges: [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
tags:
  Ground: { lod: [meshlets], fade_out: 0 }
  Rock: { lod: [meshlets] }
  Stem: { lod: [meshlets] }
  Shrub: { lod: [meshlets, voxlets], split: 1, solid: true, compact: true, keep_area: 0.8 }
  Grass: { lod: [meshlets, voxlets], split: 1, solid: true, compact: true, keep_area: 0.8 }
";

/// Pixels along each side of a [`Palette`].
const SIDE: usize = 16;

/// Opens baked models and bakes those that are missing or out of date.
pub struct Library {
    folder: PathBuf,
    trees: PathBuf,
    device: RenderDevice,
    queue: RenderQueue,
    baker: Option<ModelBaker>,
}

impl Library {
    /// Reads trees from `assets/local/rami` in the folder `root`, and saves models in
    /// `bakes/ridge`.
    pub fn new(world: &World, root: &Path) -> Result<Self> {
        let folder = root.join("bakes/ridge");
        std::fs::create_dir_all(&folder)?;
        Ok(Self {
            folder,
            trees: root.join("assets/local/rami"),
            device: world.resource::<RenderDevice>().clone(),
            queue: world.resource::<RenderQueue>().clone(),
            baker: None,
        })
    }

    /// Returns the tree in this file, with leaves of this linear colour.
    pub fn tree(&mut self, name: &str, file: &str, leaf: Vec3) -> Result<LodModelAsset> {
        let path = self.trees.join(file);
        let config = ModelConfig::from_yaml(TREES)?;
        let bark = Color::srgb(0.39, 0.29, 0.205).to_linear().to_vec3();
        let colors = [("Wood", bark), ("Foliage", leaf)];

        // A new file or colour needs a new bake.
        let identity = file_identity(&path)
            .with_context(|| format!("prepare {} with docs/test-assets.md", path.display()))?;
        let mut identity = identity.to_vec();
        for (_, color) in &colors {
            identity.extend_from_slice(bytemuck::bytes_of(color));
        }

        self.get(name, &identity, &config, || {
            let mut model = SourceModel::load(&path, &config)?;
            for (name, color) in colors {
                let mut materials = model.scene.materials.iter_mut();
                let own = materials.find(|own| own.name.as_deref() == Some(name));
                let own = own.with_context(|| format!("no material named {name}"))?;
                *own = Material {
                    name: own.name.take(),
                    tag: own.tag.take(),
                    color: color.extend(1.),
                    double_sided: true,
                    ..default()
                };
            }
            Ok(model)
        })
    }

    /// Returns the ground with its rocks, shrubs and grass.
    pub fn scenery(&mut self) -> Result<LodModelAsset> {
        let model = scenery();
        let mut hash = XxHash3_128::new();
        for mesh in &model.meshes {
            hash.write(bytemuck::cast_slice(&mesh.vertices));
            hash.write(bytemuck::cast_slice(&mesh.colors));
            hash.write(bytemuck::cast_slice(&mesh.faces));
        }
        for image in &model.images {
            hash.write(&image.rgba);
        }
        hash.write(&serde_json::to_vec(&model.scene)?);
        let identity = hash.finish_128().to_le_bytes();
        let config = ModelConfig::from_yaml(SCENERY)?;
        self.get("scenery", &identity, &config, || Ok(model))
    }

    /// Opens a saved model if it was baked from this `identity` with these settings. Otherwise
    /// bakes and saves it first.
    fn get(
        &mut self,
        name: &str,
        identity: &[u8],
        config: &ModelConfig,
        model: impl FnOnce() -> Result<SourceModel>,
    ) -> Result<LodModelAsset> {
        let path = self.folder.join(name).with_extension("lodlets");
        let fingerprint = config.fingerprint(identity)?;
        if path.exists() {
            match open(&path) {
                Ok(file) if file.fingerprint() == fingerprint => return Ok(file.into()),
                Ok(_) => println!("{} is out of date", path.display()),
                Err(error) => println!("Can't use {}: {error:#}", path.display()),
            }
        }

        println!("Baking {}. This happens only once.", path.display());
        let start = Instant::now();
        let model = model()?;
        let plan = ModelPlan::new(&model.scene, config)?;
        let baker = match &mut self.baker {
            Some(baker) => baker,
            none => none.insert(ModelBaker::new(self.device.wgpu_device(), &self.queue)?),
        };
        let source = baker.importer().upload(&model)?.finish()?;
        let baked = baker.bake(&source, &plan, config)?;
        baker.read(&baked, fingerprint)?.save(&path)?;
        println!("Baked in {:.1} s", start.elapsed().as_secs_f32());
        Ok(open(&path)?.into())
    }
}

/// Reads everything except the finer voxels. Those load once a camera needs them.
fn open(path: &Path) -> Result<ModelFile> {
    let file = Arc::new(lodlets::ranges::FileRanges::open(path)?);
    bevy::tasks::block_on(ModelFile::open(file))
}

/// A texture with every mix of two colours from left to right, and every brightness from top to
/// bottom. Neighbouring points of a plant get neighbouring colours, so the texture can blend
/// and shrink like any other.
struct Palette {
    colors: [Vec3; 2],
    brightest: f32,
}

impl Palette {
    /// Makes room for every colour in `used`, a list of linear colours.
    fn new(colors: [Vec3; 2], used: &[[f32; 4]]) -> Self {
        let mut palette = Self {
            colors,
            brightest: 1.,
        };
        let tones = used.iter().map(|&color| palette.split(color).y);
        palette.brightest = tones.fold(0., f32::max);
        palette
    }

    /// Returns the share of the second colour, then the brightness.
    fn split(&self, color: [f32; 4]) -> Vec2 {
        // Find the amounts of both colours that come closest to this one.
        let [a, b] = self.colors;
        let color = Vec4::from(color).truncate();
        let both = Vec2::new(a.dot(a), a.dot(b));
        let sums = Mat2::from_cols(both, Vec2::new(both.y, b.dot(b)));
        let amounts = sums.inverse() * Vec2::new(a.dot(color), b.dot(color));

        let brightness = amounts.element_sum();
        Vec2::new((amounts.y / brightness).clamp(0., 1.), brightness)
    }

    /// Where the texture has this linear colour.
    fn uv(&self, color: [f32; 4]) -> Vec2 {
        let at = self.split(color) / Vec2::new(1., self.brightest);
        (at * (SIDE - 1) as f32 + 0.5) / SIDE as f32
    }

    fn image(&self) -> Image {
        let [a, b] = self.colors;
        let share = |i: usize| i as f32 / (SIDE - 1) as f32;
        let pixels =
            (0..SIDE * SIDE).map(|i| self.brightest * share(i / SIDE) * a.lerp(b, share(i % SIDE)));
        image(SIDE, pixels)
    }
}

/// Makes an image of this width from linear colours.
fn image(width: usize, pixels: impl Iterator<Item = Vec3>) -> Image {
    let bytes = |c: Vec3| Color::linear_rgb(c.x, c.y, c.z).to_srgba().to_u8_array();
    let rgba: Vec<u8> = pixels.flat_map(bytes).collect();
    Image {
        width: width as u32,
        height: (rgba.len() / (4 * width)) as u32,
        rgba,
        srgb: true,
    }
}

/// Makes vertices with smooth shading. `uv` returns the texture position of each point.
fn vertices(shape: &Shape, uv: impl Fn(usize) -> Vec2) -> Vec<Vertex> {
    let mut vertices: Vec<_> = (shape.positions.iter().enumerate())
        .map(|(i, &position)| Vertex {
            uv: uv(i),
            ..Vertex::at(position.into())
        })
        .collect();

    // Average the directions of the triangles around each point. Larger ones count more.
    for &face in shape.indices.as_chunks::<3>().0 {
        let [a, b, c] = face.map(|i| vertices[i as usize].position);
        let normal = (b - a).cross(c - a);
        for i in face {
            vertices[i as usize].normal += normal;
        }
    }
    for vertex in &mut vertices {
        vertex.normal = vertex.normal.normalize_or_zero();
    }
    vertices
}

/// Sorts triangles into squares of this width, without dividing any plant or rock.
fn patches(shape: &Shape, width: f32) -> Vec<Vec<[u32; 3]>> {
    let mut patches = BTreeMap::<[i32; 2], Vec<_>>::new();
    let mut from = (0, 0);
    for &to in &shape.ends {
        if to.0 > from.0 {
            let [x, _, z] = shape.positions[from.0];
            let square = [x, z].map(|at| (at / width).floor() as i32);
            let faces = shape.indices[from.1..to.1].as_chunks::<3>().0;
            patches.entry(square).or_default().extend(faces);
        }
        from = to;
    }
    patches.into_values().collect()
}

/// Adds a mesh of these triangles, with only the vertices that they use.
fn add(
    model: &mut SourceModel,
    tag: &str,
    material: usize,
    vertices: &[Vertex],
    faces: &[[u32; 3]],
) {
    let mut places = HashMap::new();
    let mut mesh = Mesh {
        vertices: vec![],
        colors: vec![],
        faces: vec![],
        material,
    };
    for face in faces {
        let face = face.map(|i| {
            *places.entry(i).or_insert_with(|| {
                mesh.vertices.push(vertices[i as usize]);
                mesh.vertices.len() as u32 - 1
            })
        });
        mesh.faces.push(face);
    }

    // Describe the mesh and place it once.
    let points = mesh.vertices.iter().map(|vertex| vertex.position);
    let low = points.clone().fold(Vec3::INFINITY, Vec3::min);
    let high = points.fold(Vec3::NEG_INFINITY, Vec3::max);
    let scene = &mut model.scene;
    scene.placements.push(Placement {
        surface: scene.surfaces.len(),
        transform: Mat4::IDENTITY,
        color: None,
        node: scene.placements.len(),
        node_name: None,
        node_tag: Some(tag.to_owned()),
    });
    scene.surfaces.push(Surface {
        name: None,
        tag: None,
        mesh_tag: None,
        material,
        vertex_colors: false,
        triangles: mesh.faces.len() as u32,
        bounds: (low, high),
    });
    model.meshes.push(mesh);
}

/// Adds a material that is visible from both sides, and returns its number.
fn paint(model: &mut SourceModel, name: &str, image: Option<Image>, color: Vec3) -> usize {
    let color_texture = image.map(|image| {
        model.images.push(image);
        model.images.len() - 1
    });
    model.scene.materials.push(Material {
        name: Some(name.to_owned()),
        color: color.extend(1.),
        color_texture,
        double_sided: true,
        wrap: [Wrap::Clamp; 2],
        ..default()
    });
    model.scene.materials.len() - 1
}

/// Turns the shapes of the terrain, which have a colour at each point, into a model with
/// textures.
fn scenery() -> SourceModel {
    let [ground, grass, shrubs, rocks] = terrain::surfaces();
    let mut model = SourceModel::default();

    // The texture of the ground has one pixel for each of its points.
    let side = GROUND_STEPS as usize + 1;
    let colors = ground.colors.iter().map(|&c| Vec4::from(c).truncate());
    let soil = paint(&mut model, "Ground", Some(image(side, colors)), Vec3::ONE);
    model.scene.materials[soil].double_sided = false;
    let points = vertices(&ground, |i| {
        (Vec2::new((i % side) as f32, (i / side) as f32) + 0.5) / side as f32
    });
    let faces = ground.indices.as_chunks::<3>().0;
    add(&mut model, "Ground", soil, &points, faces);

    // Shrubs have stems, which stay triangles like the wood of trees.
    let bark = terrain::BARK.extend(1.).to_array();
    let wood = paint(&mut model, "Stem", None, terrain::BARK);
    for (name, shape, width, colors) in [
        ("Rock", &rocks, f32::INFINITY, terrain::STONE),
        ("Shrub", &shrubs, 8., terrain::LEAVES),
        ("Grass", &grass, 4., terrain::BLADES),
    ] {
        let mut mixed = shape.colors.clone();
        mixed.retain(|&color| color != bark);
        let palette = Palette::new(colors, &mixed);
        let material = paint(&mut model, name, Some(palette.image()), Vec3::ONE);
        let points = vertices(shape, |i| palette.uv(shape.colors[i]));

        for faces in patches(shape, width) {
            let is_stem = |face: &[u32; 3]| shape.colors[face[0] as usize] == bark;
            let (stems, rest): (Vec<_>, Vec<_>) = faces.into_iter().partition(is_stem);
            if !stems.is_empty() {
                add(&mut model, "Stem", wood, &points, &stems);
            }
            add(&mut model, name, material, &points, &rest);
        }
    }
    model
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::USizeVec2;

    /// Looks up a colour the way a shader does, by blending the four nearest pixels.
    fn sample(image: &Image, uv: Vec2) -> Vec3 {
        let pixel = |x: usize, y: usize| {
            let i = 4 * (y * image.width as usize + x);
            let [r, g, b] = [0, 1, 2].map(|k| image.rgba[i + k]);
            Color::srgb_u8(r, g, b).to_linear().to_vec3()
        };
        let size = USizeVec2::new(image.width as usize, image.height as usize);
        let at = uv * size.as_vec2() - 0.5;
        let low = at.max(Vec2::ZERO).floor().as_usizevec2();
        let high = (low + 1).min(size - 1);
        let t = at - low.as_vec2();
        let row = |y| pixel(low.x, y).lerp(pixel(high.x, y), t.x);
        row(low.y).lerp(row(high.y), t.y)
    }

    #[test]
    fn every_triangle_keeps_its_place_and_colours() {
        type Corner = ([u32; 3], Vec3);
        let mut expected: Vec<Corner> = vec![];
        for shape in terrain::surfaces() {
            expected.extend(shape.indices.iter().map(|&i| {
                let color = Vec4::from(shape.colors[i as usize]).truncate();
                (shape.positions[i as usize].map(f32::to_bits), color)
            }));
        }

        let model = scenery();
        let mut found: Vec<Corner> = vec![];
        for mesh in &model.meshes {
            let material = &model.scene.materials[mesh.material];
            let image = material.color_texture.map(|id| &model.images[id]);
            for &i in mesh.faces.as_flattened() {
                let vertex = &mesh.vertices[i as usize];
                let color = image.map_or(Vec3::ONE, |image| sample(image, vertex.uv));
                let place = vertex.position.to_array().map(f32::to_bits);
                found.push((place, color * material.color.truncate()));
            }
        }

        assert_eq!(expected.len(), found.len());
        for list in [&mut expected, &mut found] {
            list.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.y.total_cmp(&b.1.y)));
        }
        for (a, b) in expected.iter().zip(&found) {
            assert_eq!(a.0, b.0);
            // Eight bits can't store every colour exactly.
            assert!(a.1.abs_diff_eq(b.1, 0.004), "{} became {}", a.1, b.1);
        }
    }

    #[test]
    fn the_ground_faces_up() {
        let ground = &scenery().meshes[0];
        assert!(ground.vertices.iter().all(|vertex| vertex.normal.y > 0.));
    }
}

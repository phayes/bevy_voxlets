//! Reads glTF files, both `.glb` and `.gltf`.
use crate::{
    Image, Material, Model, ModelConfig, Placement, Surface,
    model::bounds,
    tangents::{self, TexturePlacement},
};
use anyhow::{Context, Result, bail, ensure};
use glam::{Affine3A, DAffine3, DMat4, DQuat, DVec3, Mat4, Vec2, Vec3, Vec4};
use gltf::{
    Document, Gltf, Semantic,
    accessor::{DataType, Dimensions},
    image::Format,
    material::AlphaMode,
    mesh::Mode,
    texture::MagFilter,
    texture::WrappingMode,
};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};
use voxlets::bake::{MAX_COLOR, Mesh, Vertex, Wrap, valid_color};

/// Custom property on a node, primitive, mesh or material.
const TAG: &str = "bake_tag";
/// Node property that supplies the linear RGB tint for [`Placement::color`].
const COLOR: &str = "bake_color";

/// Original JSON fields needed to preserve transform precision and texture settings.
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct Raw {
    #[serde(default)]
    nodes: Vec<RawNode>,
    #[serde(default)]
    materials: Vec<RawMaterial>,
    #[serde(default)]
    extensions_used: Vec<String>,
    #[serde(default)]
    animations: Vec<serde::de::IgnoredAny>,
}

impl Raw {
    /// Extracts the JSON fields from a complete `.glb` or `.gltf` file.
    fn read(bytes: &[u8]) -> Result<Self> {
        Ok(if bytes.starts_with(b"glTF") {
            serde_json::from_slice(&gltf::Glb::from_slice(bytes)?.json)?
        } else {
            serde_json::from_slice(bytes)?
        })
    }
}

/// Double-precision transforms. Rounding them early moves deeply nested objects.
#[derive(serde::Deserialize)]
struct RawNode {
    matrix: Option<DMat4>,
    translation: Option<DVec3>,
    rotation: Option<DQuat>,
    scale: Option<DVec3>,
}

impl RawNode {
    fn transform(&self) -> DAffine3 {
        if let Some(matrix) = self.matrix {
            return DAffine3::from_mat4(matrix);
        }
        DAffine3::from_scale_rotation_translation(
            self.scale.unwrap_or(DVec3::ONE),
            self.rotation.unwrap_or(DQuat::IDENTITY).normalize(),
            self.translation.unwrap_or(DVec3::ZERO),
        )
    }
}

#[derive(Default, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct RawMaterial {
    pbr_metallic_roughness: RawPbr,
    normal_texture: Option<RawTexture>,
    occlusion_texture: Option<RawTexture>,
    emissive_texture: Option<RawTexture>,
}

#[derive(Default, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct RawPbr {
    base_color_texture: Option<RawTexture>,
    metallic_roughness_texture: Option<RawTexture>,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTexture {
    #[serde(default)]
    tex_coord: u32,
    #[serde(default)]
    extensions: RawExtensions,
}

#[derive(Default, serde::Deserialize)]
struct RawExtensions {
    #[serde(rename = "KHR_texture_transform")]
    transform: Option<RawTransform>,
}

#[derive(serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct RawTransform {
    offset: Vec2,
    rotation: f32,
    scale: Vec2,
    tex_coord: Option<u32>,
}

impl Default for RawTransform {
    fn default() -> Self {
        Self {
            offset: Vec2::ZERO,
            rotation: 0.,
            scale: Vec2::ONE,
            tex_coord: None,
        }
    }
}

impl RawTexture {
    /// Selects the texture coordinates and applies any overrides from the glTF extension.
    fn placement(&self) -> TexturePlacement {
        let mut placed = TexturePlacement {
            set: self.tex_coord,
            ..Default::default()
        };
        if let Some(t) = &self.extensions.transform {
            placed.set = t.tex_coord.unwrap_or(self.tex_coord);
            placed.offset = t.offset;
            placed.rotation = t.rotation;
            placed.scale = t.scale;
        }
        placed
    }
}

impl Model {
    /// Reads a `.glb` or `.gltf` file, and any files it refers to. Pass the settings that
    /// you will bake it with.
    ///
    /// Reads the default scene, or the first scene if no default is set. Missing data,
    /// skinning, shape keys and blended transparency return errors. Check [`Model::warnings`]
    /// for ignored features such as animations.
    ///
    /// The material colour is multiplied by the first vertex colour set (`COLOR_0`) and
    /// the node's optional `bake_color` property, an array of linear red, green and blue
    /// values. Children inherit neither `bake_color` nor `bake_tag`. RGB values outside
    /// 0 to [`MAX_COLOR`](voxlets::bake::MAX_COLOR) cause an error. Values above 1 brighten
    /// the material. All-white vertex colours are omitted.
    ///
    /// Extra colour sets and vertex opacity below 1 produce warnings and are ignored.
    /// For materials with an alpha cutoff, vertex opacity below 1 causes an error instead.
    /// Put opacity in the colour texture to preserve transparent areas.
    ///
    /// Following the glTF standard, a material without a metalness value counts as fully
    /// metal.
    pub fn load(path: &Path, config: &ModelConfig) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_gltf(&bytes, path.parent(), config)
            .with_context(|| format!("importing {}", path.display()))
    }

    /// Pass the complete `.glb` or `.gltf` bytes and the folder containing any external
    /// resources. Use `None` for a self-contained file. The same limits and errors as
    /// [`Self::load`] apply.
    pub fn from_gltf(bytes: &[u8], folder: Option<&Path>, config: &ModelConfig) -> Result<Self> {
        let Gltf { document, blob } = Gltf::from_slice(bytes)?;
        let raw = Raw::read(bytes)?;
        let buffers = gltf::import_buffers(&document, folder, blob)?;

        let mut model = Self::default();
        let objects = objects(&document, &raw)?;
        let meshes = used_meshes(&document, &objects);
        let materials = used_materials(&document, &raw, &meshes)?;
        let materials = model.read_materials(materials, folder, &buffers, config)?;
        model.read_surfaces(&buffers, &objects, &meshes, &materials)?;
        model.note_ignored(&raw);
        ensure!(
            !model.scene.placements.is_empty(),
            "the scene has no triangles"
        );
        Ok(model)
    }

    /// Loads these materials and their images. Maps file indices to scene materials.
    fn read_materials(
        &mut self,
        materials: Vec<(gltf::Material, Maps)>,
        folder: Option<&Path>,
        buffers: &[gltf::buffer::Data],
        config: &ModelConfig,
    ) -> Result<BTreeMap<usize, Placed>> {
        let mut places = BTreeMap::new();
        // Reuse images only when their pixels need the same changes.
        let mut loaded = BTreeMap::new();
        for (material, maps) in materials {
            let id = material.index().context("a material has no number")?;
            let name = material.name().map(str::to_owned);
            let label = label("material", id, name.as_deref());
            let pbr = material.pbr_metallic_roughness();
            let (smooth, wrap) = maps.sampler.unwrap_or((true, [Wrap::Repeat; 2]));
            if maps.lost_occlusion {
                self.warnings.push(format!(
                    "{label}: ignoring its occlusion map, which is placed or filtered \
                     differently from its other maps"
                ));
            }

            let mut image = |texture: &Option<gltf::Texture>, uses| -> Result<Option<usize>> {
                let Some(source) = texture.as_ref().map(|t| t.source()) else {
                    return Ok(None);
                };
                let srgb = matches!(uses, Pixels::Colors | Pixels::Masked);
                let key = (source.index(), uses);
                if let Some(&id) = loaded.get(&key) {
                    return Ok(Some(id));
                }
                let folder = match source.source() {
                    // The library requires a folder even for a self-contained data URI.
                    gltf::image::Source::Uri { uri, .. } if uri.starts_with("data:") => {
                        Some(Path::new(""))
                    }
                    gltf::image::Source::View { view, .. } => {
                        let end = view.offset().checked_add(view.length());
                        ensure!(
                            end.is_some_and(|end| end <= buffers[view.buffer().index()].len()),
                            "an image for {label} runs past the end of its data"
                        );
                        folder
                    }
                    _ => folder,
                };
                let mut data = gltf::image::Data::from_source(source.source(), folder, buffers)
                    .and_then(|data| pixels(data, srgb))
                    .with_context(|| format!("reading an image for {label}"))?;
                uses.adjust(&mut data.rgba);
                self.images.push(data);
                loaded.insert(key, self.images.len() - 1);
                Ok(Some(self.images.len() - 1))
            };

            let masked = material.alpha_mode() == AlphaMode::Mask;
            let colors = if masked {
                Pixels::Masked
            } else {
                Pixels::Colors
            };
            // A glow map can share the colour map's picture, because holes don't glow.
            let source = |t: &Option<gltf::Texture>| t.as_ref().map(|t| t.source().index());
            let glows = if source(&maps.emissive) == source(&maps.color) {
                colors
            } else {
                Pixels::Colors
            };
            let strength = material.occlusion_texture().map_or(1., |t| t.strength());
            let occlusion = if strength == 1. {
                Pixels::Values
            } else {
                Pixels::Occlusion(strength.to_bits())
            };
            let specular = material.specular();
            if specular.as_ref().is_some_and(|s| {
                s.specular_texture().is_some()
                    || s.specular_color_texture().is_some()
                    || s.specular_color_factor() != [1.; 3]
            }) {
                self.warnings
                    .push(format!("{label}: ignoring its reflection colour and maps"));
            }
            let glow = material.emissive_strength().unwrap_or(1.);
            let keep_uvs = name.as_ref().is_some_and(|n| config.keep_uvs.contains(n));
            let read = Material {
                tag: tag(material.extras(), &label)?,
                color: Vec4::from(pbr.base_color_factor()),
                color_texture: image(&maps.color, colors)?,
                normal_texture: image(&maps.normal, Pixels::Values)?,
                normal_scale: material.normal_texture().map_or(1., |t| t.scale()),
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                metallic_roughness_texture: image(&maps.metallic_roughness, Pixels::Values)?,
                reflectance: reflectance(
                    material.ior().unwrap_or(1.5),
                    specular.map_or(1., |s| s.specular_factor()),
                ),
                occlusion_texture: image(&maps.occlusion, occlusion)?,
                emissive: glow * Vec3::from(material.emissive_factor()),
                emissive_texture: image(&maps.emissive, glows)?,
                cutoff: masked.then(|| material.alpha_cutoff().unwrap_or(0.5)),
                double_sided: material.double_sided(),
                smooth,
                wrap,
                keep_uvs,
                name,
            };
            read.check()?;
            let placed = Placed {
                material: self.scene.materials.len(),
                texture: maps.placed.or(keep_uvs.then(Default::default)),
            };
            places.insert(id, placed);
            self.scene.materials.push(read);
        }
        Ok(places)
    }

    /// Reads each mesh, then places its surfaces in scene order.
    fn read_surfaces(
        &mut self,
        buffers: &[gltf::buffer::Data],
        objects: &[Object],
        meshes: &[(gltf::Mesh, String)],
        materials: &BTreeMap<usize, Placed>,
    ) -> Result<()> {
        let mut plain = None;
        let mut ids = BTreeMap::new();
        for (mesh, label) in meshes {
            let scene = &mut self.scene;
            let first = scene.surfaces.len();
            for primitive in mesh.primitives() {
                let material = primitive.material();
                ensure!(
                    material.alpha_mode() != AlphaMode::Blend,
                    "{label} uses blended transparency. Use an opaque or masked material"
                );
                let (id, placed) = match material.index() {
                    Some(id) => (materials[&id].material, materials[&id].texture),
                    None => {
                        // The standard's own default, which is a rough metal.
                        let id = *plain.get_or_insert_with(|| {
                            scene.materials.push(Material {
                                metallic: 1.,
                                roughness: 1.,
                                reflectance: reflectance(1.5, 1.),
                                ..Default::default()
                            });
                            scene.materials.len() - 1
                        });
                        (id, None)
                    }
                };
                let mut notes = vec![];
                let settings = &scene.materials[id];
                let mesh_data = triangles(&primitive, buffers, placed, settings, id, &mut notes)
                    .with_context(|| label.clone())?;
                let notes = notes.iter().map(|note| format!("{label}: {note}"));
                self.warnings.extend(notes);
                scene.surfaces.push(Surface {
                    name: mesh.name().map(str::to_owned),
                    tag: tag(primitive.extras(), label)?,
                    mesh_tag: tag(mesh.extras(), label)?,
                    material: id,
                    vertex_colors: !mesh_data.colors.is_empty(),
                    triangles: mesh_data.faces.len().try_into()?,
                    bounds: bounds(&mesh_data),
                });
                self.meshes.push(mesh_data);
            }
            ids.insert(mesh.index(), first..scene.surfaces.len());
        }

        for object in objects {
            for surface in ids[&object.mesh].clone() {
                self.scene.placements.push(Placement {
                    surface,
                    transform: object.transform,
                    color: object.color,
                    node: object.node,
                    node_name: object.name.clone(),
                    node_tag: object.tag.clone(),
                });
            }
        }
        Ok(())
    }

    /// Lists features that load but don't affect the bake.
    fn note_ignored(&mut self, raw: &Raw) {
        if !raw.animations.is_empty() {
            self.warnings.push("ignoring animations".into());
        }
        let known = [
            "KHR_texture_transform",
            "KHR_materials_emissive_strength",
            "KHR_materials_ior",
            "KHR_materials_specular",
        ];
        for name in raw
            .extensions_used
            .iter()
            .filter(|n| !known.contains(&n.as_str()))
        {
            self.warnings.push(format!("ignoring the {name} extension"));
        }
    }
}

/// What an image's pixels are for, which decides how to change them on import.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Pixels {
    /// Colours whose opacity doesn't matter.
    Colors,
    /// Colours whose opacity cuts holes.
    Masked,
    /// Plain numbers.
    Values,
    /// An occlusion map with the bits of its strength, when that isn't one.
    Occlusion(u32),
}

impl Pixels {
    fn adjust(self, rgba: &mut [u8]) {
        match self {
            // Force opaque pixels before shrinking so alpha cannot bias the colours.
            Self::Colors => {
                let opacity = rgba.iter_mut().skip(3).step_by(4);
                opacity.for_each(|a| *a = 255);
            }
            Self::Occlusion(strength) => {
                let strength = f32::from_bits(strength);
                let light = rgba.iter_mut().step_by(4);
                light.for_each(|r| {
                    *r = (255. - strength * (255. - f32::from(*r))).round() as u8;
                });
            }
            Self::Masked | Self::Values => {}
        }
    }
}

/// Converts an index of refraction and a strength from 0 to 1 to [`Material::reflectance`].
fn reflectance(ior: f32, strength: f32) -> f32 {
    let head_on = ((ior - 1.) / (ior + 1.)).powi(2) * strength;
    (head_on / 0.16).sqrt().min(1.)
}

/// Where an imported material went, and how its meshes find their texture coordinates.
struct Placed {
    /// Position in [`Scene::materials`](crate::Scene::materials).
    material: usize,
    /// `None` if the material needs no texture coordinates.
    texture: Option<TexturePlacement>,
}

/// The textures of a material that affect the bake, and the settings they share.
#[derive(Default)]
struct Maps<'a> {
    color: Option<gltf::Texture<'a>>,
    normal: Option<gltf::Texture<'a>>,
    metallic_roughness: Option<gltf::Texture<'a>>,
    occlusion: Option<gltf::Texture<'a>>,
    emissive: Option<gltf::Texture<'a>>,
    placed: Option<TexturePlacement>,
    sampler: Option<(bool, [Wrap; 2])>,
    /// The material has an occlusion map, but its settings differ from the others.
    lost_occlusion: bool,
}

impl<'a> Maps<'a> {
    /// Fails if the maps differ in coordinates, transforms or sampling settings. Only the
    /// occlusion map may differ, and is then left out.
    fn new(material: &gltf::Material<'a>, raw: &RawMaterial, label: &str) -> Result<Self> {
        let pbr = material.pbr_metallic_roughness();
        let own = &raw.pbr_metallic_roughness;
        // A map multiplied by zero has no effect.
        let glows = material.emissive_factor() != [0.; 3];
        let mut maps = Self {
            color: pbr.base_color_texture().map(|t| t.texture()),
            normal: material.normal_texture().map(|t| t.texture()),
            metallic_roughness: pbr.metallic_roughness_texture().map(|t| t.texture()),
            occlusion: material.occlusion_texture().map(|t| t.texture()),
            emissive: material.emissive_texture().map(|t| t.texture()),
            ..Default::default()
        };
        maps.emissive = maps.emissive.filter(|_| glows);

        let all = [
            ("colour", &maps.color, &own.base_color_texture),
            ("normal", &maps.normal, &raw.normal_texture),
            (
                "metallic and roughness",
                &maps.metallic_roughness,
                &own.metallic_roughness_texture,
            ),
            ("glow", &maps.emissive, &raw.emissive_texture),
            ("occlusion", &maps.occlusion, &raw.occlusion_texture),
        ];
        let mut first = None;
        for (name, texture, raw) in all {
            let (Some(texture), Some(raw)) = (texture, raw) else {
                continue;
            };
            let own = (raw.placement(), sampler(&texture.sampler()));
            let (other, shared) = *first.get_or_insert((name, own));
            if own != shared {
                maps.lost_occlusion = name == "occlusion";
                ensure!(
                    maps.lost_occlusion,
                    "{label} places, repeats or filters its {other} and {name} maps differently"
                );
            }
        }
        if maps.lost_occlusion {
            maps.occlusion = None;
        }
        if let Some((_, (placed, sampler))) = first {
            maps.placed = Some(placed);
            maps.sampler = Some(sampler);
        }
        Ok(maps)
    }

    fn images(&self) -> impl Iterator<Item = usize> {
        let all = [
            &self.color,
            &self.normal,
            &self.metallic_roughness,
            &self.occlusion,
            &self.emissive,
        ];
        all.into_iter().flatten().map(|t| t.source().index())
    }
}

/// A scene object that places a mesh.
struct Object {
    mesh: usize,
    node: usize,
    name: Option<String>,
    tag: Option<String>,
    color: Option<Vec3>,
    transform: Mat4,
}

/// Lists used meshes in file order. Error labels name the first object using each mesh.
fn used_meshes<'a>(document: &'a Document, objects: &[Object]) -> Vec<(gltf::Mesh<'a>, String)> {
    let mut firsts = BTreeMap::new();
    for object in objects {
        firsts.entry(object.mesh).or_insert(object);
    }
    document
        .meshes()
        .filter_map(|mesh| {
            let object = firsts.get(&mesh.index())?;
            let owner = label("object", object.node, object.name.as_deref());
            let mesh_label = label("mesh", mesh.index(), mesh.name());
            Some((mesh, format!("{mesh_label} in {owner}")))
        })
        .collect()
}

/// Materials referenced by these meshes in file order. Fails if one has maps that disagree.
fn used_materials<'a>(
    document: &'a Document,
    raw: &Raw,
    meshes: &[(gltf::Mesh, String)],
) -> Result<Vec<(gltf::Material<'a>, Maps<'a>)>> {
    let primitives = meshes.iter().flat_map(|(mesh, _)| mesh.primitives());
    let used: BTreeSet<_> = primitives.filter_map(|p| p.material().index()).collect();
    let materials = document.materials().zip(&raw.materials).enumerate();
    materials
        .filter(|(id, _)| used.contains(id))
        .map(|(id, (material, raw))| {
            let label = label("material", id, material.name());
            let maps = Maps::new(&material, raw, &label)?;
            Ok((material, maps))
        })
        .collect()
}

/// Lists image indices needed for import. Pass the entire file and the document
/// parsed from those same bytes.
pub(crate) fn used_images(document: &Document, bytes: &[u8]) -> Result<BTreeSet<usize>> {
    let raw = Raw::read(bytes)?;
    let objects = objects(document, &raw)?;
    let materials = used_materials(document, &raw, &used_meshes(document, &objects))?;
    let images = materials.iter().flat_map(|(_, maps)| maps.images());
    Ok(images.collect())
}

/// Visits the default scene (or the first) with parents before children and siblings
/// in file order. Rejects repeated nodes and unsupported mesh transforms.
fn objects(document: &Document, raw: &Raw) -> Result<Vec<Object>> {
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .context("the file has no scene")?;
    let mut found = vec![];
    let mut seen = vec![false; raw.nodes.len()];
    let mut stack: Vec<_> = scene.nodes().map(|n| (n, DAffine3::IDENTITY)).collect();
    stack.reverse();
    while let Some((node, parent)) = stack.pop() {
        let label = label("object", node.index(), node.name());
        ensure!(
            !std::mem::replace(&mut seen[node.index()], true),
            "{label} appears twice in the scene"
        );
        let transform = parent * raw.nodes[node.index()].transform();
        if let Some(mesh) = node.mesh() {
            ensure!(node.skin().is_none(), "{label} uses skinning");
            ensure!(
                mesh.primitives().all(|p| p.morph_targets().len() == 0),
                "{label} uses shape keys (morph targets)"
            );
            ensure!(
                transform.inverse().is_finite(),
                "{label} is squashed flat or has an invalid transform"
            );
            found.push(Object {
                mesh: mesh.index(),
                node: node.index(),
                name: node.name().map(str::to_owned),
                tag: tag(node.extras(), &label)?,
                color: color(node.extras(), &label)?,
                transform: Mat4::from(Affine3A::from_cols_array(
                    &transform.as_affine3a().to_cols_array(),
                )),
            });
        }
        let first = stack.len();
        stack.extend(node.children().map(|child| (child, transform)));
        stack[first..].reverse();
    }
    Ok(found)
}

/// Reads a triangle list, rejecting incomplete faces or missing vertex data.
/// Records warnings for ignored colour sets and opacity.
fn triangles(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    placed: Option<TexturePlacement>,
    settings: &Material,
    material: usize,
    notes: &mut Vec<&'static str>,
) -> Result<Mesh> {
    ensure!(
        primitive.mode() == Mode::Triangles,
        "only plain triangle lists are supported, not strips, fans, lines or points"
    );
    // The library panics on data of the wrong type, so check each kind before reading it.
    let has = |semantic, name, sizes: &[Dimensions], types: &[DataType]| {
        readable(primitive.get(&semantic), name, sizes, types)
    };
    let floats = [DataType::F32];
    let fractions = [DataType::U8, DataType::U16, DataType::F32];

    let reader = primitive.reader(|b| buffers.get(b.index()).map(|data| &data[..]));
    ensure!(
        has(
            Semantic::Positions,
            "positions",
            &[Dimensions::Vec3],
            &floats
        )?,
        "no vertex positions"
    );
    let positions = reader.read_positions();
    let positions = positions.context("its positions can't be read")?;
    let mut vertices: Vec<_> = positions.map(|p| Vertex::at(Vec3::from(p))).collect();
    ensure!(
        vertices.iter().all(|v| v.position.is_finite()),
        "a vertex position isn't a finite number"
    );

    // Without an index list, every three vertices form a triangle.
    let whole = [DataType::U8, DataType::U16, DataType::U32];
    let scalar = [Dimensions::Scalar];
    let indices: Vec<u32> = if readable(primitive.indices(), "triangle list", &scalar, &whole)? {
        let indices = reader.read_indices();
        let indices = indices.context("its triangle list can't be read")?;
        indices.into_u32().collect()
    } else {
        (0..vertices.len() as u32).collect()
    };
    ensure!(
        !indices.is_empty()
            && indices.len().is_multiple_of(3)
            && indices.iter().all(|&i| (i as usize) < vertices.len()),
        "the triangle list is empty, incomplete or refers to missing vertices"
    );
    let faces = indices.as_chunks::<3>().0.to_vec();

    // Zero normals tell the baker to shade each triangle as a flat face.
    let count = vertices.len();
    let shaded = has(Semantic::Normals, "normals", &[Dimensions::Vec3], &floats)?;
    if shaded {
        let normals = reader.read_normals().context("its normals can't be read")?;
        ensure!(normals.len() == count, "wrong number of normals");
        for (v, n) in vertices.iter_mut().zip(normals) {
            v.normal = Vec3::from(n);
        }
    }
    if let Some(placed) = placed {
        let set = Semantic::TexCoords(placed.set);
        ensure!(
            has(set, "texture positions", &[Dimensions::Vec2], &fractions)?,
            "its material needs texture positions {}, but there are none",
            placed.set
        );
        let uvs = reader.read_tex_coords(placed.set);
        let uvs = uvs.context("its texture positions can't be read")?;
        let uvs = uvs.into_f32();
        ensure!(uvs.len() == count, "wrong number of texture positions");
        for (v, uv) in vertices.iter_mut().zip(uvs) {
            v.uv = placed.apply(Vec2::from(uv));
        }
    }

    ensure!(
        vertices
            .iter()
            .all(|v| v.normal.is_finite() && v.uv.is_finite()),
        "a normal or texture position isn't a finite number"
    );

    let mut colors = vec![];
    let color = [Dimensions::Vec3, Dimensions::Vec4];
    if has(Semantic::Colors(0), "vertex colours", &color, &fractions)? {
        let stored = reader.read_colors(0);
        let stored = stored.context("its vertex colours can't be read")?;
        let stored: Vec<_> = stored.into_rgba_f32().map(Vec4::from).collect();
        ensure!(stored.len() == count, "wrong number of vertex colours");
        ensure!(
            stored.iter().all(|c| valid_color(c.truncate())),
            "a vertex colour is negative, too large or not a number"
        );
        // Ignoring vertex opacity could fill holes in a masked material.
        if !stored.iter().all(|c| c.w >= 1.) {
            ensure!(
                settings.cutoff.is_none(),
                "its vertex colours are partly transparent, which isn't supported. \
                 Put the opacity in the colour texture"
            );
            notes.push("ignoring the opacity of its vertex colours");
        }
        // Multiplying by white leaves the material unchanged, so skip an all-white buffer.
        if stored.iter().any(|c| c.truncate() != Vec3::ONE) {
            colors.extend(stored.iter().map(|c| c.truncate()));
        }
    }
    let more = |(semantic, _)| matches!(semantic, Semantic::Colors(1..));
    if primitive.attributes().any(more) {
        notes.push("ignoring all but its first set of vertex colours");
    }
    let mut mesh = Mesh {
        vertices,
        colors,
        faces,
        material,
    };

    // Stored tangents describe the original texture axes. Recalculate them if the
    // texture turns or flips, or if the surface needs flat normals.
    if settings.has_tangents() {
        let stored = has(Semantic::Tangents, "tangents", &[Dimensions::Vec4], &floats)?
            && shaded
            && placed.is_none_or(|p| p.keeps_direction());
        if stored {
            let stored = reader.read_tangents();
            let stored = stored.context("its tangents can't be read")?;
            ensure!(stored.len() == count, "wrong number of tangents");
            for (v, t) in mesh.vertices.iter_mut().zip(stored) {
                v.tangent = Vec4::from(t);
            }
            ensure!(
                mesh.vertices.iter().all(|v| v.tangent.is_finite()),
                "a tangent isn't a finite number"
            );
        } else {
            return tangents::generate(mesh);
        }
    }
    Ok(mesh)
}

/// Returns false for absent data. Rejects sparse, empty, mistyped or out-of-bounds
/// data before passing it to the glTF reader.
fn readable(
    data: Option<gltf::Accessor>,
    name: &str,
    sizes: &[Dimensions],
    types: &[DataType],
) -> Result<bool> {
    let Some(data) = data else {
        return Ok(false);
    };
    ensure!(
        data.count() > 0,
        "its {name} can't be read, because there are none"
    );
    let (Some(view), None) = (data.view(), data.sparse()) else {
        bail!("its {name} can't be read, because sparse data isn't supported");
    };
    let stride = view.stride().unwrap_or(data.size());
    ensure!(
        sizes.contains(&data.dimensions())
            && types.contains(&data.data_type())
            && stride >= data.size(),
        "its {name} can't be read, because they have the wrong type"
    );

    // Check both offsets for overflow before the library adds them unchecked.
    let end = (data.count() - 1)
        .checked_mul(stride)
        .and_then(|start| start.checked_add(data.size())?.checked_add(data.offset()));
    let view_end = view.offset().checked_add(view.length());
    ensure!(
        end.is_some_and(|end| end <= view.length())
            && view_end.is_some_and(|end| end <= view.buffer().length()),
        "its {name} can't be read, because they run past the end of the file's data"
    );
    Ok(true)
}

/// Reads a named property from glTF extras, returning `None` if it is missing.
fn property(extras: &gltf::json::Extras, name: &str) -> Result<Option<serde_json::Value>> {
    let Some(extras) = extras else {
        return Ok(None);
    };
    let mut values: serde_json::Value = serde_json::from_str(extras.get())?;
    Ok(values.get_mut(name).map(serde_json::Value::take))
}

/// Reads an optional `bake_tag`. Rejects blank strings and values of other types.
fn tag(extras: &gltf::json::Extras, owner: &str) -> Result<Option<String>> {
    match property(extras, TAG)? {
        None => Ok(None),
        Some(serde_json::Value::String(tag)) if !tag.trim().is_empty() => Ok(Some(tag)),
        Some(other) => bail!("{owner} has a {TAG} that isn't a name: {other}"),
    }
}

/// Reads an optional `bake_color`. Rejects anything except three channels from 0 to [`MAX_COLOR`].
fn color(extras: &gltf::json::Extras, owner: &str) -> Result<Option<Vec3>> {
    let Some(value) = property(extras, COLOR)? else {
        return Ok(None);
    };
    let color = <[f32; 3]>::deserialize(&value).map(Vec3::from);
    match color {
        Ok(color) if valid_color(color) => Ok(Some(color)),
        _ => bail!("{owner} has a {COLOR} that isn't three numbers from 0 to {MAX_COLOR}: {value}"),
    }
}

/// Describes part of a file for messages, such as `object "Pine" (3)`.
pub(crate) fn label(kind: &str, index: usize, name: Option<&str>) -> String {
    match name {
        Some(name) => format!("{kind} \"{name}\" ({index})"),
        None => format!("{kind} {index}"),
    }
}

/// Returns the magnification filter's smoothing choice and the horizontal and vertical wrap modes.
fn sampler(sampler: &gltf::texture::Sampler) -> (bool, [Wrap; 2]) {
    let wrap = |mode| match mode {
        WrappingMode::ClampToEdge => Wrap::Clamp,
        WrappingMode::MirroredRepeat => Wrap::Mirror,
        WrappingMode::Repeat => Wrap::Repeat,
    };
    let smooth = sampler.mag_filter() != Some(MagFilter::Nearest);
    (smooth, [wrap(sampler.wrap_s()), wrap(sampler.wrap_t())])
}

/// Converts integer pixels to RGBA bytes, copying grey into all three colour channels.
/// Floating-point images return an error.
fn pixels(data: gltf::image::Data, srgb: bool) -> gltf::Result<Image> {
    // Round 16-bit values to 8 bits. The library stores them in native byte order.
    let bytes = match data.format {
        Format::R16 | Format::R16G16 | Format::R16G16B16 | Format::R16G16B16A16 => data
            .pixels
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| ((u32::from(u16::from_ne_bytes(v)) * 255 + 32767) / 65535) as u8)
            .collect(),
        Format::R32G32B32FLOAT | Format::R32G32B32A32FLOAT => {
            return Err(gltf::Error::UnsupportedImageEncoding);
        }
        _ => data.pixels,
    };
    let rgba = match data.format {
        Format::R8 | Format::R16 => bytes.iter().flat_map(|&v| [v, v, v, 255]).collect(),
        Format::R8G8 | Format::R16G16 => {
            let pairs = bytes.as_chunks::<2>().0.iter();
            pairs.flat_map(|&[v, a]| [v, v, v, a]).collect()
        }
        Format::R8G8B8 | Format::R16G16B16 => {
            let triples = bytes.as_chunks::<3>().0.iter();
            triples.flat_map(|&[r, g, b]| [r, g, b, 255]).collect()
        }
        _ => bytes,
    };
    Ok(Image {
        width: data.width,
        height: data.height,
        rgba,
        srgb,
    })
}

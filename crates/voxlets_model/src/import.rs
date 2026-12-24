//! Reads glTF files, both `.glb` and `.gltf`.
use crate::{
    Image, Material, Model, Placement, Surface,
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
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};
use voxlets_bake::{Mesh, Vertex, Wrap};

/// Custom property on a node, primitive, mesh or material.
const TAG: &str = "bake_tag";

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
}

#[derive(Default, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct RawPbr {
    base_color_texture: Option<RawTexture>,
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
    /// Reads a `.glb` or `.gltf` file, and any files it refers to.
    ///
    /// Reads the default scene, or the first scene if no default is set. Missing data,
    /// skinning, shape keys and blended transparency return errors. Check [`Model::warnings`]
    /// for ignored features such as animations and vertex colours.
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_gltf(&bytes, path.parent())
            .with_context(|| format!("importing {}", path.display()))
    }

    /// Pass the complete `.glb` or `.gltf` bytes and the folder containing any external
    /// resources. Use `None` for a self-contained file. The same limits and errors as
    /// [`Self::load`] apply.
    pub fn from_gltf(bytes: &[u8], folder: Option<&Path>) -> Result<Self> {
        let Gltf { document, blob } = Gltf::from_slice(bytes)?;
        let raw = Raw::read(bytes)?;
        let buffers = gltf::import_buffers(&document, folder, blob)?;

        let mut model = Self::default();
        let objects = objects(&document, &raw)?;
        let meshes = used_meshes(&document, &objects);
        let materials = model.read_materials(&document, &raw, folder, &buffers, &meshes)?;
        model.read_surfaces(&raw, &buffers, &objects, &meshes, &materials)?;
        model.note_ignored(&document, &raw, &materials);
        ensure!(
            !model.scene.placements.is_empty(),
            "the scene has no triangles"
        );
        Ok(model)
    }

    /// Loads only the materials used by these meshes. Maps file indices to scene indices.
    fn read_materials(
        &mut self,
        document: &Document,
        raw: &Raw,
        folder: Option<&Path>,
        buffers: &[gltf::buffer::Data],
        meshes: &[(gltf::Mesh, String)],
    ) -> Result<BTreeMap<usize, usize>> {
        let used = used_materials(meshes);
        let mut places = BTreeMap::new();
        // Reuse images only when colour space and opacity handling agree.
        let mut loaded = BTreeMap::new();
        for (id, (material, raw)) in document.materials().zip(&raw.materials).enumerate() {
            if !used.contains(&id) {
                continue;
            }
            let name = material.name().map(str::to_owned);
            let label = label("material", id, name.as_deref());
            let pbr = material.pbr_metallic_roughness();
            let [color, normal] = maps(&material);

            // Colour and normal maps must share coordinates, transforms and sampling settings.
            if let (Some(a), Some(b)) = (
                &raw.pbr_metallic_roughness.base_color_texture,
                &raw.normal_texture,
            ) {
                ensure!(
                    a.placement() == b.placement(),
                    "{label} places its colour and normal maps differently"
                );
            }
            let samplers = [&color, &normal].map(|t| t.as_ref().map(|t| sampler(&t.sampler())));
            if let [Some(a), Some(b)] = &samplers {
                ensure!(
                    a == b,
                    "{label} repeats or filters its colour and normal maps differently"
                );
            }
            let (smooth, wrap) = samplers
                .into_iter()
                .flatten()
                .next()
                .unwrap_or((true, [Wrap::Repeat; 2]));

            let masked = material.alpha_mode() == AlphaMode::Mask;
            let mut image = |texture: &Option<gltf::Texture>, srgb| -> Result<Option<usize>> {
                let Some(source) = texture.as_ref().map(|t| t.source()) else {
                    return Ok(None);
                };
                let key = (source.index(), srgb, srgb && masked);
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
                // Force opaque pixels before shrinking so alpha cannot bias the colours.
                if srgb && !masked {
                    data.rgba
                        .iter_mut()
                        .skip(3)
                        .step_by(4)
                        .for_each(|a| *a = 255);
                }
                self.images.push(data);
                loaded.insert(key, self.images.len() - 1);
                Ok(Some(self.images.len() - 1))
            };
            places.insert(id, self.scene.materials.len());
            self.scene.materials.push(Material {
                tag: tag(material.extras(), &label)?,
                color: Vec4::from(pbr.base_color_factor()),
                color_texture: image(&color, true)?,
                normal_texture: image(&normal, false)?,
                normal_scale: material.normal_texture().map_or(1., |t| t.scale()),
                cutoff: masked.then(|| material.alpha_cutoff().unwrap_or(0.5)),
                double_sided: material.double_sided(),
                smooth,
                wrap,
                name,
            });
        }
        Ok(places)
    }

    /// Reads each mesh, then places its surfaces in scene order.
    fn read_surfaces(
        &mut self,
        raw: &Raw,
        buffers: &[gltf::buffer::Data],
        objects: &[Object],
        meshes: &[(gltf::Mesh, String)],
        materials: &BTreeMap<usize, usize>,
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
                let placed = material.index().and_then(|i| raw.materials[i].placed());
                let id = match material.index() {
                    Some(id) => materials[&id],
                    None => *plain.get_or_insert_with(|| {
                        scene.materials.push(Material::default());
                        scene.materials.len() - 1
                    }),
                };
                let mesh_data = triangles(&primitive, buffers, placed, &scene.materials[id], id)
                    .with_context(|| label.clone())?;
                scene.surfaces.push(Surface {
                    name: mesh.name().map(str::to_owned),
                    tag: tag(primitive.extras(), label)?,
                    mesh_tag: tag(mesh.extras(), label)?,
                    material: id,
                    triangles: mesh_data.faces.len().try_into()?,
                    bounds: bounds(&mesh_data),
                });
                self.meshes.push(mesh_data);
                if primitive
                    .attributes()
                    .any(|(s, _)| matches!(s, Semantic::Colors(_)))
                {
                    self.warnings
                        .push(format!("{label}: ignoring its vertex colours"));
                }
            }
            ids.insert(mesh.index(), first..scene.surfaces.len());
        }

        for object in objects {
            for surface in ids[&object.mesh].clone() {
                self.scene.placements.push(Placement {
                    surface,
                    transform: object.transform,
                    node: object.node,
                    node_name: object.name.clone(),
                    node_tag: object.tag.clone(),
                });
            }
        }
        Ok(())
    }

    /// Lists features that load but don't affect the bake.
    fn note_ignored(&mut self, document: &Document, raw: &Raw, used: &BTreeMap<usize, usize>) {
        for (id, material) in document.materials().enumerate() {
            let pbr = material.pbr_metallic_roughness();
            if !used.contains_key(&id) {
                continue;
            }
            let mut ignored = vec![];
            if pbr.metallic_roughness_texture().is_some() {
                ignored.push("metallic and roughness map");
            } else if pbr.metallic_factor() > 0. {
                ignored.push("metallic value");
            }
            if material.occlusion_texture().is_some() {
                ignored.push("occlusion map");
            }
            if material.emissive_texture().is_some() || material.emissive_factor() != [0.; 3] {
                ignored.push("glow");
            }
            if !ignored.is_empty() {
                let label = label("material", id, material.name());
                self.warnings
                    .push(format!("{label}: ignoring its {}", ignored.join(", ")));
            }
        }
        if !raw.animations.is_empty() {
            self.warnings.push("ignoring animations".into());
        }
        let known = ["KHR_texture_transform"];
        for name in raw
            .extensions_used
            .iter()
            .filter(|n| !known.contains(&n.as_str()))
        {
            self.warnings.push(format!("ignoring the {name} extension"));
        }
    }
}

impl RawMaterial {
    /// Shared texture coordinates and transform, if either map is present.
    fn placed(&self) -> Option<TexturePlacement> {
        self.pbr_metallic_roughness
            .base_color_texture
            .as_ref()
            .or(self.normal_texture.as_ref())
            .map(RawTexture::placement)
    }
}

/// A scene object that places a mesh.
struct Object {
    mesh: usize,
    node: usize,
    name: Option<String>,
    tag: Option<String>,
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

/// File indices of the materials referenced by these meshes.
fn used_materials(meshes: &[(gltf::Mesh, String)]) -> BTreeSet<usize> {
    let primitives = meshes.iter().flat_map(|(mesh, _)| mesh.primitives());
    primitives.filter_map(|p| p.material().index()).collect()
}

/// Returns a material's colour and normal maps. The bake ignores any others.
fn maps<'a>(material: &gltf::Material<'a>) -> [Option<gltf::Texture<'a>>; 2] {
    let pbr = material.pbr_metallic_roughness();
    [
        pbr.base_color_texture().map(|t| t.texture()),
        material.normal_texture().map(|t| t.texture()),
    ]
}

/// Lists image indices needed for import. Pass the entire file and the document
/// parsed from those same bytes.
pub(crate) fn used_images(document: &Document, bytes: &[u8]) -> Result<BTreeSet<usize>> {
    let objects = objects(document, &Raw::read(bytes)?)?;
    let used = used_materials(&used_meshes(document, &objects));
    let materials = document.materials().enumerate();
    let materials = materials.filter(|(id, _)| used.contains(id));
    let textures = materials.flat_map(|(_, m)| maps(&m)).flatten();
    Ok(textures.map(|t| t.source().index()).collect())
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

/// Reads one triangle list and rejects incomplete faces or missing vertex data.
fn triangles(
    primitive: &gltf::Primitive,
    buffers: &[gltf::buffer::Data],
    placed: Option<TexturePlacement>,
    settings: &Material,
    material: usize,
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
            "textured, but has no texture positions {}",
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

    // Ignoring vertex opacity could fill holes in a masked material.
    let color = [Dimensions::Vec3, Dimensions::Vec4];
    if settings.cutoff.is_some() && has(Semantic::Colors(0), "vertex colours", &color, &fractions)?
    {
        let colors = reader.read_colors(0);
        let colors = colors.context("its vertex colours can't be read")?;
        ensure!(
            colors.into_rgba_f32().all(|[_, _, _, a]| a >= 1.),
            "its vertex colours are partly transparent, which isn't supported. \
             Put the opacity in the colour texture"
        );
    }

    // Stored tangents describe the original texture axes. Recalculate them if the
    // texture turns or flips, or if the surface needs flat normals.
    if settings.normal_texture.is_some() {
        let stored = has(Semantic::Tangents, "tangents", &[Dimensions::Vec4], &floats)?
            && shaded
            && placed.is_none_or(|p| p.keeps_direction());
        if stored {
            let stored = reader.read_tangents();
            let stored = stored.context("its tangents can't be read")?;
            ensure!(stored.len() == count, "wrong number of tangents");
            for (v, t) in vertices.iter_mut().zip(stored) {
                v.tangent = Vec4::from(t);
            }
            ensure!(
                vertices.iter().all(|v| v.tangent.is_finite()),
                "a tangent isn't a finite number"
            );
        } else {
            return tangents::generate(vertices, faces, material);
        }
    }
    Ok(Mesh {
        vertices,
        faces,
        material,
    })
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

/// Returns `None` for an absent `bake_tag`. A present tag must be a nonblank string.
fn tag(extras: &gltf::json::Extras, owner: &str) -> Result<Option<String>> {
    let Some(extras) = extras else {
        return Ok(None);
    };
    let values: serde_json::Value = serde_json::from_str(extras.get())?;
    match values.get(TAG) {
        None => Ok(None),
        Some(serde_json::Value::String(tag)) if !tag.trim().is_empty() => Ok(Some(tag.clone())),
        Some(other) => bail!("{owner} has a {TAG} that isn't a name: {other}"),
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

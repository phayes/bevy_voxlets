//! Models whose triangles and textures live on the GPU.
use crate::voxels::bake::{Readback, Vertex, valid_color, wait_for};
use crate::{Material, ModelScene, Placement, SourceModel, Surface};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use pecania::workgroup::gpu::Runtime;
use std::{
    ops::Range,
    sync::{Arc, OnceLock},
};
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

mod bake;
mod combined;
mod lods;
mod textures;

pub use crate::meshlets::{GpuTables, MeshletLimits};
pub use combined::{GpuLod, GpuModel, ModelBaker, ModelUpload};

/// Start of a mesh's data in a buffer. The byte offset must be a multiple of the
/// device's `min_storage_buffer_offset_alignment`, usually 256 bytes.
#[derive(Clone, Debug)]
pub struct Region {
    /// Needs `STORAGE` usage.
    pub buffer: w::Buffer,
    pub offset: u64,
}

impl From<w::Buffer> for Region {
    fn from(buffer: w::Buffer) -> Self {
        Self { buffer, offset: 0 }
    }
}

/// How many triangles a generated mesh has.
#[derive(Clone, Debug)]
pub enum TriangleCount {
    Known(u32),
    /// Read the count from a GPU buffer, for example after generating triangles in a shader.
    OnGpu {
        /// One `u32`, which may be the vertex or index count of an indirect draw.
        count: Region,
        /// Set to true for a vertex or index count, which must be divisible by three.
        /// Leave false for a triangle count.
        corners: bool,
        /// Buffer capacity in whole triangles, even when `corners` is true. Must be
        /// positive. The import fails if the mesh exceeds this limit.
        capacity: u32,
    },
}

/// Which material each triangle uses.
#[derive(Clone, Debug)]
pub enum TriangleMaterial {
    /// All triangles share this index into [`GeneratedModel::materials`].
    One(usize),
    /// One `u32` index into [`GeneratedModel::materials`] per triangle, in triangle order.
    /// Reserve space for the full triangle capacity.
    PerTriangle(Region),
}

/// A mesh in GPU buffers, such as one written by a compute shader.
#[derive(Clone, Debug)]
pub struct GeneratedMesh {
    pub name: Option<String>,
    /// Pack each [`Vertex`] into 48 bytes. Write twelve `f32` values in order for position
    /// (3), texture coordinates (2), normal (3) and tangent (4). Set all three vertex
    /// normals to zero for a flat triangle.
    pub vertices: Region,
    /// One linear RGB multiplier per vertex, stored as three consecutive `f32` values.
    /// Each channel must be between 0 and [`MAX_COLOR`](crate::voxels::bake::MAX_COLOR). Values
    /// above 1 brighten the material. Only the final colour is capped at 1 per channel.
    /// Use `None` to omit the colour buffer.
    pub colors: Option<Region>,
    /// Number of vertices in the buffers, including any unused by the triangles.
    pub vertex_count: u32,
    /// Three `u32` indices below `vertex_count` per triangle. Reserve space for the full
    /// triangle capacity. With `None`, each consecutive triple of vertices forms a triangle.
    pub indices: Option<Region>,
    pub triangles: TriangleCount,
    pub material: TriangleMaterial,
}

/// One copy of a generated mesh.
#[derive(Clone, Debug)]
pub struct GeneratedPlacement {
    /// Position in [`GeneratedModel::meshes`].
    pub mesh: usize,
    pub transform: Mat4,
    /// Optional tint for every material in this copy of the mesh. See [`Placement::color`]
    /// for the format and limits. To tint only the leaves, put the leaves and wood in
    /// separate meshes.
    pub color: Option<Vec3>,
    pub name: Option<String>,
    /// A tag here overrides all material tags for this copy.
    pub tag: Option<String>,
}

/// A model made on the GPU. Give each material a `tag` to choose its settings.
///
/// Don't change the buffers until the import finishes.
#[derive(Clone, Debug, Default)]
pub struct GeneratedModel {
    pub materials: Vec<Material>,
    /// Supply a 2D view of each entire texture. The importer doesn't check the views.
    /// Use single-sampled 2D textures with one layer and a filterable float format.
    /// Both texture and view need `TEXTURE_BINDING` usage. Use sRGB views for colour and
    /// glow, and linear views for everything else. Metallic and roughness maps need all
    /// of their red, green and blue channels.
    ///
    /// For textures larger than [`max_texture`](lodlets::VoxletSettings::max_texture),
    /// include smaller copies (mip levels) down to a size that fits.
    pub textures: Vec<w::TextureView>,
    pub meshes: Vec<GeneratedMesh>,
    pub placements: Vec<GeneratedPlacement>,
}

/// Validated triangles for one surface. Two corners share a vertex only when all vertex
/// data, including colour, matches exactly.
#[derive(Clone, Debug)]
pub struct GpuSurface {
    /// Tightly packed [`Vertex`] values.
    pub vertices: w::Buffer,
    /// Three `f32` values per vertex in RGB order when [`Surface::vertex_colors`] is set.
    pub colors: Option<w::Buffer>,
    pub vertex_count: u32,
    /// Three `u32` vertex numbers per triangle.
    pub indices: w::Buffer,
}

/// An imported model ready for baking on the GPU.
#[derive(Clone, Debug)]
pub struct GpuSource {
    pub scene: ModelScene,
    /// Triangles for each surface, in the same order as [`ModelScene::surfaces`].
    pub surfaces: Vec<GpuSurface>,
    /// Texture views indexed by the materials. File imports include mip levels for distant views.
    pub textures: Vec<w::TextureView>,
}

const INDEXED: u32 = 1;
const PER_TRIANGLE: u32 = 2;
const SORTED: u32 = 4;
const KEEP_UV: u32 = 8;
const KEEP_TANGENT: u32 = 16;
const COLORED: u32 = 32;

/// Report header length in `u32` words. Each material adds `STRIDE` words.
const HEADER: usize = 3;
const STRIDE: usize = 7;

/// Errors in order of bit position in the shader's report, lowest bit first.
const PROBLEMS: [&str; 7] = [
    "has more triangles than its buffers can hold",
    "ends partway through a triangle",
    "uses a material number that doesn't exist",
    "refers to a vertex that doesn't exist",
    "has a vertex value that isn't a finite number",
    "has too many vertices that are hard to tell apart",
    "has a vertex colour that is negative, too large or not a number",
];

/// Layout must match `Params` in `gather.wesl`.
#[derive(Clone, Copy, Default, Pod, Zeroable)]
#[repr(C)]
struct Params {
    vertices: u32,
    capacity: u32,
    unit: u32,
    materials: u32,
    material: u32,
    flags: u32,
    width: u32,
    first: u32,
    count: u32,
    places: u32,
    pad: [u32; 2],
}

/// Number of triangle corners the shader counts per block.
const BLOCK: u32 = 2048;

struct Pipelines {
    inspect: w::ComputePipeline,
    keys: w::ComputePipeline,
    claim: w::ComputePipeline,
    find: w::ComputePipeline,
    keep: w::ComputePipeline,
    number: w::ComputePipeline,
    emit_indices: w::ComputePipeline,
    emit_vertices: w::ComputePipeline,
    emit_colors: w::ComputePipeline,
    texels: w::ComputePipeline,
}

struct ImportPipelines {
    pipelines: Pipelines,
    lod: lods::Pipelines,
}

impl Shared {
    fn shader(&self, shader: &'static str) -> w::ShaderModule {
        self.device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("LODlets import"),
            source: w::ShaderSource::Wgsl(shader.into()),
        })
    }
    fn compile(&self, module: &w::ShaderModule, entry: &str) -> w::ComputePipeline {
        self.device
            .create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("LODlets import"),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
    }
    // A file upload uses only unpacking. Source imports never need unpacking.
    fn import(&self) -> &ImportPipelines {
        self.import.get_or_init(|| {
            let gather = self.shader(crate::GATHER);
            let split = self.shader(crate::SPLIT);
            let pipeline = |entry| self.compile(&gather, entry);
            ImportPipelines {
                pipelines: Pipelines {
                    inspect: pipeline("inspect"),
                    keys: pipeline("keys"),
                    claim: pipeline("claim"),
                    find: pipeline("find"),
                    keep: pipeline("keep"),
                    number: pipeline("number"),
                    emit_indices: pipeline("emit_indices"),
                    emit_vertices: pipeline("emit_vertices"),
                    emit_colors: pipeline("emit_colors"),
                    texels: self.compile(&self.shader(crate::TEXELS), "main"),
                },
                lod: lods::Pipelines::new(|entry| self.compile(&split, entry)),
            }
        })
    }
    fn unpacked(&self) -> &w::ComputePipeline {
        self.unpacked
            .get_or_init(|| self.compile(&self.shader(crate::UNPACKED), "main"))
    }
}

struct Shared {
    device: w::Device,
    queue: w::Queue,
    runtime: Runtime,
    import: OnceLock<ImportPipelines>,
    unpacked: OnceLock<w::ComputePipeline>,
    shrink: textures::Shrink,
    /// Stands in for buffers a mesh doesn't have.
    empty: w::Buffer,
    /// Stands in for textures a material doesn't have.
    blank: w::TextureView,
}

/// Prepares models on the GPU. Create one and reuse it, because it compiles shaders.
#[derive(Clone)]
pub struct Importer(Arc<Shared>);

impl Importer {
    /// Uses this device and queue for every import.
    ///
    /// Requires at least eight storage buffers per shader stage, 256 threads in a
    /// workgroup along X and 65,535 workgroups per dimension. Lower limits return an error.
    pub fn new(device: &w::Device, queue: &w::Queue) -> Result<Self> {
        let limits = device.limits();
        ensure!(
            limits.max_storage_buffers_per_shader_stage >= 8
                && limits.max_compute_invocations_per_workgroup >= 256
                && limits.max_compute_workgroup_size_x >= 256
                && limits.max_compute_workgroups_per_dimension >= 65535,
            "importing needs eight storage buffers per shader, 256 threads per workgroup \
             and 65535 workgroups per dimension"
        );
        let blank = device.create_texture(&w::TextureDescriptor {
            label: Some("LODlets import"),
            size: Default::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba8Unorm,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Ok(Self(Arc::new(Shared {
            import: OnceLock::new(),
            unpacked: OnceLock::new(),
            shrink: textures::Shrink::new(device),
            empty: storage(device, 16),
            blank: blank.create_view(&Default::default()),
            runtime: Runtime::new(device),
            device: device.clone(),
            queue: queue.clone(),
        })))
    }

    /// Starts checking a generated model. Supply at least one placement and use finite,
    /// invertible affine transforms. Invalid references or buffer layouts can fail here.
    /// Call [`Import::advance`] each frame or [`Import::finish`] to wait for the geometry
    /// checks. Keep the input buffers unchanged until then.
    pub fn start(&self, model: GeneratedModel) -> Result<Import> {
        let shared = &self.0;
        ensure!(!model.placements.is_empty(), "the model places no meshes");
        for (i, p) in model.placements.iter().enumerate() {
            ensure!(p.mesh < model.meshes.len(), "placement {i} has no mesh");
            let m = p.transform;
            ensure!(
                m.is_finite() && m.row(3) == glam::Vec4::W && m.inverse().is_finite(),
                "placement {i} is squashed flat or has an invalid transform"
            );
            ensure!(
                p.color.is_none_or(valid_color),
                "placement {i} has a colour that is negative, too large or not a number"
            );
        }
        for (i, m) in model.materials.iter().enumerate() {
            ensure!(
                m.textures().all(|t| t < model.textures.len()),
                "material {i} has no texture"
            );
        }
        for (i, mesh) in model.meshes.iter().enumerate() {
            if let TriangleMaterial::One(material) = mesh.material {
                ensure!(
                    material < model.materials.len(),
                    "{} uses a material number that doesn't exist",
                    describe(i, mesh)
                );
            }
        }

        // Each mesh needs one report entry per possible material.
        let sizes = model.meshes.iter().map(|m| match m.material {
            TriangleMaterial::One(_) => 1,
            TriangleMaterial::PerTriangle(_) => model.materials.len(),
        });
        let reports = shared.reports(sizes)?;
        let mut batches = Batches::new(shared);
        for (i, mesh) in model.meshes.iter().enumerate() {
            shared
                .inspect(batches.step()?, mesh, &reports, i)
                .with_context(|| describe(i, mesh))?;
        }
        let read = Readback::record(&shared.device, batches.step()?, &reports.buffer);
        let submission = batches.submit()?;
        Ok(Import {
            shared: self.0.clone(),
            model,
            scene: None,
            stage: Stage::Inspect(read, reports),
            submission,
        })
    }

    /// Uploads a CPU model and starts the same checks as [`Self::start`]. Supply one
    /// mesh per surface in scene order, with matching materials. A mismatch returns an
    /// error. The import preserves surface order and tags.
    pub fn upload(&self, model: &SourceModel) -> Result<Import> {
        let shared = &self.0;
        ensure!(
            model.meshes.len() == model.scene.surfaces.len(),
            "the model needs one mesh for each surface"
        );
        let filled = |bytes: &[u8]| -> Result<Region> {
            let buffer = shared.output(bytes.len() as u64)?;
            shared.queue.write_buffer(&buffer, 0, bytes);
            Ok(buffer.into())
        };
        let meshes = model
            .meshes
            .iter()
            .zip(&model.scene.surfaces)
            .map(|(mesh, surface)| {
                ensure!(
                    mesh.material == surface.material,
                    "a mesh and its surface use different materials"
                );
                ensure!(
                    [0, mesh.vertices.len()].contains(&mesh.colors.len()),
                    "a mesh needs one colour for each vertex, or none"
                );
                let colors = (!mesh.colors.is_empty())
                    .then(|| filled(bytemuck::cast_slice(&mesh.colors)))
                    .transpose()?;
                Ok(GeneratedMesh {
                    name: surface.name.clone(),
                    vertices: filled(bytemuck::cast_slice(&mesh.vertices))?,
                    colors,
                    vertex_count: mesh.vertices.len().try_into()?,
                    indices: Some(filled(bytemuck::cast_slice(&mesh.faces))?),
                    triangles: TriangleCount::Known(mesh.faces.len().try_into()?),
                    material: TriangleMaterial::One(mesh.material),
                })
            })
            .collect::<Result<_>>()?;
        let placements = model.scene.placements.iter();
        let mut import = self.start(GeneratedModel {
            materials: model.scene.materials.clone(),
            textures: shared.shrink.upload(shared, &model.images)?,
            meshes,
            placements: placements
                .map(|p| GeneratedPlacement {
                    mesh: p.surface,
                    transform: p.transform,
                    color: p.color,
                    name: p.node_name.clone(),
                    tag: p.node_tag.clone(),
                })
                .collect(),
        })?;
        import.scene = Some(model.scene.clone());
        Ok(import)
    }
}

fn describe(index: usize, mesh: &GeneratedMesh) -> String {
    lodlets::model::label("mesh", index, mesh.name.as_deref())
}

/// An import in progress. Drop it to abandon the result.
pub struct Import {
    shared: Arc<Shared>,
    model: GeneratedModel,
    /// Original scene for CPU uploads, including tags absent from the GPU buffers.
    scene: Option<ModelScene>,
    stage: Stage,
    /// GPU submission to wait for before reading this stage's report.
    submission: w::SubmissionIndex,
}

enum Stage {
    /// Check triangles and measure counts and bounds for each material.
    Inspect(Readback, Reports),
    /// Find vertices that can share an index.
    Join(Readback, Reports, Vec<Piece>),
    Done,
}

/// One mesh's triangles for a single material, before merging duplicate vertices.
struct Piece {
    mesh: usize,
    /// Settings for shaders that work on triangle corners.
    params: Params,
    /// Triangle numbers sorted by material, when the mesh has several.
    order: Option<w::Buffer>,
    surface: Surface,
    joined: Joined,
}

/// Buffers that map each triangle corner to its joined vertex.
struct Joined {
    /// The first corner with the same vertex, for each corner.
    firsts: w::Buffer,
    /// Flags for first occurrences and counts of earlier first occurrences.
    kept: w::Buffer,
    blocks: w::Buffer,
}

impl Import {
    /// Polls without waiting. Returns `None` while work remains and `Some` once on
    /// success. Invalid geometry, GPU failures and polling after completion return errors.
    pub fn advance(&mut self) -> Result<Option<GpuSource>> {
        self.shared.device.poll(w::PollType::Poll)?;
        let words = match &mut self.stage {
            Stage::Inspect(read, _) | Stage::Join(read, ..) => read.take::<u32>()?,
            Stage::Done => bail!("this import has already finished"),
        };
        let Some(words) = words else {
            return Ok(None);
        };
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Inspect(_, reports) => {
                (self.stage, self.submission) = self.join(&reports.split(&words))?;
                Ok(None)
            }
            Stage::Join(_, reports, pieces) => self.emit(pieces, &reports.split(&words)).map(Some),
            Stage::Done => unreachable!(),
        }
    }

    /// Waits for the model or an import error. Use a background thread to avoid
    /// blocking drawing while the GPU works.
    pub fn finish(mut self) -> Result<GpuSource> {
        loop {
            if let Some(source) = self.advance()? {
                return Ok(source);
            }
            wait_for(&self.shared.device, &self.submission)?;
        }
    }

    /// Divides each mesh by material and starts joining equal vertices.
    fn join(&self, reports: &[&[u32]]) -> Result<(Stage, w::SubmissionIndex)> {
        let shared = &self.shared;
        let mut batches = Batches::new(shared);
        let mut pieces: Vec<Piece> = vec![];
        for (id, (mesh, report)) in self.model.meshes.iter().zip(reports).enumerate() {
            let label = || describe(id, mesh);
            check(report).with_context(label)?;
            let live = report[1];
            let materials: Vec<_> = report[HEADER..]
                .as_chunks::<STRIDE>()
                .0
                .iter()
                .enumerate()
                .filter(|(_, m)| m[0] > 0)
                .collect();
            let mut params = shared.params(mesh, materials.len())?;

            // Bring triangles with the same material together, keeping their order.
            let order = if materials.len() > 1 {
                let keys = shared.output(u64::from(live) * 4).with_context(label)?;
                let order = shared.output(u64::from(live) * 4).with_context(label)?;
                let step = Params {
                    count: live,
                    ..params
                };
                let [_, _, _, materials, ..] = shared.inputs(mesh)?;
                let encoder = batches.step()?;
                shared.run(
                    encoder,
                    &shared.import().pipelines.keys,
                    step,
                    live,
                    &[(3, materials), (6, keys.as_entire_binding())],
                );
                let sort = shared.runtime.sort_indices(&keys, &order, live);
                sort.with_context(label)?.encode(encoder);
                params.flags |= SORTED;
                Some(order)
            } else {
                None
            };

            let mut first = 0;
            for (place, summary) in materials {
                let count = summary[0];
                // For One, report slot zero refers to the mesh's chosen material.
                let material = match mesh.material {
                    TriangleMaterial::One(material) => material,
                    TriangleMaterial::PerTriangle(_) => place,
                };
                let settings = &self.model.materials[material];
                let corners = count.checked_mul(3).with_context(label)?;
                let mut params = Params {
                    first,
                    count: corners,
                    places: corners.checked_mul(2).with_context(label)?,
                    ..params
                };
                if settings.has_uvs() {
                    params.flags |= KEEP_UV;
                }
                if settings.has_tangents() {
                    params.flags |= KEEP_TANGENT;
                }

                let corner = |at: usize| {
                    Vec3::from_array(std::array::from_fn(|k| unordered(summary[at + k])))
                };
                pieces.push(Piece {
                    mesh: id,
                    params,
                    order: order.clone(),
                    surface: Surface {
                        name: mesh.name.clone(),
                        tag: None,
                        mesh_tag: None,
                        material,
                        vertex_colors: mesh.colors.is_some(),
                        triangles: count,
                        bounds: (corner(1), corner(4)),
                    },
                    joined: shared.joined(corners).with_context(label)?,
                });
                first += count;
            }
        }
        ensure!(!pieces.is_empty(), "the model has no triangles");

        // Count distinct vertices separately for each material in each mesh.
        let reports = shared.reports(pieces.iter().map(|_| 0))?;
        for (i, piece) in pieces.iter().enumerate() {
            let mesh = &self.model.meshes[piece.mesh];
            shared
                .join(batches.step()?, mesh, piece, reports.binding(i))
                .with_context(|| describe(piece.mesh, mesh))?;
        }
        let read = Readback::record(&shared.device, batches.step()?, &reports.buffer);
        let submission = batches.submit()?;
        Ok((Stage::Join(read, reports, pieces), submission))
    }

    /// Uses the reported vertex counts to allocate and fill each surface's buffers.
    fn emit(&self, pieces: Vec<Piece>, reports: &[&[u32]]) -> Result<GpuSource> {
        let shared = &self.shared;
        let mut batches = Batches::new(shared);
        let mut surfaces = vec![];
        let mut found = vec![];
        let mut ranges = vec![0..0; self.model.meshes.len()];
        for (piece, report) in pieces.into_iter().zip(reports) {
            let mesh = &self.model.meshes[piece.mesh];
            let label = || describe(piece.mesh, mesh);
            check(report).with_context(label)?;
            let vertex_count = report[1];
            let count = piece.surface.triangles;
            let vertices = shared.output(u64::from(vertex_count) * size_of::<Vertex>() as u64);
            let vertices = vertices.with_context(label)?;
            let indices = shared.output(u64::from(count) * 12).with_context(label)?;

            let joined = piece.joined.entries();
            let mut entries = joined.to_vec();
            entries.push((6, indices.as_entire_binding()));
            let pipelines = &shared.import().pipelines;
            let params = Params {
                count,
                ..piece.params
            };
            let encoder = batches.step()?;
            shared.run(encoder, &pipelines.emit_indices, params, count, &entries);
            let mut entries = shared.corners(mesh, piece.order.as_ref())?;
            entries.extend(joined.clone());
            entries.push((11, vertices.as_entire_binding()));
            shared.run(
                encoder,
                &pipelines.emit_vertices,
                piece.params,
                piece.params.count,
                &entries,
            );

            // Write colours in a separate pass to stay within the shader's buffer limit.
            let colors = if piece.surface.vertex_colors {
                let output = shared.output(u64::from(vertex_count) * 12);
                let output = output.with_context(label)?;
                let [_, _, indices, _, _, colors] = shared.inputs(mesh)?;
                let order = piece.order.as_ref().unwrap_or(&shared.empty);
                let mut entries = joined.to_vec();
                entries.extend([
                    (2, indices),
                    (6, output.as_entire_binding()),
                    (7, order.as_entire_binding()),
                    (13, colors),
                ]);
                let count = piece.params.count;
                shared.run(
                    encoder,
                    &pipelines.emit_colors,
                    piece.params,
                    count,
                    &entries,
                );
                Some(output)
            } else {
                None
            };

            // Keep each mesh's surfaces contiguous so a placement can refer to one range.
            let range: &mut Range<usize> = &mut ranges[piece.mesh];
            if range.start == range.end {
                range.start = found.len();
            }
            range.end = found.len() + 1;
            found.push(piece.surface);
            surfaces.push(GpuSurface {
                vertices,
                colors,
                vertex_count,
                indices,
            });
        }
        batches.submit()?;

        // CPU uploads have one surface per mesh. Preserve their tags and use the
        // counts and bounds measured from the uploaded triangles.
        let scene = match &self.scene {
            Some(scene) => {
                ensure!(
                    found.len() == scene.surfaces.len(),
                    "a mesh has no triangles"
                );
                let mut scene = scene.clone();
                for (surface, measured) in scene.surfaces.iter_mut().zip(found) {
                    surface.vertex_colors = measured.vertex_colors;
                    surface.triangles = measured.triangles;
                    surface.bounds = measured.bounds;
                }
                scene
            }
            None => ModelScene {
                materials: self.model.materials.clone(),
                placements: self
                    .model
                    .placements
                    .iter()
                    .enumerate()
                    .flat_map(|(node, p)| {
                        ranges[p.mesh].clone().map(move |surface| Placement {
                            surface,
                            transform: p.transform,
                            color: p.color,
                            node,
                            node_name: p.name.clone(),
                            node_tag: p.tag.clone(),
                        })
                    })
                    .collect(),
                surfaces: found,
            },
        };
        ensure!(
            !scene.placements.is_empty(),
            "the meshes that the model places have no triangles"
        );
        Ok(GpuSource {
            scene,
            surfaces,
            textures: self.model.textures.clone(),
        })
    }
}

impl Joined {
    fn entries(&self) -> [Entry<'_>; 3] {
        [
            (9, self.firsts.as_entire_binding()),
            (10, self.kept.as_entire_binding()),
            (12, self.blocks.as_entire_binding()),
        ]
    }
}

/// Shader reports packed into one buffer for a single readback.
struct Reports {
    buffer: w::Buffer,
    /// Byte range of each report, excluding alignment padding.
    places: Vec<Range<u64>>,
}

impl Reports {
    fn binding(&self, report: usize) -> w::BindingResource<'_> {
        let place = &self.places[report];
        w::BindingResource::Buffer(w::BufferBinding {
            buffer: &self.buffer,
            offset: place.start,
            size: w::BufferSize::new(place.end - place.start),
        })
    }

    /// Returns each report as a slice of the complete readback, skipping padding.
    fn split<'a>(&self, words: &'a [u32]) -> Vec<&'a [u32]> {
        self.places
            .iter()
            .map(|p| &words[p.start as usize / 4..p.end as usize / 4])
            .collect()
    }
}

/// Combines all reported errors and includes the first affected triangle when known.
fn check(report: &[u32]) -> Result<()> {
    let problems: Vec<_> = PROBLEMS
        .iter()
        .enumerate()
        .filter(|(bit, _)| report[0] >> bit & 1 != 0)
        .map(|(_, text)| *text)
        .collect();
    if problems.is_empty() {
        return Ok(());
    }
    match report[2] {
        u32::MAX => bail!("{}", problems.join(" and ")),
        triangle => bail!("{} (first at triangle {triangle})", problems.join(" and ")),
    }
}

/// Recovers a float from the shader's sortable form.
fn unordered(bits: u32) -> f32 {
    f32::from_bits(if bits >> 31 != 0 {
        bits ^ (1 << 31)
    } else {
        !bits
    })
}

fn storage(device: &w::Device, size: u64) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("LODlets model"),
        size: size.max(4),
        usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
        mapped_at_creation: false,
    })
}

type Entry<'a> = (u32, w::BindingResource<'a>);

/// Records commands for any number of meshes or textures, and submits them in several batches.
///
/// On Metal, wgpu refuses a submission with more than about 4,000 compute or render passes.
struct Batches<'a> {
    shared: &'a Shared,
    encoder: w::CommandEncoder,
    /// Steps in this batch.
    steps: u32,
}

impl<'a> Batches<'a> {
    /// Leaves room for more than 100 passes in every step.
    const STEPS: u32 = 32;

    fn new(shared: &'a Shared) -> Self {
        Self {
            shared,
            encoder: shared.device.create_command_encoder(&Default::default()),
            steps: 0,
        }
    }

    /// Returns the encoder for one more mesh or texture. Call this again for the next one.
    fn step(&mut self) -> Result<&mut w::CommandEncoder> {
        if self.steps == Self::STEPS {
            let next = Self::new(self.shared);
            std::mem::replace(self, next).submit()?;
        }
        self.steps += 1;
        Ok(&mut self.encoder)
    }

    /// Submits the last batch.
    fn submit(self) -> Result<w::SubmissionIndex> {
        self.shared.submit(self.encoder)
    }
}

impl Shared {
    fn submit(&self, encoder: w::CommandEncoder) -> Result<w::SubmissionIndex> {
        let submission = self.queue.submit([encoder.finish()]);
        submission.context("the GPU rejected the import commands")
    }

    /// Creates a storage buffer after checking that the device allows its size.
    fn output(&self, size: u64) -> Result<w::Buffer> {
        let limits = self.device.limits();
        let most = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        ensure!(
            size <= most,
            "a mesh needs a {size}-byte buffer, but this device allows {most}"
        );
        Ok(storage(&self.device, size))
    }

    /// Pass one material count per report. Each material gets a triangle count and bounds.
    fn reports(&self, sizes: impl Iterator<Item = usize>) -> Result<Reports> {
        let align = self.device.limits().min_storage_buffer_offset_alignment as usize / 4;
        // Include alignment padding when checking the device's buffer size limit.
        let mut end = 0;
        let places: Vec<_> = sizes
            .map(|materials| {
                let start = usize::next_multiple_of(end, align);
                end = start + HEADER + STRIDE * materials;
                4 * start as u64..4 * end as u64
            })
            .collect();
        let buffer = self.output(4 * end as u64)?;

        let mut words = vec![0u32; end.max(1)];
        for place in &places {
            let report = &mut words[place.start as usize / 4..place.end as usize / 4];
            report[2] = u32::MAX;
            for material in report[HEADER..].chunks_mut(STRIDE) {
                material[1..4].fill(u32::MAX);
            }
        }
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(&words));
        Ok(Reports { buffer, places })
    }

    /// Creates the buffers for joining vertices, given the number of triangle corners.
    fn joined(&self, corners: u32) -> Result<Joined> {
        Ok(Joined {
            firsts: self.output(u64::from(corners) * 4)?,
            kept: self.output(u64::from(corners.div_ceil(32)) * 8)?,
            blocks: self.output(u64::from(corners.div_ceil(BLOCK)) * 4)?,
        })
    }

    /// Records commands to merge matching vertices within one piece.
    fn join(
        &self,
        encoder: &mut w::CommandEncoder,
        mesh: &GeneratedMesh,
        piece: &Piece,
        report: w::BindingResource,
    ) -> Result<()> {
        let params = piece.params;
        let corners = params.count;
        let table = self.output(u64::from(params.places) * 4)?;
        let [firsts, kept, blocks] = piece.joined.entries();
        let mut inputs = self.corners(mesh, piece.order.as_ref())?;
        let [.., colors] = self.inputs(mesh)?;
        inputs.push((13, colors));
        let table = (8, table.as_entire_binding());

        // Give each different vertex a place in the table, then look every corner up.
        let mut entries = inputs.clone();
        entries.extend([(5, report.clone()), table.clone()]);
        self.run(
            encoder,
            &self.import().pipelines.claim,
            params,
            corners,
            &entries,
        );
        let mut entries = inputs;
        entries.extend([table, firsts.clone()]);
        self.run(
            encoder,
            &self.import().pipelines.find,
            params,
            corners,
            &entries,
        );

        // Number first occurrences. Dispatch whole blocks so all threads participate.
        let words = corners.div_ceil(BLOCK) * (BLOCK / 32);
        let entries = [firsts, kept, blocks.clone()];
        self.run(
            encoder,
            &self.import().pipelines.keep,
            params,
            words,
            &entries,
        );
        let params = Params {
            count: corners.div_ceil(BLOCK),
            ..params
        };
        let entries = [(5, report), blocks];
        self.run(
            encoder,
            &self.import().pipelines.number,
            params,
            1,
            &entries,
        );
        Ok(())
    }

    /// Describes a mesh to the shaders. `materials` is how many its report has room for.
    fn params(&self, mesh: &GeneratedMesh, materials: usize) -> Result<Params> {
        let (capacity, unit) = match &mesh.triangles {
            TriangleCount::Known(count) => (*count, 0),
            TriangleCount::OnGpu {
                corners, capacity, ..
            } => (*capacity, if *corners { 3 } else { 1 }),
        };
        // A shared material uses slot zero in this mesh's report.
        let per_triangle = match mesh.material {
            TriangleMaterial::One(_) => 0,
            TriangleMaterial::PerTriangle(_) => PER_TRIANGLE,
        };
        let indexed = if mesh.indices.is_some() { INDEXED } else { 0 };
        let colored = if mesh.colors.is_some() { COLORED } else { 0 };
        let corners = capacity.checked_mul(3);
        let corners = corners.context("has room for too many triangles")?;
        ensure!(
            mesh.indices.is_some() || corners <= mesh.vertex_count,
            "has room for {capacity} triangles, but only {} vertices",
            mesh.vertex_count
        );
        Ok(Params {
            vertices: mesh.vertex_count,
            capacity,
            unit,
            materials: materials.try_into()?,
            flags: indexed | per_triangle | colored,
            ..Params::default()
        })
    }

    /// Checks buffer sizes, alignment and usage. Slot 0 is a placeholder so array indices
    /// match shader bindings 1 to 4. Entry 5 supplies vertex colours at binding 13.
    fn inputs<'a>(&'a self, mesh: &'a GeneratedMesh) -> Result<[w::BindingResource<'a>; 6]> {
        let align = u64::from(self.device.limits().min_storage_buffer_offset_alignment);
        let bind = |region: Option<&'a Region>, bytes: u64| {
            let Some(Region { buffer, offset }) = region else {
                return Ok(self.empty.as_entire_binding());
            };
            ensure!(
                offset.is_multiple_of(align),
                "a buffer region must start at a multiple of {align} bytes"
            );
            ensure!(
                buffer.usage().contains(U::STORAGE),
                "a buffer is missing STORAGE usage"
            );
            ensure!(
                bytes > 0
                    && offset
                        .checked_add(bytes)
                        .is_some_and(|end| end <= buffer.size()),
                "a buffer is empty or smaller than the mesh says"
            );
            let most = self.device.limits().max_storage_buffer_binding_size;
            ensure!(
                bytes <= most,
                "a shader needs {bytes} bytes of a buffer, but this device allows {most}"
            );
            Ok(w::BindingResource::Buffer(w::BufferBinding {
                buffer,
                offset: *offset,
                size: w::BufferSize::new(bytes),
            }))
        };
        let (capacity, count) = match &mesh.triangles {
            TriangleCount::Known(count) => (*count, None),
            TriangleCount::OnGpu {
                count, capacity, ..
            } => (*capacity, Some(count)),
        };
        let materials = match &mesh.material {
            TriangleMaterial::One(_) => None,
            TriangleMaterial::PerTriangle(region) => Some(region),
        };
        let capacity = u64::from(capacity);
        let vertices = u64::from(mesh.vertex_count) * size_of::<Vertex>() as u64;
        Ok([
            self.empty.as_entire_binding(),
            bind(Some(&mesh.vertices), vertices)?,
            bind(mesh.indices.as_ref(), capacity * 12)?,
            bind(materials, capacity * 4)?,
            bind(count, 4)?,
            bind(mesh.colors.as_ref(), u64::from(mesh.vertex_count) * 12)?,
        ])
    }

    /// Binds vertices, optional indices and the triangle order for reading corners.
    fn corners<'a>(
        &'a self,
        mesh: &'a GeneratedMesh,
        order: Option<&'a w::Buffer>,
    ) -> Result<Vec<Entry<'a>>> {
        let [_, vertices, indices, ..] = self.inputs(mesh)?;
        let order = order.unwrap_or(&self.empty).as_entire_binding();
        Ok(vec![(1, vertices), (2, indices), (7, order)])
    }

    fn inspect(
        &self,
        encoder: &mut w::CommandEncoder,
        mesh: &GeneratedMesh,
        reports: &Reports,
        index: usize,
    ) -> Result<()> {
        let place = &reports.places[index];
        let words = (place.end - place.start) as usize / 4;
        let params = self.params(mesh, (words - HEADER) / STRIDE)?;
        ensure!(params.capacity > 0, "has no room for triangles");
        let [_, vertices, indices, ids, count, colors] = self.inputs(mesh)?;
        let entries = [
            (1, vertices),
            (2, indices),
            (3, ids),
            (4, count),
            (5, reports.binding(index)),
            (13, colors),
        ];
        self.run(
            encoder,
            &self.import().pipelines.inspect,
            params,
            params.capacity,
            &entries,
        );
        Ok(())
    }

    /// Records a shader dispatch for `items`, using extra rows when one would be too wide.
    fn run(
        &self,
        encoder: &mut w::CommandEncoder,
        pipeline: &w::ComputePipeline,
        mut params: Params,
        items: u32,
        entries: &[Entry],
    ) {
        params.width = self.width(items);
        self.dispatch(encoder, pipeline, &params, items, entries);
    }

    /// Threads per row, rounded up to whole workgroups within the device limit.
    fn width(&self, items: u32) -> u32 {
        let most = self.device.limits().max_compute_workgroups_per_dimension;
        items.div_ceil(64).min(most) * 64
    }

    /// Dispatches rows of threads. Parameters at binding 0 must include the row width
    /// returned by [`Shared::width`] for this item count.
    fn dispatch(
        &self,
        encoder: &mut w::CommandEncoder,
        pipeline: &w::ComputePipeline,
        params: &impl Pod,
        items: u32,
        entries: &[Entry],
    ) {
        let groups = items.div_ceil(64);
        let across = self.width(items) / 64;
        let params = self
            .device
            .create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("LODlets import"),
                contents: bytemuck::bytes_of(params),
                usage: U::UNIFORM,
            });
        let entries: Vec<_> = std::iter::once((0, params.as_entire_binding()))
            .chain(entries.iter().cloned())
            .map(|(binding, resource)| w::BindGroupEntry { binding, resource })
            .collect();
        let group = self.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("LODlets import"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(across, groups.div_ceil(across.max(1)), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Bevy resources must be safe to move and share across threads.
    const _: fn() = || {
        fn shared<T: Send + Sync>() {}
        shared::<Import>();
    };

    #[test]
    fn sortable_numbers_keep_their_order_and_value() {
        // Must match `ordered` in the shader.
        let ordered = |v: f32| {
            let bits = v.to_bits();
            if bits >> 31 != 0 {
                !bits
            } else {
                bits ^ (1 << 31)
            }
        };
        let values = [-1e30, -2., -1e-40, 0., 1e-40, 0.5, 7.];
        for pair in values.windows(2) {
            assert!(ordered(pair[0]) < ordered(pair[1]));
        }
        assert_eq!(values.map(|v| unordered(ordered(v))), values);
    }

    #[test]
    fn reports_explain_every_problem() {
        assert!(check(&[0, 5, u32::MAX]).is_ok());
        let error = check(&[8 | 16, 5, 3]).unwrap_err().to_string();
        assert!(error.contains("vertex that doesn't exist") && error.contains("finite"));
        assert!(error.contains("triangle 3"), "{error}");
        let error = check(&[2, 5, u32::MAX]).unwrap_err().to_string();
        assert!(!error.contains("first at"), "{error}");
    }
}

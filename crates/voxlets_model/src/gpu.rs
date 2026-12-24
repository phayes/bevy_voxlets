//! Models whose triangles and textures live on the GPU.
use crate::{Material, Model, Placement, Scene, Surface};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use pecania::workgroup::gpu::Runtime;
use std::{ops::Range, sync::Arc};
use voxlets_bake::{Readback, Vertex, wait_for};
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

mod bake;
mod combined;
mod file;
mod meshlets;
mod textures;

pub use combined::{GpuLod, GpuModel, GpuTables, ModelBaker, ModelUpload};
pub use file::ModelFile;
pub use meshlets::{MeshletLimits, MeshletTables};

/// Part of a buffer, from `offset` to the end. The offset must be a multiple of the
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
    /// Only the GPU knows the number.
    OnGpu {
        /// One `u32`, which may be the vertex or index count of an indirect draw.
        count: Region,
        /// Whether that number counts triangle corners instead of whole triangles.
        corners: bool,
        /// The most triangles the mesh's buffers can hold.
        capacity: u32,
    },
}

/// Which material each triangle uses.
#[derive(Clone, Debug)]
pub enum TriangleMaterial {
    /// Every triangle uses this position in [`GeneratedModel::materials`].
    One(usize),
    /// One `u32` per triangle, each a position in [`GeneratedModel::materials`].
    PerTriangle(Region),
}

/// A mesh in GPU buffers, such as one written by a compute shader.
#[derive(Clone, Debug)]
pub struct GeneratedMesh {
    pub name: Option<String>,
    /// Vertices in the layout of [`Vertex`], 48 bytes each: position, texture position,
    /// normal, then tangent. A triangle whose three normals are zero looks flat.
    pub vertices: Region,
    /// How many vertices the buffer holds. Some may be unused.
    pub vertex_count: u32,
    /// Three `u32` vertex numbers per triangle. Without these, every three vertices in
    /// order form a triangle.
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
    pub name: Option<String>,
    /// Overrides the tags on materials.
    pub tag: Option<String>,
}

/// A model made on the GPU. Give each material a `tag` to choose its settings.
///
/// Don't change the buffers until the import finishes.
#[derive(Clone, Debug, Default)]
pub struct GeneratedModel {
    pub materials: Vec<Material>,
    /// The textures that materials refer to. Each must be a single-sampled 2D texture with
    /// one layer, a filterable float format and `TEXTURE_BINDING` usage. Each view must be
    /// an ordinary 2D view of the whole texture with `TEXTURE_BINDING` usage, and views of
    /// colour textures need an sRGB format. Views aren't checked. Textures larger than
    /// [`VoxletSettings::max_texture`](crate::VoxletSettings::max_texture) also need
    /// smaller copies (mip levels) for baking.
    pub textures: Vec<w::TextureView>,
    pub meshes: Vec<GeneratedMesh>,
    pub placements: Vec<GeneratedPlacement>,
}

/// Checked triangles for one surface. Vertices that match exactly are shared.
#[derive(Clone, Debug)]
pub struct GpuSurface {
    /// Tightly packed [`Vertex`] values.
    pub vertices: w::Buffer,
    pub vertex_count: u32,
    /// Three `u32` vertex numbers per triangle.
    pub indices: w::Buffer,
}

/// A model on the GPU that has passed every check and is ready to bake.
#[derive(Clone, Debug)]
pub struct GpuSource {
    pub scene: Scene,
    /// Triangles for each surface, in the same order as [`Scene::surfaces`].
    pub surfaces: Vec<GpuSurface>,
    /// The textures that materials refer to, with smaller copies for distant views when
    /// they came from a file.
    pub textures: Vec<w::TextureView>,
}

const INDEXED: u32 = 1;
const PER_TRIANGLE: u32 = 2;
const SORTED: u32 = 4;
const KEEP_UV: u32 = 8;
const KEEP_TANGENT: u32 = 16;

/// Words before the materials in the shader's report, and words for each material.
const HEADER: usize = 3;
const STRIDE: usize = 7;

/// What each flag in the shader's report means.
const PROBLEMS: [&str; 6] = [
    "has more triangles than its buffers can hold",
    "ends partway through a triangle",
    "uses a material number that doesn't exist",
    "refers to a vertex that doesn't exist",
    "has a vertex value that isn't a finite number",
    "has too many vertices that are hard to tell apart",
];

/// Matches `Params` in `gather.wesl`.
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

/// Triangle corners in each block that the shader counts together.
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
    texels: w::ComputePipeline,
}

struct Shared {
    device: w::Device,
    queue: w::Queue,
    runtime: Runtime,
    pipelines: Pipelines,
    lod: meshlets::Pipelines,
    unpacked: w::ComputePipeline,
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
    /// Returns an error if the device was created with limits below wgpu's defaults for
    /// storage buffers per shader, threads per workgroup or workgroups per dispatch.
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
        let load = |shader: &'static str| {
            device.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("Voxlets import"),
                source: w::ShaderSource::Wgsl(shader.into()),
            })
        };
        let compile = |module, entry| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("Voxlets import"),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let [gather, split] = [voxlets_shaders::GATHER, voxlets_shaders::SPLIT].map(load);
        let pipeline = |entry| compile(&gather, entry);
        let blank = device.create_texture(&w::TextureDescriptor {
            label: Some("Voxlets import"),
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
            pipelines: Pipelines {
                inspect: pipeline("inspect"),
                keys: pipeline("keys"),
                claim: pipeline("claim"),
                find: pipeline("find"),
                keep: pipeline("keep"),
                number: pipeline("number"),
                emit_indices: pipeline("emit_indices"),
                emit_vertices: pipeline("emit_vertices"),
                texels: compile(&load(voxlets_shaders::TEXELS), "main"),
            },
            lod: meshlets::Pipelines::new(|entry| compile(&split, entry)),
            unpacked: compile(&load(voxlets_shaders::UNPACKED), "main"),
            shrink: textures::Shrink::new(device),
            empty: storage(device, 16),
            blank: blank.create_view(&Default::default()),
            runtime: Runtime::new(device),
            device: device.clone(),
            queue: queue.clone(),
        })))
    }

    /// Starts checking a generated model. Call [`Import::advance`] each frame to
    /// continue, or [`Import::finish`] to wait for the result.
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
        }
        for (i, m) in model.materials.iter().enumerate() {
            let textures = [m.color_texture, m.normal_texture];
            ensure!(
                textures.iter().flatten().all(|&t| t < model.textures.len()),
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

        // Check every mesh in one submission, each with its own report.
        let sizes = model.meshes.iter().map(|m| match m.material {
            TriangleMaterial::One(_) => 1,
            TriangleMaterial::PerTriangle(_) => model.materials.len(),
        });
        let reports = shared.reports(sizes)?;
        let mut encoder = shared.device.create_command_encoder(&Default::default());
        for (i, mesh) in model.meshes.iter().enumerate() {
            shared
                .inspect(&mut encoder, mesh, &reports, i)
                .with_context(|| describe(i, mesh))?;
        }
        let read = Readback::record(&shared.device, &mut encoder, &reports.buffer);
        let submission = shared.submit(encoder)?;
        Ok(Import {
            shared: self.0.clone(),
            model,
            scene: None,
            stage: Stage::Inspect(read, reports),
            submission,
        })
    }

    /// Uploads a model read from a file, then checks it in the same way as a generated
    /// one. Surfaces keep their order, so [`ModelPlan`](crate::ModelPlan) gives the same
    /// parts for both.
    pub fn upload(&self, model: &Model) -> Result<Import> {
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
                Ok(GeneratedMesh {
                    name: surface.name.clone(),
                    vertices: filled(bytemuck::cast_slice(&mesh.vertices))?,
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
    crate::import::label("mesh", index, mesh.name.as_deref())
}

/// A model on its way through the checks. Dropping it cancels the import.
pub struct Import {
    shared: Arc<Shared>,
    model: GeneratedModel,
    /// Replaces the generated description when the model came from a file.
    scene: Option<Scene>,
    stage: Stage,
    /// The commands for this stage.
    submission: w::SubmissionIndex,
}

enum Stage {
    /// Checking every triangle and measuring each material's share.
    Inspect(Readback, Reports),
    /// Finding equal vertices.
    Join(Readback, Reports, Vec<Piece>),
    Done,
}

/// Triangles from one mesh that share a material, while their vertices are joined.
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
    /// Which corners come first, and how many do before each block of them.
    kept: w::Buffer,
    blocks: w::Buffer,
}

impl Import {
    /// Continues the import without waiting for the GPU. Returns `None` until it
    /// finishes, then the result once.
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

    /// Waits for the import to finish. Call this on a background thread if an app is drawing.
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
        let device = &shared.device;
        let mut encoder = device.create_command_encoder(&Default::default());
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
                let [_, _, _, materials, _] = shared.inputs(mesh)?;
                shared.run(
                    &mut encoder,
                    &shared.pipelines.keys,
                    step,
                    live,
                    &[(3, materials), (6, keys.as_entire_binding())],
                );
                let sort = shared.runtime.sort_indices(&keys, &order, live);
                sort.with_context(label)?.encode(&mut encoder);
                params.flags |= SORTED;
                Some(order)
            } else {
                None
            };

            let mut first = 0;
            for (place, summary) in materials {
                let count = summary[0];
                // A mesh with one material reports on that one alone.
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
                if settings.textured() {
                    params.flags |= KEEP_UV;
                }
                if settings.normal_texture.is_some() {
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
                        triangles: count,
                        bounds: (corner(1), corner(4)),
                    },
                    joined: shared.joined(corners).with_context(label)?,
                });
                first += count;
            }
        }
        ensure!(!pieces.is_empty(), "the model has no triangles");

        // Join equal vertices in each piece, and count what's left.
        let reports = shared.reports(pieces.iter().map(|_| 0))?;
        for (i, piece) in pieces.iter().enumerate() {
            let mesh = &self.model.meshes[piece.mesh];
            shared
                .join(&mut encoder, mesh, piece, reports.binding(i))
                .with_context(|| describe(piece.mesh, mesh))?;
        }
        let read = Readback::record(device, &mut encoder, &reports.buffer);
        let submission = shared.submit(encoder)?;
        Ok((Stage::Join(read, reports, pieces), submission))
    }

    /// Writes the final buffers, now that their sizes are known.
    fn emit(&self, pieces: Vec<Piece>, reports: &[&[u32]]) -> Result<GpuSource> {
        let shared = &self.shared;
        let device = &shared.device;
        let mut encoder = device.create_command_encoder(&Default::default());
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
            let pipelines = &shared.pipelines;
            let params = Params {
                count,
                ..piece.params
            };
            shared.run(
                &mut encoder,
                &pipelines.emit_indices,
                params,
                count,
                &entries,
            );
            let mut entries = shared.corners(mesh, piece.order.as_ref())?;
            entries.extend(joined);
            entries.push((11, vertices.as_entire_binding()));
            shared.run(
                &mut encoder,
                &pipelines.emit_vertices,
                piece.params,
                piece.params.count,
                &entries,
            );

            // Surfaces of one mesh follow each other.
            let range: &mut Range<usize> = &mut ranges[piece.mesh];
            if range.start == range.end {
                range.start = found.len();
            }
            range.end = found.len() + 1;
            found.push(piece.surface);
            surfaces.push(GpuSurface {
                vertices,
                vertex_count,
                indices,
            });
        }
        shared.submit(encoder)?;

        // A file already describes its scene. Every mesh there has one material. Measure
        // its surfaces again, in case the triangles have changed since they were read.
        let scene = match &self.scene {
            Some(scene) => {
                ensure!(
                    found.len() == scene.surfaces.len(),
                    "a mesh has no triangles"
                );
                let mut scene = scene.clone();
                for (surface, measured) in scene.surfaces.iter_mut().zip(found) {
                    surface.triangles = measured.triangles;
                    surface.bounds = measured.bounds;
                }
                scene
            }
            None => Scene {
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

/// Reports from several shaders in one buffer, so they come back together.
struct Reports {
    buffer: w::Buffer,
    /// Where each report is, in bytes.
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

    /// Divides the words of the whole buffer into reports.
    fn split<'a>(&self, words: &'a [u32]) -> Vec<&'a [u32]> {
        self.places
            .iter()
            .map(|p| &words[p.start as usize / 4..p.end as usize / 4])
            .collect()
    }
}

/// Turns the problems in a report into an error.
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
        label: Some("Voxlets model"),
        size: size.max(4),
        usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
        mapped_at_creation: false,
    })
}

type Entry<'a> = (u32, w::BindingResource<'a>);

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

    /// Creates empty reports. Each has room for the count and bounds of as many materials
    /// as `sizes` says.
    fn reports(&self, sizes: impl Iterator<Item = usize>) -> Result<Reports> {
        let align = self.device.limits().min_storage_buffer_offset_alignment as usize / 4;
        // Work out the size first, so too many reports fail before using any memory.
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

    /// Records finding the vertices in a piece that match exactly.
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
        let inputs = self.corners(mesh, piece.order.as_ref())?;
        let table = (8, table.as_entire_binding());

        // Give each different vertex a place in the table, then look every corner up.
        let mut entries = inputs.clone();
        entries.extend([(5, report.clone()), table.clone()]);
        self.run(encoder, &self.pipelines.claim, params, corners, &entries);
        let mut entries = inputs;
        entries.extend([table, firsts.clone()]);
        self.run(encoder, &self.pipelines.find, params, corners, &entries);

        // Number the corners that came first. Whole blocks keep their threads together.
        let words = corners.div_ceil(BLOCK) * (BLOCK / 32);
        let entries = [firsts, kept, blocks.clone()];
        self.run(encoder, &self.pipelines.keep, params, words, &entries);
        let params = Params {
            count: corners.div_ceil(BLOCK),
            ..params
        };
        let entries = [(5, report), blocks];
        self.run(encoder, &self.pipelines.number, params, 1, &entries);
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
        // A mesh with one material always calls it material 0.
        let per_triangle = match mesh.material {
            TriangleMaterial::One(_) => 0,
            TriangleMaterial::PerTriangle(_) => PER_TRIANGLE,
        };
        let indexed = if mesh.indices.is_some() { INDEXED } else { 0 };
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
            flags: indexed | per_triangle,
            ..Params::default()
        })
    }

    /// Returns the mesh's buffers for bindings 1 to 4, after a placeholder for binding 0.
    fn inputs<'a>(&'a self, mesh: &'a GeneratedMesh) -> Result<[w::BindingResource<'a>; 5]> {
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
        ])
    }

    /// Returns the bindings that the shader needs to read a sorted corner.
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
        let [_, vertices, indices, ids, count] = self.inputs(mesh)?;
        let entries = [
            (1, vertices),
            (2, indices),
            (3, ids),
            (4, count),
            (5, reports.binding(index)),
        ];
        self.run(
            encoder,
            &self.pipelines.inspect,
            params,
            params.capacity,
            &entries,
        );
        Ok(())
    }

    /// Records one shader over `items` threads, spread across rows if there are many.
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

    /// Returns how many threads to put in each row to run `items` of them.
    fn width(&self, items: u32) -> u32 {
        let most = self.device.limits().max_compute_workgroups_per_dimension;
        items.div_ceil(64).min(most) * 64
    }

    /// Records one shader over `items` threads in rows of [`Shared::width`]. The parameters
    /// go in binding 0 and must include that width.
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
                label: Some("Voxlets import"),
                contents: bytemuck::bytes_of(params),
                usage: U::UNIFORM,
            });
        let entries: Vec<_> = std::iter::once((0, params.as_entire_binding()))
            .chain(entries.iter().cloned())
            .map(|(binding, resource)| w::BindGroupEntry { binding, resource })
            .collect();
        let group = self.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets import"),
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

    // Bevy keeps resources and components where any thread can reach them.
    const _: fn() = || {
        fn shared<T: Send + Sync>() {}
        shared::<Import>();
    };

    #[test]
    fn sortable_numbers_keep_their_order_and_value() {
        // The same mapping as `ordered` in the shader.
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

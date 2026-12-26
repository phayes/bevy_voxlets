//! Prepares triangles, textures and mesh placements for repeated bakes on the GPU.
use super::*;
use crate::voxels::bake::accel::{Bounds, Copied, Placed, Shape, Surface};
use std::{
    collections::VecDeque,
    sync::{Mutex, TryLockError},
};

/// Triangles in GPU buffers that all use one material.
#[derive(Clone, Debug)]
pub struct GpuMesh {
    /// Contiguous [`Vertex`] values with finite components. Requires `COPY_SRC` usage.
    pub vertices: w::Buffer,
    pub vertex_count: u32,
    /// Optional linear RGB multipliers in vertex order. Supply three consecutive `f32`
    /// values per vertex, each from 0 to [`MAX_COLOR`](crate::voxels::bake::MAX_COLOR). Values above
    /// 1 brighten the material. Only the final colour is capped at 1 per channel.
    /// The buffer requires `COPY_SRC` usage.
    pub colors: Option<w::Buffer>,
    /// Three zero-based `u32` indices per triangle. Each must be less than `vertex_count`.
    /// Requires `COPY_SRC` usage.
    pub indices: w::Buffer,
    /// Triangle count, at least one.
    pub triangles: u32,
    /// Zero-based index into [`GpuInput::materials`].
    pub material: usize,
    /// Minimum and maximum corners of a box enclosing the mesh before placement.
    /// The bake can miss triangles outside this box.
    pub bounds: (Vec3, Vec3),
}

/// Uses a texture in [`GpuInput::texels`] and the same surface settings as [`Material`].
#[derive(Clone, Copy, Debug)]
pub struct GpuMaterial {
    /// Offset in [`Texel`] values from the start of the buffer. Rows run from top to bottom.
    pub first_texel: u32,
    pub width: u32,
    pub height: u32,
    pub cutoff: f32,
    pub bilinear: bool,
    pub double_sided: bool,
    pub wrap: [Wrap; 2],
}

/// A model in GPU buffers.
///
/// Check the buffer contents before baking. The baker trusts them, so invalid values can
/// produce incorrect voxels. With hardware ray tracing, an out-of-range vertex index can
/// crash the GPU driver. The importer in `lodlets` can check triangles for you.
#[derive(Clone, Copy, Debug)]
pub struct GpuInput<'a> {
    pub meshes: &'a [GpuMesh],
    pub materials: &'a [GpuMaterial],
    /// All materials' [`Texel`] values. Requires `STORAGE` usage and a byte size divisible by four.
    pub texels: &'a w::Buffer,
    pub placements: &'a [Placement],
}

/// A reusable model for GPU baking. Clones share its buffers.
///
/// The first bake finishes preparing the model on the GPU. Until then, the model also holds
/// temporary buffers, which can take more memory than the model itself.
///
/// With hardware ray tracing, preparing millions of triangles can delay drawing by hundreds
/// of milliseconds. Splitting large meshes reduces these pauses except on Metal, where the
/// GPU prepares the whole model at once.
#[derive(Clone)]
pub struct GpuScene(pub(super) Arc<Scene>);

pub(super) struct Scene {
    /// Must match bake shader bindings 1 through 6 in order. These hold search trees,
    /// placements, vertices, triangles, materials and texels.
    pub buffers: [w::Buffer; 6],
    /// Lets the GPU trace rays in hardware.
    pub rays: Option<w::Tlas>,
    /// The first node in the tree of placements.
    pub root: u32,
    pub placements: u32,
    /// Offset of vertex colours in the triangle buffer, in 16-byte rows. Zero if absent.
    pub colors: u32,
    /// Whether any placement has a tint.
    pub tinted: bool,
    pub bounds: Bounds,
    /// Device that owns the scene buffers.
    pub device: w::Device,
    pending: Mutex<Pending>,
}

/// Records one submission of a scene's preparation.
pub(super) type Part = Box<dyn FnOnce(&Scene, &mut w::CommandEncoder) + Send>;

struct Pending {
    /// Submit these tree builds in order before any bake tasks.
    parts: VecDeque<Part>,
    /// A failed submission leaves the trees incomplete for every bake sharing this scene.
    failed: bool,
}

pub(super) enum Preparation {
    /// Every part has been submitted.
    Done,
    /// Another bake is submitting a part right now.
    Busy,
    Submitted(w::SubmissionIndex),
}

impl Scene {
    /// Tries to submit one preparation step. Only a submitted step calls `ended` when
    /// the GPU finishes. Retry later if another bake holds the lock.
    ///
    /// Returns an error if the GPU refused this part or an earlier one.
    pub fn prepare(
        &self,
        shared: &Shared,
        ended: impl FnOnce() + Send + 'static,
    ) -> Result<Preparation> {
        // Hold the lock through submission to preserve order. Never block on it because
        // submission can invoke a callback that advances another bake of this scene.
        let mut pending = match self.pending.try_lock() {
            Ok(pending) => pending,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return Ok(Preparation::Busy),
        };
        ensure!(!pending.failed, "preparing this model failed earlier");
        let Some(part) = pending.parts.pop_front() else {
            return Ok(Preparation::Done);
        };

        // Until the GPU accepts the part, count it as failed.
        pending.failed = true;
        let mut encoder = shared.device.create_command_encoder(&Default::default());
        part(self, &mut encoder);
        encoder.on_submitted_work_done(ended);
        let submission = shared.submit(encoder)?;
        pending.failed = false;
        Ok(Preparation::Submitted(submission))
    }
}

/// A material for the shader, and whether rays always stop at it.
pub(super) struct Finish {
    pub surface: Surface,
    pub solid: bool,
}

impl GpuScene {
    /// Covers the model with cells of width `edge` in model units. Returns an error if
    /// the width is invalid or the grid would need too many cells.
    pub fn grid(&self, edge: f32) -> Result<Grid> {
        crate::voxels::bake::grid_over(self.0.bounds, edge)
    }
}

impl GpuBaker {
    /// Uploads a prepared CPU model for repeated GPU bakes.
    ///
    /// Returns an error if a buffer would be larger than the device allows.
    pub fn upload(&self, source: &Prepared) -> Result<GpuScene> {
        let source = source.view();
        let shared = &self.0;
        let mut usage = U::STORAGE;
        if shared.rays.is_some() {
            usage |= U::BLAS_INPUT;
        }
        let vertices = shared.filled("vertices", source.vertices, usage)?;
        let texels = shared.filled("textures", source.texels, U::STORAGE)?;

        // GPU indices start at zero for each mesh.
        let mut indices = Vec::with_capacity(source.faces.len());
        for shape in source.shapes {
            let first = shape.vertices.start;
            let faces = &source.faces[shape.faces.start as usize..shape.faces.end as usize];
            indices.extend(faces.iter().map(|f| [f[0], f[1], f[2]].map(|v| v - first)));
        }
        let indices = shared.filled("triangles", &indices, usage)?;
        let colors = (!source.colors.is_empty())
            .then(|| shared.filled("vertex colours", source.colors, U::COPY_SRC))
            .transpose()?;

        let finishes = source.surfaces.iter().map(|&surface| {
            let start = surface.base as usize;
            let texels = &source.texels[start..start + (surface.width * surface.height) as usize];
            // Only ray tracing hardware uses this, and large textures take a while to check.
            let solid = shared.rays.is_some()
                && surface.flags & 1 != 0
                && (surface.cutoff == 0. || texels.iter().all(|t| t.rgba.w >= surface.cutoff));
            Finish { surface, solid }
        });
        shared.scene(
            source.shapes,
            source.placed,
            &finishes.collect::<Vec<_>>(),
            [vertices, indices, texels],
            colors,
        )
    }

    /// Copies the triangles and shares the texture buffer. You can reuse the vertex and
    /// index buffers in later submissions. Check the contents as described in [`GpuInput`].
    ///
    /// Returns an error for inconsistent mesh or material descriptions, noninvertible
    /// placements, missing buffer usages or buffers that exceed device limits.
    pub fn scene(&self, input: &GpuInput) -> Result<GpuScene> {
        let shared = &self.0;
        let finishes = input
            .materials
            .iter()
            .enumerate()
            .map(|(i, m)| finish(m, input.texels).with_context(|| format!("material {i}")))
            .collect::<Result<Vec<_>>>()?;

        // Assign each mesh a range in the combined vertex and index buffers.
        let mut shapes: Vec<Shape> = vec![];
        for (i, mesh) in input.meshes.iter().enumerate() {
            check(mesh, input.materials.len()).with_context(|| format!("mesh {i}"))?;
            let (vertex, face) = shapes
                .last()
                .map_or((0, 0), |s| (s.vertices.end, s.faces.end));
            let vertices = vertex.checked_add(mesh.vertex_count);
            let faces = face.checked_add(mesh.triangles);
            shapes.push(Shape {
                vertices: vertex..vertices.context("the model has too many vertices")?,
                faces: face..faces.context("the model has too many triangles")?,
                surface: mesh.material as u32,
                bounds: Bounds(mesh.bounds.0, mesh.bounds.1),
            });
        }
        let last = shapes.last().context("the model has no meshes")?;
        let totals = [last.vertices.end, last.faces.end].map(u64::from);
        for p in input.placements {
            ensure!(p.mesh < shapes.len(), "a placement has no mesh");
        }
        let copies = input.placements.iter().map(|p| Copied {
            shape: p.mesh as u32,
            transform: p.transform,
            color: p.color,
            force_scalar: false,
        });
        let placed = Placed::new(&shapes, &copies.collect::<Vec<_>>())?;

        // Copy each mesh into its assigned range.
        let mut usage = U::STORAGE | U::COPY_DST;
        if shared.rays.is_some() {
            usage |= U::BLAS_INPUT;
        }
        let vertex = size_of::<Vertex>() as u64;
        let vertices = shared.empty("vertices", totals[0] * vertex, usage)?;
        let indices = shared.empty("triangles", totals[1] * 12, usage)?;
        let mut encoder = shared.device.create_command_encoder(&Default::default());
        for (mesh, shape) in input.meshes.iter().zip(&shapes) {
            for (from, to, start, count, size) in [
                (
                    &mesh.vertices,
                    &vertices,
                    shape.vertices.start,
                    mesh.vertex_count,
                    vertex,
                ),
                (
                    &mesh.indices,
                    &indices,
                    shape.faces.start,
                    mesh.triangles,
                    12,
                ),
            ] {
                let [start, bytes] = [start, count].map(|n| u64::from(n) * size);
                encoder.copy_buffer_to_buffer(from, 0, to, start, bytes);
            }
        }

        // Fill gaps with white so a vertex index also selects the matching colour.
        let mut colors = None;
        if input.meshes.iter().any(|m| m.colors.is_some()) {
            let all = shared.empty(
                "vertex colours",
                totals[0] * size_of::<Vec3>() as u64,
                U::COPY_SRC | U::COPY_DST,
            )?;
            for (mesh, shape) in input.meshes.iter().zip(&shapes) {
                let [start, bytes] = [shape.vertices.start, mesh.vertex_count]
                    .map(|n| u64::from(n) * size_of::<Vec3>() as u64);
                if let Some(own) = &mesh.colors {
                    encoder.copy_buffer_to_buffer(own, 0, &all, start, bytes);
                } else {
                    let white = vec![Vec3::ONE; mesh.vertex_count as usize];
                    let white = bytemuck::cast_slice(&white);
                    shared.queue.write_buffer(&all, start, white);
                }
            }
            colors = Some(all);
        }
        let buffers = [vertices, indices, input.texels.clone()];
        let scene = shared.scene(&shapes, &placed, &finishes, buffers, colors)?;
        // Submit before returning so later writes can safely reuse the input buffers.
        shared.submit(encoder)?;
        Ok(scene)
    }
}

/// Checks the texture range and alpha cutoff before creating the shader material.
fn finish(m: &GpuMaterial, texels: &w::Buffer) -> Result<Finish> {
    let end = u64::from(m.width) * u64::from(m.height) + u64::from(m.first_texel);
    ensure!(
        m.width > 0 && m.height > 0 && end <= texels.size() / size_of::<Texel>() as u64,
        "its texture is empty or runs past the end of the texels"
    );
    ensure!(
        m.cutoff.is_finite() && m.cutoff >= 0.,
        "its cutoff must be zero or more"
    );
    Ok(Finish {
        surface: Surface::new(
            m.first_texel,
            [m.width, m.height],
            m.cutoff,
            m.bilinear,
            m.double_sided,
            m.wrap,
        ),
        solid: m.double_sided && m.cutoff == 0.,
    })
}

fn check(mesh: &GpuMesh, materials: usize) -> Result<()> {
    ensure!(mesh.material < materials, "it uses a missing material");
    ensure!(
        mesh.triangles > 0 && mesh.vertex_count > 0,
        "it has no triangles"
    );
    let (low, high) = mesh.bounds;
    ensure!(
        low.is_finite() && high.is_finite() && low.cmple(high).all(),
        "its bounds are invalid"
    );
    let colors = mesh.colors.iter();
    let colors = colors.map(|b| (b, mesh.vertex_count, size_of::<Vec3>() as u64));
    let vertex = size_of::<Vertex>() as u64;
    let buffers = [
        (&mesh.vertices, mesh.vertex_count, vertex),
        (&mesh.indices, mesh.triangles, 12),
    ];
    for (buffer, count, size) in buffers.into_iter().chain(colors) {
        ensure!(
            buffer.usage().contains(U::COPY_SRC) && u64::from(count) * size <= buffer.size(),
            "one of its buffers is too small or is missing COPY_SRC usage"
        );
    }
    Ok(())
}

impl Shared {
    /// Plans the first bake's tree builds. Pass vertices, mesh-local indices and texels
    /// in that order, followed by an optional buffer of colours in vertex order.
    fn scene(
        &self,
        shapes: &[Shape],
        placed: &Placed,
        finishes: &[Finish],
        [vertices, indices, texels]: [w::Buffer; 3],
        colors: Option<w::Buffer>,
    ) -> Result<GpuScene> {
        ensure!(
            texels.usage().contains(U::STORAGE),
            "the texels are missing STORAGE usage"
        );
        ensure!(
            texels.size().is_multiple_of(4),
            "the size of the texel buffer must be a multiple of 4 bytes"
        );
        ensure!(
            texels.size() <= self.largest(),
            "the textures are larger than this device allows. Set a smaller texture size"
        );
        let trees = self.trees.get_or_init(|| tree::Builder::new(&self.device));
        let buffers = [&vertices, &indices];
        let size = colors.as_ref().map_or(0, w::Buffer::size);
        let ([faces, nodes], mut parts) = trees.plan(self, shapes, placed, buffers, size)?;
        let root = shapes.last().map_or(0, |s| s.faces.end);
        let first_color = if colors.is_some() { root } else { 0 };
        if let Some(colors) = colors {
            let faces = faces.clone();
            let start = u64::from(first_color) * 16;
            parts.push(Box::new(move |_, encoder| {
                encoder.copy_buffer_to_buffer(&colors, 0, &faces, start, size);
            }));
        }
        let rays = self
            .rays
            .as_ref()
            .and_then(|_| rays::plan(&self.device, shapes, placed, finishes, buffers));
        let rays = if let Some((rays, builds)) = rays {
            parts.extend(builds);
            Some(rays)
        } else {
            // Compile these now rather than during a bake.
            self.compute();
            None
        };
        let surfaces: Vec<_> = finishes.iter().map(|f| f.surface).collect();
        let scene = Scene {
            buffers: [
                nodes,
                self.filled("placements", &placed.instances, U::STORAGE)?,
                vertices,
                faces,
                self.filled("materials", &surfaces, U::STORAGE)?,
                texels,
            ],
            rays,
            root,
            placements: placed.instances.len().try_into()?,
            colors: first_color,
            tinted: placed.tinted,
            bounds: placed.bounds,
            device: self.device.clone(),
            pending: Mutex::new(Pending {
                parts: parts.into(),
                failed: false,
            }),
        };
        Ok(GpuScene(Arc::new(scene)))
    }
}

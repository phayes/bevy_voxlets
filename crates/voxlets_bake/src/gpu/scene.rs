//! Collects a model's triangles, textures and placements into buffers for the bake shaders.
use super::*;
use crate::accel::{Bounds, Placed, Shape, Surface};
use std::{
    collections::VecDeque,
    sync::{Mutex, TryLockError},
};

/// Triangles in GPU buffers that all use one material.
#[derive(Clone, Debug)]
pub struct GpuMesh {
    /// Tightly packed [`Vertex`] values. Every value must be a finite number. Needs
    /// `COPY_SRC` usage.
    pub vertices: w::Buffer,
    pub vertex_count: u32,
    /// Three `u32` vertex numbers per triangle, all less than `vertex_count`. Needs
    /// `COPY_SRC` usage.
    pub indices: w::Buffer,
    /// How many triangles there are. At least one.
    pub triangles: u32,
    /// Position in [`GpuInput::materials`].
    pub material: usize,
    /// Lowest and highest corners of a box around every triangle. Triangles outside it can
    /// be missing from the bake.
    pub bounds: (Vec3, Vec3),
}

/// A material whose texture is in [`GpuInput::texels`]. The other settings are the same as
/// in [`Material`].
#[derive(Clone, Copy, Debug)]
pub struct GpuMaterial {
    /// Position of the texture's first [`Texel`]. The rest follow in rows from the top.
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
/// The baker trusts what the buffers hold. Wrong values give a wrong bake, and with ray
/// tracing hardware a vertex number that is too large can crash the GPU driver. Use the
/// importer in `voxlets_model` for triangles that need checking first.
#[derive(Clone, Copy, Debug)]
pub struct GpuInput<'a> {
    pub meshes: &'a [GpuMesh],
    pub materials: &'a [GpuMaterial],
    /// [`Texel`] values for every material. Needs `STORAGE` usage.
    pub texels: &'a w::Buffer,
    pub placements: &'a [Placement],
}

/// A model that is ready to bake, as often as needed. Clones share the same buffers.
///
/// The first bake finishes preparing the model on the GPU. Until then, the model also holds
/// temporary buffers, which can take more memory than the model itself.
///
/// With ray tracing hardware, preparing millions of triangles can keep the GPU busy for a few
/// hundred milliseconds. On Metal that depends on the whole model. Elsewhere only a very large
/// mesh does it, so splitting it helps.
#[derive(Clone)]
pub struct GpuScene(pub(super) Arc<Scene>);

pub(super) struct Scene {
    /// Search trees, placements, vertices, triangles, materials and texels, for bindings
    /// 1 to 6 of the bake shader.
    pub buffers: [w::Buffer; 6],
    /// Lets the GPU trace rays in hardware.
    pub rays: Option<w::Tlas>,
    /// The first node in the tree of placements.
    pub root: u32,
    pub placements: u32,
    pub bounds: Bounds,
    /// The device that holds all of this.
    pub device: w::Device,
    pending: Mutex<Pending>,
}

/// Records one submission of a scene's preparation.
pub(super) type Part = Box<dyn FnOnce(&Scene, &mut w::CommandEncoder) + Send>;

struct Pending {
    /// Builds the trees. Bakes submit these in order before anything else.
    parts: VecDeque<Part>,
    /// Whether the GPU refused a part, which leaves the trees unfinished.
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
    /// Submits the next part of the preparation, if there is one. Calls `ended` once the GPU
    /// has finished that part.
    ///
    /// Returns an error if the GPU refused this part or an earlier one.
    pub fn prepare(
        &self,
        shared: &Shared,
        ended: impl FnOnce() + Send + 'static,
    ) -> Result<Preparation> {
        // Hold the lock while submitting, to keep the parts in order. Never wait for it:
        // submitting can run the app's callbacks, and those may advance another bake.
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
    /// Returns a grid of cells with this edge length that covers the model.
    pub fn grid(&self, edge: f32) -> Result<Grid> {
        let Bounds(low, high) = self.0.bounds;
        Ok(Grid::covering(low, high, edge)?)
    }
}

impl GpuBaker {
    /// Uploads a model from the CPU.
    ///
    /// Returns an error if a buffer would be larger than the device allows.
    pub fn upload(&self, source: &Prepared) -> Result<GpuScene> {
        let shared = &self.0;
        let mut usage = U::STORAGE;
        if shared.rays.is_some() {
            usage |= U::BLAS_INPUT;
        }
        let vertices = shared.filled("vertices", &source.vertices, usage)?;
        let texels = shared.filled("textures", &source.texels, U::STORAGE)?;

        // Count vertices from the start of each mesh, as models on the GPU do.
        let mut indices = Vec::with_capacity(source.faces.len());
        for shape in &source.shapes {
            let first = shape.vertices.start;
            let faces = &source.faces[shape.faces.start as usize..shape.faces.end as usize];
            indices.extend(faces.iter().map(|f| [f[0], f[1], f[2]].map(|v| v - first)));
        }
        let indices = shared.filled("triangles", &indices, usage)?;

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
            &source.shapes,
            &source.placed,
            &finishes.collect::<Vec<_>>(),
            [vertices, indices, texels],
        )
    }

    /// Prepares a model that is already on the GPU. The result keeps its own copy of the
    /// triangles, and shares the texels.
    ///
    /// Returns an error if the parts of `input` don't fit together, a placement can't be
    /// undone, or a buffer would be larger than the device allows.
    pub fn scene(&self, input: &GpuInput) -> Result<GpuScene> {
        let shared = &self.0;
        let finishes = input
            .materials
            .iter()
            .enumerate()
            .map(|(i, m)| finish(m, input.texels).with_context(|| format!("material {i}")))
            .collect::<Result<Vec<_>>>()?;

        // Give each mesh a share of the buffers.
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
        let copies = input.placements.iter();
        let placed = Placed::new(&shapes, copies.map(|p| (p.mesh as u32, p.transform, false)))?;

        // Copy the triangles together.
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
        let buffers = [vertices, indices, input.texels.clone()];
        let scene = shared.scene(&shapes, &placed, &finishes, buffers)?;
        // Copy now, so the app can reuse its own buffers for something else.
        shared.submit(encoder)?;
        Ok(scene)
    }
}

/// Converts a material for the shader, after checking that its texture exists.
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
    for (buffer, count, size) in [
        (
            &mesh.vertices,
            mesh.vertex_count,
            size_of::<Vertex>() as u64,
        ),
        (&mesh.indices, mesh.triangles, 12),
    ] {
        ensure!(
            buffer.usage().contains(U::COPY_SRC) && u64::from(count) * size <= buffer.size(),
            "one of its buffers is too small or is missing COPY_SRC usage"
        );
    }
    Ok(())
}

impl Shared {
    /// Plans everything that depends on the triangles, for the first bake to submit. The
    /// buffers hold vertices, vertex numbers counted from each mesh's first, and texels.
    fn scene(
        &self,
        shapes: &[Shape],
        placed: &Placed,
        finishes: &[Finish],
        [vertices, indices, texels]: [w::Buffer; 3],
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
        let ([faces, nodes], mut parts) = trees.plan(self, shapes, placed, buffers)?;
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
            root: shapes.last().map_or(0, |s| s.faces.end),
            placements: placed.instances.len().try_into()?,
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

//! Turns painted meshes into ordinary indexed ones with colours on their vertices.
use crate::{Kernel, paint::Painting, uniform};
use anyhow::{Result, ensure};
use wgpu::{self as w, BufferUsages as U};

pub(crate) const SOURCE: &str = include_str!(concat!(env!("OUT_DIR"), "/vertices.wgsl"));

/// Names and bindings in `vertices.wesl`.
const KERNELS: [(&str, &[u32]); 4] = [
    ("number", &[0, 18, 21, 34, 35]),
    ("add_corners", &[0, 16, 18, 21, 27, 34, 36]),
    ("finish", &[0, 17, 36, 37, 38, 39]),
    ("connect", &[0, 18, 34, 40, 41]),
];
/// Bytes for each vertex while adding up its corners.
const SUMS: u64 = 72;
/// Values in each row of [`ColoredMesh::values`].
pub const VALUES: usize = 15;
/// Bytes in each row of [`ColoredMesh::packed`].
pub const PACKED: u64 = 28;

/// Shaders that put a painted mesh's colours on its vertices.
pub struct Colorer {
    kernels: Vec<Kernel>,
}

/// A mesh whose vertices are numbered but not made yet.
pub struct Numbered {
    slots: w::Buffer,
    /// Nine `u32`. The first eight are those of [`Mesh::commands`](crate::Mesh::commands), so
    /// the first is the number of corners of all triangles. The last is the number of vertices.
    pub report: w::Buffer,
}

/// A mesh that keeps its colours on its vertices. It is turned like
/// [`Tile::world_from_tile`](crate::Tile::world_from_tile) says, but not moved. The order of its
/// vertices and triangles can change from one run to the next.
///
/// Every buffer has the usages `STORAGE` and `COPY_SRC`.
pub struct ColoredMesh {
    /// Four `f32` for each vertex, the last of which is one.
    pub positions: w::Buffer,
    /// [`VALUES`] `f32` for each vertex:
    ///
    /// - The linear colour, multiplied by the average of xx, yy and zz below.
    /// - How much of the surface is covered, seen along a direction `d`. This is a symmetric
    ///   matrix `A` for `dot(d, A * d)`, as xx, yy, zz, yz, zx and xy.
    /// - The average of `n * n^T` over all normals `n`, in the same order.
    pub values: w::Buffer,
    /// The same for drawing, in [`PACKED`] bytes for each vertex: the position in three `f32`,
    /// the colour, then `A` and `N`, the two matrices. The rest takes a byte per number, as
    /// `unorm` for the colour, `A.xx`, `A.yy`, `A.zz`, `N.xx` and `N.yy`, and as `snorm` for
    /// `A.yz`, `A.zx`, `A.xy`, zero, `2 * N.yz`, `2 * N.zx`, `2 * N.xy` and zero. `N.zz` is
    /// what `N.xx` and `N.yy` leave of one.
    pub packed: w::Buffer,
    /// Three `u32` for each triangle. They go counterclockwise seen from outside.
    pub indices: w::Buffer,
}

impl Colorer {
    /// Compiles the shaders.
    pub fn new(d: &w::Device) -> Self {
        let module = d.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets far vertices"),
            source: w::ShaderSource::Wgsl(SOURCE.into()),
        });
        let kernels = KERNELS.map(|(name, bindings)| Kernel {
            pipeline: d.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            }),
            bindings,
        });
        Self {
            kernels: kernels.into(),
        }
    }

    /// Records numbering the vertices of a mesh. Read [`Numbered::report`] back, then call
    /// [`Colorer::build`].
    ///
    /// Returns an error unless the mesh is painted from all sides, has two texels along each
    /// side of a face and comes from a tile that isn't mirrored.
    pub fn number(
        &self,
        d: &w::Device,
        e: &mut w::CommandEncoder,
        painting: &Painting,
    ) -> Result<Numbered> {
        let mesh = painting.mesh();
        ensure!(painting.completed_views() == 7, "the mesh isn't painted");
        ensure!(
            mesh.quality.chart_side == 2,
            "a face needs a texel for every corner"
        );
        ensure!(
            mesh.tile.world_from_tile.determinant() > 0.,
            "a mirrored tile would turn triangles the wrong way"
        );
        let points = mesh.geometry().positions.size() / 16;
        let numbered = Numbered {
            slots: buffer(d, "Voxlets far lattice", 4 * points)?,
            report: buffer(d, "Voxlets far report", 36)?,
        };
        e.copy_buffer_to_buffer(mesh.commands(), 0, &numbered.report, 0, 32);
        let entries = [(34, &numbered.slots), (35, &numbered.report)];
        self.run(d, e, painting, 0, &entries, None);
        Ok(numbered)
    }

    /// Records making the vertices. `corners` and `vertices` are the first and the last number
    /// of the report. Neither can be zero.
    ///
    /// Call this before the painter starts on another mesh.
    pub fn build(
        &self,
        d: &w::Device,
        e: &mut w::CommandEncoder,
        painting: &Painting,
        numbered: &Numbered,
        (corners, vertices): (u32, u32),
    ) -> Result<ColoredMesh> {
        ensure!(corners > 0 && vertices > 0, "the mesh is empty");
        let count = u64::from(vertices);
        let mesh = ColoredMesh {
            positions: buffer(d, "Voxlets far positions", 16 * count)?,
            values: buffer(d, "Voxlets far values", 4 * VALUES as u64 * count)?,
            packed: buffer(d, "Voxlets far vertices", PACKED * count)?,
            indices: buffer(d, "Voxlets far triangles", 4 * u64::from(corners))?,
        };
        let sums = buffer(d, "Voxlets far sums", SUMS * count)?;
        let slots = (34, &numbered.slots);
        self.run(d, e, painting, 1, &[slots, (36, &sums)], None);
        let entries = [
            (36, &sums),
            (37, &mesh.positions),
            (38, &mesh.values),
            (39, &mesh.packed),
        ];
        self.run(d, e, painting, 2, &entries, Some(vertices));
        let own = &painting.mesh().geometry().indices;
        let entries = [slots, (40, own), (41, &mesh.indices)];
        self.run(d, e, painting, 3, &entries, Some(corners));
        Ok(mesh)
    }

    /// Records one shader, over this many threads or over the corners of every face.
    fn run(
        &self,
        d: &w::Device,
        e: &mut w::CommandEncoder,
        painting: &Painting,
        kernel: usize,
        entries: &[(u32, &w::Buffer)],
        threads: Option<u32>,
    ) {
        let kernel = &self.kernels[kernel];
        let mesh = painting.mesh();
        let planes = uniform(d, &painting.last_planes());
        let own = [
            (0, mesh.grid()),
            (16, &planes),
            (17, &mesh.geometry().positions),
            (18, &mesh.geometry().charts),
            (21, painting.counters()),
            (27, painting.evidence()),
        ];
        let all = own.iter().chain(entries);
        let used = all.filter(|(k, _)| kernel.bindings.contains(k));
        let entries: Vec<_> = used
            .map(|(binding, buffer)| w::BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = d.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets far vertices"),
            layout: &kernel.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = e.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets far vertices"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &group, &[]);
        match threads {
            Some(threads) => pass.dispatch_workgroups(threads.div_ceil(64), 1, 1),
            None => pass.dispatch_workgroups_indirect(mesh.commands(), 32),
        }
    }
}

fn buffer(d: &w::Device, label: &str, size: u64) -> Result<w::Buffer> {
    let limits = d.limits();
    let most = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    ensure!(size <= most, "a far mesh is too large for this device");
    Ok(d.create_buffer(&w::BufferDescriptor {
        label: Some(label),
        size,
        usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
        mapped_at_creation: false,
    }))
}

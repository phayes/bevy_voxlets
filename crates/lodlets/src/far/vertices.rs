//! Convert a painted far mesh to indexed triangles with a colour at each vertex.
use super::{Kernel, paint::Painting, uniform};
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
/// Temporary storage in bytes per vertex for the sums of corner samples.
const SUMS: u64 = 72;
/// Values in each row of [`ColoredMesh::values`].
pub const VALUES: usize = 15;
/// Bytes in each row of [`ColoredMesh::packed`].
pub const PACKED: u64 = 28;

/// Converts painted faces to vertices shared by neighbouring triangles.
pub struct Colorer {
    kernels: Vec<Kernel>,
}

/// Vertex indices and counts needed to build a [`ColoredMesh`].
pub struct Numbered {
    slots: w::Buffer,
    /// Nine `u32` values. The first eight copy [`Mesh::commands`](super::Mesh::commands).
    /// Read element 0 for the triangle index count and element 8 for the shared vertex count.
    pub report: w::Buffer,
}

/// Indexed triangles with vertex colours. Positions include the linear part of
/// [`Tile::world_from_tile`](super::Tile::world_from_tile). Apply the translation separately.
/// Vertex and triangle order can change between runs.
///
/// Every buffer has the usages `STORAGE` and `COPY_SRC`.
pub struct ColoredMesh {
    /// Four `f32` values per vertex in the order x, y, z, 1.
    pub positions: w::Buffer,
    /// Each vertex has [`VALUES`] `f32` values in this order.
    ///
    /// - Linear RGB multiplied by the mean of the three diagonal entries of `A`.
    /// - Coverage matrix `A` in the order xx, yy, zz, yz, zx, xy. For a unit viewing
    ///   direction `d`, `dot(d, A * d)` estimates the fraction covered.
    /// - Normal matrix `N` in the same order, averaging `n * n^T` over surface normals `n`.
    pub values: w::Buffer,
    /// Drawing data in [`PACKED`] bytes per vertex. The first three `f32` values give the
    /// position. The next eight unsigned normalized bytes store linear RGB without coverage
    /// weighting, then `A.xx, A.yy, A.zz, N.xx, N.yy` from [`Self::values`]. The last eight
    /// signed normalized bytes store `A.yz, A.zx, A.xy, 0, 2*N.yz, 2*N.zx, 2*N.xy, 0`.
    /// Recover `N.zz` as `1 - N.xx - N.yy`.
    pub packed: w::Buffer,
    /// Three `u32` vertex indices per triangle, counterclockwise when viewed from outside.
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

    /// Records commands to assign vertex indices. Submit them, read [`Numbered::report`]
    /// and pass the counts to [`Colorer::build`].
    ///
    /// Requires a fully painted mesh with 2×2 texels per face and a tile transform with
    /// positive determinant. Returns an error for invalid input or oversized buffers.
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

    /// Records commands to build the mesh. Pass the first and last values of
    /// [`Numbered::report`] as `(corners, vertices)` for the same painting.
    /// Returns an error if either count is zero or a buffer exceeds device limits.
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

    /// Dispatches the requested thread count, or one thread per face corner for `None`.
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

//! Paint a far mesh from up to seven directions. Take a snapshot between views
//! to draw a preview while the remaining views bake.
pub(crate) const PAINT: &str = include_str!(concat!(env!("OUT_DIR"), "/paint.wgsl"));

use super::*;
use glam::UVec2;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Trace through nearby voxel placements from both ends of each ray.
    Trace,
    /// Queue rays from several views together so the GPU can share the work.
    Queue,
    /// Draw a rectangle covering each occupied cell in the view.
    Cells,
    /// Trace each ray through a list of 4×4×4 blocks of cells.
    Bricks,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// Store colour and coverage along the three main axes in an `RG32Uint` texture.
    Axes,
    /// Use all seven views to refine diagonal coverage in an `RGBA32Uint` texture.
    Quadratic,
    /// Estimate diagonal coverage as soon as the first diagonal view is ready.
    Partial,
}

/// Sampling and memory limits for one tile. Use positive, finite spacing in tile
/// units and nonzero ray, cell and brick budgets. The brick limit applies to each
/// 8×8 pixel region. If a cell or brick list overflows, the GPU retries by tracing.
#[derive(Clone, Copy)]
pub struct Settings {
    pub spacing: f32,
    /// Views per batch for [`Source::Queue`], clamped to 1–7 and device limits.
    /// Other sources process one view at a time.
    pub batch: usize,
    /// Maximum queued rays per batch. The GPU retries batches that exceed the limit.
    pub ray_budget: u32,
    /// Distance between rays in tile units for diagonal views. Defaults to `spacing`.
    pub diagonal_spacing: Option<f32>,
    pub cell_budget: u32,
    pub bricks_per_bin: u32,
    /// Report queued rays and hits in [`Painting::counters`]. Leave this off when
    /// timing a bake because it adds one GPU pass per queued batch.
    pub count_jobs: bool,
    /// Reject jobs whose estimated temporary storage exceeds this many bytes.
    /// Extra cell and brick buffers and spare capacity in reused buffers are excluded.
    pub most_scratch: u64,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            spacing: 0.5,
            batch: 1,
            ray_budget: u32::MAX,
            diagonal_spacing: None,
            cell_budget: 1 << 20,
            bricks_per_bin: 2048,
            count_jobs: false,
            most_scratch: u64::MAX,
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Plane {
    u: Vec4,
    v: Vec4,
    eye: Vec4,
    origin: Vec4,
    size: UVec2,
    view: u32,
    capacity: u32,
    apron: f32,
    use_prior: u32,
    base: u32,
    bin_offset: u32,
    layers: u32,
    pixels: u32,
    padding: [u32; 2],
}
impl Plane {
    fn new(tile: Tile, settings: Settings, view: u32) -> Self {
        let eye = match view {
            0 => Vec3::Z,
            1 => Vec3::X,
            2 => Vec3::Y,
            j => Vec3::new(
                1.,
                if (j - 3) & 1 == 0 { 1. } else { -1. },
                if (j - 3) & 2 == 0 { 1. } else { -1. },
            )
            .normalize(),
        };
        let u = if view == 0 {
            Vec3::X
        } else {
            Vec3::Z.cross(eye).normalize()
        };
        let v = eye.cross(u);
        let step = if view < 3 {
            settings.spacing
        } else {
            settings.diagonal_spacing.unwrap_or(settings.spacing)
        };
        let half = tile.extent * 0.5;
        // Align samples to the world origin so translated tiles use the same grid.
        let offset = tile.world_from_tile.inverse().transform_point3(Vec3::ZERO);
        let start = |axis: Vec3| {
            let radius = half.dot(axis.abs());
            let middle = (half - offset).dot(axis);
            let low = ((middle - radius) / step).floor() - 1.;
            let high = ((middle + radius) / step).ceil() + 1.;
            ((low + 0.5) * step + offset.dot(axis), (high - low) as u32)
        };
        let (x, w) = start(u);
        let (y, h) = start(v);
        let z = half.dot(eye) + half.dot(eye.abs()) + step;
        let origin = x * u + y * v + z * eye;
        Self {
            u: u.extend(0.),
            v: v.extend(0.),
            eye: eye.extend(0.),
            origin: origin.extend(step),
            size: UVec2::new(w, h),
            view,
            capacity: settings.bricks_per_bin,
            apron: 0.35 * (tile.extent / tile.cells.as_vec3()).min_element(),
            use_prior: 1,
            base: 0,
            bin_offset: 0,
            layers: 1,
            pixels: w.saturating_mul(h),
            padding: [0; 2],
        }
    }
}

const KERNELS: &[(&str, &[u32])] = &[
    ("pair_hits", &[0, 16, 19, 20, 21]),
    ("bin_instances", &[0, 1, 2, 4, 16, 21]),
    ("queue_rays", &[0, 1, 2, 4, 16, 19, 20, 21, 32, 33]),
    ("trace_jobs", &[0, 1, 2, 3, 16, 20, 32, 33]),
    ("merge_jobs", &[0, 1, 2, 3, 4, 16, 19, 20, 32, 33]),
    ("count_jobs", &[16, 21, 32, 33]),
    ("trace_source", &[0, 1, 2, 3, 4, 16, 19, 20]),
    ("compact_cells", &[0, 1, 2, 3, 21, 22]),
    ("draw_args", &[21]),
    ("bin_bricks", &[0, 1, 2, 3, 16, 21, 24, 25]),
    ("brick_source", &[0, 1, 2, 3, 16, 19, 20, 24, 25]),
    ("resolve_cells", &[16, 19, 20, 26]),
    ("repair_cells", &[0, 1, 2, 3, 4, 16, 19, 20, 21]),
    ("repair_bins", &[0, 1, 2, 3, 4, 16, 19, 20, 24]),
    ("gather_view", &[0, 16, 17, 18, 19, 20, 21, 27]),
    ("fit_axes", &[0, 16, 21, 27, 28, 29]),
    ("fit_full", &[0, 16, 21, 27, 28, 30]),
    ("validate_source", &[0, 1, 2, 3, 4, 16, 19, 20, 31]),
];

#[derive(Default)]
struct Workspace {
    buffers: HashMap<&'static str, w::Buffer>,
    target: Option<(UVec2, w::TextureView)>,
}

/// How threads reserve queue space and combine counters. Subgroup modes require
/// the device's `SUBGROUP` feature or painter creation panics.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reservation {
    #[default]
    Atomic,
    Workgroup,
    Subgroups,
    Reduce,
    ReduceSubgroups,
}
pub struct Painter {
    workspace: Option<Mutex<Workspace>>,
    steps: Arc<Steps>,
}
struct Steps {
    kernels: Vec<Kernel>,
    crossings: w::RenderPipeline,
    splats: w::RenderPipeline,
}
const ATTACHMENT: w::TextureFormat = w::TextureFormat::R8Unorm;
/// Bytes reserved for job and per-view counters.
const STATS: u64 = 256;
impl Painter {
    pub fn new(d: &w::Device, packed: bool) -> Self {
        Self::with_reservation(d, packed, Reservation::Atomic)
    }
    pub fn with_reservation(d: &w::Device, packed: bool, reserve: Reservation) -> Self {
        assert!(
            !matches!(
                reserve,
                Reservation::Subgroups | Reservation::ReduceSubgroups
            ) || d.features().contains(w::Features::SUBGROUP),
            "subgroup comparison requires SUBGROUP"
        );
        let module = d.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Projection painting"),
            source: w::ShaderSource::Wgsl(PAINT.into()),
        });
        let constants = [("2", f64::from(packed)), ("3", f64::from(packed))];
        let options = |decode| w::PipelineCompilationOptions {
            constants: if decode { &constants } else { &[] },
            ..Default::default()
        };
        let grouped = match reserve {
            Reservation::Atomic => None,
            Reservation::Workgroup | Reservation::Reduce => {
                Some(include_str!(concat!(env!("OUT_DIR"), "/reserve.wgsl")))
            }
            Reservation::Subgroups | Reservation::ReduceSubgroups => Some(include_str!(concat!(
                env!("OUT_DIR"),
                "/reserve_subgroups.wgsl"
            ))),
        }
        .map(|source| {
            d.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("Nibe queue"),
                source: w::ShaderSource::Wgsl(source.into()),
            })
        });
        let kernels = KERNELS
            .iter()
            .map(|&(name, bindings)| {
                let queue = grouped.as_ref().filter(|_| name == "queue_rays");
                Kernel {
                    pipeline: d.create_compute_pipeline(&w::ComputePipelineDescriptor {
                        label: Some(name),
                        layout: None,
                        module: queue.unwrap_or(&module),
                        entry_point: Some(if queue.is_some() {
                            if matches!(reserve, Reservation::Reduce | Reservation::ReduceSubgroups)
                            {
                                "reduced"
                            } else {
                                "reserve"
                            }
                        } else {
                            name
                        }),
                        cache: None,
                        compilation_options: if queue.is_some() {
                            w::PipelineCompilationOptions {
                                constants: &[(env!("RESERVE_WIDTH"), 64.)],
                                ..Default::default()
                            }
                        } else {
                            options(bindings.contains(&3))
                        },
                    }),
                    bindings,
                }
            })
            .collect();
        let raster = |vertex, fragment, decode| {
            d.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: None,
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some(vertex),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
                    targets: &[Some(ATTACHMENT.into())],
                    compilation_options: options(decode),
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            workspace: None,
            steps: Arc::new(Steps {
                kernels,
                crossings: raster("project_mesh", "crossings", false),
                splats: raster("splat_cell", "integrate_cell", true),
            }),
        }
    }
    /// Reuse temporary buffers between jobs. Submit all commands and drop the current
    /// painting before starting another. Use separate painters for overlapping jobs.
    pub fn serial(mut self) -> Self {
        self.workspace = Some(Mutex::default());
        self
    }
    /// Releases cached temporary buffers. Live meshes and pending commands keep
    /// their resources.
    pub fn trim(&self) {
        if let Some(pool) = &self.workspace {
            *pool.lock().unwrap() = Workspace::default();
        }
    }

    /// Builds the mesh and starts painting without an initial texture.
    /// Pass `false` for `prior` in [`Painting::snapshot`].
    #[allow(clippy::too_many_arguments)]
    pub fn unpainted(
        &self,
        d: &w::Device,
        r: &Renderer,
        e: &mut w::CommandEncoder,
        tile: Tile,
        quality: Quality,
        input: Resident<'_>,
        source: Source,
        settings: Settings,
    ) -> Result<Painting> {
        let mut job = r.start_with(d, input, tile, quality, true, true)?;
        while job.stage() != Stage::Nets {
            job.advance(e);
        }
        let mut painting = self.start(d, r, &job.finish(), input, source, settings)?;
        painting.has_prior = false;
        Ok(painting)
    }
    /// Starts painting a mesh built with [`Renderer::start_inward`]. Supply the
    /// same voxel buffers. Invalid settings, an active serial job or a tile too
    /// large for the device or memory budget return an error.
    pub fn start(
        &self,
        d: &w::Device,
        r: &Renderer,
        mesh: &Mesh,
        input: Resident<'_>,
        source: Source,
        settings: Settings,
    ) -> Result<Painting> {
        use w::BufferUsages as B;
        let limits = d.limits();
        ensure!(mesh.inward, "painting requires an inward surface net");
        ensure!(
            settings.spacing.is_finite()
                && settings.spacing > 0.
                && settings
                    .diagonal_spacing
                    .is_none_or(|v| v.is_finite() && v > 0.)
                && settings.ray_budget > 0
                && settings.cell_budget > 0
                && settings.bricks_per_bin > 0,
            "invalid projection settings"
        );
        ensure!(
            mesh.tile.count <= limits.max_compute_workgroups_per_dimension,
            "split the placement list"
        );
        let planes = std::array::from_fn::<_, 7, _>(|i| Plane::new(mesh.tile, settings, i as u32));
        let extent = planes.iter().fold(UVec2::ZERO, |size, v| size.max(v.size));
        ensure!(
            extent.max_element() <= limits.max_texture_dimension_2d
                && planes
                    .iter()
                    .all(|p| p.size.min_element() > 0 && p.origin.is_finite()),
            "split this projection"
        );
        // Each view uses separate rows. Allow a batch to start after any preview.
        let mut batch = if source == Source::Queue {
            settings.batch.clamp(1, 7)
        } else {
            1
        };
        let peak = |width: usize, bins: bool| {
            planes
                .windows(width)
                .map(|set| {
                    set.iter()
                        .map(|p| {
                            let size = if bins { (p.size + 7) / 8 } else { p.size };
                            u64::from(size.element_product())
                        })
                        .sum::<u64>()
                })
                .max()
                .unwrap()
        };
        let max = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        // Budget 16 intervals of 40 bytes per pixel. Shrink the batch to fit
        // while preserving the tile and sampling grid.
        while batch > 1
            && (peak(batch, false) * 640 > max
                || peak(batch, false).div_ceil(64)
                    > u64::from(limits.max_compute_workgroups_per_dimension))
        {
            batch -= 1;
        }
        let samples = peak(batch, false);
        let bins = peak(batch, true);
        ensure!(
            samples.div_ceil(64) <= u64::from(limits.max_compute_workgroups_per_dimension),
            "projection dispatch too large"
        );
        let texels =
            u64::from(mesh.quality.quad_budget) * u64::from(mesh.quality.chart_side).pow(2);

        // Check the common and queue buffers against the budget before allocating.
        let bin_size = if matches!(source, Source::Trace | Source::Queue) {
            4 * bins * (1 + u64::from(mesh.tile.count.min(256)))
        } else {
            4
        };
        let [line_size, span_size, evidence_size] = [4 * samples, 16 * 40 * samples, 80 * texels];
        let queue_sizes = (source == Source::Queue).then(|| {
            let capacity = (samples * 4)
                .min(u64::from(settings.ray_budget))
                .min(max / 112);
            [8 + 128 * samples, 112 * capacity]
        });
        let needed = [bin_size, line_size, span_size, evidence_size];
        let needed = needed.iter().chain(queue_sizes.iter().flatten());
        let needed = STATS + needed.sum::<u64>() + u64::from(extent.element_product());
        ensure!(
            needed <= settings.most_scratch,
            "painting needs {} MiB of temporary memory, but the limit is {} MiB",
            needed.div_ceil(1 << 20),
            settings.most_scratch >> 20
        );

        // Only serial jobs may share buffers. A live painting holds a reference
        // to the pipelines, so check for that before reusing its storage.
        let mut pool = self.workspace.as_ref().map(|w| w.lock().unwrap());
        if pool.is_some() {
            ensure!(
                Arc::strong_count(&self.steps) == 1,
                "a serial painter already has an active job"
            );
        }
        let mut bytes = 0;
        let mut buf = |name: &'static str, size: u64, usage| -> Result<w::Buffer> {
            ensure!(
                size <= limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size),
                "{name} too large, split this tile"
            );
            if let Some(existing) = pool
                .as_ref()
                .and_then(|p| p.buffers.get(name))
                .filter(|b| b.size() >= size)
            {
                bytes += existing.size();
                return Ok(existing.clone());
            }
            bytes += size;
            let buffer = d.create_buffer(&w::BufferDescriptor {
                label: Some(name),
                size,
                usage: usage | B::STORAGE,
                mapped_at_creation: false,
            });
            if let Some(p) = &mut pool {
                p.buffers.insert(name, buffer.clone());
            }
            Ok(buffer)
        };
        let stats = buf("paint counters", STATS, B::COPY_SRC | B::COPY_DST)?;
        let placements = buf("projected instance bins", bin_size, B::COPY_DST)?;
        let lines = buf("line counts", line_size, B::COPY_SRC | B::COPY_DST)?;

        let spans = buf("intervals", span_size, B::COPY_SRC)?;
        let evidence = buf("gathered material", evidence_size, B::empty())?;
        let queue = if let Some([heads, rays]) = queue_sizes {
            Some((
                buf("Span heads", heads, B::COPY_SRC | B::COPY_DST)?,
                buf("Ray queue", rays, B::empty())?,
            ))
        } else {
            None
        };
        let cells = if source == Source::Cells {
            Some((
                buf(
                    "occupied cells",
                    16 * u64::from(settings.cell_budget),
                    B::empty(),
                )?,
                buf("splat draw arguments", 16, B::INDIRECT | B::COPY_DST)?,
                buf("optical sums", 16 * 40 * samples, B::COPY_DST)?,
            ))
        } else {
            None
        };
        let bricks = if source == Source::Bricks {
            Some((
                buf("brick counts", 4 * bins, B::COPY_DST)?,
                buf(
                    "brick bins",
                    8 * bins * u64::from(settings.bricks_per_bin),
                    B::empty(),
                )?,
            ))
        } else {
            None
        };
        let mut high = extent;
        if let Some((size, _)) = pool.as_ref().and_then(|p| p.target.as_ref()) {
            high = high.max(*size);
        }
        let target = if let Some((_, v)) = pool
            .as_ref()
            .and_then(|p| p.target.as_ref())
            .filter(|(size, _)| *size == high)
        {
            v.clone()
        } else {
            let v = texture(d, high, ATTACHMENT, w::TextureUsages::RENDER_ATTACHMENT);
            if let Some(p) = &mut pool {
                p.target = Some((high, v.clone()));
            }
            v
        };
        Ok(Painting {
            d: d.clone(),
            camera: r.camera.clone(),
            probe: r.probe.clone(),
            painter: self.steps.clone(),
            mesh: mesh.clone(),
            has_prior: true,
            inputs: [
                input.levels.clone(),
                input.instances.clone(),
                input.blocks.clone(),
            ],
            source,
            count_jobs: settings.count_jobs,
            planes,
            batch,
            layers: 1,
            stats,
            placements,
            lines,
            spans,
            evidence,
            cells,
            queue,
            bricks,
            target,
            scratch: bytes + u64::from(high.element_product()),
            next: 0,
        })
    }
}

fn texture(
    d: &w::Device,
    size: UVec2,
    format: w::TextureFormat,
    usage: w::TextureUsages,
) -> w::TextureView {
    d.create_texture(&w::TextureDescriptor {
        label: Some("projection"),
        size: w::Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
    .create_view(&Default::default())
}

/// A painting job you can advance over several frames. It keeps the GPU resources alive.
pub struct Painting {
    d: w::Device,
    camera: w::Buffer,
    probe: Option<BakeProbe>,
    painter: Arc<Steps>,
    mesh: Mesh,
    inputs: [w::Buffer; 3],
    source: Source,
    count_jobs: bool,
    planes: [Plane; 7],
    batch: usize,
    layers: usize,
    has_prior: bool,
    stats: w::Buffer,
    placements: w::Buffer,
    // Counts and intervals for inspecting individual ray hits.
    pub(crate) lines: w::Buffer,
    pub(crate) spans: w::Buffer,
    evidence: w::Buffer,
    queue: Option<(w::Buffer, w::Buffer)>,
    cells: Option<(w::Buffer, w::Buffer, w::Buffer)>,
    bricks: Option<(w::Buffer, w::Buffer)>,
    target: w::TextureView,
    /// Bytes in temporary buffers and attachments, including reused capacity.
    /// Excludes uniforms and diagnostic copies.
    pub scratch: u64,
    next: usize,
}

impl Painting {
    pub fn completed_views(&self) -> usize {
        self.next
    }
    /// The original mesh. Use [`Self::snapshot`] to see the painted texture.
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }
    pub(crate) fn evidence(&self) -> &w::Buffer {
        &self.evidence
    }
    /// Settings for combining views without the original texture. Advance at least once first.
    pub(crate) fn last_planes(&self) -> impl Pod + use<> {
        let mut last = self.planes[self.next - 1];
        last.use_prior = 0;
        [last; 7]
    }

    fn bind(
        &self,
        layout: w::BindGroupLayout,
        ids: &[u32],
        plane: &w::Buffer,
        output: Option<&w::TextureView>,
        audit: Option<&w::Buffer>,
    ) -> w::BindGroup {
        let geom = self.mesh.geometry();
        group(&self.d, layout, ids, |id| {
            let b = match id {
                0 => &self.mesh.grid,
                1..=3 => &self.inputs[(id - 1) as usize],
                4 => &self.placements,
                16 => plane,
                17 => &geom.positions,
                18 => &geom.charts,
                19 => &self.lines,
                20 => &self.spans,
                21 => &self.stats,
                22 | 23 => &self.cells.as_ref().unwrap().0,
                24 => &self.bricks.as_ref().unwrap().0,
                25 => &self.bricks.as_ref().unwrap().1,
                26 => &self.cells.as_ref().unwrap().2,
                27 => &self.evidence,
                28 => return w::BindingResource::TextureView(&geom.material),
                29 | 30 => return w::BindingResource::TextureView(output.unwrap()),
                31 => audit.unwrap(),

                32 => &self.queue.as_ref().unwrap().0,
                33 => &self.queue.as_ref().unwrap().1,
                _ => unreachable!(),
            };
            b.as_entire_binding()
        })
    }
    fn compute(
        &self,
        e: &mut w::CommandEncoder,
        name: &str,
        plane: &w::Buffer,
        size: Option<UVec2>,
        output: Option<&w::TextureView>,
        audit: Option<&w::Buffer>,
    ) {
        let k = &self.painter.kernels[KERNELS.iter().position(|x| x.0 == name).unwrap()];
        let group = self.bind(
            k.pipeline.get_bind_group_layout(0),
            k.bindings,
            plane,
            output,
            audit,
        );
        let mut p = e.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some(name),
            timestamp_writes: self.probe.as_ref().and_then(|p| p.stamp(name, self.next)),
        });
        p.set_pipeline(&k.pipeline);
        p.set_bind_group(0, &group, &[]);
        if let Some(sz) = size {
            let depth = if matches!(name, "pair_hits" | "bin_instances" | "queue_rays") {
                self.layers as u32
            } else {
                1
            };
            p.dispatch_workgroups(sz.x, sz.y, depth);
        } else {
            p.dispatch_workgroups_indirect(self.mesh.commands(), 32);
        }
    }
    fn raster(&self, e: &mut w::CommandEncoder, infos: &[Plane], cells: bool) {
        let (pipeline, ids): (_, &[u32]) = if cells {
            (&self.painter.splats, &[0, 1, 2, 3, 16, 19, 20, 21, 23, 26])
        } else {
            (&self.painter.crossings, &[0, 16, 17, 18, 19, 20])
        };

        let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
            label: Some(if cells {
                "cell plates"
            } else {
                "mesh crossings"
            }),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &self.target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::TRANSPARENT),
                    store: w::StoreOp::Discard,
                },
            })],
            ..Default::default()
        });
        for info in infos {
            let size = info.size;
            let plane = uniform(&self.d, &[*info; 7]);
            let group = self.bind(pipeline.get_bind_group_layout(0), ids, &plane, None, None);
            pass.set_viewport(0., 0., size.x as f32, size.y as f32, 0., 1.);
            pass.set_scissor_rect(0, 0, size.x, size.y);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            if cells {
                pass.draw_indirect(&self.cells.as_ref().unwrap().1, 0);
            } else {
                let stream = self.mesh.geometry();
                pass.set_index_buffer(stream.indices.slice(..), w::IndexFormat::Uint32);
                pass.draw_indexed_indirect(self.mesh.commands(), 0);
            }
        }
    }

    /// Records one view and returns the total recorded so far. Submit in order because
    /// views reuse temporary storage. After Z, X, Y and four diagonals, further calls fail.
    pub fn advance(&mut self, e: &mut w::CommandEncoder) -> Result<u32> {
        self.advance_batch(e, 1)
    }
    /// Records up to `limit` consecutive views that fit in the workspace. Returns the
    /// cumulative view count. A zero limit or no remaining views returns an error.
    pub fn advance_batch(&mut self, e: &mut w::CommandEncoder, limit: usize) -> Result<u32> {
        ensure!(self.next < 7 && limit > 0, "no projection to paint");
        self.layers = limit.min(self.batch).min(7 - self.next);
        let mut batch = [self.planes[self.next]; 7];
        let mut pixels = 0u64;
        let mut bins = 0;
        let mut size = UVec2::ZERO;
        for (i, info) in batch.iter_mut().take(self.layers).enumerate() {
            *info = self.planes[self.next + i];
            info.base = pixels as u32;
            info.bin_offset = bins;
            size = size.max(info.size);
            pixels += u64::from(info.size.element_product());
            bins += ((info.size + 7) / 8).element_product();
        }
        for info in &mut batch[..self.layers] {
            info.layers = self.layers as u32;
            info.pixels = pixels as u32;
        }
        self.planes[self.next + self.layers - 1] = batch[self.layers - 1];
        let plane = uniform(&self.d, &batch);
        let groups = Some((size + 7) / 8);
        let placements = Some(UVec2::new(self.mesh.tile.count, 1));
        let run = |e: &mut w::CommandEncoder, name: &str, size| {
            self.compute(e, name, &plane, size, None, None)
        };
        if self.next == 0 {
            e.clear_buffer(&self.stats, 0, None);
            e.copy_buffer_to_buffer(self.mesh.commands(), 20, &self.stats, 16, 4);
            if let Some((_, draw, _)) = &self.cells {
                run(e, "compact_cells", placements);
                run(e, "draw_args", Some(UVec2::ONE));
                e.copy_buffer_to_buffer(&self.stats, 0, draw, 0, 16);
            }
        }
        if matches!(self.source, Source::Queue | Source::Trace) {
            e.clear_buffer(&self.placements, 0, None);
            run(
                e,
                "bin_instances",
                Some(UVec2::new(self.mesh.tile.count.div_ceil(64), 1)),
            );
        }
        e.clear_buffer(&self.lines, 0, Some(4 * pixels));
        self.raster(e, &batch[..self.layers], false);
        if self.source != Source::Queue {
            run(e, "pair_hits", groups);
        }
        match self.source {
            Source::Trace | Source::Queue => {
                if let Some((heads, _)) = &self.queue {
                    e.clear_buffer(heads, 0, Some(8));
                    run(e, "queue_rays", groups);
                    let lanes = Some(UVec2::new((pixels as u32).div_ceil(64), 1));
                    run(e, "trace_jobs", lanes);
                    if self.count_jobs {
                        run(e, "count_jobs", lanes);
                    }
                    run(e, "merge_jobs", lanes);
                } else {
                    run(e, "trace_source", groups);
                }
            }
            Source::Cells => {
                e.clear_buffer(&self.cells.as_ref().unwrap().2, 0, Some(16 * 40 * pixels));
                self.raster(e, &batch[..self.layers], true);
                run(e, "resolve_cells", groups);
                run(e, "repair_cells", groups);
            }
            Source::Bricks => {
                e.clear_buffer(&self.bricks.as_ref().unwrap().0, 0, None);
                run(e, "bin_bricks", placements);
                run(e, "brick_source", groups);
                run(e, "repair_bins", groups);
            }
        }
        run(e, "gather_view", None);
        self.next += self.layers;
        Ok(self.next as u32)
    }
    /// GPU counters in groups of eight `u32` words. The first group holds the cell
    /// draw command, face count, cell overflow, numeric overflow and padding.
    ///
    /// With [`Source::Queue`], word 2 counts queue retries. When
    /// [`Settings::count_jobs`] is enabled, word 0 counts queued rays and
    /// word 1 counts those that hit material. Check that word 2 is zero
    /// before using these totals. Both omit batches that overflowed the queue.
    ///
    /// Each view then has eight `u32` counts for nonempty lines,
    /// crossing overflow, ambiguities, spans, bin overflows, missed taps
    /// (per texel), observed zeros and texels still unseen.
    pub fn counters(&self) -> &w::Buffer {
        &self.stats
    }
    /// Records a coverage check after at least one view, otherwise returns an error.
    /// Each sample yields four floats in order, full coverage, owned coverage,
    /// summed absolute interval error and peak interval error.
    pub fn audit(&self, e: &mut w::CommandEncoder) -> Result<w::Buffer> {
        ensure!(self.next > 0, "nothing painted");
        let info = self.planes[self.next - 1];
        let b = self.d.create_buffer(&w::BufferDescriptor {
            label: Some("source audit"),
            size: 16 * u64::from(info.size.element_product()),
            usage: w::BufferUsages::COPY_SRC | w::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        self.compute(
            e,
            "validate_source",
            &uniform(&self.d, &[info; 7]),
            Some((info.size + 7) / 8),
            None,
            Some(&b),
        );
        Ok(b)
    }

    /// Returns a mesh with its own texture that later views leave unchanged.
    /// Requires at least one view for [`Fit::Axes`], four for [`Fit::Partial`] or
    /// seven for [`Fit::Quadratic`]. Requesting more views than recorded or setting
    /// `prior` without an initial texture returns an error.
    pub fn snapshot(&self, e: &mut w::CommandEncoder, fit: Fit, prior: bool) -> Result<Mesh> {
        ensure!(self.next > 0, "nothing painted");
        let rich = fit != Fit::Axes;
        ensure!(
            fit != Fit::Partial || self.next >= 4,
            "partial fit needs an oblique projection"
        );
        ensure!(
            fit != Fit::Quadratic || self.next == 7,
            "cross terms require all seven projections"
        );
        let mut info = self.planes[self.next - 1];
        info.use_prior = u32::from(prior);
        ensure!(!prior || self.has_prior, "direct charts were skipped");
        let mesh = &self.mesh;
        let mut net = mesh.draw.clone();
        let geom = &mut net.geometry;
        let dim = mesh.atlas_size;
        let format = if rich {
            w::TextureFormat::Rgba32Uint
        } else {
            w::TextureFormat::Rg32Uint
        };
        let out = texture(
            &self.d,
            dim,
            format,
            w::TextureUsages::STORAGE_BINDING
                | w::TextureUsages::TEXTURE_BINDING
                | w::TextureUsages::COPY_SRC,
        );
        self.compute(
            e,
            if rich { "fit_full" } else { "fit_axes" },
            &uniform(&self.d, &[info; 7]),
            None,
            Some(&out),
            None,
        );
        geom.material = out;
        net.group = group(
            &self.d,
            net.pipeline.get_bind_group_layout(0),
            &[0, 1, 2, 3, 4],
            |id| match id {
                0 => self.camera.as_entire_binding(),
                1 => mesh.grid.as_entire_binding(),
                2 => geom.positions.as_entire_binding(),
                3 => geom.charts.as_entire_binding(),
                4 => w::BindingResource::TextureView(&geom.material),
                _ => unreachable!(),
            },
        );
        let extra = if rich {
            8 * u64::from(dim.element_product())
        } else {
            0
        };
        Ok(Mesh {
            draw: net,
            control: mesh.control.clone(),
            grid: mesh.grid.clone(),
            tile: mesh.tile,
            quality: mesh.quality,
            inward: true,
            atlas_size: dim,
            bytes: Bytes {
                display: mesh.bytes.display + extra,
                scratch: self.scratch,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_planes_cover_translated_reflected_tiles() {
        assert_eq!(size_of::<Plane>(), 112);
        let rotation = Mat3::from_cols(Vec3::X, Vec3::Z, Vec3::Y);
        let extent = Vec3::new(35.75, 11.3, 7.);
        let tile = Tile {
            world_from_tile: Mat4::from_mat3_translation(rotation, Vec3::new(31.2, -9., 17.4)),
            extent,
            cells: UVec3::splat(16),
            first: 0,
            count: 1,
            seed: 0,
            fade: 0,
        };
        let adjacent = Tile {
            world_from_tile: tile.world_from_tile * Mat4::from_translation(extent.x * Vec3::X),
            ..tile
        };
        for j in 0..7 {
            let p = Plane::new(tile, Settings::default(), j);
            let q = Plane::new(adjacent, Settings::default(), j);
            let eye = p.eye.truncate();
            assert!(p.u.truncate().cross(p.v.truncate()).abs_diff_eq(eye, 1e-6));
            let delta = q.origin.truncate() + extent.x * Vec3::X - p.origin.truncate();
            for (axis, limit) in [(p.u.truncate(), p.size.x), (p.v.truncate(), p.size.y)] {
                let steps = delta.dot(axis) / p.origin.w;
                assert!((steps - steps.round()).abs() < 0.0001);
                for i in 0u32..8 {
                    let xyz = UVec3::new(i, i >> 1, i >> 2) & UVec3::ONE;
                    let point = xyz.as_vec3() * extent - p.origin.truncate();
                    let pixel = point.dot(axis) / p.origin.w + 0.5;
                    assert!(pixel >= 0.99 && pixel <= limit as f32 - 0.99);
                    assert!(point.dot(eye) < 0.);
                }
            }
        }
    }
}

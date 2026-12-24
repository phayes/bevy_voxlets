//! Bake a group of voxel models into one far mesh and draw it on the GPU.
//! Supply the input buffers and submit commands in the order you record them.
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, UVec3, Vec3, Vec4};
use wgpu as w;

const BAKE: &str = include_str!(concat!(env!("OUT_DIR"), "/proxy_bake.wgsl"));
/// Bevy deferred prepass shader for a far mesh before simplification.
pub const DEFERRED_DRAW: &str = include_str!(concat!(env!("OUT_DIR"), "/proxy_deferred.wgsl"));
const DRAW: &str = include_str!(concat!(env!("OUT_DIR"), "/proxy_draw.wgsl"));

/// Input storage buffers for a far mesh. Bind each buffer in full and keep all
/// three unchanged until the job finishes.
#[derive(Clone, Copy)]
pub struct Resident<'a> {
    /// One 256-byte `scene::Instance` per placement, including its inverse transform.
    pub instances: &'a w::Buffer,
    /// Voxel data in the original or packed format selected when creating the renderer.
    pub blocks: &'a w::Buffer,
    /// Pairs of `u32` values. Each placement points to a `(start, count)` header
    /// for a list of `(word offset, relative mip shift)` pairs, finest first.
    /// Placements can share a list.
    /// The coarsest pair can link to a shared [`bounds`] record in this
    /// buffer via [`bounds::with_record`].
    pub levels: &'a w::Buffer,
}

#[derive(Clone, Copy)]
pub struct Tile {
    pub world_from_tile: Mat4,
    pub extent: Vec3,
    pub cells: UVec3,
    pub first: u32,
    pub count: u32,
    pub seed: u32,
    pub fade: u32,
}
#[derive(Clone, Copy)]
pub struct Quality {
    pub chart_side: u32,
    pub bin_capacity: u32,
    pub quad_budget: u32,
    pub threshold: f32,
    pub pixels_per_unit: f32,
    pub max_patch_error: f32,
}
#[derive(Clone, Copy)]
pub struct Target {
    pub color: w::TextureFormat,
    pub depth: w::TextureFormat,
    pub reverse_z: bool,
    pub samples: u32,
}
#[derive(Clone, Copy)]
pub struct View {
    pub clip_from_world: Mat4,
    pub viewport: Vec4,
    pub toward_sun: Vec3,
    pub ambient: f32,
    pub phase: u32,
    pub pixel_shift: u32,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Grid {
    world: Mat4,
    local: Mat4,
    dims: UVec3,
    _pad: u32,
    span: Vec3,
    threshold: f32,
    first: u32,
    count: u32,
    capacity: u32,
    budget: u32,
    side: u32,
    width: u32,
    seed: u32,
    fade: u32,
    pixels: f32,
    error: f32,
    handedness: f32,
    pad: f32,
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Camera {
    clip: Mat4,
    inverse: Mat4,
    viewport: Vec4,
    grid: Vec4,
    sun: Vec4,
    sampling: [u32; 4],
}

impl View {
    fn camera(self, reverse: bool) -> Result<Camera> {
        let clip = self.clip_from_world;
        let inv = clip.inverse();
        let sun = self.toward_sun.normalize_or_zero();
        let (near, far) = if reverse { (1., 0.) } else { (0., 1.) };
        let w = inv.row(3);
        let min_w = |z: f32| w.w + w.z * z - w.x.abs() - w.y.abs();
        ensure!(
            clip.is_finite()
                && inv.is_finite()
                && min_w(near) > 0.
                && min_w(far) >= 0.
                && self.viewport.is_finite()
                && self.viewport.z > 0.
                && self.viewport.w > 0.
                && sun.is_normalized()
                && (0.0..=1.).contains(&self.ambient),
            "invalid proxy view"
        );
        Ok(Camera {
            clip,
            inverse: inv,
            viewport: self.viewport,
            grid: Vec4::new(0., 0., near, far),
            sun: sun.extend(self.ambient),
            sampling: [
                self.phase,
                self.pixel_shift,
                u32::from((clip.determinant() > 0.) != reverse),
                0,
            ],
        })
    }
}

struct Kernel {
    pipeline: w::ComputePipeline,
    bindings: &'static [u32],
}

/// GPU timestamps for one bake. Enable timestamp queries on the device.
/// Detailed timing also covers mesh publication and the seven views.
#[derive(Clone)]
pub struct BakeProbe {
    pub set: w::QuerySet,
    detailed: bool,
    // Start the second submission at this view. A value of 1 gives each view its own submission.
    slice: usize,
}
impl BakeProbe {
    pub fn new(d: &w::Device, detailed: bool) -> Self {
        let set = d.create_query_set(&w::QuerySetDescriptor {
            label: Some("Bake pass timestamps"),
            ty: w::QueryType::Timestamp,
            count: if detailed { 20 } else { 4 },
        });
        Self {
            set,
            detailed,
            slice: 0,
        }
    }
    /// For direct tracing, time hit pairing, placement binning and tracing in each view.
    pub fn projections(d: &w::Device) -> Self {
        let set = d.create_query_set(&w::QuerySetDescriptor {
            label: Some("Seven projections"),
            ty: w::QueryType::Timestamp,
            count: 62,
        });
        Self {
            set,
            detailed: true,
            slice: 0,
        }
    }
    /// Time a queued bake. All seven views must fit in one batch.
    /// Read the timestamp pairs in [`Self::QUEUE_STAGES`] order.
    pub fn queued(d: &w::Device) -> Self {
        let set = d.create_query_set(&w::QuerySetDescriptor {
            label: Some("Queued projection stages"),
            ty: w::QueryType::Timestamp,
            count: 2 * Self::QUEUE_STAGES.len() as u32,
        });
        Self {
            set,
            detailed: true,
            slice: 0,
        }
    }
    /// Each stage uses two consecutive queries in this order, start then end.
    pub const QUEUE_STAGES: [&str; 9] = [
        "bin_children",
        "support",
        "publish",
        "bin_instances",
        "queue_rays",
        "trace_jobs",
        "merge_jobs",
        "gather_view",
        "fit_full",
    ];
    /// Time the first and last passes of each submission. Set `one_at_a_time` for
    /// one view per submission. Otherwise split after three views. Resolve all four
    /// queries after each submission before reusing them.
    pub fn sliced(d: &w::Device, one_at_a_time: bool) -> Self {
        Self {
            slice: if one_at_a_time { 1 } else { 3 },
            ..Self::new(d, false)
        }
    }
    fn stamp(&self, pass: &str, view: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        let stages = Self::QUEUE_STAGES;
        let index = match pass {
            _ if self.set.count() == 2 * stages.len() as u32 => {
                2 * stages.iter().position(|&s| s == pass)? as u32
            }
            "bin_children" => 0,
            "publish" if self.detailed => 2,
            "gather_view" if self.detailed => 4 + 2 * view as u32,
            "pair_hits" if self.set.count() == 62 => 18 + view as u32 * 2,
            "bin_instances" if self.set.count() == 62 => 32 + view as u32 * 2,
            "trace_source" if self.set.count() == 62 => 46 + view as u32 * 2,
            "bin_instances" if view != 0 && (self.slice == 1 || self.slice == 3 && view == 3) => 0,
            "gather_view" if self.slice == 1 && view != 2 && view != 6 => 2,
            "fit_axes" | "fit_full" => self.set.count() - 2,
            _ => return None,
        };
        Some(w::ComputePassTimestampWrites {
            query_set: &self.set,
            beginning_of_pass_write_index: Some(index),
            end_of_pass_write_index: Some(index + 1),
        })
    }
}

/// Reuse a renderer for tiles with the same device, voxel format and render target.
/// Changing the camera affects all of its tiles.
pub struct Renderer {
    pub probe: Option<BakeProbe>,
    kernels: Vec<Kernel>,
    pipeline: w::RenderPipeline,
    camera: w::Buffer,
    reverse: bool,
}
const KERNELS: [(&str, &[u32]); 13] = [
    ("bin_children", &[0, 1, 2, 4, 8]),
    ("support", &[0, 1, 2, 3, 4, 5, 8]),
    ("net_points", &[0, 5, 6, 13, 14, 15]),
    ("allocate", &[0, 5, 7, 8, 12]),
    ("prepare_maps", &[0, 5, 8]),
    ("charts", &[0, 1, 2, 3, 4, 5, 7, 10]),
    ("emit", &[0, 6, 7, 8, 9, 11, 12]),
    ("publish", &[8]),
    ("simplify", &[0, 6, 7, 8, 9, 11, 12]),
    ("distances", &[0, 5, 13]),
    ("guard_faces", &[0, 5, 6, 14, 15]),
    ("apply_points", &[0, 6, 14, 15]),
    ("inward_charts", &[0, 1, 2, 3, 4, 5, 6, 7, 10]),
];
impl Renderer {
    pub fn new(d: &w::Device, target: Target, packed: bool, view: View) -> Result<Self> {
        ensure!(matches!(target.samples, 1 | 4), "use 1 or 4 samples");
        let camera = uniform(d, &view.camera(target.reverse_z)?);
        let shader = |name, src: &'static str| {
            d.create_shader_module(w::ShaderModuleDescriptor {
                label: Some(name),
                source: w::ShaderSource::Wgsl(src.into()),
            })
        };
        let compute = shader("Voxlets proxy bake", BAKE);
        let draw = shader("Voxlets proxy draw", DRAW);
        let constants = [("2", f64::from(packed)), ("3", f64::from(packed))];
        let kernels = KERNELS
            .iter()
            .map(|&(name, bindings)| {
                let pipeline = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &compute,
                    entry_point: Some(name),
                    compilation_options: w::PipelineCompilationOptions {
                        constants: if bindings.contains(&3) {
                            &constants
                        } else {
                            &[]
                        },
                        ..Default::default()
                    },
                    cache: None,
                });
                Kernel { pipeline, bindings }
            })
            .collect();
        let pipeline = {
            let name = "net_vertex";
            d.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(name),
                layout: None,
                vertex: w::VertexState {
                    module: &draw,
                    entry_point: Some(name),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(w::FragmentState {
                    module: &draw,
                    entry_point: Some("display"),
                    targets: &[Some(target.color.into())],
                    compilation_options: Default::default(),
                }),
                primitive: Default::default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: target.depth,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(if target.reverse_z {
                        w::CompareFunction::GreaterEqual
                    } else {
                        w::CompareFunction::LessEqual
                    }),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: w::MultisampleState {
                    count: target.samples,
                    ..Default::default()
                },
                multiview_mask: None,
                cache: None,
            })
        };
        Ok(Self {
            probe: None,
            kernels,
            pipeline,
            camera,
            reverse: target.reverse_z,
        })
    }
    pub fn set_view(&self, q: &w::Queue, view: View) -> Result<()> {
        q.write_buffer(
            &self.camera,
            0,
            bytemuck::bytes_of(&view.camera(self.reverse)?),
        );
        Ok(())
    }
}

/// Creates a buffer from a byte slice whose length must be a multiple of four.
///
/// If memory runs out, the device reports an error and the returned buffer is unusable.
pub fn filled(d: &w::Device, label: &str, contents: &[u8], usage: w::BufferUsages) -> w::Buffer {
    let buffer = d.create_buffer(&w::BufferDescriptor {
        label: Some(label),
        size: contents.len() as u64,
        usage,
        mapped_at_creation: true,
    });
    if let Ok(mut range) = buffer.get_mapped_range_mut(..) {
        range.slice(..).copy_from_slice(contents);
    }
    buffer.unmap();
    buffer
}

fn uniform(d: &w::Device, value: &impl Pod) -> w::Buffer {
    let usage = w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST;
    filled(d, "proxy uniforms", bytemuck::bytes_of(value), usage)
}

fn group<'a>(
    d: &w::Device,
    layout: w::BindGroupLayout,
    ids: &[u32],
    resource: impl Fn(u32) -> w::BindingResource<'a>,
) -> w::BindGroup {
    let entries = ids
        .iter()
        .map(|&binding| w::BindGroupEntry {
            binding,
            resource: resource(binding),
        })
        .collect::<Vec<_>>();
    d.create_bind_group(&w::BindGroupDescriptor {
        label: Some("proxy bindings"),
        layout: &layout,
        entries: &entries,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Pending,
    Binned,
    Support,
    Charts,
    Nets,
    Simplified,
}
/// Bytes reserved for drawing and temporary bake work. Includes unused texture
/// space and excludes input buffers and device padding.
#[derive(Clone, Copy, Debug)]
pub struct Bytes {
    pub display: u64,
    pub scratch: u64,
}

struct Pass {
    pipeline: w::ComputePipeline,
    group: w::BindGroup,
    groups: UVec3,
}
#[derive(Clone)]
struct Draw {
    pipeline: w::RenderPipeline,
    group: w::BindGroup,
    geometry: Indexed,
}
/// Far mesh geometry and texture on the GPU. Keep drawing the original models
/// when the indirect instance count is zero.
#[derive(Clone)]
pub struct Indexed {
    /// Grid points in tile coordinates, four floats per point.
    pub positions: w::Buffer,
    /// Three `u32` corner IDs per triangle. Use `net_vertex` to decode them.
    pub indices: w::Buffer,
    /// Four `u32` values per texture patch giving the cell coordinates and face orientation.
    pub charts: w::Buffer,
    pub material: w::TextureView,
}
#[derive(Clone)]
pub struct Mesh {
    draw: Draw,
    control: w::Buffer,
    grid: w::Buffer,
    tile: Tile,
    quality: Quality,
    inward: bool,
    atlas_size: glam::UVec2,
    pub bytes: Bytes,
}
impl Mesh {
    /// Uniform buffer with the tile transform, grid size and texture patch dimensions.
    pub fn grid(&self) -> &w::Buffer {
        &self.grid
    }
    /// The indexed draw command starts at byte 0. The face count, error flags and
    /// accepted patch count follow, then the compute dispatch command at byte 32.
    pub fn commands(&self) -> &w::Buffer {
        &self.control
    }
    pub fn geometry(&self) -> &Indexed {
        &self.draw.geometry
    }

    /// Records a draw using the latest published counts. Draws nothing until the
    /// GPU publishes the first mesh.
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        let draw = &self.draw;
        pass.set_pipeline(&draw.pipeline);
        pass.set_bind_group(0, &draw.group, &[]);
        pass.set_index_buffer(draw.geometry.indices.slice(..), w::IndexFormat::Uint32);
        pass.draw_indexed_indirect(&self.control, 0);
    }
    pub fn set_fade(&self, q: &w::Queue, fade: u32) {
        q.write_buffer(
            &self.grid,
            std::mem::offset_of!(Grid, fade) as u64,
            bytemuck::bytes_of(&fade),
        );
    }
}

pub struct Job {
    probe: Option<BakeProbe>,
    skip_charts: bool,
    passes: Vec<Pass>,
    bins: w::Buffer,
    bin_header_bytes: u64,
    mesh: Mesh,
    stage: Stage,
}
impl Job {
    pub fn stage(&self) -> Stage {
        self.stage
    }
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }
    /// Keeps the current mesh and releases the job's temporary resources.
    /// This skips any remaining stages.
    pub fn finish(self) -> Mesh {
        self.mesh
    }

    /// Records the next stage and returns its name. Submit commands in order.
    /// Pause between calls or drop the job to skip the remaining stages.
    pub fn advance(&mut self, e: &mut w::CommandEncoder) -> Stage {
        let control = &self.mesh.control;
        let (ids, next): (&[usize], Stage) = match self.stage {
            Stage::Pending => {
                e.clear_buffer(&self.bins, 0, Some(self.bin_header_bytes));
                e.clear_buffer(control, 0, None);
                (&[0], Stage::Binned)
            }
            Stage::Binned if self.mesh.inward => (&[1, 9, 2, 10, 11], Stage::Support),
            Stage::Binned => (&[1, 2], Stage::Support),
            Stage::Support if self.skip_charts => (&[3, 4], Stage::Charts),
            Stage::Support if self.mesh.inward => (&[3, 4, 12], Stage::Charts),
            Stage::Support => (&[3, 4, 5], Stage::Charts),
            Stage::Charts => (&[6, 7], Stage::Nets),
            Stage::Nets if self.mesh.inward => return Stage::Nets,
            Stage::Nets => {
                // Replace indices in queue order, preserving the instance count.
                // Both meshes use the same texture atlas.
                e.clear_buffer(control, 0, Some(4));
                (&[8, 7], Stage::Simplified)
            }
            Stage::Simplified => return self.stage,
        };
        for &i in ids {
            let stage = &self.passes[i];
            let mut p = e.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some(KERNELS[i].0),
                timestamp_writes: self.probe.as_ref().and_then(|p| p.stamp(KERNELS[i].0, 0)),
            });
            p.set_pipeline(&stage.pipeline);
            p.set_bind_group(0, &stage.group, &[]);
            if matches!(KERNELS[i].0, "charts" | "inward_charts") {
                p.dispatch_workgroups_indirect(control, 32);
            } else {
                let [x, y, z] = stage.groups.to_array();
                p.dispatch_workgroups(x, y, z);
            }
        }
        self.stage = next;
        next
    }
}

impl Renderer {
    pub fn start(&self, d: &w::Device, input: Resident<'_>, tile: Tile, q: Quality) -> Result<Job> {
        self.start_with(d, input, tile, q, false, false)
    }
    /// Starts a mesh suitable for projection painting. Stop at [`Stage::Nets`].
    /// This job skips simplification.
    pub fn start_inward(
        &self,
        d: &w::Device,
        input: Resident<'_>,
        tile: Tile,
        q: Quality,
    ) -> Result<Job> {
        self.start_with(d, input, tile, q, true, false)
    }
    fn start_with(
        &self,
        d: &w::Device,
        input: Resident<'_>,
        tile: Tile,
        q: Quality,
        inward: bool,
        skip_charts: bool,
    ) -> Result<Job> {
        use w::BufferUsages as B;
        let dims = tile.cells;

        let world = tile.world_from_tile;
        let frame = Mat3::from_mat4(world);
        let limits = d.limits();
        let max = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        ensure!(
            dims.min_element() > 0
                && dims.max_element() <= 512
                && dims % 4 == UVec3::ZERO
                && dims.element_product() <= 1 << 22
                && tile.extent.is_finite()
                && tile.extent.min_element() > 0.,
            "invalid tile dimensions"
        );
        ensure!(
            world.is_finite()
                && world.row(3) == Vec4::W
                && (frame.transpose() * frame).abs_diff_eq(Mat3::IDENTITY, 1e-5)
                && world.inverse().is_finite(),
            "expected a rigid tile frame"
        );
        ensure!(
            (1..=16).contains(&q.chart_side)
                && (1..=4096).contains(&q.bin_capacity)
                && (1..=65535).contains(&q.quad_budget)
                && (0.0..1.).contains(&q.threshold)
                && q.pixels_per_unit.is_finite()
                && q.pixels_per_unit > 0.
                && q.max_patch_error.is_finite()
                && q.max_patch_error >= 0.,
            "invalid proxy settings"
        );
        let end = u64::from(tile.first) + u64::from(tile.count);
        ensure!(
            tile.count > 0
                && tile.count.div_ceil(64) <= limits.max_compute_workgroups_per_dimension
                && end * 256 <= input.instances.size()
                && end * 8 <= input.levels.size()
                && input.blocks.size() >= 4
                && [input.instances, input.blocks, input.levels]
                    .iter()
                    .all(|b| b.usage().contains(B::STORAGE) && b.size() <= max),
            "invalid resident buffer range"
        );
        let width = limits
            .max_texture_dimension_2d
            .min(2048)
            .min(q.quad_budget * q.chart_side * q.chart_side);
        let height = (q.quad_budget * q.chart_side * q.chart_side).div_ceil(width);
        ensure!(
            height <= limits.max_texture_dimension_2d
                && (if inward {
                    (q.quad_budget * q.chart_side * q.chart_side).div_ceil(64)
                } else {
                    q.quad_budget
                }) <= limits.max_compute_workgroups_per_dimension,
            "split this tile for the device"
        );
        let grid = uniform(
            d,
            &Grid {
                world,
                local: world.inverse(),
                dims,
                _pad: 0,
                span: tile.extent,
                threshold: q.threshold,
                first: tile.first,
                count: tile.count,
                capacity: q.bin_capacity,
                budget: q.quad_budget,
                side: q.chart_side,
                width,
                seed: tile.seed,
                fade: tile.fade,
                pixels: q.pixels_per_unit,
                error: q.max_patch_error,
                handedness: frame.determinant(),
                pad: if inward { 1. } else { 0. },
            },
        );
        let alloc = |name: &'static str, size: u64, extra| -> Result<w::Buffer> {
            ensure!(
                size <= max,
                "split this tile, {name} exceeds the storage binding limit"
            );
            Ok(d.create_buffer(&w::BufferDescriptor {
                label: Some(name),
                size,
                usage: B::STORAGE | extra,
                mapped_at_creation: false,
            }))
        };
        let map = |width, height| {
            let texture = d.create_texture(&w::TextureDescriptor {
                label: Some("proxy material"),
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format: w::TextureFormat::Rg32Uint,
                usage: w::TextureUsages::TEXTURE_BINDING
                    | w::TextureUsages::STORAGE_BINDING
                    | w::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            texture.create_view(&Default::default())
        };
        let n = u64::from(dims.element_product());
        let cols = u64::from(dims.x * dims.y + dims.y * dims.z + dims.z * dims.x);
        let cap = u64::from(q.quad_budget);
        let bins = alloc(
            "axis bins",
            4 * cols * (u64::from(q.bin_capacity) + 1),
            B::COPY_DST,
        )?;
        let mask = alloc("support", 4 * n + 4, B::empty())?;
        let v = u64::from((dims + UVec3::ONE).element_product());
        let delta = alloc(
            "crossing distances",
            if inward { 4 * n } else { 4 },
            B::empty(),
        )?;
        let trial = alloc(
            "candidate positions",
            if inward { 16 * v } else { 16 },
            B::empty(),
        )?;
        let locked = alloc("fold vetoes", if inward { 4 * v } else { 4 }, B::empty())?;
        let pages = alloc("active patches", 8 * 6 * (n / 16), B::empty())?;
        let control = alloc(
            "GPU publication",
            64,
            B::INDIRECT | B::COPY_DST | B::COPY_SRC,
        )?;
        let points = alloc(
            "net positions",
            16 * u64::from((dims + UVec3::ONE).element_product()),
            B::COPY_SRC,
        )?;
        let quads = alloc("chart descriptors", 16 * cap, B::COPY_SRC)?;
        let indices = alloc("net triangles", 24 * cap, B::INDEX)?;
        let atlas = if skip_charts {
            map(1, 1)
        } else {
            map(width, height)
        };
        let bytes = Bytes {
            display: [&grid, &control, &points, &quads, &indices]
                .iter()
                .map(|b| b.size())
                .sum::<u64>()
                + 8 * u64::from(width) * u64::from(height),
            scratch: bins.size()
                + mask.size()
                + pages.size()
                + delta.size()
                + trial.size()
                + locked.size(),
        };
        let one = UVec3::ONE;
        let patch = UVec3::new((dims.element_product() / 16).div_ceil(64), 6, 1);
        let groups = [
            UVec3::new(tile.count.div_ceil(64), 1, 1),
            dims / 4,
            dims / 4 + one,
            patch,
            one,
            one,
            patch,
            one,
            patch,
            dims / 4,
            dims / 4,
            dims / 4 + one,
            one,
        ];
        let passes = self
            .kernels
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let group = group(d, k.pipeline.get_bind_group_layout(0), k.bindings, |id| {
                    let buf = match id {
                        0 => &grid,
                        1 => input.levels,
                        2 => input.instances,
                        3 => input.blocks,
                        4 => &bins,
                        5 => &mask,
                        6 => &points,
                        7 => &quads,
                        8 => &control,
                        9 => &indices,
                        10 | 11 => return w::BindingResource::TextureView(&atlas),
                        12 => &pages,
                        13 => &delta,
                        14 => &trial,
                        15 => &locked,
                        _ => unreachable!(),
                    };
                    buf.as_entire_binding()
                });
                Pass {
                    group,
                    pipeline: k.pipeline.clone(),
                    groups: groups[i],
                }
            })
            .collect();
        let pipeline = self.pipeline.clone();
        let group = group(
            d,
            pipeline.get_bind_group_layout(0),
            &[0, 1, 2, 3, 4],
            |id| match id {
                0 => self.camera.as_entire_binding(),
                1 => grid.as_entire_binding(),
                2 => points.as_entire_binding(),
                3 => quads.as_entire_binding(),
                4 => w::BindingResource::TextureView(&atlas),
                _ => unreachable!(),
            },
        );
        let draw = Draw {
            pipeline,
            group,
            geometry: Indexed {
                indices,
                positions: points,
                charts: quads,
                material: atlas,
            },
        };
        Ok(Job {
            probe: self.probe.clone(),
            skip_charts,
            passes,
            bins,
            bin_header_bytes: 4 * cols,
            mesh: Mesh {
                draw,
                control,
                grid,
                tile,
                quality: q,
                inward,
                atlas_size: glam::UVec2::new(width, height),
                bytes,
            },
            stage: Stage::Pending,
        })
    }
}

pub mod bounds;
pub mod capture;
pub mod paint;
mod vertices;
pub use vertices::{ColoredMesh, Colorer, Numbered, PACKED, VALUES};
#[cfg(test)]
mod tests;

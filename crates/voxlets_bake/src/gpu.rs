//! Bakes voxels on the GPU. Triangles, textures and voxels stay there, and only totals
//! come back to the CPU.
use super::*;
use anyhow::Context;
use std::{
    ops::Range,
    sync::{Arc, OnceLock},
};
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

mod field;
mod job;
mod rays;
mod readback;
mod scene;
mod tree;
pub use field::{GpuLevel, GpuVoxels, VoxelCopy};
pub use job::GpuBake;
pub use readback::{Readback, wait_for};
pub use scene::{GpuInput, GpuMaterial, GpuMesh, GpuScene};

/// The most triangles that a cell lists before its rays search the whole scene.
const CAP: u32 = 32;
const REJECTED: &str = "the GPU rejected the bake commands";

/// Bakes 3D models into voxels on the GPU. Create one and reuse it, because it compiles
/// shaders. Clones share the same shaders.
#[derive(Clone)]
pub struct GpuBaker(Arc<Shared>);

struct Shared {
    device: w::Device,
    queue: w::Queue,
    /// Shaders that trace rays in hardware.
    rays: Option<Tracing>,
    /// Shaders that search the trees themselves. With hardware rays, only scenes too
    /// large for those need them.
    compute: OnceLock<Tracing>,
    trees: OnceLock<tree::Builder>,
    packing: field::Pipelines,
    encoder: OnceLock<field::Encoder>,
}

/// Shaders that look for triangles.
struct Tracing {
    mark_blocks: w::ComputePipeline,
    mark: w::ComputePipeline,
    prepare_cells: w::ComputePipeline,
    bake: w::ComputePipeline,
    calibrate: w::ComputePipeline,
}

impl Tracing {
    fn new(device: &w::Device, shader: &'static str) -> Self {
        let pipeline = compile(device, "Voxlets bake", shader);
        let cap = [("0", f64::from(CAP))];
        Self {
            mark_blocks: pipeline("mark_blocks", &[]),
            mark: pipeline("mark", &[]),
            prepare_cells: pipeline("prepare_cells", &cap),
            bake: pipeline("bake", &cap),
            calibrate: pipeline("calibrate", &[]),
        }
    }
}

/// Returns a function that makes a pipeline from an entry point and its constants.
fn compile(
    device: &w::Device,
    label: &'static str,
    shader: &'static str,
) -> impl Fn(&str, &[(&str, f64)]) -> w::ComputePipeline {
    let module = device.create_shader_module(w::ShaderModuleDescriptor {
        label: Some(label),
        source: w::ShaderSource::Wgsl(shader.into()),
    });
    move |entry, constants| {
        device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: w::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        })
    }
}

type Entry<'a> = (u32, w::BindingResource<'a>);

/// The most workgroups in one direction of a dispatch.
const MOST_GROUPS: u32 = 65535;

/// Divides a number of items into ranges with at most `most` in each.
fn ranges(total: u32, most: u32) -> impl Iterator<Item = Range<u32>> {
    (0..total)
        .step_by(most as usize)
        .map(move |start| start..total.min(start.saturating_add(most)))
}

impl GpuBaker {
    /// Creates a baker that uses this device and queue.
    ///
    /// It traces rays in hardware if the device was created with the
    /// `EXPERIMENTAL_RAY_QUERY` feature and the adapter's limits for acceleration
    /// structures. Otherwise it uses compute shaders.
    ///
    /// Returns an error if the device was created with compute limits below wgpu's
    /// defaults. Smaller buffer sizes are fine, but allow only smaller models.
    pub fn new(device: &w::Device, queue: &w::Queue) -> Result<Self> {
        let limits = device.limits();
        ensure!(
            limits.max_compute_workgroup_storage_size >= 16384
                && limits.min_uniform_buffer_offset_alignment <= 256,
            "baking needs 16384 bytes of workgroup storage and uniform offsets of 256 bytes"
        );
        ensure!(
            limits.max_storage_buffers_per_shader_stage >= 8
                && limits.max_compute_invocations_per_workgroup >= 256
                && limits.max_compute_workgroup_size_x >= 256
                && limits.max_compute_workgroups_per_dimension >= MOST_GROUPS,
            "baking needs eight storage buffers per shader, 256 threads per workgroup \
             and {MOST_GROUPS} workgroups per dimension"
        );
        let rays =
            rays::supported(device).then(|| Tracing::new(device, voxlets_shaders::BAKE_RAYS));
        let shared = Shared {
            packing: field::Pipelines::new(device),
            device: device.clone(),
            queue: queue.clone(),
            rays,
            compute: OnceLock::new(),
            trees: OnceLock::new(),
            encoder: OnceLock::new(),
        };
        if shared.rays.is_none() {
            shared.compute();
        }
        Ok(Self(Arc::new(shared)))
    }

    /// Returns settings for a device that can bake the largest models this adapter allows.
    /// Create the device with them, then pass it to [`GpuBaker::new`].
    ///
    /// With `ray_tracing`, the device traces rays in hardware if the adapter can. This
    /// turns on an experimental part of wgpu, which may have bugs.
    pub fn device_options(adapter: &w::Adapter, ray_tracing: bool) -> w::DeviceDescriptor<'static> {
        let supported = adapter.limits();
        let mut options = w::DeviceDescriptor {
            required_limits: w::Limits {
                max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
                max_buffer_size: supported.max_buffer_size,
                ..Default::default()
            },
            ..Default::default()
        };
        // Ray queries need both the feature and the adapter's limits for ray tracing scenes.
        let rays = w::Features::EXPERIMENTAL_RAY_QUERY;
        if ray_tracing && adapter.features().contains(rays) {
            options.required_features |= rays;
            options.required_limits = options
                .required_limits
                .using_acceleration_structure_values(supported);
            // SAFETY: The caller asked for ray tracing, and the baker builds every scene
            // it traces.
            options.experimental_features = unsafe { w::ExperimentalFeatures::enabled() };
        }
        options
    }

    /// Returns whether hardware ray tracing is enabled. A model too large
    /// for the ray tracing format still uses the compute shader.
    pub fn uses_ray_tracing(&self) -> bool {
        self.0.rays.is_some()
    }

    /// Bakes a model from the CPU at every edge length, finest first, and waits for the
    /// result. Each edge must be twice the one before.
    pub fn bake(&self, source: &Prepared, edges: &[f32], s: Settings) -> Result<Voxels> {
        let field = self.start(&self.upload(source)?, edges, s)?.finish()?;
        field.read(self, source.source_key(edges, s))
    }

    /// Bakes a model from the CPU on one grid, and waits for the result.
    pub fn level(&self, source: &Prepared, grid: Grid, s: Settings) -> Result<Level> {
        let job = self.start_on(&self.upload(source)?, vec![grid], s)?;
        let field = job.finish()?.read(self, [0; 16])?;
        Ok(field.levels()[0].clone())
    }

    /// Starts baking at every edge length, finest first. Each edge must be twice the one
    /// before. Call [`GpuBake::advance`] each frame to continue, or [`GpuBake::finish`] to
    /// wait for the result.
    pub fn start(&self, scene: &GpuScene, edges: &[f32], s: Settings) -> Result<GpuBake> {
        self.start_on(scene, aligned_grids(scene.0.bounds, edges)?, s)
    }
}

impl Shared {
    /// Returns the size of the largest storage buffer that the device allows.
    fn largest(&self) -> u64 {
        let limits = self.device.limits();
        limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
    }

    /// Creates a buffer after checking that the device allows its size.
    fn empty(&self, name: &str, size: u64, usage: U) -> Result<w::Buffer> {
        let most = self.largest();
        ensure!(
            size <= most,
            "baking this model needs {size} bytes for its {name}, but this device allows {most}. \
             Use larger voxels or split the model into parts"
        );
        Ok(self.device.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets bake"),
            size: size.max(4),
            usage,
            mapped_at_creation: false,
        }))
    }

    /// Queues an upload to a new buffer. The GPU copies the data before running
    /// the next commands submitted to this queue, so callers don't need to wait.
    fn filled<T: Pod>(&self, name: &str, data: &[T], usage: U) -> Result<w::Buffer> {
        let bytes = bytemuck::cast_slice(data);
        // `create_buffer_init` would clear the memory before copying, writing it twice.
        let buffer = self.empty(name, bytes.len() as u64, usage | U::COPY_DST)?;
        self.queue.write_buffer(&buffer, 0, bytes);
        Ok(buffer)
    }

    fn submit(&self, encoder: w::CommandEncoder) -> Result<w::SubmissionIndex> {
        let submission = self.queue.submit([encoder.finish()]);
        submission.context(REJECTED)
    }

    /// Returns the shaders that search the trees themselves, compiling them if necessary.
    fn compute(&self) -> &Tracing {
        self.compute
            .get_or_init(|| Tracing::new(&self.device, voxlets_shaders::BAKE))
    }

    /// Records one shader with its settings in binding 0.
    fn run(
        &self,
        encoder: &mut w::CommandEncoder,
        pipeline: &w::ComputePipeline,
        params: &impl Pod,
        entries: &[Entry],
        groups: u32,
    ) {
        let params = self
            .device
            .create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("Voxlets bake settings"),
                contents: bytemuck::bytes_of(params),
                usage: U::UNIFORM,
            });
        let entries: Vec<_> = std::iter::once((0, params.as_entire_binding()))
            .chain(entries.iter().cloned())
            .map(|(binding, resource)| w::BindGroupEntry { binding, resource })
            .collect();
        let group = self.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets bake"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
}

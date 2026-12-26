//! Bake voxels on the GPU. Use `start` to keep them there or `bake` to read them back.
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
mod scene;
mod tree;
pub use crate::readback::{Readback, wait_for};
pub use field::{GpuLevel, GpuVoxels, VoxelCopy};
pub use job::GpuBake;
pub use scene::{GpuInput, GpuMaterial, GpuMesh, GpuScene};

/// If more triangles overlap a cell, its rays search the whole scene.
const CAP: u32 = 32;
const REJECTED: &str = "the GPU rejected the bake commands";

/// Bakes models into voxels on the GPU. Reuse or clone the baker to share compiled shaders.
#[derive(Clone)]
pub struct GpuBaker(Arc<Shared>);

struct Shared {
    device: w::Device,
    queue: w::Queue,
    /// Hardware ray tracing pipelines, if enabled.
    rays: Option<Tracing>,
    /// Fallback for devices without hardware ray tracing and scenes too large for it.
    compute: OnceLock<Tracing>,
    trees: OnceLock<tree::Builder>,
    packing: field::Pipelines,
    encoder: OnceLock<field::Encoder>,
}

/// Pipelines for finding occupied cells and sampling triangles.
struct Tracing {
    mark_blocks: w::ComputePipeline,
    mark: w::ComputePipeline,
    prepare_cells: w::ComputePipeline,
    bake: w::ComputePipeline,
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
        }
    }
}

/// Loads one shader and returns a pipeline builder for its entry points and constants.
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

/// Maximum workgroups per axis in one dispatch.
const MOST_GROUPS: u32 = 65535;

/// Splits `0..total` into ranges of at most `most` items. Panics if `most` is zero.
fn ranges(total: u32, most: u32) -> impl Iterator<Item = Range<u32>> {
    (0..total)
        .step_by(most as usize)
        .map(move |start| start..total.min(start.saturating_add(most)))
}

impl GpuBaker {
    /// Bake using the same validated plan as the CPU path.
    pub fn bake_plan(&self, plan: &BakePlan) -> Result<Voxels> {
        let (source, edges, settings) = plan.inputs();
        self.bake(source, edges, settings)
    }

    /// Pass a device and its queue. See [`Self::device_options`] for device settings.
    ///
    /// It traces rays in hardware if the device was created with the
    /// `EXPERIMENTAL_RAY_QUERY` feature and the adapter's limits for acceleration
    /// structures. Otherwise it uses compute shaders.
    ///
    /// Returns an error if the device lacks the required compute capacity or buffer
    /// alignment. Smaller buffer limits reduce the largest model you can bake.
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
        let rays = rays::supported(device).then(|| Tracing::new(device, crate::voxels::BAKE_RAYS));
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

    /// Requests the adapter's largest buffers. Use these settings to create the device
    /// and queue for [`GpuBaker::new`].
    ///
    /// Set `ray_tracing` to request hardware ray tracing when available. This enables
    /// experimental wgpu features that may have bugs.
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

    /// Uploads the model and waits for the voxels to return to the CPU.
    /// Pass one to [`MAX_LEVELS`] positive voxel widths in model units, finest first.
    /// Returns an error if any width after the first isn't exactly twice the previous one.
    pub fn bake(&self, source: &Prepared, edges: &[f32], s: Settings) -> Result<Voxels> {
        let field = self.start(&self.upload(source)?, edges, s)?.finish()?;
        field.read(self, source.source_key(edges, s))
    }

    /// Uploads the model, bakes one grid in model coordinates and waits for the CPU copy.
    /// Returns an error for an invalid grid or sampling settings.
    pub fn level(&self, source: &Prepared, grid: Grid, s: Settings) -> Result<Level> {
        let job = self.start_on(&self.upload(source)?, vec![grid], s)?;
        let field = job.finish()?.read(self, [0; 16])?;
        Ok(field.levels()[0].clone())
    }

    /// Starts a bake that keeps the voxels on the GPU. Pass one to [`MAX_LEVELS`] positive
    /// voxel widths in model units, finest first. Each must double or the call fails.
    /// Call [`GpuBake::advance`] each frame or [`GpuBake::finish`] to wait for the result.
    pub fn start(&self, scene: &GpuScene, edges: &[f32], s: Settings) -> Result<GpuBake> {
        self.start_on(scene, aligned_grids(scene.0.bounds, edges)?, s)
    }
}

impl Shared {
    /// Largest buffer in bytes that the device can bind as a single storage buffer.
    fn largest(&self) -> u64 {
        let limits = self.device.limits();
        limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
    }

    /// Returns an error if `size` in bytes exceeds the storage buffer limit.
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

    /// Queues a copy into a new buffer. Commands in the next submission to this queue
    /// can read the data without an extra wait.
    fn filled<T: Pod>(&self, name: &str, data: &[T], usage: U) -> Result<w::Buffer> {
        let bytes = bytemuck::cast_slice(data);
        // Upload directly to avoid clearing the buffer before the copy.
        let buffer = self.empty(name, bytes.len() as u64, usage | U::COPY_DST)?;
        self.queue.write_buffer(&buffer, 0, bytes);
        Ok(buffer)
    }

    fn submit(&self, encoder: w::CommandEncoder) -> Result<w::SubmissionIndex> {
        let submission = self.queue.submit([encoder.finish()]);
        submission.context(REJECTED)
    }

    /// Compiles the fallback search shaders on first use.
    fn compute(&self) -> &Tracing {
        self.compute
            .get_or_init(|| Tracing::new(&self.device, crate::voxels::BAKE))
    }

    /// Records a dispatch along X. Reserve binding 0 for `params`.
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

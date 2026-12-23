//! Blocking offline bake. Use on a worker thread with a native wgpu device.
use super::*;
use std::sync::OnceLock;
use wgpu::{self as w, BufferUsages as U};

mod rays;
mod readback;
mod tree;
pub use readback::Readback;

// Per cell, store id, count, then (placement, face) pairs.
const CAP: u64 = 32;
const WIDTH: u64 = 2 + 2 * CAP;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Params {
    lower: Vec3,
    edge: f32,
    dims: glam::UVec3,
    root: u32,
    count: u32,
    samples: u32,
    seed: u32,
    directional: u32,
}

/// Bakes 3D models into voxels on the GPU. Reuse the baker across models
/// to avoid recompiling shaders. Each bake blocks until the results are ready.
pub struct GpuBaker {
    device: w::Device,
    queue: w::Queue,
    rays: Option<Pipelines>,
    /// With ray tracing enabled, compile the fallback shader only when needed.
    compute: OnceLock<Pipelines>,
    /// Tree shaders compiled on first use and reused across models.
    trees: OnceLock<tree::Builder>,
}

struct Pipelines {
    bake: w::ComputePipeline,
    prepare_cells: w::ComputePipeline,
    calibration: w::ComputePipeline,
}
impl Pipelines {
    fn new(device: &w::Device, shader: &'static str) -> Self {
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets bake"),
            source: w::ShaderSource::Wgsl(shader.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("Voxlets bake"),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: w::PipelineCompilationOptions {
                    constants: if entry == "calibrate" {
                        &[]
                    } else {
                        &[("0", CAP as f64)]
                    },
                    ..Default::default()
                },
                cache: None,
            })
        };
        Self {
            bake: pipeline("bake"),
            prepare_cells: pipeline("prepare_cells"),
            calibration: pipeline("calibrate"),
        }
    }
}

/// GPU data for one model and the shaders selected for that model.
struct Inputs<'a> {
    buffers: Vec<w::Buffer>,
    scene: Option<w::Tlas>,
    pipelines: &'a Pipelines,
}
impl Inputs<'_> {
    fn scene_entry(&self) -> Option<w::BindGroupEntry<'_>> {
        self.scene.as_ref().map(|scene| w::BindGroupEntry {
            binding: 12,
            resource: scene.as_binding(),
        })
    }
}

/// Queues an upload to a new buffer. The GPU copies the data before running
/// the next commands submitted to this queue, so callers don't need to wait.
fn filled(device: &w::Device, queue: &w::Queue, bytes: &[u8], usage: U) -> w::Buffer {
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("Voxlets bake input"),
        size: bytes.len() as u64,
        usage: usage | U::COPY_DST,
        mapped_at_creation: false,
    });
    // `create_buffer_init` would clear the memory before copying, writing it twice.
    queue.write_buffer(&buffer, 0, bytes);
    buffer
}

impl GpuBaker {
    /// Creates a baker from a native wgpu device and its queue.
    /// The baker uses hardware ray tracing when you enable `EXPERIMENTAL_RAY_QUERY`
    /// and request the adapter's acceleration structure limits at device creation.
    ///
    /// Returns an error if a shader stage can use fewer than eight storage buffers.
    pub fn new(device: &w::Device, queue: &w::Queue) -> Result<Self> {
        ensure!(
            device.limits().max_storage_buffers_per_shader_stage >= 8,
            "baker needs eight storage buffer bindings"
        );
        let rays =
            rays::supported(device).then(|| Pipelines::new(device, voxlets_shaders::BAKE_RAYS));
        let compute = OnceLock::new();
        if rays.is_none() {
            compute.get_or_init(|| Pipelines::new(device, voxlets_shaders::BAKE));
        }
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            rays,
            compute,
            trees: OnceLock::new(),
        })
    }
    /// Returns whether hardware ray tracing is enabled. A model too large
    /// for the ray tracing format still uses the compute shader.
    pub fn uses_ray_tracing(&self) -> bool {
        self.rays.is_some()
    }
    fn buffer(&self, bytes: &[u8], usage: U) -> Result<w::Buffer> {
        let limits = self.device.limits();
        ensure!(
            !bytes.is_empty()
                && bytes.len() as u64 <= limits.max_buffer_size
                && bytes.len() <= limits.max_storage_buffer_binding_size as usize,
            "bake input exceeds device binding limit ({} bytes)",
            bytes.len()
        );
        Ok(filled(&self.device, &self.queue, bytes, usage))
    }
    fn upload(&self, p: &Prepared) -> Result<Inputs<'_>> {
        // Upload vertices once for both baking and hardware ray tracing.
        let vertices = if self.rays.is_some() {
            U::STORAGE | U::BLAS_INPUT
        } else {
            U::STORAGE
        };
        let vertices = self.buffer(bytemuck::cast_slice(&p.vertices), vertices)?;
        let storage = |bytes| self.buffer(bytes, U::STORAGE);
        let faces = storage(bytemuck::cast_slice(&p.faces))?;
        // If the GPU cannot build all deferred trees, upload the complete CPU trees.
        let nodes = if tree::supported(&self.device, p) {
            self.trees
                .get_or_init(|| tree::Builder::new(&self.device))
                .build(&self.device, &self.queue, p, &vertices, &faces)?
        } else {
            storage(bytemuck::cast_slice(p.nodes()))?
        };
        // These buffers correspond to shader bindings 1 through 6.
        let buffers = vec![
            nodes,
            storage(bytemuck::cast_slice(&p.instances))?,
            vertices,
            faces,
            storage(bytemuck::cast_slice(&p.surfaces))?,
            storage(bytemuck::cast_slice(&p.texels))?,
        ];

        // Fall back to compute for models that exceed hardware ray tracing limits.
        let scene = match &self.rays {
            Some(_) => rays::build(&self.device, &self.queue, p, &buffers[2])?,
            None => None,
        };
        let pipelines = match &self.rays {
            Some(rays) if scene.is_some() => rays,
            _ => self
                .compute
                .get_or_init(|| Pipelines::new(&self.device, voxlets_shaders::BAKE)),
        };
        Ok(Inputs {
            buffers,
            scene,
            pipelines,
        })
    }
    /// Bake a complete aligned chain with adjacent-level errors.
    pub fn bake(&self, source: &Prepared, edges: &[f32], s: Settings) -> Result<Voxels> {
        let inputs = self.upload(source)?;
        source.levels(
            edges,
            s,
            |grid| self.dispatch(source, &inputs, grid, s),
            |fine, coarse| self.calibrate(source, &inputs, fine, coarse),
        )
    }
    // Wait for just this submission when sharing a Bevy device with rendering.
    fn readback<T: Pod>(
        &self,
        encoder: w::CommandEncoder,
        buffer: &w::Buffer,
        into: &mut Vec<T>,
    ) -> Result<()> {
        let submission = self.queue.submit([encoder.finish()]);
        ensure!(submission.is_some(), "the GPU rejected the bake commands");
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(w::PollType::Wait {
            submission_index: submission,
            timeout: None,
        })?;
        rx.recv()??;
        into.extend_from_slice(bytemuck::cast_slice(&buffer.slice(..).get_mapped_range()?));
        buffer.unmap();
        Ok(())
    }

    fn calibrate(
        &self,
        source: &Prepared,
        inputs: &Inputs,
        fine: &Level,
        coarse: &Level,
    ) -> Result<Vec<f32>> {
        let count = coarse.grid().cells() / 64;
        let limits = self.device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let start = coarse.byte_len();
        let bytes = count as usize * 4;
        if count > limits.max_compute_workgroups_per_dimension
            || fine.byte_len() as u64 > limit
            || start as u64 + bytes as u64 > limit
        {
            return Ok(options::calibration::calibrate(source, fine, coarse));
        }
        let g = fine.grid();
        let params = Params {
            lower: g.lower,
            edge: g.edge,
            dims: g.dims,
            root: source.root,
            count: source.instances.len() as u32,
            samples: 0,
            seed: 0,
            directional: fine.fit() as u32,
        };
        let params = self.buffer(bytemuck::bytes_of(&params), U::UNIFORM)?;
        let child = self.buffer(bytemuck::cast_slice(fine.words()), U::STORAGE)?;
        // The eight portable bindings are in use. Append scores to the
        // parent buffer and copy just that suffix back to the host.
        let parent = self.device.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets parent and scores"),
            size: (start + bytes) as u64,
            usage: U::STORAGE | U::COPY_SRC,
            mapped_at_creation: true,
        });
        parent
            .slice(..start as u64)
            .get_mapped_range_mut()?
            .copy_from_slice(bytemuck::cast_slice(coarse.words()));
        parent.unmap();
        let readback = self.device.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets calibration"),
            size: bytes as u64,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        let entries: Vec<_> = std::iter::once(&params)
            .chain(&inputs.buffers)
            .chain([&child, &parent])
            .zip([0, 1, 2, 3, 4, 5, 6, 10, 11])
            .map(|(buffer, binding)| w::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .chain(inputs.scene_entry())
            .collect();
        let group = self.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets calibration"),
            layout: &inputs.pipelines.calibration.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut score = encoder.begin_compute_pass(&Default::default());
            score.set_pipeline(&inputs.pipelines.calibration);
            score.set_bind_group(0, &group, &[]);
            score.dispatch_workgroups(count, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&parent, start as u64, &readback, 0, bytes as u64);
        let mut errors = Vec::with_capacity(count as usize);
        self.readback(encoder, &readback, &mut errors)?;
        Ok(errors)
    }
    /// Bake a single level without computing pair scores.
    pub fn level(&self, source: &Prepared, grid: Grid, s: Settings) -> Result<Level> {
        self.dispatch(source, &self.upload(source)?, grid, s)
    }
    fn dispatch(
        &self,
        source: &Prepared,
        inputs: &Inputs,
        grid: Grid,
        s: Settings,
    ) -> Result<Level> {
        s.validate(grid)?;
        let ids = source.active(grid);
        let p = Params {
            lower: grid.lower,
            edge: grid.edge,
            dims: grid.dims,
            root: source.root,
            count: source.instances.len() as u32,
            samples: s.samples,
            seed: s.seed,
            directional: s.fit as u32,
        };
        let params = self.buffer(bytemuck::bytes_of(&p), U::UNIFORM)?;
        let mut packed = Vec::<[u32; 6]>::with_capacity(ids.len());
        // Bound both readback size and the work per submission.
        let limits = self.device.limits();
        let max_ids = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
            / (WIDTH * 4);
        ensure!(max_ids > 0, "no space for cell candidates");
        // At 8×8 strata this permits 21,845 cells and 5.5 MiB of
        // candidate lists. More strata reduce the batch proportionally.
        let batch = u64::from(4_194_304 / (3 * s.samples * s.samples))
            .min(max_ids)
            .min(u64::from(limits.max_compute_workgroups_per_dimension));
        for chunk in ids.chunks(batch as usize) {
            let active = self.buffer(bytemuck::cast_slice(chunk), U::STORAGE)?;
            let size = chunk.len() as u64 * 24;
            let allocate = |usage| {
                self.device.create_buffer(&w::BufferDescriptor {
                    label: Some("Voxlets bake batch"),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let out = allocate(U::STORAGE | U::COPY_SRC);
            let readback = allocate(U::MAP_READ | U::COPY_DST);
            let bins = self.device.create_buffer(&w::BufferDescriptor {
                label: Some("Voxlets cell candidates"),
                size: chunk.len() as u64 * 4 * WIDTH,
                usage: U::STORAGE,
                mapped_at_creation: false,
            });
            let pre_entries = [
                (0, &params),
                (1, &inputs.buffers[0]),
                (2, &inputs.buffers[1]),
                (7, &active),
                (9, &bins),
            ]
            .map(|(binding, b)| w::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            });
            let pre_group = self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets bin"),
                layout: &inputs.pipelines.prepare_cells.get_bind_group_layout(0),
                entries: &pre_entries,
            });
            let entries: Vec<_> = std::iter::once(&params)
                .chain(&inputs.buffers)
                .chain([&bins, &out])
                .enumerate()
                .map(|(i, b)| w::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .chain(inputs.scene_entry())
                .collect();
            let group = self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets bake"),
                layout: &inputs.pipelines.bake.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pre = encoder.begin_compute_pass(&Default::default());
                pre.set_pipeline(&inputs.pipelines.prepare_cells);
                pre.set_bind_group(0, &pre_group, &[]);
                pre.dispatch_workgroups(chunk.len().div_ceil(64) as u32, 1, 1);
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&inputs.pipelines.bake);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(chunk.len() as u32, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, size);
            self.readback(encoder, &readback, &mut packed)?;
        }
        Prepared::pack(grid, s, &ids, &packed)
    }
}

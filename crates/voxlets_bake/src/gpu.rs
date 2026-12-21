//! Blocking offline bake. Use on a worker thread with a native wgpu device.
use super::*;
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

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

/// Reuse the pipeline across specimens. Host preparation and final sparse
/// compaction are common to both backends. All per-ray work runs on the device.
pub struct GpuBaker {
    device: w::Device,
    queue: w::Queue,
    pipeline: w::ComputePipeline,
}
impl GpuBaker {
    pub fn new(device: &w::Device, queue: &w::Queue) -> Result<Self> {
        ensure!(
            device.limits().max_storage_buffers_per_shader_stage >= 8,
            "baker needs eight storage buffer bindings"
        );
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets bake"),
            source: w::ShaderSource::Wgsl(voxlets_shaders::BAKE.into()),
        });
        let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("Voxlets bake"),
            layout: None,
            module: &module,
            entry_point: Some("bake"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
        })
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
        Ok(self
            .device
            .create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("Voxlets bake input"),
                contents: bytes,
                usage,
            }))
    }
    fn upload(&self, p: &Prepared) -> Result<Vec<w::Buffer>> {
        [
            bytemuck::cast_slice::<_, u8>(&p.nodes),
            bytemuck::cast_slice(&p.instances),
            bytemuck::cast_slice(&p.vertices),
            bytemuck::cast_slice(&p.faces),
            bytemuck::cast_slice(&p.surfaces),
            bytemuck::cast_slice(&p.texels),
        ]
        .map(|bytes| self.buffer(bytes, U::STORAGE))
        .into_iter()
        .collect()
    }
    pub fn bake(&self, source: &Prepared, edges: &[f32], s: Settings) -> Result<Voxels> {
        let buffers = self.upload(source)?;
        source.levels(edges, s, |grid| self.dispatch(source, &buffers, grid, s))
    }
    pub fn level(&self, source: &Prepared, grid: Grid, s: Settings) -> Result<Level> {
        self.dispatch(source, &self.upload(source)?, grid, s)
    }
    fn dispatch(
        &self,
        source: &Prepared,
        buffers: &[w::Buffer],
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
        let batch = (1_048_576 / (3 * s.samples * s.samples))
            .min(self.device.limits().max_compute_workgroups_per_dimension);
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
            let entries: Vec<_> = std::iter::once(&params)
                .chain(buffers)
                .chain([&active, &out])
                .enumerate()
                .map(|(i, b)| w::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let group = self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets bake"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(chunk.len() as u32, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, size);
            self.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            readback.slice(..).map_async(w::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(w::PollType::wait_indefinitely())?;
            rx.recv()??;
            packed.extend_from_slice(bytemuck::cast_slice(
                &readback.slice(..).get_mapped_range()?,
            ));
            readback.unmap();
        }
        Prepared::pack(grid, s, &ids, &packed)
    }
}

//! Two-level depth reduction and indirect tile compaction for camera draws.
use crate::prepare::Batch;
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

pub(super) struct Culling {
    reduce: w::ComputePipeline,
    compact: w::ComputePipeline,
}
pub(super) struct Tiles {
    pub list: w::Buffer,
    pub args: w::Buffer,
}

impl Culling {
    pub fn new(d: &w::Device) -> Self {
        let shader = d.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets tiles"),
            source: w::ShaderSource::Wgsl(voxlets_shaders::CULL.into()),
        });
        let pipeline = |name| {
            d.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            reduce: pipeline("reduce"),
            compact: pipeline("compact"),
        }
    }

    // On a device or view where the temporary lists would be too large,
    // fall back to depth clipping for the entire view.
    pub fn run(
        &self,
        d: &w::Device,
        e: &mut w::CommandEncoder,
        view: w::BindingResource<'_>,
        depth: &w::TextureView,
        target: ([u32; 2], Option<w::ComputePassTimestampWrites>),
        batches: &[Batch],
    ) -> Option<Vec<Tiles>> {
        let (size, timestamp_writes) = target;
        let limits = d.limits();
        let bound = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let [x, y] = size.map(|a| a.div_ceil(64));
        let bytes = u64::from(x) * u64::from(y) * 65 * 4;
        if bytes > bound
            || batches.iter().any(|b| {
                b.tile_capacity * 8 > bound || b.count > limits.max_compute_workgroups_per_dimension
            })
            || batches.iter().map(|b| b.tile_capacity).sum::<u64>() > 8 * 1024 * 1024
        {
            return None;
        }
        let storage = |size| {
            d.create_buffer(&w::BufferDescriptor {
                label: Some("Voxlets tile scratch"),
                size,
                usage: U::STORAGE,
                mapped_at_creation: false,
            })
        };
        let pyramid = storage(bytes);
        fn entry(binding: u32, resource: w::BindingResource<'_>) -> w::BindGroupEntry<'_> {
            w::BindGroupEntry { binding, resource }
        }
        let dispatch = |pass: &mut w::ComputePass,
                        p: &w::ComputePipeline,
                        entries: &[w::BindGroupEntry],
                        x,
                        y| {
            let g = d.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &p.get_bind_group_layout(0),
                entries,
            });
            pass.set_pipeline(p);
            pass.set_bind_group(0, &g, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        let mut pass = e.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets occlusion"),
            timestamp_writes,
        });
        dispatch(
            &mut pass,
            &self.reduce,
            &[
                entry(0, view.clone()),
                entry(1, w::BindingResource::TextureView(depth)),
                entry(2, pyramid.as_entire_binding()),
            ],
            x,
            y,
        );
        let mut tiles = Vec::with_capacity(batches.len());
        for b in batches {
            let list = storage(b.tile_capacity * 8);
            let args = d.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("Voxlets indirect"),
                contents: bytemuck::cast_slice(&[6u32, 0, 0, 0]),
                usage: U::STORAGE | U::INDIRECT,
            });
            dispatch(
                &mut pass,
                &self.compact,
                &[
                    entry(0, view.clone()),
                    entry(2, pyramid.as_entire_binding()),
                    entry(3, b.instances.as_entire_binding()),
                    entry(4, list.as_entire_binding()),
                    entry(5, args.as_entire_binding()),
                ],
                b.count,
                1,
            );
            tiles.push(Tiles { list, args });
        }
        Some(tiles)
    }
}

//! View-local header choices for the cluster selection experiment.
use crate::prepare::Batch;
use wgpu as w;

pub(crate) struct ClusterTable {
    pub shader: w::ShaderModule,
    select: w::ComputePipeline,
}

impl ClusterTable {
    pub fn new(device: &w::Device, source: &'static str) -> Self {
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets cluster table"),
            source: w::ShaderSource::Wgsl(source.into()),
        });
        let select = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("Voxlets select clusters"),
            layout: None,
            module: &shader,
            entry_point: Some("select_regions"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { shader, select }
    }

    /// One word per region and instance. Fall back to the per-ray cache if
    /// the tables would exceed device limits or 64 MiB of scratch in a view.
    pub fn run(
        &self,
        device: &w::Device,
        e: &mut w::CommandEncoder,
        view: w::BindingResource<'_>,
        batches: &[Batch],
        counter: Option<&w::Buffer>,
    ) -> Vec<Option<w::Buffer>> {
        let limits = device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let mut available = 64 * 1024 * 1024;
        let layout = self.select.get_bind_group_layout(0);
        let mut pass = e.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets project clusters"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.select);
        batches
            .iter()
            .map(|batch| {
                let count = batch.cluster_count;
                let bytes = u64::from(count) * u64::from(batch.count) * 4;
                let groups = count.div_ceil(64);
                if count == 0
                    || bytes > limit
                    || bytes > available
                    || groups.max(batch.count) > limits.max_compute_workgroups_per_dimension
                {
                    return None;
                }
                available -= bytes;
                let table = device.create_buffer(&w::BufferDescriptor {
                    label: Some("Voxlets selected headers"),
                    size: bytes,
                    usage: w::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let mut entries = vec![
                    w::BindGroupEntry {
                        binding: 0,
                        resource: view.clone(),
                    },
                    w::BindGroupEntry {
                        binding: 2,
                        resource: batch.instances.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 3,
                        resource: batch.field.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 7,
                        resource: table.as_entire_binding(),
                    },
                ];
                if let Some(c) = counter {
                    entries.push(w::BindGroupEntry {
                        binding: 6,
                        resource: c.as_entire_binding(),
                    });
                }
                let group = device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("Voxlets cluster projection"),
                    layout: &layout,
                    entries: &entries,
                });
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(groups, batch.count, 1);
                Some(table)
            })
            .collect()
    }
}

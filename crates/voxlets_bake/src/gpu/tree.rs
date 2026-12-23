//! Builds trees on the GPU so rays can skip groups of triangles in large meshes.
use super::*;
use crate::accel::{LargeMesh, Node};

/// Triangles per sorting block in `tree.wesl`.
const SORT_GROUP: u32 = 256;
/// Threads per workgroup outside the sort.
const GROUP: u32 = 64;
/// Eight passes of four bits cover each 30-bit position key.
const DIGITS: u32 = 8;
/// The key and its index together give up to 64 levels, including ties.
const LEVELS: u32 = 64;
/// Byte spacing between aligned sets of shader parameters.
const STRIDE: usize = 256;

/// CPU layout of the shader's `Mesh` parameters.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Params {
    low: Vec3,
    count: u32,
    high: Vec3,
    first: u32,
    root: u32,
    /// Bit offset during sorting or tree level when computing bounds.
    step: u32,
    pad: [u32; 2],
}

/// Highest binding number in `tree.wesl`.
const LAST_BINDING: u32 = 13;

/// Checks for deferred trees and whether their buffers and workgroups fit the device.
pub(super) fn supported(device: &w::Device, source: &Prepared) -> bool {
    let limits = device.limits();
    let Some(count) = source.large.iter().map(|m| m.faces.len() as u64).max() else {
        return false;
    };
    let binding = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    limits.max_compute_invocations_per_workgroup >= SORT_GROUP
        && limits.max_compute_workgroup_size_x >= SORT_GROUP
        && limits.max_bindings_per_bind_group > LAST_BINDING
        && count.div_ceil(GROUP.into()) <= limits.max_compute_workgroups_per_dimension.into()
        && count * 32 <= binding
        && size_of_val(source.small_nodes.as_slice()) as u64 <= binding
}

/// Reusable GPU pipelines for sorting triangles and building trees.
pub(super) struct Builder {
    boxes: w::ComputePipeline,
    count: w::ComputePipeline,
    scan: w::ComputePipeline,
    scatter: w::ComputePipeline,
    arrange: w::ComputePipeline,
    link: w::ComputePipeline,
    fit: w::ComputePipeline,
}

impl Builder {
    pub fn new(device: &w::Device) -> Self {
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets tree"),
            source: w::ShaderSource::Wgsl(voxlets_shaders::TREE.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("Voxlets tree"),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            boxes: pipeline("boxes"),
            count: pipeline("count"),
            scan: pipeline("scan"),
            scatter: pipeline("scatter"),
            arrange: pipeline("arrange"),
            link: pipeline("link"),
            fit: pipeline("fit"),
        }
    }

    /// Combines the CPU and GPU trees in one buffer. Check [`supported`] first
    /// and supply the vertex and face buffers for `source`.
    pub fn build(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        source: &Prepared,
        vertices: &w::Buffer,
        faces: &w::Buffer,
    ) -> Result<w::Buffer> {
        // Copy only completed trees. The GPU fills the reserved ranges.
        let all = source.small_nodes.as_slice();
        let nodes = storage(device, size_of_val(all) as u64);
        let upload = |range: std::ops::Range<usize>| {
            let offset = range.start * size_of::<Node>();
            let bytes = bytemuck::cast_slice(&all[range]);
            queue.write_buffer(&nodes, offset as u64, bytes);
        };
        let mut start = 0;
        for gap in source.large.iter().map(LargeMesh::nodes) {
            upload(start..gap.start);
            start = gap.end;
        }
        upload(start..all.len());

        let mut encoder = device.create_command_encoder(&Default::default());
        for mesh in &source.large {
            self.encode(device, queue, &mut encoder, mesh, [vertices, faces, &nodes]);
        }
        ensure!(
            queue.submit([encoder.finish()]).is_some(),
            "the GPU rejected the search tree commands"
        );
        Ok(nodes)
    }

    /// Records one mesh's tree build for later submission.
    fn encode(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        mesh: &LargeMesh,
        [vertices, faces, nodes]: [&w::Buffer; 3],
    ) {
        let triangles = mesh.faces.len() as u32;
        let words = |per_triangle: u64| storage(device, u64::from(triangles) * 4 * per_triangle);
        let unsorted = words(8);
        let items = words(8);
        let keys = words(1);
        let orders = [words(1), words(1)];
        let plan = words(4);
        let blocks = triangles.div_ceil(SORT_GROUP);
        let histogram = storage(device, u64::from(blocks) * 64);

        // Each step selects its own parameters by buffer offset.
        let mut records = vec![0u8; STRIDE * LEVELS as usize];
        for (step, record) in records.chunks_mut(STRIDE).enumerate() {
            let params = Params {
                low: mesh.bounds.0,
                count: triangles,
                high: mesh.bounds.1,
                first: mesh.faces.start,
                root: mesh.root,
                step: step as u32,
                pad: [0; 2],
            };
            record[..size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&params));
        }
        let records = filled(device, queue, &records, U::UNIFORM);

        let mut pass = encoder.begin_compute_pass(&Default::default());
        let mut run = |pipeline: &w::ComputePipeline,
                       step: u32,
                       buffers: &[(u32, &w::Buffer)],
                       groups: u32| {
            let mut entries = vec![w::BindGroupEntry {
                binding: 0,
                resource: w::BindingResource::Buffer(w::BufferBinding {
                    buffer: &records,
                    offset: STRIDE as u64 * u64::from(step),
                    size: w::BufferSize::new(size_of::<Params>() as u64),
                }),
            }];
            entries.extend(buffers.iter().map(|&(binding, buffer)| w::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }));
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets tree"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        };
        let groups = triangles.div_ceil(GROUP);

        // Compute a bounding box and position key for each triangle.
        let [mut from, mut to] = [&orders[0], &orders[1]];
        let outputs = [
            (1, vertices),
            (2, faces),
            (3, &unsorted),
            (4, &keys),
            (5, from),
        ];
        run(&self.boxes, 0, &outputs, groups);

        // Sort from the lowest bits up, swapping input and output after each pass.
        for shift in (0..DIGITS).map(|digit| 4 * digit) {
            let counts = [(6, &keys), (7, from), (8, &histogram)];
            run(&self.count, shift, &counts, blocks);
            run(&self.scan, shift, &[(8, &histogram)], 1);
            let moves = [(5, to), (6, &keys), (7, from), (9, &histogram)];
            run(&self.scatter, shift, &moves, blocks);
            (from, to) = (to, from);
        }
        let sorted = [(3, &items), (7, from), (10, &unsorted)];
        run(&self.arrange, 0, &sorted, groups);

        // Link the tree first so each parent can combine its children's bounds.
        run(&self.link, 0, &[(10, &items), (11, &plan)], groups);
        for level in 0..LEVELS {
            let fit = [(10, &items), (12, &plan), (13, nodes)];
            run(&self.fit, level, &fit, groups);
        }
    }
}

/// Allocates storage that either the CPU or GPU can fill.
fn storage(device: &w::Device, size: u64) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("Voxlets tree"),
        size,
        usage: U::STORAGE | U::COPY_DST,
        mapped_at_creation: false,
    })
}

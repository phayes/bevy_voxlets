//! Groups nearby triangles and placements so a search can skip whole groups at once.
use super::*;
use crate::voxels::bake::accel::{Bounds, Node, Placed, Shape};
use nibe_gpu::plan::{Limits, SortKey, SortOptions, SortPlan};

/// Target visits per submission. Count each triangle and placement once per shader pass.
const MOST_VISITS: u32 = 32_000_000;
/// Must match the workgroup size in `tree.wesl`.
const GROUP: u32 = 64;
/// Size in bytes of one sort step's parameters.
const SORT_STEP: u64 = 48;
/// The key and its index together give up to 64 levels, including ties.
const LEVELS: u32 = 64;
/// Byte spacing between aligned sets of shader parameters.
const STRIDE: usize = 256;

/// Matches `Params` in `tree.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Params {
    items: u32,
    triangles: u32,
    ranges: u32,
    level: u32,
    width: u32,
    pad: [u32; 3],
}

/// Matches `Range` in `tree.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Items {
    low: Vec3,
    first: u32,
    high: Vec3,
    count: u32,
    vertex: u32,
    surface: u32,
    pad: [u32; 2],
}

/// Matches `BvhItem` in Nibe.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Item {
    low: Vec3,
    id: u32,
    high: Vec3,
    key: u32,
}

/// Reusable GPU pipelines for sorting triangles and building trees.
pub(super) struct Builder {
    number_faces: w::ComputePipeline,
    boxes: w::ComputePipeline,
    sort: w::ComputePipeline,
    arrange: w::ComputePipeline,
    link: w::ComputePipeline,
    fit: w::ComputePipeline,
}

impl Builder {
    pub fn new(device: &w::Device) -> Self {
        let compile = compile(device, "Voxlets tree", crate::voxels::TREE);
        let pipeline = |entry| compile(entry, &[]);
        let (_, constants) = crate::voxels::SORT_CONSTANTS;
        let sort = super::compile(device, "Voxlets sort", crate::voxels::SORT);
        Self {
            number_faces: pipeline("number_faces"),
            boxes: pipeline("boxes"),
            sort: sort("main", constants),
            arrange: pipeline("arrange"),
            link: pipeline("link"),
            fit: pipeline("fit"),
        }
    }

    /// Supply at least one placement and at least one triangle per shape. Set `colors` to
    /// the number of bytes to reserve after the triangles for vertex colours. Returns an
    /// error if the model exceeds index or GPU buffer limits.
    ///
    /// Returns the triangle and node buffers plus the commands to fill them. Submit the
    /// parts in order. Each shape's root is at its first triangle index. The placement
    /// tree follows all the shape trees.
    pub fn plan(
        &self,
        shared: &Shared,
        shapes: &[Shape],
        placed: &Placed,
        [vertices, indices]: [&w::Buffer; 2],
        colors: u64,
    ) -> Result<([w::Buffer; 2], Vec<scene::Part>)> {
        let device = &shared.device;
        let triangles = shapes.last().map_or(0, |s| s.faces.end);
        let copies = u32::try_from(placed.boxes.len())?;
        let items = triangles
            .checked_add(copies)
            .context("the model has too many triangles. Split it into parts")?;

        // Store triangle ranges first and the placement range last.
        let mut ranges: Vec<_> = shapes
            .iter()
            .map(|s| Items {
                low: s.bounds.0,
                first: s.faces.start,
                high: s.bounds.1,
                count: s.faces.len() as u32,
                vertex: s.vertices.start,
                surface: s.surface,
                pad: [0; 2],
            })
            .collect();
        ranges.push(Items {
            low: placed.bounds.0,
            first: triangles,
            high: placed.bounds.1,
            count: copies,
            vertex: 0,
            surface: 0,
            pad: [0; 2],
        });
        let last_owner = shapes.len() as u32;
        let ranges = shared.filled("meshes", &ranges, U::STORAGE)?;

        let words = |per_item: u64, usage| {
            shared.empty(
                "search trees",
                u64::from(items) * 4 * per_item,
                U::STORAGE | usage,
            )
        };
        let nodes = words(size_of::<Node>() as u64 / 4, U::empty())?;
        let unsorted = words(8, U::COPY_DST)?;
        let sorted = words(8, U::empty())?;
        let keys = words(2, U::empty())?;
        let plan = words(4, U::empty())?;

        // Sort by tree first, then by position within the tree.
        let limits = device.limits();
        let by = |offset, bits| SortKey { offset, bits };
        let options = SortOptions {
            keys: &[
                by(0, u32::BITS - last_owner.leading_zeros()),
                by(items, u32::BITS),
            ],
            limits: Limits {
                max_storage_binding_bytes: limits.max_storage_buffer_binding_size,
                ..Default::default()
            },
            ..Default::default()
        };
        let sort = SortPlan::new(items, crate::voxels::SORT_CONSTANTS.0, options)
            .context("the model has too many triangles. Split it into parts")?;
        let order = shared.empty("search trees", sort.index_binding_bytes(), U::STORAGE)?;
        let space = shared.empty("search trees", sort.workspace_bytes(), U::STORAGE)?;
        let steps = shared.filled("search trees", sort.parameters(), U::UNIFORM)?;
        // The shader reads the packed RGB triples after the triangles in 16-byte rows.
        let bytes = (u64::from(triangles) * 16 + colors).next_multiple_of(16);
        let faces = shared.empty("triangles", bytes, U::STORAGE | U::COPY_DST)?;

        // Reuse the placement boxes that define the grid.
        let boxes: Vec<_> = placed
            .boxes
            .iter()
            .map(|&Bounds(low, high)| Item {
                low,
                id: 0,
                high,
                key: 0,
            })
            .collect();
        let start = u64::from(triangles) * size_of::<Item>() as u64;
        shared
            .queue
            .write_buffer(&unsorted, start, bytemuck::cast_slice(&boxes));

        // Each step selects its own parameters by buffer offset.
        let groups = items.div_ceil(GROUP);
        let across = groups.min(MOST_GROUPS);
        let mut records = vec![0u8; STRIDE * LEVELS as usize];
        for (level, record) in records.chunks_mut(STRIDE).enumerate() {
            let params = Params {
                items,
                triangles,
                ranges: last_owner + 1,
                level: level as u32,
                width: across * GROUP,
                pad: [0; 3],
            };
            record[..size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&params));
        }
        let records = shared.filled("search trees", &records, U::UNIFORM)?;
        let settings = |level: u32| w::BufferBinding {
            buffer: &records,
            offset: STRIDE as u64 * u64::from(level),
            size: w::BufferSize::new(size_of::<Params>() as u64),
        };

        let mut runs = vec![];
        let mut run = |pipeline: &w::ComputePipeline,
                       settings: w::BufferBinding,
                       buffers: &[(u32, &w::Buffer)],
                       groups: [u32; 3]| {
            let mut entries = vec![w::BindGroupEntry {
                binding: 0,
                resource: w::BindingResource::Buffer(settings),
            }];
            entries.extend(buffers.iter().map(|&(binding, buffer)| w::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }));
            let bindings = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets tree"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            runs.push((pipeline.clone(), bindings, groups));
        };
        let all = [across, groups.div_ceil(across), 1];

        // Compute a bounding box and position key for each item.
        let buffers = [(14, &ranges), (17, indices), (18, &faces)];
        run(&self.number_faces, settings(0), &buffers, all);
        let buffers = [
            (1, vertices),
            (2, &faces),
            (3, &unsorted),
            (4, &keys),
            (14, &ranges),
        ];
        run(&self.boxes, settings(0), &buffers, all);

        // Apply the sort order so nearby items in each tree are neighbours in memory.
        for step in sort.dispatches() {
            let settings = w::BufferBinding {
                buffer: &steps,
                offset: step.parameter_offset.into(),
                size: w::BufferSize::new(SORT_STEP),
            };
            let buffers = [(1, &keys), (2, &order), (3, &space)];
            run(&self.sort, settings, &buffers, step.workgroups);
        }
        let buffers = [(3, &sorted), (7, &order), (10, &unsorted)];
        run(&self.arrange, settings(0), &buffers, all);

        // The first key identifies the tree. Link children before combining their boxes
        // into parent boxes, one level at a time.
        let [leaves, ranges, owners] = [(10, &sorted), (14, &ranges), (16, &keys)];
        let buffers = [leaves, (11, &plan), ranges, owners];
        run(&self.link, settings(0), &buffers, all);
        for level in 0..LEVELS {
            let buffers = [leaves, (12, &plan), (13, &nodes), ranges, owners];
            run(&self.fit, settings(level), &buffers, all);
        }

        // Each shader visits every item once.
        let most = (MOST_VISITS / items).max(1) as usize;
        let parts = runs.chunks(most).map(|runs| -> scene::Part {
            let runs = runs.to_vec();
            Box::new(move |_, encoder| {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                for (pipeline, bindings, [x, y, z]) in &runs {
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bindings, &[]);
                    pass.dispatch_workgroups(*x, *y, *z);
                }
            })
        });
        Ok(([faces, nodes], parts.collect()))
    }
}

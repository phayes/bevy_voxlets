//! Join the tables of several meshes, so that the GPU can select their meshlets together.
use crate::buffer::{binding_limit, whole};
use crate::meshlets::{draw::Pipelines, meshes::MeshBuffers};
use anyhow::{Result, ensure};
use pecania::workgroup::{Meshlet, MeshletBounds, MeshletGroup};
use std::{num::NonZeroU64, ops::Range};
use wgpu::{self as w, BufferUsages as U};

/// Bytes per row of the groups, their order, the meshlets, their bounds and the triangles.
const ROWS: [u64; 5] = [
    size_of::<MeshletGroup>() as u64,
    size_of::<u32>() as u64,
    size_of::<Meshlet>() as u64,
    size_of::<MeshletBounds>() as u64,
    size_of::<u32>() as u64,
];
/// Each mesh starts at a multiple of this many meshlets and of this many triangles, so that a
/// shader can bind its part of a table alone. Every device supports offsets that are multiples
/// of 256 bytes.
const ALIGN: [u64; 2] = [32, 64];
const _: () = assert!((ALIGN[0] * ROWS[2]).is_multiple_of(256));
const _: () = assert!((ALIGN[1] * ROWS[4]).is_multiple_of(256));
/// Most workgroups in one row of a dispatch. Must match `mark.wesl`.
const ROW: u32 = 32768;

/// Where the rows of a mesh are.
#[derive(Clone, Debug, PartialEq)]
struct Spot {
    /// Index of the set of tables.
    set: usize,
    groups: Range<u64>,
    meshlets: Range<u64>,
    triangles: Range<u64>,
}

impl Spot {
    /// The mesh's rows in each table, in the order of [`ROWS`].
    fn rows(&self) -> [&Range<u64>; 5] {
        let Self {
            groups,
            meshlets,
            triangles,
            ..
        } = self;
        [groups, groups, meshlets, meshlets, triangles]
    }
}

/// Places meshes one after another. Starts another set of tables when one of them would get
/// larger than `most` bytes. Pass each mesh's numbers of meshlets, groups and triangles.
fn arrange(counts: &[[u64; 3]], most: u64) -> Vec<Spot> {
    let mut set = 0;
    let mut end = [0; 3];
    let spots = counts.iter().map(|&[meshlets, groups, triangles]| {
        let place = |set, [m, g, t]: [u64; 3]| Spot {
            set,
            groups: g..g + groups,
            meshlets: m..m + meshlets,
            triangles: t..t + triangles,
        };
        let mut spot = place(set, end);
        let fits = |(rows, bytes): (&Range<u64>, u64)| rows.end * bytes <= most;
        if end != [0; 3] && !spot.rows().into_iter().zip(ROWS).all(fits) {
            set += 1;
            spot = place(set, [0; 3]);
        }
        end = [
            spot.meshlets.end.next_multiple_of(ALIGN[0]),
            spot.groups.end,
            spot.triangles.end.next_multiple_of(ALIGN[1]),
        ];
        spot
    });
    spots.collect()
}

/// The part of the shared tables that belongs to one mesh.
pub struct Own {
    /// Index in [`Tables::sets`].
    pub set: usize,
    /// First row in the tables of groups.
    pub groups: u32,
    /// First row in the tables of meshlets.
    pub meshlets: u32,
    /// First row in the table of triangles.
    pub triangles: u32,
    /// The tables of meshlets and triangles, and the bytes in each that belong to the mesh.
    parts: [(w::Buffer, Range<u64>); 2],
}

impl Own {
    /// Only the mesh's meshlets, then only its triangles.
    pub fn bindings(&self) -> [w::BindingResource<'_>; 2] {
        self.parts.each_ref().map(|(buffer, bytes)| {
            w::BindingResource::Buffer(w::BufferBinding {
                buffer,
                offset: bytes.start,
                size: NonZeroU64::new(bytes.end - bytes.start),
            })
        })
    }
}

/// Bindings for selecting meshlets, for meshes that share their tables.
pub struct Tables {
    /// Bind group 1 of each stage in [`Pipelines::pick`].
    pub sets: Vec<[w::BindGroup; 5]>,
    /// In the order of the meshes.
    pub own: Vec<Own>,
}

impl Tables {
    /// Copies the tables of all meshes into shared buffers. Pass each mesh's buffers, and its
    /// numbers of meshlets and groups. All buffers but `lists` and `vertices` need `COPY_SRC`
    /// usage. Anything that writes to any of them must be submitted already.
    ///
    /// Returns an error if the tables of a single mesh are too large for the device.
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        meshes: &[(&MeshBuffers, [usize; 2])],
        placements: &w::Buffer,
    ) -> Result<Self> {
        let counts = meshes.iter().map(|(mesh, [meshlets, groups])| {
            let triangles = mesh.triangles.size() / ROWS[4];
            [*meshlets as u64, *groups as u64, triangles]
        });
        let counts: Vec<_> = counts.collect();
        let most = binding_limit(device);
        let spots = arrange(&counts, most);

        let mut encoder = device.create_command_encoder(&Default::default());
        let (mut sets, mut own) = (vec![], vec![]);
        let mut first = 0;
        for spots in spots.chunk_by(|a, b| a.set == b.set) {
            // The last mesh of a set decides the size of its tables. A binding can't be empty.
            let last = spots.last().expect("chunks aren't empty");
            let mut buffers = vec![];
            for (rows, bytes) in last.rows().into_iter().zip(ROWS) {
                let size = rows.end.max(1) * bytes;
                ensure!(
                    size <= most,
                    "a mesh has {} meshlets, which is more than this device can use",
                    last.meshlets.end - last.meshlets.start
                );
                buffers.push(device.create_buffer(&w::BufferDescriptor {
                    label: Some("LODlets meshlet tables"),
                    size,
                    usage: U::STORAGE | U::COPY_DST,
                    mapped_at_creation: false,
                }));
            }
            let buffers: [_; 5] = buffers.try_into().expect("there are five tables");

            for (spot, (mesh, _)) in spots.iter().zip(&meshes[first..]) {
                let sources = [
                    mesh.groups,
                    mesh.order,
                    mesh.meshlets,
                    mesh.bounds,
                    mesh.triangles,
                ];
                for (k, (source, rows)) in sources.into_iter().zip(spot.rows()).enumerate() {
                    let size = (rows.end - rows.start) * ROWS[k];
                    let at = rows.start * ROWS[k];
                    encoder.copy_buffer_to_buffer(source, 0, &buffers[k], at, size);
                }
                let part = |k: usize, rows: &Range<u64>| {
                    let bytes = rows.start * ROWS[k]..rows.end * ROWS[k];
                    (buffers[k].clone(), bytes)
                };
                let placed = Own {
                    set: spot.set,
                    groups: u32::try_from(spot.groups.start)?,
                    meshlets: u32::try_from(spot.meshlets.start)?,
                    triangles: u32::try_from(spot.triangles.start)?,
                    parts: [part(2, &spot.meshlets), part(4, &spot.triangles)],
                };
                own.push(placed);
            }
            first += spots.len();
            sets.push(bind(device, pipelines, buffers.each_ref(), placements));
        }

        // Mark the copied triangles.
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("LODlets mark meshlets"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipelines.mark);
        for ((mesh, [meshlets, _]), own) in meshes.iter().zip(&own) {
            mark(device, pipelines, &mut pass, (mesh, own), *meshlets as u32);
        }
        drop(pass);
        queue.submit([encoder.finish()]);
        Ok(Self { sets, own })
    }
}

/// Marks the mesh's meshlets that can't be drawn with an index buffer. Set the pipeline first.
fn mark(
    device: &w::Device,
    pipelines: &Pipelines,
    pass: &mut w::ComputePass,
    (mesh, own): (&MeshBuffers, &Own),
    count: u32,
) {
    let [meshlets, triangles] = own.bindings();
    let resources = [
        meshlets,
        mesh.lists.as_entire_binding(),
        mesh.vertices.as_entire_binding(),
        triangles,
    ];
    let entries = resources.into_iter().zip(0..);
    let entries = entries.map(|(resource, binding)| w::BindGroupEntry { binding, resource });
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("LODlets mark meshlets"),
        layout: &pipelines.mark.get_bind_group_layout(0),
        entries: &entries.collect::<Vec<_>>(),
    });

    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(count.min(ROW), count.div_ceil(ROW), 1);
}

/// Binds the groups, their order, the meshlets, their bounds and the triangles for selecting
/// meshlets.
pub fn bind(
    device: &w::Device,
    pipelines: &Pipelines,
    [groups, order, meshlets, bounds, triangles]: [&w::Buffer; 5],
    placements: &w::Buffer,
) -> [w::BindGroup; 5] {
    let (groups, meshlets, bounds) = ((3, groups), (5, meshlets), (6, bounds));
    let buffers: [&[_]; 5] = [
        &[(2, placements)],
        &[groups, (4, order)],
        &[groups, meshlets, bounds],
        &[meshlets, bounds],
        &[meshlets, (7, triangles)],
    ];
    std::array::from_fn(|k| {
        let entries: Vec<_> = buffers[k].iter().map(whole).collect();
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("LODlets meshlet tables"),
            layout: &pipelines.pick[k].mesh,
            entries: &entries,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meshes_follow_each_other_until_a_table_is_full() {
        // Bounds are the largest rows, so 100 of them fill a table.
        let most = 100 * ROWS[3];
        let spots = arrange(
            &[
                [10, 2, 70],
                [33, 5, 9],
                [36, 1, 0],
                [40, 7, 1],
                [500, 3, 2],
                [1, 0, 3],
            ],
            most,
        );
        assert_eq!([&spots[0], &spots[1]].map(|s| s.triangles.start), [0, 128]);
        let rows: Vec<_> = spots
            .iter()
            .map(|s| (s.set, s.groups.clone(), s.meshlets.clone()))
            .collect();
        assert_eq!(
            rows,
            [
                (0, 0..2, 0..10),
                (0, 2..7, 32..65),
                // Would end at row 132.
                (1, 0..1, 0..36),
                // Would end at row 104.
                (2, 0..7, 0..40),
                // Too large for any table, so it's alone.
                (3, 0..3, 0..500),
                (4, 0..0, 0..1),
            ]
        );
    }

    #[test]
    fn groups_and_triangles_can_fill_a_table_too() {
        let spots = arrange(&[[1, 60, 1], [1, 60, 1]], 100 * ROWS[0]);
        assert_eq!([spots[0].set, spots[1].set], [0, 1]);
        assert_eq!(spots[1].groups, 0..60);

        let spots = arrange(&[[1, 1, 600], [1, 1, 600]], 1000 * ROWS[4]);
        assert_eq!([spots[0].set, spots[1].set], [0, 1]);
        assert_eq!(spots[1].triangles, 0..600);
    }
}

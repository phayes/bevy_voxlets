//! Join the tables of several meshes, so that the GPU can select their meshlets together.
use crate::{draw::Pipelines, meshes::MeshBuffers};
use anyhow::{Result, ensure};
use lodlets_core::gpu::{binding_limit, whole};
use pecania::workgroup::{Meshlet, MeshletBounds, MeshletGroup};
use std::{num::NonZeroU64, ops::Range};
use wgpu::{self as w, BufferUsages as U};

/// Bytes per row of the groups, their order, the meshlets and their bounds.
const ROWS: [u64; 4] = [
    size_of::<MeshletGroup>() as u64,
    size_of::<u32>() as u64,
    size_of::<Meshlet>() as u64,
    size_of::<MeshletBounds>() as u64,
];
/// Each mesh starts at a multiple of this many meshlets, so that a shader can bind its part of
/// the table alone. Every device supports offsets that are multiples of 256 bytes.
const ALIGN: u64 = 32;
const _: () = assert!((ALIGN * ROWS[2]).is_multiple_of(256));

/// Where the rows of a mesh are.
#[derive(Clone, Debug, PartialEq)]
struct Spot {
    /// Index of the set of tables.
    set: usize,
    groups: Range<u64>,
    meshlets: Range<u64>,
}

/// Places meshes one after another. Starts another set of tables when one of them would get
/// larger than `most` bytes. Pass each mesh's numbers of meshlets and groups.
fn arrange(counts: &[[usize; 2]], most: u64) -> Vec<Spot> {
    let mut set = 0;
    let mut end = [0; 2];
    let spots = counts.iter().map(|counts| {
        let [meshlets, groups] = counts.map(|n| n as u64);
        let fits = |rows: u64, k: usize| rows * ROWS[k] <= most;
        let [mut first_groups, mut first_meshlets] = end;
        let (last_groups, last_meshlets) = (first_groups + groups, first_meshlets + meshlets);
        let room = fits(last_groups, 0) && fits(last_meshlets, 2) && fits(last_meshlets, 3);
        if !room && end != [0; 2] {
            set += 1;
            [first_groups, first_meshlets] = [0; 2];
        }
        let spot = Spot {
            set,
            groups: first_groups..first_groups + groups,
            meshlets: first_meshlets..first_meshlets + meshlets,
        };
        end = [spot.groups.end, spot.meshlets.end.next_multiple_of(ALIGN)];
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
    buffer: w::Buffer,
    bytes: Range<u64>,
}

impl Own {
    /// Only the mesh's meshlets.
    pub fn binding(&self) -> w::BindingResource<'_> {
        w::BindingResource::Buffer(w::BufferBinding {
            buffer: &self.buffer,
            offset: self.bytes.start,
            size: NonZeroU64::new(self.bytes.end - self.bytes.start),
        })
    }
}

/// Bindings for selecting meshlets, for meshes that share their tables.
pub struct Tables {
    /// Bind group 1 of each stage in [`Pipelines::pick`].
    pub sets: Vec<[w::BindGroup; 4]>,
    /// In the order of the meshes.
    pub own: Vec<Own>,
}

impl Tables {
    /// Copies the tables of all meshes into shared buffers. Pass each mesh's buffers, and its
    /// numbers of meshlets and groups. The first four buffers need `COPY_SRC` usage.
    ///
    /// Returns an error if the tables of a single mesh are too large for the device.
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        meshes: &[(&MeshBuffers, [usize; 2])],
        placements: &w::Buffer,
    ) -> Result<Self> {
        let counts: Vec<_> = meshes.iter().map(|(_, counts)| *counts).collect();
        let most = binding_limit(device);
        let spots = arrange(&counts, most);

        let mut encoder = device.create_command_encoder(&Default::default());
        let (mut sets, mut own) = (vec![], vec![]);
        let mut first = 0;
        for spots in spots.chunk_by(|a, b| a.set == b.set) {
            // The last mesh of a set decides the size of its tables. A binding can't be empty.
            let last = spots.last().expect("chunks aren't empty");
            let rows = [&last.groups, &last.groups, &last.meshlets, &last.meshlets];
            let mut buffers = vec![];
            for (rows, bytes) in rows.into_iter().zip(ROWS) {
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
            let buffers: [_; 4] = buffers.try_into().expect("there are four tables");

            for (spot, (mesh, _)) in spots.iter().zip(&meshes[first..]) {
                let sources = [mesh.groups, mesh.order, mesh.meshlets, mesh.bounds];
                let rows = [&spot.groups, &spot.groups, &spot.meshlets, &spot.meshlets];
                for (k, (source, rows)) in sources.into_iter().zip(rows).enumerate() {
                    let size = (rows.end - rows.start) * ROWS[k];
                    let at = rows.start * ROWS[k];
                    encoder.copy_buffer_to_buffer(source, 0, &buffers[k], at, size);
                }
                own.push(Own {
                    set: spot.set,
                    groups: u32::try_from(spot.groups.start)?,
                    meshlets: u32::try_from(spot.meshlets.start)?,
                    buffer: buffers[2].clone(),
                    bytes: spot.meshlets.start * ROWS[2]..spot.meshlets.end * ROWS[2],
                });
            }
            first += spots.len();
            sets.push(bind(device, pipelines, buffers.each_ref(), placements));
        }
        queue.submit([encoder.finish()]);
        Ok(Self { sets, own })
    }
}

/// Binds the groups, their order, the meshlets and their bounds for selecting meshlets.
pub fn bind(
    device: &w::Device,
    pipelines: &Pipelines,
    [groups, order, meshlets, bounds]: [&w::Buffer; 4],
    placements: &w::Buffer,
) -> [w::BindGroup; 4] {
    let (groups, bounds) = ((3, groups), (6, bounds));
    let buffers: [&[_]; 4] = [
        &[(2, placements)],
        &[groups, (4, order)],
        &[groups, (5, meshlets), bounds],
        &[bounds],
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
            &[[10, 2], [33, 5], [36, 1], [40, 7], [500, 3], [1, 0]],
            most,
        );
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
    fn groups_can_fill_a_table_too() {
        let spots = arrange(&[[1, 60], [1, 60]], 100 * ROWS[0]);
        assert_eq!([spots[0].set, spots[1].set], [0, 1]);
        assert_eq!(spots[1].groups, 0..60);
    }
}

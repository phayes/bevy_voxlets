//! Share GPU buffers across far meshes so they can draw together in one call.
use super::{
    gpu::{binding_limit, guarded},
    meshes::{MeshBuffers, Meshes},
    model::Pipelines,
};
use anyhow::{Context, Result, ensure};
use bytemuck::Pod;
use glam::Mat4;
use pecania::workgroup::{Meshlet, MeshletBounds, MeshletGroup, MeshletHierarchy, gpu::MeshletLod};
use std::{
    iter,
    ops::Range,
    sync::{Arc, Mutex, PoisonError},
};
use voxlets_far::PACKED;
use voxlets_model::{MeshletLimits, MeshletTables};
use wgpu::{self as w, BufferUsages as U};

/// Maximum triangles per far meshlet.
pub(super) const TRIANGLES: u32 = 128;

/// Buffer indices must match the order of [`Mesh::counts`] and [`STRIDES`].
const MESHLETS: usize = 0;
const BOUNDS: usize = 1;
const GROUPS: usize = 2;
const ORDER: usize = 3;
const LISTS: usize = 4;
const CORNERS: usize = 5;
const VERTICES: usize = 6;
const AREAS: usize = 7;
/// Bytes in a row of each buffer.
const STRIDES: [u64; 8] = [
    size_of::<Meshlet>() as u64,
    size_of::<MeshletBounds>() as u64,
    size_of::<MeshletGroup>() as u64,
    4,
    4,
    4,
    PACKED,
    4,
];

/// Tracks buffer capacity and ranges of reusable rows.
#[derive(Debug, Default)]
struct Ranges {
    length: u32,
    /// Sorted by start row. Ranges must neither overlap nor touch.
    free: Vec<Range<u32>>,
}

impl Ranges {
    /// Takes consecutive rows from the first suitable gap, or returns `None` if none fits.
    fn take(&mut self, count: u32) -> Option<Range<u32>> {
        let i = self.free.iter().position(|r| r.end - r.start >= count)?;
        let gap = &mut self.free[i];
        let own = gap.start..gap.start + count;
        gap.start = own.end;
        if gap.start == gap.end {
            self.free.remove(i);
        }
        Some(own)
    }

    /// Merge returned rows with adjacent gaps. Apart from new rows added by `grow`,
    /// the range must come from [`Self::take`] and must still be in use.
    fn give(&mut self, own: Range<u32>) {
        if own.is_empty() {
            return;
        }
        let i = self.free.partition_point(|r| r.end < own.start);
        let end = self.free[i..].partition_point(|r| r.start <= own.end);
        let touching = &self.free[i..i + end];
        let start = touching.first().map_or(own.start, |r| r.start);
        let last = touching.last().map_or(own.end, |r| r.end);
        let joined = start.min(own.start)..last.max(own.end);
        self.free.splice(i..i + end, iter::once(joined));
    }

    fn grow(&mut self, length: u32) {
        let new = self.length..length;
        self.length = length;
        self.give(new);
    }

    /// Required length for `count` consecutive rows at the end, reusing any trailing gap.
    /// Returns `None` if the length exceeds `u32`.
    fn needs(&self, count: u32) -> Option<u32> {
        let last = self.free.last().filter(|r| r.end == self.length);
        let end = last.map_or(self.length, |r| r.start);
        end.checked_add(count)
    }
}

type Tables = Arc<Mutex<[Ranges; 8]>>;

/// One mesh's row ranges. Dropping this returns them to the shared pool.
struct Rows {
    own: [Range<u32>; 8],
    tables: Tables,
}

impl Drop for Rows {
    fn drop(&mut self) {
        let mut tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
        for (table, own) in tables.iter_mut().zip(&self.own) {
            table.give(own.clone());
        }
    }
}

/// A finished far mesh before copying it into shared buffers.
pub(super) struct Mesh {
    pub meshlets: MeshletLod,
    pub tables: MeshletTables,
    /// Vertex data in [`ColoredMesh::packed`](voxlets_far::ColoredMesh::packed) format.
    pub vertices: w::Buffer,
}

impl Mesh {
    /// Rows required per buffer, in [`STRIDES`] order.
    fn counts(&self) -> [u64; 8] {
        let hierarchy = &self.meshlets.hierarchy;
        [
            hierarchy.meshlets.len() as u64,
            hierarchy.bounds.len() as u64,
            self.tables.groups.len() as u64,
            self.tables.order.len() as u64,
            self.meshlets.vertices.size() / 4,
            self.meshlets.triangles.size() / 4,
            self.vertices.size() / PACKED,
            hierarchy.meshlets.len() as u64,
        ]
    }
}

/// Coverage multiplier per meshlet. Increasing coverage as triangles lose area keeps
/// distant foliage from looking thinner.
fn areas(hierarchy: &MeshletHierarchy) -> Vec<f32> {
    let areas = hierarchy.meshlets.iter().map(|m| {
        let source = hierarchy.groups.get(m.source as usize);
        // Cap the multiplier at two. Groups that lose over half their area never draw.
        source.map_or(1., |group| 1. / group.area_left.max(0.5))
    });
    areas.collect()
}

/// A far mesh in the shared buffers.
pub(super) struct Stored {
    pub limits: Arc<MeshletLimits>,
    /// First index in the shared list of groups to test.
    pub first_group: u32,
    pub first_vertex: u32,
    /// Bytes occupied by this mesh's rows, excluding spare capacity.
    pub bytes: u64,
    _rows: Rows,
}

/// Shared buffers that grow on demand. Clear them after releasing the last mesh.
#[derive(Default)]
pub(super) struct Atlas {
    tables: Tables,
    buffers: Vec<w::Buffer>,
    meshes: Option<Arc<Meshes>>,
    /// Buffers that `meshes` binds. If rebinding fails, these older buffers
    /// still hold all previously stored meshes.
    bound: Vec<w::Buffer>,
}

impl Atlas {
    /// What to draw stored meshes with, or `None` before the first successful binding or after
    /// a clear.
    pub fn meshes(&self) -> Option<&Arc<Meshes>> {
        self.meshes.as_ref()
    }

    /// Allocated bytes, including spare capacity and any older buffers still bound.
    pub fn bytes(&self) -> u64 {
        let older = self.bound.iter().filter(|b| !self.buffers.contains(b));
        self.buffers.iter().chain(older).map(w::Buffer::size).sum()
    }

    /// Number of meshlet rows currently in use.
    pub fn meshlets(&self) -> u32 {
        let tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
        let table = &tables[MESHLETS];
        table.length - table.free.iter().map(ExactSizeIterator::len).sum::<usize>() as u32
    }

    /// Release the buffers only after all stored meshes have been dropped.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Copy a mesh into shared buffers. Keep the returned [`Stored`] alive while drawing it.
    ///
    /// Returns an error if the buffers exceed device limits, row indices disagree or
    /// the GPU rejects the upload.
    pub fn add(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        mesh: &Mesh,
    ) -> Result<Stored> {
        // Keep reservations together so an error releases every range acquired so far.
        let mut rows = Rows {
            own: Default::default(),
            tables: self.tables.clone(),
        };
        let mut counts = mesh.counts().into_iter().enumerate();
        let reserved = counts.try_for_each(|(k, count)| {
            rows.own[k] = self.reserve((device, queue), k, u32::try_from(count)?)?;
            anyhow::Ok(())
        });
        reserved?;
        // Keep drawing from the old buffers until the new bindings succeed.
        if self.bound != self.buffers {
            let meshes = guarded(device, || Ok(self.bind((device, queue), pipelines)))?;
            self.meshes = Some(meshes.into());
            self.bound.clone_from(&self.buffers);
        }
        let own = &rows.own;

        // Update references to use shared row indices. Each meshlet must have the same
        // index in the meshlet, bounds and area buffers.
        let [meshlets, bounds, groups, _, lists, corners, _, first_area] =
            own.each_ref().map(|r| r.start);
        ensure!(
            meshlets == bounds && meshlets == first_area,
            "the buffers for far meshes don't match"
        );
        let shift = |group: u32| {
            if group == u32::MAX {
                group
            } else {
                group + groups
            }
        };
        let hierarchy = &mesh.meshlets.hierarchy;
        let meshlet_rows = hierarchy.meshlets.iter().map(|m| Meshlet {
            first_vertex: m.first_vertex + lists,
            first_triangle: m.first_triangle + corners,
            group: shift(m.group),
            source: shift(m.source),
            ..*m
        });
        let meshlet_rows: Vec<_> = meshlet_rows.collect();
        let group_rows = mesh.tables.groups.iter().map(|g| {
            let mut group = *g;
            group.first_meshlet += meshlets;
            group
        });
        let group_rows: Vec<_> = group_rows.collect();
        let order: Vec<_> = mesh.tables.order.iter().map(|g| g + groups).collect();
        self.write(queue, MESHLETS, own, &meshlet_rows);
        self.write(queue, BOUNDS, own, &hierarchy.bounds);
        self.write(queue, GROUPS, own, &group_rows);
        self.write(queue, ORDER, own, &order);
        self.write(queue, AREAS, own, &areas(hierarchy));

        // Copy indices and packed vertices directly between GPU buffers.
        let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("Voxlets far meshes"),
        });
        for (k, from) in [
            (LISTS, &mesh.meshlets.vertices),
            (CORNERS, &mesh.meshlets.triangles),
            (VERTICES, &mesh.vertices),
        ] {
            let to = STRIDES[k] * u64::from(own[k].start);
            encoder.copy_buffer_to_buffer(from, 0, &self.buffers[k], to, from.size());
        }
        let sent = queue.submit([encoder.finish()]);
        sent.context("the GPU rejected the commands")?;

        let bytes = STRIDES.iter().zip(mesh.counts());
        Ok(Stored {
            limits: mesh.tables.limits.clone().into(),
            first_group: own[ORDER].start,
            first_vertex: own[VERTICES].start,
            bytes: bytes.map(|(stride, count)| stride * count).sum(),
            _rows: rows,
        })
    }

    /// Reserve consecutive rows, growing the buffer if necessary. If growth fails,
    /// the original buffer remains usable.
    fn reserve(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        k: usize,
        count: u32,
    ) -> Result<Range<u32>> {
        let mut tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
        let table = &mut tables[k];
        if let Some(own) = table.take(count) {
            return Ok(own);
        }

        // Round up for future allocations without exceeding the device's binding limit.
        let most = (binding_limit(device) / STRIDES[k]).min(u64::from(u32::MAX));
        let needed = table.needs(count).map(u64::from);
        let needed = needed.filter(|&n| n <= most);
        let needed = needed.context("there are more far meshes than this device can hold")?;
        let length = needed.max(256).next_power_of_two().min(most);
        let buffer = guarded(device, || {
            let buffer = device.create_buffer(&w::BufferDescriptor {
                label: Some("Voxlets far meshes"),
                size: STRIDES[k] * length,
                usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
                mapped_at_creation: false,
            });
            // Submit the copy now. Later submissions run queued uploads first, so delaying
            // this copy could overwrite newly uploaded rows.
            if let Some(old) = self.buffers.get(k) {
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(old, 0, &buffer, 0, old.size());
                let sent = queue.submit([encoder.finish()]);
                sent.context("the GPU rejected the commands")?;
            }
            Ok(buffer)
        })?;
        match self.buffers.get_mut(k) {
            Some(old) => *old = buffer,
            None => self.buffers.push(buffer),
        }
        table.grow(length as u32);
        table.take(count).context("no space for a far mesh")
    }

    fn write<T: Pod>(&self, queue: &w::Queue, k: usize, own: &[Range<u32>; 8], rows: &[T]) {
        let at = STRIDES[k] * u64::from(own[k].start);
        queue.write_buffer(&self.buffers[k], at, bytemuck::cast_slice(rows));
    }

    fn bind(&self, (device, queue): (&w::Device, &w::Queue), pipelines: &Pipelines) -> Meshes {
        // Allocate separately because `create_buffer_init` panics on allocation failure.
        let placements = device.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets placements"),
            size: size_of::<Mat4>() as u64,
            usage: U::STORAGE | U::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&placements, 0, bytemuck::bytes_of(&Mat4::IDENTITY));
        let buffers = MeshBuffers {
            groups: &self.buffers[GROUPS],
            order: &self.buffers[ORDER],
            meshlets: &self.buffers[MESHLETS],
            bounds: &self.buffers[BOUNDS],
            lists: &self.buffers[LISTS],
            triangles: &self.buffers[CORNERS],
            vertices: &self.buffers[VERTICES],
        };
        let rows = (&placements, &self.buffers[AREAS]);
        let pipelines = (&pipelines.meshlets, &pipelines.far);
        Meshes::shared(device, pipelines, &buffers, rows, TRIANGLES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    #[test]
    fn simpler_meshlets_stand_for_the_area_that_they_lost() {
        let mut hierarchy = MeshletHierarchy::default();
        for area_left in [0.8, 1.25, 0.01] {
            let mut group: MeshletGroup = Zeroable::zeroed();
            group.area_left = area_left;
            hierarchy.groups.push(group);
        }
        let sources = [u32::MAX, 1, 0, 2];
        let meshlets = sources.map(|source| Meshlet {
            source,
            ..Zeroable::zeroed()
        });
        hierarchy.meshlets.extend(meshlets);
        assert_eq!(areas(&hierarchy), [1., 0.8, 1.25, 2.]);
    }

    #[test]
    fn rows_are_used_again_once_they_are_free() {
        let mut ranges = Ranges::default();
        assert_eq!(ranges.take(1), None);
        assert_eq!(ranges.needs(10), Some(10));
        ranges.grow(10);
        let own = [3, 2, 4].map(|n| ranges.take(n).unwrap());
        assert_eq!(own, [0..3, 3..5, 5..9]);
        // Only one row is left at the end.
        assert_eq!(ranges.take(2), None);
        assert_eq!(ranges.needs(2), Some(11));

        // Adjacent gaps must merge regardless of release order.
        ranges.give(own[0].clone());
        ranges.give(own[2].clone());
        assert_eq!(ranges.free, [0..3, 5..10]);
        assert_eq!(ranges.take(4), Some(5..9));
        ranges.give(5..9);
        ranges.give(own[1].clone());
        assert_eq!(ranges.free, vec![0..10]);

        // New rows join the gap at the end.
        assert_eq!(ranges.take(8), Some(0..8));
        ranges.grow(20);
        assert_eq!(ranges.free, vec![8..20]);
        assert_eq!(ranges.take(12), Some(8..20));
        assert_eq!(ranges.needs(5), Some(25));
    }
}

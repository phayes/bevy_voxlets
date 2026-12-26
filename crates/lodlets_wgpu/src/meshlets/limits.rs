//! Upload validated selection tables for drawing.
use crate::buffer::check;
use anyhow::Result;
pub use lodlets::{MeshletLimits, selection::MeshletTables};
use pecania::meshlets::MeshletGroup;
use std::sync::Arc;
use wgpu as w;

impl GpuTables {
    /// Copies the tables to the GPU. Commands in the next submission can read them. Returns
    /// an error if a table is too large for the device.
    pub fn upload(
        tables: &MeshletTables,
        device: &w::Device,
        queue: &w::Queue,
    ) -> Result<GpuTables> {
        let table = |bytes: &[u8], row: usize| -> Result<_> {
            // A binding can't be empty.
            let size = bytes.len().max(row) as u64;
            check(device, size)?;
            let buffer = device.create_buffer(&w::BufferDescriptor {
                label: Some("LODlets meshlet tables"),
                size,
                usage: w::BufferUsages::STORAGE
                    | w::BufferUsages::COPY_DST
                    | w::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytes);
            Ok(buffer)
        };
        let group = size_of::<MeshletGroup>();
        Ok(GpuTables {
            groups: table(bytemuck::cast_slice(&tables.groups), group)?,
            order: table(bytemuck::cast_slice(&tables.order), 4)?,
            limits: tables.limits.clone().into(),
        })
    }
}

/// Meshlet group tables in GPU buffers, ready for drawing. You can also copy from the buffers.
#[derive(Clone, Debug)]
pub struct GpuTables {
    /// One [`MeshletGroup`] per group.
    pub groups: w::Buffer,
    /// Group indices in decreasing order of simplification error. Test only the first
    /// [`MeshletLimits::groups`] entries for the view's error limit.
    pub order: w::Buffer,
    pub limits: Arc<MeshletLimits>,
}

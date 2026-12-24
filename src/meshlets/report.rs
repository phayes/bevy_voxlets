//! Brings a frame's draw counts back to the CPU.
use super::{draw, voxels};
use voxlets::bake::Readback;
use wgpu as w;

/// What a frame drew, on its way back to the CPU.
pub(super) struct Report {
    read: Readback,
    /// One flag per meshlet batch, true for shadow maps.
    meshlets: Vec<bool>,
    /// Counter row and shadow flag for each voxel draw.
    voxels: Vec<(usize, bool)>,
}

/// Totals over a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Totals {
    pub meshlets: draw::Totals,
    /// Voxel instances for the camera and for shadows.
    pub voxels: [u64; 2],
}

impl Report {
    /// Records a copy of meshlet and voxel counts for CPU readback. Returns `None`
    /// if the combined counts exceed the device's buffer size limit.
    pub fn record(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        meshlets: Option<&draw::Frame>,
        voxels: &voxels::Frame,
    ) -> Option<Self> {
        let meshlet_counts = meshlets.map(draw::Frame::counts);
        let first = meshlet_counts.map_or(0, |(_, bytes)| bytes);
        let (voxel_counts, rest) = voxels.counts();
        // A buffer can't be empty.
        let bytes = (first + rest).max(4);
        if bytes > device.limits().max_buffer_size {
            return None;
        }
        let read = Readback::record_with(device, encoder, bytes, |encoder, staging| {
            if let Some((counts, _)) = meshlet_counts {
                encoder.copy_buffer_to_buffer(counts, 0, staging, 0, first);
            }
            if rest > 0 {
                encoder.copy_buffer_to_buffer(voxel_counts, 0, staging, first, rest);
            }
        });
        Some(Self {
            read,
            meshlets: meshlets.map_or_else(Vec::new, draw::Frame::shadows),
            voxels: voxels.rows(),
        })
    }

    /// Returns `None` while the copy is pending or an error if readback fails.
    pub fn take(&mut self) -> anyhow::Result<Option<Totals>> {
        let Some(words) = self.read.take::<u32>()? else {
            return Ok(None);
        };
        let (meshlets, rest) = draw::Totals::read(&words, &self.meshlets);
        Ok(Some(Totals {
            meshlets,
            voxels: voxels::drawn(rest, &self.voxels),
        }))
    }
}

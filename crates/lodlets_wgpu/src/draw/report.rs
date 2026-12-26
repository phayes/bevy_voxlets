//! Brings a frame's draw counts back to the CPU, and which voxels it wanted.
use super::{
    draw,
    ids::ViewId,
    streamer::Wants,
    voxels::{self, Tally, Want},
};
use crate::voxels::bake::Readback;
use wgpu as w;

/// What a frame drew, on its way back to the CPU.
pub struct Report {
    camera: ViewId,
    read: Readback,
    /// One flag per meshlet batch, true for shadow maps.
    meshlets: Vec<bool>,
    voxels: Tally,
    /// Voxels that the camera will want soon.
    soon: Vec<Want>,
}

/// Totals over a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub meshlets: draw::Totals,
    /// Voxel instances for the camera and for shadows.
    pub voxels: [u64; 2],
    /// Number of distance ranges (slices) that contain voxels in the camera's view. Only scenes
    /// with many overlapping models use more than one slice. A single pass can draw several slices
    /// from near to far. See [`FrameSettings::voxel_passes`].
    ///
    /// [`FrameSettings::voxel_passes`]: super::FrameSettings::voxel_passes
    pub slices: usize,
}

impl Report {
    /// Records a copy of meshlet and voxel counts for CPU readback. Returns `None`
    /// if the combined counts exceed the device's buffer size limit.
    ///
    /// `soon` lists voxels that the camera doesn't draw yet, but should have ready.
    pub fn record(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        (camera, soon): (ViewId, Vec<Want>),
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
            camera,
            read,
            meshlets: meshlets.map_or_else(Vec::new, draw::Frame::shadows),
            voxels: voxels.tally(),
            soon,
        })
    }

    /// Returns `None` while the copy is pending or an error if readback fails. Replaces what
    /// the camera wanted before.
    pub fn take(&mut self, wants: &mut Wants) -> anyhow::Result<Option<Totals>> {
        let Some(words) = self.read.take::<u32>()? else {
            return Ok(None);
        };
        let (meshlets, rest) = draw::Totals::read(&words, &self.meshlets);
        let own = self.voxels.wants(rest).chain(self.soon.drain(..));
        wants.replace(self.camera, own.collect());
        Ok(Some(Totals {
            meshlets,
            voxels: self.voxels.drawn(rest),
            slices: self.voxels.slices(rest),
        }))
    }
}

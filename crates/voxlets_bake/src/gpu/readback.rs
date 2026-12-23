use super::w;
use anyhow::{Context, Result, bail};
use bytemuck::Pod;
use std::sync::{
    Mutex, PoisonError,
    mpsc::{Receiver, TryRecvError, channel},
};

/// A small copy of GPU data on its way back to the CPU. Nothing here waits, so it is
/// safe to use while an app is drawing.
pub struct Readback {
    staging: w::Buffer,
    // The lock only makes this type `Sync`, which Bevy asks of resources and components.
    done: Mutex<Receiver<Result<(), w::BufferAsyncError>>>,
}

impl Readback {
    /// Records a copy of the whole of `source`, which needs `COPY_SRC`. Submit the
    /// encoder afterwards, then call [`Readback::take`] on later frames.
    pub fn record(device: &w::Device, encoder: &mut w::CommandEncoder, source: &w::Buffer) -> Self {
        Self::record_with(device, encoder, source.size(), |encoder, staging| {
            encoder.copy_buffer_to_buffer(source, 0, staging, 0, source.size());
        })
    }

    /// Records a copy that `copy` writes to the buffer it is given, such as from a texture.
    /// The buffer has `size` bytes, which must be within the device's `max_buffer_size`.
    /// Submit the encoder afterwards.
    pub fn record_with(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        size: u64,
        copy: impl FnOnce(&mut w::CommandEncoder, &w::Buffer),
    ) -> Self {
        let staging = device.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets report"),
            size,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        copy(encoder, &staging);
        let (tx, done) = channel();
        encoder.map_buffer_on_submit(&staging, w::MapMode::Read, .., move |result| {
            let _ = tx.send(result);
        });
        Self {
            staging,
            done: Mutex::new(done),
        }
    }

    /// Returns the data once it arrives, or `None` before then. Something must poll the
    /// device in the meantime, as Bevy does every frame.
    ///
    /// Returns an error if the commands were never submitted or the GPU lost the data.
    /// After returning data, further calls also return an error.
    pub fn take<T: Pod>(&mut self) -> Result<Option<Vec<T>>> {
        let done = self.done.get_mut().unwrap_or_else(PoisonError::into_inner);
        match done.try_recv() {
            Err(TryRecvError::Empty) => return Ok(None),
            Err(TryRecvError::Disconnected) => bail!("a GPU report was lost"),
            Ok(result) => result?,
        }
        self.data().map(Some)
    }

    /// Waits for the data. The submission must have finished, or another thread must be
    /// polling the device.
    pub fn wait<T: Pod>(mut self) -> Result<Vec<T>> {
        let done = self.done.get_mut().unwrap_or_else(PoisonError::into_inner);
        // Another thread that polled first may still be about to send this.
        done.recv().context("a GPU report was lost")??;
        self.data()
    }

    fn data<T: Pod>(&self) -> Result<Vec<T>> {
        let data = bytemuck::pod_collect_to_vec(&self.staging.get_mapped_range(..)?);
        self.staging.unmap();
        Ok(data)
    }
}

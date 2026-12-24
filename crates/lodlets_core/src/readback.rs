//! Copies results from the GPU without holding up the frame.
use anyhow::{Context, Result, bail};
use bytemuck::Pod;
use std::{
    sync::{
        Mutex, PoisonError,
        mpsc::{Receiver, TryRecvError, channel},
    },
    thread::sleep,
    time::Duration,
};
use wgpu as w;

/// Delay between checks for GPU completion.
pub const PAUSE: Duration = Duration::from_micros(200);

/// Blocks this thread until the GPU finishes the submission. Use a background thread
/// so other threads can keep presenting frames between checks.
///
/// Returns an error if the number doesn't come from a submission to this device. Panics if the
/// device is lost, as other waits in wgpu do.
pub fn wait_for(device: &w::Device, submission: &w::SubmissionIndex) -> Result<()> {
    // A zero timeout releases wgpu's lock between checks.
    let done = w::PollType::Wait {
        submission_index: Some(submission.clone()),
        timeout: Some(Duration::ZERO),
    };
    loop {
        match device.poll(done.clone()) {
            Err(w::PollError::Timeout) => sleep(PAUSE),
            result => return result.map(|_| ()).context("waiting for the GPU"),
        }
    }
}

/// A pending copy from the GPU to the CPU. Use [`Readback::take`] while drawing or
/// [`Readback::wait`] to block until the data arrives.
pub struct Readback {
    staging: w::Buffer,
    // Bevy resources and components require a `Sync` receiver.
    done: Mutex<Receiver<Result<(), w::BufferAsyncError>>>,
}

impl Readback {
    /// Copies the entire `source` buffer, which must have `COPY_SRC` usage. Submit the
    /// encoder before checking [`Readback::take`] on later frames.
    pub fn record(device: &w::Device, encoder: &mut w::CommandEncoder, source: &w::Buffer) -> Self {
        Self::record_with(device, encoder, source.size(), |encoder, staging| {
            encoder.copy_buffer_to_buffer(source, 0, staging, 0, source.size());
        })
    }

    /// Use `copy` to record commands that write into the supplied buffer, then submit
    /// the encoder. Request `size` bytes, up to the device's `max_buffer_size`.
    pub fn record_with(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        size: u64,
        copy: impl FnOnce(&mut w::CommandEncoder, &w::Buffer),
    ) -> Self {
        let staging = device.create_buffer(&w::BufferDescriptor {
            label: Some("LODlets report"),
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

    /// Returns `None` while the copy is pending, then the bytes interpreted as values of
    /// `T`. Keep polling the device between calls. Bevy does this every frame.
    ///
    /// Returns an error if the copy is lost, mapping fails or you already took the data.
    pub fn take<T: Pod>(&mut self) -> Result<Option<Vec<T>>> {
        let done = self.done.get_mut().unwrap_or_else(PoisonError::into_inner);
        match done.try_recv() {
            Err(TryRecvError::Empty) => return Ok(None),
            Err(TryRecvError::Disconnected) => bail!("a GPU report was lost"),
            Ok(result) => result?,
        }
        self.data().map(Some)
    }

    /// Blocks until the data arrives or the copy fails. Submit first. Unless the submission
    /// has finished, another thread must poll the device or this can wait indefinitely.
    pub fn wait<T: Pod>(mut self) -> Result<Vec<T>> {
        let done = self.done.get_mut().unwrap_or_else(PoisonError::into_inner);
        // A polling thread may still be delivering the result after the GPU finishes.
        done.recv().context("a GPU report was lost")??;
        self.data()
    }

    fn data<T: Pod>(&self) -> Result<Vec<T>> {
        let data = bytemuck::pod_collect_to_vec(&self.staging.get_mapped_range(..)?);
        self.staging.unmap();
        Ok(data)
    }
}

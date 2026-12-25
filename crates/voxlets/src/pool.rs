//! Keeps the voxels of many models in a few large buffers, so that one draw call can show them all.
//!
//! [`Pool::add`] only picks a place for new voxels. [`Pool::flush`] then copies them there, so call
//! it before drawing.
use anyhow::{Context, Result, ensure};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};
use wgpu::{self as w, BufferUsages as U};

/// The smallest buffer to allocate, in bytes. Buffers are multiples of this.
const STEP: u64 = 64 << 10;
/// The largest buffer to share, in bytes. A buffer is copied when it grows, which needs memory for
/// both copies for a moment.
const MOST: u64 = 512 << 20;

/// Large buffers with the voxels of any number of models. Threads can share it.
pub(crate) struct Pool {
    layout: w::BindGroupLayout,
    /// The most bytes in one buffer.
    most: u64,
    /// Submitting work can drop [`Slot`]s, so never hold this then.
    state: Mutex<State>,
    /// Held for a whole flush, so that flushes reach the GPU in order.
    flushing: Mutex<()>,
}

#[derive(Default)]
struct State {
    blocks: Vec<Block>,
    /// Voxels that still have to be copied to their place, oldest first.
    copies: Vec<Copy>,
}

struct Copy {
    from: w::Buffer,
    block: usize,
    start: u64,
}

/// One large buffer.
#[derive(Default)]
struct Block {
    /// `None` before the first flush. Shaders read it through the bind group.
    buffer: Option<(w::Buffer, w::BindGroup)>,
    space: Space,
}

/// Which bytes of a buffer are in use.
#[derive(Debug, Default)]
struct Space {
    /// Everything from here on is free.
    end: u64,
    /// The sizes of free ranges before the end, by where they start. They never touch each other.
    gaps: BTreeMap<u64, u64>,
}

impl Space {
    /// Takes the smallest gap that fits, or else extends the end up to `most`.
    fn take(&mut self, size: u64, most: u64) -> Option<u64> {
        let gaps = self.gaps.iter().filter(|(_, own)| **own >= size);
        if let Some((&start, &own)) = gaps.min_by_key(|(_, own)| **own) {
            self.gaps.remove(&start);
            if own > size {
                self.gaps.insert(start + size, own - size);
            }
            return Some(start);
        }
        let start = self.end;
        self.end = start.checked_add(size).filter(|&end| end <= most)?;
        Some(start)
    }

    /// Frees a range from [`Self::take`].
    fn give(&mut self, mut start: u64, mut size: u64) {
        // Join it with the gaps on either side.
        if let Some(next) = self.gaps.remove(&(start + size)) {
            size += next;
        }
        let before = self.gaps.range(..start).next_back();
        if let Some((&own, &length)) = before.filter(|(own, length)| **own + **length == start) {
            self.gaps.remove(&own);
            (start, size) = (own, length + size);
        }
        if start + size == self.end {
            self.end = start;
        } else {
            self.gaps.insert(start, size);
        }
    }
}

/// A place in a [`Pool`]. Dropping it frees the space for other voxels.
pub(crate) struct Slot {
    pool: Arc<Pool>,
    block: usize,
    start: u64,
    size: u64,
}

impl Slot {
    /// Which buffer of the pool the voxels are in, as an index into the result of [`Pool::flush`].
    /// Returns an error if they are in another pool.
    pub fn block(&self, pool: &Pool) -> Result<usize> {
        let same = std::ptr::eq(&*self.pool, pool);
        ensure!(same, "a model was made with other pipelines");
        Ok(self.block)
    }

    /// Where the voxels start in the buffer, in 32-bit words.
    pub fn word(&self) -> u32 {
        (self.start / 4) as u32
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut state = self.pool.lock();
        let place = (self.block, self.start);
        state.copies.retain(|own| (own.block, own.start) != place);
        state.blocks[self.block].space.give(self.start, self.size);
    }
}

impl Pool {
    /// Pass the layout of the bind groups to make, with a single storage buffer at binding 0.
    pub fn new(device: &w::Device, layout: w::BindGroupLayout) -> Arc<Self> {
        let most = lodlets_core::gpu::binding_limit(device).min(MOST);
        Arc::new(Self {
            layout,
            most: most / 4 * 4,
            state: Mutex::default(),
            flushing: Mutex::default(),
        })
    }

    pub fn layout(&self) -> &w::BindGroupLayout {
        &self.layout
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Finds a place for all of the buffer, which must have `COPY_SRC` usage. Its size must be a
    /// multiple of four and at most the device's binding limit.
    pub fn add(self: &Arc<Self>, from: &w::Buffer) -> Slot {
        let size = from.size();
        let mut state = self.lock();
        let State { blocks, copies } = &mut *state;
        let places = blocks.iter_mut().enumerate();
        let found = places
            .filter_map(|(i, own)| Some((i, own.space.take(size, self.most)?)))
            .next();
        let (block, start) = found.unwrap_or_else(|| {
            let mut own = Block::default();
            let start = own.space.take(size, self.most.max(size));
            blocks.push(own);
            (blocks.len() - 1, start.expect("the block is empty"))
        });
        copies.push(Copy {
            from: from.clone(),
            block,
            start,
        });
        Slot {
            pool: self.clone(),
            block,
            start,
            size,
        }
    }

    /// Copies new voxels to their place, and returns what to bind for each buffer. Buffers without
    /// any voxels are `None`.
    ///
    /// This submits work to the GPU at once. Until everything recorded before it has been submitted
    /// too, keep the [`Slot`]s that it uses.
    pub fn flush(&self, device: &w::Device, queue: &w::Queue) -> Result<Vec<Option<w::BindGroup>>> {
        let _flushing = self.flushing.lock();
        let mut state = self.lock();
        let State { blocks, copies } = &mut *state;
        let mut encoder = None;
        let mut start = || device.create_command_encoder(&Default::default());

        for own in blocks.iter_mut() {
            let used = own.space.end;
            let size = own.buffer.as_ref().map_or(0, |(buffer, _)| buffer.size());
            if used == 0 {
                own.buffer = None;
                continue;
            }
            // Give memory back once most of it is free.
            if used <= size && size <= 4 * used.max(STEP) {
                continue;
            }
            let roomy = (used + used / 4).next_multiple_of(STEP).min(self.most);
            let buffer = device.create_buffer(&w::BufferDescriptor {
                label: Some("Voxlets voxels of all models"),
                size: roomy.max(used),
                usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some((old, _)) = &own.buffer {
                let encoder = encoder.get_or_insert_with(&mut start);
                encoder.copy_buffer_to_buffer(old, 0, &buffer, 0, size.min(used));
            }
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets voxels of all models"),
                layout: &self.layout,
                entries: &[lodlets_core::gpu::whole(&(0, &buffer))],
            });
            own.buffer = Some((buffer, group));
        }

        for Copy {
            from,
            block,
            start: at,
        } in copies.drain(..)
        {
            let (to, _) = blocks[block].buffer.as_ref().expect("the block is in use");
            let encoder = encoder.get_or_insert_with(&mut start);
            encoder.copy_buffer_to_buffer(&from, 0, to, at, from.size());
        }
        let groups = blocks
            .iter()
            .map(|own| Some(own.buffer.as_ref()?.1.clone()));
        let groups = groups.collect();
        drop(state);
        if let Some(encoder) = encoder {
            let sent = queue.submit([encoder.finish()]);
            sent.context("the GPU rejected the voxels")?;
        }
        Ok(groups)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn space_is_reused_and_never_shared() {
        let mut space = Space::default();
        let [a, b, c] = [100, 40, 60].map(|size| space.take(size, 200).unwrap());
        assert_eq!([a, b, c], [0, 100, 140]);
        assert_eq!(space.take(4, 200), None);
        assert_eq!(space.end, 200);

        // The smallest gap that fits comes first.
        space.give(a, 100);
        space.give(b, 40);
        assert_eq!(space.gaps, BTreeMap::from([(0, 140)]));
        assert_eq!(space.take(100, 200), Some(0));
        assert_eq!(space.take(36, 200), Some(100));
        assert_eq!(space.take(8, 200), None);
        assert_eq!(space.take(4, 200), Some(136));

        // Freeing the last range moves the end back over the gaps before it.
        space.give(100, 36);
        space.give(136, 4);
        space.give(140, 60);
        assert_eq!((space.end, space.gaps.len()), (100, 0));
        space.give(0, 100);
        assert_eq!(space.end, 0);
    }

    #[test]
    fn random_ranges_never_overlap() {
        let mut state = 7u32;
        let mut random = |most: u32| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) % most
        };
        let mut space = Space::default();
        let mut taken: Vec<(u64, u64)> = vec![];
        for _ in 0..5000 {
            if random(5) < 3 {
                let size = 4 * u64::from(1 + random(50));
                let Some(start) = space.take(size, 4000) else {
                    continue;
                };
                let apart =
                    |&(own, length): &(u64, u64)| own + length <= start || start + size <= own;
                assert!(start + size <= 4000 && taken.iter().all(apart));
                taken.push((start, size));
            } else if !taken.is_empty() {
                let (start, size) = taken.swap_remove(random(taken.len() as u32) as usize);
                space.give(start, size);
            }
            // Every byte is either taken, in a gap or after the end.
            let used: u64 = taken.iter().map(|own| own.1).sum();
            assert_eq!(used + space.gaps.values().sum::<u64>(), space.end);
        }
        assert!(taken.len() > 10);
    }
}

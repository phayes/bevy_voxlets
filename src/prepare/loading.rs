//! Load finer levels of detail (mips) while the previous level stays visible. Workers
//! decode chunks into upload buffers. The render thread schedules work and copies the
//! results into reserved GPU space. A level becomes drawable only after validation
//! and submission of its final copy.
use super::*;
use crate::stream::{Decoder, Gauge, Hold, decode, decode_parts};
use bevy::tasks::{AsyncComputeTaskPool, IoTaskPool};
use std::{
    collections::VecDeque,
    future::poll_fn,
    ops::Range,
    pin::Pin,
    sync::{
        Mutex, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    task::{Context, Poll, Waker},
    time::Instant,
};
use voxlets_core::{
    Error,
    stream::{Cuts, Directory, FieldCheck},
};

/// Preferred allocation increment for reusable upload buffers.
const SLOT_ALIGN: u64 = 64 << 10;
/// Release unused buffers once the idle frame count exceeds this threshold.
const IDLE_FRAMES: u32 = 120;
/// After this many blocked frames, let the oldest upload exceed a positive budget.
const HELD_FRAMES: u32 = 8;

/// Streaming statistics in the render world. Totals and peaks start at app launch.
/// Reset the resource to its default to start a new measurement. The initial
/// directory and fallback read is excluded. See `Directory::head_len` for its byte
/// count.
#[derive(Resource, Default, Clone, Copy, Debug)]
pub struct VoxletStreamStats {
    /// Bytes read successfully for finer levels, measured before decompression.
    pub bytes_read: u64,
    /// Successfully decoded field bytes, including results later discarded.
    pub bytes_decoded: u64,
    /// Field bytes submitted for copying to their reserved GPU locations.
    pub bytes_copied: u64,
    /// Microseconds spent waiting for reads across workers. Concurrent waits overlap,
    /// so the total can exceed elapsed time.
    pub read_us: u64,
    /// Microseconds spent decoding across workers, including overlapping jobs.
    pub decode_us: u64,
    /// Total number of jobs started. One job may include several levels.
    pub jobs: u64,
    /// Total number of finer levels made available for drawing.
    pub published_levels: u64,
    /// Levels cancelled before they became drawable.
    pub cancelled_levels: u64,
    /// Pieces discarded because the original request was no longer current.
    pub stale_pieces: u64,
    /// Failed level loads, including attempts that may be retried.
    pub failed_levels: u64,
    /// Longest time in microseconds from starting a level load to submitting its
    /// final copy.
    pub max_level_us: u64,
    /// Level requests postponed this frame while existing detail remains visible.
    pub deferred_levels: usize,
    /// Levels skipped this frame because at least one chunk cannot fit the
    /// [`VoxletStreaming`] limits. Raise the limits or package smaller chunks to load
    /// them.
    pub over_budget_levels: usize,
    /// Levels with GPU space reserved but still waiting for data or a copy.
    pub loading_levels: usize,
    /// Jobs still running or awaiting collection by the render thread.
    pub active_jobs: usize,
    /// Bytes allocated for all upload buffers, including idle buffers and decoded
    /// fields awaiting a copy.
    pub staging_bytes: u64,
    /// Largest total allocation for upload buffers, in bytes.
    pub peak_staging_bytes: u64,
    /// Stored bytes reserved for outstanding jobs, including uncompressed chunks.
    pub compressed_bytes: u64,
    /// Largest simultaneous reservation for stored bytes.
    pub peak_compressed_bytes: u64,
    /// CPU bytes used for Zstandard state, history, scratch space and temporary cut
    /// data. This includes cuts awaiting publication. Job count limits concurrency,
    /// but there is no separate byte cap for this memory.
    pub workspace_bytes: u64,
    /// Peak combined workspace usage across workers, in bytes.
    pub peak_workspace_bytes: u64,
    /// CPU bytes holding regional errors and occupancy for levels on the GPU.
    pub cut_bytes: usize,
}

/// Signal that a level is no longer needed and wake a worker waiting for its read.
#[derive(Default)]
struct Cancel {
    set: AtomicBool,
    // One worker per level means a single stored waker is enough.
    waker: Mutex<Option<Waker>>,
}
impl Cancel {
    fn set(&self) {
        self.set.store(true, Ordering::SeqCst);
        if let Some(waker) = self.waker.lock().unwrap().take() {
            waker.wake();
        }
    }
    fn is_set(&self) -> bool {
        self.set.load(Ordering::SeqCst)
    }
    /// Register for a wake-up and report whether the request has been cancelled.
    fn watch(&self, cx: &Context<'_>) -> bool {
        *self.waker.lock().unwrap() = Some(cx.waker().clone());
        // Check after registration to catch cancellation during registration.
        self.is_set()
    }
}

/// Prefer a completed read. Return `None` if the read is pending and every request
/// has been cancelled.
async fn unless_cancelled<T>(
    mut read: impl Future<Output = T> + Unpin,
    cancels: &[Arc<Cancel>],
) -> Option<T> {
    poll_fn(|cx| {
        if let Poll::Ready(value) = Pin::new(&mut read).poll(cx) {
            return Poll::Ready(Some(value));
        }
        // Register every request so the last cancellation always wakes this task.
        let live = cancels.iter().filter(|c| !c.watch(cx)).count();
        if live == 0 {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    })
    .await
}

/// Select completed jobs for upload in queue order within the frame's budget.
struct Turn {
    limit: usize,
    /// Allow the oldest waiting job to exceed a nonzero budget once.
    overdue: bool,
    blocked: bool,
}
impl Turn {
    /// Pass a positive byte count. Once a job has to wait, every later upload waits
    /// too.
    fn admits(&mut self, bytes: usize, uploaded: usize) -> bool {
        let fits = uploaded == 0 || uploaded + bytes <= self.limit;
        self.blocked |= self.limit == 0 || !(fits || self.overdue);
        if !self.blocked {
            self.overdue = false;
        }
        !self.blocked
    }
}

/// Track validation and progress for one reserved level. Dropping the load cancels
/// any unfinished work.
pub(super) struct Load {
    id: u64,
    cancel: Arc<Cancel>,
    next: usize,
    busy: bool,
    check: FieldCheck,
    started: Instant,
}
impl Drop for Load {
    fn drop(&mut self) {
        self.cancel.set();
    }
}

/// An upload buffer and its allocated size in bytes.
struct Slot {
    buffer: Buffer,
    size: u64,
}

/// A run of consecutive field chunks from one level, with its file range and decoded
/// size.
#[derive(Clone, Debug, PartialEq)]
struct Piece {
    chunks: Range<usize>,
    /// File range including the cut data when this piece ends the field.
    file: Range<u64>,
    decoded: u64,
    last: bool,
}
impl Piece {
    fn stored(&self) -> u64 {
        self.file.end - self.file.start
    }
}

/// Remaining batch, upload and file read allowances in bytes.
#[derive(Clone, Copy)]
struct Room {
    /// Target batch size. A job's first chunk may be larger.
    batch: u64,
    staging: u64,
    stored: u64,
}

fn piece(d: &Directory, level: usize, next: usize, room: Room, first: bool) -> Option<Piece> {
    let chunks = d.field_chunks(level);
    let mut out = Piece {
        chunks: next..next,
        file: chunks.get(next)?.offset..chunks[next].offset,
        decoded: 0,
        last: false,
    };
    for (i, c) in chunks.iter().enumerate().skip(next) {
        let last = i + 1 == chunks.len();
        let cuts = d.cut_chunk(level).filter(|_| last);
        let end = cuts.map_or(c.offset + u64::from(c.stored), |cut| {
            cut.offset + u64::from(cut.stored)
        });
        let decoded = out.decoded + u64::from(c.decoded);
        if decoded > room.staging
            || end - out.file.start > room.stored
            || (decoded > room.batch && !(first && i == next))
        {
            break;
        }
        out.chunks.end = i + 1;
        out.file.end = end;
        out.decoded = decoded;
        out.last = last;
    }
    (out.decoded > 0).then_some(out)
}

/// Consider requests in order, skipping any that cannot fit so smaller requests can
/// still run.
fn plan<'a>(
    requests: impl Iterator<Item = (Key, &'a Directory, usize)>,
    mut room: Room,
) -> Vec<(Key, Piece)> {
    let mut batch = vec![];
    for (key, d, next) in requests {
        if let Some(p) = piece(d, key.1, next, room, batch.is_empty()) {
            room.batch = room.batch.saturating_sub(p.decoded);
            room.staging -= p.decoded;
            room.stored -= p.stored();
            batch.push((key, p));
        }
    }
    batch
}

/// Choose an upload buffer size within `room`. Aim to share space across jobs while
/// accommodating `len` bytes.
fn slot_size(len: u64, limits: VoxletStreaming, room: u64) -> u64 {
    let share = limits.staging_bytes / limits.jobs.max(1) as u64;
    let size = len.max(limits.batch_bytes.min(share));
    // Round down to whole words after applying the limit. Fields always contain whole
    // words.
    size.checked_next_multiple_of(SLOT_ALIGN)
        .unwrap_or(u64::MAX)
        .min(room)
        & !3
}

/// One request's share of a job, including the destination and validation progress.
struct Part {
    key: Key,
    id: u64,
    asset: VoxletAsset,
    piece: Piece,
    /// Byte offset in the job's upload buffer.
    start: u64,
    /// Byte offset in the destination field.
    dest: u64,
    check: FieldCheck,
    cancel: Arc<Cancel>,
}

struct Ready {
    check: FieldCheck,
    // Keep these bytes in the workspace total until the level becomes drawable.
    cuts: Option<(Cuts, Hold)>,
}

enum Outcome {
    Ready(Box<Ready>),
    Failed { error: Error, permanent: bool },
    Cancelled,
}

impl Part {
    fn directory(&self) -> &Directory {
        &self.asset.stream().expect("streamed asset").directory
    }
    /// Validate the field as it decodes. Pass each slice to `write` with its byte
    /// offset within this piece.
    fn decode(
        &self,
        file: &[u8],
        decoder: &mut Decoder,
        mut write: impl FnMut(usize, &[u8]),
    ) -> Result<Ready, Error> {
        let d = self.directory();
        let mut check = self.check;
        let mut at = 0;
        let stored = |c: &voxlets_core::stream::Chunk| {
            let start = (c.offset - self.piece.file.start) as usize;
            &file[start..start + c.stored as usize]
        };
        for c in &d.field_chunks(self.key.1)[self.piece.chunks.clone()] {
            decode_parts(decoder, c, stored(c), |bytes| {
                check.feed(bytes)?;
                write(at, bytes);
                at += bytes.len();
                Ok(())
            })?;
        }
        let mut cuts = None;
        if self.piece.last {
            check.finish()?;
            if let Some(c) = d.cut_chunk(self.key.1) {
                // The parent grid determines how many regions the cut table covers.
                let _held = decoder.hold(c.decoded as usize);
                let mut raw = vec![0; c.decoded as usize];
                decode(decoder, c, stored(c), &mut raw)?;
                let parsed = d.decode_cuts(self.key.1, &raw)?;
                let held = decoder.hold(parsed.heap_bytes());
                cuts = Some((parsed, held));
            }
        }
        Ok(Ready { check, cuts })
    }
}

/// Decode a shared read beginning at file offset `base`. Pass `write` byte offsets
/// relative to the entire upload buffer and return the number of field bytes decoded
/// successfully.
fn fill(
    parts: &mut [(Part, Option<Outcome>)],
    (base, bytes): (u64, &[u8]),
    decoder: &mut Decoder,
    mut write: impl FnMut(usize, &[u8]),
) -> u64 {
    let mut decoded = 0;
    for (part, outcome) in parts {
        if part.cancel.is_set() {
            *outcome = Some(Outcome::Cancelled);
            continue;
        }
        let file = &part.piece.file;
        let source = &bytes[(file.start - base) as usize..(file.end - base) as usize];
        let start = part.start as usize;
        let result = part.decode(source, decoder, |at, bytes| write(start + at, bytes));
        *outcome = Some(match result {
            Ok(ready) => {
                decoded += part.piece.decoded;
                Outcome::Ready(Box::new(ready))
            }
            // Treat invalid data as permanent for this version of the asset.
            Err(error) => Outcome::Failed {
                error,
                permanent: true,
            },
        });
    }
    decoded
}

enum Message {
    Finished(Finished),
    Mapped(Slot),
    /// The GPU could not return this many bytes to the reusable buffer pool.
    Lost(u64),
}

struct Finished {
    slot: Option<Slot>,
    parts: Vec<(Part, Outcome)>,
    stored: u64,
    read_bytes: u64,
    decoded_bytes: u64,
    read_us: u64,
    decode_us: u64,
}

/// Return the upload buffer and report unfinished parts as failures on drop, even if
/// the worker stops early or panics.
struct Job {
    tx: mpsc::Sender<Message>,
    slot: Option<Slot>,
    parts: Vec<(Part, Option<Outcome>)>,
    stored: u64,
    read_bytes: u64,
    decoded_bytes: u64,
    read_us: u64,
    decode_us: u64,
}
impl Drop for Job {
    fn drop(&mut self) {
        let _ = self.tx.send(Message::Finished(Finished {
            slot: self.slot.take(),
            parts: self
                .parts
                .drain(..)
                .map(|(part, outcome)| {
                    let outcome = outcome.unwrap_or(Outcome::Failed {
                        error: Error::Invalid("decode task stopped early"),
                        permanent: false,
                    });
                    (part, outcome)
                })
                .collect(),
            stored: self.stored,
            read_bytes: self.read_bytes,
            decoded_bytes: self.decoded_bytes,
            read_us: self.read_us,
            decode_us: self.decode_us,
        }));
    }
}

/// Find the exclusive end index and file range of adjacent parts from one asset.
fn run_end(parts: &[(Part, Option<Outcome>)], first: usize) -> (usize, Range<u64>) {
    let mut range = parts[first].0.piece.file.clone();
    let mut end = first + 1;
    while let Some((p, _)) = parts.get(end) {
        if !Arc::ptr_eq(&p.asset.0, &parts[first].0.asset.0) || p.piece.file.start != range.end {
            break;
        }
        range.end = p.piece.file.end;
        end += 1;
    }
    (end, range)
}

/// Read adjacent ranges together and decode each live part into the shared upload
/// buffer.
async fn work(mut job: Job, gauge: Arc<Gauge>) {
    let mut decoder = Decoder::new(&gauge);
    let mut first = 0;
    while first < job.parts.len() {
        let (end, range) = run_end(&job.parts, first);
        let run = first..end;
        first = end;
        let cancels: Vec<_> = job.parts[run.clone()]
            .iter()
            .map(|(p, _)| p.cancel.clone())
            .collect();
        let time = Instant::now();
        let bytes = if cancels.iter().all(|c| c.is_set()) {
            None
        } else {
            let asset = job.parts[run.start].0.asset.clone();
            let want = range.clone();
            // Separate the read from decoding so cancellation can free the job's
            // budget while a blocking read finishes.
            let read = IoTaskPool::get().spawn(async move {
                let source = &asset.stream().expect("streamed asset").source;
                source.read(want).await
            });
            unless_cancelled(read, &cancels).await
        };
        job.read_us += time.elapsed().as_micros() as u64;
        let Some(bytes) = bytes else {
            for (_, outcome) in &mut job.parts[run] {
                *outcome = Some(Outcome::Cancelled);
            }
            continue;
        };
        let bytes = bytes.and_then(|b| {
            if b.len() as u64 == range.end - range.start {
                Ok(b)
            } else {
                Err(std::io::ErrorKind::UnexpectedEof.into())
            }
        });
        let bytes = match bytes {
            Ok(b) => b,
            Err(e) => {
                for (_, outcome) in &mut job.parts[run] {
                    *outcome = Some(Outcome::Failed {
                        error: std::io::Error::new(e.kind(), e.to_string()).into(),
                        permanent: false,
                    });
                }
                continue;
            }
        };
        job.read_bytes += bytes.len() as u64;
        let time = Instant::now();
        let slot = job.slot.as_ref().expect("job owns its upload buffer");
        // Map from zero to meet the eight-byte alignment requirement. Individual
        // fields can begin on four-byte boundaries.
        match slot.buffer.slice(..).get_mapped_range_mut() {
            Ok(mut view) => {
                let write = |at: usize, bytes: &[u8]| {
                    view.slice(at..at + bytes.len()).copy_from_slice(bytes);
                };
                job.decoded_bytes += fill(
                    &mut job.parts[run],
                    (range.start, &bytes),
                    &mut decoder,
                    write,
                );
            }
            Err(_) => {
                for (_, outcome) in &mut job.parts[run] {
                    *outcome = Some(Outcome::Failed {
                        error: Error::Invalid("upload buffer is not mapped"),
                        permanent: false,
                    });
                }
            }
        }
        job.decode_us += time.elapsed().as_micros() as u64;
    }
}

struct Fault {
    asset: Weak<crate::stream::Backing>,
    attempts: u32,
    until: u32,
    permanent: bool,
}
impl Fault {
    fn blocks(&self, asset: &VoxletAsset, frame: u32) -> bool {
        std::ptr::eq(self.asset.as_ptr(), Arc::as_ptr(&asset.0))
            && (self.permanent || (frame.wrapping_sub(self.until) as i32) < 0)
    }
}

/// Track pending loads, reusable upload buffers and retry state across frames.
pub(super) struct Loads {
    tx: mpsc::Sender<Message>,
    // The mutex makes the resource thread-safe. Only the render thread drains the
    // channel.
    rx: Mutex<mpsc::Receiver<Message>>,
    free: Vec<Slot>,
    ready: VecDeque<Finished>,
    faults: HashMap<Key, Fault>,
    staging: u64,
    stored: u64,
    jobs: usize,
    mapping: usize,
    idle: u32,
    /// Consecutive frames in which the upload budget blocked all waiting copies.
    held: u32,
    serial: u64,
    gauge: Arc<Gauge>,
    /// Last pair of limits that triggered a warning.
    warned: Option<(u64, u64)>,
    pub stats: VoxletStreamStats,
}
impl Default for Loads {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            tx,
            rx: Mutex::new(rx),
            free: vec![],
            ready: default(),
            faults: default(),
            staging: 0,
            stored: 0,
            jobs: 0,
            mapping: 0,
            idle: 0,
            held: 0,
            serial: 0,
            gauge: default(),
            warned: None,
            stats: default(),
        }
    }
}

impl Loads {
    /// Start a frame with the latest public totals and clear the per-frame request
    /// counts.
    pub fn resume(&mut self, public: VoxletStreamStats) {
        if public.peak_workspace_bytes < self.stats.peak_workspace_bytes {
            self.gauge.restart();
        }
        self.stats = VoxletStreamStats {
            deferred_levels: 0,
            over_budget_levels: 0,
            ..public
        };
    }

    /// Check whether any required chunk exceeds a hard limit before reserving space
    /// or continuing under new limits.
    pub fn over_budget(
        &mut self,
        asset: &VoxletAsset,
        level: usize,
        limits: VoxletStreaming,
    ) -> bool {
        let (decoded, stored) = asset.stream().expect("streamed asset").needs[level];
        let over = decoded > limits.staging_bytes || stored > limits.compressed_bytes;
        if over {
            self.stats.over_budget_levels += 1;
            let budget = (limits.staging_bytes, limits.compressed_bytes);
            if self.warned.replace(budget) != Some(budget) {
                tracing::warn!(
                    "Voxlets mip {level} needs {decoded} staging and {stored} compressed \
                     bytes, over the limits of {} and {}. Such mips keep a coarser one",
                    budget.0,
                    budget.1
                );
            }
        }
        over
    }

    /// Check the pause setting, pending load count and retry delay before reserving
    /// GPU space.
    pub fn admits(
        &self,
        key: Key,
        asset: &VoxletAsset,
        frame: u32,
        loading: usize,
        limits: VoxletStreaming,
    ) -> bool {
        !limits.paused
            && loading < limits.jobs.max(1).saturating_mul(2)
            && !self
                .faults
                .get(&key)
                .is_some_and(|f| f.blocks(asset, frame))
    }

    /// Start a new request and check its material format against the fallback.
    pub fn begin(&mut self, asset: &VoxletAsset, level: usize) -> Load {
        self.serial += 1;
        let stream = asset.stream().expect("streamed asset");
        let d = &stream.directory;
        Load {
            id: self.serial,
            cancel: default(),
            next: 0,
            busy: false,
            check: FieldCheck::new(d.levels()[level], d.layout()).matching(&stream.fallback),
            started: Instant::now(),
        }
    }

    /// Collect completed jobs and reclaim upload buffers after their GPU copies
    /// finish.
    pub fn collect(&mut self, dev: &wgpu::Device, limits: VoxletStreaming) {
        if self.mapping > 0 {
            let _ = dev.poll(wgpu::PollType::Poll);
        }
        let messages: Vec<_> = self.rx.get_mut().unwrap().try_iter().collect();
        for message in messages {
            match message {
                Message::Finished(done) => {
                    self.jobs -= 1;
                    self.stored -= done.stored;
                    let s = &mut self.stats;
                    s.bytes_read += done.read_bytes;
                    s.bytes_decoded += done.decoded_bytes;
                    s.read_us += done.read_us;
                    s.decode_us += done.decode_us;
                    self.ready.push_back(done);
                }
                Message::Mapped(slot) => {
                    self.mapping -= 1;
                    self.free.push(slot);
                }
                Message::Lost(size) => {
                    self.mapping -= 1;
                    self.staging -= size;
                }
            }
        }
        self.faults.retain(|_, f| f.asset.strong_count() > 0);
        self.idle = if self.jobs == 0 && self.ready.is_empty() {
            self.idle.saturating_add(1)
        } else {
            0
        };
        while !self.free.is_empty()
            && (self.staging > limits.staging_bytes || self.idle > IDLE_FRAMES)
        {
            self.release(0);
        }
    }

    fn release(&mut self, index: usize) {
        self.staging -= self.free.swap_remove(index).size;
    }

    /// Bytes available for one new buffer after reclaiming idle buffers, capped by
    /// the device limit.
    fn available(&self, limits: VoxletStreaming, largest: u64) -> u64 {
        let idle: u64 = self.free.iter().map(|s| s.size).sum();
        limits
            .staging_bytes
            .saturating_sub(self.staging - idle)
            .min(largest)
    }

    /// Reuse the smallest suitable buffer or allocate one. Keep `len` within
    /// [`Self::available`].
    fn slot(&mut self, len: u64, limits: VoxletStreaming, dev: &wgpu::Device) -> Option<Slot> {
        // A returned buffer may predate a reduction in the staging limit.
        while self.staging > limits.staging_bytes && !self.free.is_empty() {
            self.release(0);
        }
        if let Some(i) = (0..self.free.len())
            .filter(|&i| self.free[i].size >= len)
            .min_by_key(|&i| self.free[i].size)
        {
            return Some(self.free.swap_remove(i));
        }
        let largest = dev.limits().max_buffer_size;
        let room = |used: u64| limits.staging_bytes.saturating_sub(used).min(largest);
        // Release undersized idle buffers to make room for the preferred allocation.
        let want = slot_size(len, limits, room(0));
        while room(self.staging) < want && !self.free.is_empty() {
            self.release(0);
        }
        let size = slot_size(len, limits, room(self.staging));
        if size < len {
            return None;
        }
        self.staging += size;
        self.stats.peak_staging_bytes = self.stats.peak_staging_bytes.max(self.staging);
        Some(Slot {
            buffer: dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Voxlets upload"),
                size,
                usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            }),
            size,
        })
    }

    /// Submit copies after GPU ranges are fixed for the frame and before choosing
    /// draws. Make complete levels available and return the number of GPU bytes
    /// released by failed loads.
    pub fn publish(
        &mut self,
        buffers: &mut HashMap<Key, Resident>,
        stats: &mut VoxletStats,
        frame: u32,
        limit: usize,
        (dev, queue): (&wgpu::Device, &wgpu::Queue),
    ) -> usize {
        let mut released = 0;
        let live = |buffers: &HashMap<Key, Resident>, p: &Part| {
            buffers
                .get(&p.key)
                .and_then(|r| r.load.as_ref())
                .is_some_and(|l| l.id == p.id)
        };
        let mut encoder = None;
        let mut copied = vec![];
        let mut turn = Turn {
            limit,
            overdue: self.held >= HELD_FRAMES,
            blocked: false,
        };
        for done in std::mem::take(&mut self.ready) {
            let bytes = done
                .parts
                .iter()
                .filter(|(p, o)| matches!(o, Outcome::Ready(_)) && live(buffers, p))
                .map(|(p, _)| p.piece.decoded as usize)
                .sum::<usize>();
            // Process jobs with no live copies even when the upload budget is
            // exhausted.
            if bytes > 0 && !turn.admits(bytes, stats.uploaded_bytes) {
                self.ready.push_back(done);
                continue;
            }
            let slot = done.slot;
            if let Some(slot) = slot.as_ref().filter(|_| bytes > 0) {
                slot.buffer.unmap();
            }
            for (part, outcome) in done.parts {
                if !live(buffers, &part) {
                    self.stats.stale_pieces += 1;
                    continue;
                }
                let resident = buffers.get_mut(&part.key).unwrap();
                match outcome {
                    Outcome::Ready(ready) => {
                        let load = resident.load.as_mut().unwrap();
                        encoder
                            .get_or_insert_with(|| dev.create_command_encoder(&default()))
                            .copy_buffer_to_buffer(
                                &slot.as_ref().unwrap().buffer,
                                part.start,
                                &resident.buffer.buffer,
                                resident.buffer.offset + part.dest,
                                part.piece.decoded,
                            );
                        load.busy = false;
                        load.next = part.piece.chunks.end;
                        load.check = ready.check;
                        if part.piece.last {
                            let time = load.started.elapsed().as_micros() as u64;
                            self.stats.max_level_us = self.stats.max_level_us.max(time);
                            self.stats.published_levels += 1;
                            // Transfer cut data from temporary workspace to the
                            // resident `cut_bytes` total.
                            resident.cuts = ready.cuts.map(|(cuts, _)| Arc::new(cuts));
                            resident.load = None;
                            self.faults.remove(&part.key);
                        }
                    }
                    Outcome::Failed { error, permanent } => {
                        let fault = self.faults.entry(part.key).or_insert_with(|| Fault {
                            asset: Arc::downgrade(&part.asset.0),
                            attempts: 0,
                            until: 0,
                            permanent,
                        });
                        if !std::ptr::eq(fault.asset.as_ptr(), Arc::as_ptr(&part.asset.0)) {
                            fault.asset = Arc::downgrade(&part.asset.0);
                            fault.attempts = 0;
                        }
                        fault.permanent = permanent;
                        fault.until = frame.wrapping_add(30 << fault.attempts.min(6));
                        fault.attempts = fault.attempts.saturating_add(1);
                        self.stats.failed_levels += 1;
                        tracing::warn!(
                            "Voxlets mip {} unavailable, keeping a coarser one: {error}",
                            part.key.1
                        );
                        if let Some(r) = buffers.remove(&part.key) {
                            released += r.buffer.size as usize;
                        }
                    }
                    // Cancellation follows removal of the corresponding load.
                    Outcome::Cancelled => self.stats.stale_pieces += 1,
                }
            }
            stats.uploaded_bytes += bytes;
            self.stats.bytes_copied += bytes as u64;
            if let Some(slot) = slot {
                if bytes > 0 {
                    copied.push(slot);
                } else {
                    self.free.push(slot);
                }
            }
        }
        self.held = if turn.blocked && copied.is_empty() {
            self.held.saturating_add(1)
        } else {
            0
        };
        if let Some(e) = encoder {
            queue.submit([e.finish()]);
        }
        // A buffer can be mapped for writing again only after the GPU finishes
        // reading it.
        for slot in copied {
            self.mapping += 1;
            let tx = self.tx.clone();
            let buffer = slot.buffer.clone();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Write, move |result| {
                    let _ = tx.send(match result {
                        Ok(()) => Message::Mapped(slot),
                        Err(_) => Message::Lost(slot.size),
                    });
                });
        }
        released
    }

    /// Schedule waiting requests in order while job slots and memory remain
    /// available.
    pub fn dispatch(
        &mut self,
        buffers: &mut HashMap<Key, Resident>,
        order: &[Key],
        limits: VoxletStreaming,
        dev: &wgpu::Device,
    ) {
        while !limits.paused && self.jobs < limits.jobs.max(1) {
            let room = Room {
                batch: limits.batch_bytes,
                staging: self.available(limits, dev.limits().max_buffer_size),
                stored: limits.compressed_bytes.saturating_sub(self.stored),
            };
            let waiting = order.iter().filter_map(|&key| {
                let r = buffers.get(&key)?;
                let load = r.load.as_ref().filter(|l| !l.busy)?;
                Some((key, &r.asset.stream()?.directory, load.next))
            });
            let batch = plan(waiting, room);
            if batch.is_empty() {
                return;
            }
            let decoded = batch.iter().map(|(_, p)| p.decoded).sum();
            let stored = batch.iter().map(|(_, p)| p.stored()).sum();
            let Some(slot) = self.slot(decoded, limits, dev) else {
                return;
            };
            let mut start = 0;
            let parts = batch
                .into_iter()
                .map(|(key, piece)| {
                    let r = buffers.get_mut(&key).unwrap();
                    let load = r.load.as_mut().unwrap();
                    load.busy = true;
                    let chunks = r.asset.stream().unwrap().directory.field_chunks(key.1);
                    let part = Part {
                        key,
                        id: load.id,
                        asset: r.asset.clone(),
                        start,
                        dest: chunks[..piece.chunks.start]
                            .iter()
                            .map(|c| u64::from(c.decoded))
                            .sum(),
                        check: load.check,
                        cancel: load.cancel.clone(),
                        piece,
                    };
                    start += part.piece.decoded;
                    (part, None)
                })
                .collect();
            self.jobs += 1;
            self.stored += stored;
            self.stats.jobs += 1;
            self.stats.peak_compressed_bytes = self.stats.peak_compressed_bytes.max(self.stored);
            let job = Job {
                tx: self.tx.clone(),
                slot: Some(slot),
                parts,
                stored,
                read_bytes: 0,
                decoded_bytes: 0,
                read_us: 0,
                decode_us: 0,
            };
            AsyncComputeTaskPool::get()
                .spawn(work(job, self.gauge.clone()))
                .detach();
        }
    }

    /// Refresh memory and load counts for the current frame.
    pub fn snapshot(&mut self, buffers: &HashMap<Key, Resident>) -> VoxletStreamStats {
        self.stats.active_jobs = self.jobs;
        self.stats.staging_bytes = self.staging;
        self.stats.compressed_bytes = self.stored;
        // Include allocations that survived a counter reset in the new peaks.
        let s = &mut self.stats;
        s.peak_staging_bytes = s.peak_staging_bytes.max(self.staging);
        s.peak_compressed_bytes = s.peak_compressed_bytes.max(self.stored);
        (s.workspace_bytes, s.peak_workspace_bytes) = self.gauge.read();
        s.loading_levels = 0;
        s.cut_bytes = 0;
        for r in buffers.values() {
            s.loading_levels += usize::from(r.load.is_some());
            s.cut_bytes += r.cuts.as_ref().map_or(0, |c| c.heap_bytes());
        }
        self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxlets_core::stream::{self, Options};

    const ALL: Room = Room {
        batch: u64::MAX,
        staging: u64::MAX,
        stored: u64::MAX,
    };

    fn file(chunk_bytes: Option<u32>) -> Vec<u8> {
        let mut grid = Grid {
            lower: Vec3::ZERO,
            edge: 0.25,
            dims: UVec3::splat(32),
        };
        let mut levels = vec![];
        for _ in 0..3 {
            let cell = [0xff00, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0];
            let cells = (0..grid.cells() / 64).map(|b| (b * 64 + b % 64, cell));
            levels.push(Level::pack(grid, Fit::Scalar, cells).unwrap());
            grid = voxlets_core::cluster_grid(grid);
        }
        let mut out = vec![];
        let options = Options {
            chunk_bytes,
            ..default()
        };
        stream::write(
            &Voxels::exact([3; 32], levels).unwrap(),
            options,
            |_| Ok(None),
            &mut out,
        )
        .unwrap();
        out
    }
    fn open(bytes: &[u8]) -> VoxletAsset {
        bevy::tasks::block_on(VoxletAsset::open(Arc::new(crate::MemoryRanges(
            bytes.into(),
        ))))
        .unwrap()
    }
    fn part(asset: &VoxletAsset, level: usize, piece: Piece, check: FieldCheck) -> Part {
        Part {
            key: (AssetId::default(), level),
            id: 1,
            asset: asset.clone(),
            piece,
            start: 0,
            dest: 0,
            check,
            cancel: default(),
        }
    }

    #[test]
    fn pieces_respect_both_budgets_and_cover_each_chunk_once() {
        let bytes = file(Some(256));
        let asset = open(&bytes);
        let d = asset.directory().unwrap();
        let count = d.field_chunks(0).len();
        assert!(count > 8);
        for batch in [0, 256, 700, 4096, u64::MAX] {
            let room = Room { batch, ..ALL };
            let mut next = 0;
            let mut end = d.field_range(0).start;
            loop {
                let p = piece(d, 0, next, room, true).unwrap();
                assert_eq!((p.chunks.start, p.file.start), (next, end));
                assert!(p.decoded <= batch.max(256));
                next = p.chunks.end;
                end = p.file.end;
                assert_eq!(p.last, next == count);
                if p.last {
                    let cut = d.cut_chunk(0).unwrap();
                    assert_eq!(end, cut.offset + u64::from(cut.stored));
                    break;
                }
            }
            assert!(piece(d, 0, next, room, true).is_none());
        }
        assert!(piece(d, 0, 0, Room { batch: 255, ..ALL }, false).is_none());
        // Even a job's first chunk must fit both hard limits.
        for first in [false, true] {
            for room in [
                Room {
                    staging: 255,
                    ..ALL
                },
                Room { stored: 255, ..ALL },
            ] {
                assert!(piece(d, 0, 0, room, first).is_none());
            }
            let two = Room { stored: 600, ..ALL };
            assert_eq!(piece(d, 0, 0, two, first).unwrap().chunks, 0..2);
        }
    }

    #[test]
    fn oversized_requests_do_not_hold_up_smaller_ones() {
        let (whole, split) = (file(None), file(Some(256)));
        let (whole, split) = (open(&whole), open(&split));
        let (a, b) = (whole.directory().unwrap(), split.directory().unwrap());
        let key = |level| (AssetId::default(), level);
        let (decoded, stored) = whole.stream().unwrap().needs[0];
        assert_eq!(decoded, u64::from(a.levels()[0].field_bytes));
        assert!(stored > decoded);
        for room in [
            Room {
                staging: decoded - 4,
                ..ALL
            },
            Room {
                stored: stored - 1,
                ..ALL
            },
        ] {
            let batch = plan([(key(0), a, 0), (key(1), b, 0)].into_iter(), room);
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].0, key(1));
        }
        let both = plan([(key(0), a, 0), (key(1), b, 0)].into_iter(), ALL);
        assert_eq!(both.len(), 2);
        // Check the combined allocations against each hard limit.
        for staging in (0..6000).step_by(236) {
            let room = Room {
                staging,
                stored: 1500,
                ..ALL
            };
            let requests = (0..8).map(|i| (key(i % 2), b, 0));
            let batch = plan(requests, room);
            assert!(batch.iter().map(|(_, p)| p.decoded).sum::<u64>() <= staging);
            assert!(batch.iter().map(|(_, p)| p.stored()).sum::<u64>() <= 1500);
            assert_eq!(batch.is_empty(), staging < 256);
        }
    }

    #[test]
    fn upload_buffers_never_exceed_the_staging_limit() {
        let base = VoxletStreaming::default();
        assert_eq!(slot_size(4, base, base.staging_bytes), 1 << 20);
        assert_eq!(slot_size(3 << 20, base, base.staging_bytes), 3 << 20);
        // Respect the exact byte limit even below the usual alignment.
        for limit in [0, 3, 4, 42_148, 65_535, 65_537, 100_003, u64::MAX] {
            for batch_bytes in [0, 1, 70_000, u64::MAX] {
                for jobs in [0, 1, 7, usize::MAX] {
                    let limits = VoxletStreaming {
                        batch_bytes,
                        staging_bytes: limit,
                        jobs,
                        ..base
                    };
                    for room in [limit, limit / 2] {
                        for len in [4, 42_148, 65_536] {
                            let size = slot_size(len, limits, room);
                            assert!(size <= room && size.is_multiple_of(4));
                            assert_eq!(size >= len, len <= room);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn over_budget_mips_wait_for_different_limits() {
        let asset = open(&file(None));
        let (decoded, stored) = asset.stream().unwrap().needs[0];
        let mut loads = Loads::default();
        let exact = VoxletStreaming {
            staging_bytes: decoded,
            compressed_bytes: stored,
            batch_bytes: 0,
            jobs: 0,
            ..default()
        };
        assert!(!loads.over_budget(&asset, 0, exact));
        assert_eq!(loads.warned, None);
        for small in [
            VoxletStreaming {
                staging_bytes: decoded - 1,
                ..exact
            },
            VoxletStreaming {
                compressed_bytes: stored - 1,
                ..exact
            },
            VoxletStreaming {
                staging_bytes: 0,
                compressed_bytes: 0,
                ..exact
            },
        ] {
            loads.stats.over_budget_levels = 0;
            for frame in 1..4 {
                assert!(loads.over_budget(&asset, 0, small));
                assert_eq!(loads.stats.over_budget_levels, frame);
                let budget = (small.staging_bytes, small.compressed_bytes);
                assert_eq!(loads.warned, Some(budget));
            }
        }
        assert!(!loads.over_budget(&asset, 0, exact));
        // Check arithmetic near the largest representable sizes.
        let key = (AssetId::default(), 0);
        for n in [0, u64::MAX] {
            let limits = VoxletStreaming {
                paused: false,
                batch_bytes: n,
                staging_bytes: n,
                compressed_bytes: n,
                jobs: n as usize,
            };
            assert_eq!(loads.over_budget(&asset, 0, limits), n == 0);
            assert!(loads.admits(key, &asset, 0, 1, limits));
            assert_eq!(loads.available(limits, 1 << 28), n.min(1 << 28));
        }
    }

    #[test]
    fn batched_parts_land_at_word_offsets_in_one_mapping() {
        // Each nonfinal chunk shifts the next start by four bytes modulo eight.
        let bytes = file(Some(252));
        let asset = open(&bytes);
        let d = asset.directory().unwrap();
        let mut expected = vec![];
        let mut parts = vec![];
        let mut start = 0;
        for level in [1, 0] {
            let mut check = FieldCheck::new(d.levels()[level], d.layout());
            let mut next = 0;
            let room = Room { batch: 0, ..ALL };
            while let Some(p) = piece(d, level, next, room, true) {
                let source = &bytes[p.file.start as usize..p.file.end as usize];
                expected.extend_from_slice(&source[..p.decoded as usize]);
                next = p.chunks.end;
                let mut part = part(&asset, level, p, check);
                part.start = start;
                start += part.piece.decoded;
                check = part
                    .decode(source, &mut Decoder::default(), |_, _| {})
                    .unwrap()
                    .check;
                parts.push((part, None));
            }
        }
        assert!(parts.iter().filter(|(p, _)| p.start % 8 == 4).count() > 8);
        let gauge = Arc::default();
        let mut decoder = Decoder::new(&gauge);
        let mut slot = vec![0u8; start as usize];
        let (end, range) = run_end(&parts, 0);
        assert_eq!(end, parts.len());
        let source = &bytes[range.start as usize..range.end as usize];
        let decoded = fill(
            &mut parts,
            (range.start, source),
            &mut decoder,
            |at, bytes| slot[at..at + bytes.len()].copy_from_slice(bytes),
        );
        assert_eq!(decoded, start);
        assert!(slot == expected);
        // Keep temporary cut data in the workspace total until publication.
        let cuts: usize = parts
            .iter()
            .filter_map(|(_, o)| match o {
                Some(Outcome::Ready(r)) => r.cuts.as_ref(),
                _ => panic!("missing result"),
            })
            .map(|(c, _)| c.heap_bytes())
            .sum();
        drop(decoder);
        let (now, peak) = gauge.read();
        assert!(cuts > 0 && now == cuts as u64 && peak > now);
        drop(parts);
        assert_eq!(gauge.read(), (0, peak));
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn workspace_peak_includes_overlapping_decoders() {
        let raw = vec![7u8; 300 << 10];
        let mut encoder = stream::frames::Encoder::new(3).unwrap();
        let frame = encoder.compress(&raw).unwrap().unwrap();
        let chunk = stream::Chunk {
            offset: 0,
            stored: frame.len() as u32,
            decoded: raw.len() as u32,
            crc: stream::crc32(&frame),
            codec: stream::Codec::Zstd,
        };
        let gauge = Arc::default();
        let mut outer = Decoder::new(&gauge);
        let mut one = 0;
        decode_parts(&mut outer, &chunk, &frame, |_| {
            // The first output callback should already account for the decoder's
            // history.
            one = gauge.read().0;
            assert!(one > raw.len() as u64);
            let mut inner = Decoder::new(&gauge);
            decode_parts(&mut inner, &chunk, &frame, |_| Ok(()))
        })
        .unwrap();
        drop(outer);
        assert_eq!(gauge.read(), (0, 2 * one));
    }

    #[test]
    fn split_decodes_match_the_archive_and_reject_changed_bytes() {
        for chunk_bytes in [None, Some(256)] {
            let bytes = file(chunk_bytes);
            let asset = open(&bytes);
            let d = asset.directory().unwrap();
            let mut archive = stream::Archive::open(std::io::Cursor::new(&bytes), 1 << 20).unwrap();
            for level in 0..2 {
                let size = d.levels()[level].field_bytes as usize;
                let mut expected = vec![0; size];
                archive
                    .read_field(level, &mut expected, |_, _| unreachable!())
                    .unwrap();
                let mut check = FieldCheck::new(d.levels()[level], d.layout());
                let mut actual = vec![];
                let mut next = 0;
                loop {
                    let p = piece(d, level, next, Room { batch: 1000, ..ALL }, true).unwrap();
                    let part = part(&asset, level, p.clone(), check);
                    let source = &bytes[p.file.start as usize..p.file.end as usize];
                    let mut out = vec![];
                    let mut decoder = Decoder::default();
                    let ready = part
                        .decode(source, &mut decoder, |at, bytes| {
                            assert_eq!(at, out.len());
                            out.extend_from_slice(bytes);
                        })
                        .unwrap();
                    assert_eq!(out.len() as u64, p.decoded);
                    // Count the final field chunk and its cut data in the same read.
                    for i in [0, source.len() / 2, source.len() - 1] {
                        let mut bad = source.to_vec();
                        bad[i] ^= 1;
                        assert!(part.decode(&bad, &mut decoder, |_, _| {}).is_err());
                    }
                    assert_eq!(ready.cuts.is_some(), p.last);
                    if let Some((cuts, _)) = ready.cuts {
                        let same = archive.read_cuts(level, |_, _| unreachable!()).unwrap();
                        assert_eq!(Some(cuts), same);
                    }
                    check = ready.check;
                    next = p.chunks.end;
                    actual.extend(out);
                    if p.last {
                        break;
                    }
                }
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn neighbouring_mips_share_a_read_but_other_files_do_not() {
        let bytes = file(None);
        let (a, b) = (open(&bytes), open(&bytes));
        let part = |asset: &VoxletAsset, level| {
            let d = asset.directory().unwrap();
            let p = piece(d, level, 0, ALL, true).unwrap();
            let check = FieldCheck::new(d.levels()[level], d.layout());
            (part(asset, level, p, check), None)
        };
        // Request coarser levels first to match the file order.
        let parts = [part(&a, 1), part(&a, 0), part(&b, 1), part(&b, 1)];
        let (end, range) = run_end(&parts, 0);
        assert_eq!(end, 2);
        assert_eq!(range.end, bytes.len() as u64);
        assert_eq!(run_end(&parts, 2).0, 3);
        assert_eq!(run_end(&parts, 3).0, 4);
    }

    #[test]
    fn an_abandoned_job_reports_a_retryable_failure() {
        let asset = open(&file(None));
        let d = asset.directory().unwrap();
        let p = piece(d, 0, 0, ALL, true).unwrap();
        let (tx, rx) = mpsc::channel();
        drop(Job {
            tx,
            slot: None,
            parts: vec![(
                part(&asset, 0, p, FieldCheck::new(d.levels()[0], d.layout())),
                None,
            )],
            stored: 7,
            read_bytes: 0,
            decoded_bytes: 0,
            read_us: 0,
            decode_us: 0,
        });
        let Ok(Message::Finished(done)) = rx.recv() else {
            panic!("missing report")
        };
        assert_eq!(done.stored, 7);
        assert!(matches!(
            done.parts[0].1,
            Outcome::Failed {
                permanent: false,
                ..
            }
        ));
    }

    #[test]
    fn faults_back_off_and_do_not_survive_a_replacement() {
        let bytes = file(None);
        let (a, b) = (open(&bytes), open(&bytes));
        let mut loads = Loads::default();
        let key = (AssetId::default(), 0);
        let limits = VoxletStreaming::default();
        let mut fault = Fault {
            asset: Arc::downgrade(&a.0),
            attempts: 1,
            until: 5,
            permanent: false,
        };
        // Check retry timing across frame counter wraparound.
        assert!(fault.blocks(&a, u32::MAX));
        assert!(fault.blocks(&a, 4) && !fault.blocks(&a, 5));
        assert!(!fault.blocks(&b, 4));
        fault.permanent = true;
        loads.faults.insert(key, fault);
        assert!(!loads.admits(key, &a, 9000, 0, limits));
        assert!(loads.admits(key, &b, 9000, 0, limits));
        assert!(!loads.admits(key, &b, 9000, 2 * limits.jobs, limits));
        let paused = VoxletStreaming {
            paused: true,
            ..limits
        };
        assert!(!loads.admits(key, &b, 9000, 0, paused));
    }

    #[test]
    fn resetting_the_public_counters_restarts_totals_and_peaks() {
        let mut loads = Loads::default();
        let none = HashMap::new();
        drop(Hold::new(&loads.gauge, 100));
        let held = Hold::new(&loads.gauge, 30);
        loads.stats.bytes_read = 7;
        loads.staging = 64;
        let public = loads.snapshot(&none);
        assert_eq!(
            (public.workspace_bytes, public.peak_workspace_bytes),
            (30, 100)
        );
        loads.resume(public);
        assert_eq!(loads.snapshot(&none).peak_workspace_bytes, 100);
        loads.resume(default());
        let fresh = loads.snapshot(&none);
        assert_eq!((fresh.bytes_read, fresh.peak_staging_bytes), (0, 64));
        assert_eq!(fresh.peak_workspace_bytes, 30);
        drop(held);
    }

    /// Count wake-ups while polling the future manually.
    #[derive(Default)]
    struct Count(std::sync::atomic::AtomicUsize);
    impl std::task::Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn cancelling_every_request_ends_a_stuck_read() {
        let woken = Arc::new(Count::default());
        let waker = Waker::from(woken.clone());
        let mut cx = Context::from_waker(&waker);
        let cancels: [Arc<Cancel>; 2] = default();
        let mut wait = Box::pin(unless_cancelled(std::future::pending::<u8>(), &cancels));
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        // Keep the shared read alive for the remaining level.
        cancels[1].set();
        assert_eq!(woken.0.load(Ordering::SeqCst), 1);
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        cancels[0].set();
        assert_eq!(woken.0.load(Ordering::SeqCst), 2);
        assert_eq!(wait.as_mut().poll(&mut cx), Poll::Ready(None));
        // A completed read wins a race with cancellation.
        let mut done = Box::pin(unless_cancelled(std::future::ready(7), &cancels));
        assert_eq!(done.as_mut().poll(&mut cx), Poll::Ready(Some(7)));
    }

    #[test]
    fn steady_uploads_cannot_hold_back_a_decode_forever() {
        let turn = |held| Turn {
            limit: 100,
            overdue: held >= HELD_FRAMES,
            blocked: false,
        };
        // With uploads enabled, accept a job that fits or is the frame's first
        // upload.
        assert!(turn(0).admits(40, 60) && turn(0).admits(400, 0));
        assert!(!turn(0).admits(41, 60) && !turn(HELD_FRAMES - 1).admits(41, 60));
        // Allow one overdue copy through and preserve the remaining queue order.
        let mut late = turn(HELD_FRAMES);
        assert!(late.admits(41, 60));
        assert!(!late.admits(41, 101));
        assert!(!late.admits(1, 0));
        // A zero budget prevents uploads even after the waiting threshold.
        assert!(
            !Turn {
                limit: 0,
                ..turn(HELD_FRAMES)
            }
            .admits(1, 0)
        );
    }

    #[test]
    fn dropping_a_request_cancels_its_worker() {
        let asset = open(&file(None));
        let mut loads = Loads::default();
        let first = loads.begin(&asset, 0);
        let flag = first.cancel.clone();
        let second = loads.begin(&asset, 0);
        assert_ne!(first.id, second.id);
        drop(first);
        assert!(flag.is_set());
        assert!(!second.cancel.is_set());
    }
}

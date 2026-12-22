//! Refinement for streamed assets. A mip gets its final GPU range first and
//! stays out of every draw until its last checked chunk has been copied.
//!
//! Workers decode into mapped upload buffers. Only the render thread copies,
//! publishes and assigns work, so one frame sees one consistent set of mips.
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

const SLOT_ALIGN: u64 = 64 << 10;
/// Return idle upload buffers after this many frames without a request.
const IDLE_FRAMES: u32 = 120;
/// Frames that other uploads can hold back a finished decode.
const HELD_FRAMES: u32 = 8;

/// Render-world counters for streamed assets. Totals and peaks run from the
/// start of the app, or from when this resource was last set to its default.
/// The opening read of each asset is not included, see `Directory::head_len`.
#[derive(Resource, Default, Clone, Copy, Debug)]
pub struct VoxletStreamStats {
    /// Stored bytes returned by finished finer reads.
    pub bytes_read: u64,
    /// Field bytes decoded, before discarding any stale result.
    pub bytes_decoded: u64,
    /// Field bytes copied from upload buffers to their GPU ranges.
    pub bytes_copied: u64,
    /// Summed worker time waiting for reads and decoding. Jobs overlap.
    pub read_us: u64,
    pub decode_us: u64,
    pub jobs: u64,
    pub published_levels: u64,
    /// Mips dropped before publication because they were no longer needed.
    pub cancelled_levels: u64,
    /// Finished pieces discarded because their request had been replaced.
    pub stale_pieces: u64,
    pub failed_levels: u64,
    /// Longest request to publication for one mip.
    pub max_level_us: u64,
    /// Requests skipped this frame. The previous mip stays visible.
    pub deferred_levels: usize,
    /// Requests this frame that can never finish under the current
    /// [`VoxletStreaming`] limits. They are not read at all.
    pub over_budget_levels: usize,
    /// Mips with a reserved GPU range that cannot be drawn yet.
    pub loading_levels: usize,
    pub active_jobs: usize,
    /// All upload buffers, including decoded fields awaiting publication.
    pub staging_bytes: u64,
    pub peak_staging_bytes: u64,
    pub compressed_bytes: u64,
    pub peak_compressed_bytes: u64,
    /// Other worker memory: Zstandard contexts and windows, their output
    /// scratch, cut data being decoded, and decoded cut data awaiting
    /// publication. Limited by the number of jobs, not by a byte budget.
    pub workspace_bytes: u64,
    /// Largest sum that was really in use at once.
    pub peak_workspace_bytes: u64,
    /// CPU copies of cut scores and occupancy for resident mips.
    pub cut_bytes: usize,
}

/// Tells a worker that its mip is no longer wanted, even during a slow read.
#[derive(Default)]
struct Cancel {
    set: AtomicBool,
    // A mip has at most one worker at a time.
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
    /// Whether it is set. If not, wake the task once it is.
    fn watch(&self, cx: &Context<'_>) -> bool {
        *self.waker.lock().unwrap() = Some(cx.waker().clone());
        // Look after storing the waker, so a change in between is not missed.
        self.is_set()
    }
}

/// Wait for `read`, or return `None` as soon as every request is cancelled.
async fn unless_cancelled<T>(
    mut read: impl Future<Output = T> + Unpin,
    cancels: &[Arc<Cancel>],
) -> Option<T> {
    poll_fn(|cx| {
        if let Poll::Ready(value) = Pin::new(&mut read).poll(cx) {
            return Poll::Ready(Some(value));
        }
        // Watch every request, not just those before the first live one.
        let live = cancels.iter().filter(|c| !c.watch(cx)).count();
        if live == 0 {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    })
    .await
}

/// Decides which finished decodes can be copied within one frame's budget.
struct Turn {
    limit: usize,
    /// The oldest job has waited long enough to ignore other uploads.
    overdue: bool,
    blocked: bool,
}
impl Turn {
    /// `bytes` must not be zero. Later jobs wait behind a blocked one.
    fn admits(&mut self, bytes: usize, uploaded: usize) -> bool {
        let fits = uploaded == 0 || uploaded + bytes <= self.limit;
        self.blocked |= self.limit == 0 || !(fits || self.overdue);
        if !self.blocked {
            self.overdue = false;
        }
        !self.blocked
    }
}

/// Progress of a reserved mip. Dropping it cancels the outstanding work.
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

struct Slot {
    buffer: Buffer,
    size: u64,
}

/// Consecutive chunks of one mip, and their place in the upload buffer.
#[derive(Clone, Debug, PartialEq)]
struct Piece {
    chunks: Range<usize>,
    /// Stored bytes, including cut data after the last field chunk.
    file: Range<u64>,
    decoded: u64,
    last: bool,
}
impl Piece {
    fn stored(&self) -> u64 {
        self.file.end - self.file.start
    }
}

/// Bytes one more job may use.
#[derive(Clone, Copy)]
struct Room {
    /// Soft. The first chunk of a job may exceed it.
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

/// Fill one job in admission order. A request that does not fit now is passed
/// over, so it cannot hold up smaller ones.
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

/// Size of a new upload buffer for `len` bytes, at most `room`. Leave space
/// for the other jobs unless the request itself needs more.
fn slot_size(len: u64, limits: VoxletStreaming, room: u64) -> u64 {
    let share = limits.staging_bytes / limits.jobs.max(1) as u64;
    let size = len.max(limits.batch_bytes.min(share));
    // Whole mappings need a multiple of four. Fields always are one.
    size.checked_next_multiple_of(SLOT_ALIGN)
        .unwrap_or(u64::MAX)
        .min(room)
        & !3
}

struct Part {
    key: Key,
    id: u64,
    asset: VoxletAsset,
    piece: Piece,
    /// Start in the upload buffer.
    start: u64,
    /// Start in the field.
    dest: u64,
    check: FieldCheck,
    cancel: Arc<Cancel>,
}

struct Ready {
    check: FieldCheck,
    // Counted as workspace until the mip is published.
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
    /// `write` receives consecutive decoded bytes with their offset.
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
                // The directory fixes this size from the parent grid.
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

/// Decode parts sharing the read that starts at file offset `base`. `write`
/// receives offsets in the whole upload buffer. They are only multiples of
/// four, which is not enough to map each part separately.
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
            // The bytes are wrong for this directory. Only a new asset can
            // fix that.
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
    /// The device refused to map a buffer again.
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

/// Reports back when dropped, so an abandoned or panicking task can neither
/// leak its upload buffer nor leave a mip waiting forever.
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

/// Group neighbouring ranges of the same file into one read.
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
            // Dropping the task abandons a read that nothing needs, so a slow
            // source cannot keep this job's budgets.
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
        // Map from zero. A view has to start at a multiple of eight, while
        // half of all packed fields end at an odd word.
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

pub(super) struct Loads {
    tx: mpsc::Sender<Message>,
    // A system resource must be Sync. Only the render thread receives.
    rx: Mutex<mpsc::Receiver<Message>>,
    free: Vec<Slot>,
    ready: VecDeque<Finished>,
    faults: HashMap<Key, Fault>,
    staging: u64,
    stored: u64,
    jobs: usize,
    mapping: usize,
    idle: u32,
    /// Consecutive frames in which the upload budget let no decode through.
    held: u32,
    serial: u64,
    gauge: Arc<Gauge>,
    /// Limits already reported as too small.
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
    /// Continue from the public counters, which may have been reset.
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

    /// Whether a mip can never finish under these limits. Checked before
    /// reserving anything for it, and again whenever the limits change.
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

    /// Whether to reserve a GPU range for another mip now.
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

    /// Take finished decodes and buffers whose copies the GPU has completed.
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

    /// Staging a new job can use, once idle buffers are replaced.
    fn available(&self, limits: VoxletStreaming, largest: u64) -> u64 {
        let idle: u64 = self.free.iter().map(|s| s.size).sum();
        limits
            .staging_bytes
            .saturating_sub(self.staging - idle)
            .min(largest)
    }

    /// `len` must not exceed [`Self::available`].
    fn slot(&mut self, len: u64, limits: VoxletStreaming, dev: &wgpu::Device) -> Option<Slot> {
        // A cancelled job can return a buffer made under a higher limit.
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
        // Every idle buffer is too small. Replace them before settling for
        // a smaller one.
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

    /// Copy finished pieces into their reserved ranges. Call after the ranges
    /// have settled for this frame and before collecting draws. Returns the
    /// field bytes of failed mips, whose ranges have been given up.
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
            // Failed and cancelled work costs nothing, so it never waits.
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
                            // From here on they count as `cut_bytes`.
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
                    // The flag is set only after the request was dropped.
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
        // Mapping resolves only after the submission above has finished, so
        // a buffer can never be overwritten under a pending copy.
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

    /// Start as many decodes as the budgets allow, in admission order.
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

    pub fn snapshot(&mut self, buffers: &HashMap<Key, Resident>) -> VoxletStreamStats {
        self.stats.active_jobs = self.jobs;
        self.stats.staging_bytes = self.staging;
        self.stats.compressed_bytes = self.stored;
        // Work that was already running when the counters were reset.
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
        // Only the batch size gives way, even for the first chunk of a job.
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
        // Totals never exceed a hard limit, whatever is requested.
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
        // Small and unaligned limits are not rounded up.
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
        // Extreme values must not overflow anywhere.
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
        // Every chunk except the last has a length of 4 modulo 8.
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
        // Cut data stays counted until its mip is published.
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
            // The window of this decoder exists before its first output.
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
                    // Includes the cut data after the final chunk.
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
        // Coarser mips are requested first and stored first.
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
        // The frame counter may wrap while a retry is pending.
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

    /// Counts wake-ups, to poll a future by hand.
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
        // One of two mips still needs the bytes.
        cancels[1].set();
        assert_eq!(woken.0.load(Ordering::SeqCst), 1);
        assert!(wait.as_mut().poll(&mut cx).is_pending());
        cancels[0].set();
        assert_eq!(woken.0.load(Ordering::SeqCst), 2);
        assert_eq!(wait.as_mut().poll(&mut cx), Poll::Ready(None));
        // Bytes that have arrived are used whatever was cancelled.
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
        // Within the budget, or alone in the frame, a job never waits.
        assert!(turn(0).admits(40, 60) && turn(0).admits(400, 0));
        assert!(!turn(0).admits(41, 60) && !turn(HELD_FRAMES - 1).admits(41, 60));
        // An overdue one goes ahead, but only one, and the rest keep order.
        let mut late = turn(HELD_FRAMES);
        assert!(late.admits(41, 60));
        assert!(!late.admits(41, 101));
        assert!(!late.admits(1, 0));
        // Zero turns uploads off, however long a job has waited.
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

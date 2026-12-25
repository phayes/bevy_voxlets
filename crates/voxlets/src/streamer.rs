//! Loads the voxels that views want, and drops others to stay within a memory budget.
//!
//! 1. Add a model with [`Streamer::add`]. Its coarsest voxels are ready at once.
//! 2. Draw with [`StreamedVoxels::current`]. The GPU works out which voxels each view wants, and
//!    draws the nearest coarser ones until they are loaded.
//! 3. Collect what the views want in [`Wants`]. A [`Renderer`](crate::renderer::Renderer) does
//!    this for you.
//! 4. Call [`Streamer::update`] once per frame, before drawing.
use crate::{
    Error, StoredLevel, StoredVoxels,
    draw::{Field, Memory, ModelVoxels, Pipelines, Reserved, VoxelSource, Voxels, Want},
    stored::Data,
};
use lodlets_core::{gpu::binding_limit, ids::ViewId};
use std::{
    collections::{BTreeMap, HashMap},
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, Weak,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};
use wgpu as w;

/// Reports after which voxels that nobody wants anymore are dropped.
const KEEP: u64 = 120;
/// Frames without being drawn after which a view no longer wants anything.
const IDLE: u32 = 30;
/// The wait before trying a failed read again. It doubles with each failure in a row.
const RETRY: Duration = Duration::from_millis(250);
/// How often the wait can double.
const DOUBLINGS: u32 = 6;

/// Loads one size of voxels. It mostly waits for the file, and then unpacks the data.
pub type Job = Pin<Box<dyn Future<Output = ()> + Send>>;

/// Runs a [`Job`] in the background.
pub type Spawn = Arc<dyn Fn(Job) + Send + Sync>;

/// How much a [`Streamer`] may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// GPU memory for all voxels, in bytes. The default is 256 MiB.
    ///
    /// The coarsest voxels of each model always stay loaded, even if they need more than this.
    /// So do models that were baked on the GPU.
    ///
    /// All voxels share a few large buffers, which also have some free space. That space isn't
    /// counted here. It's usually up to a quarter of the voxels' size, but can be more after many
    /// voxels were dropped.
    pub memory_bytes: u64,
    /// Bytes to hand to the GPU per frame. The default is 16 MiB. Voxels of one size are never
    /// split up, so a frame can exceed this with a single large one. Zero stops all uploads.
    pub upload_bytes: u64,
    /// How many sizes of voxels to load at the same time, at least one. The default is 32.
    pub jobs: usize,
    /// Memory for voxels on their way to the GPU, in bytes. Voxels that need more than this are
    /// never loaded. The default is 128 MiB.
    pub staging_bytes: u64,
    /// Memory for data read from files, in bytes. Voxels that need more than this are never
    /// loaded. The default is 128 MiB.
    pub compressed_bytes: u64,
    /// Start no new loads. Those already running still finish.
    pub paused: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            memory_bytes: 256 << 20,
            upload_bytes: 16 << 20,
            jobs: 32,
            staging_bytes: 128 << 20,
            compressed_bytes: 128 << 20,
            paused: false,
        }
    }
}

/// What a [`Streamer`] is doing, and what it has done since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Parts with only coarser voxels than the views want. This includes parts that aren't drawn
    /// yet but will be soon.
    pub coarse_parts: usize,
    /// Loads running now, including those waiting for their upload.
    pub jobs: usize,
    /// Bytes of voxels on their way to the GPU.
    pub staging_bytes: u64,
    /// Bytes of files being read or unpacked.
    pub compressed_bytes: u64,
    /// How many times voxels of one size were loaded.
    pub loaded: u64,
    pub loaded_bytes: u64,
    /// How many times voxels of one size were dropped.
    pub dropped: u64,
    /// Loads that were stopped because nobody wanted the voxels anymore.
    pub cancelled: u64,
    /// Reads that failed. They are tried again after a while.
    pub failed: u64,
    /// Sizes of voxels with damaged data. They are never loaded again.
    pub damaged: u64,
}

/// The voxels that each view wants.
#[derive(Debug, Default)]
pub struct Wants {
    /// What each view wants, and for how many frames in a row it hasn't been drawn.
    views: HashMap<ViewId, (Vec<Want>, u32)>,
    /// Set by each report.
    fresh: bool,
}

impl Wants {
    /// Replaces everything that a view wanted before.
    pub fn replace(&mut self, view: ViewId, wants: Vec<Want>) {
        self.views.entry(view).or_default().0 = wants;
        self.fresh = true;
    }

    /// Forgets views that are gone. Call this once per frame, and pass whether each view was
    /// drawn. Otherwise their voxels stay loaded.
    ///
    /// A view is forgotten after 30 frames without being drawn, so views don't have to be drawn
    /// in every frame.
    pub fn retain(&mut self, drawn: impl Fn(ViewId) -> bool) {
        self.views.retain(|&view, (_, idle)| {
            *idle = if drawn(view) { 0 } else { *idle + 1 };
            *idle < IDLE
        });
    }

    /// The finest level that any view wants of each part.
    fn merge(&self) -> HashMap<(u64, usize), usize> {
        let mut merged = HashMap::new();
        for want in self.views.values().flat_map(|(wants, _)| wants) {
            let level = merged.entry((want.model, want.part)).or_insert(want.level);
            *level = want.level.min(*level);
        }
        merged
    }
}

/// A model whose voxels a [`Streamer`] loads and drops. It stops when you drop this.
pub struct StreamedVoxels(Mutex<Arc<ModelVoxels>>);

impl StreamedVoxels {
    /// The voxels to draw. They only change in [`Streamer::update`].
    pub fn current(&self) -> Arc<ModelVoxels> {
        lock(&self.0).clone()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Loads and drops the voxels of any number of models that share a memory budget. Threads can
/// share it.
pub struct Streamer {
    state: Mutex<State>,
    spawn: Spawn,
    /// Memory that is never freed while its model exists.
    fixed: Memory,
    /// Memory of voxels that can be dropped, or are being loaded.
    streamed: Memory,
}

struct State {
    models: BTreeMap<u64, Model>,
    /// Counts reports, so that voxels don't get old while the GPU is behind.
    clock: u64,
    /// Number of the next job.
    next: u64,
    done: Receiver<Done>,
    reply: Sender<Done>,
    stats: Stats,
}

struct Model {
    voxels: Weak<StreamedVoxels>,
    /// `None` for parts that need no streaming.
    parts: Vec<Option<Part>>,
}

struct Part {
    stored: StoredVoxels,
    /// The coarsest level with voxels, which always stays loaded.
    pinned: usize,
    /// The finest level that isn't known to be damaged.
    intact: usize,
    /// This level and all coarser ones are ready to draw.
    loaded: usize,
    /// The finest level worth loading now.
    target: usize,
    /// When each level was last within the target.
    used: Vec<u64>,
    /// Failed reads in a row, and when to try again.
    failures: u32,
    retry: Option<Instant>,
    /// Whether a warning about voxels that are too large was logged.
    warned: bool,
    job: Option<Running>,
}

/// A load in progress. Dropping it stops the load.
struct Running {
    id: u64,
    level: usize,
    /// Moves to the voxels when they are uploaded.
    memory: Option<Reserved>,
    cancel: Arc<Cancel>,
    /// The loaded voxels, still mapped, and when they arrived.
    ready: Option<(w::Buffer, u64)>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.cancel.stop();
    }
}

/// The result of a job.
struct Done {
    model: u64,
    part: usize,
    job: u64,
    result: Result<w::Buffer, Error>,
}

impl Streamer {
    /// Pass how to run jobs, or `None` to start a thread for each one.
    pub fn new(spawn: Option<Spawn>) -> Self {
        let threads = || -> Spawn {
            Arc::new(|job| {
                let name = std::thread::Builder::new().name("Voxlets loading".into());
                // A job that can't start reports a failure when it's dropped.
                drop(name.spawn(move || pollster::block_on(job)));
            })
        };
        let (reply, done) = channel();
        Self {
            state: Mutex::new(State {
                models: BTreeMap::new(),
                clock: 0,
                next: 0,
                done,
                reply,
                stats: Stats::default(),
            }),
            spawn: spawn.unwrap_or_else(threads),
            fixed: Memory::default(),
            streamed: Memory::default(),
        }
    }

    /// GPU memory for the voxels of all models, including those being loaded. Leaves out free space
    /// in the buffers that they share. See [`Settings::memory_bytes`].
    pub fn bytes(&self) -> u64 {
        self.fixed.bytes() + self.streamed.bytes()
    }

    /// Prepares a model for drawing. Its finer voxels are loaded when a view wants them.
    ///
    /// This copies the coarsest voxels, so call it from a background thread if an app is drawing.
    /// Returns the same errors as [`ModelVoxels::new`].
    pub fn add<'a>(
        &self,
        device: &w::Device,
        pipelines: &Pipelines,
        parts: impl IntoIterator<Item = VoxelSource<'a>>,
    ) -> anyhow::Result<Arc<StreamedVoxels>> {
        let sources: Vec<_> = parts.into_iter().collect();
        let stored = sources.iter().map(|source| match source.voxels {
            Some(Voxels::Stored(stored)) => Some(stored.clone()),
            _ => None,
        });
        let stored: Vec<_> = stored.collect();
        let voxels = ModelVoxels::within(&self.fixed, device, pipelines, sources)?;
        let parts = stored.into_iter().enumerate().map(|(p, stored)| {
            let stored = stored?;
            let pinned = stored.coarsest();
            Some(Part {
                pinned,
                intact: 0,
                loaded: voxels.loaded_level(p),
                target: pinned,
                used: vec![0; stored.levels().len()],
                failures: 0,
                retry: None,
                warned: false,
                job: None,
                stored,
            })
        });
        let parts = parts.collect();

        let id = voxels.id();
        let shared = Arc::new(StreamedVoxels(Mutex::new(voxels.into())));
        let model = Model {
            voxels: Arc::downgrade(&shared),
            parts,
        };
        lock(&self.state).models.insert(id, model);
        Ok(shared)
    }

    /// Loads and drops voxels according to what the views want. Call this once per frame, before
    /// drawing anything, and submit work to the GPU afterwards.
    pub fn update(
        &self,
        device: &w::Device,
        pipelines: &Pipelines,
        wants: &mut Wants,
        settings: &Settings,
    ) -> Stats {
        let mut state = lock(&self.state);
        let state = &mut *state;
        state.models.retain(|_, m| m.voxels.strong_count() > 0);
        state.receive();

        // Work out what should be loaded, and give up on everything else.
        if std::mem::take(&mut wants.fresh) || wants.views.is_empty() {
            state.clock += 1;
        }
        let room = settings.memory_bytes.saturating_sub(self.fixed.bytes());
        let merged = wants.merge();
        let order = state.aim(&merged, room, (binding_limit(device), settings));
        state.cancel();

        state.publish(pipelines, settings.upload_bytes);
        while let Some((age, ..)) = state.oldest()
            && (age > KEEP || state.bytes() > room)
        {
            state.drop_oldest();
        }
        if !settings.paused {
            self.start(state, device, &order, room, settings);
        }

        let parts = state.parts();
        let mut stats = state.stats;
        for (_, _, part) in parts {
            let job = part.job.as_ref();
            stats.jobs += usize::from(job.is_some());
            let (staging, compressed) = part.in_flight();
            stats.staging_bytes += staging;
            stats.compressed_bytes += compressed;
        }
        let coarse = merged.iter().filter(|((model, part), want)| {
            let part = state
                .models
                .get(model)
                .and_then(|m| m.parts.get(*part)?.as_ref());
            part.is_some_and(|part| **want < part.loaded)
        });
        stats.coarse_parts = coarse.count();
        stats
    }

    /// Starts loading what is missing from the target, in this order, as far as limits allow.
    fn start(
        &self,
        state: &mut State,
        device: &w::Device,
        order: &[(u64, usize, usize)],
        room: u64,
        settings: &Settings,
    ) {
        let now = Instant::now();
        let running = state.parts().filter(|(.., part)| part.job.is_some());
        let mut jobs = running.count();
        let flying = state.parts().map(|(.., part)| part.in_flight());
        let (mut staging, mut compressed) =
            flying.fold((0, 0), |sum, own| (sum.0 + own.0, sum.1 + own.1));
        for &(model, p, level) in order {
            let part = state.part(model, p);
            let waits = part.retry.is_some_and(|retry| now < retry);
            if part.loaded <= level || part.job.is_some() || waits {
                continue;
            }

            // Keep the order, instead of filling the gap with something less urgent.
            let stored = part.stored.levels()[level].clone();
            let (bytes, unread) = (u64::from(stored.entry.field_bytes), stored.unread());
            if jobs >= settings.jobs.max(1)
                || staging + bytes > settings.staging_bytes
                || compressed + unread > settings.compressed_bytes
            {
                break;
            }
            while self.streamed.bytes() + bytes > room {
                // Frames can hold on to dropped voxels a little longer. Try again later.
                if !state.drop_oldest() {
                    return;
                }
            }

            let cancel = Arc::new(Cancel::default());
            let reply = Reply {
                to: state.reply.clone(),
                place: Some((model, p, state.next)),
            };
            state.part(model, p).job = Some(Running {
                id: state.next,
                level,
                memory: Some(self.streamed.reserve(bytes)),
                cancel: cancel.clone(),
                ready: None,
            });
            state.next += 1;
            jobs += 1;
            staging += bytes;
            compressed += unread;
            let device = device.clone();
            let load = async move { reply.send(load(&device, &stored).await) };
            (self.spawn)(Box::pin(Stoppable {
                job: Some(Box::pin(load)),
                cancel,
            }));
        }
    }
}

impl State {
    fn parts(&self) -> impl Iterator<Item = (u64, usize, &Part)> {
        self.models.iter().flat_map(|(&id, model)| {
            let parts = model.parts.iter().enumerate();
            parts.filter_map(move |(p, part)| Some((id, p, part.as_ref()?)))
        })
    }

    /// Bytes of all voxels that can be dropped, including those being loaded. Leaves out dropped
    /// ones that unfinished frames still use.
    fn bytes(&self) -> u64 {
        let parts = self.parts().map(|(.., part)| {
            let loaded: u64 = (part.loaded..part.pinned).map(|k| part.bytes(k)).sum();
            loaded + part.job.as_ref().map_or(0, |job| part.bytes(job.level))
        });
        parts.sum()
    }

    /// Panics if the model or part is unknown.
    fn part(&mut self, model: u64, part: usize) -> &mut Part {
        let model = self.models.get_mut(&model).expect("the model exists");
        model.parts[part].as_mut().expect("the part is streamed")
    }

    /// Takes the results of finished jobs. Those of cancelled jobs are discarded.
    fn receive(&mut self) {
        while let Ok(done) = self.done.try_recv() {
            let model = self.models.get_mut(&done.model);
            let Some(Some(part)) = model.and_then(|m| m.parts.get_mut(done.part)) else {
                continue;
            };
            let Some(job) = part.job.as_mut().filter(|job| job.id == done.job) else {
                continue;
            };
            let level = job.level;
            match done.result {
                Ok(buffer) => {
                    job.ready = Some((buffer, self.next));
                    self.next += 1;
                    part.failures = 0;
                    part.retry = None;
                }
                Err(Error::Io(error)) => {
                    let wait = RETRY * (1 << part.failures.min(DOUBLINGS));
                    tracing::warn!("voxels couldn't be read, trying again in {wait:?}: {error}");
                    part.failures += 1;
                    part.retry = Some(Instant::now() + wait);
                    part.job = None;
                    self.stats.failed += 1;
                }
                Err(error) => {
                    tracing::error!("some voxels can't be used, drawing coarser ones: {error}");
                    part.intact = level + 1;
                    part.job = None;
                    self.stats.damaged += 1;
                }
            }
        }
    }

    /// Sets the target of every part from the levels that views want. Returns the levels in
    /// the order in which to load them, with their model and part.
    fn aim(
        &mut self,
        wants: &HashMap<(u64, usize), usize>,
        room: u64,
        (most, settings): (u64, &Settings),
    ) -> Vec<(u64, usize, usize)> {
        let most = most.min(settings.staging_bytes);
        let clock = self.clock;
        let (mut places, mut choices) = (vec![], vec![]);
        for (&id, model) in &mut self.models {
            for (p, part) in model.parts.iter_mut().enumerate() {
                let Some(part) = part else { continue };
                let want = wants.get(&(id, p)).copied();

                // Everything finer than a level that can't be loaded is out of reach.
                let levels = part.stored.levels()[..part.pinned].iter().enumerate();
                let large = |level: &StoredLevel| {
                    level.entry.bounds.is_some()
                        && (u64::from(level.entry.field_bytes) > most
                            || level.unread() > settings.compressed_bytes)
                };
                let blocked = levels.rev().find(|(_, level)| large(level));
                let fits = blocked.map_or(0, |(k, _)| k + 1);
                if want.is_some_and(|want| want < fits) && !part.warned {
                    tracing::warn!(
                        "some voxels are never loaded, because they exceed the limits of the \
                         streaming settings or the device"
                    );
                    part.warned = true;
                }

                part.target = part.pinned;
                places.push((id, p));
                choices.push(Choice {
                    want,
                    finest: fits.max(part.intact),
                    sizes: part.sizes(),
                });
            }
        }

        let order = choose(&choices, room).into_iter().map(|(i, level)| {
            let (model, p) = places[i];
            (model, p, level)
        });
        let order: Vec<_> = order.collect();
        for &(model, p, level) in &order {
            let part = self.part(model, p);
            part.target = level;
            part.used[level] = clock;
        }
        order
    }

    /// Stops loading levels outside the target.
    fn cancel(&mut self) {
        for part in self
            .models
            .values_mut()
            .flat_map(|m| &mut m.parts)
            .flatten()
        {
            if part.job.take_if(|job| job.level < part.target).is_some() {
                self.stats.cancelled += 1;
            }
        }
    }

    /// Hands loaded voxels to the GPU in the order in which they arrived.
    fn publish(&mut self, pipelines: &Pipelines, most: u64) {
        let ready = self.parts().filter_map(|(model, p, part)| {
            let (_, arrived) = part.job.as_ref()?.ready.as_ref()?;
            Some((*arrived, model, p))
        });
        let mut ready: Vec<_> = ready.collect();
        ready.sort_unstable();

        let mut sent = 0;
        for (_, model, p) in ready {
            let Some(voxels) = self.models[&model].voxels.upgrade() else {
                continue;
            };
            let part = self.part(model, p);
            let job = part.job.as_ref();
            let bytes = job.map_or(0, |job| part.bytes(job.level));
            if most == 0 || (sent > 0 && sent + bytes > most) {
                break;
            }
            let Some(mut job) = part.job.take() else {
                continue;
            };
            let (Some((buffer, _)), Some(memory)) = (job.ready.take(), job.memory.take()) else {
                continue;
            };
            sent += bytes;
            buffer.unmap();
            let packed = part.stored.levels()[job.level].packed();
            let field = Field::new(pipelines, (&buffer, packed), memory);
            part.loaded = replace(&voxels, p, job.level, Some(field));
            self.stats.loaded += 1;
            self.stats.loaded_bytes += bytes;
        }
    }

    /// Finds the voxels outside the target that nobody has wanted for the longest time. Returns
    /// the number of reports since then, the model, the part and the level.
    fn oldest(&self) -> Option<(u64, u64, usize, usize)> {
        let spare = self.parts().filter_map(|(model, p, part)| {
            // Drop the finest first. Empty levels use no memory.
            let mut levels = part.loaded..part.target;
            let level = levels.find(|&k| part.stored.levels()[k].entry.bounds.is_some())?;
            Some((self.clock - part.used[level], model, p, level))
        });
        spare.max_by_key(|own| own.0)
    }

    /// Drops the result of [`Self::oldest`]. Returns false if there is none.
    fn drop_oldest(&mut self) -> bool {
        let Some((_, model, p, level)) = self.oldest() else {
            return false;
        };
        let voxels = self.models[&model].voxels.upgrade();
        let part = self.part(model, p);
        part.loaded = match voxels {
            Some(voxels) => replace(&voxels, p, level, None),
            None => part.pinned,
        };
        self.stats.dropped += 1;
        true
    }
}

/// Changes one level of a model. Returns the part's new [`ModelVoxels::loaded_level`].
fn replace(voxels: &StreamedVoxels, part: usize, level: usize, field: Option<Arc<Field>>) -> usize {
    let mut current = lock(&voxels.0);
    // Frames that are already prepared keep the old list.
    let mut next = ModelVoxels::clone(&current);
    next.replace(part, level, field);
    let loaded = next.loaded_level(part);
    *current = next.into();
    loaded
}

impl Part {
    /// Bytes that a level needs on the GPU. Zero for an empty one.
    fn bytes(&self, level: usize) -> u64 {
        let entry = &self.stored.levels()[level].entry;
        entry.bounds.map_or(0, |_| entry.field_bytes.into())
    }

    /// The bytes of every level that can be dropped, finest first.
    fn sizes(&self) -> Vec<u64> {
        (0..self.pinned).map(|level| self.bytes(level)).collect()
    }

    /// Bytes on their way to the GPU, and bytes being read or unpacked.
    fn in_flight(&self) -> (u64, u64) {
        self.job.as_ref().map_or((0, 0), |job| {
            let level = &self.stored.levels()[job.level];
            let unread = if job.ready.is_some() {
                0
            } else {
                level.unread()
            };
            (level.entry.field_bytes.into(), unread)
        })
    }
}

/// What a part wants to load.
struct Choice {
    /// The level that the views want, if any view shows the part.
    want: Option<usize>,
    /// The finest level that can be loaded at all.
    finest: usize,
    /// Bytes of each level, finest first, without the one that is always loaded.
    sizes: Vec<u64>,
}

/// Picks levels to load into `room` bytes. Returns indices into `parts` with their levels, the
/// most urgent first.
///
/// A part gets its levels from coarse to fine. The next one goes to the part whose voxels would
/// otherwise be the furthest from the size it wants, or to the first of several such parts. The
/// result never depends on what is loaded already, so loading can't make it change.
fn choose(parts: &[Choice], mut room: u64) -> Vec<(usize, usize)> {
    let mut order = vec![];
    let mut open: Vec<_> = parts.iter().map(|part| part.want.is_some()).collect();
    // Each level doubles the width of voxels, so counting levels compares sizes.
    let most = parts.iter().map(|part| part.sizes.len()).max();
    for step in (0..most.unwrap_or(0)).rev() {
        for (i, part) in parts.iter().enumerate() {
            let Some(want) = part.want.filter(|_| open[i]) else {
                continue;
            };
            // A view can ask for voxels that are coarser than any there are.
            let level = want.saturating_add(step);
            if level >= part.sizes.len() {
                continue;
            }
            if level < part.finest || part.sizes[level] > room {
                open[i] = false;
                continue;
            }
            room -= part.sizes[level];
            order.push((i, level));
        }
    }
    order
}

/// Reads and unpacks one size of voxels into a buffer that is still mapped.
async fn load(device: &w::Device, level: &StoredLevel) -> Result<w::Buffer, Error> {
    let stored = match level.data() {
        Data::Memory(_) => vec![],
        Data::File { source, section } => source.read(section.range()).await?,
    };

    // Mapping gives the buffer memory that this thread can write without holding up the app.
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: Some("Voxlets model voxels"),
        size: level.entry.field_bytes.into(),
        usage: w::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let mut view = buffer
        .get_mapped_range_mut(..)
        .map_err(std::io::Error::other)?;
    match level.data() {
        Data::Memory(words) => view.copy_from_slice(bytemuck::cast_slice(words)),
        Data::File { section, .. } => {
            if section.decoded != view.len() as u64 {
                return Err(Error::Invalid("voxels don't match their description"));
            }
            let (mut at, mut check) = (0, level.check());
            section.decode_parts(&stored, |bytes| {
                check.feed(bytes)?;
                view.slice(at..at + bytes.len()).copy_from_slice(bytes);
                at += bytes.len();
                Ok(())
            })?;
            check.finish()?;
        }
    }
    drop(view);
    Ok(buffer)
}

/// Sends the result of a job. Reports a failure if the job never gets that far.
struct Reply {
    to: Sender<Done>,
    /// Model, part and number of the job, until the result is sent.
    place: Option<(u64, usize, u64)>,
}

impl Reply {
    fn send(mut self, result: Result<w::Buffer, Error>) {
        self.put(result);
    }

    fn put(&mut self, result: Result<w::Buffer, Error>) {
        if let Some((model, part, job)) = self.place.take() {
            // Nobody listens once the streamer is gone.
            let _ = self.to.send(Done {
                model,
                part,
                job,
                result,
            });
        }
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        let error = std::io::Error::other("loading stopped early");
        self.put(Err(error.into()));
    }
}

/// Tells a job to stop.
#[derive(Default)]
struct Cancel {
    stopped: AtomicBool,
    waker: Mutex<Option<Waker>>,
}

impl Cancel {
    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        if let Some(waker) = lock(&self.waker).take() {
            waker.wake();
        }
    }
}

/// A job that drops its work as soon as it's cancelled, even while it waits for a file.
struct Stoppable {
    job: Option<Job>,
    cancel: Arc<Cancel>,
}

impl Future for Stoppable {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, context: &mut Context) -> Poll<()> {
        // Leave the waker before checking, so that a cancellation in between isn't missed.
        *lock(&self.cancel.waker) = Some(context.waker().clone());
        if self.cancel.stopped.load(Ordering::SeqCst) {
            self.job = None;
        }
        match &mut self.job {
            Some(job) => job.as_mut().poll(context),
            None => Poll::Ready(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(want: Option<usize>, sizes: &[u64]) -> Choice {
        Choice {
            want,
            finest: 0,
            sizes: sizes.into(),
        }
    }

    #[test]
    fn the_coarsest_shortfall_is_loaded_first() {
        // The first part wants its finest level, and the second one is happy with the next.
        let parts = [
            part(Some(0), &[64, 16, 4]),
            part(Some(1), &[64, 16, 4]),
            part(None, &[1, 1, 1]),
        ];
        let all = [(0, 2), (0, 1), (1, 2), (0, 0), (1, 1)];
        assert_eq!(choose(&parts, 1000), all);
        assert_eq!(choose(&parts, 104), all);
    }

    #[test]
    fn a_level_that_does_not_fit_ends_only_its_own_part() {
        let parts = [part(Some(0), &[64, 16, 4]), part(Some(1), &[64, 16, 4])];
        // One byte too few for the finest level of the first part.
        assert_eq!(choose(&parts, 87), [(0, 2), (0, 1), (1, 2), (1, 1)]);
        assert_eq!(choose(&parts, 23), [(0, 2), (0, 1)]);
        assert_eq!(choose(&parts, 19), [(0, 2), (1, 2)]);
        assert_eq!(choose(&parts, 3), []);

        // Nothing finer is loaded either, even if it's smaller.
        let odd = [part(Some(0), &[1, 50, 4])];
        assert_eq!(choose(&odd, 20), [(0, 2)]);
    }

    #[test]
    fn levels_out_of_reach_are_never_chosen() {
        let mut parts = [part(Some(0), &[8, 4, 2])];
        parts[0].finest = 1;
        assert_eq!(choose(&parts, 100), [(0, 2), (0, 1)]);
        parts[0].finest = 3;
        assert_eq!(choose(&parts, 100), []);
        // The coarsest voxels are always loaded, so there is nothing to do for them.
        for want in [3, 4, usize::MAX] {
            assert_eq!(choose(&[part(Some(want), &[8, 4, 2])], 100), []);
        }
        assert_eq!(choose(&[part(Some(0), &[])], 100), []);
    }

    #[test]
    fn views_share_the_finest_level_they_want() {
        let mut wants = Wants::default();
        let want = |model, part, level| Want { model, part, level };
        let [near, far] = [1, 2].map(|id| ViewId([id, 0, 0]));
        wants.replace(near, vec![want(5, 0, 1), want(5, 1, 3)]);
        wants.replace(far, vec![want(5, 0, 4), want(6, 0, 2)]);
        let expected = [((5, 0), 1), ((5, 1), 3), ((6, 0), 2)];
        assert_eq!(wants.merge(), expected.into());

        // A new report replaces the old one.
        wants.replace(near, vec![want(5, 1, 0)]);
        let both = [((5, 0), 4), ((5, 1), 0), ((6, 0), 2)].into();
        assert_eq!(wants.merge(), both);

        // A view that is drawn only now and then keeps what it wants.
        for frame in 0..100 {
            wants.retain(|view| view == near || frame % 30 == 0);
            assert_eq!(wants.merge(), both, "frame {frame}");
        }

        // It wasn't drawn in the last 9 frames. After 21 more, it wants nothing.
        for _ in 0..21 {
            assert_eq!(wants.merge(), both);
            wants.retain(|view| view == near);
        }
        assert_eq!(wants.merge(), [((5, 1), 0)].into());
    }

    #[test]
    fn a_cancelled_job_stops_waiting() {
        // This never finishes on its own.
        let held = Arc::new(());
        let cancel = Arc::new(Cancel::default());
        let inside = held.clone();
        let job = Stoppable {
            job: Some(Box::pin(async move {
                std::future::pending::<()>().await;
                drop(inside);
            })),
            cancel: cancel.clone(),
        };
        let thread = std::thread::spawn(move || pollster::block_on(job));
        while lock(&cancel.waker).is_none() {
            std::thread::yield_now();
        }
        assert_eq!(Arc::strong_count(&held), 2);
        cancel.stop();
        thread.join().unwrap();
        assert_eq!(Arc::strong_count(&held), 1);
    }
}

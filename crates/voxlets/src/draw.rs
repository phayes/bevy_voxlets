//! Choose a voxel size for each part of a model and draw its share of the samples.
use crate::{
    Fit, Grid, StoredVoxels,
    bake::GpuVoxels,
    places::Stamp,
    pool::{Pool, Slot},
    slices,
    slices::{Clump, Cuts},
};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3A, Mat4, UVec3, Vec2, Vec3, Vec4};
use lodlets_core::{
    gpu::{
        Crowd, Formats, Growing, PREVIOUS, READ, Resources, Targets, VIEW, WRITE, binding_limit,
        buffer_entry, check, range, whole,
    },
    ids::ViewId,
    rules::{ALL, UNDECIDED, pixel_scale},
    view::{FrameView, Lens, Pattern, Seen, View, stretch},
};
use std::{
    borrow::Cow,
    collections::HashSet,
    ops::Range,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};
use wgpu::{self as w, BufferUsages as U};

/// Sentinel for an absent row or far mesh tag.
pub const NONE: u32 = u32::MAX;
/// Workgroups per dispatch row. Must match `ROW` in `levels.wesl`.
const ROW: u32 = 32768;
/// Objects per workgroup when choosing voxels. Must match `THREADS` in `levels.wesl`.
const THREADS: u32 = 64;
/// Byte stride between uniform rows, aligned for all supported devices.
const STRIDE: u64 = 256;
/// Bytes per indirect draw command.
const COUNTS: u64 = 16;

/// Grid and occupied bounds for one voxel size. Layout must match `Level` in `levels.wesl`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct LevelRow {
    lower: Vec3,
    edge: f32,
    dims: UVec3,
    empty: u32,
    low: Vec3,
    field: u32,
    high: Vec3,
    list: u32,
}

/// Level range and switch settings. Layout must match `Part` in `levels.wesl`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
struct PartRow {
    first_level: u32,
    levels: u32,
    flags: u32,
    switch_size: f32,
    loaded: u32,
    merges: u32,
    /// Index of the set that gradually takes over from this part, or [`NONE`] if there is none.
    shared: u32,
}
/// Bit 1 of [`PartRow::flags`] marks parts eligible for far meshes. Bit 0 stores the fit mode.
const FAR: u32 = 2;
/// Bit 2 of [`PartRow::flags`] marks parts for which [`ModelVoxels::lags`] is true.
const LAGS: u32 = 4;
/// Bit in [`PartRow::flags`] for the [`VoxelSource::solid`] hint. Must match `SOLID` in
/// `scene.wesl`.
const SOLID: u32 = 16;

/// Camera or shadow map parameters. Layout must match `Eye` in `levels.wesl` with trailing
/// padding to fill one uniform row. [`Frame::new`] sets the offsets and `count`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Eye {
    clip_from_world: Mat4,
    viewport: Vec4,
    origin: Vec4,
    words: [u32; 2],
    phase: u32,
    anchored: u32,
    bias: f32,
    shadow: u32,
    choices: u32,
    old_choices: u32,
    first: u32,
    count: u32,
    paint: u32,
    voxel_switch: f32,
    wants: u32,
    pad: [u32; 3],
    cuts: Cuts,
    pad2: [u32; 16],
}
const _: () = assert!(size_of::<Eye>() as u64 == STRIDE);
/// Shaders can have this at entry points that draw voxels, whose boxes are as near as their nearest
/// voxel could be. It's removed if the device can't do it.
pub const EARLY: &str = "@early_depth_test(less_equal)";
/// The most bytes of draw lists for views in slices. Views aren't split if they need more.
const SLICED_BYTES: u64 = 128 << 20;
/// Highlight flag. Must match `PAINTED_VOXELS` in `scene.wesl`.
const PAINTED_VOXELS: u32 = 2;

impl Eye {
    /// `shadow_scale` is how much coarser voxels may be in shadow maps than for cameras.
    /// `voxel_switch` scales the pixel size at which parts switch to voxels. Both must be
    /// positive. `words` comes from [`Formats::words`].
    pub fn new(
        view: &FrameView,
        (shadow_scale, voxel_switch): (f32, f32),
        words: [u32; 2],
    ) -> Self {
        let camera = &view.camera;
        let lens = Lens::new(&view.view(shadow_scale));
        let origin = camera.view_from_world.inverse();
        let origin = origin.transform_point3(lens.eye.as_dvec3()).as_vec3();
        Self {
            clip_from_world: camera.clip_from_world,
            viewport: camera.viewport.as_vec4(),
            origin: origin.extend(if lens.perspective { 1. } else { 0. }),
            words,
            phase: view.pattern.phase(),
            anchored: (view.pattern == Pattern::Object).into(),
            bias: view.bias(shadow_scale),
            shadow: camera.shadow.into(),
            voxel_switch,
            ..Zeroable::zeroed()
        }
    }

    /// Multiplier for the projected voxel size at the transition midpoint.
    pub fn voxel_switch(&self) -> f32 {
        self.voxel_switch
    }

    /// Scales the voxel width in pixels when choosing detail. Higher values favor finer voxels.
    pub fn bias(&self) -> f32 {
        self.bias
    }

    /// Whether this is a shadow map: a view from a light that records what casts shadows.
    pub fn casts(&self) -> bool {
        self.shadow != 0
    }

    /// Highlight voxels so they stand out from meshlets and far meshes.
    pub fn paint(&mut self) {
        self.paint = PAINTED_VOXELS;
    }

    /// Pixels per world unit at the point of the box nearest the viewer.
    pub fn pixels_per_unit(&self, low: Vec3, high: Vec3) -> f32 {
        let mut apart = 1.;
        if self.origin.w != 0. {
            let eye = self.origin.truncate();
            apart = eye.distance(eye.clamp(low, high));
        }
        let image = Vec2::new(self.viewport.z, self.viewport.w);
        pixel_scale(self.clip_from_world, image, apart)
    }

    /// World-to-clip matrix, viewport and ray origin used to split samples.
    pub fn place(&self) -> (Mat4, Vec4, Vec4) {
        (self.clip_from_world, self.viewport, self.origin)
    }
}

/// One object in one view. Layout must match `Sight` in `levels.wesl`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct Sight {
    /// Index in the list of objects at first, and then the object's row.
    object: u32,
    first_item: u32,
    first_list: u32,
    room: u32,
    first_count: u32,
    first_part: u32,
    parts: u32,
    lists: u32,
    first_share: u32,
    known: u32,
    voxel_size: f32,
    far: u32,
    boxes: u32,
    pieces: u32,
}
const _: () = assert!(size_of::<Sight>() == 56);

/// Part of a crowd in one view. Layout must match `Spread` in `spread.wesl`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
struct Spread {
    /// The object is an index in the list of objects.
    sight: Sight,
    first_member: u32,
    count: u32,
    first_sight: u32,
    rows: u32,
}

/// Voxels of one size on the GPU.
pub(crate) struct Field {
    slot: Slot,
    packed: bool,
    _memory: Reserved,
}

impl Field {
    /// Queues a copy for the next frame. Pass a `COPY_SRC` buffer, whether it uses the compact
    /// format, and its memory reservation.
    pub fn new(
        pipelines: &Pipelines,
        (buffer, packed): (&w::Buffer, bool),
        memory: Reserved,
    ) -> Arc<Self> {
        Arc::new(Self {
            slot: pipelines.pool.add(buffer),
            packed,
            _memory: memory,
        })
    }
}

/// Where a part's voxels come from.
#[derive(Clone, Copy)]
pub enum Voxels<'a> {
    /// Everything is on the GPU already.
    Loaded(&'a GpuVoxels),
    /// Only the coarsest voxels are copied to the GPU, for a start. Those must be in memory. Use a
    /// [`Streamer`](crate::streamer::Streamer) to load the others.
    Stored(&'a StoredVoxels),
}

/// The voxels of one part, such as all the leaves of a tree.
pub struct VoxelSource<'a> {
    /// `None` if the part has no voxels. It still takes a place in the list of parts.
    pub voxels: Option<Voxels<'a>>,
    /// Multiplies the size in pixels at which another representation changes to voxels.
    pub switch: f32,
    /// Whether a mesh shared by a group of models may replace the coarsest voxels.
    pub grouped: bool,
    /// Number of parts these voxels replace. List them immediately after this part. Use zero for
    /// ordinary parts. Only a [`Self::gradual`] set may include merged parts.
    pub merges: usize,
    /// If true, these voxels take over more samples as their share grows. The parts they replace
    /// draw the remaining samples and must each have a share of zero or full during the switch. A
    /// gradual set may include merged parts but never another gradual set.
    ///
    /// If false, the merged copy replaces all its pieces at once.
    pub gradual: bool,
    /// Set this hint for opaque voxels, such as those baked with
    /// [`Settings::solid`](crate::bake::Settings::solid). It can speed up drawing opaque voxels and
    /// slow down drawing translucent ones. It does not change their opacity or the resulting image.
    pub solid: bool,
}

struct Part {
    flags: u32,
    switch: f32,
    /// Number of following pieces, from [`VoxelSource::merges`].
    merges: usize,
    /// Whether this part takes over gradually. See [`VoxelSource::gradual`].
    gradual: bool,
    /// Index of the shared set that takes over from this part, if any.
    shared: Option<usize>,
    /// All levels, loaded or not, with the finest first.
    levels: Vec<LevelRow>,
    /// `None` if the part opts out of far meshes or its coarsest level is missing or empty.
    coarsest: Option<Coarsest>,
}

/// The finest voxels that a part has, whether or not they are loaded.
#[derive(Clone, Copy, Debug)]
pub struct Finest {
    /// Width of a voxel in model units.
    pub edge: f32,
    /// Model-space bounds of occupied voxels.
    pub low: Vec3,
    pub high: Vec3,
    /// The part's [`VoxelSource::switch`].
    pub switch: f32,
}

/// Coarsest voxel level used to build far meshes.
pub struct Coarsest {
    pub grid: Grid,
    pub fit: Fit,
    /// Model-space bounds of occupied voxels.
    pub bounds: (Vec3, Vec3),
    pub buffer: w::Buffer,
    /// Number of 32-bit words to read from the buffer.
    pub words: u32,
    _memory: Reserved,
}

/// A part's levels in GPU memory, finest first. `None` where a level isn't loaded.
type Fields = Vec<Option<Arc<Field>>>;

/// The voxels of a model that is ready to draw.
///
/// This never changes. When a [`Streamer`](crate::streamer::Streamer) loads or drops voxels, it
/// makes a new one with the same [`Self::id`].
#[derive(Clone)]
pub struct ModelVoxels {
    id: u64,
    version: u64,
    parts: Arc<[Part]>,
    fields: Vec<Fields>,
    /// Centre of the model-space sphere enclosing the occupied voxels of all levels.
    pub center: Vec3,
    pub radius: f32,
}

/// Describes one size of voxels. `bounds` is `None` if it has none.
fn level_row(grid: Grid, bounds: Option<(Vec3, Vec3)>) -> LevelRow {
    let (low, high) = bounds.unwrap_or((grid.lower, grid.upper()));
    LevelRow {
        lower: grid.lower,
        edge: grid.edge,
        dims: grid.dims,
        empty: bounds.is_none().into(),
        low,
        high,
        ..Zeroable::zeroed()
    }
}

impl ModelVoxels {
    /// Prepares voxels for use only with the supplied [`Pipelines`]. Returns an error if merges
    /// overlap or extend past the last part.
    ///
    /// Leaves out voxels too fine for the device's largest binding. Returns an error if the
    /// coarsest ones are too large as well, or not in memory.
    pub fn new<'a>(
        device: &w::Device,
        pipelines: &Pipelines,
        parts: impl IntoIterator<Item = VoxelSource<'a>>,
    ) -> Result<Self> {
        Self::within(&Memory::default(), device, pipelines, parts)
    }

    /// Like [`Self::new`], but counts the GPU memory in `memory` as long as it's in use.
    pub fn within<'a>(
        memory: &Memory,
        device: &w::Device,
        pipelines: &Pipelines,
        parts: impl IntoIterator<Item = VoxelSource<'a>>,
    ) -> Result<Self> {
        let (mut own, mut fields) = (vec![], vec![]);
        for part in parts {
            let made = match part.voxels {
                None => (0, vec![], vec![], None),
                Some(Voxels::Loaded(voxels)) => Self::loaded(memory, device, pipelines, voxels)?,
                Some(Voxels::Stored(voxels)) => Self::started(memory, device, pipelines, voxels)?,
            };
            let (fit, levels, loaded, coarsest) = made;
            let coarsest = coarsest.filter(|_| part.grouped);
            own.push(Part {
                // Fine voxels may still contain detail when the coarsest level is empty.
                // Keep drawing those parts individually during the far mesh transition.
                flags: fit
                    | if coarsest.is_some() { FAR } else { 0 }
                    | if part.solid { SOLID } else { 0 },
                switch: part.switch,
                merges: part.merges,
                gradual: part.gradual,
                shared: None,
                levels,
                coarsest,
            });
            fields.push(loaded);
        }
        let mut following = own.iter().zip((0..own.len()).rev());
        ensure!(
            following.all(|(part, rest)| part.merges <= rest),
            "a part merges more parts than there are"
        );
        for p in 0..own.len() {
            let gradual = own[p].gradual;
            let merges = own[p].merges;
            for (i, piece) in own[p + 1..=p + merges].iter_mut().enumerate() {
                let inside = gradual && !piece.gradual && i + 1 + piece.merges <= merges;
                ensure!(
                    piece.merges == 0 && !piece.gradual || inside,
                    "a part merges parts that merge others"
                );
                if gradual {
                    piece.shared = Some(p);
                }
            }
        }

        // Include every level, because any of them can be drawn later.
        let rows = own.iter().flat_map(|part| &part.levels);
        let bounds = rows.map(|row| (row.low, row.high));
        let bounds = bounds.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)));
        let (low, high) = bounds.unwrap_or_default();

        static NEXT: AtomicU64 = AtomicU64::new(0);
        Ok(Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            version: 0,
            parts: own.into(),
            fields,
            center: 0.5 * (low + high),
            radius: 0.5001 * (high - low).length(),
        })
    }

    /// Uses voxels that are already on the GPU.
    fn loaded(
        memory: &Memory,
        device: &w::Device,
        pipelines: &Pipelines,
        voxels: &GpuVoxels,
    ) -> Result<(u32, Vec<LevelRow>, Fields, Option<Coarsest>)> {
        let levels = voxels.levels.iter().enumerate();
        let rows = levels.map(|(k, l)| level_row(l.grid, voxels.profile.occupied_bounds(k)));
        let rows: Vec<_> = rows.collect();

        // Leave out every level that is finer than one the device can't bind.
        let most = binding_limit(device);
        let mut fields: Fields = vec![None; rows.len()];
        let mut fits = true;
        for (k, level) in voxels.levels.iter().enumerate().rev() {
            fits &= level.buffer.size() <= most || rows[k].empty != 0;
            if fits && rows[k].empty == 0 {
                let memory = memory.reserve(level.buffer.size());
                fields[k] = Some(Field::new(pipelines, (&level.buffer, false), memory));
            }
        }
        ensure!(
            fields.iter().any(Option::is_some) || rows.iter().all(|row| row.empty != 0),
            "the coarsest voxels are too large for this device"
        );
        let coarsest = voxels.levels.last().and_then(|level| {
            Some(Coarsest {
                grid: level.grid,
                fit: voxels.fit,
                bounds: voxels.profile.occupied_bounds(rows.len() - 1)?,
                buffer: level.buffer.clone(),
                words: level.words,
                _memory: memory.reserve(level.buffer.size()),
            })
        });
        Ok((voxels.fit as u32, rows, fields, coarsest))
    }

    /// Copies only the coarsest voxels to the GPU.
    fn started(
        memory: &Memory,
        device: &w::Device,
        pipelines: &Pipelines,
        voxels: &StoredVoxels,
    ) -> Result<(u32, Vec<LevelRow>, Fields, Option<Coarsest>)> {
        let rows = voxels.levels().iter();
        let rows: Vec<_> = rows
            .map(|l| level_row(l.entry.grid, l.entry.bounds))
            .collect();
        let k = voxels.coarsest();
        let level = &voxels.levels()[k];
        let fit = level.entry.fit;
        let mut fields: Fields = vec![None; rows.len()];
        let Some(bounds) = level.entry.bounds else {
            return Ok((fit as u32, rows, fields, None));
        };
        // Compile now, because this can run on a background thread.
        if voxels.levels().iter().any(|level| level.packed()) {
            pipelines.draws(device, true);
        }

        let words = level.words();
        let words = words.context("the coarsest voxels haven't been loaded")?;
        let bytes: &[u8] = bytemuck::cast_slice(words);
        ensure!(
            bytes.len() as u64 <= binding_limit(device),
            "the coarsest voxels are too large for this device"
        );

        // Keep the source buffer for parts that can supply voxels to far meshes.
        let [memory, second] = [0; 2].map(|_| memory.reserve(bytes.len() as u64));
        let buffer = device.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets model voxels"),
            size: bytes.len() as u64,
            usage: U::STORAGE | U::COPY_SRC,
            mapped_at_creation: true,
        });
        buffer.get_mapped_range_mut(..)?.copy_from_slice(bytes);
        buffer.unmap();
        let packed = level.packed();
        fields[k] = Some(Field::new(pipelines, (&buffer, packed), memory));
        let joins = k + 1 == rows.len() && !packed;
        let coarsest = joins.then(|| Coarsest {
            grid: level.entry.grid,
            fit,
            bounds,
            buffer,
            words: words.len() as u32,
            _memory: second,
        });
        Ok((fit as u32, rows, fields, coarsest))
    }

    /// A number that no other model has.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Changes when voxels are loaded or dropped, which can change how the model looks.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The finest level of a part such that it and all coarser ones are loaded or empty. Returns
    /// zero if there is nothing to load. Panics if there is no such part.
    pub fn loaded_level(&self, part: usize) -> usize {
        let levels = self.parts[part].levels.iter().zip(&self.fields[part]);
        let levels = levels.enumerate().rev();
        let mut ready = levels.take_while(|(_, (row, field))| row.empty != 0 || field.is_some());
        ready.by_ref().last().map_or(0, |(k, _)| k)
    }

    /// Returns true if every piece has finer voxels loaded than its merged copy. Always false for
    /// ordinary parts and [gradual sets](VoxelSource::gradual). Panics if `part` is out of range.
    pub fn lags(&self, part: usize) -> bool {
        let Part {
            merges, gradual, ..
        } = self.parts[part];
        merges > 0 && !gradual && {
            let own = self.loaded_level(part);
            (part + 1..=part + merges).all(|p| self.loaded_level(p) < own)
        }
    }

    /// Width in model units of each part's finest loaded voxels. Zero means the part has no finer
    /// detail left to load.
    pub fn unfinished(&self) -> impl Iterator<Item = f32> {
        self.parts.iter().enumerate().map(|(p, part)| {
            let level = self.loaded_level(p);
            if level > 0 {
                part.levels[level].edge
            } else {
                0.
            }
        })
    }

    /// Replaces the voxels of one size. `None` drops them.
    pub(crate) fn replace(&mut self, part: usize, level: usize, field: Option<Arc<Field>>) {
        self.fields[part][level] = field;
        self.version += 1;
    }

    /// Number of parts, including those without voxels.
    pub fn parts(&self) -> usize {
        self.parts.len()
    }

    /// Returns `None` if the part has no voxels to draw. Panics if there is no such part.
    pub fn finest(&self, part: usize) -> Option<Finest> {
        let part = &self.parts[part];
        let row = part.levels.first()?;
        Some(Finest {
            edge: row.edge,
            low: row.low,
            high: row.high,
            switch: part.switch,
        })
    }

    /// Returns `None` if the part can't join a far mesh. Panics if there is no such part.
    pub fn coarsest(&self, part: usize) -> Option<&Coarsest> {
        self.parts[part].coarsest.as_ref()
    }
}

/// Where a crowd is.
#[derive(Clone, Copy, Debug)]
pub struct Many {
    pub crowd: Crowd,
    /// A sphere around all of its objects, in the world.
    pub sphere: Vec4,
    /// How many times larger than its model the largest object is.
    pub stretch: f32,
}

/// A model placed in the world, or a crowd of them.
pub struct Object<'a> {
    /// Where shaders find the object's [`Row`](lodlets_core::gpu::Row). Unused for a crowd.
    pub row: u32,
    /// Set this for a crowd. All of it must be seen by the same views and have the same shares,
    /// and `world` has no meaning.
    pub crowd: Option<Many>,
    /// Index into the frame's model list.
    pub model: usize,
    pub voxels: &'a ModelVoxels,
    pub world: Mat4,
    /// Target upper limit on voxel width in pixels. Voxels get larger than this if there are none
    /// that are small enough, or while those are loading.
    pub voxel_size: f32,
    pub shadows: bool,
    /// The views that might see it. Others skip it.
    pub seen: Seen,
    /// Whether the camera drew the last frame with the object in the same place. See
    /// [`Uploads::knows`].
    pub known: bool,
    /// Whether to skip, load or draw the pieces of a merged part.
    pub pieces: Pieces,
}

/// How to handle individual pieces when their merged part has a nonzero voxel share. See
/// [`VoxelSource::merges`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Pieces {
    /// Skip the pieces without requesting their voxels.
    #[default]
    Skip,
    /// Request voxels without drawing the pieces yet. Use this before switching back.
    Load,
    /// When [`ModelVoxels::lags`] is true and no far mesh participates, draw the finer pieces
    /// while requesting voxels for both versions.
    Draw,
}

impl Object<'_> {
    /// How many objects this stands for.
    fn count(&self) -> usize {
        self.crowd.map_or(1, |many| many.crowd.count as usize)
    }

    /// Include every part that `fill` in `levels.wesl` might draw. A far mesh tag other than
    /// [`NONE`] can replace voxels in the camera view, but shadow maps still need them.
    fn drawn(&self, shares: &[u32], far: u32, camera: bool) -> impl Iterator<Item = &Part> {
        let parts = &self.voxels.parts;
        let divided = self.pieces == Pieces::Draw && far == NONE;
        let mut next = 0;
        parts.iter().enumerate().filter_map(move |(p, part)| {
            if p < next || shares[p] == 0 || part.levels.is_empty() {
                return None;
            }
            if divided && self.voxels.lags(p) {
                return None;
            }
            // Keep undecided parts eligible until the shader assigns their shares.
            if shares[p] == ALL {
                next = p + 1 + part.merges;
            }
            let gone = camera && far >> 16 == 0 && part.flags & FAR != 0;
            (!gone).then_some(part)
        })
    }

    fn clump(&self) -> Clump {
        let radius = self.voxels.radius;
        match self.crowd {
            Some(many) => Clump {
                center: many.sphere.truncate(),
                reach: many.sphere.w,
                size: many.stretch * radius,
                count: many.crowd.count,
            },
            None => Clump {
                center: self.world.transform_point3(self.voxels.center),
                reach: 0.,
                size: stretch(Mat3A::from_mat4(self.world)) * radius,
                count: 1,
            },
        }
    }
}

/// How many pixel samples each part's voxels draw for one camera, from 0 (none) to [`ALL`]. Use
/// [`UNDECIDED`] when the shader chooses the share.
#[derive(Default)]
pub struct Shares {
    values: Vec<u32>,
    /// Starting index of each object's part shares in `values`.
    first: Vec<u32>,
    /// The most shares that later frames could have. Without enough room, a camera forgets its
    /// voxel sizes when their number grows.
    pub room: u64,
}

impl Shares {
    /// Append the next object, with one share per part.
    pub fn push(&mut self, shares: impl IntoIterator<Item = u32>) {
        self.first.push(self.values.len() as u32);
        self.values.extend(shares);
    }

    /// Shares in part order. Panics if the object index is out of range.
    pub fn of(&self, object: usize) -> &[u32] {
        let start = self.first[object] as usize;
        let end = self.first.get(object + 1);
        &self.values[start..end.map_or(self.values.len(), |&end| end as usize)]
    }
}

/// Counts the GPU memory that voxels use across models.
#[derive(Clone, Default)]
pub struct Memory(Arc<Mutex<u64>>);

/// Dropping this gives its bytes back.
pub struct Reserved {
    memory: Memory,
    bytes: u64,
}

impl Memory {
    pub fn bytes(&self) -> u64 {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Counts these bytes until the result is dropped.
    pub fn reserve(&self, bytes: u64) -> Reserved {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) += bytes;
        Reserved {
            memory: self.clone(),
            bytes,
        }
    }
}

impl Drop for Reserved {
    fn drop(&mut self) {
        let used = &self.memory.0;
        *used.lock().unwrap_or_else(PoisonError::into_inner) -= self.bytes;
    }
}

/// A shader of your own that draws voxels, and the names of its entry points.
///
/// Write it in WESL with the functions in `voxlets::hits`, and compile it to WGSL with
/// [`shader_packages`](crate::shader_packages).
#[derive(Clone)]
pub struct Program {
    /// WGSL source.
    pub source: Cow<'static, str>,
    pub vertex: &'static str,
    /// Pixel shaders that stop rays at surfaces already drawn and that don't, in that order.
    pub camera: [&'static str; 2],
    /// Pixel shader for shadow maps, which only writes depth.
    pub shadow: &'static str,
    /// Textures, buffers and samplers of your own, if the shader needs any.
    pub resources: Option<Resources>,
}

/// Pipelines for selecting levels and drawing voxels.
pub struct Pipelines {
    fill: w::ComputePipeline,
    spread: w::ComputePipeline,
    tables: w::BindGroupLayout,
    spreads: w::BindGroupLayout,
    /// Shared voxel storage for models created with these pipelines.
    pool: Arc<Pool>,
    /// For ordinary voxels and for those in a compact format.
    draw: [OnceLock<Draws>; 2],
    views: [w::BindGroupLayout; 2],
    shader: w::ShaderModule,
    /// The app's shader and the formats it draws to.
    program: Program,
    formats: Formats,
}

/// Camera with depth clipping, camera without clipping and shadow maps, in that order.
type Draws = [w::RenderPipeline; 3];

impl Pipelines {
    pub fn new(device: &w::Device, formats: &Formats, mut program: Program) -> Self {
        const LABEL: Option<&str> = Some("Voxlets model voxels");
        let group = |entries: &[w::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: LABEL,
                entries,
            })
        };

        // Listing voxels.
        const COMPUTE: w::ShaderStages = w::ShaderStages::COMPUTE;
        let uniform = w::BufferBindingType::Uniform;
        let eye = buffer_entry(0, COMPUTE, uniform, Some(STRIDE));
        let reads = (1..5).map(|k| buffer_entry(k, COMPUTE, READ, None));
        let writes = (5..9).map(|k| buffer_entry(k, COMPUTE, WRITE, None));
        let entries = std::iter::once(eye).chain(reads).chain(writes);
        let tables = group(&entries.collect::<Vec<_>>());
        let entries = [(0, READ), (1, READ), (2, WRITE)];
        let spreads = group(&entries.map(|(k, ty)| buffer_entry(k, COMPUTE, ty, None)));

        // Drawing voxels.
        const BOTH: w::ShaderStages = w::ShaderStages::VERTEX_FRAGMENT;
        const FRAGMENT: w::ShaderStages = w::ShaderStages::FRAGMENT;
        const VERTEX: w::ShaderStages = w::ShaderStages::VERTEX;
        let common = [
            buffer_entry(0, BOTH, uniform, Some(VIEW)),
            buffer_entry(2, BOTH, READ, None),
            buffer_entry(18, VERTEX, READ, None),
            buffer_entry(19, BOTH, uniform, Some(16)),
        ];
        let depth = w::BindGroupLayoutEntry {
            binding: 4,
            visibility: FRAGMENT,
            ty: w::BindingType::Texture {
                sample_type: w::TextureSampleType::Depth,
                view_dimension: w::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let previous = buffer_entry(1, FRAGMENT, uniform, Some(PREVIOUS));
        let views = [
            group(&[&common[..], &[previous, depth]].concat()),
            group(&common),
        ];
        let field = group(&[buffer_entry(0, FRAGMENT, READ, None)]);
        if !device
            .features()
            .contains(w::Features::SHADER_EARLY_DEPTH_TEST)
        {
            // Boxes behind other things then cost more, but look the same.
            program.source = program.source.replace(EARLY, "").into();
        }
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: LABEL,
            source: w::ShaderSource::Wgsl(std::mem::take(&mut program.source)),
        });
        let pipelines = Self {
            fill: compute(device, &tables, crate::LEVELS, "fill"),
            spread: compute(device, &spreads, crate::SPREAD, "spread"),
            draw: Default::default(),
            tables,
            spreads,
            pool: Pool::new(device, field),
            views,
            shader,
            program,
            formats: formats.clone(),
        };
        pipelines.draws(device, false);
        pipelines
    }

    /// The pipelines that draw voxels, compiled on the first call. `packed` selects the ones for
    /// compact formats.
    fn draws(&self, device: &w::Device, packed: bool) -> &Draws {
        self.draw[usize::from(packed)].get_or_init(|| self.compile(device, packed))
    }

    fn compile(&self, device: &w::Device, packed: bool) -> Draws {
        const LABEL: Option<&str> = Some("Voxlets model voxels");
        // The number of `PACKED` in `voxels.wesl`.
        let constants: &[_] = if packed { &[("2", 1.)] } else { &[] };
        let program = &self.program;
        let targets = self.formats.targets();
        let own = program.resources.as_ref().map(|own| &own.layout);
        let draw = |entry: &str, view: &w::BindGroupLayout, targets: &[_]| {
            let groups = [Some(view), Some(self.pool.layout()), None, own];
            let used = if own.is_some() { 4 } else { 2 };
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: LABEL,
                bind_group_layouts: &groups[..used],
                immediate_size: 0,
            });
            let options = w::PipelineCompilationOptions {
                constants,
                ..Default::default()
            };
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: LABEL,
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &self.shader,
                    entry_point: Some(program.vertex),
                    compilation_options: options.clone(),
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &self.shader,
                    entry_point: Some(entry),
                    compilation_options: options,
                    targets,
                }),
                primitive: Default::default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: self.formats.depth,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let views = &self.views;
        [
            draw(program.camera[0], &views[0], &targets),
            draw(program.camera[1], &views[0], &targets),
            draw(program.shadow, &views[1], &[]),
        ]
    }

    /// The app's [`Formats::words`].
    pub(crate) fn words(&self) -> [u32; 2] {
        self.formats.words
    }

    /// Compiles a shader that calculates undecided shares. Pass WGSL source that uses the
    /// bindings in `levels.wesl`, and an entry point that handles one object per workgroup.
    pub fn sharing(&self, device: &w::Device, source: &str, entry: &str) -> w::ComputePipeline {
        compute(device, &self.tables, source, entry)
    }
}

fn compute(
    device: &w::Device,
    tables: &w::BindGroupLayout,
    source: &str,
    entry: &str,
) -> w::ComputePipeline {
    let module = device.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("Voxlets model voxels"),
        source: w::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(tables)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// One camera's buffers, kept from frame to frame.
#[derive(Default)]
pub struct Uploads {
    eyes: Growing,
    parts: Growing,
    levels: Growing,
    sights: Growing,
    spreads: Growing,
    state: Growing,
    items: Growing,
    counts: Growing,
    lists: Growing,
    starts: Growing,
    history: History,
}

impl Uploads {
    /// Whether the last frame of this camera remembers voxel sizes for an object. Pass the
    /// [`Place::since`](crate::places::Place::since) of its place.
    pub fn knows(&self, places: Stamp, since: u64) -> bool {
        self.history.knows(places, since)
    }

    /// Allocated bytes for voxel instances and their draw lists.
    pub fn list_bytes(&self) -> u64 {
        self.items.size() + self.lists.size()
    }
}

/// Tells which level choices of the previous frame are in `state`.
#[derive(Default)]
struct History {
    /// Alternate halves of `state` so this frame can read the previous choices.
    second_half: bool,
    /// The places that the choices are at, or `None` if there are no choices.
    stamp: Option<Stamp>,
    views: Vec<ViewId>,
}

impl History {
    /// Whether an object already had its place in the previous frame.
    fn knows(&self, places: Stamp, since: u64) -> bool {
        let old = self.stamp.filter(|old| old.id == places.id);
        old.is_some_and(|old| since <= old.now)
    }
}

/// One draw list for a single depth slice in one view.
struct Draw {
    view: usize,
    /// Nearer slices have lower numbers and are drawn earlier.
    slice: usize,
    /// The pass that draws the slice if rays stop at the depth of earlier ones.
    pass: usize,
    /// Index into [`Frame::kinds`].
    list: usize,
    /// Index of the indirect draw command in `counts` and of the uniform row in `starts`.
    row: usize,
}

/// Voxels that share a buffer and format can share a draw call.
struct Kind {
    /// Buffer index in the [`Pool`].
    block: usize,
    packed: bool,
    field: w::BindGroup,
}

/// Candidate objects, draw calls and list capacities for each view.
#[derive(Default)]
struct Lists {
    sights: Vec<Sight>,
    /// Range of candidate objects in `sights` for each view.
    ranges: Vec<Range<usize>>,
    /// The candidate objects in crowds. Their rows follow `sights`, and `first_sight` counts
    /// from there until then.
    spreads: Vec<Spread>,
    /// Range of those rows for each view, counted in the same way.
    spread_ranges: Vec<Range<usize>>,
    draws: Vec<Draw>,
    /// List offset and sampling phase for each draw.
    starts: Vec<[u32; 2]>,
    items: u64,
    entries: u64,
    counts: usize,
}

impl Lists {
    /// Supply a far mesh tag or [`NONE`] per object. `seen(view, object)` must include
    /// every object whose voxels could be visible in that view. `cuts` specifies the depths that
    /// divide each view into slices. `phases` shifts each view's sampling pattern. `passes`
    /// limits camera passes from near to far. Each slice has one list per buffer and format
    /// combination (`kinds` in total).
    ///
    /// Returns an error if a list is too long for the device.
    fn new(
        device: &w::Device,
        (cuts, phases, passes, kinds): (&[Cuts], &[u32], usize, usize),
        objects: &[Object],
        (shares, far): (&Shares, &[u32]),
        seen: impl Fn(usize, usize) -> bool,
    ) -> Result<Self> {
        // Count boxes separately for the camera (view zero) and shadow maps.
        let count = |o: usize, camera| objects[o].drawn(shares.of(o), far[o], camera).count();
        let counts = (0..objects.len()).map(|o| [count(o, true), count(o, false)]);
        let counts: Vec<_> = counts.collect();

        let mut lists = Self::default();
        let mut spread = 0;
        for (view, cuts) in cuts.iter().enumerate() {
            let slices = slices::count(cuts);
            let (start, start_spread) = (lists.sights.len(), spread);
            let boxes = |o: usize| counts[o][view.min(1)];
            let own = (0..objects.len()).filter(|&o| boxes(o) > 0 && seen(view, o));
            let own: Vec<_> = own.collect();

            // Reserve enough space in each list for every visible box.
            let all = |o: usize| boxes(o) * objects[o].count();
            let room = own.iter().map(|&o| all(o)).sum::<usize>();
            for &object in &own {
                let boxes = boxes(object) as u32;
                let sight = Sight {
                    object: object as u32,
                    first_item: lists.items as u32,
                    first_list: lists.entries as u32,
                    room: room as u32,
                    first_count: lists.counts as u32,
                    lists: kinds as u32,
                    boxes,
                    ..Default::default()
                };
                lists.items += all(object) as u64;
                let Some(Many { crowd, .. }) = objects[object].crowd else {
                    lists.sights.push(sight);
                    continue;
                };
                lists
                    .spreads
                    .extend(crowd.split().map(|(before, own)| Spread {
                        sight: Sight {
                            first_item: sight.first_item + before * boxes,
                            ..sight
                        },
                        first_member: own.first,
                        count: own.count,
                        first_sight: spread as u32 + before,
                        rows: 0,
                    }));
                spread += crowd.count as usize;
            }

            let slices_used = if own.is_empty() { 0 } else { slices };
            for (slice, list) in (0..slices_used).flat_map(|s| (0..kinds).map(move |k| (s, k))) {
                lists.draws.push(Draw {
                    view,
                    slice,
                    // Only camera rays can stop at depths recorded by earlier passes.
                    pass: if view == 0 {
                        slices::pass(slice, slices, passes)
                    } else {
                        0
                    },
                    list,
                    row: lists.counts,
                });
                lists.starts.push([lists.entries as u32, phases[view]]);
                lists.counts += 1;
                lists.entries += room as u64;
            }
            lists.ranges.push(start..lists.sights.len());
            lists.spread_ranges.push(start_spread..spread);

            // Check after each view so oversized lists stop growing immediately.
            for bytes in [
                STRIDE * lists.starts.len() as u64,
                size_of::<[u32; 4]>() as u64 * lists.counts as u64,
                256 * lists.items,
                4 * lists.entries,
                (size_of::<Sight>() * (lists.sights.len() + spread)) as u64,
            ] {
                check(device, bytes)?;
            }
        }
        Ok(lists)
    }
}

/// Voxel selections and draw commands for one camera and its shadow maps.
pub struct Frame {
    models: Arc<[Arc<ModelVoxels>]>,
    kinds: Vec<Kind>,
    draws: Vec<Draw>,
    /// Number of reserved command rows in `counts`, including unused entries.
    rows: usize,
    /// Number of objects with a share that a shader must calculate.
    undecided: u32,
    /// Number of candidate objects per view, first single ones and then those in crowds.
    sights: Vec<u32>,
    /// What lists the objects of crowds, and how many workgroups that takes.
    spread: Option<(w::BindGroup, u32)>,
    state: w::Buffer,
    /// Byte range of `state` that must be cleared before selecting levels.
    clear: Range<u64>,
    counts: w::Buffer,
    tables: w::BindGroup,
    /// Camera bindings first, shadow bindings second.
    views: [w::BindGroup; 2],
    /// Optional bindings for shadow cameras supplied separately in [`Self::new`].
    own_views: Option<w::BindGroup>,
    shares: Shares,
    /// Word offset of this frame's first share in `state`.
    base: u32,
    forgot: bool,
    history: History,
    uploaded: u64,
}

impl Frame {
    /// Upload data for listing voxels. Pass `views`, `eyes` and stable `ids` in matching
    /// order, camera first. If some shadow maps need a different split between triangles and
    /// voxels, add a second entry for the object just for those maps.
    /// `rows` must have a [`Row`](lodlets_core::gpu::Row) at each [`Object::row`], with a place
    /// from the [`Places`](crate::places::Places) that `places` belongs to. `members` is the list
    /// that [`Object::crowd`] refers to. It can be `None` if there are no crowds.
    /// Supply a far mesh tag or [`NONE`] for each object. `shares` can have extra entries
    /// after the last object. They reach the GPU, but no voxels are drawn for them.
    ///
    /// `passes` limits the number of passes used to draw the camera's voxels. Values above 8 have
    /// no further effect. Multiple passes require `clip`. Use 1 to draw from near to far in one
    /// pass. Use 0 to draw each view, including shadow maps, in one pass in no particular order.
    ///
    /// Supply `own_views` when a shadow layer needs a different camera from [`Targets::view`].
    /// Include one [`ViewUniform`](lodlets_core::view::ViewUniform) per view in `views` order.
    /// Pass `None` for the offsets in [`Self::draw`] to select this buffer for a shadow map.
    ///
    /// Immediately submits pending voxel copies to the GPU.
    ///
    /// Returns an error if buffers exceed device limits or a model uses different `pipelines`.
    /// Missing camera data or invalid indices can panic.
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        uploads: &mut Uploads,
        (views, eyes, ids): (&[View], &[Eye], &[ViewId]),
        (rows, members, places): (&w::Buffer, Option<&w::Buffer>, Stamp),
        (models, objects, shares, far): (Vec<Arc<ModelVoxels>>, &[Object], Shares, &[u32]),
        (targets, own_views, passes): (Targets, Option<&w::Buffer>, usize),
    ) -> Result<Self> {
        // Check the state buffer size before allocating per-view lists.
        let count = shares.values.len() as u64;
        let choices = u64::from(places.end) * eyes.len() as u64;
        let bytes = |shares: u64| 8 * (choices + shares).max(1);
        let most = check(device, bytes(count))?;
        let wide = bytes(count.max(shares.room));
        let bytes = if wide <= most { wide } else { bytes(count) };

        // Growing the buffer loses the previous frame's choices. Discard their offsets too.
        let size = uploads.state.size();
        let state = uploads.state.fit(device, bytes, U::COPY_DST)?;
        let forgot = state.size() != size;
        if forgot {
            uploads.history = History::default();
        }
        let old = &uploads.history;
        let half = (state.size() / 8) as u32;
        let place = |second| if second { half } else { 0 };
        let first_choice = place(!old.second_half);
        let old_choice = place(old.second_half);
        let base = first_choice + choices as u32;
        let values = bytemuck::cast_slice(&shares.values);
        queue.write_buffer(&state, 4 * u64::from(base), values);

        // Skip objects outside the view and exclude non-casters from shadow maps.
        let lenses: Vec<_> = views.iter().map(Lens::new).collect();
        let seen = |v: usize, o: usize| {
            let object = &objects[o];
            if !object.seen.by(v) || views[v].shadow && !object.shadows {
                return false;
            }
            if object.crowd.is_some() {
                return true;
            }
            let view_from_object = views[v].view_from_world * object.world.as_dmat4();
            let voxels = object.voxels;
            lenses[v].sees_inside(view_from_object, voxels.center, voxels.radius)
        };
        let solid = |o| shares.of(o).iter().any(|&own| own != 0);
        let solid: Vec<bool> = (0..objects.len()).map(solid).collect();
        let seen = |v| -> Vec<bool> {
            let all = solid.iter().enumerate();
            all.map(|(o, &solid)| solid && seen(v, o)).collect()
        };
        let seen: Vec<_> = (0..eyes.len()).map(seen).collect();
        let mut cuts = vec![Cuts::default(); eyes.len()];
        if passes > 0 {
            for ((cuts, view), seen) in cuts.iter_mut().zip(views).zip(&seen) {
                let own = objects.iter().zip(seen).filter(|(_, seen)| **seen);
                *cuts = slices::cuts(view, own.map(|(object, _)| object.clump()));
            }
        }

        // Store each model's parts and levels once for all its placements.
        let fields = pipelines.pool.flush(device, queue)?;
        let (mut parts, mut levels, mut first_part) = (vec![], vec![], vec![]);
        let mut kinds: Vec<Kind> = vec![];
        for model in &models {
            first_part.push(parts.len() as u32);
            for (p, part) in model.parts.iter().enumerate() {
                parts.push(PartRow {
                    first_level: levels.len() as u32,
                    levels: part.levels.len() as u32,
                    flags: part.flags | if model.lags(p) { LAGS } else { 0 },
                    switch_size: part.switch,
                    loaded: model.loaded_level(p) as u32,
                    merges: part.merges as u32,
                    shared: part.shared.map_or(NONE, |p| p as u32),
                });
                for (level, field) in part.levels.iter().zip(&model.fields[p]) {
                    let mut level = *level;
                    if let Some(Field { slot, packed, .. }) = field.as_deref() {
                        let (block, packed) = (slot.block(&pipelines.pool)?, *packed);
                        let same = |own: &Kind| (own.block, own.packed) == (block, packed);
                        level.field = slot.word();
                        level.list = kinds.iter().position(same).unwrap_or_else(|| {
                            let field = fields[block].clone();
                            kinds.push(Kind {
                                block,
                                packed,
                                field: field.expect("the voxels are in it"),
                            });
                            kinds.len() - 1
                        }) as u32;
                    }
                    levels.push(level);
                }
            }
        }

        let phases: Vec<_> = eyes.iter().map(|eye| eye.phase).collect();
        let list = |cuts: &[Cuts]| {
            let seen = |v: usize, o: usize| seen[v][o];
            let draws = (cuts, &phases[..], passes, kinds.len());
            Lists::new(device, draws, objects, (&shares, far), seen)
        };
        let mut lists = list(&cuts);
        let long = |lists: &Lists| 4 * lists.entries > SLICED_BYTES;
        if cuts.iter().any(|cuts| slices::count(cuts) > 1) && lists.as_ref().map_or(true, long) {
            // Use one slice per view to avoid reserving space for every box repeatedly.
            cuts.fill(Cuts::default());
            lists = list(&cuts);
        }
        let mut lists = lists?;

        // The levels that the views want follow the draw commands.
        let wants = 4 * lists.counts;
        let mut commands = vec![[18u32, 0, 0, 0]; lists.counts].into_flattened();
        commands.resize(wants + parts.len(), 0);
        check(device, 4 * commands.len() as u64)?;
        // Shares are calculated once for all views, so these objects follow those of the views.
        let first_undecided = lists.sights.len() as u32;
        let undecided = (0..objects.len()).filter(|&o| shares.of(o).contains(&UNDECIDED));
        lists.sights.extend(undecided.map(|object| Sight {
            object: object as u32,
            ..Default::default()
        }));
        let undecided = lists.sights.len() as u32 - first_undecided;
        let first_spread = lists.sights.len() as u32;
        let spread_rows = lists.spreads.len() as u32;
        for spread in &mut lists.spreads {
            spread.first_sight += first_spread;
            spread.rows = spread_rows;
        }
        let spread_sights = lists.spreads.iter_mut().map(|own| &mut own.sight);
        for sight in lists.sights.iter_mut().chain(spread_sights) {
            let o = sight.object as usize;
            let object = &objects[o];
            *sight = Sight {
                object: object.row,
                first_part: first_part[object.model],
                parts: object.voxels.parts.len() as u32,
                first_share: base + shares.first[o],
                known: (object.known && old.stamp.is_some()).into(),
                pieces: object.pieces as u32,
                voxel_size: object.voxel_size,
                far: far[o],
                ..*sight
            };
        }
        // Reserve row zero for calculating shares, followed by one `fill` row per view for
        // single objects and then one for crowds.
        let mut eye_rows = vec![Eye {
            first: first_undecided,
            count: undecided,
            ..eyes[0]
        }];
        eye_rows.extend(
            eyes.iter()
                .zip(&lists.ranges)
                .zip(0..)
                .map(|((eye, own), v)| {
                    let place = old.views.iter().position(|id| *id == ids[v as usize]);
                    let old_choices = old.stamp.zip(place);
                    let old_choices =
                        old_choices.map_or(NONE, |(own, v)| old_choice + own.end * v as u32);
                    Eye {
                        choices: first_choice + places.end * v,
                        old_choices,
                        first: own.start as u32,
                        count: own.len() as u32,
                        wants: wants as u32,
                        cuts: cuts[v as usize],
                        ..*eye
                    }
                }),
        );
        for (view, own) in lists.spread_ranges.iter().enumerate() {
            eye_rows.push(Eye {
                first: first_spread + own.start as u32,
                count: own.len() as u32,
                ..eye_rows[1 + view]
            });
        }
        let starts = lists.starts.iter().map(|&start| {
            let mut row = [0u32; STRIDE as usize / 4];
            row[..2].copy_from_slice(&start);
            row
        });
        let starts: Vec<_> = starts.collect();

        let mut uploaded = values.len() as u64;
        let mut upload = |buffer: &mut Growing, bytes: &[u8], usage| -> Result<_> {
            uploaded += bytes.len() as u64;
            let buffer = buffer.fit(device, bytes.len() as u64, usage | U::COPY_DST)?;
            queue.write_buffer(&buffer, 0, bytes);
            Ok(buffer)
        };
        fn cast<T: Pod>(rows: &[T]) -> &[u8] {
            bytemuck::cast_slice(rows)
        }
        let none = U::empty();
        let indirect = U::INDIRECT | U::COPY_SRC;
        let eyes = upload(&mut uploads.eyes, cast(&eye_rows), U::UNIFORM)?;
        let starts = upload(&mut uploads.starts, cast(&starts), U::UNIFORM)?;
        let parts = upload(&mut uploads.parts, cast(&parts), none)?;
        let levels = upload(&mut uploads.levels, cast(&levels), none)?;
        // Shaders fill in the rows of crowds, so only make room for them.
        let in_crowds = lists.spread_ranges.last().map_or(0, |own| own.end);
        let size = size_of::<Sight>() * (lists.sights.len() + in_crowds);
        uploads.sights.fit(device, size as u64, U::COPY_DST)?;
        let sights = upload(&mut uploads.sights, cast(&lists.sights), none)?;
        let spreads = upload(&mut uploads.spreads, cast(&lists.spreads), none)?;
        let counts = upload(&mut uploads.counts, cast(&commands), indirect)?;
        let items = uploads.items.fit(device, 256 * lists.items, none)?;
        let entries = uploads.lists.fit(device, 4 * lists.entries, none)?;

        let bind = |layout, entries: &[w::BindGroupEntry]| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets model voxels"),
                layout,
                entries,
            })
        };
        let part_of = |binding, buffer, size| w::BindGroupEntry {
            binding,
            resource: range(buffer, size),
        };
        let mut tables = vec![part_of(0, &eyes, STRIDE)];
        let buffers = [
            (1, rows),
            (2, &parts),
            (3, &levels),
            (4, &sights),
            (5, &state),
            (6, &items),
            (7, &counts),
            (8, &entries),
        ];
        tables.extend(buffers.iter().map(whole));
        let shadow = vec![
            part_of(0, targets.view, VIEW),
            whole(&(2, &items)),
            whole(&(18, &entries)),
            part_of(19, &starts, 16),
        ];
        let stored = own_views.map(|views| {
            let mut entries = shadow.clone();
            entries[0] = part_of(0, views, VIEW);
            bind(&pipelines.views[1], &entries)
        });
        let mut camera = shadow.clone();
        camera.push(part_of(1, targets.previous, PREVIOUS));
        camera.push(w::BindGroupEntry {
            binding: 4,
            resource: w::BindingResource::TextureView(targets.depth),
        });

        let first_choice = 4 * u64::from(first_choice);
        let spread = (spread_rows > 0).then(|| {
            let members = members.expect("crowds need a list of members");
            let buffers = [(0, &spreads), (1, members), (2, &sights)];
            let entries: Vec<_> = buffers.iter().map(whole).collect();
            (bind(&pipelines.spreads, &entries), spread_rows)
        });
        let counted = lists.ranges.iter().chain(&lists.spread_ranges);
        Ok(Self {
            spread,
            tables: bind(&pipelines.tables, &tables),
            views: [
                bind(&pipelines.views[0], &camera),
                bind(&pipelines.views[1], &shadow),
            ],
            own_views: stored,
            undecided,
            sights: counted.map(|r| r.len() as u32).collect(),
            draws: lists.draws,
            rows: lists.counts,
            clear: first_choice..first_choice + 4 * choices,
            history: History {
                second_half: !old.second_half,
                stamp: Some(places),
                views: ids.to_vec(),
            },
            models: models.into(),
            kinds,
            state,
            counts,
            shares,
            base,
            forgot,
            uploaded,
        })
    }

    /// Bytes copied to the GPU for this frame.
    pub fn uploaded(&self) -> u64 {
        self.uploaded
    }

    /// True if the previous level choices were lost. Voxel size can then change even
    /// when the camera and models stand still.
    pub fn forgot(&self) -> bool {
        self.forgot
    }

    /// Return the object's CPU shares and the first share's GPU word offset.
    /// Shares may still be undecided. An invalid object index panics.
    pub fn shares(&self, object: usize) -> (&[u32], u32) {
        let first = self.base + self.shares.first[object];
        (self.shares.of(object), first)
    }

    /// GPU buffer containing the shares.
    pub fn state(&self) -> &w::Buffer {
        &self.state
    }

    /// Keep draws only for selected views. All views retain level choices for the next frame.
    pub fn draw_only(&mut self, views: impl Fn(usize) -> bool) {
        self.draws.retain(|draw| views(draw.view));
    }

    /// How many passes to draw this view in. With `clip`, it's more than one where many objects
    /// overlap in the camera's view. Later passes have what is farther away. Copy the depth after
    /// each one, so that rays in the next can stop there.
    pub fn passes(&self, view: usize, clip: bool) -> usize {
        let own = self.draws.iter().filter(|draw| clip && draw.view == view);
        own.map(|draw| draw.pass).max().map_or(1, |last| last + 1)
    }

    /// Number of retained draw calls for this view.
    pub fn draws(&self, view: usize) -> usize {
        self.draws.iter().filter(|d| d.view == view).count()
    }

    /// Record the voxel draw lists. If any share is undecided, pass a pipeline from
    /// [`Pipelines::sharing`] in `share`, which runs first. Anything else that reads the
    /// shares must come later.
    pub fn choose(
        &mut self,
        (pipelines, share): (&Pipelines, Option<&w::ComputePipeline>),
        encoder: &mut w::CommandEncoder,
        uploads: &mut Uploads,
    ) {
        if !self.clear.is_empty() {
            let size = self.clear.end - self.clear.start;
            encoder.clear_buffer(&self.state, self.clear.start, Some(size));
        }
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets choose voxels"),
            timestamp_writes: None,
        });
        if let Some((spreads, count)) = &self.spread {
            pass.set_pipeline(&pipelines.spread);
            pass.set_bind_group(0, spreads, &[]);
            pass.dispatch_workgroups((*count).min(ROW), count.div_ceil(ROW), 1);
        }
        let mut run = |pipeline, row: usize, count: u32| {
            if count > 0 {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.tables, &[(row as u64 * STRIDE) as u32]);
                let groups = count.div_ceil(THREADS);
                pass.dispatch_workgroups(groups.min(ROW), groups.div_ceil(ROW), 1);
            }
        };
        if let Some(share) = share {
            run(share, 0, self.undecided);
        }
        for (i, &count) in self.sights.iter().enumerate() {
            run(&pipelines.fill, 1 + i, count);
        }
        uploads.history = std::mem::take(&mut self.history);
    }

    /// Draw one of a view's [`passes`](Self::passes). Pass the byte offsets of the view's
    /// [`ViewUniform`] and of the camera's [`PreviousUniform`]. Only the camera uses the second
    /// one and `clip`, which stops rays at surfaces already in the depth buffer.
    ///
    /// For a shadow map, pass `None` for `offsets` to read entry `view` from `own_views`.
    /// This panics if you didn't supply that buffer to [`Self::new`].
    ///
    /// [`ViewUniform`]: lodlets_core::view::ViewUniform
    /// [`PreviousUniform`]: lodlets_core::view::PreviousUniform
    pub fn draw(
        &self,
        pipelines: &Pipelines,
        pass: &mut w::RenderPass,
        (view, number): (usize, usize),
        offsets: Option<[u32; 2]>,
        clip: bool,
    ) {
        let camera = view == 0;
        let (shadow, offsets) = match offsets {
            Some(offsets) => (&self.views[1], offsets),
            None => {
                let own = self.own_views.as_ref().expect("needs `own_views`");
                (own, [(view as u64 * VIEW) as u32, 0])
            }
        };
        let kind = match (camera, clip) {
            (true, true) => 0,
            (true, false) => 1,
            (false, _) => 2,
        };
        if let Some(own) = &pipelines.program.resources {
            pass.set_bind_group(3, &own.group, &[]);
        }
        // Keep buffer slots alive until the GPU finishes drawing these models.
        let models = self.models.clone();
        pass.on_submitted_work_done(move || drop(models));

        let draws = self.draws.iter().filter(|draw| draw.view == view);
        for draw in draws.filter(|draw| !clip || draw.pass == number) {
            let own = &self.kinds[draw.list];
            let draws = pipelines.draw[usize::from(own.packed)].get();
            pass.set_pipeline(&draws.expect("compiled with the model")[kind]);
            let start = (draw.row as u64 * STRIDE) as u32;
            if camera {
                pass.set_bind_group(0, &self.views[0], &[offsets[0], offsets[1], start]);
            } else {
                pass.set_bind_group(0, shadow, &[offsets[0], start]);
            }
            pass.set_bind_group(1, &own.field, &[]);
            pass.draw_indirect(&self.counts, COUNTS * draw.row as u64);
        }
    }

    /// The buffer that [`Tally`] reads after the GPU has filled it, and how many bytes of it.
    pub fn counts(&self) -> (&w::Buffer, u64) {
        let parts: usize = self.models.iter().map(|model| model.parts()).sum();
        (&self.counts, COUNTS * self.rows as u64 + 4 * parts as u64)
    }

    /// Call this after [`Self::draw_only`].
    pub fn tally(&self) -> Tally {
        let models = self.models.iter();
        Tally {
            draws: self
                .draws
                .iter()
                .map(|draw| (draw.row, (draw.view == 0).then_some(draw.slice)))
                .collect(),
            first: 4 * self.rows,
            models: models.map(|m| (m.id, m.parts.clone())).collect(),
        }
    }
}

/// Voxels that a view would draw if they were loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Want {
    /// The [`ModelVoxels::id`].
    pub model: u64,
    pub part: usize,
    /// Counts from the finest.
    pub level: usize,
}

/// Makes sense of the words in [`Frame::counts`], once they are back on the CPU.
pub struct Tally {
    /// Command row for each draw call, and its slice if it's for the camera.
    draws: Vec<(usize, Option<usize>)>,
    /// Index of the word with the first part's wanted level.
    first: usize,
    models: Vec<(u64, Arc<[Part]>)>,
}

impl Tally {
    /// How many boxes of voxels were drawn for the camera and for shadows.
    pub fn drawn(&self, counts: &[u32]) -> [u64; 2] {
        let mut totals = [0; 2];
        for &(row, slice) in &self.draws {
            totals[usize::from(slice.is_none())] += u64::from(counts[4 * row + 1]);
        }
        totals
    }

    /// How many of the camera's slices had any voxels.
    pub fn slices(&self, counts: &[u32]) -> usize {
        let draws = self.draws.iter().filter(|(row, _)| counts[4 * row + 1] > 0);
        let used: HashSet<_> = draws.filter_map(|&(_, slice)| slice).collect();
        used.len()
    }

    /// The finest voxels that the camera or its shadows wanted of each part in view.
    pub fn wants<'a>(&'a self, counts: &'a [u32]) -> impl Iterator<Item = Want> + 'a {
        let models = self.models.iter();
        let parts = models.flat_map(|(model, parts)| {
            let parts = parts.iter().enumerate();
            parts.map(move |(p, part)| (*model, p, part.levels.len()))
        });
        let words = &counts[self.first..];
        parts.zip(words).filter_map(|((model, part, levels), &n)| {
            Some(Want {
                model,
                part,
                level: levels.checked_sub(n as usize).filter(|_| n > 0)?,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_tell_what_was_drawn_and_wanted() {
        let part = |levels| Part {
            flags: 0,
            switch: 1.,
            merges: 0,
            gradual: false,
            shared: None,
            levels: vec![LevelRow::zeroed(); levels],
            coarsest: None,
        };
        let tally = Tally {
            draws: vec![(0, Some(0)), (2, None)],
            first: 12,
            models: vec![
                (7, [part(3), part(0)].into()),
                (9, [part(5), part(4)].into()),
            ],
        };
        let mut counts = vec![6, 10, 0, 0, 6, 20, 0, 0, 6, 30, 0, 0];
        assert_eq!(counts.len(), tally.first);
        // The finest of three levels, nothing, the coarsest of five and nothing.
        counts.extend([3, 0, 1, 0]);
        assert_eq!((tally.drawn(&counts), tally.slices(&counts)), ([10, 30], 1));
        let want = |model, part, level| Want { model, part, level };
        let wants: Vec<_> = tally.wants(&counts).collect();
        assert_eq!(wants, [want(7, 0, 0), want(9, 0, 4)]);
    }
}

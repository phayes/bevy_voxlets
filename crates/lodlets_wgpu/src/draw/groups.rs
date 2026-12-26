//! Groups nearby models so their distant voxels can share one far mesh.
use super::{
    atlas::{Atlas, Mesh, Stored, TRIANGLES},
    covers::Covers,
    draw::Kind,
    gpu::{self, GpuError, Row, guarded},
    handoff::WIDTH,
    ids::{GroupId, Key},
    meshes::Meshes,
    model::{DrawModel, Pipelines},
    plan::{Fade, Gauge, Object, Section, chunks},
    scene::Scene,
    tiles::Tiles,
    view::{Lens, Seen, View, stretch},
    voxels::{Eye, NONE, Shares},
};
use crate::meshlets::{MeshletLimits, MeshletTables};
use crate::voxels::bake::Readback;
use crate::{
    ViewQuality,
    far::{
        ColoredMesh, Colorer, Numbered, Quality, Renderer, Resident, Target, Tile, VALUES,
        View as BakeView, bounds, filled,
        paint::{Painter, Painting, Settings, Source},
    },
};
use anyhow::{Context, Result, anyhow, ensure};
use glam::{Mat3, Mat3A, Mat4, UVec3, Vec3, Vec4};
use lodlets::rules::{self, ALL, HandoffMode};
use pecania::workgroup::{
    MeshletLodOptions, MeshletOptions,
    gpu::{MeshletInput, MeshletLodInput, Runtime, VertexAttributes},
};
use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet, hash_map::Entry},
    ops::Range,
    slice::from_ref,
    sync::{
        Arc, Weak,
        atomic::{self, AtomicU64},
    },
    thread::JoinHandle,
};
use wgpu::{self as w, BufferUsages as U};

/// Texture width and height per face, in texels.
const SIDE: u32 = 2;
/// Minimum fraction of surface area to retain so small features survive simplification.
const KEEP_AREA: f32 = 0.95;
/// Simplification weights for colour, coverage and normals, in that order. Each weight
/// compares a unit change in the attribute to moving the surface by its own size.
const WEIGHTS: [f32; VALUES] = {
    let (color, covered, facing) = (0.5, 0.5, 0.25);
    [
        color, color, color, covered, covered, covered, covered, covered, covered, facing, facing,
        facing, facing, facing, facing,
    ]
};
/// Paint from three axis directions and four diagonals.
const SIDES: usize = 7;
/// Maximum cell count before rounding grid dimensions to multiples of four.
const MOST_CELLS: f32 = (1 << 22) as f32;
/// Maximum delay in frames after repeated changes invalidate unfinished meshes.
const MOST_PAUSE: u32 = 512;
/// Byte budget for one bake's input and temporary buffers, excluding copy lists and output.
const SCRATCH_BYTES: u64 = 512 << 20;
/// Target byte budget for the lists of copies crossing each column of cells.
const LIST_BYTES: u64 = 64 << 20;
/// Maximum number of meshlet builds running concurrently.
const MOST_THREADS: usize = 16;
/// Stop starting builds when their combined temporary storage reaches this many bytes.
const WORKSPACE_BYTES: u64 = 256 << 20;
/// Per-frame increase in a new mesh's maximum pixel share, on a scale of zero to `ALL`.
const EASE: u32 = 8192;
/// Start baking when cells still look this many times wider than at the start of the switch.
const EARLY: f32 = 1.3;

/// Draws the voxels of nearby models as one mesh in the distance.
///
/// Keep groups compact, such as a small stand of trees. The whole group switches together
/// based on the distance to the nearest point of its bounding box. As a camera approaches
/// that distance, the GPU starts building the mesh in the background. Once ready, the mesh
/// gradually replaces the voxels and simplifies with distance. Triangle-only parts and
/// shadows still come from the individual models.
///
/// Choose stationary models. Moving, changing or removing a member makes the group draw
/// its models separately until a replacement is ready. Adding a member or changing the
/// cell width can leave the previous mesh visible during the rebuild.
///
/// Unused meshes can stay in memory until space runs low. Set the budget with
/// [`Update::most_bytes`]. Direct3D 12 requires the DXC shader compiler. If it is missing,
/// an error is logged and the models are still drawn individually.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarGroup {
    /// Cell width in world units. Start with about a tenth of one model's height. Smaller
    /// cells preserve more detail and switch sooner, at the cost of memory and drawing time.
    /// The product with [`FarQuality::pitch_scale`](lodlets::FarQuality::pitch_scale) must be
    /// finite and positive.
    pub pitch: f32,
    /// Multiplies [`ViewQuality::far_switch`] for this group. Values above the default of 1
    /// switch sooner. The mesh still waits for every included part to finish switching to voxels.
    pub switch_scale: f32,
    /// Multiplies [`ViewQuality::triangle_error`] for this mesh. Defaults to 0.5.
    /// Larger values draw fewer triangles. Zero disables simplification and fading out.
    pub error_scale: f32,
    /// Multiplies [`ViewQuality::fade_out`] for this group. Defaults to 1. Set this or
    /// `error_scale` to zero to keep the mesh visible at any distance.
    pub fade_scale: f32,
}

impl FarGroup {
    /// Creates a group with cell width `pitch` in world units and the default quality scales.
    pub fn new(pitch: f32) -> Self {
        Self {
            pitch,
            switch_scale: 1.,
            error_scale: 0.5,
            fade_scale: 1.,
        }
    }
}

/// A model in a group, and what determines its contribution to the far mesh.
///
/// Use the same values as for the model's [`Object`](super::Object). Otherwise the far mesh
/// looks different from the model or is never drawn.
#[derive(Clone, Debug, PartialEq)]
pub struct Member {
    /// The object's ID and [`DrawModel::id`].
    pub key: Key,
    pub world: Mat4,
    pub seed: u32,
    /// Forcing meshlets excludes parts that could otherwise switch to voxels.
    pub mode: HandoffMode,
}

/// Cell width and members used to build a particular mesh.
#[derive(Clone, Debug, Default, PartialEq)]
struct Recipe {
    pitch: f32,
    /// Keep members sorted by key so successive recipes can be compared in order.
    members: Vec<Member>,
}

impl Recipe {
    /// An old mesh can still represent its original members if all of them are unchanged.
    fn shows(&self, old: &Self) -> bool {
        let mut own = self.members.iter();
        old.members.iter().all(|m| own.any(|o| o == m))
    }

    /// Finish an older bake only if its pitch and all original members still match.
    fn keeps(&self, old: &Self) -> bool {
        self.pitch == old.pitch && self.shows(old)
    }
}

/// World bounds and switching threshold of the parts included in a group.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    low: Vec3,
    high: Vec3,
    /// Multiply by [`Eye::voxel_switch`] for the maximum pixels per world unit at which
    /// every included part has finished switching to voxels.
    pixels_per_unit: f32,
}

impl Place {
    /// Returns `None` if no member has voxels eligible for the far mesh.
    fn new<'a>(members: impl Iterator<Item = (&'a Member, &'a Arc<DrawModel>)>) -> Option<Self> {
        let mut place = Self {
            low: Vec3::INFINITY,
            high: Vec3::NEG_INFINITY,
            pixels_per_unit: f32::INFINITY,
        };
        for (member, model) in members {
            let most = stretch(Mat3A::from_mat4(member.world));
            for part in model.far_parts(member.mode) {
                let (low, high) = enclose(member.world, part.coarsest.bounds);
                (place.low, place.high) = (place.low.min(low), place.high.max(high));
                let own = part.pixels_per_unit / most;
                place.pixels_per_unit = place.pixels_per_unit.min(own);
            }
        }
        (place.low.x <= place.high.x).then_some(place)
    }
}

/// Encloses a transformed local box in a world-axis-aligned box.
fn enclose(world: Mat4, (low, high): (Vec3, Vec3)) -> (Vec3, Vec3) {
    let m = Mat3::from_mat4(world);
    let center = world.transform_point3(0.5 * (low + high));
    let across = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs());
    let reach = across * (0.5 * (high - low));
    (center - reach, center + reach)
}

/// Cell width in pixels at half coverage. Delay the start of the switch until the
/// last included part has finished switching to voxels.
fn halfway(switch: f32, pitch: f32, pixels_per_unit: f32) -> f32 {
    switch.min(pixels_per_unit * pitch / (1. + 0.5 * WIDTH))
}

/// Returns the mesh share from zero to `ALL` for the current and midpoint cell widths in pixels.
fn share(size: f32, halfway: f32) -> u32 {
    let t = (0.5 + (1. - size / halfway) / WIDTH).clamp(0., 1.);
    (ALL as f32 * t * t * (3. - 2. * t)).round() as u32
}

/// A mesh that is ready to draw.
struct Ready {
    /// Tells finished meshes apart. No two have the same number.
    number: u64,
    /// Its number in [`Groups::rows`], which is new in every frame.
    row: u32,
    mesh: Stored,
    /// The single section used to draw this mesh.
    section: Section,
    /// Mesh origin in world coordinates.
    origin: Vec3,
    recipe: Recipe,
    place: Place,
    /// Maximum share this frame, increasing gradually as the mesh appears.
    eased: u32,
}

impl Ready {
    fn world(&self) -> Mat4 {
        Mat4::from_translation(self.origin)
    }
}

#[derive(Default)]
struct Group {
    settings: Option<FarGroup>,
    recipe: Recipe,
    /// Weak references let replaced models release their buffers immediately.
    models: Vec<Weak<DrawModel>>,
    place: Option<Place>,
    /// Consecutive frames with an unchanged recipe and no pending member uploads.
    calm: u32,
    /// Delay in stable frames before rebuilding. Repeated interruptions increase it.
    pause: u32,
    ready: Option<Ready>,
    /// Failed recipe to skip until the inputs change.
    failed: Option<Recipe>,
    /// Whether the current recipe has already failed once on the GPU.
    again: bool,
    /// Meshlet count in the atlas when this mesh last failed to fit.
    crowded: Option<u32>,
    /// Highest demand across cameras in the last frame. Values above one request a bake.
    wanted: f32,
    /// Whether any camera requesting the mesh could see the group last frame.
    seen: bool,
}

impl Group {
    /// Prioritize visible groups, then the strongest camera demand.
    fn urgency(&self, other: &Self) -> Ordering {
        let wanted = self.wanted.total_cmp(&other.wanted);
        self.seen.cmp(&other.seen).then(wanted)
    }

    /// Allow one delayed retry for a GPU error on the current recipe. Record other failures
    /// so the same recipe won't be tried every frame.
    fn fail(&mut self, recipe: Recipe, error: &anyhow::Error) {
        // A stale build must not consume the current recipe's retry.
        let current = recipe == self.recipe;
        if error.is::<GpuError>() && !(current && self.again) {
            tracing::warn!("a far mesh has to be made again: {error:#}");
            self.again |= current;
            (self.crowded, self.calm, self.pause) = (None, 0, MOST_PAUSE);
        } else {
            tracing::error!("a far mesh can't be made: {error:#}");
            self.failed = Some(recipe);
        }
    }

    /// Schedule a retry after a finished mesh fails to fit. Pass the atlas meshlet count
    /// after removing this group's previous mesh.
    fn wait_for_space(&mut self, used: u32, error: &anyhow::Error) {
        if self.crowded.is_none() {
            tracing::warn!("a far mesh has to wait: {error:#}");
        }
        // Double the delay on each failure up to the retry limit.
        let pause = (2 * self.pause).clamp(MOST_PAUSE, 32 * MOST_PAUSE);
        (self.crowded, self.calm, self.pause) = (Some(used), 0, pause);
        (self.again, self.ready) = (false, None);
    }

    /// Discard stale work and increase the delay before this group can start again.
    fn has_outgrown(&mut self, recipe: &Recipe) -> bool {
        let old = !self.recipe.keeps(recipe);
        if old {
            self.pause = (2 * self.pause + 8).min(MOST_PAUSE);
        }
        old
    }

    /// Checks demand and stability against the current atlas meshlet count.
    fn can_start(&self, used: u32) -> bool {
        // Retry sooner if the atlas holds fewer meshlets than when this group failed to fit.
        let freed = self.crowded.is_some_and(|crowded| used < crowded);
        let pause = if freed { 0 } else { self.pause };
        self.calm > pause && self.waits()
    }

    /// Whether a camera is waiting for a buildable mesh with the current recipe.
    fn waits(&self) -> bool {
        self.wanted > 1.
            && self.place.is_some()
            && self.failed.as_ref() != Some(&self.recipe)
            && self.ready.as_ref().map(|r| &r.recipe) != Some(&self.recipe)
    }
}

/// Reusable GPU resources for baking and simplifying far meshes.
struct Tools {
    renderer: Renderer,
    painter: Painter,
    colorer: Colorer,
    runtime: Runtime,
    /// Identifies the current runtime so older failures cannot reset its replacement.
    version: u32,
}

/// One group being painted or checked on the GPU.
struct Baking {
    group: GroupId,
    recipe: Recipe,
    place: Place,
    origin: Vec3,
    step: Step,
}

/// Current stage of the GPU bake.
enum Step {
    /// Add colours from one more viewing direction each frame.
    Painting(Box<Painting>),
    /// Wait for the GPU to report vertex counts and any errors.
    Checking(Box<Painting>, Numbered, Readback),
}

/// A worker dividing a mesh into meshlets. Keep its handle until it finishes even if
/// the group disappears, because the build cannot stop partway through.
struct Building {
    /// Runtime version in use when the worker started.
    version: u32,
    group: GroupId,
    recipe: Recipe,
    place: Place,
    origin: Vec3,
    thread: JoinHandle<Result<Mesh>>,
    /// Bytes occupied by the input mesh's GPU buffers.
    bytes: u64,
    /// Estimated additional bytes needed during simplification.
    workspace: u64,
}

impl Drop for Groups {
    /// Wait for workers and shader compilation to finish before shutting down the GPU.
    fn drop(&mut self) {
        for build in self.building.drain(..) {
            _ = build.thread.join();
        }
        if let Some(thread) = self.starting.take() {
            _ = thread.join();
        }
    }
}

/// Mesh counts and estimated GPU memory use for this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FarTotals {
    pub ready: usize,
    pub waiting: usize,
    pub failed: usize,
    pub bytes: u64,
}

/// Tracks far meshes and pending builds across frames.
#[derive(Default)]
pub struct Groups {
    groups: HashMap<GroupId, Group>,
    /// Shared storage for finished meshes.
    atlas: Atlas,
    baking: Option<Baking>,
    building: Vec<Building>,
    tools: Option<Tools>,
    /// A worker compiling the shaders for `tools`.
    starting: Option<JoinHandle<Result<Tools>>>,
    /// A setup failure disables further far mesh builds on this device.
    broken: bool,
    /// Bytes reserved for baking, including the mesh being painted.
    scratch: u64,
    /// The members of finished meshes.
    covers: Covers,
}

/// Group settings and model availability for one frame. The default makes no far meshes, so
/// set at least `pitch_scale` and `most_bytes`.
#[derive(Default)]
pub struct Update<'a> {
    pub settings: HashMap<GroupId, FarGroup>,
    /// Pass [`FarQuality::pitch_scale`](lodlets::FarQuality::pitch_scale).
    pub pitch_scale: f32,
    /// Group, member and uploaded model for each ready copy.
    pub members: Vec<(GroupId, Member, &'a Arc<DrawModel>)>,
    /// Groups still waiting for member uploads.
    pub loading: HashSet<GroupId>,
    /// Target byte budget for all finished meshes together.
    pub most_bytes: u64,
}

impl Groups {
    /// Apply group changes and advance pending builds once per frame, before choosing
    /// far meshes for any camera. Returns this frame's statistics.
    pub fn update(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Arc<Pipelines>,
        update: Update,
    ) -> FarTotals {
        let most_bytes = update.most_bytes;
        self.follow(update);
        self.collect((device, queue), pipelines);
        self.advance((device, queue));
        self.shrink(most_bytes);
        self.start((device, queue), pipelines, most_bytes);
        if self.groups.values().all(|g| g.ready.is_none()) {
            self.atlas.clear();
        }
        let totals = self.totals();
        // Clear last frame's requests before cameras register new ones.
        for group in self.groups.values_mut() {
            (group.wanted, group.seen) = (0., false);
        }
        let ready = self.groups.values_mut().filter_map(|g| g.ready.as_mut());
        for (row, ready) in (0..).zip(ready) {
            ready.row = row;
        }
        totals
    }

    /// What shaders read about each far mesh, for all cameras. Stays the same until the next
    /// call to [`Self::update`].
    pub(super) fn rows(&self) -> Vec<Row> {
        let ready = self.groups.values().filter_map(|g| g.ready.as_ref());
        let mut ready: Vec<_> = ready.collect();
        ready.sort_unstable_by_key(|ready| ready.row);
        // A far mesh combines several objects, so it has no single pair of custom values. Its
        // seed depends on the camera, so shaders get that from elsewhere.
        let row = |world| Row::new(world, world, [0; 2], 0);
        let ready = ready.iter().map(|ready| row(ready.world()));
        ready.collect()
    }

    /// Update recipes and discard meshes that still show removed or changed members.
    fn follow(&mut self, update: Update) {
        let Update {
            settings,
            pitch_scale,
            mut members,
            loading,
            ..
        } = update;
        self.groups.retain(|id, _| settings.contains_key(id));
        members.retain(|(group, member, model)| {
            settings.contains_key(group) && model.far_parts(member.mode).next().is_some()
        });
        members.sort_unstable_by_key(|(group, member, _)| (*group, member.key));

        let mut all = members.as_slice();
        let mut order: Vec<_> = settings.into_iter().collect();
        order.sort_unstable_by_key(|(id, _)| *id);
        for (id, settings) in order {
            let count = all.iter().take_while(|(group, ..)| *group == id).count();
            let (own, rest) = all.split_at(count);
            all = rest;
            // Represent every invalid pitch by zero so even NaNs compare consistently.
            let pitch = settings.pitch * pitch_scale;
            let right = pitch.is_finite() && pitch > 0.;
            let recipe = Recipe {
                pitch: if right { pitch } else { 0. },
                members: own.iter().map(|(_, member, _)| member.clone()).collect(),
            };
            let group = self.groups.entry(id).or_default();
            group.settings = Some(settings);
            let calm = group.recipe == recipe && !loading.contains(&id);
            group.calm = if calm {
                group.calm.saturating_add(1)
            } else {
                0
            };
            if group.recipe != recipe {
                let models = own.iter().map(|(_, member, model)| (member, *model));
                group.place = Place::new(models);
                group.models = own
                    .iter()
                    .map(|(.., model)| Arc::downgrade(model))
                    .collect();
                group.recipe = recipe;
                group.again = false;
                if group.crowded.take().is_some() {
                    group.pause = 0;
                }
                if !right && !own.is_empty() {
                    // Report an invalid pitch once even for a constantly moving group.
                    let recipe = group.recipe.clone();
                    if group.failed.as_ref().is_some_and(|old| old.pitch == 0.) {
                        group.failed = Some(recipe);
                    } else {
                        let error = anyhow!(
                            "the pitch of a group times the pitch_scale of FarQuality must be \
                             more than zero, not {pitch}"
                        );
                        group.fail(recipe, &error);
                    }
                }
            }
            // Keep a mesh with a different pitch only while a replacement is still possible.
            let failed = group.failed.as_ref() == Some(&group.recipe);
            let old = group.ready.take();
            group.ready = old.filter(|ready| {
                let recipe = &group.recipe;
                recipe.keeps(&ready.recipe) || (!failed && recipe.shows(&ready.recipe))
            });
            if let Some(ready) = &mut group.ready {
                ready.eased = (ready.eased + EASE).min(ALL);
            }
        }
    }

    /// Advance the active bake by one step and start a meshlet worker once colours are ready.
    fn advance(&mut self, (device, queue): (&w::Device, &w::Queue)) {
        let (Some(baking), Some(tools)) = (self.baking.take(), &self.tools) else {
            return;
        };
        let Some(group) = self.groups.get_mut(&baking.group) else {
            return;
        };
        if group.has_outgrown(&baking.recipe) {
            return;
        }
        let next = match baking.step {
            Step::Painting(job) => guarded(device, || tools.paint((device, queue), job)),
            Step::Checking(job, numbered, mut report) => match report.take::<u32>() {
                Ok(None) => Ok(Step::Checking(job, numbered, report)),
                Ok(Some(report)) => {
                    let mesh = guarded(device, || {
                        let counts = check(&report)?;
                        let mesh = tools.color((device, queue), &job, &numbered, counts)?;
                        Ok((mesh, counts))
                    });
                    // Check all errors before spawning so an early return cannot lose the handle.
                    let build =
                        mesh.and_then(|(mesh, counts)| tools.build((device, queue), mesh, counts));
                    match build {
                        Ok((thread, bytes, workspace)) => {
                            self.building.push(Building {
                                version: tools.version,
                                group: baking.group,
                                recipe: baking.recipe,
                                place: baking.place,
                                origin: baking.origin,
                                thread,
                                bytes,
                                workspace,
                            });
                            return;
                        }
                        Err(error) => Err(error),
                    }
                }
                Err(error) => Err(error),
            },
        };
        match next {
            Ok(step) => self.baking = Some(Baking { step, ..baking }),
            Err(error) => {
                group.fail(baking.recipe, &error);
                self.trim();
            }
        }
    }

    /// Collect completed builds and add meshes that still match their groups to the atlas.
    fn collect(&mut self, (device, queue): (&w::Device, &w::Queue), pipelines: &Pipelines) {
        let finished = |b: &mut Building| b.thread.is_finished();
        let finished: Vec<_> = self.building.extract_if(.., finished).collect();
        for build in finished {
            let mesh = build.thread.join();
            // Treat a worker panic as a GPU failure. Some wgpu calls panic on memory exhaustion.
            let mesh =
                mesh.unwrap_or_else(|_| Err(GpuError("a thread stopped early".into()).into()));
            if let (Err(_), Some(tools)) = (&mesh, &mut self.tools)
                && tools.version == build.version
            {
                // Replace the failed runtime so a retry can compile its shaders again.
                tools.runtime = Runtime::new(device);
                tools.version += 1;
            }
            let Some(group) = self.groups.get_mut(&build.group) else {
                continue;
            };
            if group.has_outgrown(&build.recipe) {
                continue;
            }
            let mesh = match mesh {
                Ok(mesh) => mesh,
                Err(error) => {
                    group.fail(build.recipe, &error);
                    self.trim();
                    continue;
                }
            };
            // Preserve the visible share when replacing a mesh midway through a switch.
            let eased = group.ready.as_ref().map_or(0, |ready| ready.eased);
            let mut add = || self.atlas.add((device, queue), pipelines, &mesh);
            let mut added = guarded(device, &mut add);
            if added.is_err() && group.ready.take().is_some() {
                // Retry after freeing the old mesh in case only one fits.
                added = guarded(device, add);
            }
            match added {
                Ok(mesh) => {
                    let sphere = mesh.limits.sphere;
                    let section = Section {
                        mesh: 0,
                        part: 0,
                        fade_out: 0.,
                        chunks: chunks(&[Mat4::IDENTITY], 0, sphere),
                    };
                    (group.pause, group.again, group.crowded) = (0, false, None);
                    static NEXT: AtomicU64 = AtomicU64::new(0);
                    group.ready = Some(Ready {
                        number: NEXT.fetch_add(1, atomic::Ordering::Relaxed),
                        row: 0,
                        section,
                        mesh,
                        origin: build.origin,
                        recipe: build.recipe,
                        place: build.place,
                        eased,
                    });
                }
                Err(error) => {
                    group.wait_for_space(self.atlas.meshlets(), &error);
                    self.trim();
                }
            }
        }
    }

    /// Release unused bake buffers after every error because an allocation may have failed.
    /// Keep buffers still needed by the active painting job.
    fn trim(&mut self) {
        if let Some(tools) = &self.tools {
            tools.painter.trim();
        }
        if self.baking.is_none() {
            self.scratch = 0;
        }
    }

    /// Start the highest-priority bake that fits the available memory and worker limits.
    fn start(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Arc<Pipelines>,
        most_bytes: u64,
    ) {
        let threads = self.building.len();
        if self.baking.is_some() || threads >= MOST_THREADS || self.workspace() >= WORKSPACE_BYTES {
            return;
        }
        // One atlas buffer can fill before the byte budget runs out. Free unused meshes
        // first. If a visible group is waiting for space, also free offscreen meshes.
        let crowded = self.groups.values();
        let crowded = crowded.filter(|g| g.crowded.is_some() && g.waits());
        let crowded = crowded.map(|g| g.seen).max();
        let gives_way = |g: &Group| crowded == Some(true) && !g.seen;
        if crowded.is_some() {
            for group in self.groups.values_mut() {
                if group.wanted <= 1. || gives_way(group) {
                    group.ready = None;
                }
            }
        }
        let busy = |id: &GroupId| self.building.iter().any(|b| b.group == *id);
        let waiting = self.groups.iter();
        let used = self.atlas.meshlets();
        let waiting = waiting.filter(|(id, g)| g.can_start(used) && !gives_way(g) && !busy(id));
        let mut waiting: Vec<_> = waiting.collect();
        waiting.sort_by(|(_, a), (_, b)| b.urgency(a));
        let waiting: Vec<_> = waiting.into_iter().map(|(&id, _)| id).collect();
        // Visible groups come first. Once a new mesh cannot fit, only replacements can
        // still qualify among lower-priority groups.
        let mut full = false;
        let next = waiting.into_iter().find(|&id| {
            let new = self.groups[&id].ready.is_none();
            let fits = !(new && full) && self.make_room(id, most_bytes);
            full |= new && !fits;
            fits
        });
        let Some(id) = next else {
            self.trim();
            return;
        };
        self.prepare_tools(device, pipelines);
        let group = self.groups.get_mut(&id).unwrap();
        if self.broken {
            group.failed = Some(group.recipe.clone());
        }
        let (Some(tools), Some(place)) = (&self.tools, group.place) else {
            return;
        };
        let models: Option<Vec<_>> = group.models.iter().map(Weak::upgrade).collect();
        let Some(models) = models else {
            return;
        };
        let bake = || tools.bake((device, queue), &group.recipe, &models, &place, seed(id));
        match guarded(device, bake) {
            Ok((job, origin, bytes)) => {
                self.scratch = bytes;
                self.baking = Some(Baking {
                    group: id,
                    recipe: group.recipe.clone(),
                    place,
                    origin,
                    step: Step::Painting(job.into()),
                });
            }
            Err(error) => {
                group.fail(group.recipe.clone(), &error);
                self.trim();
            }
        }
    }

    /// Start background shader compilation or check whether it has finished.
    fn prepare_tools(&mut self, device: &w::Device, pipelines: &Arc<Pipelines>) {
        if self.tools.is_some() || self.broken {
            return;
        }
        let start = || {
            let (device, pipelines) = (device.clone(), pipelines.clone());
            let thread = std::thread::Builder::new().name("LODlets far shaders".into());
            thread.spawn(move || guarded(&device, || Tools::new(&device, &pipelines)))
        };
        let tools = match self.starting.take().map_or_else(start, Ok) {
            Ok(thread) if !thread.is_finished() => {
                self.starting = Some(thread);
                return;
            }
            Ok(thread) => {
                let tools = thread.join();
                tools.unwrap_or_else(|_| Err(anyhow!("a thread stopped early")))
            }
            Err(error) => Err(error.into()),
        };
        match tools {
            Ok(tools) => self.tools = Some(tools),
            Err(error) => {
                tracing::error!("this device can't make far meshes: {error:#}");
                self.broken = true;
            }
        }
    }

    /// Free lower-priority meshes to make room for this group. Return false without
    /// dropping any if that would still leave too little space.
    fn make_room(&mut self, id: GroupId, most_bytes: u64) -> bool {
        // Exclude this group's old mesh from the replacement budget.
        let others = self.groups.iter().filter(|(other, _)| **other != id);
        let others = others.filter_map(|(&id, g)| Some((id, g, g.ready.as_ref()?)));
        let mut used: u64 = others.clone().map(|(.., r)| r.mesh.bytes).sum();
        used += self.building.iter().map(|b| b.bytes).sum::<u64>();

        // At the same or a coarser pitch, allow the largest mesh to exceed the budget
        // as in `shrink`. A finer replacement needs spare room to protect other visible meshes.
        let group = &self.groups[&id];
        let old = group.ready.as_ref();
        if old.is_some_and(|old| old.recipe.pitch <= group.recipe.pitch) {
            let largest = others.map(|(.., r)| r.mesh.bytes).max();
            return used - largest.unwrap_or(0) < most_bytes;
        }

        let next_seen = self.groups[&id].seen;
        let spare = others.filter(|(_, g, _)| g.wanted <= 1. || (next_seen && !g.seen));
        let mut spare: Vec<_> = spare.collect();
        spare.sort_by(|(_, a, _), (_, b, _)| a.urgency(b));
        let mut dropped = vec![];
        for (id, _, ready) in spare {
            if used < most_bytes {
                break;
            }
            used -= ready.mesh.bytes;
            dropped.push(id);
        }
        if used >= most_bytes {
            return false;
        }
        for id in dropped {
            self.groups.get_mut(&id).unwrap().ready = None;
        }
        true
    }

    /// Drop the least urgent meshes until all but the largest fit under the byte budget.
    fn shrink(&mut self, most_bytes: u64) {
        loop {
            let ready = self.groups.iter();
            let ready = ready.filter_map(|(&id, g)| Some((id, g, g.ready.as_ref()?)));
            let sizes = ready.clone().map(|(.., r)| r.mesh.bytes);
            let rest = sizes.clone().sum::<u64>() - sizes.max().unwrap_or(0);
            let least = ready.min_by(|(_, a, _), (_, b, _)| a.urgency(b));
            let Some((least, ..)) = least.filter(|_| rest >= most_bytes) else {
                return;
            };
            self.groups.get_mut(&least).unwrap().ready = None;
        }
    }

    /// Estimated temporary bytes across active meshlet workers.
    fn workspace(&self) -> u64 {
        self.building.iter().map(|b| b.workspace).sum()
    }

    fn totals(&self) -> FarTotals {
        let all = self.groups.values();
        let building = self.building.iter().map(|b| b.bytes);
        let failed = |g: &&Group| g.failed.as_ref() == Some(&g.recipe);
        FarTotals {
            ready: all.clone().filter(|g| g.ready.is_some()).count(),
            waiting: all.clone().filter(|g| g.waits()).count(),
            failed: all.filter(failed).count(),
            bytes: self.scratch + building.sum::<u64>() + self.workspace() + self.atlas.bytes(),
        }
    }

    /// Finds the members of all far meshes that are ready. Pass the model of each look.
    pub(super) fn cover(&mut self, scene: (&Scene, &Tiles), models: Vec<Option<u64>>) {
        let ready = self.groups.iter().filter_map(|(&id, group)| {
            let ready = group.ready.as_ref()?;
            let members = ready.recipe.members.iter().map(|member| member.key);
            Some((id, ready.number, members))
        });
        self.covers.update(scene, models, ready);
    }

    /// See [`Covers::splits`]. Call [`Self::cover`] first.
    pub(super) fn splits(&self, tile: u32) -> bool {
        self.covers.splits(tile)
    }

    /// Checks whether a mesh for distant objects includes any part of this tile.
    /// Call [`Self::cover`] first.
    pub(super) fn touches(&self, tile: u32) -> bool {
        self.covers.touches(tile)
    }

    /// Choose far meshes for one camera, after calling [`Self::cover`]. Pass objects and then
    /// crowds in the same order as `shares`, with the key or tile, drawing mode and model of
    /// each. Use a `None` key for entries visible only in shadow maps. For missing members and
    /// tiles, `away` reports whether all parts covered by far meshes use only voxels. It returns
    /// tile members for individual checks when needed.
    pub(super) fn choose(
        &mut self,
        (camera, eye, quality): (&View, &Eye, &ViewQuality),
        objects: &[(Option<Subject>, HandoffMode, &Arc<DrawModel>)],
        shares: &Shares,
        away: impl Fn(Subject) -> Away,
    ) -> Choice {
        let mut choice = Choice {
            tags: vec![NONE; objects.len()],
            shared: None,
            meshes: vec![],
        };
        if self.groups.is_empty() {
            return choice;
        }
        let numbers = objects.iter().enumerate();
        let numbers = numbers.filter_map(|(i, own)| Some((own.0?, i)));
        let numbers: HashMap<Subject, usize> = numbers.collect();
        // Lists the objects and crowds in `subjects`, or returns false if any isn't all voxels.
        let voxels = |subjects: &mut dyn Iterator<Item = Subject>, found: &mut Vec<usize>| {
            let mut left: Vec<Subject> = vec![];
            while let Some(subject) = left.pop().or_else(|| subjects.next()) {
                if let Some(&i) = numbers.get(&subject) {
                    let (_, mode, model) = objects[i];
                    if !model.far_parts(mode).all(|p| shares.of(i)[p.number] == ALL) {
                        return false;
                    }
                    found.push(i);
                    continue;
                }
                match away(subject) {
                    Away::Voxels => {}
                    Away::Other => return false,
                    Away::Members(keys) => left.extend(keys.into_iter().map(Subject::Object)),
                }
            }
            true
        };
        let lens = Lens::new(camera);
        for (&id, group) in &mut self.groups {
            let (Some(settings), Some(place)) = (group.settings, &group.place) else {
                continue;
            };
            // Use the requested pitch even for the previous mesh so replacing it does
            // not abruptly change how many pixels the mesh draws.
            let switch = settings.switch_scale * quality.far_switch;
            let pitch = group.recipe.pitch;
            let sizes = |place: &Place| {
                let now = pitch * eye.pixels_per_unit(place.low, place.high);
                let voxels = place.pixels_per_unit * eye.voxel_switch();
                (now, halfway(switch, pitch, voxels))
            };
            let (size, half) = sizes(place);
            let wanted = EARLY * (1. + 0.5 * WIDTH) * half / size;
            group.wanted = group.wanted.max(wanted);
            let sees = |place: &Place| {
                let center = 0.5 * (place.low + place.high);
                let radius = 0.5001 * place.low.distance(place.high);
                lens.sees_inside(camera.view_from_world, center, radius)
            };
            group.seen |= wanted > 1. && sees(place);

            let Some(ready) = &group.ready else {
                continue;
            };
            let place = &ready.place;
            let (size, half) = sizes(place);
            let share = share(size, half).min(ready.eased);
            if share == 0 {
                continue;
            }
            // Every sample must have one owner. Wait until all included parts are fully voxels.
            let Some(cover) = self.covers.of(id) else {
                continue;
            };
            let tiles = cover.tiles.iter().map(|&tile| Subject::Tile(tile));
            let others = cover.others.iter().map(|&key| Subject::Object(key));
            let mut members = vec![];
            if !voxels(&mut tiles.chain(others), &mut members) {
                continue;
            }
            let tag = rules::far_tag(seed(id), share as u16);
            for i in members {
                choice.tags[i] = tag;
            }
            if !sees(place) {
                continue;
            }
            // Fade only the mesh's own samples, preserving those assigned to members.
            let world = ready.world();
            let mut left_out = tag >> 16;
            let error = (settings.error_scale * quality.triangle_error).max(0.);
            if error > 0. {
                let gauge = Gauge::new(camera, &lens, world.as_dmat4(), quality.fade_out);
                let limits = &ready.mesh.limits;
                let center = limits.sphere.truncate();
                let faded = gauge.faded(center, limits.width, settings.fade_scale);
                left_out += (ALL - left_out) * faded / ALL;
            }
            if left_out == ALL {
                continue;
            }
            choice.meshes.push(Drawn {
                row: ready.row,
                limits: ready.mesh.limits.clone(),
                section: ready.section.clone(),
                first_group: ready.mesh.first_group,
                first_vertex: ready.mesh.first_vertex,
                world,
                error,
                left_out,
                seed: rules::far_seed(seed(id), tag),
            });
        }
        if !choice.meshes.is_empty() {
            choice.shared = self.atlas.meshes().cloned();
        }
        choice
    }
}

/// Something that a far mesh can stand for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Subject {
    Object(Key),
    /// The number of a tile whose objects are handled as one.
    Tile(u32),
}

/// How something is drawn that isn't in a camera's list.
pub(super) enum Away {
    /// All parts that can be in far meshes are drawn entirely as voxels.
    Voxels,
    /// Some of those parts aren't, or it's gone.
    Other,
    /// Ask about each of these.
    Members(Vec<Key>),
}

/// Far meshes and pixel assignments for one camera.
pub struct Choice {
    /// One tag per object and crowd describing the samples it keeps, or [`NONE`] if it shares none.
    pub tags: Vec<u32>,
    /// Buffers that contain all of the selected meshes, or `None` if none will be drawn.
    pub shared: Option<Arc<Meshes>>,
    pub meshes: Vec<Drawn>,
}

/// A far mesh for a camera to draw.
pub struct Drawn {
    row: u32,
    limits: Arc<MeshletLimits>,
    section: Section,
    first_group: u32,
    first_vertex: u32,
    world: Mat4,
    /// Maximum simplification error in screen pixels.
    error: f32,
    /// Fraction of samples skipped for individual models or fading, scaled from zero to `ALL`.
    pub left_out: u32,
    seed: u32,
}

impl Drawn {
    /// Prepare this mesh for meshlet selection. Pass where [`Groups::rows`] start,
    /// the index of [`Choice::shared`] in this frame, a slice containing [`Self::left_out`] and
    /// its starting index in the GPU share buffer.
    pub fn object<'a>(
        &'a self,
        first_row: u32,
        model: usize,
        (shares, first_share): (&'a [u32], u32),
    ) -> Object<'a> {
        let chunk = &self.section.chunks[0];
        Object {
            many: None,
            row: first_row + self.row,
            model,
            sections: from_ref(&self.section),
            limits: from_ref(&self.limits),
            center: chunk.center,
            radius: chunk.radius,
            world: self.world.as_dmat4(),
            previous: self.world.as_dmat4(),
            shadows: false,
            seen: Seen::ALL,
            error: self.error,
            shares,
            first_share,
            fades: &[Fade::None],
            gauge: Gauge::default(),
            movement: Default::default(),
            seed: self.seed,
            first_group: self.first_group,
            first_vertex: self.first_vertex,
        }
    }
}

/// Derive a stable sampling pattern from the group's number.
fn seed(group: GroupId) -> u32 {
    rules::seed(group.0)
}

/// Read corner and vertex counts from a GPU report of at least nine words. Reject missing
/// voxels, too many faces or a grid too sparse to form a mesh.
fn check(report: &[u32]) -> Result<(u32, u32)> {
    let (drawn, faces, errors) = (report[1], report[5], report[6]);
    ensure!(
        errors & 1 == 0,
        "a group needs {faces} faces, which is too many. Use a larger pitch or smaller groups"
    );
    ensure!(errors == 0, "some of its voxels are missing");
    ensure!(
        drawn == 1 && faces > 0,
        "a group's voxels are too sparse for its pitch"
    );
    Ok((report[0], report[8]))
}

/// Return the first cell index and grid dimensions for a box with at least one spare cell
/// on every side. Use a common origin so meshes with the same pitch align. Reject grids
/// that are too large or too far from the origin for the chosen pitch.
fn grid(pitch: f32, low: Vec3, high: Vec3) -> Result<(Vec3, UVec3)> {
    let start = (low / pitch).floor() - 1.;
    let end = (high / pitch).ceil() + 1.;
    // Keep adjacent cell indices distinguishable at floating-point precision.
    ensure!(
        start.abs().max(end.abs()).max_element() < (1 << 23) as f32,
        "a group is too far from the world's origin for its pitch"
    );
    let size = end - start;
    ensure!(
        size.max_element() <= 512. && size.element_product() <= MOST_CELLS,
        "a group is {} x {} x {} cells large, which is too much. Use a larger pitch or smaller \
         groups",
        size.x,
        size.z,
        size.y
    );
    Ok((start, size.as_uvec3().map(|n| n.next_multiple_of(4))))
}

impl Tools {
    /// Compile the drawing shaders during setup so errors surface before baking starts.
    fn new(device: &w::Device, pipelines: &Pipelines) -> Result<Self> {
        let meshlets = &pipelines.meshlets;
        meshlets.warm(device, &pipelines.far, Kind::TESTED);
        let target = Target {
            color: w::TextureFormat::Rgba8Unorm,
            depth: pipelines.meshlets.formats.depth,
            reverse_z: true,
            samples: 1,
        };
        // Only the baker's built-in renderer uses this view.
        let view = BakeView {
            clip_from_world: Mat4::IDENTITY,
            viewport: Vec4::ONE,
            toward_sun: Vec3::Y,
            ambient: 0.,
            phase: 0,
            pixel_shift: 0,
        };
        Ok(Self {
            renderer: Renderer::new(device, target, false, view)?,
            painter: Painter::new(device, false).serial(),
            colorer: Colorer::new(device),
            runtime: Runtime::new(device),
            version: 0,
        })
    }

    /// Submit the group's shape before painting. Return the painting job, its world origin
    /// and the estimated GPU memory in bytes.
    fn bake(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        recipe: &Recipe,
        models: &[Arc<DrawModel>],
        place: &Place,
        seed: u32,
    ) -> Result<(Painting, Vec3, u64)> {
        // Align the baker's third axis with world up.
        let pitch = recipe.pitch;
        let axes = Mat3::from_cols(Vec3::X, Vec3::NEG_Z, Vec3::Y);
        let flip = |p: Vec3| Vec3::new(p.x, -p.z, p.y);
        let (a, b) = (flip(place.low), flip(place.high));
        let (start, cells) = grid(pitch, a.min(b), a.max(b))?;

        let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("LODlets far mesh"),
        });
        let input = Input::new(device, &mut encoder, recipe, models)?;
        let origin = axes * (start * pitch);
        let tile = Tile {
            world_from_tile: Mat4::from_mat3_translation(axes, origin),
            extent: cells.as_vec3() * pitch,
            cells,
            first: 0,
            count: input.count,
            seed,
            fade: 0,
        };
        // Each column lists the copies crossing it. An overflowing list forces the shader
        // to check every copy, which is expensive in dense groups.
        let columns = cells.x * cells.y + cells.y * cells.z + cells.z * cells.x;
        let room = (LIST_BYTES / 4 / u64::from(columns)) as u32;
        let quality = Quality {
            chart_side: SIDE,
            bin_capacity: input.count.clamp(64, 4096).min(room.max(65) - 1),
            quad_budget: cells.element_product().saturating_mul(3).min(65535),
            threshold: 0.012,
            pixels_per_unit: 0.6,
            max_patch_error: 0.04,
        };
        let settings = Settings {
            spacing: 0.25 * pitch,
            most_scratch: SCRATCH_BYTES - input.bytes,
            ..Default::default()
        };
        let job = self.painter.unpainted(
            device,
            &self.renderer,
            &mut encoder,
            tile,
            quality,
            input.resident(),
            Source::Queue,
            settings,
        );
        let job = job.context("use a larger pitch or smaller groups")?;
        submit(queue, encoder)?;
        let bytes = input.bytes + job.scratch + job.mesh().bytes.display;
        Ok((job, origin, bytes))
    }

    /// Paint one more view. After the last view, request vertex counts from the GPU.
    fn paint(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        mut job: Box<Painting>,
    ) -> Result<Step> {
        let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("LODlets far mesh"),
        });
        job.advance(&mut encoder)?;
        if job.completed_views() < SIDES {
            submit(queue, encoder)?;
            return Ok(Step::Painting(job));
        }
        let numbered = self.colorer.number(device, &mut encoder, &job)?;
        let report = Readback::record(device, &mut encoder, &numbered.report);
        submit(queue, encoder)?;
        Ok(Step::Checking(job, numbered, report))
    }

    /// Apply colours to vertices using the corner and vertex counts from [`check`].
    fn color(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        job: &Painting,
        numbered: &Numbered,
        counts: (u32, u32),
    ) -> Result<ColoredMesh> {
        let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("LODlets far mesh"),
        });
        let mesh = self
            .colorer
            .build(device, &mut encoder, job, numbered, counts)?;
        submit(queue, encoder)?;
        Ok(mesh)
    }

    /// Start a meshlet worker with the counts from [`check`]. Return its handle, the input
    /// buffer size and the estimated temporary storage, both in bytes.
    fn build(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        mesh: ColoredMesh,
        counts: (u32, u32),
    ) -> Result<(JoinHandle<Result<Mesh>>, u64, u64)> {
        let (device, queue) = (device.clone(), queue.clone());
        let runtime = self.runtime.clone();
        let buffers = [&mesh.positions, &mesh.values, &mesh.packed, &mesh.indices];
        let bytes = buffers.map(w::Buffer::size).iter().sum();
        // Budget 109 words per meshlet vertex and 10 per corner. Allow twice the input
        // vertex count because neighbouring meshlets duplicate vertices along shared edges.
        let workspace = 4 * (2 * 109 * u64::from(counts.1) + 10 * u64::from(counts.0));
        let build = move || guarded(&device, || simplify(&queue, &runtime, mesh, counts.0 / 3));
        let thread = std::thread::Builder::new().name("LODlets far mesh".into());
        Ok((thread.spawn(build)?, bytes, workspace))
    }
}

/// Build meshlets and simpler versions for distant views. Run on a worker because this
/// waits repeatedly for the GPU.
fn simplify(
    queue: &w::Queue,
    runtime: &Runtime,
    mesh: ColoredMesh,
    triangles: u32,
) -> Result<Mesh> {
    let options = MeshletLodOptions {
        meshlets: MeshletOptions {
            max_vertices: TRIANGLES,
            max_triangles: TRIANGLES,
            ..Default::default()
        },
        ..Default::default()
    };
    let input = MeshletLodInput {
        mesh: MeshletInput {
            positions: &mesh.positions,
            indices: &mesh.indices,
        },
        attributes: Some(VertexAttributes {
            values: &mesh.values,
            weights: &WEIGHTS,
        }),
        locks: None,
    };
    let meshlets = runtime.build_meshlet_lod(queue, input, triangles, options)?;
    Ok(Mesh {
        tables: MeshletTables::new(&meshlets.hierarchy, KEEP_AREA)?,
        meshlets,
        vertices: mesh.packed,
    })
}

fn submit(queue: &w::Queue, encoder: w::CommandEncoder) -> Result<()> {
    let sent = queue.submit([encoder.finish()]);
    sent.context("the GPU rejected the commands")?;
    Ok(())
}

/// Coarsest voxel levels and placements for one far mesh bake.
struct Input {
    /// Number of part placements, including repeated copies.
    count: u32,
    /// Combined buffer size in bytes, limited to [`SCRATCH_BYTES`].
    bytes: u64,
    instances: w::Buffer,
    blocks: w::Buffer,
    levels: w::Buffer,
}

impl Input {
    /// Pass models in recipe order. Record one copy of each included part's coarsest level.
    fn new(
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        recipe: &Recipe,
        models: &[Arc<DrawModel>],
    ) -> Result<Self> {
        // List each part of each model once, and where its voxels go.
        let mut fields = HashMap::new();
        let mut copies: Vec<(&w::Buffer, Range<u64>)> = vec![];
        let mut tables: Vec<[u32; 2]> = vec![];
        let mut words = 0u64;
        let (mut rows, mut uses) = (vec![], vec![]);
        for (member, model) in recipe.members.iter().zip(models) {
            for part in model.far_parts(member.mode) {
                let coarsest = part.coarsest;
                let grid = coarsest.grid;
                let table = match fields.entry((model.id, part.number)) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let start = u32::try_from(words).context("a group has too many voxels")?;
                        copies.push((&coarsest.buffer, words..words + u64::from(coarsest.words)));
                        words += u64::from(coarsest.words);
                        // The box around the voxels follows where they start. Its place still
                        // has to move along by the number of rows.
                        let at = tables.len();
                        tables.push([start, 0]);
                        let (low, high) = coarsest.bounds;
                        tables.extend(bounds::record_box(grid, low, high));
                        *entry.insert(at)
                    }
                };
                let mut row = [0u32; 64];
                let inverse = member.world.inverse();
                row[..16].copy_from_slice(&member.world.to_cols_array().map(f32::to_bits));
                row[16..32].copy_from_slice(&inverse.to_cols_array().map(f32::to_bits));
                row[52..55].copy_from_slice(&grid.lower.to_array().map(f32::to_bits));
                row[55] = grid.edge.to_bits();
                row[56..59].copy_from_slice(&grid.dims.to_array());
                row[59] = coarsest.fit as u32;
                row[60] = part_seed(member.seed, part.number);
                rows.push(row);
                uses.push(table);
            }
        }

        // Each copy of a part points to its field, and that to the box behind it.
        let count = rows.len();
        let starts = uses.iter().map(|&at| [(count + at) as u32, 1]);
        let mut levels: Vec<[u32; 2]> = starts.collect();
        for at in fields.into_values() {
            tables[at][1] = bounds::with_record(0, count + at + 1);
        }
        levels.extend(tables);

        let sizes = [
            4 * words,
            size_of_val(&*rows) as u64,
            size_of_val(&*levels) as u64,
        ];
        for bytes in sizes {
            let fits = gpu::check(device, bytes);
            fits.context("use smaller groups")?;
        }
        let bytes = sizes.iter().sum();
        ensure!(
            bytes <= SCRATCH_BYTES,
            "a group has {} MiB of voxels, which is too much. Use smaller groups",
            bytes >> 20
        );
        let upload = |label, contents: &[u8]| filled(device, label, contents, U::STORAGE);
        let blocks = device.create_buffer(&w::BufferDescriptor {
            label: Some("LODlets far voxels"),
            size: sizes[0],
            usage: U::STORAGE | U::COPY_DST,
            mapped_at_creation: false,
        });
        for (buffer, to) in copies {
            let size = 4 * (to.end - to.start);
            encoder.copy_buffer_to_buffer(buffer, 0, &blocks, 4 * to.start, size);
        }
        Ok(Self {
            count: u32::try_from(count)?,
            bytes,
            instances: upload("LODlets far copies", bytemuck::cast_slice(&rows)),
            blocks,
            levels: upload("LODlets far fields", bytemuck::cast_slice(&levels)),
        })
    }

    fn resident(&self) -> Resident<'_> {
        Resident {
            instances: &self.instances,
            blocks: &self.blocks,
            levels: &self.levels,
        }
    }
}

/// The sampling seed for each part must match `scene.wesl`.
fn part_seed(seed: u32, part: usize) -> u32 {
    seed ^ (part as u32).wrapping_mul(0x9e37_79b9)
}

#[cfg(test)]
mod tests {
    use super::{super::ids::ObjectId, *};

    fn member(object: u32, x: f32) -> Member {
        Member {
            key: (ObjectId(object.into()), 7),
            world: Mat4::from_translation(Vec3::new(x, 0., 0.)),
            seed: object,
            mode: HandoffMode::Auto,
        }
    }

    #[test]
    fn a_mesh_stays_while_all_that_it_shows_is_there() {
        let recipe = |pitch, members: &[(u32, f32)]| Recipe {
            pitch,
            members: members.iter().map(|&(e, x)| member(e, x)).collect(),
        };
        let mesh = recipe(2., &[(2, 0.), (4, 1.)]);
        for (pitch, members, shown, kept) in [
            (2., &[(2, 0.), (4, 1.)][..], true, true),
            // Insert new members before, between and after the original members.
            (
                2.,
                &[(1, 0.), (2, 0.), (3, 0.), (4, 1.), (5, 0.)],
                true,
                true,
            ),
            (2., &[(2, 0.)], false, false),
            (2., &[(2, 0.), (4, 1.5)], false, false),
            (2., &[(2, 0.), (5, 1.)], false, false),
            // A pitch change invalidates pending work but allows a finished mesh to stay.
            (1., &[(2, 0.), (4, 1.)], true, false),
            (1., &[(2, 0.)], false, false),
        ] {
            let new = recipe(pitch, members);
            let own = (new.shows(&mesh), new.keeps(&mesh));
            assert_eq!(own, (shown, kept), "{pitch}, {members:?}");
        }
    }

    /// Count stable frames before a group can start with `used` meshlets already in the atlas.
    fn frames(group: &mut Group, used: u32) -> Option<u32> {
        (0..100_000).find(|_| {
            group.calm += 1;
            group.can_start(used)
        })
    }

    fn needed() -> Group {
        Group {
            wanted: 2.,
            place: Some(Place {
                low: Vec3::ZERO,
                high: Vec3::ONE,
                pixels_per_unit: 1.,
            }),
            ..Group::default()
        }
    }

    #[test]
    fn a_mesh_without_space_is_made_again_later_or_once_there_is_some() {
        let mut group = needed();
        assert_eq!(frames(&mut group, 0), Some(0));

        // Repeated failures increase the delay even when the atlas is empty.
        let full = anyhow!("full");
        let mut waits = vec![];
        for _ in 0..8 {
            group.wait_for_space(0, &full);
            waits.push(frames(&mut group, 0).unwrap());
        }
        let longer = [512, 1024, 2048, 4096, 8192, 16384, 16384, 16384];
        assert_eq!(waits, longer);

        group.wait_for_space(100, &full);
        assert_eq!(frames(&mut group, 99), Some(0));
        group.wait_for_space(100, &full);
        assert_eq!(frames(&mut group, 100), Some(16384));
    }

    #[test]
    fn only_errors_from_the_gpu_are_worth_another_try() {
        let recipe = Recipe::default();
        let lost = anyhow::Error::from(GpuError("no memory".into()));
        let mut group = needed();
        group.fail(recipe.clone(), &lost);
        assert_eq!(frames(&mut group, 0), Some(512));
        group.fail(recipe.clone(), &lost);
        assert_eq!(frames(&mut group, 0), None);

        // Reaching the atlas resets the GPU retry. Freeing space cannot shorten the delay
        // after a subsequent GPU error.
        let mut group = needed();
        group.fail(recipe.clone(), &lost);
        group.wait_for_space(100, &anyhow!("full"));
        group.fail(recipe.clone(), &lost);
        assert_eq!(frames(&mut group, 0), Some(512));

        // A failure on an older recipe leaves the current recipe's retry available.
        let mut group = needed();
        let older = Recipe {
            pitch: 1.,
            ..Recipe::default()
        };
        group.fail(older, &lost);
        group.fail(recipe.clone(), &lost);
        assert_eq!(frames(&mut group, 0), Some(512));

        let mut group = needed();
        group.fail(recipe, &anyhow!("too many cells"));
        assert_eq!(frames(&mut group, 0), None);
    }

    #[test]
    fn a_mesh_waits_until_its_members_are_all_voxels() {
        assert_eq!(halfway(1.75, 2., f32::INFINITY), 1.75);
        assert_eq!(halfway(1.75, 2., 100.), 1.75);

        // At 0.5 pixels per unit, each two-unit cell spans one pixel as the last part switches.
        let late = halfway(1.75, 2., 0.5);
        assert_eq!(share(1.001, late), 0);
        assert!(share(0.97, late) > 0);
        assert_eq!(share(late, late), 32768);
        assert_eq!(share(0.6 * late, late), ALL);
    }

    #[test]
    fn a_grid_leaves_a_cell_free_on_every_side() {
        let (start, cells) = grid(0.5, Vec3::new(-1., 0.1, 2.), Vec3::new(1., 0.6, 2.)).unwrap();
        assert_eq!(start, Vec3::new(-3., -1., 3.));
        assert_eq!(cells, UVec3::new(8, 4, 4));

        // At this distance, adjacent cell coordinates can round to the same float.
        let far = Vec3::splat(1e6);
        assert!(grid(0.01, far - 0.02, far + 0.02).is_err());
        assert!(grid(0.01, Vec3::ZERO, Vec3::new(1., 1., 5.2)).is_err());
        assert!(grid(0.01, Vec3::ZERO, Vec3::splat(2.)).is_err());
    }

    #[test]
    fn a_turned_box_stays_inside_the_new_one() {
        let world = Mat4::from_rotation_y(0.6) * Mat4::from_scale(Vec3::new(2., -1., 0.5));
        let (low, high) = enclose(world, (Vec3::ZERO, Vec3::ONE));
        let corners = (0..8).map(|i| {
            let corner = Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32);
            world.transform_point3(corner)
        });
        let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (a, b) = corners.fold(start, |(a, b), p| (a.min(p), b.max(p)));
        assert!(low.abs_diff_eq(a, 1e-5) && high.abs_diff_eq(b, 1e-5));
    }
}

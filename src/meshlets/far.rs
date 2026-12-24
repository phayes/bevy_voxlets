//! Draws the voxels of many models as one mesh when they are far away.
use super::{
    Shared, ViewQuality,
    atlas::{Atlas, Mesh, Stored, TRIANGLES},
    model::DrawModel,
    plan::{ALL, Fade, Gauge, Lens, Object, Section, View, chunks, stretch},
    voxels::{Eye, Key, NONE, Shares, WIDTH},
};
use crate::{ProxyHandoff, VoxletHandoffMode};
use anyhow::{Context, Result, anyhow, ensure};
use bevy::{
    core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT,
    math::{Mat3, Mat3A, Mat4, UVec3, Vec3, Vec4},
    prelude::{Component, Entity},
    tasks::{AsyncComputeTaskPool, Task, block_on, futures_lite::future},
};
use pecania::workgroup::{
    MeshletLodOptions, MeshletOptions,
    gpu::{MeshletInput, MeshletLodInput, Runtime, VertexAttributes},
};
use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet, hash_map::Entry},
    ops::Range,
    slice::from_ref,
    sync::{Arc, Weak},
    thread::JoinHandle,
};
use voxlets_bake::Readback;
use voxlets_far::{
    ColoredMesh, Colorer, Numbered, Quality, Renderer, Resident, Target, Tile, VALUES,
    View as BakeView, bounds, filled,
    paint::{Painter, Painting, Settings, Source},
};
use voxlets_model::{MeshletLimits, MeshletTables};
use wgpu::{self as w, BufferUsages as U};

/// Texels along each side of a face.
const SIDE: u32 = 2;
/// The share of its surface that a simpler mesh has to keep. Without this, small trees would
/// shrink and then vanish long before the mesh fades out.
const KEEP_AREA: f32 = 0.95;
/// How much a change of one in each of a vertex's values matters when making the mesh
/// simpler, compared with moving the surface by its own size: colours, then coverage, then
/// normals.
const WEIGHTS: [f32; VALUES] = {
    let (color, covered, facing) = (0.5, 0.5, 0.25);
    [
        color, color, color, covered, covered, covered, covered, covered, covered, facing, facing,
        facing, facing, facing, facing,
    ]
};
/// Sides that a mesh is painted from: three along the axes and four along the diagonals.
const SIDES: usize = 7;
/// The most cells in a mesh.
const MOST_CELLS: f32 = (1 << 22) as f32;
/// How many frames a group that keeps changing has to stay the same at most.
const MOST_PAUSE: u32 = 512;
/// The most memory for making one mesh, not counting lists of copies and the result.
const SCRATCH_BYTES: u64 = 512 << 20;
/// The most memory for those lists.
const LIST_BYTES: u64 = 64 << 20;
/// How many meshes other threads can work on at once. Each waits for the GPU more than a
/// hundred times, usually for a whole frame, so more of them finish much sooner together.
const MOST_THREADS: usize = 16;
/// Once they need this much temporary memory together, no other one starts.
const WORKSPACE_BYTES: u64 = 256 << 20;
/// How much a new mesh's share can grow in each frame.
const EASE: u32 = 8192;
/// How much larger than when it starts to show a mesh is made, so that it is ready in time.
const EARLY: f32 = 1.3;

/// Put this on an entity to draw the voxels of nearby [`VoxletModel`](super::VoxletModel)s as
/// one mesh when they are far away. That is much faster for many small objects, such as the
/// trees in one part of a forest. Give each model a [`VoxletFarMember`] that names this entity.
///
/// The mesh is made in the background, on the GPU, once a camera is almost far enough away to
/// use it. It then takes over smoothly from the voxels, and becomes simpler with distance. Parts
/// that are drawn only as triangles stay as they are. Shadows always come from the models.
///
/// Group things that stay where they are. If a member moves, changes or goes away, the group
/// goes back to drawing its members until a new mesh is ready. It keeps the old mesh while a
/// new member is added, or while the size of its cells changes.
///
/// Meshes that no camera needs stay in memory until
/// [`VoxletModelSettings::far_bytes`](super::VoxletModelSettings::far_bytes) runs short. On
/// Windows, Direct3D 12 needs the DXC shader compiler to make them. Without it, the log says
/// so and the models keep drawing themselves.
///
/// The box around a group should be small compared with the distance at which it takes over.
/// The whole group changes at once, when the nearest corner of that box is far enough away.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct VoxletFarGroup {
    /// The width of the mesh's cells, in world units. Smaller cells keep more detail and take
    /// over sooner, but the mesh needs more memory and takes longer to draw. About a tenth of
    /// an object's height is a good start. [`FarQuality::pitch_scale`](super::FarQuality)
    /// multiplies this.
    pub pitch: f32,
    /// Multiplies [`ViewQuality::far_switch`] for this group. Defaults to 1, and larger values
    /// take over sooner. If the models still draw triangles in place of voxels then, the mesh
    /// waits until they don't.
    pub switch_scale: f32,
    /// Multiplies [`ViewQuality::triangle_error`] for this group. Defaults to 0.5, which keeps
    /// the shape of a crown better than 1. Larger values draw fewer triangles, and zero keeps
    /// every detail.
    pub error_scale: f32,
    /// Multiplies [`ViewQuality::fade_out`] for this group. Defaults to 1. Zero keeps the mesh
    /// at any distance, and so does an `error_scale` of zero.
    pub fade_scale: f32,
}

impl VoxletFarGroup {
    /// Makes a group whose mesh has cells of this width in world units.
    pub fn new(pitch: f32) -> Self {
        Self {
            pitch,
            switch_scale: 1.,
            error_scale: 0.5,
            fade_scale: 1.,
        }
    }
}

/// Makes a [`VoxletModel`](super::VoxletModel) part of the [`VoxletFarGroup`] on another
/// entity. Without that component there, this does nothing.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxletFarMember(pub Entity);

/// A model in a group, with everything that changes what the mesh looks like.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Member {
    pub key: Key,
    pub world: Mat4,
    pub seed: u32,
    /// Whether its parts with both are drawn only as meshlets. The mesh leaves those out.
    pub mode: VoxletHandoffMode,
}

/// Everything that a mesh is made from.
#[derive(Clone, Debug, Default, PartialEq)]
struct Recipe {
    pitch: f32,
    /// In the order of their entities.
    members: Vec<Member>,
}

impl Recipe {
    /// Returns whether everything in a mesh made from `old` is still there and looks the same.
    fn shows(&self, old: &Self) -> bool {
        let mut own = self.members.iter();
        old.members.iter().all(|m| own.any(|o| o == m))
    }

    /// Returns whether a mesh made from `old` is still worth finishing.
    fn keeps(&self, old: &Self) -> bool {
        self.pitch == old.pitch && self.shows(old)
    }
}

/// Where a group is.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    low: Vec3,
    high: Vec3,
    /// Every part is all voxels when a unit in the world covers at most this many pixels, times
    /// [`Eye::voxel_switch`].
    pixels_per_unit: f32,
}

impl Place {
    /// Returns `None` if the models have no voxels to draw.
    fn new<'a>(members: impl Iterator<Item = (&'a Member, &'a Arc<DrawModel>)>) -> Option<Self> {
        let mut place = Self {
            low: Vec3::INFINITY,
            high: Vec3::NEG_INFINITY,
            pixels_per_unit: f32::INFINITY,
        };
        for (member, model) in members {
            let most = stretch(Mat3A::from_mat4(member.world));
            for part in model.voxels.far_parts(member.mode) {
                let (low, high) = enclose(member.world, part.coarsest.bounds);
                (place.low, place.high) = (place.low.min(low), place.high.max(high));
                let own = part.pixels_per_unit / most;
                place.pixels_per_unit = place.pixels_per_unit.min(own);
            }
        }
        (place.low.x <= place.high.x).then_some(place)
    }
}

/// Returns the box around a box after moving it.
fn enclose(world: Mat4, (low, high): (Vec3, Vec3)) -> (Vec3, Vec3) {
    let m = Mat3::from_mat4(world);
    let center = world.transform_point3(0.5 * (low + high));
    let across = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs());
    let reach = across * (0.5 * (high - low));
    (center - reach, center + reach)
}

/// How large a cell is, in pixels, when the mesh is halfway through taking over. That is at
/// `switch`, or later if its parts aren't all voxels until a unit covers `pixels_per_unit`.
fn halfway(switch: f32, pitch: f32, pixels_per_unit: f32) -> f32 {
    switch.min(pixels_per_unit * pitch / (1. + 0.5 * WIDTH))
}

/// The mesh's share of the image, for a cell of this size in pixels.
fn share(size: f32, halfway: f32) -> u32 {
    let t = (0.5 + (1. - size / halfway) / WIDTH).clamp(0., 1.);
    (ALL as f32 * t * t * (3. - 2. * t)).round() as u32
}

/// A mesh that is ready to draw.
struct Ready {
    mesh: Stored,
    /// The mesh as the only section of an object.
    section: Section,
    /// Where the mesh's own origin is in the world.
    origin: Vec3,
    recipe: Recipe,
    place: Place,
    /// The most it can cover for now. This grows in the first few frames.
    eased: u32,
}

#[derive(Default)]
struct Group {
    settings: Option<VoxletFarGroup>,
    recipe: Recipe,
    /// The members' models. This doesn't keep them, so that a model that was replaced makes
    /// room for the next one at once.
    models: Vec<Weak<DrawModel>>,
    place: Option<Place>,
    /// For how many frames nothing has changed and no member has been on its way to the GPU.
    calm: u32,
    /// How many calm frames to wait for before making a mesh. This grows each time a change
    /// makes an unfinished mesh useless.
    pause: u32,
    ready: Option<Ready>,
    /// What couldn't be made. There is no point in trying the same again.
    failed: Option<Recipe>,
    /// Whether the GPU has already failed once to make this mesh.
    again: bool,
    /// How many meshlets all others had when there was no space for this mesh.
    crowded: Option<u32>,
    /// How much a camera in the last frame needed the mesh. Below one, it didn't.
    wanted: f32,
    /// Whether the group was in view of a camera in the last frame that needed the mesh.
    seen: bool,
}

impl Group {
    /// Compares how urgently two groups need a mesh.
    fn urgency(&self, other: &Self) -> Ordering {
        let wanted = self.wanted.total_cmp(&other.wanted);
        self.seen.cmp(&other.seen).then(wanted)
    }

    /// Remembers that a recipe doesn't work, and says why. After the first error from the GPU, the
    /// group tries again later instead, because memory may only have been short for a moment.
    fn fail(&mut self, recipe: Recipe, error: &anyhow::Error) {
        // An older recipe has no say in how often the current one is tried.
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

    /// Waits after there was no space for the finished mesh, while all other meshes had `used`
    /// meshlets together. The group's old mesh is already gone by then.
    fn wait_for_space(&mut self, used: u32, error: &anyhow::Error) {
        if self.crowded.is_none() {
            tracing::warn!("a far mesh has to wait: {error:#}");
        }
        // Making the mesh again costs a lot, so wait longer each time.
        let pause = (2 * self.pause).clamp(MOST_PAUSE, 32 * MOST_PAUSE);
        (self.crowded, self.calm, self.pause) = (Some(used), 0, pause);
        (self.again, self.ready) = (false, None);
    }

    /// Whether an unfinished mesh would be out of date. The group then waits longer before the
    /// next one, so that groups that change often don't keep others from getting their turn.
    fn has_outgrown(&mut self, recipe: &Recipe) -> bool {
        let old = !self.recipe.keeps(recipe);
        if old {
            self.pause = (2 * self.pause + 8).min(MOST_PAUSE);
        }
        old
    }

    /// Whether to start on its mesh now, while all other meshes have `used` meshlets. Groups that
    /// change all the time would only waste work.
    fn can_start(&self, used: u32) -> bool {
        // If others went away, there may be space for this one now.
        let freed = self.crowded.is_some_and(|crowded| used < crowded);
        let pause = if freed { 0 } else { self.pause };
        self.calm > pause && self.waits()
    }

    /// Whether a camera needs a mesh that isn't there yet.
    fn waits(&self) -> bool {
        self.wanted > 1.
            && self.place.is_some()
            && self.failed.as_ref() != Some(&self.recipe)
            && self.ready.as_ref().map(|r| &r.recipe) != Some(&self.recipe)
    }
}

/// Shaders and memory for making meshes.
struct Tools {
    renderer: Renderer,
    painter: Painter,
    colorer: Colorer,
    runtime: Runtime,
    /// Changes each time `runtime` is replaced.
    version: u32,
}

/// A mesh on its way.
struct Baking {
    group: Entity,
    recipe: Recipe,
    place: Place,
    origin: Vec3,
    step: Step,
}

/// How far a mesh has come.
enum Step {
    /// Its shape is there. Each frame adds its colours as seen from one more side.
    Painting(Box<Painting>),
    /// The GPU is counting its vertices, and will say whether everything worked.
    Checking(Box<Painting>, Numbered, Readback),
}

/// A mesh that another thread divides into meshlets. The thread can't stop halfway, so this
/// stays until it has finished, even if nothing needs the mesh any more.
struct Building {
    /// Which of the [`Tools::version`]s it uses.
    version: u32,
    group: Entity,
    recipe: Recipe,
    place: Place,
    origin: Vec3,
    thread: JoinHandle<Result<Mesh>>,
    /// Memory on the GPU, which is usually more than the finished mesh needs.
    bytes: u64,
    /// Roughly how much more it needs for a moment.
    workspace: u64,
}

impl Drop for Groups {
    /// Waits for the other threads, which must not use the GPU while the app closes.
    fn drop(&mut self) {
        for build in self.building.drain(..) {
            _ = build.thread.join();
        }
        if let Some(task) = self.starting.take() {
            _ = block_on(task);
        }
    }
}

/// Numbers for the statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Totals {
    pub ready: usize,
    pub waiting: usize,
    pub failed: usize,
    pub bytes: u64,
}

/// Every group and its mesh.
#[derive(Default)]
pub(super) struct Groups {
    groups: HashMap<Entity, Group>,
    /// Every finished mesh.
    atlas: Atlas,
    baking: Option<Baking>,
    building: Vec<Building>,
    tools: Option<Tools>,
    starting: Option<Task<Result<Tools>>>,
    /// Whether this device can't make any meshes.
    broken: bool,
    /// Memory for making meshes, with the unfinished one.
    scratch: u64,
}

/// What the render world copies for each frame.
#[derive(Default)]
pub(super) struct Update<'a> {
    pub settings: HashMap<Entity, VoxletFarGroup>,
    /// Multiplies the pitch of every group.
    pub pitch_scale: f32,
    /// The models that are ready, with their groups.
    pub members: Vec<(Entity, Member, &'a Arc<DrawModel>)>,
    /// Groups with members that are on their way to the GPU.
    pub loading: HashSet<Entity>,
    /// Memory to aim for with all finished meshes together.
    pub most_bytes: u64,
}

impl Groups {
    /// Follows changes to the groups, and continues making meshes. Call this once per frame,
    /// before any camera uses the groups.
    pub fn update(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        shared: &Arc<Shared>,
        update: Update,
    ) -> Totals {
        let most_bytes = update.most_bytes;
        self.follow(update);
        self.collect((device, queue), shared);
        self.advance((device, queue));
        self.shrink(most_bytes);
        self.start((device, queue), shared, most_bytes);
        if self.groups.values().all(|g| g.ready.is_none()) {
            self.atlas.clear();
        }
        let totals = self.totals();
        // The cameras of this frame say again what they need.
        for group in self.groups.values_mut() {
            (group.wanted, group.seen) = (0., false);
        }
        totals
    }

    /// Finds out what changed, and drops meshes that show something that is no longer there.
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
            settings.contains_key(group) && model.voxels.far_parts(member.mode).next().is_some()
        });
        members.sort_unstable_by_key(|(group, member, _)| (*group, member.key));

        let mut all = members.as_slice();
        let mut order: Vec<_> = settings.into_iter().collect();
        order.sort_unstable_by_key(|(id, _)| *id);
        for (id, settings) in order {
            let count = all.iter().take_while(|(group, ..)| *group == id).count();
            let (own, rest) = all.split_at(count);
            all = rest;
            // Zero stands for a pitch that can't work.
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
                    // Say so only once, even if a member moves in every frame.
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
            // A mesh with another pitch stays until the new one is ready, if there can be one.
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

    /// Continues with the mesh that was started, and hands it to another thread when only
    /// making meshlets is left.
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
                    // Start the thread only once there are no errors, so that it can't get lost.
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

    /// Puts meshes to use that other threads have finished.
    fn collect(&mut self, (device, queue): (&w::Device, &w::Queue), shared: &Shared) {
        let Some(pipelines) = shared.pipelines.get() else {
            return;
        };
        let finished = |b: &mut Building| b.thread.is_finished();
        let finished: Vec<_> = self.building.extract_if(.., finished).collect();
        for build in finished {
            let mesh = build.thread.join();
            // Some calls to wgpu panic when there is no memory left.
            let mesh =
                mesh.unwrap_or_else(|_| Err(GpuError("a thread stopped early".into()).into()));
            if let (Err(_), Some(tools)) = (&mesh, &mut self.tools)
                && tools.version == build.version
            {
                // A shader that didn't compile would stay broken.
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
            // If the old mesh is still there, it carries straight on as this one.
            let eased = group.ready.as_ref().map_or(0, |ready| ready.eased);
            let mut add = || self.atlas.add((device, queue), pipelines, &mesh);
            let mut added = guarded(device, &mut add);
            if added.is_err() && group.ready.take().is_some() {
                // There may only have been no space for both.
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
                    group.ready = Some(Ready {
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

    /// Frees the memory for making meshes. Do this after every error, because some of that
    /// memory may not really be there. A mesh that is being painted keeps what it uses.
    fn trim(&mut self) {
        if let Some(tools) = &self.tools {
            tools.painter.trim();
        }
        if self.baking.is_none() {
            self.scratch = 0;
        }
    }

    /// Starts on the mesh that is needed most, of those that there is enough memory for.
    fn start(
        &mut self,
        (device, queue): (&w::Device, &w::Queue),
        shared: &Arc<Shared>,
        most_bytes: u64,
    ) {
        let threads = self.building.len();
        if self.baking.is_some() || threads >= MOST_THREADS || self.workspace() >= WORKSPACE_BYTES {
            return;
        }
        // One buffer can be full long before all of them use too much memory together. While a
        // mesh waits for space, drop those that no camera needs. One in view also comes before
        // those that aren't.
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
        let busy = |id: &Entity| self.building.iter().any(|b| b.group == *id);
        let waiting = self.groups.iter();
        let used = self.atlas.meshlets();
        let waiting = waiting.filter(|(id, g)| g.can_start(used) && !gives_way(g) && !busy(id));
        let mut waiting: Vec<_> = waiting.collect();
        waiting.sort_by(|(_, a), (_, b)| b.urgency(a));
        let waiting: Vec<_> = waiting.into_iter().map(|(&id, _)| id).collect();
        // If there is no room for the first group without a mesh, there is none for the others
        // either, because those in view come first. The rest may still replace their own mesh.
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
        self.prepare_tools(device, shared);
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

    /// Compiles the shaders for making meshes in the background.
    fn prepare_tools(&mut self, device: &w::Device, shared: &Arc<Shared>) {
        if self.tools.is_some() || self.broken {
            return;
        }
        let task = self.starting.get_or_insert_with(|| {
            let (device, shared) = (device.clone(), shared.clone());
            AsyncComputeTaskPool::get()
                .spawn(async move { guarded(&device, || Tools::new(&device, &shared)) })
        });
        match block_on(future::poll_once(task)) {
            None => return,
            Some(Ok(tools)) => self.tools = Some(tools),
            Some(Err(error)) => {
                tracing::error!("this device can't make far meshes: {error:#}");
                self.broken = true;
            }
        }
        self.starting = None;
    }

    /// Drops meshes that are needed less than another one until there is memory for it.
    /// Returns whether there is. If not, all of them stay.
    fn make_room(&mut self, id: Entity, most_bytes: u64) -> bool {
        // A new mesh takes the place of the group's old one.
        let others = self.groups.iter().filter(|(other, _)| **other != id);
        let others = others.filter_map(|(&id, g)| Some((id, g, g.ready.as_ref()?)));
        let mut used: u64 = others.clone().map(|(.., r)| r.mesh.bytes).sum();
        used += self.building.iter().map(|b| b.bytes).sum::<u64>();

        // If all meshes fit now, a group can always replace its own, as in `shrink`, where the
        // largest one doesn't count. Smaller cells make a larger mesh, which needs real room, or
        // it could push out others in view.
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

    /// Drops the meshes that are needed least until the rest fit, in case the limit became
    /// smaller. The largest one may go over it, as when it was made.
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

    /// Temporary memory that all other threads need together.
    fn workspace(&self) -> u64 {
        self.building.iter().map(|b| b.workspace).sum()
    }

    fn totals(&self) -> Totals {
        let all = self.groups.values();
        let building = self.building.iter().map(|b| b.bytes);
        let failed = |g: &&Group| g.failed.as_ref() == Some(&g.recipe);
        Totals {
            ready: all.clone().filter(|g| g.ready.is_some()).count(),
            waiting: all.clone().filter(|g| g.waits()).count(),
            failed: all.filter(failed).count(),
            bytes: self.scratch + building.sum::<u64>() + self.workspace() + self.atlas.bytes(),
        }
    }

    /// Decides which meshes a camera uses. `keys` names the objects that `shares` is for, and
    /// `modes` is how each is drawn.
    pub fn choose(
        &mut self,
        (camera, eye, quality): (&View, &Eye, &ViewQuality),
        objects: &[(Key, VoxletHandoffMode, &Arc<DrawModel>)],
        shares: &Shares,
    ) -> Choice {
        let mut choice = Choice {
            tags: vec![NONE; objects.len()],
            model: None,
            meshes: vec![],
        };
        if self.groups.is_empty() {
            return choice;
        }
        let numbers = objects.iter().enumerate().map(|(i, o)| (o.0, i));
        let numbers: HashMap<Key, usize> = numbers.collect();
        let lens = Lens::new(camera);
        for (&id, group) in &mut self.groups {
            let (Some(settings), Some(place)) = (group.settings, &group.place) else {
                continue;
            };
            // The size of a cell for this camera, now and halfway through the change. An old mesh
            // with another pitch counts as if it had this one, so that the new mesh can take its
            // place at any distance without a visible change of share.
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
            // Every sample must have one owner, so each part has to be all voxels.
            let members = ready.recipe.members.iter().map(|m| {
                let i = *numbers.get(&m.key)?;
                let (_, mode, model) = objects[i];
                let mut parts = model.voxels.far_parts(mode);
                parts.all(|p| shares.of(i)[p.number] == ALL).then_some(i)
            });
            let members: Option<Vec<usize>> = members.collect();
            let Some(members) = members.filter(|_| share > 0) else {
                continue;
            };
            let tag = ProxyHandoff::tag(seed(id), share as u16);
            for i in members {
                choice.tags[i] = tag;
            }
            if !sees(place) {
                continue;
            }
            // If it is small enough to fade out, that applies to its own samples only.
            let world = Mat4::from_translation(ready.origin);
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
                limits: ready.mesh.limits.clone(),
                section: ready.section.clone(),
                first_group: ready.mesh.first_group,
                first_vertex: ready.mesh.first_vertex,
                world,
                error,
                left_out,
                seed: ProxyHandoff::seed(seed(id), tag),
            });
        }
        if !choice.meshes.is_empty() {
            choice.model = self.atlas.model().cloned();
        }
        choice
    }
}

/// Which samples of a camera go to far meshes.
pub(super) struct Choice {
    /// For each object, a tag for the samples that it keeps, or [`NONE`].
    pub tags: Vec<u32>,
    /// What all far meshes are part of. `None` if there is nothing to draw.
    pub model: Option<Arc<DrawModel>>,
    pub meshes: Vec<Drawn>,
}

/// A far mesh for a camera to draw.
pub(super) struct Drawn {
    limits: Arc<MeshletLimits>,
    section: Section,
    first_group: u32,
    first_vertex: u32,
    pub world: Mat4,
    /// The largest error to accept, in pixels.
    error: f32,
    /// The share of its samples to leave out, for the models or because it is fading out, with
    /// the pattern of this seed.
    pub left_out: u32,
    seed: u32,
}

impl Drawn {
    /// Describes the mesh for choosing meshlets. `model` is the number of [`Choice::model`] in
    /// the frame. `shares` holds [`Self::left_out`], and `first_share` is where the GPU has it.
    pub fn object<'a>(
        &'a self,
        model: usize,
        (shares, first_share): (&'a [u32], u32),
    ) -> Object<'a> {
        let chunk = &self.section.chunks[0];
        Object {
            model,
            sections: from_ref(&self.section),
            limits: from_ref(&self.limits),
            center: chunk.center,
            radius: chunk.radius,
            world: self.world.as_dmat4(),
            previous: self.world.as_dmat4(),
            shadows: false,
            error: self.error,
            shares,
            first_share,
            fades: &[Fade::None],
            gauge: Gauge::default(),
            seed: self.seed,
            first_group: self.first_group,
            first_vertex: self.first_vertex,
        }
    }
}

/// Gives each group a pattern of its own.
fn seed(group: Entity) -> u32 {
    crate::entity_seed(group)
}

/// Checks what the GPU says about a mesh. Returns its number of corners and vertices.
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

/// Returns the first cell and the number of cells for a mesh around a box. All meshes with the
/// same pitch use the same grid. At least one cell is free on every side.
fn grid(pitch: f32, low: Vec3, high: Vec3) -> Result<(Vec3, UVec3)> {
    let start = (low / pitch).floor() - 1.;
    let end = (high / pitch).ceil() + 1.;
    // Beyond this, neighbouring cells can round to the same number.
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
    /// Also compiles what draws the finished meshes, so that a failure shows here.
    fn new(device: &w::Device, shared: &Shared) -> Result<Self> {
        let pipelines = shared.pipelines.get().context("no shaders to draw with")?;
        pipelines.warm_far(device);
        let target = Target {
            color: w::TextureFormat::Rgba8Unorm,
            depth: CORE_3D_DEPTH_FORMAT,
            reverse_z: true,
            samples: 1,
        };
        // Only the library's own way of drawing uses this.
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

    /// Sends a group's shape to the GPU. Its colours come later. Also returns where the mesh
    /// starts in the world, and how much memory this uses.
    fn bake(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        recipe: &Recipe,
        models: &[Arc<DrawModel>],
        place: &Place,
        seed: u32,
    ) -> Result<(Painting, Vec3, u64)> {
        // The baker looks along the third axis of its own space, so make that point up.
        let pitch = recipe.pitch;
        let axes = Mat3::from_cols(Vec3::X, Vec3::NEG_Z, Vec3::Y);
        let flip = |p: Vec3| Vec3::new(p.x, -p.z, p.y);
        let (a, b) = (flip(place.low), flip(place.high));
        let (start, cells) = grid(pitch, a.min(b), a.max(b))?;

        let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("Voxlets far mesh"),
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
        // Every column of cells lists the copies that cross it. A list that is too short makes
        // the shader test every copy instead, which is very slow in a dense group.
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

    /// Adds what a mesh looks like from one more side. After the last one, counts its vertices.
    fn paint(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        mut job: Box<Painting>,
    ) -> Result<Step> {
        let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("Voxlets far mesh"),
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

    /// Puts the colours on the vertices. `counts` comes from [`check`].
    fn color(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        job: &Painting,
        numbered: &Numbered,
        counts: (u32, u32),
    ) -> Result<ColoredMesh> {
        let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("Voxlets far mesh"),
        });
        let mesh = self
            .colorer
            .build(device, &mut encoder, job, numbered, counts)?;
        submit(queue, encoder)?;
        Ok(mesh)
    }

    /// Starts making meshlets on another thread. Also returns how much memory that needs.
    /// `counts` comes from [`check`].
    ///
    /// The thread mostly waits for the GPU, so it isn't one of Bevy's, which are few.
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
        // While simplifying, Pecania needs 109 words for each vertex of each meshlet and 10 for
        // each corner. Meshlets repeat vertices at their edges, so there are more of them.
        let workspace = 4 * (2 * 109 * u64::from(counts.1) + 10 * u64::from(counts.0));
        let build = move || guarded(&device, || simplify(&queue, &runtime, mesh, counts.0 / 3));
        let thread = std::thread::Builder::new().name("Voxlets far mesh".into());
        Ok((thread.spawn(build)?, bytes, workspace))
    }
}

/// Divides a mesh into meshlets, and makes simpler ones for larger distances. Waits for the GPU
/// many times.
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

/// Turns GPU errors into ordinary ones, such as running out of memory. They would close the
/// app otherwise.
pub(super) fn guarded<T>(device: &w::Device, run: impl FnOnce() -> Result<T>) -> Result<T> {
    use w::ErrorFilter::{Internal, OutOfMemory, Validation};
    let scopes = [Validation, OutOfMemory, Internal].map(|kind| device.push_error_scope(kind));
    let result = run();
    // The last scope ends first.
    let errors = scopes.into_iter().rev();
    let errors: Vec<_> = errors.filter_map(|scope| block_on(scope.pop())).collect();
    match errors.first() {
        Some(error) => Err(GpuError(error.to_string()).into()),
        None => result,
    }
}

/// An error that the GPU or its driver reported, which may not happen again.
#[derive(Debug)]
struct GpuError(String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}

/// Voxels in the layout that the baker reads.
struct Input {
    /// Copies of the parts to include.
    count: u32,
    /// Size of all buffers together. At most [`SCRATCH_BYTES`].
    bytes: u64,
    instances: w::Buffer,
    blocks: w::Buffer,
    levels: w::Buffer,
}

impl Input {
    /// Gathers the largest voxels of each model. Records copying them.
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
            for part in model.voxels.far_parts(member.mode) {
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
                row[59] = part.fit;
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
            let fits = super::draw::check(device, bytes);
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
            label: Some("Voxlets far voxels"),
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
            instances: upload("Voxlets far copies", bytemuck::cast_slice(&rows)),
            blocks,
            levels: upload("Voxlets far fields", bytemuck::cast_slice(&levels)),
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

/// The same as in `scene.wesl`.
fn part_seed(seed: u32, part: usize) -> u32 {
    seed ^ (part as u32).wrapping_mul(0x9e37_79b9)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn member(entity: u32, x: f32) -> Member {
        Member {
            key: (Entity::from_raw_u32(entity).unwrap(), 7),
            world: Mat4::from_translation(Vec3::new(x, 0., 0.)),
            seed: entity,
            mode: VoxletHandoffMode::Auto,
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
            // Added in front, between and behind.
            (
                2.,
                &[(1, 0.), (2, 0.), (3, 0.), (4, 1.), (5, 0.)],
                true,
                true,
            ),
            (2., &[(2, 0.)], false, false),
            (2., &[(2, 0.), (4, 1.5)], false, false),
            (2., &[(2, 0.), (5, 1.)], false, false),
            // Another pitch isn't worth finishing, but a finished mesh can stay for now.
            (1., &[(2, 0.), (4, 1.)], true, false),
            (1., &[(2, 0.)], false, false),
        ] {
            let new = recipe(pitch, members);
            let own = (new.shows(&mesh), new.keeps(&mesh));
            assert_eq!(own, (shown, kept), "{pitch}, {members:?}");
        }
    }

    /// How many calm frames it takes until a group can start, while others have `used` meshlets.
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

        // It waits longer each time, also when no other mesh is there.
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

        // A lack of space in between shows that the GPU works again. Free space doesn't make
        // the next try come sooner.
        let mut group = needed();
        group.fail(recipe.clone(), &lost);
        group.wait_for_space(100, &anyhow!("full"));
        group.fail(recipe.clone(), &lost);
        assert_eq!(frames(&mut group, 0), Some(512));

        // Neither does an older recipe use up the current one's second try.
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

        // The parts finish at 0.5 pixels per unit, so the mesh can start with cells of 1 pixel.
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

        // Floats can't tell cells apart this far away.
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

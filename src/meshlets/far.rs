//! Draws the voxels of many models as one mesh when they are far away.
use super::{
    draw::{Growing, PREVIOUS, READ, buffer_entry, range, whole},
    model::{DrawModel, SURFACE},
    plan::{ALL, Lens, View, stretch},
    voxels::{Eye, Key, NONE, Shares, WIDTH},
};
use crate::{ProxyHandoff, VoxletHandoffMode, render::VIEW};
use anyhow::{Context, Result, anyhow, bail, ensure};
use bevy::{
    core_pipeline::{
        core_3d::CORE_3D_DEPTH_FORMAT,
        deferred::{DEFERRED_LIGHTING_PASS_ID_FORMAT, DEFERRED_PREPASS_FORMAT},
        prepass::{MOTION_VECTOR_PREPASS_FORMAT, NORMAL_PREPASS_FORMAT},
    },
    math::{Mat3, Mat3A, Mat4, UVec3, Vec3, Vec4},
    prelude::{Component, Entity},
    tasks::{AsyncComputeTaskPool, Task, block_on, futures_lite::future},
};
use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet, hash_map::Entry},
    ops::Range,
    sync::{Arc, Weak},
};
use voxlets_bake::Readback;
use voxlets_far::{
    Mesh, Quality, Renderer, Resident, Target, Tile, View as BakeView, bounds, filled,
    paint::{Fit, Painter, Painting, Settings, Source},
};
use wgpu::{self as w, BufferUsages as U};

/// Bytes between uniform rows, which every device accepts.
const ROW: u64 = 256;
/// Texels along each side of a face.
const SIDE: u32 = 2;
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
/// How much a new mesh's share can grow in each frame.
const EASE: u32 = 8192;
/// How much larger than when it starts to show a mesh is made, so that it is ready in time.
const EARLY: f32 = 1.3;

/// Put this on an entity to draw the voxels of nearby [`VoxletModel`](super::VoxletModel)s as
/// one mesh when they are far away. That is much faster for many small objects, such as the
/// trees in one part of a forest. Give each model a [`VoxletFarMember`] that names this entity.
///
/// The mesh is made in the background, on the GPU, once a camera is almost far enough away to
/// use it. It then takes over smoothly from the voxels. Parts that are drawn only as triangles
/// stay as they are and become simpler with distance. Shadows always come from the models.
///
/// Group things that stay where they are. If a member moves, changes or goes away, the group
/// goes back to drawing its members until a new mesh is ready. It keeps the old mesh while a
/// new member is added.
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
    /// an object's height is a good start.
    pub pitch: f32,
    /// How large a cell looks, in pixels, when the mesh is halfway through taking over.
    /// Defaults to 1.75. If the models still draw triangles in place of voxels at that size,
    /// the mesh waits until they don't.
    pub switch: f32,
}

impl VoxletFarGroup {
    /// Makes a group whose mesh has cells of this width in world units.
    pub fn new(pitch: f32) -> Self {
        Self {
            pitch,
            switch: 1.75,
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
    /// Returns whether a mesh made from `old` still shows all that it did.
    fn keeps(&self, old: &Self) -> bool {
        let mut own = self.members.iter();
        self.pitch == old.pitch && old.members.iter().all(|m| own.any(|o| o == m))
    }
}

/// Where a group is.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    low: Vec3,
    high: Vec3,
    /// Every part is all voxels when a unit in the world covers at most this many pixels.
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

/// How large a cell is, in pixels, when the mesh is halfway through taking over.
fn halfway(settings: VoxletFarGroup, place: &Place) -> f32 {
    let most = place.pixels_per_unit * settings.pitch / (1. + 0.5 * WIDTH);
    settings.switch.min(most)
}

/// The mesh's share of the image, for a cell of this size in pixels.
fn share(size: f32, halfway: f32) -> u32 {
    let t = (0.5 + (1. - size / halfway) / WIDTH).clamp(0., 1.);
    (ALL as f32 * t * t * (3. - 2. * t)).round() as u32
}

/// A mesh that is ready to draw.
struct Ready {
    mesh: Mesh,
    bindings: w::BindGroup,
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

    /// Remembers that a recipe doesn't work, and says why.
    fn fail(&mut self, recipe: Recipe, error: &anyhow::Error) {
        tracing::error!("a far mesh can't be made: {error:#}");
        self.failed = Some(recipe);
    }

    /// Whether to start on its mesh now. Groups that change all the time would only waste work.
    fn can_start(&self) -> bool {
        self.calm > self.pause && self.waits()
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
}

/// A mesh on its way.
struct Baking {
    group: Entity,
    recipe: Recipe,
    place: Place,
    step: Step,
}

/// How far a mesh has come.
enum Step {
    /// Its shape is there. Each frame adds its colours as seen from one more side.
    Painting(Box<Painting>),
    /// The GPU has everything, and will say whether it worked.
    Checking(Box<Mesh>, Readback),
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
    baking: Option<Baking>,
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
        pipelines: &Pipelines,
        update: Update,
    ) -> Totals {
        let most_bytes = update.most_bytes;
        self.follow(update);
        self.advance((device, queue), pipelines);
        self.shrink(most_bytes);
        self.start((device, queue), most_bytes);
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
            let right = settings.pitch.is_finite() && settings.pitch > 0.;
            let recipe = Recipe {
                pitch: if right { settings.pitch } else { 0. },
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
                if !right && !own.is_empty() {
                    // Say so only once, even if a member moves in every frame.
                    let recipe = group.recipe.clone();
                    if group.failed.as_ref().is_some_and(|old| old.pitch == 0.) {
                        group.failed = Some(recipe);
                    } else {
                        let pitch = settings.pitch;
                        let error = anyhow!("a pitch must be more than zero, not {pitch}");
                        group.fail(recipe, &error);
                    }
                }
            }
            let old = group.ready.take();
            group.ready = old.filter(|ready| group.recipe.keeps(&ready.recipe));
            if let Some(ready) = &mut group.ready {
                ready.eased = (ready.eased + EASE).min(ALL);
            }
        }
    }

    /// Continues with the mesh that was started, and puts it to use once the GPU has finished.
    fn advance(&mut self, (device, queue): (&w::Device, &w::Queue), pipelines: &Pipelines) {
        let Some(Baking {
            group: id,
            recipe,
            place,
            step,
        }) = self.baking.take()
        else {
            return;
        };
        let Some(group) = self.groups.get_mut(&id) else {
            return;
        };
        // Give up if it would be out of date. Wait longer each time, so that groups that change
        // often don't keep others from getting their turn.
        if !group.recipe.keeps(&recipe) {
            group.pause = (2 * group.pause + 8).min(MOST_PAUSE);
            return;
        }
        let next = match step {
            Step::Painting(job) => guarded(device, || paint((device, queue), job)),
            Step::Checking(mesh, mut report) => match report.take::<u32>() {
                Ok(None) => Ok(Step::Checking(mesh, report)),
                Ok(Some(report)) => match guarded(device, || {
                    check(&report)?;
                    Ok(pipelines.bind(device, &mesh))
                }) {
                    Ok(bindings) => {
                        // If only new members were added, the old mesh carries straight on as
                        // this one.
                        let eased = group.ready.as_ref().map_or(0, |ready| ready.eased);
                        group.pause = 0;
                        group.ready = Some(Ready {
                            bindings,
                            mesh: *mesh,
                            recipe,
                            place,
                            eased,
                        });
                        return;
                    }
                    Err(error) => Err(error),
                },
                Err(error) => Err(error),
            },
        };
        match next {
            Ok(step) => {
                self.baking = Some(Baking {
                    group: id,
                    recipe,
                    place,
                    step,
                });
            }
            Err(error) => {
                group.fail(recipe, &error);
                self.trim();
            }
        }
    }

    /// Frees the memory for making meshes. Do this after every error, because some of that
    /// memory may not really be there.
    fn trim(&mut self) {
        if let Some(tools) = &self.tools {
            tools.painter.trim();
        }
        self.scratch = 0;
    }

    /// Starts on the mesh that is needed most, of those that there is enough memory for.
    fn start(&mut self, (device, queue): (&w::Device, &w::Queue), most_bytes: u64) {
        if self.baking.is_some() {
            return;
        }
        let waiting = self.groups.iter().filter(|(_, g)| g.can_start());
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
        self.prepare_tools(device);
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
            Ok((job, bytes)) => {
                self.scratch = bytes;
                self.baking = Some(Baking {
                    group: id,
                    recipe: group.recipe.clone(),
                    place,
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
    fn prepare_tools(&mut self, device: &w::Device) {
        if self.tools.is_some() || self.broken {
            return;
        }
        let task = self.starting.get_or_insert_with(|| {
            let device = device.clone();
            AsyncComputeTaskPool::get()
                .spawn(async move { guarded(&device, || Tools::new(&device)) })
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
        let mut used: u64 = others.clone().map(|(.., r)| r.mesh.bytes.display).sum();

        let next_seen = self.groups[&id].seen;
        let spare = others.filter(|(_, g, _)| g.wanted <= 1. || (next_seen && !g.seen));
        let mut spare: Vec<_> = spare.collect();
        spare.sort_by(|(_, a, _), (_, b, _)| a.urgency(b));
        let mut dropped = vec![];
        for (id, _, ready) in spare {
            if used < most_bytes {
                break;
            }
            used -= ready.mesh.bytes.display;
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
            let sizes = ready.clone().map(|(.., r)| r.mesh.bytes.display);
            let rest = sizes.clone().sum::<u64>() - sizes.max().unwrap_or(0);
            let least = ready.min_by(|(_, a, _), (_, b, _)| a.urgency(b));
            let Some((least, ..)) = least.filter(|_| rest >= most_bytes) else {
                return;
            };
            self.groups.get_mut(&least).unwrap().ready = None;
        }
    }

    fn totals(&self) -> Totals {
        let all = self.groups.values();
        let bytes = all
            .clone()
            .filter_map(|g| Some(g.ready.as_ref()?.mesh.bytes));
        let failed = |g: &&Group| g.failed.as_ref() == Some(&g.recipe);
        Totals {
            ready: all.clone().filter(|g| g.ready.is_some()).count(),
            waiting: all.clone().filter(|g| g.waits()).count(),
            failed: all.filter(failed).count(),
            bytes: self.scratch + bytes.map(|bytes| bytes.display).sum::<u64>(),
        }
    }

    /// Decides which meshes a camera uses. `keys` names the objects that `shares` is for, and
    /// `modes` is how each is drawn.
    pub fn choose(
        &mut self,
        (camera, eye): (&View, &Eye),
        objects: &[(Key, VoxletHandoffMode, &Arc<DrawModel>)],
        shares: &Shares,
    ) -> Choice {
        let mut choice = Choice {
            tags: vec![NONE; objects.len()],
            draws: vec![],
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
            let size = |place: &Place| settings.pitch * eye.pixels_per_unit(place.low, place.high);
            let start = (1. + 0.5 * WIDTH) * halfway(settings, place);
            let wanted = EARLY * start / size(place);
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
            let share = share(size(place), halfway(settings, place)).min(ready.eased);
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
            if sees(place) {
                choice.draws.push((id, tag));
            }
        }
        choice
    }

    /// Uploads what the shader needs for each mesh. `phase` is the camera's pattern of
    /// samples.
    pub fn prepare(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        masks: &mut Growing,
        (view, previous): (&w::Buffer, &w::Buffer),
        (choice, phase): (&Choice, u32),
    ) -> Result<Option<Frame>> {
        if choice.draws.is_empty() {
            return Ok(None);
        }
        let rows = choice.draws.iter().map(|(_, tag)| {
            let mut row = [0u32; ROW as usize / 4];
            row[..4].copy_from_slice(&[*tag, phase, SURFACE[0], SURFACE[1]]);
            row
        });
        let rows: Vec<_> = rows.collect();
        let bytes: &[u8] = bytemuck::cast_slice(&rows);
        let masks = masks.fit(device, bytes.len() as u64, U::UNIFORM | U::COPY_DST)?;
        queue.write_buffer(&masks, 0, bytes);
        let bindings = [
            (0, range(view, VIEW)),
            (1, range(previous, PREVIOUS)),
            (2, range(&masks, 16)),
        ];
        let bindings = bindings.map(|(binding, resource)| w::BindGroupEntry { binding, resource });
        let meshes = choice.draws.iter().filter_map(|(id, _)| {
            let ready = self.groups.get(id)?.ready.as_ref()?;
            Some((ready.mesh.clone(), ready.bindings.clone()))
        });
        Ok(Some(Frame {
            views: device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets far meshes"),
                layout: &pipelines.view,
                entries: &bindings,
            }),
            meshes: meshes.collect(),
        }))
    }
}

/// Which samples of a camera go to far meshes.
pub(super) struct Choice {
    /// For each object, a tag for the samples that it keeps, or [`NONE`].
    pub tags: Vec<u32>,
    /// The groups to draw, with the same tags.
    draws: Vec<(Entity, u32)>,
}

/// The far meshes in one camera.
pub(super) struct Frame {
    views: w::BindGroup,
    meshes: Vec<(Mesh, w::BindGroup)>,
}

impl Frame {
    pub fn draws(&self) -> usize {
        self.meshes.len()
    }

    /// `offsets` are those of Bevy's view and its last view.
    pub fn draw(&self, pipelines: &Pipelines, pass: &mut w::RenderPass, offsets: [u32; 2]) {
        pass.set_pipeline(&pipelines.draw);
        for (i, (mesh, bindings)) in self.meshes.iter().enumerate() {
            let row = (i as u64 * ROW) as u32;
            pass.set_bind_group(0, &self.views, &[offsets[0], offsets[1], row]);
            pass.set_bind_group(1, bindings, &[]);
            pass.set_index_buffer(mesh.geometry().indices.slice(..), w::IndexFormat::Uint32);
            pass.draw_indexed_indirect(mesh.commands(), 0);
        }
    }
}

/// Gives each group a pattern of its own.
fn seed(group: Entity) -> u32 {
    crate::entity_seed(group)
}

/// Checks what the GPU says about a mesh.
fn check(report: &[u32]) -> Result<()> {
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
    Ok(())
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
    fn new(device: &w::Device) -> Result<Self> {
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
        })
    }

    /// Sends a group's shape to the GPU. Its colours come later. Also returns how much memory
    /// this uses.
    fn bake(
        &self,
        (device, queue): (&w::Device, &w::Queue),
        recipe: &Recipe,
        models: &[Arc<DrawModel>],
        place: &Place,
        seed: u32,
    ) -> Result<(Painting, u64)> {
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
        let tile = Tile {
            world_from_tile: Mat4::from_mat3_translation(axes, axes * (start * pitch)),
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
        Ok((job, bytes))
    }
}

/// Adds what a mesh looks like from one more side, and finishes it after the last one.
fn paint((device, queue): (&w::Device, &w::Queue), mut job: Box<Painting>) -> Result<Step> {
    let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
        label: Some("Voxlets far mesh"),
    });
    job.advance(&mut encoder)?;
    if job.completed_views() < SIDES {
        submit(queue, encoder)?;
        return Ok(Step::Painting(job));
    }
    let mesh = job.snapshot(&mut encoder, Fit::Quadratic, false)?;
    let report = Readback::record(device, &mut encoder, mesh.commands());
    submit(queue, encoder)?;
    Ok(Step::Checking(mesh.into(), report))
}

fn submit(queue: &w::Queue, encoder: w::CommandEncoder) -> Result<()> {
    let sent = queue.submit([encoder.finish()]);
    sent.context("the GPU rejected the commands")?;
    Ok(())
}

/// Turns GPU errors into ordinary ones, such as running out of memory. They would close the
/// app otherwise.
fn guarded<T>(device: &w::Device, run: impl FnOnce() -> Result<T>) -> Result<T> {
    use w::ErrorFilter::{Internal, OutOfMemory, Validation};
    let scopes = [Validation, OutOfMemory, Internal].map(|kind| device.push_error_scope(kind));
    let result = run();
    // The last scope ends first.
    let errors = scopes.into_iter().rev();
    let errors: Vec<_> = errors.filter_map(|scope| block_on(scope.pop())).collect();
    match errors.first() {
        Some(error) => bail!("{error}"),
        None => result,
    }
}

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

/// Shaders that draw far meshes.
pub(super) struct Pipelines {
    draw: w::RenderPipeline,
    view: w::BindGroupLayout,
    mesh: w::BindGroupLayout,
}

impl Pipelines {
    pub fn new(device: &w::Device) -> Self {
        const LABEL: Option<&str> = Some("Voxlets far meshes");
        const BOTH: w::ShaderStages = w::ShaderStages::VERTEX_FRAGMENT;
        const VERTEX: w::ShaderStages = w::ShaderStages::VERTEX;
        const FRAGMENT: w::ShaderStages = w::ShaderStages::FRAGMENT;
        let group = |entries: &[w::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: LABEL,
                entries,
            })
        };
        let uniform = w::BufferBindingType::Uniform;
        let view = group(&[
            buffer_entry(0, BOTH, uniform, Some(VIEW)),
            buffer_entry(1, FRAGMENT, uniform, Some(PREVIOUS)),
            buffer_entry(2, FRAGMENT, uniform, Some(16)),
        ]);
        let mesh = group(&[
            buffer_entry(0, BOTH, uniform, None),
            buffer_entry(1, VERTEX, READ, None),
            buffer_entry(2, VERTEX, READ, None),
            w::BindGroupLayoutEntry {
                binding: 3,
                visibility: FRAGMENT,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Uint,
                    view_dimension: w::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ]);
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: LABEL,
            source: w::ShaderSource::Wgsl(voxlets_far::DEFERRED_DRAW.into()),
        });
        let targets = [
            DEFERRED_PREPASS_FORMAT,
            DEFERRED_LIGHTING_PASS_ID_FORMAT,
            NORMAL_PREPASS_FORMAT,
            MOTION_VECTOR_PREPASS_FORMAT,
        ];
        let targets = targets.map(|format| Some(w::ColorTargetState::from(format)));
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: LABEL,
            bind_group_layouts: &[Some(&view), Some(&mesh)],
            immediate_size: 0,
        });
        let draw = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: LABEL,
            layout: Some(&layout),
            vertex: w::VertexState {
                module: &shader,
                entry_point: Some("net_vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(w::FragmentState {
                module: &shader,
                entry_point: Some("display"),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            primitive: Default::default(),
            depth_stencil: Some(w::DepthStencilState {
                format: CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { draw, view, mesh }
    }

    fn bind(&self, device: &w::Device, mesh: &Mesh) -> w::BindGroup {
        let geometry = mesh.geometry();
        let buffers = [
            (0, mesh.grid()),
            (1, &geometry.positions),
            (2, &geometry.charts),
        ];
        let mut entries: Vec<_> = buffers.iter().map(whole).collect();
        entries.push(w::BindGroupEntry {
            binding: 3,
            resource: w::BindingResource::TextureView(&geometry.material),
        });
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets far mesh"),
            layout: &self.mesh,
            entries: &entries,
        })
    }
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
        for (pitch, members, kept) in [
            (2., &[(2, 0.), (4, 1.)][..], true),
            // Added in front, between and behind.
            (2., &[(1, 0.), (2, 0.), (3, 0.), (4, 1.), (5, 0.)], true),
            (2., &[(2, 0.)], false),
            (2., &[(2, 0.), (4, 1.5)], false),
            (2., &[(2, 0.), (5, 1.)], false),
            (1., &[(2, 0.), (4, 1.)], false),
        ] {
            let kept_ = recipe(pitch, members).keeps(&mesh);
            assert_eq!(kept_, kept, "{pitch}, {members:?}");
        }
    }

    #[test]
    fn a_mesh_waits_until_its_members_are_all_voxels() {
        let place = |pixels_per_unit| Place {
            low: Vec3::ZERO,
            high: Vec3::ONE,
            pixels_per_unit,
        };
        let settings = VoxletFarGroup::new(2.);
        assert_eq!(halfway(settings, &place(f32::INFINITY)), 1.75);
        assert_eq!(halfway(settings, &place(100.)), 1.75);

        // The parts finish at 0.5 pixels per unit, so the mesh can start with cells of 1 pixel.
        let late = halfway(settings, &place(0.5));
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

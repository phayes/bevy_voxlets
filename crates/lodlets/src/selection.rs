//! Group mesh placements for each view and size the GPU lists used to select meshlets.
mod meshlets;
pub use meshlets::{MeshletTables, validate_hierarchy};

use crate::{
    rules::ALL,
    view::{Lens, Seen, Stretch, View, stretch, uneven},
};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, Mat3A, Mat4, Vec2, Vec3, Vec4};
use std::{collections::BTreeMap, ops::Range, sync::Arc};

/// Maximum placements per chunk. One shader workgroup handles each chunk.
pub const CHUNK: usize = 64;
/// Maximum workgroups per dispatch along one axis.
const MOST_ITEMS: usize = 65535;
/// Keep the number of placement and group pairs below this limit so the count
/// fits in 32 bits and the GPU can test them in one dispatch.
const MOST_TESTS: u64 = 1 << 31;
/// Maximum extra tests per batch. Each placement gets as many tests as the busiest one.
const MOST_WASTED: u64 = 1 << 18;
/// Keep accepted errors below 1e30. Values at or above it mean no simpler mesh exists.
const MOST_ERROR: f32 = 1e30f32.next_down();
/// Width of the fade interval as a fraction of the midpoint width. Must match `pick.wesl`.
const FADE: f32 = 0.42;
/// Minimum distance for estimating size on screen. Must match `pick.wesl`.
const NEAREST: f32 = 1e-5;

/// Nearby placements that can be skipped together when outside the view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chunk {
    /// Index of this chunk's first placement in the model.
    pub first: u32,
    pub count: u32,
    /// Centre of the sphere enclosing all placements in object coordinates.
    pub center: Vec3,
    pub radius: f32,
    /// Range of stretch estimates across placements. Each estimate uses the direction
    /// in which that placement stretches the mesh most.
    pub stretch: [f32; 2],
    /// Upper bound on the ratio of largest to smallest stretch within any placement.
    pub uneven: f32,
}

/// The placements of one mesh in one part.
#[derive(Clone, Debug)]
pub struct Section {
    /// Mesh index within the model.
    pub mesh: usize,
    /// Index in the model of the part that controls which samples the triangles skip. This can be
    /// a shared set even when the placements belong to another part.
    pub part: usize,
    /// Placement width in pixels at the midpoint of the fade. Zero disables fading
    /// and is required for parts that share their pixels with something else.
    pub fade_out: f32,
    pub chunks: Vec<Chunk>,
}

/// Groups consecutive placements starting at row `first`. Pass the mesh's bounding
/// sphere before placement, with the centre in XYZ and radius in W.
pub fn chunks(placements: &[Mat4], first: u32, sphere: Vec4) -> Vec<Chunk> {
    let starts = (first..).step_by(CHUNK);
    let chunks = starts.zip(placements.chunks(CHUNK));
    let chunk = |(first, own): (u32, &[Mat4])| {
        // Centre the chunk on the box around the sphere centres, then include their radii.
        let centers = own.iter().map(|m| m.transform_point3(sphere.truncate()));
        let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (low, high) = centers
            .clone()
            .fold(start, |(a, b), p| (a.min(p), b.max(p)));
        let center = 0.5 * (low + high);
        let linear = || own.iter().map(|m| Mat3A::from_mat4(*m));
        let reach = centers.zip(linear());
        let reach = reach.map(|(p, m)| p.distance(center) + stretch(m) * sphere.w);
        // Allow more rounding error for large translations and centres far from the origin.
        let far = own.iter().zip(linear()).map(|(m, turn)| {
            let away = m.w_axis.truncate().length();
            away + stretch(turn) * sphere.truncate().length()
        });
        let slack = 1e-6 * far.fold(0., f32::max);
        let stretches = || linear().map(stretch);
        Chunk {
            first,
            count: own.len() as u32,
            center,
            radius: 1.0001 * reach.fold(0., f32::max) + slack,
            stretch: [
                stretches().fold(f32::INFINITY, f32::min),
                stretches().fold(0., f32::max),
            ],
            uneven: linear().map(uneven).fold(1., f32::max),
        }
    };
    chunks.map(chunk).collect()
}

/// How far a shader may move an object's vertices. By default it can't.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Movement {
    /// The furthest that any vertex may move, in world units. Nothing moves unless this is a
    /// finite number above zero.
    pub reach: f32,
    /// How much of its movement the object makes, now and in the last frame, from 0 to 1.
    pub strengths: [f32; 2],
}

impl Movement {
    /// Movement at full strength.
    pub fn new(reach: f32) -> Self {
        Self {
            reach,
            strengths: [1.; 2],
        }
    }

    /// Whether anything can move in this frame.
    pub fn moves(&self) -> bool {
        self.furthest() > 0.
    }

    /// The reach, or zero if it isn't valid.
    fn limit(&self) -> f32 {
        let valid = self.reach.is_finite() && self.reach > 0.;
        if valid { self.reach } else { 0. }
    }

    /// The furthest that any vertex moves in this frame. Must match `pick.wesl`.
    fn furthest(&self) -> f32 {
        self.limit() * f32::from(self.packed() as u16) / f32::from(u16::MAX)
    }

    /// Both strengths, with the current one in the low half.
    fn packed(&self) -> u32 {
        let half = |s: f32| u32::from((s.clamp(0., 1.) * f32::from(u16::MAX)).round() as u16);
        half(self.strengths[0]) | half(self.strengths[1]) << 16
    }
}

/// Objects with the same model and settings that the plan handles as one. Shaders find the
/// transform of each. For the object that stands for them, use the identity as its transforms and
/// give the centre and radius of a sphere in the world that encloses them all. Leave its row at
/// zero, along with its seed and the eye in its gauge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Many {
    pub crowd: Crowd,
    /// Limits how much any of the transforms scales a vector.
    pub stretch: [f32; 2],
    /// The largest result of [`uneven`] for one of the transforms.
    pub uneven: f32,
}

/// A model placed in the world, or [`Many`] of them.
#[derive(Clone, Debug)]
pub struct Object<'a> {
    /// Where shaders find the object's object row.
    pub row: u32,
    /// Set this for a crowd. All of its objects must have the same shares and movement.
    pub many: Option<Many>,
    /// Model index for this frame.
    pub model: usize,
    pub sections: &'a [Section],
    /// Selection limits in mesh index order.
    pub limits: &'a [Arc<MeshletLimits>],
    /// Centre of the sphere enclosing all sections in object coordinates.
    pub center: Vec3,
    pub radius: f32,
    pub world: DMat4,
    /// Object-to-world transform from the previous frame.
    pub previous: DMat4,
    pub shadows: bool,
    /// The views that might see it, by their numbers in [`Plan::new`]. Others skip it.
    pub seen: Seen,
    /// Maximum simplification error in pixels before applying the view's multiplier.
    pub error: f32,
    /// The share of pixels that each part gives up. A part with [`ALL`] draws no meshlets. Use
    /// [`UNDECIDED`](crate::rules::UNDECIDED) if a shader calculates the share.
    pub shares: &'a [u32],
    /// Index of this object's first share in the GPU buffer.
    pub first_share: u32,
    /// One fade state per chunk in section order, from [`Gauge::fades`].
    pub fades: &'a [Fade],
    pub gauge: Gauge,
    pub movement: Movement,
    pub seed: u32,
    /// Starting group and vertex indices in shared buffers. Use zero for dedicated buffers.
    pub first_group: u32,
    pub first_vertex: u32,
}

/// Whether placements in a chunk are small enough to fade out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fade {
    None,
    /// Check individual placements because their fade states may differ.
    Some,
    All,
}

/// Measures placement size on screen. Shadow maps must use the camera's measure so
/// visible placements keep their shadows. The layout must match `Gauge` in `drawing.wesl`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Gauge {
    /// Camera position in object coordinates. W is zero for parallel rays and one
    /// for perspective views.
    eye: Vec4,
    /// Pixels per unit after adjusting for fade settings. For perspective views this
    /// assumes a distance of one unit.
    scale: f32,
    pad: [f32; 3],
}

impl Gauge {
    /// Pass the camera's lens, the object-to-world transform and a positive `fade_out`
    /// multiplier. Larger multipliers make placements fade sooner.
    pub fn new(camera: &View, lens: &Lens, world: DMat4, fade_out: f32) -> Self {
        let object_from_view = (camera.view_from_world * world).inverse();
        let eye = object_from_view.transform_point3(lens.eye.as_dvec3());
        Self {
            eye: eye.as_vec3().extend(lens.perspective.into()),
            scale: lens.scale / (camera.error_scale * fade_out),
            pad: [0.; 3],
        }
    }

    /// Returns the fraction to hide, from zero to [`ALL`]. Pass the centre and width
    /// of an unstretched mesh in object units. `halfway` is its width in pixels at
    /// half visibility. A nonpositive value disables fading. Must match `faded` in `pick.wesl`.
    pub fn faded(&self, center: Vec3, width: f32, halfway: f32) -> u32 {
        if halfway <= 0. {
            return 0;
        }
        let apart = if self.eye.w == 0. {
            1.
        } else {
            center.distance(self.eye.truncate()).max(NEAREST)
        };
        let size = width * self.scale / apart;
        let t = (0.5 + (1. - size / halfway) / FADE).clamp(0., 1.);
        (ALL as f32 * t * t * (3. - 2. * t)).round() as u32
    }

    /// Appends one fade state per chunk in section order. Supply a limit for every
    /// mesh. An invalid mesh index in a fading section panics. For [`Many`] objects, also pass
    /// the centre and radius of the sphere around them.
    pub fn fades(
        &self,
        (camera, lens): (&View, &Lens),
        (world, many): (DMat4, Option<(&Many, Vec3, f32)>),
        sections: &[Section],
        limits: &[Arc<MeshletLimits>],
        fades: &mut Vec<Fade>,
    ) {
        let mut next = fades.len();
        let chunks = sections.iter().map(|section| section.chunks.len());
        fades.resize(next + chunks.sum::<usize>(), Fade::None);
        if sections.iter().all(|section| section.fade_out <= 0.) {
            return;
        }

        let view_from_object = camera.view_from_world * world;
        let mut own = Stretch::new(lens, view_from_object);
        let mut everywhere = None;
        if let Some((many, center, radius)) = many {
            everywhere = Some((center, own.reach(center, radius)));
            own = own.over(many.stretch, many.uneven);
        }
        for section in sections {
            let states = next..next + section.chunks.len();
            next = states.end;
            let halfway = section.fade_out;
            if halfway <= 0. {
                continue;
            }
            let scale = limits[section.mesh].width * self.scale;
            for (state, chunk) in fades[states].iter_mut().zip(section.chunks.iter()) {
                let mut distances = [1., 1.];
                if lens.perspective {
                    let (center, radius) = everywhere
                        .unwrap_or_else(|| (chunk.center, own.reach(chunk.center, chunk.radius)));
                    let center = view_from_object.transform_point3(center.as_dvec3());
                    let apart = center.as_vec3().distance(lens.eye);
                    distances = [0.999 * apart - radius, 1.001 * apart + radius];
                    distances = distances.map(|d| d.max(NEAREST));
                }
                let most = 1.01 * scale * own.most * chunk.stretch[1] / distances[0];
                let least = 0.99 * scale * own.least * chunk.stretch[0] / distances[1];
                *state = if most <= halfway * (1. - 0.5 * FADE) {
                    Fade::All
                } else if least >= halfway * (1. + 0.5 * FADE) {
                    Fade::None
                } else {
                    Fade::Some
                };
            }
        }
    }
}

/// An object as [`Fades`] needs it.
pub struct Fader<'a> {
    pub sections: &'a [Section],
    pub limits: &'a [Arc<MeshletLimits>],
    pub world: DMat4,
    /// Whether its placements may fade.
    pub fading: bool,
    /// For a crowd, also the centre and radius of the sphere around it.
    pub many: Option<(Many, Vec3, f32)>,
}

/// How visible the small placements of several objects are to a camera.
pub struct Fades {
    states: Vec<Fade>,
    /// The gauge of each object, and which entries of `states` belong to it.
    objects: Vec<(Gauge, Range<usize>)>,
}

impl Fades {
    /// See [`Gauge::new`] for `fade_out`.
    pub fn new<'a>(
        camera: &View,
        fade_out: f32,
        objects: impl IntoIterator<Item = Fader<'a>>,
    ) -> Self {
        let lens = Lens::new(camera);
        let mut states = vec![];
        let objects = objects.into_iter().map(|own| {
            let start = states.len();
            let gauge = Gauge::new(camera, &lens, own.world, fade_out);
            if own.fading {
                let many = own.many.as_ref();
                let place = (own.world, many.map(|(many, at, r)| (many, *at, *r)));
                let (sections, limits) = (own.sections, own.limits);
                gauge.fades((camera, &lens), place, sections, limits, &mut states);
            } else {
                let chunks = own.sections.iter().map(|s| s.chunks.len()).sum::<usize>();
                states.resize(start + chunks, Fade::None);
            }
            (gauge, start..states.len())
        });
        let objects = objects.collect();
        Self { states, objects }
    }

    /// Returns [`Object::gauge`] and [`Object::fades`]. Panics if there is no such object.
    pub fn of(&self, object: usize) -> (Gauge, &[Fade]) {
        let (gauge, own) = &self.objects[object];
        (*gauge, &self.states[own.clone()])
    }
}

/// Matches `Pair` in `drawing.wesl`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Pair {
    view_from_object: Mat4,
    last_clip_from_object: Mat4,
    threshold: f32,
    /// Where the object's object row is.
    pub row: u32,
    seed: u32,
    first_share: u32,
    gauge: Gauge,
    reach: f32,
    strengths: u32,
    pad: [u32; 2],
    world: Mat4,
    previous: Mat4,
}

/// Matches `Item` in `drawing.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Item {
    pub pair: u32,
    pub first: u32,
    pub count: u32,
    /// Index of this part's share in the GPU buffer.
    pub share: u32,
    pub fade_out: f32,
    pub first_group: u32,
    /// Number of groups to test per placement in this item.
    pub groups: u32,
    pub first_vertex: u32,
    /// Index of the item's batch in [`Plan::batches`].
    pub batch: u32,
}

/// Tells a shader to write a [`Pair`] for each object of a piece from [`Crowd::split`]. Matches
/// `PairJob` in `spread.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PairJob {
    /// Where the objects start in the list of members.
    first_member: u32,
    count: u32,
    first_pair: u32,
    /// Row of [`Plan::seers`].
    seer: u32,
    threshold: f32,
    first_share: u32,
    /// See [`Gauge`]. The shader finds the eye.
    scale: f32,
    reach: f32,
    strengths: u32,
    /// The number of jobs, in every row, because the buffer can be longer.
    jobs: u32,
    pad: [u32; 2],
}

/// Tells a shader to copy an [`Item`] for each object of a piece from [`Crowd::split`]. Matches
/// `ItemJob` in `spread.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ItemJob {
    /// The item of the first object. Those that follow have the next pairs.
    item: Item,
    first_item: u32,
    count: u32,
    /// The number of jobs, as in [`PairJob`].
    jobs: u32,
}

/// What [`PairJob`]s need to know about a view. Positions have two parts whose sum is more
/// accurate than one number. Matches `Seer` in `spread.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Seer {
    /// The view's transform from world space, without its translation.
    turn: Mat4,
    /// Transform to the last frame's clip space for positions relative to `last_eye`.
    last_clip: Mat4,
    /// Where the origin of view space is in the world.
    eye: [Vec4; 2],
    last_eye: [Vec4; 2],
    /// Where the camera's rays meet in the world. The first W is zero for parallel rays.
    camera: [Vec4; 2],
}

/// Splits a position into the closest one in single precision and the rest.
fn halves(p: DVec3) -> [Vec4; 2] {
    let high = p.as_vec3();
    [high.extend(0.), (p - high.as_dvec3()).as_vec3().extend(0.)]
}

impl Seer {
    /// Pass the camera and its lens too, which decide how things fade.
    fn new(view: &View, (camera, lens): (&View, &Lens)) -> Self {
        let origin = |view: DMat4| view.inverse().w_axis.truncate();
        let turn = |view: DMat4| DMat4 {
            w_axis: glam::DVec4::W,
            ..view
        };
        let last = view.last.map(|(view, clip)| {
            let turned = clip.as_dmat4() * turn(view);
            (turned.as_mat4(), halves(origin(view)))
        });
        let (last_clip, last_eye) = last.unwrap_or_default();
        let world_from_view = camera.view_from_world.inverse();
        let mut eye = halves(world_from_view.transform_point3(lens.eye.as_dvec3()));
        eye[0].w = lens.perspective.into();
        Self {
            turn: turn(view.view_from_world).as_mat4(),
            last_clip,
            eye: halves(origin(view.view_from_world)),
            last_eye,
            camera: eye,
        }
    }
}

/// Entry counts for visible placements, candidate groups and meshlets to draw, in order.
pub type Lengths = [u64; 3];

/// One mesh in one view.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub view: usize,
    pub model: usize,
    pub mesh: usize,
    /// Whether the shader may discard pixels because of a fade or a part's share.
    pub fades: bool,
    /// Whether the objects in it move. See [`Movement::moves`].
    pub moves: bool,
    pub items: Range<u32>,
    /// Maximum number of placements ([`Item::count`]) for any item in this batch.
    pub most_count: u32,
    /// Which of [`Plan::item_jobs`] write its items. Empty if the items are in [`Plan::items`].
    pub jobs: Range<u32>,
    /// Largest group count per placement in this batch.
    pub tests: u32,
    /// Starting indices and reserved entry counts in the three selection lists.
    pub first: Lengths,
    pub most: Lengths,
}

/// Selects objects for a view according to [`Movement::moves`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subset {
    All,
    /// Draw only objects marked as stationary.
    Still,
    Moving,
}

impl Subset {
    fn has(self, moves: bool) -> bool {
        self == Self::All || (self == Self::Moving) == moves
    }
}

/// Projection settings passed to the GPU for one view.
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    pub clip_from_view: Mat4,
    /// Image width and height in pixels.
    pub image: Vec2,
    /// Distance to the near plane in view units.
    pub near: f32,
    pub shadow: bool,
}

/// Everything to upload and draw for one frame.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// Projection for each `(view number, moving)` pair. The flag is true for moving objects.
    pub views: BTreeMap<(usize, bool), Projection>,
    pub pairs: Vec<Pair>,
    pub items: Vec<Item>,
    /// These write further pairs and items for crowds, after the others.
    pub pair_jobs: Vec<PairJob>,
    pub item_jobs: Vec<ItemJob>,
    pub seers: Vec<Seer>,
    /// The number of pairs and items, including those that shaders write.
    pub pair_count: u32,
    pub item_count: u32,
    /// Batches in draw order, grouped by round and then by view.
    pub batches: Vec<Batch>,
    /// Batch ranges that can share the lists. Finish each round before the next
    /// reuses the lists from index zero.
    pub rounds: Vec<Range<usize>>,
    /// Maximum entries needed in each list across all rounds.
    pub lengths: Lengths,
}

impl Plan {
    /// Plans batches in the supplied view order. For drawing, put shadow maps first
    /// and the camera (view zero) last. Pass list capacities in entries as `most`.
    /// A single placement can exceed these limits because it must fit in one batch.
    ///
    /// Use [`Subset::Moving`] when stationary objects already have stored shadows. Moving objects
    /// draw last in each view.
    ///
    /// To use different cameras for the two groups, supply the same view number twice, first
    /// with [`Subset::Still`] and then with [`Subset::Moving`].
    ///
    /// Panics if there are crowds, but no view zero.
    pub fn new<'v>(
        views: impl IntoIterator<Item = (usize, &'v View, Subset)>,
        objects: &[Object],
        most: Lengths,
    ) -> Self {
        let mut plan = Self::default();
        let mut batches = vec![];
        let views: Vec<_> = views.into_iter().collect();
        let camera = views.iter().find(|(v, ..)| *v == 0);
        let camera = camera.map(|(_, view, _)| (*view, Lens::new(view)));
        for (v, view, subset) in views {
            let lens = Lens::new(view);
            let projection = Projection {
                clip_from_view: view.clip_from_view,
                image: view.image,
                near: lens.near,
                shadow: view.shadow,
            };
            for moves in [false, true].into_iter().filter(|&moves| subset.has(moves)) {
                plan.views.insert((v, moves), projection);
            }
            let view_scale = Stretch::new(&lens, view.view_from_world).most;

            // Collect visible chunks by model, mesh and whether they can fade.
            let mut meshes = BTreeMap::<_, Vec<Need>>::new();
            let mut seer = None;
            for object in objects {
                if !object.seen.by(v) || view.shadow && !object.shadows {
                    continue;
                }
                let moves = object.movement.moves();
                if !subset.has(moves) {
                    continue;
                }
                let view_from_object = view.view_from_world * object.world;
                let threshold = (object.error * view.error_scale).min(MOST_ERROR);
                let crowd = object.many.map(|many| many.crowd);
                let pair = match crowd {
                    Some(_) => plan.pair_count,
                    None => plan.pairs.len() as u32,
                };
                // Allow for rounding when the vertex shader does the same.
                let extra = 1.001 * view_scale * object.movement.furthest();
                let place = (view_from_object, extra);
                let count = needs(&lens, place, threshold, object, |mesh, need| {
                    // Keep batches that can skip the fade check separate. Shaders write the items
                    // of crowds, so they can't share a batch with others.
                    let own = (moves, crowd.is_some(), object.model, mesh, need.fades);
                    need.split(pair, most, meshes.entry(own).or_default());
                });
                if let Some(crowd) = crowd.filter(|_| count > 0) {
                    let seer = *seer.get_or_insert_with(|| {
                        let (camera, lens) = camera.as_ref().expect("crowds need a camera");
                        plan.seers.push(Seer::new(view, (camera, lens)));
                        plan.seers.len() as u32 - 1
                    });
                    plan.pair_jobs
                        .extend(crowd.split().map(|(before, own)| PairJob {
                            first_member: own.first,
                            count: own.count,
                            first_pair: pair + before,
                            seer,
                            threshold,
                            first_share: object.first_share,
                            scale: object.gauge.scale,
                            reach: object.movement.limit(),
                            strengths: object.movement.packed(),
                            jobs: 0,
                            pad: [0; 2],
                        }));
                    plan.pair_count += crowd.count;
                } else if count > 0 {
                    let last = view.last.map_or(Mat4::ZERO, |(view_from_world, clip)| {
                        clip * (view_from_world * object.previous).as_mat4()
                    });
                    plan.pairs.push(Pair {
                        view_from_object: view_from_object.as_mat4(),
                        last_clip_from_object: last,
                        threshold,
                        row: object.row,
                        seed: object.seed,
                        first_share: object.first_share,
                        gauge: object.gauge,
                        reach: object.movement.limit(),
                        strengths: object.movement.packed(),
                        pad: [0; 2],
                        world: object.world.as_mat4(),
                        previous: object.previous.as_mat4(),
                    });
                }
            }
            for ((moves, crowds, model, mesh, _), mut needs) in meshes {
                needs.sort_by_key(|need| std::cmp::Reverse(need.item.groups));
                let own = (v, model, mesh, moves, crowds);
                plan.batch(own, &needs, most, &mut batches);
            }
        }
        // What shaders write follows the rest.
        let (pairs, items) = (plan.pairs.len() as u32, plan.items.len() as u32);
        for batch in batches.iter_mut().filter(|b| !b.jobs.is_empty()) {
            batch.items = batch.items.start + items..batch.items.end + items;
        }
        let jobs = plan.pair_jobs.len() as u32;
        for job in &mut plan.pair_jobs {
            (job.first_pair, job.jobs) = (job.first_pair + pairs, jobs);
        }
        let jobs = plan.item_jobs.len() as u32;
        for job in &mut plan.item_jobs {
            (job.first_item, job.jobs) = (job.first_item + items, jobs);
            job.item.pair += pairs;
        }
        plan.pair_count += pairs;
        plan.item_count += items;
        plan.arrange(batches, most);
        plan
    }

    /// Pack chunks into batches. Pass chunks with the same fade setting, ordered by
    /// decreasing group count so placements with similar workloads stay together.
    fn batch(
        &mut self,
        (view, model, mesh, moves, crowds): (usize, usize, usize, bool, bool),
        needs: &[Need],
        most: Lengths,
        batches: &mut Vec<Batch>,
    ) {
        let mut open: Option<Batch> = None;
        for need in needs {
            let total = open.as_ref().map(|b| add(b.most, need.lengths()));
            let fits = open.as_ref().zip(total).is_some_and(|(b, total)| {
                let tests = total[0] * u64::from(b.tests.max(need.item.groups));
                fits(total, most)
                    && tests < MOST_TESTS
                    && tests - total[1] <= MOST_WASTED
                    && b.items.len() + need.objects as usize <= MOST_ITEMS
            });
            let first_job = self.item_jobs.len() as u32;
            let at;
            if crowds {
                at = self.item_count;
                self.item_count += need.objects;
                let own = Crowd {
                    first: 0,
                    count: need.objects,
                };
                self.item_jobs
                    .extend(own.split().map(|(before, own)| ItemJob {
                        item: Item {
                            pair: need.item.pair + before,
                            ..need.item
                        },
                        first_item: at + before,
                        count: own.count,
                        jobs: 0,
                    }));
            } else {
                at = self.items.len() as u32;
                self.items.push(need.item);
            }
            let jobs = first_job..self.item_jobs.len() as u32;
            if !fits {
                batches.extend(open.take());
            }
            match (&mut open, total) {
                (Some(b), Some(total)) => {
                    b.most = total;
                    b.tests = b.tests.max(need.item.groups);
                    b.most_count = b.most_count.max(need.item.count);
                    b.items.end = at + need.objects;
                    b.jobs.end = jobs.end;
                }
                _ => {
                    open = Some(Batch {
                        view,
                        model,
                        mesh,
                        fades: need.fades,
                        moves,
                        items: at..at + need.objects,
                        most_count: need.item.count,
                        jobs,
                        tests: need.item.groups,
                        first: [0; 3],
                        most: need.lengths(),
                    });
                }
            }
        }
        batches.extend(open);
    }

    /// Assigns list offsets in batch order. Start a new round at the list or dispatch limit.
    fn arrange(&mut self, batches: Vec<Batch>, most: Lengths) {
        let mut next = [0; 3];
        let mut start = 0;
        for (i, mut batch) in batches.into_iter().enumerate() {
            let full = i - start == MOST_ITEMS || !fits(add(next, batch.most), most);
            if i > start && full {
                self.rounds.push(start..i);
                (start, next) = (i, [0; 3]);
            }
            if batch.jobs.is_empty() {
                for item in &mut self.items[batch.items.start as usize..batch.items.end as usize] {
                    item.batch = i as u32;
                }
            }
            for job in &mut self.item_jobs[batch.jobs.start as usize..batch.jobs.end as usize] {
                job.item.batch = i as u32;
            }
            batch.first = next;
            next = add(next, batch.most);
            for (length, end) in self.lengths.iter_mut().zip(next) {
                *length = end.max(*length);
            }
            self.batches.push(batch);
        }
        if start < self.batches.len() {
            self.rounds.push(start..self.batches.len());
        }
    }
}

fn add(a: Lengths, b: Lengths) -> Lengths {
    [0, 1, 2].map(|k| a[k] + b[k])
}

fn fits(need: Lengths, most: Lengths) -> bool {
    need.iter().zip(most).all(|(&n, most)| n <= most)
}

/// Work and list space required by one chunk of placements.
#[derive(Clone, Copy)]
struct Need {
    item: Item,
    /// How many objects need the chunk. More than one only in a crowd, whose pairs follow each
    /// other.
    objects: u32,
    fades: bool,
    /// Maximum meshlets to reserve per placement.
    meshlets: u32,
}

impl Need {
    fn lengths(&self) -> Lengths {
        let n = u64::from(self.objects) * u64::from(self.item.count);
        [
            n,
            n * u64::from(self.item.groups),
            n * u64::from(self.meshlets),
        ]
    }

    /// Halves the crowd and then the chunk until each piece fits the lists or contains just one
    /// placement. Append the pieces in their original order.
    fn split(mut self, pair: u32, most: Lengths, list: &mut Vec<Self>) {
        self.item.pair = pair;
        let tests = self.lengths()[1] < MOST_TESTS;
        let fits = tests && self.objects as usize <= MOST_ITEMS && fits(self.lengths(), most);
        if fits || self.objects * self.item.count == 1 {
            list.push(self);
            return;
        }
        if self.objects > 1 {
            let half = self.objects / 2;
            let mut rest = self;
            self.objects = half;
            rest.objects -= half;
            self.split(pair, most, list);
            rest.split(pair + half, most, list);
            return;
        }
        let half = self.item.count / 2;
        let mut rest = self;
        self.item.count = half;
        rest.item.first += half;
        rest.item.count -= half;
        self.split(pair, most, list);
        rest.split(pair, most, list);
    }
}

/// Calls `found` for each chunk that might need meshlets and returns the number of calls.
/// Pass how far things may move beyond their bounds, in view units, and the allowed
/// simplification error in pixels. Missing fade, share or limit entries can panic when the
/// corresponding section is visited.
fn needs(
    lens: &Lens,
    (view_from_object, extra): (DMat4, f32),
    threshold: f32,
    object: &Object,
    mut found: impl FnMut(usize, Need),
) -> usize {
    let mut own = Stretch::new(lens, view_from_object);
    let center = view_from_object.transform_point3(DVec3::from(object.center));
    let radius = own.reach(object.center, object.radius);
    if !lens.sees(center.as_vec3(), radius + extra) {
        return 0;
    }
    // Any chunk of a crowd can be anywhere in its sphere.
    let mut everywhere = None;
    let mut objects = 1;
    if let Some(many) = &object.many {
        everywhere = Some((center.as_vec3(), radius));
        own = own.over(many.stretch, many.uneven);
        objects = many.crowd.count;
    }
    let mut count = 0;
    let mut fades = object.fades;
    for section in object.sections {
        let own_fades;
        (own_fades, fades) = fades.split_at(section.chunks.len());
        let share = object.shares[section.part];
        if share == ALL {
            continue;
        }
        let limits = &object.limits[section.mesh];
        for (chunk, &fade) in section.chunks.iter().zip(own_fades) {
            if fade == Fade::All {
                continue;
            }
            let fading = fade == Fade::Some;
            let (center, radius) = everywhere.unwrap_or_else(|| {
                let center = view_from_object.transform_point3(DVec3::from(chunk.center));
                (center.as_vec3(), own.reach(chunk.center, chunk.radius))
            });
            if !lens.sees(center, radius + extra) {
                continue;
            }

            // Bound the distances Pecania could measure for any group in the chunk.
            let mut distances = [1., 1.];
            if lens.perspective {
                let apart = center.distance(lens.eye);
                distances = [0.999 * apart - radius, 1.001 * apart + radius];
                // Above a stretch ratio of 8, Pecania can report much shorter distances.
                // Its estimate varies with viewing angle, up to √3 times the true ratio
                // or 3^(1/4) times our estimate. Allow the full distance range near the cutoff.
                let unequal = chunk.uneven * if own.even { 1.33 } else { 3. * own.ratio };
                if unequal > 7.9 {
                    distances = [0., f32::INFINITY];
                }
                distances = distances.map(|d| d.max(lens.near));
            }

            // Convert the pixel tolerance to mesh units at both distance extremes.
            let error = |distance: f32, stretch: f32| {
                let error = threshold * distance / (lens.scale * stretch);
                if error.is_nan() { 0. } else { error }
            };
            let near = 0.99 * error(distances[0], own.most * chunk.stretch[1]);
            let far = 1.01 * error(distances[1], own.least * chunk.stretch[0]);
            let [near, far] = [near, far.max(near)].map(|e| e.min(MOST_ERROR));
            count += 1;
            found(
                section.mesh,
                Need {
                    item: Item {
                        pair: 0,
                        first: chunk.first,
                        count: chunk.count,
                        share: object.first_share + section.part as u32,
                        fade_out: if fading { section.fade_out } else { 0. },
                        first_group: object.first_group,
                        groups: limits.groups(near),
                        first_vertex: object.first_vertex,
                        batch: 0,
                    },
                    objects,
                    fades: share != 0 || fading,
                    meshlets: limits.meshlets(near, far),
                },
            );
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::view::Frustum;
    use glam::{DMat3, DQuat, Quat};

    fn section(mesh: usize, placements: &[Mat4]) -> Section {
        let sphere = Vec4::new(0., 0., 0., 1.);
        Section {
            mesh,
            part: mesh,
            fade_out: 0.,
            chunks: chunks(placements, 0, sphere),
        }
    }

    fn row(count: usize, z: f32) -> Vec<Mat4> {
        let at = |i| Mat4::from_translation(Vec3::new(i as f32 * 0.001, 0., z));
        (0..count).map(at).collect()
    }

    fn plan(views: &[View], objects: &[Object], most: Lengths) -> Plan {
        let views = views.iter().enumerate();
        Plan::new(views.map(|(v, view)| (v, view, Subset::All)), objects, most)
    }

    fn view(shadow: bool) -> View {
        // A 90-degree perspective view with a near plane at 0.1 and no far limit.
        let clip = Mat4::from_cols(Vec4::X, Vec4::Y, -Vec4::W, 0.1 * Vec4::Z);
        View {
            view_from_world: DMat4::IDENTITY,
            clip_from_view: clip,
            last: None,
            image: Vec2::splat(1000.),
            shadow,
            error_scale: 1.,
        }
    }

    /// Orthographic projection with depth one at 0.1 units and zero at 10 units.
    fn parallel() -> Mat4 {
        let depth = Vec4::new(0., 0., 10. / 9.9, 1.);
        Mat4::from_cols(Vec4::X, Vec4::Y, Vec4::Z / 9.9, depth)
    }

    fn object<'a>(sections: &'a [Section], limits: &'a [Arc<MeshletLimits>]) -> Object<'a> {
        Object {
            row: 0,
            many: None,
            model: 0,
            sections,
            limits,
            center: Vec3::ZERO,
            radius: 1e6,
            world: DMat4::IDENTITY,
            previous: DMat4::IDENTITY,
            shadows: true,
            seen: Seen::ALL,
            error: 1.,
            shares: &[0; 2],
            first_share: 0,
            // Supply one nonfading entry for every possible chunk in these cases.
            fades: &[Fade::None; 200],
            gauge: Gauge::default(),
            movement: Movement::default(),
            seed: 0,
            first_group: 0,
            first_vertex: 0,
        }
    }

    #[test]
    fn parts_that_give_up_every_pixel_need_no_meshlets() {
        let limits = [Arc::default(), Arc::default()];
        let sections = [section(0, &row(1, -5.)), section(1, &row(2, -5.))];
        let shares = |shares: &[u32]| {
            let object = Object {
                shares,
                first_share: 40,
                ..object(&sections, &limits)
            };
            let plan = plan(&[view(false), view(true)], &[object], [1000; 3]);
            let items = plan.items.iter().map(|i| (i.pair, i.count, i.share));
            (items.collect::<Vec<_>>(), plan.pairs.len())
        };
        let both = [(0, 1, 40), (0, 2, 41), (1, 1, 40), (1, 2, 41)];
        assert_eq!(shares(&[0, ALL - 1]), (both.to_vec(), 2));
        assert_eq!(shares(&[ALL, u32::MAX]), (vec![both[1], both[3]], 2));
        assert_eq!(shares(&[ALL, ALL]), (vec![], 0));
    }

    #[test]
    fn views_skip_objects_that_they_are_not_told_to_see() {
        let limits = [Arc::default()];
        let sections = [section(0, &row(1, -5.))];
        let center = Vec4::new(0., 0., -5., 1.);
        let (ahead, behind) = (view(false), view(true));
        let away = View {
            view_from_world: DMat4::from_translation(DVec3::splat(1e9)),
            ..ahead
        };
        // Only the view with number 1 can see the sphere that these are made from.
        let frusta = [&away, &behind, &away].map(Frustum::new);
        let one = Object {
            seen: Seen::new(&frusta, center),
            ..object(&sections, &limits)
        };
        let all = Object {
            row: 1,
            ..object(&sections, &limits)
        };
        // The camera comes last, but keeps its number.
        let views = [(1, &behind), (2, &behind), (0, &ahead)];
        let views = views.map(|(v, view)| (v, view, Subset::All));
        let plan = Plan::new(views, &[one, all], [1000; 3]);
        let mut found: Vec<_> = plan
            .batches
            .iter()
            .flat_map(|batch| {
                let items = batch.items.start as usize..batch.items.end as usize;
                let pairs = plan.items[items].iter().map(|item| item.pair as usize);
                pairs.map(|pair| (batch.view, plan.pairs[pair].row))
            })
            .collect();
        found.sort_unstable();
        assert_eq!(found, [(0, 1), (1, 0), (1, 1), (2, 1)]);
    }

    /// Plans many objects at once and then one by one. The crowd must have room for everything
    /// that any of its objects needs, and may skip only what they all skip.
    #[test]
    fn crowds_cover_what_each_object_needs() {
        let mut seed = 7u32;
        let mut number = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let errors = (0..40).map(|i| 0.5 * 0.8f32.powi(i)).collect();
        let bands = (0..90).map(|i| [0.5 * 0.9f32.powi(i), 0.45 * 0.9f32.powi(i)]);
        let mut limits = MeshletLimits::from_errors(errors, bands, Vec4::W);
        limits.width = 0.3;
        let limits = [Arc::new(limits.clone()), Arc::new(limits)];
        let small = |i: usize| {
            let at = Vec3::new((i % 9) as f32 - 4., (i / 9) as f32 - 5., (i % 5) as f32);
            let turn = Quat::from_rotation_y(i as f32);
            Mat4::from_scale_rotation_translation(Vec3::new(1., 0.6, 1.2), turn, at)
        };
        let sections = [
            section(0, &(0..100).map(small).collect::<Vec<_>>()),
            Section {
                fade_out: 3.,
                ..section(1, &(0..90).map(small).collect::<Vec<_>>())
            },
        ];
        // Encloses all placements.
        let radius = 13.;
        let (mut covered, mut skipped, mut states) = (0, 0, [0; 3]);
        for round in 0..400 {
            let size = [1., 0.05, 12.][round % 3];
            let odd = [0., 0.4, 0.9][round / 3 % 3];
            let count = 5;
            let middle = 200. * Vec3::new(number() - 0.5, number() - 0.5, -8. * number().powi(3));
            let worlds = (0..count).map(|_| {
                let mut point = || Vec3::new(number(), number(), number());
                let scale = size * (Vec3::ONE - odd * point()) * Vec3::new(-1., 1., 1.);
                let turn = Quat::from_scaled_axis(5. * point());
                Mat4::from_scale_rotation_translation(scale, turn, middle + 20. * point())
            });
            let worlds: Vec<_> = worlds.collect();

            // The least and the most that each one stretches anything.
            let ends = worlds.iter().map(|world| {
                let linear = Mat3A::from_mat4(*world);
                [
                    stretch(linear.inverse().transpose()).recip(),
                    stretch(linear),
                ]
            });
            let ends: Vec<_> = ends.collect();
            let many = Many {
                crowd: Crowd {
                    first: 0,
                    count: count as u32,
                },
                stretch: [
                    ends.iter().map(|own| own[0]).fold(f32::INFINITY, f32::min),
                    ends.iter().map(|own| own[1]).fold(0., f32::max),
                ],
                uneven: ends.iter().map(|own| own[1] / own[0]).fold(1., f32::max),
            };
            let centers = || worlds.iter().map(|world| world.w_axis.truncate());
            let center = centers().sum::<Vec3>() / count as f32;
            let away = centers().map(|own| own.distance(center)).fold(0., f32::max);
            let around = 1.001 * (away + many.stretch[1] * radius);

            let mut camera = view(false);
            camera.view_from_world = DMat4::from_rotation_x(0.3 * f64::from(number()));
            let shadow = View {
                clip_from_view: parallel() * Mat4::from_scale(Vec3::splat(0.02)),
                ..view(true)
            };
            let fader = |world, many| Fader {
                sections: &sections,
                limits: &limits,
                world,
                fading: true,
                many,
            };
            let faders = worlds.iter().map(|world| fader(world.as_dmat4(), None));
            let whole = fader(DMat4::IDENTITY, Some((many, center, around)));
            let fades = Fades::new(&camera, 1., faders.chain([whole]));
            let (_, all) = fades.of(count);
            for state in all {
                states[*state as usize] += 1;
            }

            let movement = Movement::new([0., 3.][round % 2]);
            for view in [&camera, &shadow] {
                let lens = Lens::new(view);
                let find = |object: &Object| {
                    let place = view.view_from_world * object.world;
                    let extra = 1.001 * object.movement.furthest();
                    let mut found = BTreeMap::new();
                    needs(&lens, (place, extra), 1., object, |mesh, need| {
                        found.insert((mesh, need.item.first), need);
                    });
                    found
                };
                let crowd = find(&Object {
                    many: Some(many),
                    center,
                    radius: around,
                    fades: all,
                    movement,
                    ..object(&sections, &limits)
                });
                assert!(crowd.values().all(|need| need.objects == count as u32));
                for (i, world) in worlds.iter().enumerate() {
                    let (_, own) = fades.of(i);
                    for (whole, own) in all.iter().zip(own) {
                        assert!(*whole == Fade::Some || whole == own);
                    }
                    let single = find(&Object {
                        world: world.as_dmat4(),
                        radius,
                        fades: own,
                        movement,
                        ..object(&sections, &limits)
                    });
                    skipped += crowd.len() - single.len();
                    for (chunk, need) in single {
                        let whole = crowd.get(&chunk).expect("a crowd needs all chunks");
                        assert_eq!(whole.item.count, need.item.count);
                        assert!(whole.item.groups >= need.item.groups);
                        assert!(whole.meshlets >= need.meshlets);
                        assert!(whole.fades || !need.fades);
                        covered += 1;
                    }
                }
            }
        }
        eprintln!("{covered} chunks, {skipped} more for crowds, {states:?} fades");
        assert!(covered > 1000 && states.iter().all(|&count| count > 20));
    }

    #[test]
    fn copies_that_fade_are_drawn_apart() {
        let limits = [Arc::default()];
        let sections = [section(0, &row(1, -5.))];
        let objects = [[0], [u32::MAX], [0]];
        let objects = objects.each_ref().map(|shares| Object {
            shares,
            ..object(&sections, &limits)
        });
        let plan = plan(&[view(false)], &objects, [1000; 3]);
        let batches = plan.batches.iter().map(|b| (b.fades, b.items.len()));
        assert_eq!(batches.collect::<Vec<_>>(), [(false, 2), (true, 1)]);
    }

    #[test]
    fn small_placements_fade_out_and_are_then_left_out() {
        // The placement covers 50 / z pixels. It starts fading at 2.42 pixels (20.7 units),
        // reaches half visibility at 2 pixels (25 units) and vanishes at 1.58 pixels (31.6 units).
        let mut limits = MeshletLimits::from_errors(vec![], [], Vec4::new(0., 0., 0., 0.1));
        limits.width = 0.1;
        let limits = [Arc::new(limits)];
        let world = DMat4::from_scale(DVec3::splat(0.5));
        let found = |z: f32, camera: View, fade_out: f32| {
            // Double the placement's size and distance to cancel the object's half scale.
            let placement = Mat4::from_translation(Vec3::new(0., 0., -2. * z))
                * Mat4::from_scale(Vec3::splat(2.));
            let sections = [
                section(1, &row(65, -5.)),
                Section {
                    fade_out: 2.,
                    chunks: chunks(&[placement], 0, limits[0].sphere),
                    ..section(0, &[])
                },
            ];
            let lens = Lens::new(&camera);
            let gauge = Gauge::new(&camera, &lens, world, fade_out);
            let mut fades = vec![];
            let both = [limits[0].clone(), limits[0].clone()];
            let place = (world, None);
            gauge.fades((&camera, &lens), place, &sections, &both, &mut fades);
            assert_eq!(fades[..2], [Fade::None; 2]);
            let object = Object {
                fades: &fades,
                gauge,
                world,
                ..object(&sections, &both)
            };

            // Shadows must follow the camera's fade even at a different projection scale.
            let shadow = View {
                clip_from_view: parallel() * Mat4::from_scale(Vec3::splat(0.001)),
                ..view(true)
            };
            let plan = plan(&[camera, shadow], &[object], [1000; 3]);
            let mut own = [None; 2];
            for batch in plan.batches.iter().filter(|b| b.mesh == 0) {
                let items = &plan.items[batch.items.start as usize..batch.items.end as usize];
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].fade_out, if batch.fades { 2. } else { 0. });
                own[batch.view] = Some(batch.fades);
            }
            assert_eq!(own[0], own[1], "{z}");
            own[0]
        };
        for (z, fades) in [
            (5., Some(false)),
            (20., Some(false)),
            (21., Some(true)),
            (31., Some(true)),
            (33., None),
        ] {
            assert_eq!(found(z, view(false), 1.), fades, "{z}");
        }
        // Doubling either the error scale or the fade width halves the fade distance.
        let coarse = View {
            error_scale: 2.,
            ..view(false)
        };
        for (camera, fade_out) in [(coarse, 1.), (view(false), 2.)] {
            assert_eq!(found(9., camera, fade_out), Some(false));
            assert_eq!(found(12., camera, fade_out), Some(true));
            assert_eq!(found(17., camera, fade_out), None);
        }
        // At the minimum fade width the placement remains visible even at 1,000 units.
        assert_eq!(found(1000., view(false), 1e-6), Some(false));
    }

    #[test]
    fn chunks_enclose_every_placement() {
        let sphere = Vec4::new(3., -1., 2., 1.5);
        let placements: Vec<_> = (0..150)
            .map(|i| {
                let i = i as f32;
                let turn = Quat::from_scaled_axis(Vec3::new(i, 2. * i, 3.));
                let scale = Vec3::new(1. + i % 3., 0.5, -2.);
                Mat4::from_scale_rotation_translation(scale, turn, Vec3::new(i, -i, i % 7.))
            })
            .collect();
        let chunks = chunks(&placements, 40, sphere);
        let sizes: Vec<_> = chunks.iter().map(|c| (c.first, c.count)).collect();
        assert_eq!(sizes, [(40, 64), (104, 64), (168, 22)]);

        let directions = || (0..40).map(|k| Quat::from_rotation_y(k as f32) * Vec3::X);
        for (chunk, own) in chunks.iter().zip(placements.chunks(CHUNK)) {
            for m in own {
                for d in directions() {
                    let p = m.transform_point3(sphere.truncate() + sphere.w * d);
                    assert!(p.distance(chunk.center) <= chunk.radius);
                    let length = m.transform_vector3(d).length();
                    assert!(length <= chunk.stretch[1] * 1.0001);
                }
            }
        }
        // The largest scale ratio is 3 along X divided by 0.5 along Y.
        assert!((chunks[0].uneven - 6.).abs() < 1e-3);
        assert!((chunks[0].stretch[0] - 2.).abs() < 1e-3);
        assert!((chunks[0].stretch[1] - 3.).abs() < 1e-3);
    }

    #[test]
    fn only_shadows_keep_what_is_behind_the_view() {
        let limits = [Arc::default()];
        for (z, seen) in [
            (-5., [true, true]),
            (5., [false, true]),
            (0.5, [true, true]),
        ] {
            let sections = [section(0, &row(1, z))];
            let clip = parallel();
            let counts = [false, true].map(|shadow| {
                let view = View {
                    clip_from_view: clip,
                    ..view(shadow)
                };
                let plan = plan(&[view], &[object(&sections, &limits)], [1000; 3]);
                plan.items.len()
            });
            assert_eq!(counts, seen.map(usize::from), "{z}");
        }
        // Shadow maps still reject placements outside the side planes.
        let aside = Mat4::from_translation(Vec3::new(3., 0., -5.));
        let sections = [section(0, &[aside])];
        let clip = parallel();
        let view = View {
            clip_from_view: clip,
            ..view(true)
        };
        let plan = plan(&[view], &[object(&sections, &limits)], [1000; 3]);
        assert!(plan.items.is_empty() && plan.pairs.is_empty() && plan.rounds.is_empty());
    }

    #[test]
    fn things_that_move_into_view_are_kept() {
        // The view's side goes through x = 10 at 45 degrees. The placement's centre is 3.95 units
        // from it, and its radius is 1, so it lies 2.95 units outside.
        let aside = Mat4::from_translation(Vec3::new(10. + 3.95 * 2f32.sqrt(), 0., -10.));
        let limits = [Arc::default()];
        let sections = [section(0, &[aside])];
        for (reach, strength, seen) in [
            (0., 1., false),
            (2.9, 1., false),
            (3., 1., true),
            (6., 0.45, false),
            (6., 0.55, true),
            (6., 0., false),
            (-6., 1., false),
            (f32::NAN, 1., false),
            (f32::INFINITY, 1., false),
        ] {
            let object = Object {
                radius: 1.,
                center: aside.w_axis.truncate(),
                movement: Movement {
                    reach,
                    strengths: [strength, 1.],
                },
                ..object(&sections, &limits)
            };
            // The reach is in world units, whatever the scale of the camera.
            for scale in [0.5, 1., 2.] {
                let mut view = view(false);
                view.view_from_world = DMat4::from_scale(DVec3::splat(scale));
                let plan = plan(&[view], std::slice::from_ref(&object), [1000; 3]);
                let found = plan.items.len();
                assert_eq!(found, usize::from(seen), "{reach} {strength} {scale}");
            }
        }
    }

    #[test]
    fn moving_objects_are_drawn_last_and_can_be_drawn_alone() {
        let limits = [Arc::default()];
        let sections = [section(0, &row(1, -5.))];
        let object = |row, reach, strength| Object {
            row,
            movement: Movement {
                reach,
                strengths: [strength, 1.],
            },
            ..object(&sections, &limits)
        };
        // Only the first and the last object move.
        let objects = [
            object(0, 1., 1.),
            object(1, 0., 1.),
            object(2, 1., 0.),
            object(3, 1., 0.5),
        ];
        let views = [view(true), view(true)];
        let views = [
            (0, &views[0], Subset::All),
            (1, &views[1], Subset::Moving),
            (2, &views[1], Subset::Still),
        ];
        let plan = Plan::new(views, &objects, [1000; 3]);
        let batches = plan.batches.iter().map(|b| {
            let items = &plan.items[b.items.start as usize..b.items.end as usize];
            let objects = items.iter().map(|i| plan.pairs[i.pair as usize].row);
            (b.view, b.moves, objects.collect::<Vec<_>>())
        });
        let expected = [
            (0, false, vec![1, 2]),
            (0, true, vec![0, 3]),
            (1, true, vec![0, 3]),
            (2, false, vec![1, 2]),
        ];
        assert_eq!(batches.collect::<Vec<_>>(), expected);
    }

    #[test]
    fn small_lists_split_the_work_without_losing_any() {
        // Each placement needs five group tests and seven meshlet entries.
        let limits = MeshletLimits::from_errors(vec![f32::MAX; 5], [[f32::MAX, 0.]; 7], Vec4::W);
        let limits = [Arc::new(limits.clone()), Arc::new(limits)];
        let sections = [section(0, &row(200, -5.)), section(1, &row(3, -5.))];
        let objects = [object(&sections, &limits), object(&sections, &limits)];
        let views = [view(false), view(true)];
        for most in [[u64::MAX; 3], [64, 5000, 5000], [10, 60, 60], [1, 1, 1]] {
            let plan = plan(&views, &objects, most);
            assert_eq!(plan.pairs.len(), 4);

            // Check that each object and view pair includes every placement exactly once.
            let mut all = vec![];
            for (row, batch) in plan.batches.iter().enumerate() {
                let mut own = [0; 3];
                for i in batch.items.clone() {
                    let item = plan.items[i as usize];
                    assert_eq!(item.batch as usize, row);
                    let placements = item.first..item.first + item.count;
                    all.extend(placements.map(|p| (batch.view, batch.mesh, item.pair, p)));
                    let n = u64::from(item.count);
                    own = add(own, [n, 5 * n, 7 * n]);
                }
                assert_eq!(batch.most, own);
                assert_eq!(batch.tests, 5);
            }
            assert_eq!(all.len(), 2 * 2 * 203);
            all.sort_unstable();
            all.dedup();
            assert_eq!(all.len(), 2 * 2 * 203);

            // Within a round, batches must fit consecutively without gaps or overlaps.
            let batches = plan.rounds.iter().flat_map(Range::clone);
            assert!(batches.eq(0..plan.batches.len()));
            for round in &plan.rounds {
                let mut next = [0; 3];
                for batch in &plan.batches[round.clone()] {
                    assert_eq!(batch.first, next);
                    next = add(next, batch.most);
                }
                assert!(fits(next, most) || round.len() == 1);
                assert!(fits(next, plan.lengths));
            }
        }
        let whole = plan(&views, &objects, [u64::MAX; 3]);
        assert_eq!((whole.batches.len(), whole.rounds.len()), (4, 1));
    }

    #[test]
    fn one_near_placement_does_not_make_far_ones_test_everything() {
        // Nearby copies need every group. At 10,000 units only the first group matters.
        let mut errors = vec![0.01; 10_000];
        errors[0] = f32::MAX;
        let limits = [Arc::new(MeshletLimits::from_errors(
            errors,
            [[f32::MAX, 0.]],
            Vec4::W,
        ))];
        let mut placements = row(10_048, -1e4);
        // Move eight evenly spaced chunks close to the camera.
        for own in placements.chunks_mut(CHUNK).skip(3).step_by(20) {
            own.iter_mut()
                .for_each(|m| m.w_axis = Vec4::new(0., 0., -2., 1.));
        }
        let sections = [section(0, &placements)];
        let plan = plan(&[view(false)], &[object(&sections, &limits)], [1 << 40; 3]);
        let placed: u64 = plan.batches.iter().map(|b| b.most[0]).sum();
        let tests: u64 = plan
            .batches
            .iter()
            .map(|b| b.most[0] * u64::from(b.tests))
            .sum();
        assert_eq!(placed, 10_048);
        assert!((5_120_000..5_500_000).contains(&tests), "{tests}");
        assert_eq!(plan.batches.len(), 2);
    }

    #[test]
    fn a_round_starts_no_more_batches_than_a_device_allows() {
        let batch = Batch {
            view: 0,
            model: 0,
            mesh: 0,
            fades: false,
            moves: false,
            items: 0..1,
            most_count: 1,
            jobs: 0..0,
            tests: 1,
            first: [0; 3],
            most: [1; 3],
        };
        let mut plan = Plan {
            items: vec![Item::zeroed()],
            ..Default::default()
        };
        plan.arrange(vec![batch; 70_000], [1 << 40; 3]);
        assert_eq!(plan.rounds, [0..65_535, 65_535..70_000]);
        assert_eq!(plan.batches[65_535].first, [0; 3]);
        assert_eq!(plan.lengths, [65_535; 3]);
    }

    /// Computes pixels per unit of mesh error using Pecania's `meshlet_view` and
    /// `view_error` formulas in double precision. Assumes a 1,000-pixel-wide view
    /// spanning 90 degrees with the near plane 0.1 units from `eye`.
    fn pecania_error(view_from_mesh: DMat4, eye: DVec3, sphere: (DVec3, f64)) -> f64 {
        let longest = |m: DMat3| {
            let squares = m.transpose() * m;
            let sum = |v: DVec3| v.abs().element_sum();
            let sums = [squares.x_axis, squares.y_axis, squares.z_axis].map(sum);
            sums.into_iter().fold(0., f64::max).sqrt()
        };
        let mut axes = DMat3::from_mat4(view_from_mesh);
        let stretch = longest(axes);
        let shortest = 1. / longest(axes.inverse());
        if stretch > 8. * shortest {
            axes = DMat3::from_diagonal(DVec3::splat(shortest));
        }
        let eye = view_from_mesh.inverse().transform_point3(eye);
        let apart = (axes * (sphere.0 - eye)).length();
        500. * stretch / (apart - stretch * sphere.1).max(0.1)
    }

    #[test]
    fn limits_allow_for_everything_pecania_picks() {
        let mut state = 1u64;
        let mut random = || {
            // Use a repeatable sequence of transforms.
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut seen, mut replaced) = (0, 0);
        for case in 0..40_000 {
            let mut turn = || {
                let v = [random(), random(), random()].map(|x| (x - 0.5) * 12.);
                DQuat::from_scaled_axis(v.into())
            };
            let turns = [turn(), turn(), turn(), turn()];
            let mut sizes = |most: f64| {
                let size = [random(), random(), random()].map(|x| most.powf(x - 0.5));
                DVec3::from(size)
            };
            // Scale half the objects uniformly and mirror every third placement.
            let object_size = match case % 2 {
                0 => DVec3::splat(sizes(4.).x),
                _ => sizes(2.5),
            };
            let mut placement_size = sizes(9.);
            placement_size.x *= if case % 3 == 0 { -1. } else { 1. };
            let mut within = |far: f64| {
                let v = [random(), random(), random()].map(|x| (2. * x - 1.) * far);
                DVec3::from(v)
            };
            let mesh = Vec4::new(0.3, -0.2, 0.1, 1.);
            let mut own =
                DMat4::from_scale_rotation_translation(placement_size, turns[0], within(2.));
            let mut world = DMat4::from_rotation_translation(turns[1], within(12.))
                * DMat4::from_scale(object_size)
                * DMat4::from_quat(turns[2]);
            let camera = DMat4::from_quat(turns[3]);
            // Move the object origin far away while keeping its placement near the camera.
            if case % 5 == 0 {
                let away = within(1e5);
                let back = DMat3::from_mat4(world).inverse() * away;
                world.w_axis += away.extend(0.);
                own.w_axis -= back.extend(0.);
            }
            // Vary the projection's rotation, reflection and eye position.
            let eye = match case % 7 {
                0 => within(60.),
                _ => DVec3::ZERO,
            };
            let mut roll = DMat4::from_rotation_z(random() * 6.);
            roll.x_axis *= if case % 11 == 0 { -1. } else { 1. };
            let clip = roll * view(false).clip_from_view.as_dmat4() * DMat4::from_translation(-eye);

            let sections = [Section {
                mesh: 0,
                part: 0,
                fade_out: 0.,
                chunks: chunks(&[own.as_mat4()], 0, mesh),
            }];
            let view = View {
                view_from_world: camera,
                clip_from_view: clip.as_mat4(),
                ..view(false)
            };
            let lens = Lens::new(&view);
            let view_from_object = DMat4::from_translation(eye) * camera * world;
            // Keep the entire group sphere inside the mesh sphere.
            let radius = random();
            let direction = turns[1] * DVec3::X;
            let place = mesh.truncate().as_dvec3() + direction * (1. - radius) * random();
            // Match the shader's single-precision matrix product before measuring error.
            let view_from_mesh = (view_from_object.as_mat4() * own.as_mat4()).as_dmat4();
            let pixels = pecania_error(view_from_mesh, eye, (place, radius));

            // Choose errors just above and below the one-pixel threshold.
            let threshold = 1.;
            let (over, under) = (1.0001 / pixels, 0.9999 / pixels);
            let make = |group: f64, meshlet: [f64; 2]| {
                let meshlet = meshlet.map(|e| e as f32);
                let limits = MeshletLimits::from_errors(vec![group as f32], [meshlet], mesh);
                [Arc::new(limits)]
            };
            let need = |limits: &[Arc<MeshletLimits>]| {
                let object = object(&sections, limits);
                let mut found = None;
                needs(
                    &lens,
                    (view_from_object, 0.),
                    threshold,
                    &object,
                    |_, need| {
                        found = Some((need.item.groups, need.meshlets));
                    },
                );
                found
            };
            // Reserve a group test and a meshlet for the error above the threshold.
            if let Some(found) = need(&make(over, [over, 0.])) {
                assert_eq!(found, (1, 1), "case {case}");
                seen += 1;
            }
            // Also reserve space for a meshlet simplified from a group below the threshold.
            if let Some((_, meshlets)) = need(&make(1e30, [1e30, under])) {
                assert_eq!(meshlets, 1, "case {case}");
                replaced += 1;
            }
        }
        assert!(seen > 5_000 && seen == replaced, "{seen}, {replaced}");
    }

    #[test]
    fn a_distant_object_can_have_a_tiny_copy_near_the_camera() {
        // Large, opposite translations nearly cancel. The shader can lose enough
        // precision to shift this tiny copy relative to the CPU's estimate.
        let mesh = Vec4::new(0., 0., 0., 0.002);
        for step in 0..200 {
            let camera = 0.0001 * f64::from(step);
            let own = Mat4::from_translation(Vec3::new(0., 0., 99_999.875));
            let sections = [Section {
                mesh: 0,
                part: 0,
                fade_out: 0.,
                chunks: chunks(&[own], 0, mesh),
            }];
            let view_from_object = DMat4::from_translation(DVec3::new(0., 0., -1e5 - camera));
            let view_from_mesh = (view_from_object.as_mat4() * own).as_dmat4();
            let pixels = pecania_error(view_from_mesh, DVec3::ZERO, (DVec3::ZERO, 0.0019));
            let over = (1.0001 / pixels) as f32;
            let limits = MeshletLimits::from_errors(vec![over], [[over, 0.]], mesh);
            let limits = [Arc::new(limits)];
            let mut found = None;
            let object = object(&sections, &limits);
            needs(
                &Lens::new(&view(false)),
                (view_from_object, 0.),
                1.,
                &object,
                |_, need| {
                    found = Some((need.item.groups, need.meshlets));
                },
            );
            assert_eq!(found, Some((1, 1)), "{camera}");
        }
    }

    #[test]
    fn a_mesh_can_be_far_from_its_own_origin() {
        let mesh = Vec4::new(0., 0., 1e5, 0.0521);
        for step in 0..200 {
            let camera = -0.155 - 0.0001 * f64::from(step);
            let own = Mat4::from_translation(Vec3::new(0., 0., -1e5));
            let sections = [Section {
                mesh: 0,
                part: 0,
                fade_out: 0.,
                chunks: chunks(&[own], 0, mesh),
            }];
            let view_from_object = DMat4::from_translation(DVec3::new(0., 0., camera));
            let view_from_mesh = (view_from_object.as_mat4() * own).as_dmat4();
            let sphere = (DVec3::new(0., 0., 1e5), 0.052);
            let over = (1.0001 / pecania_error(view_from_mesh, DVec3::ZERO, sphere)) as f32;
            let limits = MeshletLimits::from_errors(vec![over], [[over, 0.]], mesh);
            let limits = [Arc::new(limits)];
            let mut found = None;
            let object = object(&sections, &limits);
            let lens = Lens::new(&view(false));
            needs(&lens, (view_from_object, 0.), 1., &object, |_, need| {
                found = Some((need.item.groups, need.meshlets));
            });
            assert_eq!(found, Some((1, 1)), "{camera}");
        }
    }
}

/// Objects that all draw the same, so the CPU handles them as one. A list on the GPU has the
/// number of each one's object row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crowd {
    /// Where they start in the list.
    pub first: u32,
    pub count: u32,
}

/// The most objects of a [`Crowd`] that one shader workgroup handles.
pub const SPREAD: u32 = 64;

impl Crowd {
    /// Splits the crowd into pieces for one workgroup each. Returns how many objects come before
    /// each piece too.
    pub fn split(self) -> impl Iterator<Item = (u32, Self)> {
        let starts = (0..self.count).step_by(SPREAD as usize);
        starts.map(move |start| {
            let own = Self {
                first: self.first + start,
                count: SPREAD.min(self.count - start),
            };
            (start, own)
        })
    }
}

/// Upper bounds for sizing a view's draw lists before the GPU selects meshlets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshletLimits {
    /// The error of each group, largest first.
    groups: Vec<f32>,
    /// Errors after one more simplification per meshlet, sorted smallest first.
    own: Vec<f32>,
    /// Current meshlet errors, sorted smallest first.
    source: Vec<f32>,
    /// Bounding sphere of all groups, with centre in xyz and radius in w.
    pub sphere: glam::Vec4,
    /// Estimated width in mesh units, equal to the square root of a quarter of the original
    /// surface area. A thin twig can have a much smaller width than its bounding diameter.
    pub width: f32,
}

impl MeshletLimits {
    /// Pass one error per group and one `[group_error, source_error]` pair per meshlet.
    /// Use `f32::MAX` for a group with no simpler replacement and zero for the source
    /// error of an original meshlet. Supply the bounding sphere as `[x, y, z, radius]`.
    /// This constructor sets [`Self::width`] to zero.
    pub fn from_errors(
        mut groups: Vec<f32>,
        meshlets: impl IntoIterator<Item = [f32; 2]>,
        sphere: glam::Vec4,
    ) -> Self {
        let (mut own, mut source): (Vec<_>, Vec<_>) =
            meshlets.into_iter().map(|[a, b]| (a, b)).unzip();
        groups.sort_by(|a, b| b.total_cmp(a));
        own.sort_by(f32::total_cmp);
        source.sort_by(f32::total_cmp);
        Self {
            groups,
            own,
            source,
            sphere,
            width: 0.,
        }
    }

    /// Returns how many groups have a larger error than `error`. They come first in
    /// the order used for selection.
    pub fn groups(&self, error: f32) -> u32 {
        self.groups.partition_point(|&e| e > error) as u32
    }

    /// Upper bound on the meshlets drawn for one placement. Pass the maximum acceptable
    /// errors at its nearest and farthest points, with `near <= far`.
    pub fn meshlets(&self, near: f32, far: f32) -> u32 {
        // Exclude meshlets that are too detailed even up close or too coarse even at the
        // far end. These sets are disjoint because source error cannot exceed group error.
        let detailed = self.own.partition_point(|&e| e <= near);
        let simple = self.source.len() - self.source.partition_point(|&e| e <= far);
        self.own.len().saturating_sub(detailed + simple) as u32
    }
}

/// What a part wants to load.
pub struct Choice {
    /// The level that the views want, if any view shows the part.
    pub want: Option<usize>,
    /// The finest level that can be loaded at all.
    pub finest: usize,
    /// Bytes of each level, finest first, without the one that is always loaded.
    pub sizes: Vec<u64>,
}

/// Picks levels to load into `room` bytes. Returns indices into `parts` with their levels, the
/// most urgent first.
///
/// A part gets its levels from coarse to fine. The next one goes to the part whose voxels would
/// otherwise be the furthest from the size it wants, or to the first of several such parts. The
/// result never depends on what is loaded already, so loading can't make it change.
pub fn choose(parts: &[Choice], mut room: u64) -> Vec<(usize, usize)> {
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

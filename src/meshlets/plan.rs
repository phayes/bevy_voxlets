//! Decides which placements each view tests, and how long its lists must be.
use bevy::math::{DMat3, DMat4, DVec3, Mat3A, Mat4, Vec2, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use std::{collections::BTreeMap, ops::Range, sync::Arc};
use voxlets_model::MeshletLimits;

/// Placements in one chunk. The shader handles a chunk with one workgroup.
pub(super) const CHUNK: usize = 64;
/// Workgroups that can start with one call.
const MOST_ITEMS: usize = 65535;
/// Tests of a placement and a group in one batch, so that they can be counted in 32 bits
/// and started with one call.
const MOST_TESTS: u64 = 1 << 31;
/// Tests in one batch that no placement asked for. Every placement in a batch gets as many
/// tests as the one that needs the most.
const MOST_WASTED: u64 = 1 << 18;
/// The largest error to accept. From 1e30 on, an error means that there is nothing simpler
/// to draw.
const MOST_ERROR: f32 = 1e30f32.next_down();
/// How much the width of a placement varies while it fades out, as a part of the width
/// halfway. The same as in `pick.wesl`.
const FADE: f32 = 0.42;
/// The shortest distance at which to measure a placement. The same as in `pick.wesl`.
const NEAREST: f32 = 1e-5;
/// The voxels' share of a part that is all voxels.
pub(super) const ALL: u32 = 65535;

/// Placements near each other, which are ruled out or passed on together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Chunk {
    /// The first placement in the model's list.
    pub first: u32,
    pub count: u32,
    /// Encloses every placement, in the object's space.
    pub center: Vec3,
    pub radius: f32,
    /// The least and most any of its placements stretches a mesh.
    pub stretch: [f32; 2],
    /// The most unequally any of its placements stretches a mesh.
    pub uneven: f32,
}

/// The placements of one mesh in one part.
#[derive(Clone, Debug)]
pub(super) struct Section {
    /// Position in the model's list of meshes.
    pub mesh: usize,
    /// Position in the model's list of parts.
    pub part: usize,
    /// How wide a placement looks in pixels when half of it has faded out, or zero if it
    /// never fades. Must be zero if the part also has voxels.
    pub fade_out: f32,
    pub chunks: Vec<Chunk>,
}

/// Returns an upper limit on how much a matrix stretches a vector. It is exact when the
/// columns are at right angles. Pecania's shaders use the same formula.
pub(super) fn stretch(m: Mat3A) -> f32 {
    let squares = m.transpose() * m;
    let sum = |v: bevy::math::Vec3A| v.abs().element_sum();
    let most = sum(squares.x_axis)
        .max(sum(squares.y_axis))
        .max(sum(squares.z_axis));
    most.sqrt()
}

/// Returns the ratio between the most and least a matrix stretches a vector, or more.
fn uneven(m: Mat3A) -> f32 {
    // The transpose has the same stretch, and is exact when the columns are at right angles.
    stretch(m) * stretch(m.inverse().transpose())
}

/// Divides placements of a mesh into chunks. `placements` become the rows from `first` on.
/// `sphere` encloses the mesh.
pub(super) fn chunks(placements: &[Mat4], first: u32, sphere: Vec4) -> Vec<Chunk> {
    let starts = (first..).step_by(CHUNK);
    let chunks = starts.zip(placements.chunks(CHUNK));
    let chunk = |(first, own): (u32, &[Mat4])| {
        // Start with the box around every centre, then reach out to each whole sphere.
        let centers = own.iter().map(|m| m.transform_point3(sphere.truncate()));
        let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (low, high) = centers
            .clone()
            .fold(start, |(a, b), p| (a.min(p), b.max(p)));
        let center = 0.5 * (low + high);
        let linear = || own.iter().map(|m| Mat3A::from_mat4(*m));
        let reach = centers.zip(linear());
        let reach = reach.map(|(p, m)| p.distance(center) + stretch(m) * sphere.w);
        // Leave room for rounding, which grows when the mesh is far from its own origin.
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

/// A camera or shadow map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct View {
    pub view_from_world: DMat4,
    pub clip_from_view: Mat4,
    /// Both matrices for the last frame, if the view has one. They help to guess what is
    /// hidden, and nothing goes missing if they are wrong.
    pub last: Option<(DMat4, Mat4)>,
    /// In pixels.
    pub image: Vec2,
    pub shadow: bool,
    /// Multiplies the error that each object accepts.
    pub error_scale: f32,
}

/// A model placed in the world.
#[derive(Clone, Debug)]
pub(super) struct Object<'a> {
    /// Position in the frame's list of models.
    pub model: usize,
    pub sections: &'a [Section],
    /// For each mesh of the model.
    pub limits: &'a [Arc<MeshletLimits>],
    /// Encloses every section, in the object's space.
    pub center: Vec3,
    pub radius: f32,
    pub world: DMat4,
    /// Where it was in the last frame.
    pub previous: DMat4,
    pub shadows: bool,
    /// The largest error to accept, in pixels.
    pub error: f32,
    /// The voxels' share of each part, if it is already known. The meshlets of a part that
    /// is all voxels are left out.
    pub shares: &'a [u32],
    /// Where the GPU keeps the first of those shares.
    pub first_share: u32,
    /// Which placements are too small to draw, from [`Gauge::fades`].
    pub fades: &'a [Fade],
    pub gauge: Gauge,
    pub seed: u32,
    /// Where its rows start in the model's list of groups to test, and in its vertices. Zero
    /// unless several objects share those.
    pub first_group: u32,
    pub first_vertex: u32,
}

/// How much of a chunk has faded out for being too small.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fade {
    None,
    /// Some placements may have started to fade.
    Some,
    All,
}

/// Measures how large the placements of an object look to a camera. Its shadow maps use the
/// same measure, so that nothing in the image loses its shadow. Matches `Gauge` in
/// `drawing.wesl`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Gauge {
    /// Where the camera is, in the object's space. The last number is zero if its rays are
    /// parallel.
    eye: Vec4,
    /// Pixels per unit, at a distance of one for a perspective camera. Less if everything
    /// should fade out sooner.
    scale: f32,
    pad: [f32; 3],
}

impl Gauge {
    /// `fade_out` multiplies the width at which placements fade out. It must be above zero.
    pub fn new(camera: &View, lens: &Lens, world: DMat4, fade_out: f32) -> Self {
        let object_from_view = (camera.view_from_world * world).inverse();
        let eye = object_from_view.transform_point3(lens.eye.as_dvec3());
        Self {
            eye: eye.as_vec3().extend(lens.perspective.into()),
            scale: lens.scale / (camera.error_scale * fade_out),
            pad: [0.; 3],
        }
    }

    /// Returns how much of a single mesh has faded out, from 0 to [`ALL`]. The object must not
    /// be stretched. `center` and `width` are the mesh's, and it looks `halfway` pixels wide when
    /// half of it is gone. The same as `faded` in `pick.wesl`.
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

    /// Adds how much of each chunk has faded out, for every section in turn. `limits` has a
    /// row for every mesh.
    pub fn fades(
        &self,
        (camera, lens): (&View, &Lens),
        world: DMat4,
        sections: &[Section],
        limits: &[Arc<MeshletLimits>],
        fades: &mut Vec<Fade>,
    ) {
        let view_from_object = camera.view_from_world * world;
        let own = Stretch::new(lens, view_from_object);
        for section in sections {
            let halfway = section.fade_out;
            if halfway <= 0. {
                fades.extend(section.chunks.iter().map(|_| Fade::None));
                continue;
            }
            let scale = limits[section.mesh].width * self.scale;
            fades.extend(section.chunks.iter().map(|chunk| {
                let mut distances = [1., 1.];
                if lens.perspective {
                    let center = view_from_object.transform_point3(chunk.center.as_dvec3());
                    let apart = center.as_vec3().distance(lens.eye);
                    let radius = own.reach(chunk.center, chunk.radius);
                    distances = [0.999 * apart - radius, 1.001 * apart + radius];
                    distances = distances.map(|d| d.max(NEAREST));
                }
                let most = 1.01 * scale * own.most * chunk.stretch[1] / distances[0];
                let least = 0.99 * scale * own.least * chunk.stretch[0] / distances[1];
                if most <= halfway * (1. - 0.5 * FADE) {
                    Fade::All
                } else if least >= halfway * (1. + 0.5 * FADE) {
                    Fade::None
                } else {
                    Fade::Some
                }
            }));
        }
    }
}

/// Matches `Pair` in `drawing.wesl`.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Pair {
    view_from_object: Mat4,
    last_clip_from_object: Mat4,
    threshold: f32,
    /// The object's place in the list that the plan was made from.
    pub object: u32,
    seed: u32,
    first_share: u32,
    gauge: Gauge,
}

/// Matches `Item` in `drawing.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Item {
    pub pair: u32,
    pub first: u32,
    pub count: u32,
    /// Where the GPU keeps the voxels' share of the part.
    pub share: u32,
    pub fade_out: f32,
    pub first_group: u32,
    /// Groups to test for each placement.
    pub groups: u32,
    pub first_vertex: u32,
}

/// Lengths of the three lists: placements in view, groups to look into and meshlets to draw.
pub(super) type Lengths = [u64; 3];

/// One mesh in one view.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Batch {
    pub view: usize,
    pub model: usize,
    pub mesh: usize,
    /// Whether some of its pixels may be left out, for voxels or because it is fading out.
    pub fades: bool,
    pub items: Range<u32>,
    /// The most groups that any of its placements tests.
    pub tests: u32,
    /// Where its part of each list starts, and how much it can need.
    pub first: Lengths,
    pub most: Lengths,
}

/// How a view makes its image.
#[derive(Clone, Copy, Debug)]
pub(super) struct Projection {
    pub clip_from_view: Mat4,
    /// In pixels.
    pub image: Vec2,
    /// Distance to the near plane.
    pub near: f32,
    pub shadow: bool,
}

/// Everything to upload and draw for one frame.
#[derive(Clone, Debug, Default)]
pub(super) struct Plan {
    /// For each view, by its number in the frame.
    pub views: BTreeMap<usize, Projection>,
    pub pairs: Vec<Pair>,
    pub items: Vec<Item>,
    /// Ordered by round, then by view.
    pub batches: Vec<Batch>,
    /// Batches that share the lists. Each round uses the lists again from the start.
    pub rounds: Vec<Range<usize>>,
    /// How long the lists must be.
    pub lengths: Lengths,
}

/// How an object's transform changes lengths inside it.
struct Stretch {
    /// The least and most it stretches a vector.
    least: f32,
    most: f32,
    /// The ratio between them, or more.
    ratio: f32,
    /// Whether it only changes the size.
    even: bool,
    /// How far the view is from the object's origin, which limits how exact places are.
    offset: f32,
}

impl Stretch {
    /// A plain change of size gives exact limits, and other transforms wider ones.
    fn new(lens: &Lens, view_from_object: DMat4) -> Self {
        let linear = Mat3A::from_mat4(view_from_object.as_mat4());
        let own = stretch(linear);
        let ratio = uneven(linear);
        let even = ratio < 1.0001;
        let wide = 3f32.sqrt();
        let [least, most] = if even {
            [0.999 * own, 1.001 * own]
        } else {
            [own / ratio / wide, own * wide]
        };
        Self {
            least,
            most,
            ratio,
            even,
            offset: view_from_object.w_axis.truncate().length() as f32 + lens.eye.length(),
        }
    }

    /// Returns how far a sphere in the object can reach from its centre in the view.
    ///
    /// The shader finds each copy's place with less precision. The difference matters when
    /// an object is far away and its copies are far from its own origin, back near the view.
    fn reach(&self, center: Vec3, radius: f32) -> f32 {
        let inside = self.most * (center.length() + radius);
        self.most * radius + 1e-6 * (inside + self.offset)
    }
}

/// What a view can see, in its own space.
pub(super) struct Lens {
    /// Planes facing inwards, with their distances.
    planes: Vec<(Vec3, f32)>,
    pub perspective: bool,
    near: f32,
    /// Pixels per unit, at a distance of one for a perspective view.
    scale: f32,
    /// Where the rays of a perspective view meet. Usually the origin of the view's space.
    pub eye: Vec3,
}

impl Lens {
    pub fn new(view: &View) -> Self {
        let clip = view.clip_from_view;
        let rows = [0, 1, 2, 3].map(|i| clip.row(i));
        let near = rows[3] - rows[2];
        let mut planes = vec![
            rows[3] + rows[0],
            rows[3] - rows[0],
            rows[3] + rows[1],
            rows[3] - rows[1],
            rows[2],
        ];
        if !view.shadow {
            planes.push(near);
        }
        // An infinite far plane has no direction and hides nothing.
        let planes = planes.into_iter().filter_map(|p| {
            let length = p.truncate().length();
            (length > 1e-15).then(|| (p.truncate() / length, p.w / length))
        });

        // Every ray passes through the point where x, y and w are all zero.
        let perspective = rows[3].truncate() != Vec3::ZERO;
        let mut eye = DVec3::ZERO;
        if perspective {
            let [x, y, w] = [rows[0], rows[1], rows[3]].map(Vec4::as_dvec4);
            let across = DMat3::from_cols(x.truncate(), y.truncate(), w.truncate());
            eye = across.transpose().inverse() * -DVec3::new(x.w, y.w, w.w);
        }
        let near = near.as_dvec4();
        let distance = (near.truncate().dot(eye) + near.w) / near.truncate().length();
        let distance = distance.abs() as f32;

        // The same measure that Pecania's `meshlet_view` uses.
        let [mut across, mut down] = [rows[0], rows[1]].map(Vec4::truncate);
        let mut weight = rows[3].w.abs();
        if perspective {
            weight = rows[3].truncate().length();
            let ahead = rows[3].truncate() / weight;
            across -= across.dot(ahead) * ahead;
            down -= down.dot(ahead) * ahead;
        }
        let x = 0.5 * view.image.x / weight * across;
        let y = 0.5 * view.image.y / weight * down;
        let (xx, yy) = (x.length_squared(), y.length_squared());
        let most = 0.5 * (xx + yy) + Vec2::new(0.5 * (xx - yy), x.dot(y)).length();
        Self {
            planes: planes.collect(),
            perspective,
            near: distance.max(1e-6),
            scale: most.sqrt(),
            eye: eye.as_vec3(),
        }
    }

    fn sees(&self, center: Vec3, radius: f32) -> bool {
        let slack = 1e-5 * (center.length() + radius);
        let inside = |&(normal, offset): &(Vec3, f32)| {
            normal.dot(center) + offset >= -(radius + slack + 1e-5 * offset.abs())
        };
        self.planes.iter().all(inside)
    }

    /// Returns whether a sphere in an object's space may be in view.
    pub fn sees_inside(&self, view_from_object: DMat4, center: Vec3, radius: f32) -> bool {
        let reach = Stretch::new(self, view_from_object).reach(center, radius);
        let center = view_from_object.transform_point3(DVec3::from(center));
        self.sees(center.as_vec3(), reach)
    }
}

impl Plan {
    /// Lists the work for every view, which comes with its number in the frame. `most` limits
    /// how long the lists can be. A single placement that needs more still gets it.
    pub fn new<'v>(
        views: impl IntoIterator<Item = (usize, &'v View)>,
        objects: &[Object],
        most: Lengths,
    ) -> Self {
        let mut plan = Self::default();
        let mut batches = vec![];
        for (v, view) in views {
            let lens = Lens::new(view);
            let projection = Projection {
                clip_from_view: view.clip_from_view,
                image: view.image,
                near: lens.near,
                shadow: view.shadow,
            };
            plan.views.insert(v, projection);

            // What each mesh needs, with the pair and chunk it comes from.
            let mut meshes = BTreeMap::<_, Vec<Need>>::new();
            for (o, object) in objects.iter().enumerate() {
                if view.shadow && !object.shadows {
                    continue;
                }
                let view_from_object = view.view_from_world * object.world;
                let threshold = (object.error * view.error_scale).min(MOST_ERROR);
                let pair = plan.pairs.len() as u32;
                let count = needs(&lens, view_from_object, threshold, object, |mesh, need| {
                    // Meshes that don't fade draw faster, so keep them apart.
                    let own = meshes.entry((object.model, mesh, need.fades));
                    let own = own.or_default();
                    need.split(pair, most, own);
                });
                if count > 0 {
                    let last = view.last.map_or(Mat4::ZERO, |(view_from_world, clip)| {
                        clip * (view_from_world * object.previous).as_mat4()
                    });
                    plan.pairs.push(Pair {
                        view_from_object: view_from_object.as_mat4(),
                        last_clip_from_object: last,
                        threshold,
                        object: o as u32,
                        seed: object.seed,
                        first_share: object.first_share,
                        gauge: object.gauge,
                    });
                }
            }
            for ((model, mesh, _), mut needs) in meshes {
                needs.sort_by_key(|need| std::cmp::Reverse(need.item.groups));
                plan.batch(v, model, mesh, &needs, most, &mut batches);
            }
        }
        plan.arrange(batches, most);
        plan
    }

    /// Joins as many needs as fit into each batch. Those with the most tests come first, and
    /// either all of them fade or none.
    fn batch(
        &mut self,
        view: usize,
        model: usize,
        mesh: usize,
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
                    && b.items.len() < MOST_ITEMS
            });
            let at = self.items.len() as u32;
            self.items.push(need.item);
            if !fits {
                batches.extend(open.take());
            }
            match (&mut open, total) {
                (Some(b), Some(total)) => {
                    b.most = total;
                    b.tests = b.tests.max(need.item.groups);
                    b.items.end = at + 1;
                }
                _ => {
                    open = Some(Batch {
                        view,
                        model,
                        mesh,
                        fades: need.fades,
                        items: at..at + 1,
                        tests: need.item.groups,
                        first: [0; 3],
                        most: need.lengths(),
                    });
                }
            }
        }
        batches.extend(open);
    }

    /// Gives every batch its place in the lists, and starts a new round when they are full.
    fn arrange(&mut self, batches: Vec<Batch>, most: Lengths) {
        let mut next = [0; 3];
        let mut start = 0;
        for (i, mut batch) in batches.into_iter().enumerate() {
            let full = i - start == MOST_ITEMS || !fits(add(next, batch.most), most);
            if i > start && full {
                self.rounds.push(start..i);
                (start, next) = (i, [0; 3]);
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

/// What one chunk of placements needs.
#[derive(Clone, Copy)]
struct Need {
    item: Item,
    fades: bool,
    /// The most meshlets each placement can pick.
    meshlets: u32,
}

impl Need {
    fn lengths(&self) -> Lengths {
        let n = u64::from(self.item.count);
        [
            n,
            n * u64::from(self.item.groups),
            n * u64::from(self.meshlets),
        ]
    }

    /// Adds this to a list, in halves if it is too much for one batch.
    fn split(mut self, pair: u32, most: Lengths, list: &mut Vec<Self>) {
        self.item.pair = pair;
        if fits(self.lengths(), most) || self.item.count == 1 {
            list.push(self);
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

/// Passes on every chunk of an object that may be in view, with its mesh, and returns how
/// many there are. `threshold` is the largest error to accept, in pixels.
fn needs(
    lens: &Lens,
    view_from_object: DMat4,
    threshold: f32,
    object: &Object,
    mut found: impl FnMut(usize, Need),
) -> usize {
    if !lens.sees_inside(view_from_object, object.center, object.radius) {
        return 0;
    }
    let own = Stretch::new(lens, view_from_object);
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
            let center = view_from_object.transform_point3(DVec3::from(chunk.center));
            let center = center.as_vec3();
            let radius = own.reach(chunk.center, chunk.radius);
            if !lens.sees(center, radius) {
                continue;
            }

            // The nearest and farthest that Pecania could measure any group to be.
            let mut distances = [1., 1.];
            if lens.perspective {
                let apart = center.distance(lens.eye);
                distances = [0.999 * apart - radius, 1.001 * apart + radius];
                // Past a ratio of 8, Pecania can measure much shorter distances. Its estimate
                // of the ratio depends on the angle to the view. It is at most the square root
                // of 3 times the real one, and 3^(1/4) times this one.
                let unequal = chunk.uneven * if own.even { 1.33 } else { 3. * own.ratio };
                if unequal > 7.9 {
                    distances = [0., f32::INFINITY];
                }
                distances = distances.map(|d| d.max(lens.near));
            }

            // Turn the error in pixels into one in the mesh's units.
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
                    },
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
    use bevy::math::{DQuat, Quat};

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
        Plan::new(views.iter().enumerate(), objects, most)
    }

    fn view(shadow: bool) -> View {
        // A wide view with no far plane, from 0.1 units away.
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

    /// Looks straight ahead with parallel rays, from 0.1 to 10 units away. The near end has
    /// a depth of one.
    fn parallel() -> Mat4 {
        let depth = Vec4::new(0., 0., 10. / 9.9, 1.);
        Mat4::from_cols(Vec4::X, Vec4::Y, Vec4::Z / 9.9, depth)
    }

    fn object<'a>(sections: &'a [Section], limits: &'a [Arc<MeshletLimits>]) -> Object<'a> {
        Object {
            model: 0,
            sections,
            limits,
            center: Vec3::ZERO,
            radius: 1e6,
            world: DMat4::IDENTITY,
            previous: DMat4::IDENTITY,
            shadows: true,
            error: 1.,
            shares: &[0; 2],
            first_share: 0,
            // Enough for every chunk in these tests.
            fades: &[Fade::None; 200],
            gauge: Gauge::default(),
            seed: 0,
            first_group: 0,
            first_vertex: 0,
        }
    }

    #[test]
    fn parts_that_are_all_voxels_need_no_meshlets() {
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
        // Something 0.1 units wide covers 50 / z pixels, so it is 2 pixels wide at 25 units.
        // The fade starts at 2.42 pixels, 20.7 units away, and ends at 1.58, after 31.6.
        let mut limits = MeshletLimits::from_errors(vec![], [], Vec4::new(0., 0., 0., 0.1));
        limits.width = 0.1;
        let limits = [Arc::new(limits)];
        let world = DMat4::from_scale(DVec3::splat(0.5));
        let found = |z: f32, camera: View, fade_out: f32| {
            // The object is drawn at half its size, so its placement is twice as large.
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
            gauge.fades((&camera, &lens), world, &sections, &both, &mut fades);
            assert_eq!(fades[..2], [Fade::None; 2]);
            let object = Object {
                fades: &fades,
                gauge,
                world,
                ..object(&sections, &both)
            };

            // A shadow map leaves out the same things, whatever size they are in it.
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
        // A camera that accepts larger errors loses small things sooner, and so does one that
        // fades them out at a larger size.
        let coarse = View {
            error_scale: 2.,
            ..view(false)
        };
        for (camera, fade_out) in [(coarse, 1.), (view(false), 2.)] {
            assert_eq!(found(9., camera, fade_out), Some(false));
            assert_eq!(found(12., camera, fade_out), Some(true));
            assert_eq!(found(17., camera, fade_out), None);
        }
        // The least that a camera can ask for keeps everything.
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
        // Some copies are stretched to three times their size one way and half another way.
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
        // Neither keeps what is beside the view.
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
    fn small_lists_split_the_work_without_losing_any() {
        // Five groups to test, and seven meshlets that are always picked.
        let limits = MeshletLimits::from_errors(vec![f32::MAX; 5], [[f32::MAX, 0.]; 7], Vec4::W);
        let limits = [Arc::new(limits.clone()), Arc::new(limits)];
        let sections = [section(0, &row(200, -5.)), section(1, &row(3, -5.))];
        let objects = [object(&sections, &limits), object(&sections, &limits)];
        let views = [view(false), view(true)];
        for most in [[u64::MAX; 3], [64, 5000, 5000], [10, 60, 60], [1, 1, 1]] {
            let plan = plan(&views, &objects, most);
            assert_eq!(plan.pairs.len(), 4);

            // Every placement of every mesh is there once for each object and view.
            let mut all = vec![];
            for batch in &plan.batches {
                let mut own = [0; 3];
                for i in batch.items.clone() {
                    let item = plan.items[i as usize];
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

            // Batches in a round follow each other in the lists and stay inside them.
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
        // From 1 unit away nothing can be left out. From 10,000 units, all but one can.
        let mut errors = vec![0.01; 10_000];
        errors[0] = f32::MAX;
        let limits = [Arc::new(MeshletLimits::from_errors(
            errors,
            [[f32::MAX, 0.]],
            Vec4::W,
        ))];
        let mut placements = row(10_048, -1e4);
        // Eight chunks are near, with far ones between them.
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
            items: 0..1,
            tests: 1,
            first: [0; 3],
            most: [1; 3],
        };
        let mut plan = Plan::default();
        plan.arrange(vec![batch; 70_000], [1 << 40; 3]);
        assert_eq!(plan.rounds, [0..65_535, 65_535..70_000]);
        assert_eq!(plan.batches[65_535].first, [0; 3]);
        assert_eq!(plan.lengths, [65_535; 3]);
    }

    /// Follows `meshlet_view` and `view_error` in Pecania's `cull.wesl`, in double precision.
    /// The image is 1,000 pixels wide and the view spans 90 degrees from `eye`, 0.1 units in
    /// front of the near plane.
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
            // A small xorshift generator.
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
            // Half the objects have an even size, and some placements are mirrored.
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
            // Some objects are far away, but their copies are back near the camera.
            if case % 5 == 0 {
                let away = within(1e5);
                let back = DMat3::from_mat4(world).inverse() * away;
                world.w_axis += away.extend(0.);
                own.w_axis -= back.extend(0.);
            }
            // Some projections are turned, mirrored or have their eye elsewhere.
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
            // A group's sphere can be anywhere inside the mesh's.
            let radius = random();
            let direction = turns[1] * DVec3::X;
            let place = mesh.truncate().as_dvec3() + direction * (1. - radius) * random();
            // The shader multiplies these in single precision.
            let view_from_mesh = (view_from_object.as_mat4() * own.as_mat4()).as_dmat4();
            let pixels = pecania_error(view_from_mesh, eye, (place, radius));

            // One group whose error is just too large, and one that is just acceptable.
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
                needs(&lens, view_from_object, threshold, &object, |_, need| {
                    found = Some((need.item.groups, need.meshlets));
                });
                found
            };
            // It must be tested, and its meshlets counted.
            if let Some(found) = need(&make(over, [over, 0.])) {
                assert_eq!(found, (1, 1), "case {case}");
                seen += 1;
            }
            // Meshlets that came from an acceptable group must be counted too.
            if let Some((_, meshlets)) = need(&make(1e30, [1e30, under])) {
                assert_eq!(meshlets, 1, "case {case}");
                replaced += 1;
            }
        }
        assert!(seen > 5_000 && seen == replaced, "{seen}, {replaced}");
    }

    #[test]
    fn a_distant_object_can_have_a_tiny_copy_near_the_camera() {
        // The copy's place comes from subtracting two large numbers, which the shader does
        // with less precision than the CPU.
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
                view_from_object,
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
            needs(&lens, view_from_object, 1., &object, |_, need| {
                found = Some((need.item.groups, need.meshlets));
            });
            assert_eq!(found, Some((1, 1)), "{camera}");
        }
    }
}

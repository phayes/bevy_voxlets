//! Splits each part's samples between meshlets and voxels, so every sample has one owner.
use crate::rules::{ALL, HandoffMode, UNDECIDED, pixel_scale};
use crate::view::{FrameView, Lens, Pattern};
use crate::{Part, Use};
use bytemuck::Zeroable;
use glam::{Mat4, Vec2, Vec3, Vec4};

/// Metadata used by the planner. The finest authored level remains fixed
/// when the available level changes.
pub trait Levels {
    fn id(&self) -> u64;
    fn finest(&self, part: usize) -> Option<Finest>;
    fn loaded_level(&self, _part: usize) -> usize {
        0
    }
    fn lags(&self, _part: usize) -> bool {
        false
    }
    /// Opt in only if the part has data available for a far mesh.
    fn has_far(&self, _part: usize) -> bool {
        false
    }
}

/// A fully resident model, with one entry per part.
pub struct Resident {
    pub id: u64,
    pub parts: Vec<Option<Finest>>,
}
impl Levels for Resident {
    fn id(&self) -> u64 {
        self.id
    }
    fn finest(&self, part: usize) -> Option<Finest> {
        self.parts[part]
    }
}

/// Camera or shadow projection and sampling parameters, independent of GPU buffers.
#[derive(Clone, Copy, Debug, PartialEq, Zeroable)]
pub struct Eye {
    pub clip_from_world: Mat4,
    pub viewport: Vec4,
    pub origin: Vec4,
    pub words: [u32; 2],
    pub phase: u32,
    pub anchored: u32,
    pub bias: f32,
    pub shadow: u32,
    pub paint: u32,
    pub voxel_switch: f32,
}
const PAINTED_VOXELS: u32 = 2;
/// The finest voxels that a part has, whether or not they are loaded.
#[derive(Clone, Copy, Debug)]
pub struct Finest {
    /// Width of a voxel in model units.
    pub edge: f32,
    /// Model-space bounds of occupied voxels.
    pub low: Vec3,
    pub high: Vec3,
    /// The part's `VoxelSource::switch`.
    pub switch: f32,
}

/// How to handle individual pieces when their merged part has a nonzero voxel share. See
/// `VoxelSource::merges`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Pieces {
    /// Skip the pieces without requesting their voxels.
    #[default]
    Skip,
    /// Request voxels without drawing the pieces yet. Use this before switching back.
    Load,
    /// When `ModelVoxels::lags` is true and no far mesh participates, draw the finer pieces
    /// while requesting voxels for both versions.
    Draw,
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
    pub fn values(&self) -> &[u32] {
        &self.values
    }
    pub fn start(&self, object: usize) -> u32 {
        self.first[object]
    }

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

/// Voxels that a view would draw if they were loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Want {
    /// The `ModelVoxels::id`.
    pub model: u64,
    pub part: usize,
    /// Counts from the finest.
    pub level: usize,
}

impl Eye {
    /// `shadow_scale` is how much coarser voxels may be in shadow maps than for cameras.
    /// `voxel_switch` scales the pixel size at which parts switch to voxels. Both must be
    /// positive. `words` comes from `Formats::words`.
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

/// Transition width as a fraction of the finest voxel's pixel size at the midpoint.
/// Must match `voxel_share` in `handoff.wesl`.
pub const WIDTH: f32 = 0.42;

/// Sizes of the finest voxels at which movement stops and starts to weaken, as in
/// [`Object::sizes`]. The transition begins at `1 + WIDTH / 2`, so things stop before it.
const STILL: f32 = 1.25;
const FREE: f32 = 2.;
const _: () = assert!(STILL > 1. + 0.5 * WIDTH);
/// Start reloading individual pieces as the camera approaches, before they replace the merged
/// part at `1 - WIDTH / 2`.
const BACK: f32 = 0.5;
/// Allow merged voxels up to 20% wider than requested. This covers the shader's 10% margin in
/// `levels.wesl` so the two representations don't alternate between frames.
const ENOUGH: f32 = 1.2;

/// How a shadow map chooses between triangles and voxels for an object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Switch to voxels only when the camera does.
    Never,
    /// Use each part's own voxels at any camera distance, merging pieces where possible. Use shared
    /// voxels only if none of the parts in the set has its own.
    Own,
    /// Use shared voxels at any camera distance. Parts outside a set use their own voxels.
    Shared,
}

/// Voxel width limits for switching a shadow to voxels independently of the camera.
#[derive(Clone, Copy)]
pub struct FillLimits {
    /// Maximum width in shadow map pixels for voxels that replace triangles directly. See
    /// [`ViewQuality::shadow_switch`](crate::ViewQuality::shadow_switch).
    pub switching: f32,
    /// Target maximum width for coarser replacements, in pixels before applying [`Eye::bias`].
    pub voxel_size: f32,
}

impl FillLimits {
    /// Converts the switching limit to the same quality-adjusted pixels as `voxel_size`.
    fn for_map(self, map: &Eye) -> Self {
        Self {
            switching: self.switching * map.bias(),
            ..self
        }
    }
}

/// Widest voxel at the finest level in each category, measured in model units.
struct Widest {
    /// Voxels that replace triangles directly.
    switching: f32,
    /// Voxels that combine the pieces of one part.
    merged: f32,
    /// Shared voxels that replace parts with voxels of their own.
    shared: f32,
}

/// Measures the finest voxel width on screen relative to the width at which voxels draw half the
/// samples. A value of 1 marks the midpoint of the switch.
///
/// The calculation must match `share` in `share.wesl`.
fn size(world: Mat4, camera: &Eye) -> impl Fn(&Finest) -> f32 + '_ {
    let (clip_from_world, viewport, origin) = camera.place();
    let image = Vec2::new(viewport.z, viewport.w);
    let inside = world.inverse().transform_point3(origin.truncate());
    // Compute the scale once at unit distance, then divide by the distance to each part.
    let scale = pixel_scale(clip_from_world * world, image, 1.);
    move |finest| {
        let mut apart = 1.;
        if origin.w != 0. {
            let nearest = inside.clamp(finest.low, finest.high);
            apart = world.transform_vector3(nearest - inside).length();
        }
        let size = finest.edge * scale / apart.max(1e-5);
        size / (finest.switch * camera.voxel_switch())
    }
}

fn only_triangles(uses: &Option<Use>) -> bool {
    !uses.is_some_and(Use::voxlets)
}

/// Which representations each part of a model has.
pub struct Handoff {
    /// `None` if the part cannot draw at all.
    uses: Vec<Option<Use>>,
    /// `None` for parts without voxels.
    finest: Vec<Option<Finest>>,
    /// Number of pieces each part combines, from [`Part::merges`].
    merges: Vec<usize>,
    /// True for parts that represent a shared set. See [`Part::set`].
    shared: Vec<bool>,
    /// Rule for deciding how many pixel samples each part draws with voxels.
    kinds: Vec<Kind>,
    /// For each part, the index of the shared set that replaces it, if any.
    within: Vec<Option<usize>>,
    /// Fraction of samples drawn as voxels for each part after merging pieces, for [`Fill::Own`]
    /// and [`Fill::Shared`] respectively.
    full: [Vec<u32>; 2],
    /// Voxel widths used to test shadow limits, or `None` if no part can switch.
    widest: Option<Widest>,
}

/// How much of a part's image its voxels draw, measured as a share of pixel samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Zero share for parts with only triangles or nothing to draw.
    None,
    /// Voxels always draw every sample.
    Voxels,
    /// The voxel share grows as the camera moves away. Shared sets use this rule too.
    Switches,
    /// The share jumps from zero to full when every piece has a full share.
    Merged,
}

/// A part eligible for a far mesh in the current drawing mode.
pub struct FarPart {
    pub number: usize,
    /// Multiply by [`Eye::voxel_switch`] to get the maximum pixels per model unit at which
    /// the part draws entirely as voxels. Infinity means it always draws as voxels.
    pub pixels_per_unit: f32,
}

impl Handoff {
    /// Pass the model's parts and their voxels in the same order. It doesn't matter which sizes
    /// are loaded.
    pub fn new(parts: &[Part], voxels: &dyn Levels) -> Self {
        let uses = parts.iter().enumerate().map(|(p, part)| {
            match (part.policy.lod.own, voxels.finest(p).is_none()) {
                (Use::Voxlets, true) => None,
                (Use::Both, true) => Some(Use::Meshlets),
                (uses, _) => Some(uses),
            }
        });
        let finest = (0..parts.len()).map(|p| voxels.finest(p));
        let merges = parts.iter().map(|part| part.merges);
        let shared = parts.iter().map(|part| part.set.is_some());
        Self::from_parts(
            uses.collect(),
            finest.collect(),
            merges.collect(),
            shared.collect(),
        )
    }

    fn from_parts(
        uses: Vec<Option<Use>>,
        finest: Vec<Option<Finest>>,
        merges: Vec<usize>,
        shared: Vec<bool>,
    ) -> Self {
        let mut within = vec![None; uses.len()];
        for p in (0..uses.len()).filter(|&p| shared[p]) {
            within[p + 1..=p + merges[p]].fill(Some(p));
        }
        // A shared set is optional if any of its parts can already draw its own voxels.
        let optional = (0..uses.len()).map(|p| {
            let parts = &uses[p + 1..=p + merges[p]];
            shared[p] && !parts.iter().all(only_triangles)
        });
        let optional: Vec<_> = optional.collect();
        let (mut switching, mut merged, mut sets) = (None, 0f32, 0f32);
        for (p, finest) in finest.iter().enumerate() {
            let Some(edge) = finest.as_ref().map(|own| own.edge) else {
                continue;
            };
            if optional[p] {
                sets = sets.max(edge);
            } else if shared[p] || uses[p] == Some(Use::Both) && merges[p] == 0 {
                switching = Some(edge.max(switching.unwrap_or(0.)));
            } else if merges[p] > 0 {
                merged = merged.max(edge);
            }
        }

        let kinds = (0..uses.len()).map(|p| match uses[p] {
            _ if merges[p] > 0 && !shared[p] => Kind::Merged,
            None | Some(Use::Meshlets) => Kind::None,
            Some(Use::Voxlets) if !shared[p] => Kind::Voxels,
            Some(Use::Voxlets | Use::Both) => Kind::Switches,
        });
        let own = Self {
            widest: switching.map(|switching| Widest {
                switching,
                merged,
                shared: sets,
            }),
            kinds: kinds.collect(),
            uses,
            finest,
            merges,
            shared,
            within,
            full: Default::default(),
        };
        let full = [false, true].map(|with_sets| {
            let shares = (0..own.uses.len()).map(|p| match own.kind(p) {
                Kind::None | Kind::Merged => 0,
                Kind::Switches if optional[p] && !with_sets => 0,
                Kind::Voxels | Kind::Switches => ALL,
            });
            let mut shares: Vec<_> = shares.collect();
            own.settle(&mut shares);
            shares
        });
        Self { full, ..own }
    }

    fn kind(&self, part: usize) -> Kind {
        self.kinds[part]
    }

    /// Chooses one shadow drawing mode for objects of different sizes. Pass the smallest and
    /// largest scales in quality-adjusted pixels per model unit. Returns `None` if the two scales
    /// need different modes.
    fn fills(
        &self,
        mode: HandoffMode,
        limits: FillLimits,
        [least, most]: [f32; 2],
    ) -> Option<Fill> {
        let widest = self.widest.as_ref();
        let Some(widest) = widest.filter(|_| mode == HandoffMode::Auto) else {
            return Some(Fill::Never);
        };
        if widest.switching * least > limits.switching {
            return Some(Fill::Never);
        }

        // Try shared voxels first. Once the smallest object qualifies, larger ones can exceed the
        // switching limit if their voxels still fit the size limit.
        let own = |scale| {
            let widest = widest.switching.max(widest.merged);
            widest * scale <= limits.voxel_size.max(limits.switching)
        };
        let shared = |scale| own(scale) && widest.shared * scale <= limits.voxel_size;
        match () {
            _ if shared(most) => Some(Fill::Shared),
            _ if shared(least) => None,
            _ if own(most) => Some(Fill::Own),
            _ if own(least) => None,
            _ => Some(Fill::Never),
        }
    }

    /// Returns each part's share of samples drawn as voxels. Panics for [`Fill::Never`] because the
    /// camera determines those shares at draw time.
    pub fn full(&self, fill: Fill) -> &[u32] {
        match fill {
            Fill::Never => panic!("the camera decides these shares"),
            Fill::Own => &self.full[0],
            Fill::Shared => &self.full[1],
        }
    }

    /// Largest width from `ModelVoxels::unfinished` among parts drawn as voxels. Returns zero if
    /// none can gain detail. A merged part hides the widths of its pieces.
    pub fn unfinished(&self, widths: &[f32], shares: &[u32]) -> f32 {
        let (mut widest, mut next) = (0f32, 0);
        for (p, &width) in widths.iter().enumerate() {
            if p < next || shares[p] == 0 {
                continue;
            }
            if shares[p] == ALL {
                next = p + 1 + self.merges[p];
            }
            widest = widest.max(width);
        }
        widest
    }

    /// Resolves switches that depend on other parts.
    ///
    /// When shared voxels start to appear, finish any earlier switch to a part's own voxels.
    /// Rounding or slightly different bounds can cause a small overlap.
    ///
    /// Enable a merged copy only when every piece uses voxels alone. Keep each piece's share full
    /// so its triangles stay hidden.
    fn settle(&self, shares: &mut [u32]) {
        for p in 0..shares.len() {
            let replaced = self.within[p].is_some_and(|set| shares[set] != 0);
            if replaced && self.kind(p) == Kind::Switches {
                shares[p] = ALL;
            }
        }
        for p in (0..shares.len()).filter(|&p| self.kind(p) == Kind::Merged) {
            let pieces = p + 1..=p + self.merges[p];
            let ready = shares[pieces].iter().all(|&share| share == ALL);
            shares[p] = if ready && self.uses[p].is_some() {
                ALL
            } else {
                0
            };
        }
    }

    /// The size on screen of each part's finest voxels, as a fraction of the size at which half
    /// of its samples use voxels. Merged, empty and triangle-only parts give infinity, as do
    /// forced triangles. Forced voxels give zero and ordinary voxel-only parts give `None`.
    fn sizes<'a>(
        &'a self,
        world: Mat4,
        mode: HandoffMode,
        camera: &'a Eye,
    ) -> impl Iterator<Item = Option<f32>> + 'a {
        let size = size(world, camera);
        (0..self.uses.len()).map(move |p| match (self.kind(p), mode) {
            (Kind::None | Kind::Merged, _) => Some(f32::INFINITY),
            (Kind::Voxels, _) => None,
            (Kind::Switches, HandoffMode::Mesh) => Some(f32::INFINITY),
            (Kind::Switches, HandoffMode::Voxels) => Some(0.),
            (Kind::Switches, HandoffMode::Auto) => {
                Some(self.finest[p].as_ref().map_or(f32::INFINITY, &size))
            }
        })
    }

    /// Return zero or [`ALL`] for each part, leaving transitions [`UNDECIDED`] for the GPU.
    /// Return sample counts, using UNDECIDED inside the transition.
    pub fn decide(&self, world: Mat4, mode: HandoffMode, camera: &Eye) -> Vec<u32> {
        let shares = self.sizes(world, mode, camera).map(|size| {
            let Some(size) = size else {
                return ALL;
            };
            match 0.5 + (1. - size) / WIDTH {
                t if t <= 0. => 0,
                t if t >= 1. => ALL,
                _ => UNDECIDED,
            }
        });
        let mut shares: Vec<_> = shares.collect();
        self.settle(&mut shares);
        shares
    }

    /// Whether any merged copy has pieces that can also draw separately.
    fn has_pieces(&self) -> bool {
        (0..self.uses.len()).any(|p| self.kind(p) == Kind::Merged)
    }

    /// Whether the camera may soon be close enough to draw individual pieces again.
    fn divides(&self, world: Mat4, mode: HandoffMode, camera: &Eye) -> bool {
        self.has_pieces() && {
            let sizes = self.sizes(world, mode, camera).zip(&self.shared);
            let mut sizes = sizes.filter_map(|(size, shared)| size.filter(|_| !shared));
            sizes.any(|size| size.is_finite() && size > BACK)
        }
    }

    /// Lists parts about to reappear as the camera approaches a shared set. Includes merged copies
    /// but skips their individual pieces. Supply a function like [`size`].
    fn returning(&self, size: impl Fn(&Finest) -> f32) -> Vec<usize> {
        let mut parts = vec![];
        for set in (0..self.shared.len()).filter(|&p| self.shared[p]) {
            let own = self.finest[set].as_ref().map(&size);
            if !own.is_some_and(|size| (BACK..1. - 0.5 * WIDTH).contains(&size)) {
                continue;
            }
            let mut next = set + 1;
            while next <= set + self.merges[set] {
                parts.push(next);
                next += 1 + self.merges[next];
            }
        }
        parts
    }

    /// Selects the voxel level to load using [`size`]. Returns `None` for parts without voxels.
    fn want(
        &self,
        voxels: &dyn Levels,
        part: usize,
        (camera, voxel_size): (&Eye, f32),
        size: impl Fn(&Finest) -> f32,
    ) -> Option<Want> {
        // Doubling the voxel width moves up one level.
        let finest = self.finest[part].as_ref()?;
        let pixels = size(finest) * finest.switch * camera.voxel_switch();
        Some(Want {
            model: voxels.id(),
            part,
            level: (voxel_size / (camera.bias() * pixels)).log2().max(0.) as usize,
        })
    }

    /// Whether the shared set now draws every sample for this part. Supply a function like
    /// [`size`].
    fn replaced(&self, part: usize, mode: HandoffMode, size: impl Fn(&Finest) -> f32) -> bool {
        let set = self.within[part].and_then(|set| self.finest[set].as_ref());
        set.is_some_and(|own| match mode {
            HandoffMode::Mesh => false,
            HandoffMode::Voxels => true,
            HandoffMode::Auto => size(own) <= 1. - 0.5 * WIDTH,
        })
    }

    /// Whether a merged copy still looks too coarse and every piece has finer voxels loaded.
    /// Ignore copies fully [replaced](Self::replaced) by a shared set. Supply that check and a
    /// function giving pixels per model unit at the part's centre.
    fn waits(
        &self,
        loaded: &dyn Levels,
        voxel_size: f32,
        replaced: impl Fn(usize) -> bool,
        scale: impl Fn(Vec3) -> f32,
    ) -> bool {
        (0..self.merges.len()).any(|part| {
            let finest = self.finest[part].filter(|_| loaded.lags(part));
            let coarse = finest.is_some_and(|own| {
                let level = loaded.loaded_level(part) as i32;
                let pixels = own.edge * scale(0.5 * (own.low + own.high));
                pixels * 2f32.powi(level) > ENOUGH * voxel_size
            });
            coarse && !replaced(part)
        })
    }

    /// See [`Object::strength`].
    fn strength(&self, world: Mat4, mode: HandoffMode, camera: &Eye) -> f32 {
        let sizes = self.sizes(world, mode, camera).flatten();
        let smallest = sizes.fold(f32::INFINITY, f32::min);
        let t = ((smallest - STILL) / (FREE - STILL)).clamp(0., 1.);
        t * t * (3. - 2. * t)
    }

    /// Marks merged copies whose shares depend entirely on their pieces.
    pub fn sums(&self) -> impl Iterator<Item = bool> {
        (0..self.uses.len()).map(|p| self.kind(p) == Kind::Merged)
    }

    /// Returns the index that controls which samples the triangles skip. This is the part itself
    /// if it switches to its own voxels, or the shared set if it switches directly to that set.
    /// Returns `None` if no triangles switch. Panics if `part` is out of range.
    pub fn taker(&self, part: usize) -> Option<usize> {
        match self.uses[part]? {
            Use::Both => Some(part),
            Use::Meshlets => self.within[part].filter(|&set| self.uses[set].is_some()),
            Use::Voxlets => None,
        }
    }

    /// Lists the parts a far mesh can replace in this mode and the threshold for each switch. Pass
    /// the same voxels as for [`Self::new`].
    pub fn far_parts<'a>(
        &'a self,
        voxels: &'a dyn Levels,
        mode: HandoffMode,
    ) -> impl Iterator<Item = FarPart> {
        // Maximum pixels per model unit for voxels alone, before camera scaling.
        let limit = move |i: usize| match (self.kind(i), mode) {
            (Kind::None, _) | (Kind::Switches, HandoffMode::Mesh) => None,
            (Kind::Merged, _) => self.uses[i].map(|_| f32::INFINITY),
            (Kind::Voxels, _) | (Kind::Switches, HandoffMode::Voxels) => Some(f32::INFINITY),
            (Kind::Switches, HandoffMode::Auto) => {
                let finest = voxels.finest(i)?;
                Some((1. - 0.5 * WIDTH) * finest.switch / finest.edge)
            }
        };
        self.merges
            .iter()
            .enumerate()
            .filter_map(move |(i, merges)| {
                let mut pixels_per_unit = limit(i)?;
                // Use the strictest limit among the pieces. A shared set uses its own limit.
                let pieces = if self.shared[i] { 0 } else { *merges };
                for own in i + 1..=i + pieces {
                    pixels_per_unit = pixels_per_unit.min(limit(own)?);
                }
                if !voxels.has_far(i) {
                    return None;
                }
                Some(FarPart {
                    number: i,
                    pixels_per_unit,
                })
            })
    }
}

/// A model placed in the world.
pub struct Object<'a> {
    pub handoff: &'a Handoff,
    /// The voxels given to [`Handoff::new`].
    pub voxels: &'a dyn Levels,
    pub world: Mat4,
    pub mode: HandoffMode,
    /// Shadow drawing mode chosen by [`Self::fills`].
    pub fill: Fill,
}

impl Object<'_> {
    /// Return zero or [`ALL`] for each part, leaving transitions [`UNDECIDED`] for the GPU.
    pub fn decide(&self, camera: &Eye) -> Vec<u32> {
        if self.fill != Fill::Never {
            return self.handoff.full(self.fill).to_vec();
        }
        self.handoff.decide(self.world, self.mode, camera)
    }

    /// Quality-adjusted pixels per model unit. Only shadow maps with parallel light rays have a
    /// constant scale.
    pub fn scale(&self, map: &Eye) -> Option<f32> {
        parallel(map, self.world)
    }

    /// Chooses which parts can cast shadows as voxels even near the camera. Pass this object's
    /// limits. Maps without a constant scale follow the camera.
    pub fn fills(&self, map: &Eye, limits: FillLimits) -> Fill {
        let fill = self.scale(map).and_then(|scale| {
            let limits = limits.for_map(map);
            self.handoff.fills(self.mode, limits, [scale; 2])
        });
        fill.unwrap_or(Fill::Never)
    }

    /// Whether every part that a far mesh can replace is drawn entirely as voxels.
    pub fn far(&self, camera: &Eye) -> bool {
        let mut parts = self.handoff.far_parts(self.voxels, self.mode).peekable();
        parts.peek().is_none() || {
            let shares = self.decide(camera);
            parts.all(|part| shares[part.number] == ALL)
        }
    }

    /// How much of its movement the model makes, from 0 to 1. Voxels can't move, so this is
    /// zero before any part starts to turn into them. The whole model shares one number to stay
    /// in one piece. Parts that are always voxels don't count.
    pub fn strength(&self, camera: &Eye) -> f32 {
        if self.fill != Fill::Never {
            return 0.;
        }
        self.handoff.strength(self.world, self.mode, camera)
    }

    /// Chooses whether to skip, load or draw the individual pieces. Pass the current voxels and
    /// `voxels::Object`'s `voxel_size`. Set `seen` if the camera might see this object.
    /// Otherwise it won't request finer voxels, so we skip the wait.
    pub fn pieces(&self, camera: &Eye, loaded: &dyn Levels, voxel_size: f32, seen: bool) -> Pieces {
        // These maps use merged voxels even up close, so they never need individual pieces.
        if self.fill != Fill::Never {
            return Pieces::Skip;
        }
        let (clip_from_world, viewport, _) = camera.place();
        let clip = clip_from_world * self.world;
        let image = Vec2::new(viewport.z, viewport.w);
        let depth = |at: Vec3| (clip * at.extend(1.)).w;
        let scale = |at| camera.bias() * pixel_scale(clip, image, depth(at));
        let size = size(self.world, camera);
        let replaced = |part| self.handoff.replaced(part, self.mode, &size);
        if seen && self.handoff.waits(loaded, voxel_size, replaced, scale) {
            Pieces::Draw
        } else if self.handoff.divides(self.world, self.mode, camera) {
            Pieces::Load
        } else {
            Pieces::Skip
        }
    }

    /// Requests voxels just before they appear to avoid a blurry first frame. This includes merged
    /// copies as the last piece switches and individual parts as the camera approaches a shared
    /// set. Use the same `voxel_size` as in `voxels::Object`.
    pub fn soon<'a>(&'a self, camera: &'a Eye, voxel_size: f32) -> impl Iterator<Item = Want> + 'a {
        let handoff = self.handoff;
        let sizes = handoff.sizes(self.world, self.mode, camera);
        let sizes: Vec<_> = sizes.collect();
        let mut parts: Vec<_> = (0..sizes.len())
            .filter(|&part| match handoff.kind(part) {
                // The last piece to switch determines when the merged part can appear.
                Kind::Merged => {
                    let own = sizes[part + 1..=part + handoff.merges[part]].iter();
                    let most = own.flatten().copied().fold(0., f32::max);
                    (1. - 0.5 * WIDTH..1. + 0.5 * WIDTH).contains(&most)
                }
                _ => sizes[part].is_some_and(|size| (1. + 0.5 * WIDTH..FREE).contains(&size)),
            })
            .collect();
        let size = size(self.world, camera);
        if self.mode == HandoffMode::Auto {
            parts.extend(handoff.returning(&size));
        }
        let wants = parts.into_iter();
        wants.filter_map(move |part| handoff.want(self.voxels, part, (camera, voxel_size), &size))
    }
}

/// Objects with the same model and mode that are close together.
pub struct Tile<'a> {
    pub handoff: &'a Handoff,
    pub mode: HandoffMode,
    /// Encloses all of the objects, with the radius in W.
    pub sphere: Vec4,
    /// Limits how much any of their transforms scales a vector.
    pub stretch: [f32; 2],
}

/// Computes the map's scale for the given transform, or `None` for other views.
fn parallel(map: &Eye, world: Mat4) -> Option<f32> {
    let (clip_from_world, viewport, origin) = map.place();
    let image = Vec2::new(viewport.z, viewport.w);
    let scale = || map.bias() * pixel_scale(clip_from_world * world, image, 1.);
    (map.casts() && origin.w == 0.).then(scale)
}

impl Tile<'_> {
    /// Upper bound on [`Object::scale`] across the tile.
    pub fn scale(&self, map: &Eye) -> Option<f32> {
        // Round the bound up to cover floating-point error.
        Some(1.01 * self.stretch[1] * parallel(map, Mat4::IDENTITY)?)
    }

    /// Tests whether the whole tile can use the same shadow drawing mode. The smallest scale along
    /// any axis determines when the tile can switch. If the largest scale needs a different mode,
    /// returns `None` so the caller can try smaller tiles or individual objects.
    pub fn fills(&self, map: &Eye, limits: FillLimits) -> Option<Fill> {
        let Some(scale) = parallel(map, Mat4::IDENTITY) else {
            return Some(Fill::Never);
        };
        // Expand both bounds to cover floating-point error.
        let scales = [
            0.99 * self.stretch[0] * scale,
            1.01 * self.stretch[1] * scale,
        ];
        self.handoff.fills(self.mode, limits.for_map(map), scales)
    }

    /// Lower and upper bounds on pixels per model unit across the tile.
    fn scales(&self, camera: &Eye) -> [f32; 2] {
        let (clip_from_world, viewport, origin) = camera.place();
        let image = Vec2::new(viewport.z, viewport.w);
        let mut apart = [1.; 2];
        if origin.w != 0. {
            let center = origin.truncate().distance(self.sphere.truncate());
            let slack = self.sphere.w + 1e-4 * center;
            apart = [(center - slack).max(0.), center + slack];
        }
        // Allow for rounding, and stay clear of the exact limits.
        let most = 1.01 * self.stretch[1] * pixel_scale(clip_from_world, image, apart[0]);
        let least = 0.99 * self.stretch[0] * pixel_scale(clip_from_world, image, apart[1]);
        [least, most]
    }

    /// Like [`Object::pieces`] for the whole tile. Wait for finer merged voxels only if even the
    /// smallest projected scale requires them.
    pub fn pieces(&self, camera: &Eye, loaded: &dyn Levels, voxel_size: f32, seen: bool) -> Pieces {
        let [least, most] = self.scales(camera);
        let least = camera.bias() * least;
        let size = |own: &Finest| most * own.edge / (own.switch * camera.voxel_switch());
        let replaced = |part| self.handoff.replaced(part, self.mode, size);
        if seen && self.handoff.waits(loaded, voxel_size, replaced, |_| least) {
            Pieces::Draw
        } else if self.divides(camera) {
            Pieces::Load
        } else {
            Pieces::Skip
        }
    }

    /// Requests voxels about to replace shared sets on the nearest objects. Pass the model's
    /// voxels as for [`Object::soon`]. The tile's bounds can trigger early loading.
    pub fn soon(&self, camera: &Eye, voxels: &dyn Levels, voxel_size: f32) -> Vec<Want> {
        if self.mode != HandoffMode::Auto || !self.handoff.shared.contains(&true) {
            return vec![];
        }
        let [_, most] = self.scales(camera);
        let size = |own: &Finest| most * own.edge / (own.switch * camera.voxel_switch());
        let parts = self.handoff.returning(size).into_iter();
        parts
            .filter_map(|part| self.handoff.want(voxels, part, (camera, voxel_size), size))
            .collect()
    }

    /// Whether any object may soon need its pieces. Tile bounds can trigger loading early.
    fn divides(&self, camera: &Eye) -> bool {
        let handoff = self.handoff;
        self.mode == HandoffMode::Auto && handoff.has_pieces() && {
            let [_, most] = self.scales(camera);
            let mut parts = handoff.uses.iter().zip(&handoff.finest);
            parts.any(|(uses, finest)| {
                let finest = finest.filter(|_| *uses == Some(Use::Both));
                finest.is_some_and(|own| {
                    most * own.edge / (own.switch * camera.voxel_switch()) > BACK
                })
            })
        }
    }

    /// Returns each part's voxel share and [`Object::strength`] when all objects are sure to
    /// agree and none needs advance loading through [`Object::soon`].
    pub fn alike(&self, camera: &Eye) -> Option<(Vec<u32>, f32)> {
        let [least, most] = self.scales(camera);
        let mut strength = 1.;
        let shares = (0..self.handoff.uses.len()).map(|p| {
            match (self.handoff.kind(p), self.mode) {
                // Compute the merged share once all piece shares are known.
                (Kind::None | Kind::Merged, _) => return Some(0),
                (Kind::Voxels, _) => return Some(ALL),
                (Kind::Switches, HandoffMode::Mesh) => return Some(0),
                (Kind::Switches, HandoffMode::Voxels) => {
                    strength = 0.;
                    return Some(ALL);
                }
                (Kind::Switches, HandoffMode::Auto) => {}
            }
            let Some(finest) = &self.handoff.finest[p] else {
                return Some(0);
            };
            let size = finest.edge / (finest.switch * camera.voxel_switch());
            if size * least >= FREE {
                Some(0)
            } else if size * most <= 1. - 0.5 * WIDTH {
                strength = 0.;
                Some(ALL)
            } else {
                None
            }
        });
        let shares: Option<Vec<_>> = shares.collect();
        let mut shares = shares?;
        self.handoff.settle(&mut shares);
        Some((shares, strength))
    }
}

/// Resolve parts outside the transition for a camera and leave the rest for the GPU.
pub fn shares(objects: &[Object], camera: &Eye) -> Shares {
    let mut shares = Shares::default();
    for object in objects {
        shares.push(object.decide(camera));
    }
    shares
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Camera, FrameView, Object as Placed, ObjectId, Scene, ViewId,
        bounds::{Bounds, Shape},
        tiles::Tiles,
    };
    use glam::{
        DVec3, Quat, UVec2, Vec3,
        camera::rh::proj::directx::{orthographic, perspective_infinite_reverse},
        dcamera::rh::view::look_at_mat4,
    };

    /// Numbers from 0 to 1 that look random.
    struct Numbers(u32);

    impl Numbers {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.0 >> 8) as f32 / (1 << 24) as f32
        }

        fn point(&mut self) -> Vec3 {
            Vec3::new(self.next(), self.next(), self.next())
        }
    }

    fn limits(switching: f32, voxel_size: f32) -> FillLimits {
        FillLimits {
            switching,
            voxel_size,
        }
    }

    /// Compares what tiles say about their objects with each object's own result, for objects of
    /// very different sizes that move between frames.
    #[test]
    fn tiles_only_speak_for_objects_that_agree() {
        let finest = |edge, low: Vec3, high: Vec3| {
            Some(Finest {
                edge,
                low,
                high,
                switch: 1.5,
            })
        };
        let handoff = Handoff::from_parts(
            vec![
                // Merges the next two.
                Some(Use::Voxlets),
                Some(Use::Both),
                Some(Use::Both),
                Some(Use::Voxlets),
                Some(Use::Meshlets),
                None,
                // This shared set replaces the next five parts.
                Some(Use::Voxlets),
                Some(Use::Meshlets),
                Some(Use::Voxlets),
                Some(Use::Both),
                Some(Use::Both),
                Some(Use::Voxlets),
            ],
            vec![
                finest(0.02, Vec3::new(-2., 0., -2.), Vec3::new(2., 6., 1.)),
                finest(0.02, Vec3::new(-2., 1., -2.), Vec3::new(2., 6., 1.)),
                finest(0.05, Vec3::new(-0.3, 0., -0.3), Vec3::new(0.3, 3., 0.3)),
                finest(0.1, Vec3::ZERO, Vec3::ONE),
                None,
                None,
                finest(0.2, Vec3::new(-2., 0., -2.), Vec3::new(2., 6., 1.)),
                None,
                finest(0.05, Vec3::new(-2., 0., -2.), Vec3::new(2., 6., 1.)),
                finest(0.05, Vec3::new(-2., 1., -2.), Vec3::new(2., 6., 1.)),
                finest(0.05, Vec3::new(-0.3, 0., -0.3), Vec3::new(0.3, 3., 0.3)),
                finest(0.05, Vec3::ZERO, Vec3::ONE),
            ],
            vec![2, 0, 0, 0, 0, 0, 5, 0, 2, 0, 0, 0],
            (0..12).map(|p| p == 6).collect(),
        );
        let sphere = (Vec3::new(0., 3., 0.), 4.5);
        let shapes = [Some(Shape {
            spheres: [sphere; 2],
        })];
        let mut numbers = Numbers(5);
        let (mut agreed, mut larger, mut mixed, mut kinds) = (0, 0, 0, [0; 2]);
        // Try tiles where no objects qualify, all qualify or sizes vary too much to decide
        // together.
        let (mut divided, mut filled) = ([0; 2], [0; 4]);
        // Count tiles using only shared voxels and parts to reload as the camera approaches.
        let (mut whole, mut returned) = (0, 0);
        // Huge, tiny, stretched and mirrored objects, and some without any size.
        for (size, uneven, flat) in [
            (1., 0., false),
            (1., 0.5, false),
            (20., 0.9, false),
            (0.01, 0.9, false),
            (1., 0.5, true),
        ] {
            let mut scene = Scene::default();
            let (mut bounds, mut tiles) = (Bounds::default(), Tiles::new(32., 3));
            let mut last = None;
            for step in 0..4 {
                for id in 0..400 {
                    let scale = size * (Vec3::ONE - uneven * numbers.point());
                    let sign = if id % 3 == 0 { -1. } else { 1. };
                    let flat = if flat && id % 50 == 0 { 0. } else { 1. };
                    let turn = Quat::from_scaled_axis(6. * numbers.point());
                    let mut at = 400. * (numbers.point() - 0.5);
                    at.y *= 0.1;
                    // Only some objects move.
                    if step > 0 && id % 4 != 0 {
                        continue;
                    }
                    scene.insert(Placed {
                        id: ObjectId(id),
                        look: Some(0),
                        world: Mat4::from_scale_rotation_translation(
                            scale * Vec3::new(sign, 1., flat),
                            turn,
                            at,
                        ),
                        mode: match id % 10 {
                            0 => HandoffMode::Mesh,
                            1 => HandoffMode::Voxels,
                            _ => HandoffMode::Auto,
                        },
                        seed: 0,
                        shadows: true,
                        error_scale: 1.,
                        voxel_scale: 1.,
                        reach: 0.,
                        strength: 1.,
                        custom: [0; 2],
                    });
                }
                scene.advance();
                let mut changed = bounds.update(&scene, last, &shapes);
                changed.extend(scene.changed());
                let about = |slot| Some((bounds.of(slot)?, 0));
                tiles.update(&scene, (&changed, scene.redrawn()), about);
                last = Some(scene.frame());

                for k in 0..60 {
                    let away = size.max(1.) * 60. * numbers.next().powi(2) + 0.2;
                    let eye = (away * (1. + (k % 6) as f32) * numbers.point()).as_dvec3();
                    let target = eye + numbers.point().as_dvec3() - DVec3::new(0.5, 0.5, 0.2);
                    let lens = match k % 5 {
                        0 => orthographic(-50., 50., -30., 30., 500., 0.),
                        k => perspective_infinite_reverse(0.3 * k as f32, 1.6, 0.1),
                    };
                    let place = look_at_mat4(eye, target, DVec3::Y);
                    let camera = Camera::new(place, lens, UVec2::new(1600, 1000));
                    let view = FrameView::new(ViewId([0; 3]), camera);
                    let eye = Eye::new(&view, (1., 1. + (k % 3) as f32), [0; 2]);
                    // Repeat the check with the same projection in a shadow map.
                    let map = Camera::shadow(place, lens, UVec2::new(1600, 1000));
                    let map = FrameView::new(ViewId([1; 3]), map);
                    let map = Eye::new(&map, (2., 1.), [0; 2]);
                    let voxel_size = 0.5 * 2f32.powi(k / 5);
                    for (_, tile) in tiles.iter() {
                        let Some(stretches) = tile.common.stretches else {
                            continue;
                        };
                        let mode = scene.get(tile.slots[0]).unwrap().object.mode;
                        let own = Tile {
                            handoff: &handoff,
                            mode,
                            sphere: tile.common.sphere,
                            stretch: [stretches.least, stretches.most],
                        };
                        let any = limits(f32::INFINITY, f32::INFINITY);
                        assert_eq!(own.fills(&eye, any), Some(Fill::Never), "a camera");
                        assert_eq!(own.scale(&map).is_some(), k % 5 == 0);
                        let limits = limits(voxel_size, voxel_size);
                        let fills = own.fills(&map, limits);
                        filled[fills.map_or(3, |fill| fill as usize)] += u32::from(k % 5 == 0);
                        for &slot in tile.slots.iter().filter(|_| k % 5 == 0) {
                            let world = scene.get(slot).unwrap().object.world;
                            let scale = parallel(&map, world).unwrap();
                            let alone = handoff.fills(mode, limits.for_map(&map), [scale; 2]);
                            // A shared decision must respect the size limit and include every
                            // qualifying object.
                            match fills {
                                Some(Fill::Shared) => {
                                    assert!(0.2 * scale <= voxel_size, "{world:?}");
                                }
                                Some(Fill::Own) => {
                                    assert!(0.05 * scale <= voxel_size, "{world:?}");
                                }
                                Some(Fill::Never) => assert_eq!(alone, fills, "{world:?}"),
                                None => {}
                            }
                        }
                        let Some((shares, strength)) = own.alike(&eye) else {
                            mixed += 1;
                            continue;
                        };
                        agreed += 1;
                        larger += u32::from(!tile.children.is_empty());
                        kinds[usize::from(shares[0] == ALL)] += 1;
                        whole += u32::from(shares[6] == ALL);
                        // Use the largest projected scale in the tile, as `soon` does.
                        let [_, most] = own.scales(&eye);
                        let ratio = |f: &Finest| most * f.edge / (f.switch * eye.voxel_switch());
                        let soon = handoff.returning(ratio);
                        for &slot in &tile.slots {
                            let object = &scene.get(slot).unwrap().object;
                            assert_eq!(object.mode, mode);
                            let single = handoff.decide(object.world, mode, &eye);
                            let turned = single[1] == ALL && single[2] == ALL;
                            assert_eq!(single[0], if turned { ALL } else { 0 });
                            for (p, (tile, single)) in shares.iter().zip(single).enumerate() {
                                assert_eq!(*tile, single, "part {p} of {object:?}");
                            }
                            let single = handoff.strength(object.world, mode, &eye);
                            assert_eq!(strength, single, "{object:?}");
                            let single = handoff.divides(object.world, mode, &eye);
                            assert!(own.divides(&eye) || !single, "{object:?}");
                            divided[usize::from(own.divides(&eye))] += 1;
                            if mode == HandoffMode::Auto {
                                let single = handoff.returning(super::size(object.world, &eye));
                                assert!(single.is_empty() || single == [7, 8, 11]);
                                assert!(single.is_empty() || single == soon, "{object:?}");
                                returned += single.len();
                            }
                        }
                    }
                }
            }
        }
        eprintln!("{agreed} tiles agreed ({kinds:?} as triangles and voxels), {mixed} didn't");
        assert!(kinds.iter().all(|&count| count > 1000) && mixed > 1000);
        assert!(divided.iter().all(|&count| count > 1000), "{divided:?}");
        assert!(whole > 1000 && returned > 1000, "{whole} {returned}");
        assert!(larger > 1000, "only {larger} of the larger tiles agreed");
        assert!(filled.iter().all(|&count| count > 100), "{filled:?}");
    }

    #[test]
    fn only_parts_with_small_voxels_fill_a_shadow_map() {
        let finest = |edge| {
            Some(Finest {
                edge,
                low: Vec3::ZERO,
                high: Vec3::ONE,
                switch: 1.,
            })
        };
        let both = Some(Use::Both);
        // At two pixels per model unit, the switch limit of one sixth of a pixel is 1/12 of a model
        // unit, between 0.08 and 0.09.
        let limits = limits(1. / 6., 1.);
        for (uses, edges, merges, shares, fills) in [
            (vec![both], vec![0.08], vec![0], vec![ALL], true),
            (vec![both], vec![0.09], vec![0], vec![ALL], false),
            // Only parts that can switch must meet the stricter limit.
            (
                vec![both, both, Some(Use::Meshlets), Some(Use::Voxlets), None],
                vec![0.08, 0.01, 3., 3., 3.],
                vec![0; 5],
                vec![ALL, ALL, 0, ALL, 0],
                true,
            ),
            (
                vec![both, both],
                vec![0.01, 0.09],
                vec![0; 2],
                vec![ALL; 2],
                false,
            ),
            // Merged voxels replace other voxels, so the ordinary size limit applies.
            (
                vec![Some(Use::Voxlets), both, both],
                vec![0.4, 0.08, 0.08],
                vec![2, 0, 0],
                vec![ALL; 3],
                true,
            ),
            (
                vec![Some(Use::Voxlets), both, both],
                vec![0.6, 0.08, 0.08],
                vec![2, 0, 0],
                vec![ALL; 3],
                false,
            ),
            // No part can switch between triangles and voxels.
            (
                vec![Some(Use::Voxlets), Some(Use::Meshlets)],
                vec![0.01, 0.01],
                vec![0; 2],
                vec![ALL, 0],
                false,
            ),
        ] {
            let what = format!("{uses:?} {edges:?}");
            let shared = vec![false; uses.len()];
            let edges = edges.into_iter().map(finest).collect();
            let handoff = Handoff::from_parts(uses, edges, merges, shared);
            for fill in [Fill::Own, Fill::Shared] {
                assert_eq!(handoff.full(fill), shares, "{what}");
            }
            let auto = |scales| handoff.fills(HandoffMode::Auto, limits, scales);
            let expected = if fills { Fill::Shared } else { Fill::Never };
            assert_eq!(auto([2.; 2]), Some(expected), "{what}");
            // An explicit drawing mode overrides the automatic choice.
            for mode in [HandoffMode::Mesh, HandoffMode::Voxels] {
                let forced = handoff.fills(mode, limits, [2.; 2]);
                assert_eq!(forced, Some(Fill::Never), "{what}");
            }
            // Split the tile if the largest object's voxels would be too wide.
            let split = if fills { None } else { Some(Fill::Never) };
            assert_eq!(auto([2., 200.]), split);
        }

        // A shared set needs to meet the switch limit only if none of its parts has voxels.
        // Otherwise the leaves can use their own voxels if the shared ones are too wide.
        for (leaves, edges, fills) in [
            (both, [Some(0.4), None, Some(0.08)], Fill::Shared),
            (both, [Some(0.6), None, Some(0.08)], Fill::Own),
            (both, [Some(0.4), None, Some(0.09)], Fill::Never),
            (Some(Use::Meshlets), [Some(0.08), None, None], Fill::Shared),
            (Some(Use::Meshlets), [Some(0.09), None, None], Fill::Never),
        ] {
            let handoff = Handoff::from_parts(
                vec![Some(Use::Voxlets), Some(Use::Meshlets), leaves],
                edges.map(|edge| edge.and_then(finest)).into(),
                vec![2, 0, 0],
                vec![true, false, false],
            );
            assert_eq!(handoff.full(Fill::Shared)[..2], [ALL, 0]);
            let own = if leaves == both {
                [0, 0, ALL]
            } else {
                [ALL, 0, 0]
            };
            assert_eq!(handoff.full(Fill::Own), own);
            let auto = handoff.fills(HandoffMode::Auto, limits, [2.; 2]);
            assert_eq!(auto, Some(fills), "{leaves:?} {edges:?}");
        }

        // Similar sizes let the smallest object trigger the switch for the whole tile.
        let handoff = Handoff::from_parts(vec![both], vec![finest(0.08)], vec![0], vec![false]);
        for (scales, fills) in [([2., 12.], Some(Fill::Shared)), ([2., 13.], None)] {
            assert_eq!(handoff.fills(HandoffMode::Auto, limits, scales), fills);
        }
    }

    #[test]
    fn only_voxels_that_are_drawn_count_as_unfinished() {
        // Part 0 combines parts 1 and 2. Part 3 draws independently.
        let handoff = Handoff::from_parts(
            vec![Some(Use::Both); 4],
            (0..4).map(|_| None).collect(),
            vec![2, 0, 0, 0],
            vec![false; 4],
        );
        let widths = [0.1, 0.4, 0.2, 0.3];
        for (shares, expected) in [
            ([0; 4], 0.),
            ([ALL, ALL, ALL, 0], 0.1),
            ([ALL; 4], 0.3),
            ([0, UNDECIDED, 0, 0], 0.4),
            ([0, 0, ALL, UNDECIDED], 0.3),
        ] {
            assert_eq!(handoff.unfinished(&widths, &shares), expected, "{shares:?}");
        }
    }

    #[test]
    fn shared_voxels_replace_a_whole_tree_together() {
        let finest = |edge| {
            Some(Finest {
                edge,
                low: Vec3::ZERO,
                high: Vec3::ONE,
                switch: 1.,
            })
        };
        // The set covers a triangle trunk, two leaf pieces and their merged copy.
        let handoff = Handoff::from_parts(
            vec![
                Some(Use::Voxlets),
                Some(Use::Meshlets),
                Some(Use::Voxlets),
                Some(Use::Both),
                Some(Use::Both),
            ],
            vec![finest(0.4), None, finest(0.1), finest(0.1), finest(0.1)],
            vec![4, 0, 2, 0, 0],
            vec![true, false, false, false, false],
        );
        assert_eq!(
            [0, 1, 2, 3].map(|p| handoff.taker(p)),
            [None, Some(0), None, Some(3)]
        );
        assert_eq!(handoff.full(Fill::Shared), [ALL, 0, ALL, ALL, ALL]);
        assert_eq!(handoff.full(Fill::Own), [0, 0, ALL, ALL, ALL]);

        // As the camera backs away, each model unit spans 1000 / distance pixels.
        let decide = |distance: f64, mode| {
            let place = look_at_mat4(
                DVec3::new(0.5, 0.5, 1. + distance),
                DVec3::splat(0.5),
                DVec3::Y,
            );
            let lens = perspective_infinite_reverse(2. * 0.5f32.atan(), 1., 0.1);
            let camera = Camera::new(place, lens, UVec2::splat(1000));
            let eye = Eye::new(&FrameView::new(ViewId([0; 3]), camera), (1., 1.), [0; 2]);
            handoff.decide(Mat4::IDENTITY, mode, &eye)
        };
        // The leaves switch halfway at 100 units and the whole tree at 400.
        let auto = |distance| decide(distance, HandoffMode::Auto);
        assert_eq!(auto(50.), [0; 5]);
        assert_eq!(auto(100.), [0, 0, 0, UNDECIDED, UNDECIDED]);
        assert_eq!(auto(200.), [0, 0, ALL, ALL, ALL]);
        assert_eq!(auto(400.), [UNDECIDED, 0, ALL, ALL, ALL]);
        assert_eq!(auto(800.), [ALL, 0, ALL, ALL, ALL]);
        assert_eq!(decide(800., HandoffMode::Mesh), [0; 5]);
        assert_eq!(decide(50., HandoffMode::Voxels), [ALL, 0, ALL, ALL, ALL]);

        // As relative width drops from 1.21 to 0.79, shared voxels take over. Until the switch
        // ends, the merged leaves can still need finer voxels.
        for (size, mode, expected) in [
            (1.3, HandoffMode::Auto, false),
            (0.8, HandoffMode::Auto, false),
            (0.78, HandoffMode::Auto, true),
            (0.1, HandoffMode::Mesh, false),
            (9., HandoffMode::Voxels, true),
        ] {
            let replaced = [0, 2].map(|part| handoff.replaced(part, mode, |_| size));
            assert_eq!(replaced, [false, expected], "{size} {mode:?}");
        }

        // Coarse leaves still affect visible detail until shared voxels take over completely.
        let widths = [0.4, 0., 0.8, 0.1, 0.1];
        assert_eq!(handoff.unfinished(&widths, &auto(400.)), 0.8);
        assert_eq!(handoff.unfinished(&widths, &auto(800.)), 0.4);
    }
}

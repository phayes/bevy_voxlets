//! Reuse shadows when the light's view and the models casting shadows stay the same.
//! Small camera movements can leave a fading model's shadow slightly behind.
use super::{
    ids::{Key, ViewId},
    plan::Fade,
    shift::{self, Shift},
    view::{Camera, FrameView, Lens, Seen, View, stretch, uneven},
    voxels::Eye,
};
use crate::ViewQuality;
use glam::{IVec2, Mat3A, Mat4, UVec2, UVec4, Vec2, Vec3, Vec4, Vec4Swizzles};
use lodlets_core::rules::{HandoffMode, UNDECIDED, pixel_scale};
use std::collections::HashMap;
use wgpu as w;

/// Maximum bytes for cached model shadow layers across all cameras.
const LIMIT: u64 = 128 << 20;

/// Allow up to 5% estimated change in apparent size before updating the reference camera.
const DRIFT: f32 = 0.05;

/// A redraw can wait while the estimated change in apparent size stays at or below 10%.
const MOST_DRIFT: f32 = 2. * DRIFT;

/// Number of moves without turning or zooming before a map qualifies for widening.
const STEADY: u32 = 2;
/// Maximum number of still frames between moves before the count resets.
const PAUSE: u32 = 10;

/// Allow this many widened draws without reuse. The next one starts a break from widening.
const WASTED: u32 = 4;
/// Frames until widening can resume, counting the frame that triggered the break.
const REST: u32 = 60;

/// Consider recentering a moving map once it has used more than 75% of its side margin.
const EARLY: f32 = 0.75;

/// A model placed in the world, or a tile whose objects are all drawn in the same way.
pub struct Object<'a> {
    /// The spheres around the triangles and around the voxels, before [`Values::world`].
    pub spheres: [(Vec3, f32); 2],
    pub values: Values,
    /// Fraction of each part drawn as voxels, or `UNDECIDED` during a transition.
    pub shares: &'a [u32],
    /// Flags from [`Handoff::sums`](super::handoff::Handoff::sums) mark merged copies. Tracking
    /// their pieces already accounts for changes in their shares.
    pub sums: &'a [bool],
    /// Fade state for each chunk of placements as seen by the camera.
    pub fades: &'a [Fade],
    /// Set when only the earlier camera from [`Shadows::hold`] lets us draw the tile as a group.
    pub earlier: bool,
    pub shadows: bool,
    pub seen: Seen,
    /// Views where the loaded voxels already provide enough detail to reuse this shadow when finer
    /// voxels arrive.
    pub settled: Seen,
}

/// Tells objects and tiles apart.
#[derive(Clone, Copy, PartialEq)]
pub enum Who {
    One {
        key: Key,
        /// See [`Entry::born`](super::Entry::born).
        born: u64,
        seed: u32,
    },
    /// The version changes with any object of the tile.
    Tile { scene: u64, version: u64 },
}

/// How changes to loaded voxels affect shadow reuse.
#[derive(Clone, Copy, PartialEq)]
pub enum Loading {
    /// This view draws no voxels for the object.
    Unused,
    /// This view already has enough detail. See [`Object::settled`].
    Settled,
    /// Track the model's voxel version because loading or dropping voxels may change the shadow.
    Version(u64),
}

/// Placement and detail settings that can change the object's shadow.
#[derive(Clone, Copy, PartialEq)]
pub struct Values {
    /// Identifies the previous voxel size too, which affects the next choice.
    pub who: Who,
    pub world: Mat4,
    pub mode: HandoffMode,
    pub error: f32,
    pub voxel_size: f32,
    /// Multiplier for the on-screen width at half visibility.
    pub fade_out: f32,
    /// The version of the materials, or zero for the built-in shader.
    pub look: u64,
    /// Supply [`Loading::Version`]. Each view can ignore the version when it draws no voxels or
    /// already has enough detail.
    pub voxels: Loading,
    /// Set this if the object's triangles move. Their shadows are then never stored, only
    /// those of its voxels.
    pub moves: bool,
}

impl Values {
    /// Compares shadow settings. Shares and fades are checked separately. If either frame draws no
    /// voxels, the shares determine whether the switch changes the shadow.
    fn matches(&self, later: &Self) -> bool {
        let unused = [self, later].map(|own| own.voxels == Loading::Unused);
        let voxels = match unused.contains(&true) {
            true => later.voxels,
            false => self.voxels,
        };
        Self { voxels, ..*self } == *later
    }
}

/// The camera used as a reference for fades and switches between triangles and voxels.
#[derive(Clone, Copy, Debug)]
struct Hold {
    eye: Eye,
    error_scale: f32,
    changing: Changing,
}

/// Distances and scale factors used to estimate how camera motion affects stored shadows.
/// Track objects that may be fading or switching between triangles and voxels.
#[derive(Clone, Copy, Debug)]
struct Changing {
    /// Camera distance to the nearest such object, or infinity if none qualify.
    nearest: f32,
    /// If none qualify, use the nearest object of any kind. Infinity means the map is empty.
    other: f32,
    /// Upper bound on uneven scaling during a switch. A value of 1 means uniform scaling.
    uneven: f32,
}

impl Changing {
    const NOTHING: Self = Self {
        nearest: f32::INFINITY,
        other: f32::INFINITY,
        uneven: 1.,
    };

    fn and(self, more: Self) -> Self {
        Self {
            nearest: self.nearest.min(more.nearest),
            other: self.other.min(more.other),
            uneven: self.uneven.max(more.uneven),
        }
    }

    fn any(&self) -> bool {
        self.nearest < f32::INFINITY
    }
}

impl Hold {
    fn new((view, eye): (&View, &Eye), changing: Changing) -> Self {
        Self {
            eye: *eye,
            error_scale: view.error_scale,
            changing,
        }
    }

    /// Estimates the fractional change in apparent size since the reference frame.
    /// If no object is in transition, use the nearest one because it could start to fade or switch.
    fn drift(&self, (view, eye): (&View, &Eye)) -> f32 {
        let (clip_from_world, viewport, origin) = eye.place();
        let (old_clip_from_world, old_viewport, old_origin) = self.eye.place();
        if eye.voxel_switch() != self.eye.voxel_switch() || origin.w != old_origin.w {
            return f32::INFINITY;
        }

        // With an orthographic camera, objects look the same size at any distance.
        let mut moved = 0.;
        if origin.w != 0. {
            let slack = 5e-7 * origin.abs().max_element() + 1e-6;
            let apart = origin.truncate().distance(old_origin.truncate());
            let Changing { nearest, other, .. } = self.changing;
            let nearest = if self.changing.any() { nearest } else { other };
            moved = (apart - slack).max(0.) / nearest.max(1e-6);
        }
        let ratio = |own: f32, old: f32| (own / old - 1.).abs();
        let scale = |clip: Mat4, viewport: Vec4| pixel_scale(clip, viewport.zw(), 1.);
        let zoomed = ratio(
            scale(clip_from_world, viewport),
            scale(old_clip_from_world, old_viewport),
        );
        let detail = ratio(view.error_scale, self.error_scale);

        let mut turned = 0.;
        if self.changing.uneven > 1.0001 {
            let sides = [0, 1].map(|i| {
                let side = clip_from_world.row(i).truncate();
                let old = old_clip_from_world.row(i).truncate();
                side.distance(old) / old.length()
            });
            turned = self.changing.uneven * sides[0].max(sides[1]);
        }
        moved + zoomed + detail + turned
    }
}

/// Inputs that must agree across frames to reuse a shadow layer.
struct Scene {
    view: View,
    eye: [u32; 64],
    /// Objects whose moving triangles cast shadows directly into the map, outside the layer.
    moving: Vec<Who>,
    objects: Vec<Values>,
    shares: Vec<u32>,
    fades: Vec<Fade>,
    changing: Changing,
}

/// Stored model shadows. The layer can extend beyond the current shadow map so the map can
/// move without redrawing the shadows.
#[derive(Clone)]
pub struct Layer {
    /// Model depths as seen from the light. A zero texel is empty.
    pub depth: w::TextureView,
    /// Region of the current map that may contain shadows, in pixels (left, top, width, height).
    pub scissor: [u32; 4],
    /// Current map width and height in pixels, excluding margins.
    pub size: UVec2,
    /// Offset and depth conversion for reading this layer into the current map.
    pub shift: Shift,
    /// True when an earlier frame filled the layer and it can be reused.
    pub ready: bool,
    /// Layer width and height in texels, including margins.
    full: UVec2,
    /// Bounds of possible shadows in layer coordinates, in the same format as [`Self::scissor`].
    area: [u32; 4],
}

impl Layer {
    fn new(device: &w::Device, format: w::TextureFormat, size: UVec2) -> Self {
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("LODlets model shadow layer"),
            size: w::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Self {
            depth: texture.create_view(&Default::default()),
            scissor: [0, 0, size.x, size.y],
            size,
            shift: Shift::NONE,
            ready: false,
            full: size,
            area: [0, 0, size.x, size.y],
        }
    }

    /// Whether the stored texture includes a margin around the map.
    pub(super) fn is_wide(&self) -> bool {
        self.full != self.size
    }

    /// Converts the layer's shadow bounds to map coordinates and clips them to the map.
    fn place(&mut self, size: UVec2, shift: Shift) {
        let [x, y, width, height] = self.area;
        let low = UVec2::new(x, y).as_ivec2() - shift.texels;
        let high = low + UVec2::new(width, height).as_ivec2();
        // Keep at least one pixel on each axis even if the bounds fall outside the map.
        let last = size.as_ivec2() - 1;
        let low = low.clamp(IVec2::ZERO, last);
        let high = high.clamp(low + 1, last + 1);
        let [low, extent] = [low, high - low].map(|own| own.as_uvec2());
        self.scissor = [low.x, low.y, extent.x, extent.y];
        (self.size, self.shift) = (size, shift);
    }

    /// Starts a depth pass over the entire layer, including any margins beyond [`Self::size`].
    /// Use `load` to clear the depth or keep what earlier passes drew.
    pub fn begin<'e>(
        &self,
        encoder: &'e mut w::CommandEncoder,
        load: w::LoadOp<f32>,
    ) -> w::RenderPass<'e> {
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("LODlets store model shadows"),
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(w::Operations {
                    load,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        let [width, height] = self.full.as_vec2().to_array();
        pass.set_viewport(0., 0., width, height, 0., 1.);
        pass
    }
}

fn bytes(size: UVec2) -> u64 {
    4 * u64::from(size.x) * u64::from(size.y)
}

/// Scene and camera settings for one shadow map, plus its layer if cached.
struct Stored {
    /// Camera used to draw the layer, including any extra coverage around the map.
    camera: Camera,
    scene: Scene,
    layer: Option<Layer>,
    /// True once a later frame has reused this layer without redrawing it.
    reused: bool,
    /// Reference camera used to choose model detail for these shadows.
    hold: Hold,
    /// Value of [`Shadows::number`] for that reference camera.
    number: u64,
}

/// Recent movement and reuse history for one shadow map.
struct Track {
    last: Camera,
    /// Moves since the last turn, zoom or long pause.
    moves: u32,
    /// Consecutive frames with an unchanged camera.
    paused: u32,
    /// Widened draws since the last reuse or reset.
    wasted: u32,
    /// Countdown to the next frame that can use a widened map.
    rest: u32,
}

/// A view prepared for drawing, with the original viewport preserved.
pub struct Placed {
    pub view: FrameView,
    /// Original viewport before widening, in pixels (left, top, width, height).
    pub viewport: UVec4,
    /// For a widened view, draw into a layer and use this shift to read it into the original map.
    /// This is `None` when the view keeps its original coverage.
    pub shift: Option<Shift>,
}

/// Frame information used to detect changes that could affect every shadow map.
#[derive(Clone, PartialEq)]
pub struct Stamp {
    /// Scene identifier.
    pub scene: u64,
    /// Frame number within this scene.
    pub frame: u64,
    /// Model identifier and version for each ready look, or `None` while it loads.
    pub looks: Vec<Option<(u64, u64)>>,
    pub quality: ViewQuality,
}

/// Whether to reuse a shadow layer, defer its redraw or draw it now.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Next {
    Reuse,
    /// A redraw can wait. The estimated change in apparent size sets its priority.
    Late(f32),
    Draw,
}

/// One camera's stored shadows.
#[derive(Default)]
pub struct Shadows {
    views: HashMap<ViewId, Stored>,
    tracks: HashMap<ViewId, Track>,
    hold: Option<Hold>,
    /// Increments whenever [`Self::hold`] selects a new reference camera.
    number: u64,
    /// True if this frame keeps the previous frame's reference camera.
    held: bool,
    stamp: Option<Stamp>,
}

impl Shadows {
    /// Bytes occupied by this camera's cached depth textures.
    pub fn bytes(&self) -> u64 {
        let layers = self.views.values().filter_map(|own| own.layer.as_ref());
        layers.map(|layer| bytes(layer.full)).sum()
    }

    /// Discards this camera's cached shadows. The renderer redraws each shadow map when needed.
    pub fn clear(&mut self) {
        self.views.clear();
    }

    /// Records this frame. Returns `true` for the same or next frame of the same scene with
    /// unchanged looks and quality. Otherwise, any shadow map may need an immediate update.
    /// Discards all stored shadows if [`ViewQuality::shadow_switch`] changed.
    pub fn follows(&mut self, now: Stamp) -> bool {
        // This setting decides what a shadow is drawn with even if the camera and objects stay
        // still, so nothing else shows that stored shadows are out of date.
        let last = self.stamp.replace(now.clone());
        let switch = last.as_ref().map(|last| last.quality.shadow_switch);
        if switch.is_some_and(|switch| switch != now.quality.shadow_switch) {
            self.clear();
        }

        last.is_some_and(|last| {
            let frame = last.frame + 1;
            now == last || now == Stamp { frame, ..last }
        })
    }

    /// Chooses a camera for each view. A map that keeps moving can use a wider, fixed camera
    /// so later frames can read different parts of the same layer.
    ///
    /// Call once per frame before [`Self::hold`]. Put the main camera first in `views`, followed
    /// by its shadow maps. Pass the maximum texture dimension in pixels as `widest` and the
    /// bytes of shadow storage used by other cameras as `used`.
    pub fn place(&mut self, views: &[FrameView], widest: u32, used: u64) -> Vec<Placed> {
        // Reserve space for every map at its original size before budgeting for margins.
        let size = |own: &Camera| bytes(own.viewport.zw());
        let maps = views.iter().skip(1).map(|view| size(&view.camera));
        let mut room = LIMIT.saturating_sub(used).saturating_sub(maps.sum());
        let mut tracks = std::mem::take(&mut self.tracks);
        let mut placed = vec![];
        let mut fresh = false;
        // Moving map closest to an edge, measured as a fraction of its margin.
        let mut tightest: Option<(f32, usize, Camera)> = None;

        for (i, view) in views.iter().enumerate() {
            let now = view.camera;
            let mut own = Placed {
                view: *view,
                viewport: now.viewport,
                shift: None,
            };
            if i == 0 {
                placed.push(own);
                continue;
            }

            // Count repeated moves even if the map stays still for a few frames between them.
            let mut track = tracks.remove(&view.id).unwrap_or(Track {
                last: now,
                moves: 0,
                paused: 0,
                wasted: 0,
                rest: 0,
            });
            let same = now == track.last;
            let moving = !same && shift::only_moved(&now, &track.last);
            track.paused = if same { track.paused + 1 } else { 0 };
            if moving {
                track.moves += 1;
            } else if !same || track.paused > PAUSE {
                track.moves = 0;
            }
            track.rest = track.rest.saturating_sub(1);
            track.last = now;
            let (steady, rest) = (moving && track.moves >= STEADY, track.rest);
            self.tracks.insert(view.id, track);

            let wide = shift::widen(&now).filter(|wide| {
                let more = size(wide) - size(&now);
                rest == 0 && wide.viewport.z.max(wide.viewport.w) <= widest && more <= room
            });
            let Some(wide) = wide else {
                fresh |= moving;
                placed.push(own);
                continue;
            };

            // Reuse the fixed camera if its layer is ready and still covers the requested map.
            let old = self.views.get(&view.id).filter(|old| {
                old.camera.viewport == wide.viewport && old.layer.as_ref().is_some_and(|l| l.ready)
            });
            let old = old.and_then(|old| Some((old.camera, shift::between(&now, &old.camera)?)));
            let chosen = match old {
                Some((camera, (shift, spent))) => {
                    if moving && tightest.is_none_or(|(most, ..)| spent > most) {
                        tightest = Some((spent, i, wide));
                    }
                    Some((camera, shift))
                }
                None if steady => {
                    fresh = true;
                    shift::between(&now, &wide).map(|(shift, _)| (wide, shift))
                }
                None => {
                    fresh |= moving;
                    None
                }
            };
            if let Some((camera, shift)) = chosen {
                room -= size(&camera) - size(&now);
                (own.view.camera, own.shift) = (camera, Some(shift));
            }
            placed.push(own);
        }

        // Recenter one map early to avoid several reaching their edges in the same frame.
        // Skip this if movement already calls for fresh shadows.
        if let Some((_, i, wide)) = tightest.filter(|(spent, ..)| !fresh && *spent > EARLY)
            && let Some((shift, _)) = shift::between(&views[i].camera, &wide)
        {
            (placed[i].view.camera, placed[i].shift) = (wide, Some(shift));
        }
        placed
    }

    /// Returns the reference camera and the shadow maps that can use it to select tiles.
    /// Use the current camera for all other views, or for every view if this returns `None`.
    /// Call once per frame before [`Self::update`] with the same `ids`.
    pub fn hold(&mut self, camera: (&View, &Eye), ids: &[ViewId]) -> Option<(Eye, Seen)> {
        // An empty map gives us no distance to compare with the camera's movement.
        let known = |hold: &Hold| hold.changing.any() || hold.changing.other < f32::INFINITY;
        let hold = self.hold.filter(known);
        let hold = hold.filter(|hold| hold.drift(camera) <= DRIFT);
        self.held = hold.is_some();
        self.number += u64::from(!self.held);
        self.hold = hold.or(Some(Hold::new(camera, Changing::NOTHING)));

        // Views that share a bit must choose tiles together. Use the current camera for the whole
        // group if any view in it needs fresh shadows.
        let stored = |view: usize| self.views.contains_key(&ids[view]);
        let views = Seen::which(ids.len(), |view| view > 0 && stored(view));
        let others = Seen::which(ids.len(), |view| view == 0 || !stored(view));
        Some((hold?.eye, views.without(others)))
    }

    /// Returns one optional layer per view. The main camera always gets `None`. Widened maps
    /// need a layer even when empty. Other maps can get one after two matching frames if space
    /// permits. Draw each layer with [`Layer::ready`] set to false before calling [`Self::stored`].
    ///
    /// Pass the result of [`Self::place`] as `placed`. Keep `views`, `eyes` and `ids` in the same
    /// order, main camera first, and use the cameras chosen by [`Self::place`]. Mismatched lengths
    /// can panic. Pass the bytes of shadow storage used by other cameras as `used`.
    ///
    /// Include every view that might see a scene change in `touched` so its redraw won't wait.
    /// Of the maps that can wait after camera movement, only one refreshes per frame.
    ///
    /// Use the depth `format` of the shadow pipelines and keep it the same across calls.
    pub fn update(
        &mut self,
        (device, format): (&w::Device, w::TextureFormat),
        (views, eyes, ids): (&[View], &[Eye], &[ViewId]),
        placed: &[Placed],
        (objects, touched): (&[Object], Seen),
        used: u64,
    ) -> Vec<Option<Layer>> {
        let mut old = std::mem::take(&mut self.views);
        let mut changing = Changing::NOTHING;

        // Decide which maps need fresh shadows before scheduling any optional redraws.
        let mut maps = vec![];
        for (i, own) in placed.iter().enumerate().skip(1) {
            let size = own.view.camera.viewport.zw();
            if own.viewport.xy() != UVec2::ZERO || bytes(size) == 0 {
                continue;
            }
            // Go by what this view sees. Which other objects are in the list depends on the
            // camera, and turning it must not change the scene.
            let objects = objects.iter().filter(|o| o.shadows && o.seen.by(i));
            let view = (i, &views[i], &eyes[i]);
            let (scene, area) = Scene::new(view, &eyes[0], objects, size);
            // A widened view needs a layer even when there are no shadows to store.
            if scene.objects.is_empty() && own.shift.is_none() {
                continue;
            }
            let last = old.remove(&ids[i]);
            let next = last.as_ref().map_or(Next::Draw, |last| {
                let late = !touched.by(i);
                self.next(last, &scene, (&views[0], &eyes[0]), late)
            });
            maps.push((i, scene, area, last, next));
        }

        spread(maps.iter_mut().map(|(.., next)| next).collect());

        let mut room = LIMIT.saturating_sub(used);
        let mut layers = vec![None; views.len()];
        for (i, scene, area, last, next) in maps {
            let camera = placed[i].view.camera;
            let size = camera.viewport.zw();
            if bytes(size) > room {
                continue;
            }
            changing = changing.and(scene.changing);
            let hold = Hold {
                changing: scene.changing,
                ..self.hold.expect("set by `hold`")
            };
            let number = self.number;

            // Start caching on the second matching frame. Refresh widened maps and previously
            // reused layers immediately.
            let wide = placed[i].shift.is_some();
            let same = last.as_ref().is_some_and(|last| {
                last.scene
                    .matches(&scene, self.held && last.number == number)
            });
            let track = self.tracks.get_mut(&ids[i]).expect("set by `place`");
            let mut own = match last {
                Some(last) if next != Next::Draw => {
                    track.wasted = 0;
                    // Keep tracking transitions visible in the stored shadows.
                    changing = changing.and(last.scene.changing);
                    // If shadows still match, track changes from the new reference camera.
                    let (hold, number) = match next {
                        Next::Reuse if last.number != number => (hold, number),
                        _ => (last.hold, last.number),
                    };
                    Stored {
                        reused: true,
                        hold,
                        number,
                        ..last
                    }
                }
                last => {
                    let reused = last.as_ref().is_some_and(|last| last.reused);
                    if wide {
                        track.wasted += 1;
                        if track.wasted > WASTED {
                            (track.wasted, track.rest) = (0, REST);
                        }
                    }
                    let layer = (wide || same || reused).then(|| {
                        let old = last.and_then(|last| last.layer);
                        let old = old.filter(|old| old.full == size);
                        let new = old.unwrap_or_else(|| Layer::new(device, format, size));
                        Layer {
                            area,
                            ready: false,
                            ..new
                        }
                    });
                    Stored {
                        camera,
                        scene,
                        layer,
                        reused: false,
                        hold,
                        number,
                    }
                }
            };
            if let Some(layer) = &mut own.layer {
                room -= bytes(size);
                let shift = placed[i].shift.unwrap_or(Shift::NONE);
                layer.place(placed[i].viewport.zw(), shift);
            }
            layers[i] = own.layer.clone();
            self.views.insert(ids[i], own);
        }
        if let Some(hold) = &mut self.hold {
            hold.changing = changing;
        }
        layers
    }

    /// Chooses whether to reuse or redraw this layer. Set `late` to allow a short delay
    /// when camera movement changes the level of detail.
    fn next(&self, last: &Stored, scene: &Scene, camera: (&View, &Eye), late: bool) -> Next {
        let ready = last.layer.as_ref().is_some_and(|own| own.ready);
        let held = self.held && last.number == self.number;
        if ready && last.scene.matches(scene, held) {
            return Next::Reuse;
        }
        let drift = last.hold.drift(camera);
        if ready && last.scene.can_wait(scene) && late && drift <= MOST_DRIFT {
            return Next::Late(drift);
        }
        Next::Draw
    }

    /// Mark all layers ready for reuse only after drawing every new layer from [`Self::update`].
    pub fn stored(&mut self) {
        for layer in self.views.values_mut().filter_map(|own| own.layer.as_mut()) {
            layer.ready = true;
        }
    }
}

/// Among maps that can wait, schedule the one with the largest estimated change in apparent size.
fn spread(mut maps: Vec<&mut Next>) {
    let drift = |next: &Next| match next {
        Next::Late(drift) => Some(*drift),
        _ => None,
    };
    maps.retain(|next| drift(next).is_some());
    let furthest = maps.into_iter();
    let furthest = furthest.max_by(|a, b| drift(a).partial_cmp(&drift(b)).expect("not NaN"));
    if let Some(next) = furthest {
        *next = Next::Draw;
    }
}

impl Scene {
    /// Can the later frame reuse these shadows? Set `held` if the reference camera is unchanged.
    fn matches(&self, later: &Self, held: bool) -> bool {
        let mut objects = self.objects.iter().zip(&later.objects);
        let same = (self.view, self.eye) == (later.view, later.eye)
            && self.objects.len() == later.objects.len()
            && objects.all(|(own, later)| own.matches(later))
            && self.shares.len() == later.shares.len()
            && self.fades.len() == later.fades.len();
        if !same || !held {
            // A new reference camera can change the shadow of an object mid-transition.
            return same
                && !self.changing.any()
                && self.shares == later.shares
                && self.fades == later.fades;
        }

        // Allow a fade or switch to start or finish. A jump from one end to the other
        // requires fresh shadows.
        let shares = self.shares.iter().zip(&later.shares);
        let mut fades = self.fades.iter().zip(&later.fades);
        shares
            .into_iter()
            .all(|(&own, &later)| own == later || own == UNDECIDED || later == UNDECIDED)
            && fades.all(|(&own, &later)| own == later || own == Fade::Some || later == Fade::Some)
    }

    /// Checks whether the shadow view and the set of moving objects still match.
    fn can_wait(&self, later: &Self) -> bool {
        // A change in which triangles move could duplicate a shadow or leave it out entirely.
        (self.view, self.eye) == (later.view, later.eye) && self.moving == later.moving
    }

    /// Collects possible shadow casters and the pixel rectangle they can affect.
    fn new<'a>(
        (number, view, eye): (usize, &View, &Eye),
        camera: &Eye,
        objects: impl Iterator<Item = &'a Object<'a>>,
        size: UVec2,
    ) -> (Self, [u32; 4]) {
        let mut scene = Self {
            view: *view,
            eye: bytemuck::cast(*eye),
            moving: vec![],
            objects: vec![],
            shares: vec![],
            fades: vec![],
            changing: Changing::NOTHING,
        };
        let lens = Lens::new(view);
        let origin = camera.place().2;
        let (mut low, mut high) = (Vec2::ONE, -Vec2::ONE);
        for object in objects {
            let moves = object.values.moves;
            if moves {
                scene.moving.push(object.values.who);
            }
            if moves && object.shares.iter().all(|&share| share == 0) {
                continue;
            }
            let world = object.values.world;
            let view_from_object = view.view_from_world * world.as_dmat4();
            let mut seen = false;
            for &(center, radius) in &object.spheres[usize::from(moves)..] {
                if lens.sees_inside(view_from_object, center, radius) {
                    seen = true;
                    let clip_from_object = view.clip_from_view * view_from_object.as_mat4();
                    let (a, b) = area(clip_from_object, center, radius, lens.perspective);
                    (low, high) = (low.min(a), high.max(b));
                }
            }
            if seen {
                let fades = if moves { &[] } else { object.fades };
                let switching = object.shares.contains(&UNDECIDED);
                let changes = switching || object.earlier || fades.contains(&Fade::Some);
                if changes || !scene.changing.any() {
                    let turn = Mat3A::from_mat4(world);
                    let near = object.spheres.map(|(center, radius)| {
                        let center = world.transform_point3(center);
                        center.distance(origin.truncate()) - stretch(turn) * radius
                    });
                    let near = near[0].min(near[1]).max(0.);
                    // A stretched object can look wider as the camera turns, delaying
                    // the switch to voxels.
                    scene.changing = scene.changing.and(Changing {
                        nearest: if changes { near } else { f32::INFINITY },
                        other: near,
                        uneven: if switching { uneven(turn) } else { 1. },
                    });
                }
                let voxels = if object.shares.iter().all(|&share| share == 0) {
                    Loading::Unused
                } else if object.settled.by(number) {
                    Loading::Settled
                } else {
                    object.values.voxels
                };
                scene.objects.push(Values {
                    voxels,
                    ..object.values
                });
                // Track only the pieces. The merged share jumps from zero to full when the last
                // piece switches, even if the shadow barely changes.
                let shares = object.shares.iter().zip(object.sums);
                let shares = shares.filter(|(_, sums)| !**sums);
                scene.shares.extend(shares.map(|(share, _)| share));
                scene.fades.extend(fades);
            }
        }

        // Flip Y when converting from clip coordinates to texels. Pad by two texels for rounding.
        let texel = |p: Vec2| (0.5 * p + 0.5) * size.as_vec2();
        let limit = |p: Vec2| p.clamp(Vec2::ZERO, size.as_vec2()).as_uvec2();
        let start = limit((texel(Vec2::new(low.x, -high.y)) - 2.).floor());
        let start = start.min(size.saturating_sub(UVec2::ONE));
        let end = limit((texel(Vec2::new(high.x, -low.y)) + 2.).ceil()).max(start);
        let area = [start.x, start.y, end.x - start.x, end.y - start.y];
        (scene, area)
    }
}

/// Bounds the projected sphere in normalized device coordinates. For perspective
/// views, conservatively use the entire image.
fn area(clip: Mat4, center: Vec3, radius: f32, perspective: bool) -> (Vec2, Vec2) {
    if perspective {
        return (-Vec2::ONE, Vec2::ONE);
    }
    let middle: Vec4 = clip * center.extend(1.);
    let reach = [0, 1].map(|i| radius * clip.row(i).truncate().length());
    let reach = Vec2::from_array(reach) / middle.w;
    let middle = middle.xy() / middle.w;
    (middle - reach, middle + reach)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::{Camera, FrameView};
    use glam::{
        DMat4, DVec3,
        camera::rh::proj::directx::{orthographic, perspective_infinite_reverse},
        dcamera::rh::view::look_at_mat4,
    };
    use lodlets_core::rules::ALL;

    /// A camera as [`Hold`] needs it.
    fn seer(lens: Mat4, place: DMat4, detail: f32) -> (View, Eye) {
        let camera = Camera::new(place, lens, UVec2::new(1500, 1000));
        let mut view = FrameView::new(ViewId([0; 3]), camera);
        view.detail = detail;
        (view.view(1.), Eye::new(&view, (1., 1.), [0; 2]))
    }

    /// Checks how camera motion, zoom and detail settings affect the estimate of size change.
    #[test]
    fn the_drift_covers_every_change_in_size() {
        let camera = |eye: DVec3, turn: f64, zoom: f32, detail: f32| {
            let ahead = DVec3::new(turn.sin(), -0.3, -turn.cos());
            let lens = perspective_infinite_reverse(0.8 * zoom, 1.5, 0.1);
            seer(lens, look_at_mat4(eye, eye + ahead, DVec3::Y), detail)
        };
        for eye in [DVec3::new(1.3, 9., 2.1), DVec3::new(-30_000., 80., 0.)] {
            let first = camera(eye, 0., 1., 1.);
            let hold = |nearest: f32, uneven: f32| {
                let changing = Changing {
                    nearest,
                    uneven,
                    ..Changing::NOTHING
                };
                Hold::new((&first.0, &first.1), changing)
            };
            let drift = |hold: Hold, (view, eye): (View, Eye)| hold.drift((&view, &eye));

            // Turning in place should only matter for unevenly scaled objects.
            for i in 0..100 {
                let turned = camera(eye, 0.1 * f64::from(i), 1., 1.);
                assert!(drift(hold(5., 1.), turned) < 1e-3);
            }
            let turned = camera(eye, 0.1, 1., 1.);
            assert!(drift(hold(5., 1.7), turned) > DRIFT);

            // A step of the same length changes the apparent size of nearby objects more.
            let step = |x: f64| camera(eye + x * DVec3::X, 0., 1., 1.);
            for (nearest, x, expected) in [(100., 1., 0.01), (10., 1., 0.1), (1e4, 10., 1e-3)] {
                let found = drift(hold(nearest, 1.), step(x));
                assert!((found - expected).abs() < 0.03 * expected, "{found}");
            }
            assert!(drift(hold(0., 1.), step(0.1)) > DRIFT);
            // With no transitions in progress, the nearest object sets the movement limit.
            let mut settled = hold(f32::INFINITY, 1.);
            settled.changing.other = 100.;
            assert!(drift(settled, step(1.)) < DRIFT && drift(settled, step(50.)) > DRIFT);

            assert!(drift(hold(100., 1.), camera(eye, 0., 1.1, 1.)) > DRIFT);
            assert!(drift(hold(100., 1.), camera(eye, 0., 1., 1.1)) > DRIFT);
        }

        // Moving an orthographic camera preserves apparent size. Zooming changes it.
        let parallel = |eye: DVec3, half: f32| {
            let lens = orthographic(-half, half, -half, half, 100., 0.);
            seer(lens, look_at_mat4(eye, eye - DVec3::Z, DVec3::Y), 1.)
        };
        let (view, eye) = parallel(DVec3::ZERO, 10.);
        let near = Changing {
            nearest: 0.,
            ..Changing::NOTHING
        };
        let hold = Hold::new((&view, &eye), near);
        let (view, eye) = parallel(DVec3::new(50., 3., 0.), 10.);
        assert!(hold.drift((&view, &eye)) < 1e-3);
        let (view, eye) = parallel(DVec3::ZERO, 11.);
        assert!(hold.drift((&view, &eye)) > DRIFT);
    }

    #[test]
    fn maps_that_can_wait_are_redrawn_one_at_a_time() {
        use Next::*;
        for (mut maps, expected) in [
            (
                [Late(0.06), Reuse, Late(0.08), Late(0.07)],
                [Late(0.06), Reuse, Draw, Late(0.07)],
            ),
            // A required redraw must still leave room for one deferred redraw.
            (
                [Late(0.06), Draw, Late(0.08), Reuse],
                [Late(0.06), Draw, Draw, Reuse],
            ),
            ([Reuse, Reuse, Reuse, Late(0.)], [Reuse, Reuse, Reuse, Draw]),
            ([Reuse; 4], [Reuse; 4]),
        ] {
            spread(maps.iter_mut().collect());
            assert!(maps == expected, "{maps:?}");
        }
    }

    #[test]
    fn only_maps_that_keep_moving_get_a_wider_camera() {
        let size = UVec2::splat(2048);
        let map = |x: f64, turn: f64| {
            let lens = orthographic(-10., 10., -10., 10., 100., 0.);
            let view = DMat4::from_rotation_z(turn) * DMat4::from_translation(x * DVec3::X);
            FrameView::new(ViewId([1, 0, 0]), Camera::shadow(view, lens, size))
        };
        let lens = perspective_infinite_reverse(0.8, 1.5, 0.1);
        let camera = Camera::new(DMat4::IDENTITY, lens, size);
        let camera = FrameView::new(ViewId([0; 3]), camera);
        let wide = |shadows: &mut Shadows, map, widest, used| {
            let placed = shadows.place(&[camera, map], widest, used);
            assert!(placed[0].view == camera && placed[0].shift.is_none());
            assert_eq!(placed[1].viewport, map.camera.viewport);
            assert_eq!(placed[1].shift.is_some(), placed[1].view != map);
            placed[1].shift.is_some()
        };

        // A long pause resets the move count.
        let mut shadows = Shadows::default();
        for i in 0..40 {
            let x = f64::from(i / 12);
            assert!(!wide(&mut shadows, map(x, 0.), 8192, 0), "frame {i}");
        }

        // A second move after a short pause qualifies. Turning resets the count.
        let mut shadows = Shadows::default();
        let steps = [(0., 0.), (0., 0.), (1., 0.), (1., 0.), (2., 0.), (3., 0.)];
        let turns = [(4., 0.1), (5., 0.2), (6., 0.3)];
        let steps = steps.into_iter().chain(turns);
        let found = steps.map(|(x, turn)| wide(&mut shadows, map(x, turn), 8192, 0));
        assert_eq!(
            found.collect::<Vec<_>>(),
            [false, false, false, false, true, true, false, false, false]
        );

        // Check both the texture dimension limit and the shared memory budget.
        for (widest, used, expected) in [
            (2304, 0, true),
            (2303, 0, false),
            (8192, LIMIT - 4 * 2304 * 2304, true),
            (8192, LIMIT - 4 * 2304 * 2304 + 1, false),
        ] {
            let mut shadows = Shadows::default();
            let found = [0., 1., 2.].map(|x| wide(&mut shadows, map(x, 0.), widest, used));
            assert_eq!(found, [false, false, expected], "{widest} and {used}");
        }
    }

    #[test]
    fn objects_may_start_or_finish_a_change_but_not_skip_it() {
        let camera = seer(
            perspective_infinite_reverse(0.8, 1.5, 0.1),
            look_at_mat4(DVec3::ZERO, -DVec3::Z, DVec3::Y),
            1.,
        );
        let scene = |share: u32, fade: Fade, nearest: f32| Scene {
            view: camera.0,
            eye: bytemuck::cast(camera.1),
            moving: vec![],
            objects: vec![],
            shares: vec![0, share],
            fades: vec![Fade::None, fade],
            changing: Changing {
                nearest,
                ..Changing::NOTHING
            },
        };
        let still = || scene(0, Fade::None, f32::INFINITY);
        let switching = || scene(UNDECIDED, Fade::None, 50.);
        let fading = || scene(0, Fade::Some, 50.);
        let voxels = || scene(ALL, Fade::None, f32::INFINITY);
        let gone = || scene(0, Fade::All, f32::INFINITY);

        // Only a shared reference camera allows reuse during a fade or switch.
        for (from, to) in [
            (still(), switching()),
            (switching(), voxels()),
            (switching(), switching()),
            (still(), fading()),
            (fading(), gone()),
        ] {
            assert!(from.matches(&to, true) && to.matches(&from, true));
            assert!(!from.matches(&to, false) && !to.matches(&from, false));
        }
        assert!(!still().matches(&voxels(), true));
        assert!(!still().matches(&gone(), true));

        // After a larger move, objects outside a transition can still reuse their shadows.
        assert!(still().matches(&still(), false));
        assert!(voxels().matches(&voxels(), false));
    }

    /// Merging voxels alone allows reuse. When triangles start or stop moving, refresh the layer
    /// immediately because it excludes moving triangles.
    #[test]
    fn changes_to_parts_need_new_shadows_only_if_they_show() {
        let (view, eye) = seer(
            perspective_infinite_reverse(0.8, 1.5, 0.1),
            look_at_mat4(DVec3::ZERO, -DVec3::Z, DVec3::Y),
            1.,
        );
        // Only view 2 already has enough voxel detail.
        let make = |shares: [u32; 3], moves, version, number| {
            let object = Object {
                spheres: [(Vec3::ZERO, 1.); 2],
                values: Values {
                    who: Who::Tile {
                        scene: 0,
                        version: 0,
                    },
                    world: Mat4::from_translation(-20. * Vec3::Z),
                    mode: HandoffMode::Auto,
                    error: 1.,
                    voxel_size: 1.,
                    fade_out: 1.,
                    look: 0,
                    voxels: Loading::Version(version),
                    moves,
                },
                shares: &shares,
                sums: &[true, false, false],
                fades: &[],
                earlier: false,
                shadows: true,
                seen: Seen::ALL,
                settled: Seen::which(3, |view| view == 2),
            };
            let size = UVec2::new(1500, 1000);
            Scene::new((number, &view, &eye), &eye, [&object].into_iter(), size).0
        };
        let blown = |shares, moves| make(shares, moves, 0, 1);
        let scene = |shares| blown(shares, false);
        let (switching, voxels) = (scene([0, ALL, UNDECIDED]), scene([ALL; 3]));
        assert!(switching.matches(&voxels, true) && voxels.matches(&switching, true));
        let early = scene([0, 0, ALL]);
        assert!(!early.matches(&voxels, true) && early.can_wait(&voxels));

        let [still, moving] = [false, true].map(|moves| blown([0; 3], moves));
        assert!(!still.can_wait(&moving) && !moving.can_wait(&still));
        assert!(moving.can_wait(&blown([0, 0, ALL], true)));

        // Only views that need the newly loaded detail must redraw.
        for (number, same) in [(1, false), (2, true)] {
            let [before, after] = [3, 4].map(|version| make([ALL; 3], false, version, number));
            assert_eq!(before.matches(&after, true), same, "view {number}");
        }
        assert!(!make([ALL; 3], false, 3, 1).matches(&make([ALL; 3], false, 3, 2), true));

        // At the boundary between triangles and a transition, matching shares can allow reuse
        // despite a version change. Once both frames use voxels, the version matters.
        let make = |shares, version| make(shares, false, version, 1);
        let [before, after] = [(0, 3), (UNDECIDED, 4)].map(|(share, v)| make([0, share, 0], v));
        assert!(before.matches(&after, true) && after.matches(&before, true));
        assert!(!before.matches(&after, false));
        assert!(!after.matches(&make([0, UNDECIDED, 0], 5), true));
        assert!(!before.matches(&make([0, ALL, 0], 3), true));
    }

    #[test]
    fn only_stored_maps_go_by_an_earlier_camera() {
        let camera = |x: f64| {
            let eye = DVec3::new(x, 0., 0.);
            let lens = perspective_infinite_reverse(0.8, 1.5, 0.1);
            seer(lens, look_at_mat4(eye, eye - DVec3::Z, DVec3::Y), 1.)
        };
        let ids: Vec<_> = (0..70).map(|id| ViewId([id, 0, 0])).collect();
        let first = camera(0.);
        // Simulate stored maps with known distances from the starting camera.
        let shadows = |maps: &[usize], changing: Changing| {
            let stored = |&map: &usize| {
                let scene = Scene {
                    view: first.0,
                    eye: bytemuck::cast(first.1),
                    moving: vec![],
                    objects: vec![],
                    shares: vec![],
                    fades: vec![],
                    changing,
                };
                let stored = Stored {
                    camera: Camera::new(DMat4::IDENTITY, Mat4::IDENTITY, UVec2::ONE),
                    scene,
                    layer: None,
                    reused: false,
                    hold: Hold::new((&first.0, &first.1), changing),
                    number: 0,
                };
                (ids[map], stored)
            };
            Shadows {
                views: maps.iter().map(stored).collect(),
                hold: Some(Hold::new((&first.0, &first.1), changing)),
                ..Default::default()
            }
        };
        let near = Changing {
            nearest: 100.,
            ..Changing::NOTHING
        };
        let hold = |mut shadows: Shadows, ids: &[ViewId], x: f64| {
            let (view, eye) = camera(x);
            shadows.hold((&view, &eye), ids).map(|(_, views)| views)
        };

        // Only maps 1 and 3 can use the earlier camera.
        let found = hold(shadows(&[1, 3], near), &ids[..4], 1.).unwrap();
        assert_eq!(
            [0, 1, 2, 3].map(|view| found.by(view)),
            [false, true, false, true]
        );
        // Views 63 and up share a bit, so one missing map rules out the entire group.
        let all: Vec<_> = (1..70).collect();
        assert!(hold(shadows(&all, near), &ids, 1.).unwrap().by(65));
        assert!(!hold(shadows(&all[..66], near), &ids, 1.).unwrap().by(65));

        // A large move or an unknown distance forces a new reference camera.
        assert!(hold(shadows(&[1], near), &ids[..2], 10.).is_none());
        assert!(hold(shadows(&[1], Changing::NOTHING), &ids[..2], 1.).is_none());

        // A new `shadow_switch` can change what still objects cast, so nothing stays stored.
        let stamp = |quality| Stamp {
            scene: 0,
            frame: 0,
            looks: vec![],
            quality,
        };
        let mut stored = shadows(&[1, 3], near);
        let high = ViewQuality::HIGH;
        stored.follows(stamp(high));
        stored.follows(stamp(ViewQuality {
            voxel_size: 3.,
            ..high
        }));
        assert_eq!(stored.views.len(), 2);
        stored.follows(stamp(ViewQuality {
            shadow_switch: 0.,
            ..high
        }));
        assert!(stored.views.is_empty());
    }
}

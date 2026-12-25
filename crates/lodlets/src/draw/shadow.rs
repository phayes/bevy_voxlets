//! Reuse shadows when the light's view and the models casting shadows stay the same.
//! Small camera movements can leave a fading model's shadow slightly behind.
use super::{
    ids::{Key, ViewId},
    plan::Fade,
    view::{Lens, Seen, View, stretch, uneven},
    voxels::Eye,
};
use glam::{Mat3A, Mat4, UVec2, UVec4, Vec2, Vec3, Vec4, Vec4Swizzles};
use lodlets_core::rules::{HandoffMode, UNDECIDED, pixel_scale};
use std::collections::HashMap;
use wgpu as w;

/// Maximum bytes for cached model shadow layers across all cameras.
const LIMIT: u64 = 64 << 20;

/// Allow up to 5% estimated change in apparent size before updating the reference camera.
const DRIFT: f32 = 0.05;

/// A model placed in the world, or a tile whose objects are all drawn in the same way.
pub struct Object<'a> {
    /// The spheres around the triangles and around the voxels, before [`Values::world`].
    pub spheres: [(Vec3, f32); 2],
    pub values: Values,
    /// Fraction of each part drawn as voxels, or `UNDECIDED` during a transition.
    pub shares: &'a [u32],
    /// Number of pieces each part combines, from [`Part::merges`](crate::Part::merges).
    pub merges: &'a [usize],
    /// Fade state for each chunk of placements as seen by the camera.
    pub fades: &'a [Fade],
    /// Set when only the earlier camera from [`Shadows::hold`] lets us draw the tile as a group.
    pub earlier: bool,
    pub shadows: bool,
    pub seen: Seen,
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
    /// The version of the voxels, which changes when some are loaded or dropped.
    pub voxels: u64,
    /// Set this if the object's triangles move. Their shadows are then never stored, only
    /// those of its voxels.
    pub moves: bool,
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
    objects: Vec<Values>,
    shares: Vec<u32>,
    fades: Vec<Fade>,
    changing: Changing,
}

/// A cached depth map containing only model shadows.
#[derive(Clone)]
pub struct Layer {
    pub depth: w::TextureView,
    /// Rectangle that may contain shadows, in pixels (left, top, width, height).
    pub scissor: [u32; 4],
    pub size: UVec2,
    /// True when an earlier frame filled the layer and it can be reused.
    pub ready: bool,
}

impl Layer {
    fn new(device: &w::Device, format: w::TextureFormat, size: UVec2, scissor: [u32; 4]) -> Self {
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
            scissor,
            size,
            ready: false,
        }
    }

    /// Starts a depth pass. Use `load` to clear the layer or preserve earlier draws.
    pub fn begin<'e>(
        &self,
        encoder: &'e mut w::CommandEncoder,
        load: w::LoadOp<f32>,
    ) -> w::RenderPass<'e> {
        encoder.begin_render_pass(&w::RenderPassDescriptor {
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
        })
    }
}

fn bytes(size: UVec2) -> u64 {
    4 * u64::from(size.x) * u64::from(size.y)
}

/// What one shadow map had in it.
struct Stored {
    scene: Scene,
    layer: Option<Layer>,
    /// True once a later frame has reused this layer without redrawing it.
    reused: bool,
}

/// One camera's stored shadows.
#[derive(Default)]
pub struct Shadows {
    views: HashMap<ViewId, Stored>,
    hold: Option<Hold>,
    /// True if this frame keeps the previous frame's reference camera.
    held: bool,
}

impl Shadows {
    /// Bytes occupied by this camera's cached depth textures.
    pub fn bytes(&self) -> u64 {
        let layers = self.views.values().filter_map(|own| own.layer.as_ref());
        layers.map(|layer| bytes(layer.size)).sum()
    }

    /// Discards this camera's cached shadows. The renderer redraws each shadow map when needed.
    pub fn clear(&mut self) {
        self.views.clear();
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
        self.hold = hold.or(Some(Hold::new(camera, Changing::NOTHING)));

        // Views that share a bit must choose tiles together. Use the current camera for the whole
        // group if any view in it needs fresh shadows.
        let stored = |view: usize| self.views.contains_key(&ids[view]);
        let views = Seen::which(ids.len(), |view| view > 0 && stored(view));
        let others = Seen::which(ids.len(), |view| view == 0 || !stored(view));
        Some((hold?.eye, views.without(others)))
    }

    /// Returns an optional layer per view. Unchanged shadow views can get a layer if
    /// space permits. Draw every new layer before calling [`Self::stored`].
    ///
    /// Keep `views`, `eyes` and `ids` in the same order, camera first. Supply one viewport
    /// per shadow map, excluding the camera. Mismatched lengths can panic. Pass other
    /// cameras' cached bytes in `used`. The camera's own entry is always `None`.
    ///
    /// `format` must be the depth format of the pipelines that draw the shadows. Keep it the
    /// same across calls.
    pub fn update(
        &mut self,
        (device, format): (&w::Device, w::TextureFormat),
        (views, eyes, ids): (&[View], &[Eye], &[ViewId]),
        viewports: impl Iterator<Item = UVec4>,
        objects: &[Object],
        used: u64,
    ) -> Vec<Option<Layer>> {
        let mut old = std::mem::take(&mut self.views);
        let mut changing = Changing::NOTHING;
        let mut room = LIMIT.saturating_sub(used);
        let mut layers = vec![None; views.len()];
        for (i, viewport) in (1..).zip(viewports) {
            let id = ids[i];
            let size = viewport.zw();
            if viewport.xy() != UVec2::ZERO || bytes(size) == 0 || bytes(size) > room {
                continue;
            }
            // Go by what this view sees. Which other objects are in the list depends on the
            // camera, and turning it must not change the scene.
            let objects = objects.iter().filter(|o| o.shadows && o.seen.by(i));
            let (scene, scissor) = Scene::new((&views[i], &eyes[i]), &eyes[0], objects, size);
            if scene.objects.is_empty() {
                continue;
            }
            changing = changing.and(scene.changing);

            // Start storing shadows after two matching frames. If a previous frame reused the
            // layer, refresh it immediately when the scene changes.
            let last = old.remove(&id);
            let same = last
                .as_ref()
                .is_some_and(|last| last.scene.matches(&scene, self.held));
            let own = match last {
                Some(last) if same && last.layer.as_ref().is_some_and(|own| own.ready) => {
                    // Keep tracking transitions visible in the stored shadows.
                    changing = changing.and(last.scene.changing);
                    Stored {
                        reused: true,
                        ..last
                    }
                }
                Some(last) if same || last.reused => {
                    // Both dimensions of the scissor rectangle must be positive.
                    let [x, y, width, height] = scissor;
                    let scissor = [x, y, width.max(1), height.max(1)];
                    let old = last.layer.filter(|own| own.size == size);
                    let layer = match old {
                        Some(old) => Layer {
                            scissor,
                            ready: false,
                            ..old
                        },
                        None => Layer::new(device, format, size, scissor),
                    };
                    Stored {
                        scene,
                        layer: Some(layer),
                        reused: false,
                    }
                }
                _ => Stored {
                    scene,
                    layer: None,
                    reused: false,
                },
            };
            if own.layer.is_some() {
                room -= bytes(size);
            }
            layers[i] = own.layer.clone();
            self.views.insert(id, own);
        }
        if let Some(hold) = &mut self.hold {
            hold.changing = changing;
        }
        layers
    }

    /// Mark all layers ready for reuse only after drawing every new layer from [`Self::update`].
    pub fn stored(&mut self) {
        for layer in self.views.values_mut().filter_map(|own| own.layer.as_mut()) {
            layer.ready = true;
        }
    }
}

impl Scene {
    /// Can the later frame reuse these shadows? Set `held` if the reference camera is unchanged.
    fn matches(&self, later: &Self, held: bool) -> bool {
        let same = (self.view, self.eye) == (later.view, later.eye)
            && self.objects == later.objects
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

    /// Collects possible shadow casters and the pixel rectangle they can affect.
    fn new<'a>(
        (view, eye): (&View, &Eye),
        camera: &Eye,
        objects: impl Iterator<Item = &'a Object<'a>>,
        size: UVec2,
    ) -> (Self, [u32; 4]) {
        let mut scene = Self {
            view: *view,
            eye: bytemuck::cast(*eye),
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
                scene.objects.push(object.values);
                // Track only the pieces. The merged share jumps from zero to full when the last
                // piece switches, even if the shadow barely changes.
                let shares = object.shares.iter().zip(object.merges);
                let shares = shares.filter(|(_, merges)| **merges == 0);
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
    fn objects_may_start_or_finish_a_change_but_not_skip_it() {
        let camera = seer(
            perspective_infinite_reverse(0.8, 1.5, 0.1),
            look_at_mat4(DVec3::ZERO, -DVec3::Z, DVec3::Y),
            1.,
        );
        let scene = |share: u32, fade: Fade, nearest: f32| Scene {
            view: camera.0,
            eye: bytemuck::cast(camera.1),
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

    /// Switching to merged voxels alone shouldn't invalidate a cached shadow.
    #[test]
    fn merged_parts_do_not_need_new_shadows() {
        let (view, eye) = seer(
            perspective_infinite_reverse(0.8, 1.5, 0.1),
            look_at_mat4(DVec3::ZERO, -DVec3::Z, DVec3::Y),
            1.,
        );
        let scene = |shares: [u32; 3]| {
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
                    voxels: 0,
                    moves: false,
                },
                shares: &shares,
                merges: &[2, 0, 0],
                fades: &[],
                earlier: false,
                shadows: true,
                seen: Seen::ALL,
            };
            let size = UVec2::new(1500, 1000);
            Scene::new((&view, &eye), &eye, [&object].into_iter(), size).0
        };
        let (switching, voxels) = (scene([0, ALL, UNDECIDED]), scene([ALL; 3]));
        assert!(switching.matches(&voxels, true) && voxels.matches(&switching, true));
        assert!(!scene([0, 0, ALL]).matches(&voxels, true));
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
                    objects: vec![],
                    shares: vec![],
                    fades: vec![],
                    changing,
                };
                let stored = Stored {
                    scene,
                    layer: None,
                    reused: false,
                };
                (ids[map], stored)
            };
            Shadows {
                views: maps.iter().map(stored).collect(),
                hold: Some(Hold::new((&first.0, &first.1), changing)),
                held: false,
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
    }
}

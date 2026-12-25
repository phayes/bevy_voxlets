//! Reuses model shadows while the light view and the models casting shadows stay unchanged.
use super::{
    ids::{Key, ViewId},
    plan::Fade,
    view::{Lens, Seen, View, uneven},
    voxels::Eye,
};
use glam::{Mat3A, Mat4, UVec2, UVec4, Vec2, Vec3, Vec4, Vec4Swizzles};
use lodlets_core::rules::{UNDECIDED, pixel_scale};
use std::collections::HashMap;
use wgpu as w;

/// Maximum bytes for cached model shadow layers across all cameras.
const LIMIT: u64 = 64 << 20;

/// A model placed in the world, or a tile whose objects are all drawn in the same way.
pub struct Object<'a> {
    /// The spheres around the triangles and around the voxels, before [`Values::world`].
    pub spheres: [(Vec3, f32); 2],
    pub values: Values,
    /// Fraction of each part drawn as voxels, or `UNDECIDED` during a transition.
    pub shares: &'a [u32],
    /// Fade state for each chunk of placements as seen by the camera.
    pub fades: &'a [Fade],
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

/// Camera settings that can change shadows as objects fade or switch from triangles to voxels.
#[derive(Clone, Copy, Debug)]
struct Seer {
    /// Pixels per world unit at a depth of one world unit.
    scale: f32,
    /// See [`View::error_scale`]. Objects fade out later in a camera with more detail.
    error_scale: f32,
    /// Camera position with one in W, or all zero when distance has no effect on apparent size.
    eye: Vec4,
    /// Where the camera's right and up directions lead on screen. Saved only when turning can
    /// change shadows.
    turned: Option<[Vec3; 2]>,
}

impl Seer {
    /// Set `turns` to include the viewing direction in future comparisons.
    fn new((view, eye): (&View, &Eye), turns: bool) -> Self {
        let (clip_from_world, viewport, origin) = eye.place();
        let sides = [0, 1].map(|i| clip_from_world.row(i).truncate());
        Self {
            scale: pixel_scale(clip_from_world, viewport.zw(), 1.),
            error_scale: view.error_scale,
            eye: origin * origin.w,
            turned: turns.then_some(sides),
        }
    }

    /// Ignore tiny changes in position and scale that rounding can introduce when the camera
    /// turns in place. If saved, the viewing direction must match exactly.
    fn matches(&self, other: &Self) -> bool {
        let slack = 5e-7 * self.eye.abs().max_element() + 1e-6;
        (self.scale - other.scale).abs() <= 1e-5 * self.scale
            && self.error_scale == other.error_scale
            && self.eye.abs_diff_eq(other.eye, slack)
            && self.turned == other.turned
    }
}

/// Inputs that must agree across frames to reuse a shadow layer.
struct Scene {
    view: View,
    eye: [u32; 64],
    /// Include the camera when its distance affects a voxel transition or fade.
    camera: Option<Seer>,
    objects: Vec<Values>,
    shares: Vec<u32>,
    fades: Vec<Fade>,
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

/// One camera's stored shadows.
#[derive(Default)]
pub struct Shadows(HashMap<ViewId, (Scene, Option<Layer>)>);

impl Shadows {
    /// Bytes occupied by this camera's cached depth textures.
    pub fn bytes(&self) -> u64 {
        let layers = self.0.values().filter_map(|(_, layer)| layer.as_ref());
        layers.map(|layer| bytes(layer.size)).sum()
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
        let mut old = std::mem::take(&mut self.0);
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
            let camera = (&views[0], &eyes[0]);
            let (scene, scissor) = Scene::new((&views[i], &eyes[i]), camera, objects, size);
            if scene.objects.is_empty() {
                continue;
            }
            // Allocate a shadow layer after two matching frames. Keep comparing against the
            // first frame so small camera movements eventually add up to a detectable change.
            let last = old.remove(&id).filter(|(last, _)| last.matches(&scene));
            let (scene, layer) = match last {
                Some((last, layer)) => (last, Some(layer)),
                None => (scene, None),
            };
            let layer = layer.map(|layer| {
                layer.unwrap_or_else(|| {
                    // Both dimensions of the scissor rectangle must be positive.
                    let [x, y, width, height] = scissor;
                    let scissor = [x, y, width.max(1), height.max(1)];
                    Layer::new(device, format, size, scissor)
                })
            });
            if layer.is_some() {
                room -= bytes(size);
            }
            layers[i] = layer.clone();
            self.0.insert(id, (scene, layer));
        }
        layers
    }

    /// Mark all layers ready for reuse only after drawing every new layer from [`Self::update`].
    pub fn stored(&mut self) {
        for (_, layer) in self.0.values_mut() {
            if let Some(layer) = layer {
                layer.ready = true;
            }
        }
    }
}

impl Scene {
    /// Checks whether the two frames can share a shadow layer.
    fn matches(&self, other: &Self) -> bool {
        let cameras = match (&self.camera, &other.camera) {
            (Some(own), Some(other)) => own.matches(other),
            (own, other) => own.is_none() && other.is_none(),
        };
        cameras
            && (self.view, self.eye) == (other.view, other.eye)
            && self.objects == other.objects
            && self.shares == other.shares
            && self.fades == other.fades
    }

    /// Collects possible shadow casters and the pixel rectangle they can affect.
    fn new<'a>(
        (view, eye): (&View, &Eye),
        camera: (&View, &Eye),
        objects: impl Iterator<Item = &'a Object<'a>>,
        size: UVec2,
    ) -> (Self, [u32; 4]) {
        let mut scene = Self {
            view: *view,
            eye: bytemuck::cast(*eye),
            camera: None,
            objects: vec![],
            shares: vec![],
            fades: vec![],
        };
        let lens = Lens::new(view);
        let (mut low, mut high) = (Vec2::ONE, -Vec2::ONE);
        // Track whether to compare camera position and scale, and whether to check direction too.
        let (mut placed, mut turns) = (false, false);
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
                placed |= switching || fades.contains(&Fade::Some);
                // Turning can change how large a stretched object appears on screen,
                // which can change when it switches to voxels.
                turns |= switching && uneven(Mat3A::from_mat4(world)) > 1.0001;
                scene.objects.push(object.values);
                scene.shares.extend(object.shares);
                scene.fades.extend(fades);
            }
        }

        scene.camera = placed.then(|| Seer::new(camera, turns));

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
        DVec3,
        camera::rh::proj::directx::{orthographic, perspective_infinite_reverse},
        dcamera::rh::view::look_at_mat4,
    };

    #[test]
    fn only_changes_that_affect_shadows_count() {
        let seer = |eye: DVec3, turn: f64, zoom: f32, detail: f32, turns: bool| {
            let ahead = DVec3::new(turn.sin(), -0.3, -turn.cos());
            let lens = perspective_infinite_reverse(0.8 * zoom, 1.5, 0.1);
            let place = look_at_mat4(eye, eye + ahead, DVec3::Y);
            let camera = Camera::new(place, lens, UVec2::new(1500, 1000));
            let mut view = FrameView::new(ViewId([0; 3]), camera);
            view.detail = detail;
            Seer::new((&view.view(1.), &Eye::new(&view, (1., 1.), [0; 2])), turns)
        };
        for eye in [DVec3::new(1.3, 9., 2.1), DVec3::new(-30_000., 80., 0.)] {
            let first = seer(eye, 0., 1., 1., false);
            for i in 0..100 {
                let turned = seer(eye, 0.1 * f64::from(i), 1., 1., false);
                assert!(first.matches(&turned), "{turned:?} instead of {first:?}");
            }
            assert!(!first.matches(&seer(eye + 0.1 * DVec3::X, 0., 1., 1., false)));
            assert!(!first.matches(&seer(eye, 0., 1.001, 1., false)));
            assert!(!first.matches(&seer(eye, 0., 1., 1.1, false)));

            // The direction matters if objects are stretched.
            let stretched = seer(eye, 0., 1., 1., true);
            assert!(stretched.matches(&seer(eye, 0., 1., 1., true)));
            assert!(!stretched.matches(&seer(eye, 0.1, 1., 1., true)));
            assert!(!stretched.matches(&first));
        }

        // Without perspective, only the scale matters and not the place.
        let parallel = |eye: DVec3, half: f32| {
            let lens = orthographic(-half, half, -half, half, 100., 0.);
            let place = look_at_mat4(eye, eye - DVec3::Z, DVec3::Y);
            let view = FrameView::new(ViewId([0; 3]), Camera::new(place, lens, UVec2::splat(1000)));
            Seer::new((&view.view(1.), &Eye::new(&view, (1., 1.), [0; 2])), false)
        };
        let first = parallel(DVec3::ZERO, 10.);
        assert!(first.matches(&parallel(DVec3::new(50., 3., 0.), 10.)));
        assert!(!first.matches(&parallel(DVec3::ZERO, 10.1)));
    }
}

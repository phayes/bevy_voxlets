//! Reuses model shadows while the light view and the models casting shadows stay unchanged.
use super::{
    ids::{Key, ViewId},
    plan::Fade,
    view::{Lens, Seen, View},
    voxels::Eye,
};
use glam::{Mat4, UVec2, UVec4, Vec2, Vec3, Vec4, Vec4Swizzles};
use lodlets_core::rules::UNDECIDED;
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

/// Inputs that must agree across frames to reuse a shadow layer.
#[derive(PartialEq)]
struct Scene {
    view: View,
    eye: [u32; 64],
    /// Include the camera when its distance affects a voxel transition or fade.
    camera: Option<(Mat4, Vec4, Vec4)>,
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
            let (scene, scissor) = Scene::new((&views[i], &eyes[i]), &eyes[0], objects, size);
            if scene.objects.is_empty() {
                continue;
            }
            // Wait for two matching frames before allocating a layer.
            let last = old.remove(&id).filter(|(last, _)| *last == scene);
            let layer = last.map(|(_, layer)| {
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
            camera: None,
            objects: vec![],
            shares: vec![],
            fades: vec![],
        };
        let lens = Lens::new(view);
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
                if object.shares.contains(&UNDECIDED) || fades.contains(&Fade::Some) {
                    scene.camera = Some(camera.place());
                }
                scene.objects.push(object.values);
                scene.shares.extend(object.shares);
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

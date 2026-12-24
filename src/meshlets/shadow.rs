//! Stores the shadows of models that stay the same, so that they aren't drawn every frame.
use super::{
    model::DrawModel,
    plan::{Fade, Lens, View},
    voxels::{Eye, Key, UNDECIDED},
};
use bevy::{
    math::{Mat4, UVec2, UVec4, Vec2, Vec3, Vec4, Vec4Swizzles},
    render::view::RetainedViewEntity,
};
use std::collections::HashMap;
use wgpu as w;

/// The most memory for stored layers, for all cameras together.
const LIMIT: u64 = 64 << 20;

/// A model placed in the world.
pub(super) struct Object<'a> {
    pub model: &'a DrawModel,
    pub values: Values,
    /// The voxels' share of each part, if it is already known.
    pub shares: &'a [u32],
    /// Which placements are too small for the camera.
    pub fades: &'a [Fade],
    pub shadows: bool,
}

/// What else decides how an object is drawn.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Values {
    /// The voxels' last size, which is remembered for each key, affects the next one.
    pub key: Key,
    pub world: Mat4,
    pub seed: u32,
    pub error: f32,
    pub voxel_size: f32,
    /// How large placements look when half faded out, compared with the bake settings.
    pub fade_out: f32,
}

/// Everything that decides what a shadow map shows of the models.
#[derive(PartialEq)]
struct Scene {
    view: View,
    eye: [u32; 64],
    /// The camera, if any part is changing to voxels or fading out with its distance.
    camera: Option<(Mat4, Vec4, Vec4)>,
    objects: Vec<Values>,
    shares: Vec<u32>,
    fades: Vec<Fade>,
}

/// A stored shadow map with only the models in it.
#[derive(Clone)]
pub(super) struct Layer {
    pub depth: w::TextureView,
    /// The part that the models can cover: its corner, then its size.
    pub scissor: [u32; 4],
    pub size: UVec2,
    /// Whether it was drawn in an earlier frame, so that this one can use it as it is.
    pub ready: bool,
}

impl Layer {
    fn new(device: &w::Device, size: UVec2, scissor: [u32; 4]) -> Self {
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("Voxlets model shadow layer"),
            size: w::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Depth32Float,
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

    /// Starts drawing to the layer.
    pub fn begin<'e>(
        &self,
        encoder: &'e mut w::CommandEncoder,
        load: w::LoadOp<f32>,
    ) -> w::RenderPass<'e> {
        encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("Voxlets store model shadows"),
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
pub(super) struct Shadows(HashMap<RetainedViewEntity, (Scene, Option<Layer>)>);

impl Shadows {
    /// Memory used by the layers.
    pub fn bytes(&self) -> u64 {
        let layers = self.0.values().filter_map(|(_, layer)| layer.as_ref());
        layers.map(|layer| bytes(layer.size)).sum()
    }

    /// Returns a layer for each view that shows the same as in the last frame. Draw to those
    /// that aren't ready, then call [`Self::stored`].
    ///
    /// The first of `views` is the camera, which never gets one. `ids` names the views, and
    /// `viewports` belong to the shadow maps. `used` is the memory of other cameras' layers.
    pub fn update(
        &mut self,
        device: &w::Device,
        (views, eyes, ids): (&[View], &[Eye], &[RetainedViewEntity]),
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
            let (scene, scissor) = Scene::new((&views[i], &eyes[i]), &eyes[0], objects, size);
            if scene.objects.is_empty() {
                continue;
            }
            // A scene that changes every frame would only waste time on storing it.
            let last = old.remove(&id).filter(|(last, _)| *last == scene);
            let layer = last.map(|(_, layer)| {
                layer.unwrap_or_else(|| {
                    // An empty area isn't valid.
                    let [x, y, width, height] = scissor;
                    Layer::new(device, size, [x, y, width.max(1), height.max(1)])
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

    /// Call this once every layer that [`Self::update`] returned is drawn.
    pub fn stored(&mut self) {
        for (_, layer) in self.0.values_mut() {
            if let Some(layer) = layer {
                layer.ready = true;
            }
        }
    }
}

impl Scene {
    /// Lists what a shadow map of this size may show, and returns the area it covers.
    fn new(
        (view, eye): (&View, &Eye),
        camera: &Eye,
        objects: &[Object],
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
        for object in objects.iter().filter(|o| o.shadows) {
            let model = object.model;
            let world = object.values.world;
            let view_from_object = view.view_from_world * world.as_dmat4();
            let spheres = [
                (model.center, model.radius),
                (model.voxels.center, model.voxels.radius),
            ];
            let mut seen = false;
            for (center, radius) in spheres {
                if lens.sees_inside(view_from_object, center, radius) {
                    seen = true;
                    let clip_from_object = view.clip_from_view * view_from_object.as_mat4();
                    let (a, b) = area(clip_from_object, center, radius, lens.perspective);
                    (low, high) = (low.min(a), high.max(b));
                }
            }
            if seen {
                if object.shares.contains(&UNDECIDED) || object.fades.contains(&Fade::Some) {
                    scene.camera = Some(camera.place());
                }
                scene.objects.push(object.values);
                scene.shares.extend(object.shares);
                scene.fades.extend(object.fades);
            }
        }

        // From -1 to 1 upwards, to texels downwards. Leave a margin for rounding.
        let texel = |p: Vec2| (0.5 * p + 0.5) * size.as_vec2();
        let limit = |p: Vec2| p.clamp(Vec2::ZERO, size.as_vec2()).as_uvec2();
        let start = limit((texel(Vec2::new(low.x, -high.y)) - 2.).floor());
        let start = start.min(size.saturating_sub(UVec2::ONE));
        let end = limit((texel(Vec2::new(high.x, -low.y)) + 2.).ceil()).max(start);
        let area = [start.x, start.y, end.x - start.x, end.y - start.y];
        (scene, area)
    }
}

/// The corners of the area that a sphere covers, from -1 to 1. A perspective view returns
/// everything.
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

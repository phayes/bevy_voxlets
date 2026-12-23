//! Draws combined models from `.voxmodel` files, or straight from GPU buffers.
use crate::VoxletSettings;
use bevy::{
    app::SubApp,
    asset::{AssetLoader, LoadContext, io::Reader},
    camera::MainPassResolutionOverride,
    core_pipeline::{
        Core3d, Core3dSystems,
        deferred::copy_lighting_id::copy_deferred_lighting_id,
        prepass::{PreviousViewUniformOffset, PreviousViewUniforms, ViewPrepassTextures},
    },
    math::DMat4,
    pbr::{LATE_SHADOW_PASS, ShadowView, ViewLightEntities, per_view_shadow_pass},
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        camera::{MipBias, TemporalJitter},
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ExtractedView, ViewDepthStencilTexture, ViewUniformOffset, ViewUniforms},
    },
    tasks::{AsyncComputeTaskPool, Task, block_on, futures_lite::future},
};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};
use voxlets_model::{GpuModel, ModelBaker, ModelFile, ModelUpload};
use wgpu as w;

mod draw;
mod model;
mod plan;

use draw::{ENTRIES, Frame, Lists, Pipelines, Pose, Report, Uploads};
use model::DrawModel;
use plan::{Object, Plan, View};

/// A combined model, loaded from a `.voxmodel` file or made from a [`ModelFile`] or
/// [`GpuModel`].
///
/// A [`GpuModel`] must come from the same GPU device that Bevy uses.
#[derive(Asset, TypePath, Clone)]
pub struct VoxletModelAsset(Arc<Source>);

enum Source {
    File(ModelFile),
    Gpu(GpuModel),
}

impl From<ModelFile> for VoxletModelAsset {
    fn from(file: ModelFile) -> Self {
        Self(Arc::new(Source::File(file)))
    }
}

impl From<GpuModel> for VoxletModelAsset {
    fn from(model: GpuModel) -> Self {
        Self(Arc::new(Source::Gpu(model)))
    }
}

#[derive(Default, TypePath)]
struct Loader;

impl AssetLoader for Loader {
    type Asset = VoxletModelAsset;
    type Settings = ();
    type Error = BevyError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _: &(),
        _: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(ModelFile::from_bytes(&bytes)?.into())
    }

    fn extensions(&self) -> &[&str] {
        &["voxmodel"]
    }
}

/// Draws a combined model. It appears once its asset has loaded and reached the GPU.
///
/// Cameras need the same setup as for [`Voxlet`](crate::Voxlet). Every such camera draws it,
/// whatever its `RenderLayers`.
#[derive(Component, Clone, Debug)]
#[require(Transform, Visibility)]
pub struct VoxletModel {
    pub asset: Handle<VoxletModelAsset>,
    /// Whether directional lights cast its shadow. On by default.
    pub cast_shadows: bool,
    /// How far simpler triangles may be from the original surface, in pixels on screen.
    /// Defaults to 1. Larger values draw fewer triangles, and zero keeps every detail.
    pub pixel_error: f32,
}

impl VoxletModel {
    pub fn new(asset: Handle<VoxletModelAsset>) -> Self {
        Self {
            asset,
            cast_shadows: true,
            pixel_error: 1.,
        }
    }
}

/// Settings for every [`VoxletModel`].
#[derive(Resource, Clone, Copy, Debug)]
pub struct VoxletModelSettings {
    /// How much memory to aim for in each of the three lists that the GPU fills while
    /// choosing what to draw. A frame that needs more is drawn in several rounds, which is
    /// slower but looks the same. Defaults to 64 MiB.
    ///
    /// Lists grow as needed and keep their size. One can be up to twice this size, or
    /// larger if a single copy of a mesh needs it.
    pub list_bytes: u64,
}

impl Default for VoxletModelSettings {
    fn default() -> Self {
        Self {
            list_bytes: 64 << 20,
        }
    }
}

/// Counts for [`VoxletModel`]s, in the render world.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct VoxletModelStats {
    /// Models on their way to the GPU.
    pub loading: usize,
    /// Models ready to draw.
    pub ready: usize,
    /// Models that couldn't be drawn. The log says why.
    pub failed: usize,
    /// Visible entities that aren't drawn because their model isn't ready.
    pub waiting: usize,
    /// Draw calls in this frame, for cameras and shadows.
    pub draws: usize,
    /// Times that the lists were filled in this frame. More than one per camera means that
    /// [`VoxletModelSettings::list_bytes`] was too small to do everything at once.
    pub rounds: usize,
    /// Memory used by the lists.
    pub list_bytes: u64,
    /// Meshlets drawn by a camera and by its shadows, from a few frames ago. With several
    /// cameras, these are for the one that reported last.
    pub camera_meshlets: u64,
    pub shadow_meshlets: u64,
    /// Meshlets that didn't fit in the lists since the app started, and so weren't drawn.
    /// Anything but zero is a bug in Voxlets.
    pub missed: u64,
}

type Id = AssetId<VoxletModelAsset>;

/// A model to draw in this frame.
struct Placed {
    id: Id,
    world: Mat4,
    previous: Mat4,
    shadows: bool,
    error: f32,
}

/// What the render world copies from the main world.
#[derive(Resource, Default)]
struct Scene {
    objects: Vec<Placed>,
    poses: HashMap<(Entity, Id), Mat4>,
    settings: VoxletModelSettings,
    shadow_error: f32,
}

/// How far a model has come.
enum State {
    Starting(Task<anyhow::Result<Started>>),
    Loading(Started),
    Ready(Arc<DrawModel>),
    Failed,
}

struct Started {
    model: Arc<DrawModel>,
    /// What the GPU still has to finish before the model can be drawn.
    upload: Option<Box<ModelUpload>>,
}

/// Shaders, which take a while to compile.
#[derive(Default)]
struct Shared {
    pipelines: OnceLock<Pipelines>,
    baker: OnceLock<Result<ModelBaker, String>>,
}

#[derive(Resource, Default)]
struct Models {
    states: HashMap<Id, (VoxletModelAsset, State)>,
    shared: Arc<Shared>,
    lists: Lists,
    uploads: HashMap<Entity, Uploads>,
    reports: Vec<Report>,
    /// Cameras whose last frame needed too much memory. The log says so once.
    too_large: HashSet<Entity>,
}

pub(crate) fn install(app: &mut App) {
    app.init_asset::<VoxletModelAsset>()
        .init_asset_loader::<Loader>()
        .init_resource::<VoxletModelSettings>();
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        install_render(render);
    }
}

fn install_render(app: &mut SubApp) {
    app.init_resource::<Scene>()
        .init_resource::<Models>()
        .init_resource::<VoxletModelStats>()
        .add_systems(ExtractSchedule, extract)
        .add_systems(Render, load.in_set(RenderSystems::PrepareResources))
        .add_systems(
            Core3d,
            draw_models
                .after(Core3dSystems::Prepass)
                .after(per_view_shadow_pass::<LATE_SHADOW_PASS>)
                .before(crate::render::DrawVoxels)
                .before(copy_deferred_lighting_id),
        );
}

type Instances<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static VoxletModel,
        &'static GlobalTransform,
        &'static InheritedVisibility,
    ),
>;

fn extract(
    mut scene: ResMut<Scene>,
    mut models: ResMut<Models>,
    items: Extract<Instances>,
    assets: Extract<Res<Assets<VoxletModelAsset>>>,
    settings: Extract<Res<VoxletModelSettings>>,
    voxlets: Extract<Res<VoxletSettings>>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    let last = std::mem::take(&mut scene.poses);
    scene.objects.clear();
    scene.settings = **settings;
    scene.shadow_error = 1. / voxlets.lod_scale(true);

    // Forget models that were removed or replaced.
    let current = |id: &Id, old: &VoxletModelAsset| {
        assets
            .get(*id)
            .is_some_and(|new| Arc::ptr_eq(&new.0, &old.0))
    };
    models.states.retain(|id, (asset, _)| current(id, asset));

    for (entity, item, transform, visible) in &items {
        let world = transform.to_matrix();
        if !visible.get() || !world.inverse().is_finite() {
            continue;
        }
        let id = item.asset.id();
        scene.poses.insert((entity, id), world);
        if let Some(asset) = assets.get(id) {
            models.start(id, asset, &device, &queue);
        }
        scene.objects.push(Placed {
            id,
            world,
            previous: last.get(&(entity, id)).copied().unwrap_or(world),
            shadows: item.cast_shadows,
            error: item.pixel_error.max(0.),
        });
    }
}

impl Models {
    /// Starts loading a model in the background, unless it has already started.
    fn start(
        &mut self,
        id: Id,
        asset: &VoxletModelAsset,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) {
        if self.states.contains_key(&id) {
            return;
        }
        let (source, shared) = (asset.clone(), self.shared.clone());
        let (device, queue) = (device.wgpu_device().clone(), (**queue).clone());
        let task = AsyncComputeTaskPool::get()
            .spawn(async move { shared.begin(&source.0, &device, &queue) });
        self.states
            .insert(id, (asset.clone(), State::Starting(task)));
    }

    fn ready(&self, id: Id) -> Option<&Arc<DrawModel>> {
        match self.states.get(&id) {
            Some((_, State::Ready(model))) => Some(model),
            _ => None,
        }
    }
}

impl Shared {
    fn begin(
        &self,
        source: &Source,
        device: &w::Device,
        queue: &w::Queue,
    ) -> anyhow::Result<Started> {
        let pipelines = self.pipelines.get_or_init(|| Pipelines::new(device));
        let layout = match source {
            Source::Gpu(model) => &model.layout,
            Source::File(file) => file.layout(),
        };
        pipelines.warm(device, &layout.scene.materials);
        match source {
            Source::Gpu(model) => Ok(Started {
                model: DrawModel::new(device, pipelines, model)?.into(),
                upload: None,
            }),
            Source::File(file) => {
                let baker = self.baker.get_or_init(|| {
                    ModelBaker::new(device, queue).map_err(|error| format!("{error:#}"))
                });
                let baker = baker.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
                let upload = baker.upload(file)?;
                let model = upload.model();
                let model = model.ok_or_else(|| anyhow::anyhow!("the upload has no model"))?;
                Ok(Started {
                    model: DrawModel::new(device, pipelines, model)?.into(),
                    upload: Some(upload.into()),
                })
            }
        }
    }
}

impl State {
    /// Moves on if the next step is ready.
    fn advance(&mut self) -> anyhow::Result<()> {
        if let Self::Starting(task) = self {
            match block_on(future::poll_once(task)).transpose()? {
                None => return Ok(()),
                Some(started) => *self = Self::Loading(started),
            }
        }
        if let Self::Loading(started) = self {
            let ready = match &mut started.upload {
                Some(upload) => upload.advance()?.is_some(),
                None => true,
            };
            if ready {
                *self = Self::Ready(started.model.clone());
            }
        }
        Ok(())
    }
}

/// Continues loading, and collects the numbers that earlier frames reported.
fn load(
    scene: Res<Scene>,
    mut models: ResMut<Models>,
    mut stats: ResMut<VoxletModelStats>,
    views: Query<Entity, With<ExtractedView>>,
) {
    let models = &mut *models;
    let mut next = VoxletModelStats {
        camera_meshlets: stats.camera_meshlets,
        shadow_meshlets: stats.shadow_meshlets,
        missed: stats.missed,
        ..default()
    };
    for (_, state) in models.states.values_mut() {
        if let Err(error) = state.advance() {
            tracing::error!("a Voxlets model can't be drawn: {error:#}");
            *state = State::Failed;
        }
        match state {
            State::Starting(_) | State::Loading(_) => next.loading += 1,
            State::Ready(_) => next.ready += 1,
            State::Failed => next.failed += 1,
        }
    }
    let waiting = scene.objects.iter();
    next.waiting = waiting.filter(|o| models.ready(o.id).is_none()).count();

    models.reports.retain_mut(|report| match report.take() {
        Ok(None) => true,
        Ok(Some(totals)) => {
            next.camera_meshlets = totals.camera;
            next.shadow_meshlets = totals.shadows;
            next.missed += totals.missed;
            false
        }
        // The frame was never drawn, so there is nothing to count.
        Err(_) => false,
    });
    if next.missed > stats.missed {
        tracing::error!("Voxlets lost {} meshlets", next.missed - stats.missed);
    }
    models.uploads.retain(|&view, _| views.contains(view));
    models.too_large.retain(|&view| views.contains(view));
    next.list_bytes = models.lists.bytes();
    *stats = next;
}

type CameraData = (
    &'static ExtractedView,
    Option<&'static TemporalJitter>,
    &'static ViewUniformOffset,
    &'static ViewDepthStencilTexture,
    Option<&'static ViewPrepassTextures>,
    Option<&'static PreviousViewUniformOffset>,
    Option<&'static ViewLightEntities>,
    &'static Msaa,
    Option<&'static MainPassResolutionOverride>,
    Option<&'static MipBias>,
);

/// Describes a view for the planner. `viewport` is the part of the image to draw to.
fn describe(
    view: &ExtractedView,
    viewport: UVec4,
    jitter: Option<&TemporalJitter>,
    shadow: Option<f32>,
) -> View {
    let image = viewport.zw().as_vec2();
    let mut clip_from_view = view.clip_from_view;
    if let Some(jitter) = jitter {
        jitter.jitter_projection(&mut clip_from_view, image);
    }
    let world_from_view: DMat4 = view.world_from_view.to_matrix().as_dmat4();
    View {
        view_from_world: world_from_view.inverse(),
        clip_from_view,
        image,
        shadow: shadow.is_some(),
        error_scale: shadow.unwrap_or(1.),
    }
}

fn draw_models(
    camera: ViewQuery<CameraData>,
    shadows: Query<(&ShadowView, &ExtractedView), Without<Camera3d>>,
    scene: Res<Scene>,
    (mut models, mut stats): (ResMut<Models>, ResMut<VoxletModelStats>),
    (views, last_views): (Res<ViewUniforms>, Res<PreviousViewUniforms>),
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
    mut ctx: RenderContext,
) {
    let id = camera.entity();
    let (view, jitter, offset, depth, textures, last_offset, lights, msaa, resolution, bias) =
        camera.into_inner();
    if *msaa != Msaa::Off || scene.objects.is_empty() {
        return;
    }
    let (Some(textures), Some(last_offset)) = (textures, last_offset) else {
        return;
    };
    let (Some(deferred), Some(route), Some(normal), Some(motion), Some(snapshot)) = (
        &textures.deferred,
        &textures.deferred_lighting_pass_id,
        &textures.normal,
        &textures.motion_vectors,
        &textures.depth,
    ) else {
        return;
    };
    let (Some(now), Some(before)) = (views.uniforms.buffer(), last_views.uniforms.buffer()) else {
        return;
    };
    let models = &mut *models;
    let shared = models.shared.clone();
    let Some(pipelines) = shared.pipelines.get() else {
        return;
    };

    // Number the models in use, and place every object that is ready.
    let mut numbers = HashMap::new();
    let mut ready: Vec<Arc<DrawModel>> = vec![];
    let mut placed = vec![];
    let mut poses = vec![];
    for object in &scene.objects {
        let Some(model) = models.ready(object.id) else {
            continue;
        };
        let number = *numbers.entry(object.id).or_insert_with(|| {
            ready.push(model.clone());
            ready.len() - 1
        });
        placed.push((number, object));
        poses.push(Pose {
            world: object.world,
            previous: object.previous,
        });
    }
    let objects: Vec<_> = placed
        .iter()
        .map(|&(model, object)| Object {
            model,
            sections: &ready[model].sections,
            limits: &ready[model].limits,
            center: ready[model].center,
            radius: ready[model].radius,
            world: object.world.as_dmat4(),
            shadows: object.shadows,
            error: object.error,
        })
        .collect();

    // The camera comes first, then every shadow map.
    let lights = lights.into_iter().flat_map(|l| &l.lights);
    let lights: Vec<_> = lights.filter_map(|&l| shadows.get(l).ok()).collect();
    let viewport = view.main_pass_viewport(resolution);
    let mut all = vec![describe(view, viewport, jitter, None)];
    let shadow_error = Some(scene.shadow_error);
    all.extend(
        lights
            .iter()
            .map(|(_, v)| describe(v, v.viewport, None, shadow_error)),
    );

    let device = device.wgpu_device();
    let limits = device.limits();
    let most = scene
        .settings
        .list_bytes
        .min(limits.max_storage_buffer_binding_size)
        .min(limits.max_buffer_size);
    let plan = Plan::new(&all, &objects, ENTRIES.map(|bytes| (most / bytes).max(1)));
    let uploads = models.uploads.entry(id).or_default();
    let frame = Frame::new(
        (device, &queue),
        pipelines,
        (uploads, &mut models.lists),
        &plan,
        &ready,
        &poses,
        bias.map_or(0., |bias| bias.0),
    );
    let frame = match frame {
        Ok(Some(frame)) => frame,
        Ok(None) => return,
        Err(error) => {
            if models.too_large.insert(id) {
                tracing::error!("Voxlets models can't be drawn: {error:#}");
            }
            return;
        }
    };
    models.too_large.remove(&id);
    stats.draws += plan.batches.len();
    stats.rounds += plan.rounds.len();

    let encoder = ctx.command_encoder();
    let bindings = draw::bind_views(device, pipelines, now, before);
    let offsets = [offset.offset, last_offset.offset];
    let mut drew = false;
    frame.record(
        device,
        pipelines,
        encoder,
        (&bindings, offsets),
        |encoder, number| {
            if let Some(light) = number.checked_sub(1) {
                let (shadow, view) = lights[light];
                let depth = shadow.depth_attachment.get_attachment(w::StoreOp::Store);
                let pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                    label: Some("Voxlets meshlet shadows"),
                    depth_stencil_attachment: Some(depth),
                    ..default()
                });
                return (pass, view.viewport);
            }
            drew = true;
            let colors = [
                Some(deferred.get_attachment()),
                Some(route.get_attachment()),
                Some(normal.get_attachment()),
                Some(motion.get_attachment()),
            ];
            let pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("Voxlets meshlets"),
                color_attachments: &colors,
                depth_stencil_attachment: Some(depth.get_attachment(w::StoreOp::Store)),
                ..default()
            });
            (pass, viewport)
        },
    );

    // Later passes read this copy of the depth.
    if drew {
        encoder.copy_texture_to_texture(
            depth.texture().as_image_copy(),
            snapshot.texture.texture.as_image_copy(),
            textures.size,
        );
    }
    models.reports.push(frame.report(device, encoder));
}

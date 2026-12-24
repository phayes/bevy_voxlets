//! Draws combined models from `.voxmodel` files, or straight from GPU buffers.
use crate::{
    ShadowCache, VoxletHandoffMode, VoxletSettings, prepare::sample_mode, render::Composite,
};
use bevy::{
    app::SubApp,
    asset::{AssetLoader, LoadContext, io::Reader},
    camera::MainPassResolutionOverride,
    core_pipeline::{
        Core3d, Core3dSystems,
        deferred::copy_lighting_id::copy_deferred_lighting_id,
        prepass::{PreviousViewUniformOffset, PreviousViewUniforms, ViewPrepassTextures},
    },
    diagnostic::FrameCount,
    math::DMat4,
    pbr::{LATE_SHADOW_PASS, ShadowView, ViewLightEntities, per_view_shadow_pass},
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        camera::{MipBias, TemporalJitter},
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        texture::ColorAttachment,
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

mod atlas;
mod draw;
mod far;
mod hidden;
mod model;
mod plan;
mod quality;
mod shadow;
mod voxels;

use draw::{ENTRIES, Frame, Lists, Pipelines, Pose, Report, Uploads};
use far::{Groups, Member};
pub use far::{VoxletFarGroup, VoxletFarMember};
use hidden::Pyramid;
use model::DrawModel;
use plan::{Fade, Gauge, Lens, Object, Plan, View};
pub use quality::{FarQuality, LodQuality, ViewQuality};
use shadow::Layer;
use voxels::{Eye, Memory, Shares, Sizes, Targets};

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
/// whatever its `RenderLayers`. [`LodQuality`] sets how much detail they show.
#[derive(Component, Clone, Debug)]
#[require(Transform, Visibility)]
pub struct VoxletModel {
    pub asset: Handle<VoxletModelAsset>,
    /// Whether directional lights cast its shadow. On by default.
    pub cast_shadows: bool,
    /// Multiplies [`ViewQuality::triangle_error`] for this model. Defaults to 1. Larger values
    /// draw fewer triangles, and zero keeps every detail.
    pub error_scale: f32,
    /// Multiplies [`ViewQuality::voxel_size`] for this model. Defaults to 1. Smaller values
    /// draw finer voxels, as far as the model has them.
    pub voxel_scale: f32,
    /// How to draw parts that have both meshlets and voxels. By default, they change from
    /// meshlets to voxels with distance. [`ViewQuality::voxel_switch`] and the model's bake
    /// settings decide where.
    pub mode: VoxletHandoffMode,
    /// Chooses the random pattern of the voxels. `None` gives every entity its own.
    pub seed: Option<u32>,
}

impl VoxletModel {
    pub fn new(asset: Handle<VoxletModelAsset>) -> Self {
        Self {
            asset,
            cast_shadows: true,
            error_scale: 1.,
            voxel_scale: 1.,
            mode: VoxletHandoffMode::Auto,
            seed: None,
        }
    }
}

/// Add this to a camera to skip meshlets that are hidden behind other things. The image stays
/// the same.
///
/// This helps where solid things such as hills, buildings or rocks hide many models. Finding
/// what is hidden takes a little time in every frame, about 0.3 ms at 1920×1080 on an Apple M1
/// Max. Trees hide very little of each other, because of the gaps between their leaves, so a
/// view of only trees is often faster without this.
///
/// Bevy's opaque meshes in the prepass and other [`VoxletModel`]s can hide meshlets. A plain
/// [`Voxlet`](crate::Voxlet) can't.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct SkipHiddenMeshlets;

/// Add this to a camera to see how each part of every [`VoxletModel`] is drawn: meshlets in
/// orange, voxels in blue and the meshes of a [`VoxletFarGroup`] in pink. Use it to check
/// where a model changes from one to the next. It doesn't affect speed noticeably.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct ShowRepresentations;

/// Memory limits for every [`VoxletModel`]. For detail and speed, see [`LodQuality`].
#[derive(Resource, Clone, Copy, Debug)]
pub struct VoxletModelSettings {
    /// How much memory to aim for in each of the three lists that the GPU fills while
    /// choosing meshlets. A frame that needs more is drawn in several rounds, which is
    /// slower but looks the same. Defaults to 64 MiB.
    ///
    /// Lists grow as needed and keep their size. One can be up to twice this size, or
    /// larger if a single copy of a mesh needs it. The lists of voxels aren't limited. They
    /// take about 256 bytes for each part of each model, for a camera and for every shadow
    /// map that it is in.
    pub list_bytes: u64,
    /// How much memory the voxels of all models can use. Defaults to 256 MiB.
    ///
    /// A `.voxmodel` file that needs more than what is left loads without its finest
    /// voxels, and stays meshlets for longer. If even its coarsest voxels don't fit, it
    /// keeps only its meshlets, and parts with nothing but voxels are missing. This is
    /// decided when a model loads. Models made from a [`GpuModel`] are counted, but always
    /// keep all their voxels.
    pub voxel_bytes: u64,
    /// How much memory to aim for with the meshes of every [`VoxletFarGroup`]. Defaults to
    /// 512 MiB.
    ///
    /// When it runs out, a group gets no mesh until those of groups that need theirs less
    /// have made room, and its models draw themselves. The last mesh can go over this. The
    /// buffers can take up to about twice as much, because they leave space for more meshes,
    /// and only get smaller once no group has a mesh. Making meshes takes up to about 1.1 GiB
    /// more for a moment.
    pub far_bytes: u64,
}

impl Default for VoxletModelSettings {
    fn default() -> Self {
        Self {
            list_bytes: 64 << 20,
            voxel_bytes: 256 << 20,
            far_bytes: 512 << 20,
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
    /// Memory used by the lists of meshlets and voxels to draw.
    pub list_bytes: u64,
    /// Memory used by the voxels of every model.
    pub voxel_bytes: u64,
    /// Parts of ready models that aren't drawn, because they have only voxels and those
    /// didn't fit in [`VoxletModelSettings::voxel_bytes`].
    pub missing_parts: usize,
    /// Shadow maps that used stored shadows in this frame, because nothing in them changed.
    /// [`VoxletSettings::shadow_cache`] turns this off.
    pub cached_shadow_views: usize,
    /// Memory used by stored shadows.
    pub shadow_cache_bytes: u64,
    /// Meshlets drawn by a camera and by its shadows, from a few frames ago. Stored shadows
    /// don't count. With several cameras, these are for the one that reported last.
    pub camera_meshlets: u64,
    pub shadow_meshlets: u64,
    /// Meshlets that the same camera skipped because something hides them.
    /// Always zero without [`SkipHiddenMeshlets`].
    pub hidden_meshlets: u64,
    /// Those of `camera_meshlets` that seemed hidden at first and were drawn last. Many of
    /// these mean that the view changes too fast for [`SkipHiddenMeshlets`] to save much.
    pub late_meshlets: u64,
    /// Memory used for finding hidden meshlets.
    pub hidden_bytes: u64,
    /// Parts drawn as voxels by the same camera and by its shadows. A part that is changing
    /// counts as well.
    pub camera_voxels: u64,
    pub shadow_voxels: u64,
    /// Groups with a mesh to draw when they are far away. See [`VoxletFarGroup`].
    pub far_ready: usize,
    /// Groups that a camera needs a new mesh for. Meanwhile an old mesh or the models are drawn.
    pub far_waiting: usize,
    /// Groups that no mesh can be made for. The log says why.
    pub far_failed: usize,
    /// Far meshes drawn in this frame, for all cameras.
    pub far_draws: usize,
    /// Memory used by far meshes, and for making them.
    pub far_bytes: u64,
    /// Meshlets that didn't fit in the lists since the app started, and so weren't drawn.
    /// Anything but zero is a bug in Voxlets.
    pub missed: u64,
}

type Id = AssetId<VoxletModelAsset>;

/// A model to draw in this frame.
struct Placed {
    entity: Entity,
    id: Id,
    world: Mat4,
    previous: Mat4,
    shadows: bool,
    error_scale: f32,
    voxel_scale: f32,
    mode: VoxletHandoffMode,
    seed: u32,
    /// The entity of its far group.
    group: Option<Entity>,
}

/// What the render world copies from the main world.
#[derive(Resource, Default)]
struct Scene {
    objects: Vec<Placed>,
    groups: HashMap<Entity, VoxletFarGroup>,
    poses: HashMap<(Entity, Id), Mat4>,
    settings: VoxletModelSettings,
    quality: LodQuality,
    voxlets: VoxletSettings,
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
    /// Memory for voxels.
    memory: Memory,
    composite: Composite,
}

#[derive(Resource, Default)]
struct Models {
    states: HashMap<Id, (VoxletModelAsset, State)>,
    shared: Arc<Shared>,
    groups: Groups,
    lists: Lists,
    uploads: HashMap<Entity, Uploads>,
    reports: Vec<Report>,
    /// Cameras whose last frame needed too much memory. The log says so once.
    too_large: HashSet<Entity>,
}

pub(crate) fn install(app: &mut App) {
    app.init_asset::<VoxletModelAsset>()
        .init_asset_loader::<Loader>()
        .init_resource::<VoxletModelSettings>()
        .init_resource::<LodQuality>()
        .add_plugins((
            ExtractComponentPlugin::<ViewQuality>::default(),
            ExtractComponentPlugin::<SkipHiddenMeshlets>::default(),
            ExtractComponentPlugin::<ShowRepresentations>::default(),
        ));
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
        Option<&'static VoxletFarMember>,
    ),
>;

fn extract(
    mut scene: ResMut<Scene>,
    mut models: ResMut<Models>,
    items: Extract<Instances>,
    groups: Extract<Query<(Entity, &VoxletFarGroup)>>,
    (assets, quality): (
        Extract<Res<Assets<VoxletModelAsset>>>,
        Extract<Res<LodQuality>>,
    ),
    (settings, voxlets): (
        Extract<Res<VoxletModelSettings>>,
        Extract<Res<VoxletSettings>>,
    ),
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    let last = std::mem::take(&mut scene.poses);
    scene.objects.clear();
    scene.settings = **settings;
    scene.quality = **quality;
    scene.voxlets = **voxlets;
    scene.groups.clear();
    scene.groups.extend(groups.iter().map(|(id, g)| (id, *g)));

    // Forget models that were removed or replaced.
    let current = |id: &Id, old: &VoxletModelAsset| {
        assets
            .get(*id)
            .is_some_and(|new| Arc::ptr_eq(&new.0, &old.0))
    };
    models.states.retain(|id, (asset, _)| current(id, asset));

    for (entity, item, transform, visible, member) in &items {
        let world = transform.to_matrix();
        if !visible.get() || !world.inverse().is_finite() {
            continue;
        }
        let id = item.asset.id();
        scene.poses.insert((entity, id), world);
        if let Some(asset) = assets.get(id) {
            models.start(id, asset, &device, &queue, settings.voxel_bytes);
        }
        scene.objects.push(Placed {
            entity,
            id,
            world,
            previous: last.get(&(entity, id)).copied().unwrap_or(world),
            shadows: item.cast_shadows,
            error_scale: item.error_scale,
            voxel_scale: item.voxel_scale,
            mode: item.mode,
            seed: item.seed.unwrap_or_else(|| crate::entity_seed(entity)),
            group: member.map(|m| m.0),
        });
    }
}

impl Models {
    /// Starts loading a model in the background, unless it has already started. The voxels
    /// of all models can use `voxel_bytes`.
    fn start(
        &mut self,
        id: Id,
        asset: &VoxletModelAsset,
        device: &RenderDevice,
        queue: &RenderQueue,
        voxel_bytes: u64,
    ) {
        if self.states.contains_key(&id) {
            return;
        }
        let (source, shared) = (asset.clone(), self.shared.clone());
        let (device, queue) = (device.wgpu_device().clone(), (**queue).clone());
        let task = AsyncComputeTaskPool::get()
            .spawn(async move { shared.begin(&source.0, &device, &queue, voxel_bytes) });
        self.states
            .insert(id, (asset.clone(), State::Starting(task)));
    }

    fn ready(&self, id: Id) -> Option<&Arc<DrawModel>> {
        match self.states.get(&id) {
            Some((_, State::Ready(model))) => Some(model),
            _ => None,
        }
    }

    /// Memory used by the stored shadows of every camera.
    fn shadow_bytes(&self) -> u64 {
        self.uploads.values().map(|u| u.shadows.bytes()).sum()
    }
}

impl Shared {
    fn begin(
        &self,
        source: &Source,
        device: &w::Device,
        queue: &w::Queue,
        voxel_bytes: u64,
    ) -> anyhow::Result<Started> {
        let pipelines = self.pipelines.get_or_init(|| Pipelines::new(device));
        let started = match source {
            Source::Gpu(model) => {
                let memory = self.memory.count(model);
                Started {
                    model: DrawModel::new(device, pipelines, model, memory)?.into(),
                    upload: None,
                }
            }
            Source::File(file) => {
                let baker = self.baker.get_or_init(|| {
                    ModelBaker::new(device, queue).map_err(|error| format!("{error:#}"))
                });
                let baker = baker.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;

                // Leave out the finest voxels if there isn't enough memory for all of them.
                let parts = file.layout().parts.iter().zip(file.voxels());
                let sizes = parts.map(|(part, voxels)| {
                    let levels = voxels.iter().flat_map(|v| v.levels());
                    let size = |level: &crate::Level| {
                        // After a finer level, it comes with a number for each 64 cells.
                        let own = level.byte_len() as u64;
                        [own, own + u64::from(level.grid().cells() / 16)]
                    };
                    Sizes {
                        levels: levels.map(size).collect(),
                        only: !part.policy.uses.meshlets(),
                    }
                });
                let sizes: Vec<_> = sizes.collect();
                let most = voxels::binding_limit(device);
                let room = self.memory.reserve(&sizes, voxel_bytes, most);
                let left_out: usize = room.skip.iter().sum();
                if left_out > 0 {
                    tracing::warn!(
                        "a Voxlets model was loaded without some of its voxels, because they \
                         don't fit in memory ({left_out} levels left out)"
                    );
                }

                let upload = baker.upload_without(file, &room.skip)?;
                let model = upload.model();
                let model = model.ok_or_else(|| anyhow::anyhow!("the upload has no model"))?;
                Started {
                    model: DrawModel::new(device, pipelines, model, room.reserved)?.into(),
                    upload: Some(upload.into()),
                }
            }
        };
        pipelines.warm(device, &started.model);
        self.composite.warm(device);
        Ok(started)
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
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    let models = &mut *models;
    let mut next = VoxletModelStats {
        camera_meshlets: stats.camera_meshlets,
        shadow_meshlets: stats.shadow_meshlets,
        hidden_meshlets: stats.hidden_meshlets,
        late_meshlets: stats.late_meshlets,
        camera_voxels: stats.camera_voxels,
        shadow_voxels: stats.shadow_voxels,
        missed: stats.missed,
        voxel_bytes: models.shared.memory.bytes(),
        ..default()
    };
    for (_, state) in models.states.values_mut() {
        if let Err(error) = state.advance() {
            tracing::error!("a Voxlets model can't be drawn: {error:#}");
            *state = State::Failed;
        }
        match state {
            State::Starting(_) | State::Loading(_) => next.loading += 1,
            State::Ready(model) => {
                next.ready += 1;
                next.missing_parts += model.voxels.missing;
            }
            State::Failed => next.failed += 1,
        }
    }
    let waiting = scene.objects.iter();
    next.waiting = waiting.filter(|o| models.ready(o.id).is_none()).count();

    // Continue making far meshes, now that it's known which models are ready.
    if models.shared.pipelines.get().is_some() {
        let mut update = far::Update {
            settings: scene.groups.clone(),
            pitch_scale: scene.quality.far.pitch_scale,
            most_bytes: scene.settings.far_bytes,
            ..default()
        };
        for object in &scene.objects {
            let Some(group) = object.group else {
                continue;
            };
            match models.states.get(&object.id) {
                Some((_, State::Ready(model))) => {
                    let member = Member {
                        key: (object.entity, model.id),
                        world: object.world,
                        seed: object.seed,
                        mode: object.mode,
                    };
                    update.members.push((group, member, model));
                }
                Some((_, State::Starting(_) | State::Loading(_))) => {
                    update.loading.insert(group);
                }
                // Don't wait for a file, which may never come.
                Some((_, State::Failed)) | None => {}
            }
        }
        let gpu = (device.wgpu_device(), &**queue);
        let totals = models.groups.update(gpu, &models.shared, update);
        next.far_ready = totals.ready;
        next.far_waiting = totals.waiting;
        next.far_failed = totals.failed;
        next.far_bytes = totals.bytes;
    }

    models.reports.retain_mut(|report| match report.take() {
        Ok(None) => true,
        Ok(Some(totals)) => {
            [next.camera_meshlets, next.shadow_meshlets] = totals.meshlets;
            [next.camera_voxels, next.shadow_voxels] = totals.voxels;
            next.hidden_meshlets = totals.hidden;
            next.late_meshlets = totals.late;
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
    for uploads in models.uploads.values_mut() {
        // Only cameras that draw models keep stored shadows and depth.
        if !std::mem::take(&mut uploads.drawn) {
            uploads.shadows = default();
            uploads.last = default();
        }
    }
    next.shadow_cache_bytes = models.shadow_bytes();
    let pyramids = models
        .uploads
        .values()
        .filter_map(|u| u.last.pyramid.as_ref());
    next.hidden_bytes = pyramids.map(Pyramid::bytes).sum();
    let voxel_lists = models.uploads.values().map(|u| u.voxels.list_bytes());
    next.list_bytes = models.lists.bytes() + voxel_lists.sum::<u64>();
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
    (
        Has<SkipHiddenMeshlets>,
        Has<ShowRepresentations>,
        Option<&'static ViewQuality>,
    ),
);

/// Describes a view for choosing meshlets and voxels. `viewport` is the part of the image to
/// draw to, and `frame` is the number of the frame.
fn describe(
    view: &ExtractedView,
    viewport: UVec4,
    jitter: Option<&TemporalJitter>,
    shadow: bool,
    (settings, quality): (VoxletSettings, &ViewQuality),
    frame: u32,
) -> (View, Eye) {
    let image = viewport.zw().as_vec2();
    let mut clip_from_view = view.clip_from_view;
    if let Some(jitter) = jitter {
        jitter.jitter_projection(&mut clip_from_view, image);
    }
    let world_from_view: DMat4 = view.world_from_view.to_matrix().as_dmat4();
    let coarser = if shadow { quality.shadow_scale } else { 1. };
    let bias = settings.lod_scale(shadow) / coarser;
    let own = View {
        view_from_world: world_from_view.inverse(),
        clip_from_view,
        last: None,
        image,
        shadow,
        error_scale: 1. / bias,
    };
    let steady = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * own.view_from_world.as_mat4());
    let sampling = sample_mode(settings, shadow, jitter.is_some(), frame);
    let (viewport, switch) = (viewport.as_vec4(), quality.voxel_switch);
    let eye = Eye::new(&own, steady, viewport, sampling, bias, switch);
    (own, eye)
}

/// Where a camera and its shadow maps are drawn.
struct Canvas<'a> {
    colors: [&'a ColorAttachment; 4],
    depth: &'a ViewDepthStencilTexture,
    viewport: UVec4,
    lights: &'a [(&'a ShadowView, &'a ExtractedView, &'a ViewUniformOffset)],
    /// For each view, where to draw instead if that is stored.
    layers: &'a [Option<Layer>],
}

impl Canvas<'_> {
    /// Starts drawing to the camera, which is view 0, or to one of its shadow maps.
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, view: usize) -> w::RenderPass<'e> {
        if let Some(light) = view.checked_sub(1) {
            if let Some(layer) = &self.layers[view] {
                let mut pass = layer.begin(encoder, w::LoadOp::Load);
                let [width, height] = layer.size.as_vec2().to_array();
                pass.set_viewport(0., 0., width, height, 0., 1.);
                return pass;
            }
            let (shadow, view, _) = self.lights[light];
            let depth = shadow.depth_attachment.get_attachment(w::StoreOp::Store);
            let pass = w::RenderPassDescriptor {
                label: Some("Voxlets model shadows"),
                depth_stencil_attachment: Some(depth),
                ..default()
            };
            return draw::begin(encoder, &pass, view.viewport);
        }
        let depth = self.depth.get_attachment(w::StoreOp::Store);
        let pass = w::RenderPassDescriptor {
            label: Some("Voxlets models"),
            color_attachments: &self.colors.map(|c| Some(c.get_attachment())),
            depth_stencil_attachment: Some(depth),
            ..default()
        };
        draw::begin(encoder, &pass, self.viewport)
    }
}

fn draw_models(
    camera: ViewQuery<CameraData>,
    shadows: Query<(&ShadowView, &ExtractedView, &ViewUniformOffset), Without<Camera3d>>,
    (scene, number): (Res<Scene>, Res<FrameCount>),
    (mut models, mut stats): (ResMut<Models>, ResMut<VoxletModelStats>),
    (views, last_views): (Res<ViewUniforms>, Res<PreviousViewUniforms>),
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
    mut ctx: RenderContext,
) {
    let id = camera.entity();
    let (
        view,
        jitter,
        offset,
        depth,
        textures,
        last_offset,
        lights,
        msaa,
        resolution,
        bias,
        (skip, paint, quality),
    ) = camera.into_inner();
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
    let Some(textures_depth) = textures.depth_only_view() else {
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
    if placed.is_empty() {
        return;
    }

    // Combine the camera's settings with those of each object.
    let quality = quality.copied().unwrap_or(scene.quality.view).checked();
    let error = |object: &Placed| (object.error_scale * quality.triangle_error).max(0.);
    let voxel_size = |object: &Placed| (object.voxel_scale * quality.voxel_size).max(0.);

    // The camera comes first, then every shadow map.
    let lights = lights.into_iter().flat_map(|l| &l.lights);
    let lights: Vec<_> = lights.filter_map(|&l| shadows.get(l).ok()).collect();
    let viewport = view.main_pass_viewport(resolution);
    let describe = |view: &ExtractedView, viewport, jitter, shadow| {
        let settings = (scene.voxlets, &quality);
        describe(view, viewport, jitter, shadow, settings, number.0)
    };
    let mut all = vec![describe(view, viewport, jitter, false)];
    let shadow_maps = lights.iter();
    all.extend(shadow_maps.map(|(_, v, _)| describe(v, v.viewport, None, true)));
    let (mut all, mut eyes): (Vec<_>, Vec<_>) = all.into_iter().unzip();
    if paint {
        eyes[0].paint();
    }
    let shadow_maps = lights.iter().map(|(_, view, _)| *view);
    let ids = std::iter::once(view).chain(shadow_maps);
    let ids: Vec<_> = ids.map(|view| view.retained_view_entity).collect();

    let device = device.wgpu_device();
    let most = scene.settings.list_bytes.min(voxels::binding_limit(device));
    let others = models.uploads.iter().filter(|(other, _)| **other != id);
    let stored = others.map(|(_, uploads)| uploads.shadows.bytes()).sum();
    let uploads = models.uploads.entry(id).or_default();
    let lists = &mut models.lists;

    // Find out what the camera saw in the last frame.
    let last = &mut uploads.last;
    let skip = skip && viewport.z > 0 && viewport.w > 0;
    if last.pyramid.as_ref().map(Pyramid::viewport) != skip.then_some(viewport) {
        *last = default();
        last.pyramid = skip.then(|| Pyramid::new(device, &pipelines.hidden, viewport));
    }
    all[0].last = last.view;
    let now_seen = (all[0].view_from_world, all[0].clip_from_view);

    let prepared = (|| {
        // Share the pixels first, because meshlets that are all voxels can be left out.
        let objects = placed.iter().map(|&(model, object)| voxels::Object {
            model,
            voxels: &ready[model].voxels,
            world: object.world,
            previous: object.previous,
            seed: object.seed,
            voxel_size: voxel_size(object),
            mode: object.mode,
            shadows: object.shadows,
            key: (object.entity, ready[model].id),
        });
        let objects: Vec<_> = objects.collect();
        let mut shares = Shares::new(&objects, &eyes[0]);

        // Far meshes take over voxels that have replaced their meshlets already.
        let members = placed
            .iter()
            .zip(&objects)
            .map(|(&(model, _), own)| (own.key, own.mode, &ready[model]));
        let members: Vec<_> = members.collect();
        let camera = (&all[0], &eyes[0], &quality);
        let choice = models.groups.choose(camera, &members, &shares);
        for mesh in &choice.meshes {
            shares.add(mesh.left_out);
        }

        let targets = Targets {
            view: now,
            previous: before,
            depth: textures_depth,
        };
        let mut voxels = voxels::Frame::new(
            (device, &queue),
            &pipelines.voxels,
            &mut uploads.voxels,
            (&all, &eyes, &ids),
            (&objects, shares, &choice.tags),
            &ready,
            targets,
        )?;
        let far_model = ready.len();
        ready.extend(choice.model.clone());

        // Find what is too small to draw. An object that keeps every detail keeps this too.
        let lens = Lens::new(&all[0]);
        let mut fades = vec![];
        let gauges = placed.iter().map(|&(model, object)| {
            let (model, world) = (&ready[model], object.world.as_dmat4());
            let start = fades.len();
            let gauge = Gauge::new(&all[0], &lens, world, quality.fade_out);
            if error(object) > 0. {
                let camera = (&all[0], &lens);
                gauge.fades(camera, world, &model.sections, &model.limits, &mut fades);
            } else {
                let chunks = model.sections.iter().map(|s| s.chunks.len()).sum::<usize>();
                fades.resize(start + chunks, Fade::None);
            }
            (gauge, start..fades.len())
        });
        let gauges: Vec<_> = gauges.collect();

        let objects = placed.iter().enumerate().map(|(i, &(model, object))| {
            let (shares, first_share) = voxels.shares(i);
            let (gauge, own_fades) = gauges[i].clone();
            Object {
                model,
                sections: &ready[model].sections,
                limits: &ready[model].limits,
                center: ready[model].center,
                radius: ready[model].radius,
                world: object.world.as_dmat4(),
                previous: object.previous.as_dmat4(),
                shadows: object.shadows,
                error: error(object),
                shares,
                first_share,
                fades: &fades[own_fades],
                gauge,
                seed: object.seed,
                first_group: 0,
                first_vertex: 0,
            }
        });
        let mut objects: Vec<_> = objects.collect();

        // Leave out shadow maps that show the same as before.
        let casters = placed.iter().zip(&objects);
        let casters = casters.map(|(&(model, object), own)| shadow::Object {
            model: &ready[model],
            values: shadow::Values {
                key: (object.entity, ready[model].id),
                world: object.world,
                seed: object.seed,
                error: error(object),
                voxel_size: voxel_size(object),
                fade_out: quality.fade_out,
            },
            shares: own.shares,
            fades: own.fades,
            shadows: object.shadows,
        });
        let off = scene.voxlets.shadow_cache == ShadowCache::Off;
        if off || voxels.forgot() {
            uploads.shadows = default();
        }
        let layers = if off {
            vec![None; all.len()]
        } else {
            let viewports = lights.iter().map(|(_, view, _)| view.viewport);
            let casters: Vec<_> = casters.collect();
            let views = (&all[..], &eyes[..], &ids[..]);
            uploads
                .shadows
                .update(device, views, viewports, &casters, stored)
        };
        let drawn = |view: usize| !layers[view].as_ref().is_some_and(|l| l.ready);

        // Far meshes are ordinary objects that only the camera sees.
        let first_far = placed.len();
        for (i, mesh) in (first_far..).zip(&choice.meshes) {
            objects.push(mesh.object(far_model, voxels.shares(i)));
            let (world, previous) = (mesh.world, mesh.world);
            poses.push(Pose { world, previous });
        }

        let most = ENTRIES.map(|bytes| (most / bytes).max(1));
        let mut views: Vec<_> = all.iter().enumerate().filter(|(v, _)| drawn(*v)).collect();
        // The camera goes last, so that its lists stay until the voxels are drawn.
        views.rotate_left(1);
        let plan = Plan::new(views, &objects, most);
        let meshlets = Frame::new(
            (device, &queue),
            pipelines,
            (&mut *uploads, lists),
            &plan,
            &ready,
            &poses,
            (
                voxels.state(),
                bias.map_or(0., |bias| bias.0),
                eyes[0].phase(),
                paint,
            ),
        )?;
        voxels.draw_only(drawn);
        let far = plan.pairs.iter().map(|pair| pair.object as usize);
        let far_draws = far.filter(|&o| o >= first_far).count();
        anyhow::Ok((voxels, far_draws, plan, meshlets, layers))
    })();
    let (mut voxels, far_draws, plan, meshlets, layers) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            if models.too_large.insert(id) {
                tracing::error!("Voxlets models can't be drawn: {error:#}");
            }
            return;
        }
    };
    models.too_large.remove(&id);
    let voxel_draws = (0..all.len()).map(|v| voxels.draws(v)).sum::<usize>();
    let late_draws = match &meshlets {
        Some(meshlets) if meshlets.skips() => plan.batches.iter().filter(|b| b.view == 0).count(),
        _ => 0,
    };
    stats.far_draws += far_draws;
    stats.draws += plan.batches.len() + late_draws + voxel_draws;
    stats.rounds += plan.rounds.len();

    let canvas = Canvas {
        colors: [deferred, route, normal, motion],
        depth,
        viewport,
        lights: &lights,
        layers: &layers,
    };
    // Later passes read this copy of the depth.
    let copy_depth = |encoder: &mut w::CommandEncoder| {
        encoder.copy_texture_to_texture(
            depth.texture().as_image_copy(),
            snapshot.texture.texture.as_image_copy(),
            textures.size,
        );
    };

    let encoder = ctx.command_encoder();
    let offsets = [offset.offset, last_offset.offset];
    voxels.choose(&pipelines.voxels, encoder, &mut uploads.voxels);
    for layer in layers.iter().flatten().filter(|l| !l.ready) {
        drop(layer.begin(encoder, w::LoadOp::Clear(0.)));
    }
    // Remember what hides things, for this frame and the next. This reads the copy.
    let see = |encoder: &mut w::CommandEncoder| {
        if let Some(pyramid) = &uploads.last.pyramid {
            pyramid.update(device, &pipelines.hidden, encoder, textures_depth);
        }
    };
    let bindings = draw::bind_views(device, pipelines, now, before);
    if let Some(meshlets) = &meshlets {
        meshlets.record(
            (device, pipelines),
            encoder,
            (&bindings, offsets),
            |e, view| canvas.begin(e, view),
            |e| {
                copy_depth(e);
                see(e);
            },
        );
        if plan.batches.iter().any(|b| b.view == 0) {
            copy_depth(encoder);
        }
    }

    // Voxels go after meshlets, so that they can stop at them.
    let clip = scene.voxlets.opaque_depth_clipping;
    for view in 0..all.len() {
        if voxels.draws(view) == 0 {
            continue;
        }
        let offsets = match view.checked_sub(1) {
            Some(light) => [lights[light].2.offset, 0],
            None => offsets,
        };
        let mut pass = canvas.begin(encoder, view);
        voxels.draw(&pipelines.voxels, &mut pass, view, offsets, clip);
        drop(pass);
        if view == 0 {
            copy_depth(encoder);
        }
    }

    // Now that everything else is there, draw the meshlets that turn out to show.
    if let Some(meshlets) = meshlets.as_ref().filter(|m| m.skips()) {
        see(encoder);
        meshlets.record_hidden(
            (device, pipelines),
            encoder,
            (&bindings, offsets),
            |e, view| canvas.begin(e, view),
        );
        copy_depth(encoder);
        uploads.last.view = Some(now_seen);
    } else {
        // Without a new copy of the depth, there is nothing to compare with.
        uploads.last.view = None;
    }

    // Add the stored shadows to Bevy's.
    for ((shadow, _, _), layer) in lights.iter().zip(&layers[1..]) {
        let Some(layer) = layer else {
            continue;
        };
        let depth = shadow.depth_attachment.get_attachment(w::StoreOp::Store);
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("Voxlets add model shadows"),
            depth_stencil_attachment: Some(depth),
            ..default()
        });
        let [x, y, width, height] = layer.scissor;
        pass.set_scissor_rect(x, y, width, height);
        let composite = &shared.composite;
        composite.draw(device, &mut pass, &layer.depth, layer.size);
        stats.cached_shadow_views += usize::from(layer.ready);
    }
    uploads.shadows.stored();
    uploads.drawn = true;
    stats.shadow_cache_bytes = models.shadow_bytes();

    let report = Report::record(device, encoder, meshlets.as_ref(), &voxels);
    models.reports.extend(report);
}

//! Draws combined models from `.voxmodel` files, or straight from GPU buffers.
use crate::{
    ShadowCache, VoxletHandoffMode, VoxletSettings,
    prepare::sample_mode,
    render::{Composite, TARGETS},
};
use bevy::{
    app::SubApp,
    asset::{AssetLoader, LoadContext, io::Reader},
    camera::MainPassResolutionOverride,
    core_pipeline::{
        Core3d, Core3dSystems,
        core_3d::CORE_3D_DEPTH_FORMAT,
        deferred::copy_lighting_id::copy_deferred_lighting_id,
        prepass::{PreviousViewUniformOffset, PreviousViewUniforms, ViewPrepassTextures},
    },
    diagnostic::FrameCount,
    math::DMat4,
    pbr::{
        LATE_SHADOW_PASS, PrepassViewBindGroup, ShadowView, ViewLightEntities, per_view_shadow_pass,
    },
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        camera::{MipBias, TemporalJitter},
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        material_bind_groups::MaterialBindGroupAllocators,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        texture::ColorAttachment,
        view::{
            ExtractedView, RetainedViewEntity, ViewDepthStencilTexture, ViewUniformOffset,
            ViewUniforms,
        },
    },
    tasks::{AsyncComputeTaskPool, Task, block_on, futures_lite::future},
};
use lodlets_core::{gpu, ids, rules, view};
use meshlets::{draw, hidden, meshes, plan};
use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};
use voxlets::draw as voxels;
use voxlets_model::{GpuModel, ModelBaker, ModelFile, ModelLayout, ModelUpload};
use wgpu as w;

mod atlas;
mod far;
mod handoff;
mod materials;
mod model;
mod quality;
mod report;
mod shadow;

use draw::{ENTRIES, Frame, Lists, Pose};
use far::{Groups, Member};
pub use far::{VoxletFarGroup, VoxletFarMember};
use gpu::{Formats, binding_limit};
use hidden::Pyramid;
use ids::{GroupId, Key, ObjectId, ViewId};
use materials::{Choices, Looks, Made, MaterialSet, Status};
pub use materials::{FadingMaterialPlugin, VoxletModelMaterials};
use model::{DrawModel, Pipelines};
use plan::{Fade, Gauge, Object, Plan};
pub use quality::{FarQuality, LodQuality, ViewQuality};
use report::Report;
use shadow::{Layer, Shadows};
use view::{Lens, View};
use voxels::{Eye, Memory, Sizes, Targets};

/// What Bevy's cameras draw to. In the last field, the first word disables glow. The second
/// packs reflectance, metallic strength, occlusion and coat.
const FORMATS: Formats = Formats {
    colors: TARGETS,
    depth: CORE_3D_DEPTH_FORMAT,
    surface: [0, 0x00ff004d],
};

/// A combined model shared by any number of [`VoxletModel`] entities. Load a
/// `.voxmodel` file or convert a [`ModelFile`] or [`GpuModel`] with `.into()`.
///
/// A [`GpuModel`] must come from the same GPU device that Bevy uses.
#[derive(Asset, TypePath, Clone)]
pub struct VoxletModelAsset(Arc<Source>);

enum Source {
    File(ModelFile),
    Gpu(GpuModel),
}

impl VoxletModelAsset {
    fn layout(&self) -> &ModelLayout {
        match &*self.0 {
            Source::File(file) => file.layout(),
            Source::Gpu(model) => &model.layout,
        }
    }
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

/// Spawn this component with a [`VoxletModelAsset`] handle. The model appears once
/// its asset and materials are ready on the GPU.
///
/// Triangles use a [`StandardMaterial`] for each surface of the model. Add
/// [`VoxletModelMaterials`] to use your own materials instead.
///
/// Every camera set up for [`Voxlet`](crate::Voxlet) can see the model regardless of
/// `RenderLayers`. Set detail with [`LodQuality`] or override it per camera with [`ViewQuality`].
#[derive(Component, Clone, Debug)]
#[require(Transform, Visibility)]
pub struct VoxletModel {
    pub asset: Handle<VoxletModelAsset>,
    /// Whether the model casts shadows from directional lights. Defaults to true.
    pub cast_shadows: bool,
    /// Multiplies [`ViewQuality::triangle_error`]. Increase it to draw fewer triangles.
    /// Zero disables triangle simplification and fading of tiny placements. Defaults to 1.
    pub error_scale: f32,
    /// Multiplies [`ViewQuality::voxel_size`]. Lower values favour finer voxels down
    /// to the smallest loaded size. Defaults to 1.
    pub voxel_scale: f32,
    /// Affects only parts baked with both triangles and voxels. By default they switch
    /// to voxels with distance, according to [`ViewQuality::voxel_switch`] and the tag's
    /// `switch` setting.
    pub mode: VoxletHandoffMode,
    /// Seed for voxel sampling and fades. Set it for repeatable patterns across runs.
    /// The default, `None`, derives a seed from the entity ID.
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

/// Add this to a camera to skip hidden meshlets without changing the image.
///
/// This helps when hills, buildings or rocks hide many models. The check costs time
/// each frame (about 0.3 ms at 1920×1080 on an Apple M1 Max). Gaps between leaves
/// make it less effective in forests, where disabling it can be faster.
///
/// Bevy's opaque meshes in the prepass and other [`VoxletModel`]s can hide meshlets. A plain
/// [`Voxlet`](crate::Voxlet) can't.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct SkipHiddenMeshlets;

/// Add this to a camera to check when each [`VoxletModel`] changes detail. Meshlets
/// appear orange, voxels blue and the far meshes of a [`VoxletFarGroup`] pink.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct ShowRepresentations;

/// Draws a camera's meshlets with the plain shader that [`ShowRepresentations`] uses. For
/// tests only.
#[doc(hidden)]
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct MatteMeshlets;

/// GPU memory budgets shared by all [`VoxletModel`] entities. Set detail with [`LodQuality`].
#[derive(Resource, Clone, Copy, Debug)]
pub struct VoxletModelSettings {
    /// Target bytes per meshlet selection list. Each of the three lists defaults to
    /// 64 MiB. Larger scenes draw in multiple rounds, which costs time but preserves
    /// the image.
    ///
    /// Lists grow as needed and keep their allocations. Each can reach twice the target
    /// or more if a single mesh placement requires it. Voxel lists are separate and
    /// uncapped. Allow about 256 bytes per model part for each camera and shadow map
    /// containing it.
    pub list_bytes: u64,
    /// Budget in bytes for model voxels. Defaults to 256 MiB.
    ///
    /// At load time, a `.voxmodel` file may drop its finest voxel sizes to fit the
    /// remaining budget. Affected parts keep drawing triangles farther away. If even
    /// the coarsest size cannot fit, only triangles remain and voxel-only parts disappear.
    /// Models made from a [`GpuModel`] count toward the budget and keep all their voxels.
    pub voxel_bytes: u64,
    /// Target bytes for all [`VoxletFarGroup`] meshes together. Defaults to 512 MiB.
    ///
    /// Groups without room for a mesh draw their members separately until lower-priority
    /// groups free space. The last mesh can exceed the target. Buffers reserve room for
    /// growth and can take about twice the target. They shrink only when no meshes remain.
    /// Building meshes can temporarily use up to about 1.1 GiB more.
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

/// Model loading, drawing and GPU memory statistics in Bevy's render world.
/// Asset counts include a shared model once, regardless of how many entities use it.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct VoxletModelStats {
    /// Assets being prepared or uploaded to the GPU, or waiting for a material.
    pub loading: usize,
    /// Assets ready to draw.
    pub ready: usize,
    /// Assets that failed to prepare or upload, or have a material that can't be used.
    /// Check the log for the cause.
    pub failed: usize,
    /// Visible entities without a ready asset, including missing and failed assets.
    pub waiting: usize,
    /// Draw calls in this frame, for cameras and shadows.
    pub draws: usize,
    /// How many of these draw meshlets with a Bevy material.
    pub material_draws: usize,
    /// Meshlet selection rounds across cameras this frame. Multiple rounds for one
    /// camera suggest increasing [`VoxletModelSettings::list_bytes`].
    pub rounds: usize,
    /// Bytes allocated for meshlet and voxel draw lists.
    pub list_bytes: u64,
    /// Bytes reserved for voxels across all models.
    pub voxel_bytes: u64,
    /// Voxel-only parts missing from ready models because their voxels exceeded
    /// [`VoxletModelSettings::voxel_bytes`].
    pub missing_parts: usize,
    /// Shadow views that reused cached layers this frame. Set [`VoxletSettings::shadow_cache`]
    /// to [`ShadowCache::Off`] to disable reuse.
    pub cached_shadow_views: usize,
    /// Bytes used by cached model shadows across cameras.
    pub shadow_cache_bytes: u64,
    /// Meshlets drawn for the last camera to report. The paired `shadow_meshlets` count
    /// covers its shadows, excluding reused layers. GPU reports arrive a few frames late.
    pub camera_meshlets: u64,
    pub shadow_meshlets: u64,
    /// Meshlets the reporting camera skipped because other surfaces hid them.
    /// Always zero without [`SkipHiddenMeshlets`].
    pub hidden_meshlets: u64,
    /// Meshlets included in `camera_meshlets` only after a second visibility check.
    /// High counts can mean rapid camera motion limits the benefit of [`SkipHiddenMeshlets`].
    pub late_meshlets: u64,
    /// Bytes used by depth pyramids for hidden meshlet checks.
    pub hidden_bytes: u64,
    /// Parts drawn as voxels by the reporting camera, including parts mid-transition.
    /// The paired `shadow_voxels` count covers its shadow views.
    pub camera_voxels: u64,
    pub shadow_voxels: u64,
    /// Groups with a far mesh ready to draw. See [`VoxletFarGroup`].
    pub far_ready: usize,
    /// Groups waiting for a new far mesh. They keep drawing the old mesh or individual models.
    pub far_waiting: usize,
    /// Groups whose far mesh failed to build. Check the log for the cause.
    pub far_failed: usize,
    /// Far meshes drawn in this frame, for all cameras.
    pub far_draws: usize,
    /// Bytes used to store and build far meshes.
    pub far_bytes: u64,
    /// Entries lost to list overflow since startup. Report any nonzero count as a Voxlets bug.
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
    /// Entity holding this model's optional far group.
    group: Option<Entity>,
    /// Index of the materials to draw with, in [`Scene::sets`]. `None` until they exist.
    set: Option<usize>,
    /// The last materials that were ready for this entity and version of the model.
    worn: Option<MaterialSet>,
}

impl Placed {
    fn key(&self, model: &DrawModel) -> Key {
        (ObjectId(self.entity.to_bits()), model.id)
    }
}

fn group_id(group: Entity) -> GroupId {
    GroupId(group.to_bits())
}

fn view_id(view: &RetainedViewEntity) -> ViewId {
    // No entity is zero, so zero can stand for a missing one.
    let other = view.auxiliary_entity.map_or(0, |entity| entity.to_bits());
    ViewId([view.main_entity.to_bits(), other, view.subview_index.into()])
}

/// Models, transforms, groups and settings copied into the render world each frame.
#[derive(Resource, Default)]
struct Scene {
    objects: Vec<Placed>,
    /// The different sets of materials in use.
    sets: Vec<MaterialSet>,
    /// For each set, why the model's meshes can't be drawn with it.
    lacks: Vec<Option<String>>,
    groups: HashMap<Entity, VoxletFarGroup>,
    /// Where each entity was in the last frame, and the materials it had.
    last: HashMap<(Entity, Id), (Mat4, Option<MaterialSet>)>,
    settings: VoxletModelSettings,
    quality: LodQuality,
    voxlets: VoxletSettings,
}

/// Preparation and upload status for one model asset.
enum State {
    Starting(Task<anyhow::Result<Started>>),
    Loading(Started),
    Ready(Arc<DrawModel>),
    Failed,
}

struct Started {
    model: Arc<DrawModel>,
    /// File uploads must finish before drawing. Models already on the GPU skip this step.
    upload: Option<Box<ModelUpload>>,
}

/// Pipelines, baker and voxel budget shared by model loading tasks and drawing.
#[derive(Default)]
struct Shared {
    pipelines: OnceLock<Arc<Pipelines>>,
    baker: OnceLock<Result<ModelBaker, String>>,
    /// Tracks voxel memory reservations across assets.
    memory: Memory,
    composite: Composite,
}

/// One camera's buffers and stored shadows, kept from frame to frame.
#[derive(Default)]
struct Uploads {
    meshlets: draw::Uploads,
    voxels: voxels::Uploads,
    shadows: Shadows,
    /// Set when this camera has drawn models since the previous check.
    drawn: bool,
}

#[derive(Resource, Default)]
struct Models {
    states: HashMap<Id, (VoxletModelAsset, State)>,
    shared: Arc<Shared>,
    /// What to draw meshes with, in the order of [`Scene::sets`].
    looks: Vec<Status>,
    groups: Groups,
    lists: Lists,
    uploads: HashMap<Entity, Uploads>,
    reports: Vec<Report>,
    /// Cameras with a preparation error. Log once until preparation succeeds again.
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
            ExtractComponentPlugin::<MatteMeshlets>::default(),
        ));
    materials::install(app);
    if let Some(render) = app.get_sub_app_mut(RenderApp) {
        install_render(render);
    }
}

fn install_render(app: &mut SubApp) {
    materials::install_render(app);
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
        Option<&'static VoxletModelMaterials>,
    ),
>;

type Sources<'w> = (
    Res<'w, Assets<VoxletModelAsset>>,
    Res<'w, Made>,
    Option<Res<'w, Assets<StandardMaterial>>>,
);

type Settings<'w> = (
    Res<'w, VoxletModelSettings>,
    Res<'w, LodQuality>,
    Res<'w, VoxletSettings>,
);

#[expect(
    clippy::mutable_key_type,
    reason = "sets are compared by address and handles, which never change"
)]
fn extract(
    (mut scene, mut models): (ResMut<Scene>, ResMut<Models>),
    items: Extract<Instances>,
    groups: Extract<Query<(Entity, &VoxletFarGroup)>>,
    sources: Extract<Sources>,
    mut choices: Local<Choices>,
    settings: Extract<Settings>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    let (assets, made, materials) = &*sources;
    let (settings, quality, voxlets) = &*settings;
    let scene = &mut *scene;
    let last = std::mem::take(&mut scene.last);
    let mut numbers = HashMap::new();
    scene.objects.clear();
    scene.sets.clear();
    scene.settings = **settings;
    scene.quality = **quality;
    scene.voxlets = **voxlets;
    scene.groups.clear();
    scene.groups.extend(groups.iter().map(|(id, g)| (id, *g)));

    // A replacement can reuse the asset ID. Discard the old state if the asset changed.
    let current = |id: &Id, old: &VoxletModelAsset| {
        assets
            .get(*id)
            .is_some_and(|new| Arc::ptr_eq(&new.0, &old.0))
    };
    models.states.retain(|id, (asset, _)| current(id, asset));

    for (entity, item, transform, visible, member, names) in &items {
        let world = transform.to_matrix();
        if !visible.get() || !world.inverse().is_finite() {
            continue;
        }
        let id = item.asset.id();
        if let Some(asset) = assets.get(id) {
            models.start(id, asset, &device, &queue, settings.voxel_bytes);
        }

        // Objects with equal materials share a set. Forget old materials of a replaced model.
        let set = choices.choose(made, id, names);
        let (previous, worn) = last.get(&(entity, id)).cloned().unwrap_or((world, None));
        let worn = worn.filter(|worn| set.as_ref().is_some_and(|set| worn.same_model(set)));
        let set = set.map(|set| {
            *numbers.entry(set).or_insert_with_key(|set| {
                scene.sets.push(set.clone());
                scene.sets.len() - 1
            })
        });
        scene.last.insert((entity, id), (world, worn.clone()));
        scene.objects.push(Placed {
            entity,
            id,
            world,
            previous,
            shadows: item.cast_shadows,
            error_scale: item.error_scale,
            voxel_scale: item.voxel_scale,
            mode: item.mode,
            seed: item.seed.unwrap_or_else(|| rules::seed(entity.to_bits())),
            group: member.map(|m| m.0),
            set,
            worn,
        });
    }
    choices.trim();
    let lacks = |set: &MaterialSet| set.lacks(materials.as_ref()?);
    scene.lacks = scene.sets.iter().map(lacks).collect();
}

impl Models {
    /// Starts one background load per asset. All assets share the `voxel_bytes` budget.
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

    /// The model and materials to draw with one of [`Scene::sets`], once both are ready.
    fn ready(&self, scene: &Scene, set: usize) -> Option<(&Arc<DrawModel>, &Arc<Looks>)> {
        match self.looks.get(set)? {
            Status::Ready(looks) => Some((self.model(&scene.sets[set])?, looks)),
            Status::Waiting | Status::Failed => None,
        }
    }

    /// Finds the models whose materials aren't ready. The value tells whether one failed.
    fn undressed(&self, scene: &Scene) -> HashMap<Id, bool> {
        let missing = scene.objects.iter().filter(|o| o.set.is_none());
        let mut undressed: HashMap<_, _> = missing.map(|o| (o.id, false)).collect();
        for (set, look) in scene.sets.iter().zip(&self.looks) {
            let failed = match look {
                Status::Ready(_) => continue,
                Status::Waiting => false,
                Status::Failed => true,
            };
            *undressed.entry(set.id()).or_default() |= failed;
        }
        undressed
    }

    /// Total bytes in cached shadow layers across cameras.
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
        let pipelines = self
            .pipelines
            .get_or_init(|| Pipelines::new(device, FORMATS).into());
        let started = match source {
            Source::Gpu(model) => {
                let memory = self.memory.count(model.voxels.iter().flatten());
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
                        // A level following a finer one needs an extra four bytes per 64 cells.
                        let own = level.byte_len() as u64;
                        [own, own + u64::from(level.grid().cells() / 16)]
                    };
                    Sizes {
                        levels: levels.map(size).collect(),
                        only: !part.policy.uses.meshlets(),
                    }
                });
                let sizes: Vec<_> = sizes.collect();
                let most = binding_limit(device);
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
        self.composite.warm(device);
        Ok(started)
    }
}

impl State {
    /// Polls preparation and upload without waiting. Propagates errors from either stage.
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

/// Advances model loads and far mesh builds, then collects GPU reports from earlier frames.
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
    let undressed = models.undressed(&scene);
    for (id, (_, state)) in &mut models.states {
        if let Err(error) = state.advance() {
            tracing::error!("a Voxlets model can't be drawn: {error:#}");
            *state = State::Failed;
        }
        match (state, undressed.get(id)) {
            (State::Failed, _) | (State::Ready(_), Some(true)) => next.failed += 1,
            (State::Starting(_) | State::Loading(_), _) | (_, Some(false)) => next.loading += 1,
            (State::Ready(model), None) => {
                next.ready += 1;
                next.missing_parts += model.handoff.missing;
            }
        }
    }
    let ready = |o: &&Placed| o.set.is_some_and(|set| models.ready(&scene, set).is_some());
    next.waiting = scene.objects.len() - scene.objects.iter().filter(ready).count();

    // Update far groups only after checking which members finished loading.
    if let Some(pipelines) = models.shared.pipelines.get() {
        let mut update = far::Update {
            settings: scene
                .groups
                .iter()
                .map(|(&group, own)| (group_id(group), *own))
                .collect(),
            pitch_scale: scene.quality.far.pitch_scale,
            most_bytes: scene.settings.far_bytes,
            ..default()
        };
        for object in &scene.objects {
            let Some(group) = object.group.map(group_id) else {
                continue;
            };
            match models.states.get(&object.id) {
                Some((_, State::Ready(model))) => {
                    let member = Member {
                        key: object.key(model),
                        world: object.world,
                        seed: object.seed,
                        mode: object.mode,
                    };
                    update.members.push((group, member, model));
                }
                Some((_, State::Starting(_) | State::Loading(_))) => {
                    update.loading.insert(group);
                }
                // Missing or failed assets must not stall the whole group.
                Some((_, State::Failed)) | None => {}
            }
        }
        let gpu = (device.wgpu_device(), &**queue);
        let totals = models.groups.update(gpu, pipelines, update);
        next.far_ready = totals.ready;
        next.far_waiting = totals.waiting;
        next.far_failed = totals.failed;
        next.far_bytes = totals.bytes;
    }

    models.reports.retain_mut(|report| match report.take() {
        Ok(None) => true,
        Ok(Some(totals)) => {
            [next.camera_voxels, next.shadow_voxels] = totals.voxels;
            let meshlets = totals.meshlets;
            [next.camera_meshlets, next.shadow_meshlets] = meshlets.drawn;
            next.hidden_meshlets = meshlets.hidden;
            next.late_meshlets = meshlets.late;
            next.missed += meshlets.missed;
            false
        }
        // Discard unavailable reports without changing the previous counts.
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
            uploads.meshlets.last = default();
        }
    }
    next.shadow_cache_bytes = models.shadow_bytes();
    let pyramids = models
        .uploads
        .values()
        .filter_map(|u| u.meshlets.last.pyramid.as_ref());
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
        Has<MatteMeshlets>,
        Option<&'static ViewQuality>,
    ),
);

/// Builds the view used to choose detail. Pass the viewport origin and size in pixels
/// and the frame number used for sampling.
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
    let place = (steady, viewport);
    let eye = Eye::new(&own, place, sampling, (bias, switch), FORMATS.surface);
    (own, eye)
}

/// Where a camera and its shadow maps are drawn.
struct Canvas<'a> {
    /// G-buffer images in the order of [`TARGETS`](crate::render::TARGETS).
    colors: [&'a ColorAttachment; 4],
    depth: &'a ViewDepthStencilTexture,
    viewport: UVec4,
    lights: &'a [(&'a ShadowView, &'a ExtractedView, &'a ViewUniformOffset)],
    /// Optional shadow layer per view, with the camera's empty entry first.
    layers: &'a [Option<Layer>],
}

impl Canvas<'_> {
    /// View 0 draws to the camera. Later views draw to their cached layer or shadow map.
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
    (bevy_views, groups): (Res<PrepassViewBindGroup>, Res<MaterialBindGroupAllocators>),
    (device, queue, mut ctx): (Res<RenderDevice>, Res<RenderQueue>, RenderContext),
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
        (skip, paint, matte, quality),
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
    let (Some(bevy_camera), Some(bevy_light)) =
        (&bevy_views.motion_vectors, &bevy_views.no_motion_vectors)
    else {
        return;
    };
    let models = &mut *models;
    let shared = models.shared.clone();
    let Some(pipelines) = shared.pipelines.get() else {
        return;
    };

    // Assign one index per ready set of materials and keep a separate pose for each copy.
    let mut numbers = HashMap::new();
    let mut ready: Vec<Arc<DrawModel>> = vec![];
    let mut materials: Vec<Vec<draw::Material>> = vec![];
    let mut versions = vec![];
    let mut placed = vec![];
    let mut poses = vec![];
    for object in &scene.objects {
        let Some(set) = object.set else {
            continue;
        };
        let number = *numbers.entry(set).or_insert_with(|| {
            let (model, looks) = models.ready(&scene, set)?;
            // Debug colours need the built-in shader.
            let (own, version) = if paint || matte {
                (vec![], 0)
            } else {
                (looks.materials(&groups)?, looks.version)
            };
            ready.push(model.clone());
            materials.push(own);
            versions.push(version);
            Some(ready.len() - 1)
        });
        let Some(number) = number else {
            continue;
        };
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
    let ids: Vec<_> = ids.map(|v| view_id(&v.retained_view_entity)).collect();

    let device = device.wgpu_device();
    let most = scene.settings.list_bytes.min(binding_limit(device));
    let others = models.uploads.iter().filter(|(other, _)| **other != id);
    let stored = others.map(|(_, uploads)| uploads.shadows.bytes()).sum();
    let uploads = models.uploads.entry(id).or_default();
    let lists = &mut models.lists;

    // Reuse previous depth only if the camera still uses the same viewport.
    let last = &mut uploads.meshlets.last;
    let skip = skip && viewport.z > 0 && viewport.w > 0;
    if last.pyramid.as_ref().map(Pyramid::viewport) != skip.then_some(viewport) {
        *last = default();
        let hidden = &pipelines.meshlets.hidden;
        last.pyramid = skip.then(|| Pyramid::new(device, hidden, viewport));
    }
    all[0].last = last.view;
    let now_seen = (all[0].view_from_world, all[0].clip_from_view);

    let prepared = (|| {
        // Assign pixels first so parts drawn entirely as voxels can skip meshlet selection.
        let objects = placed.iter().map(|&(model, object)| handoff::Object {
            handoff: &ready[model].handoff,
            voxels: &ready[model].voxels,
            world: object.world,
            mode: object.mode,
        });
        let mut shares = handoff::shares(&objects.collect::<Vec<_>>(), &eyes[0]);
        let objects = placed.iter().map(|&(model, object)| voxels::Object {
            model,
            voxels: &ready[model].voxels,
            world: object.world,
            previous: object.previous,
            seed: object.seed,
            voxel_size: voxel_size(object),
            shadows: object.shadows,
            key: object.key(&ready[model]),
        });
        let objects: Vec<_> = objects.collect();

        // Only switch to a far mesh after voxels have fully replaced the triangles.
        let members = placed
            .iter()
            .map(|&(model, object)| (object.key(&ready[model]), object.mode, &ready[model]));
        let members: Vec<_> = members.collect();
        let camera = (&all[0], &eyes[0], &quality);
        let choice = models.groups.choose(camera, &members, &shares);
        for mesh in &choice.meshes {
            shares.push([mesh.left_out]);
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
            ready.iter().map(|model| model.voxels.clone()).collect(),
            targets,
        )?;
        let far_model = ready.len();
        let meshes = ready.iter().map(|model| &model.meshes);
        let meshes: Vec<_> = meshes.chain(&choice.shared).cloned().collect();
        materials.resize_with(meshes.len(), Vec::new);

        // Fade tiny triangle placements unless the model requests full detail.
        let lens = Lens::new(&all[0]);
        let mut fades = vec![];
        let gauges = placed.iter().map(|&(model, object)| {
            let (model, world) = (&meshes[model], object.world.as_dmat4());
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
                sections: &meshes[model].sections,
                limits: &meshes[model].limits,
                center: meshes[model].center,
                radius: meshes[model].radius,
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

        // Skip redraws for shadow views with a reusable layer.
        let casters = placed.iter().zip(&objects);
        let casters = casters.map(|(&(model, object), own)| shadow::Object {
            model: &ready[model],
            values: shadow::Values {
                key: object.key(&ready[model]),
                world: object.world,
                seed: object.seed,
                error: error(object),
                voxel_size: voxel_size(object),
                fade_out: quality.fade_out,
                look: versions[model],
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
            let gpu = (device, FORMATS.depth);
            uploads
                .shadows
                .update(gpu, views, viewports, &casters, stored)
        };
        let drawn = |view: usize| !layers[view].as_ref().is_some_and(|l| l.ready);

        // Draw far meshes only for the camera. Their members still cast the shadows.
        let first_far = placed.len();
        for (i, mesh) in (first_far..).zip(&choice.meshes) {
            objects.push(mesh.object(far_model, voxels.shares(i)));
            let (world, previous) = (mesh.world, mesh.world);
            poses.push(Pose { world, previous });
        }

        let most = ENTRIES.map(|bytes| (most / bytes).max(1));
        let mut views: Vec<_> = all.iter().enumerate().filter(|(v, _)| drawn(*v)).collect();
        // Process the camera last so its lists survive until the voxel pass.
        views.rotate_left(1);
        let plan = Plan::new(views, &objects, most);
        let meshlets = Frame::new(
            (device, &queue),
            &pipelines.meshlets,
            (&mut uploads.meshlets, lists),
            &plan,
            (&meshes, &materials),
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
    // The camera's batches are drawn twice when some of their meshlets may be hidden.
    let late = meshlets.as_ref().is_some_and(Frame::skips);
    let calls = |batch: &plan::Batch| if late && batch.view == 0 { 2 } else { 1 };
    stats.draws += voxel_draws;
    for batch in &plan.batches {
        // Materials without shadows draw nothing in shadow maps.
        let material = materials[batch.model].get(batch.mesh);
        let calls = match material {
            Some(material) if material.pass(batch.view).is_none() => 0,
            _ => calls(batch),
        };
        stats.draws += calls;
        stats.material_draws += if material.is_some() { calls } else { 0 };
    }
    stats.far_draws += far_draws;
    stats.rounds += plan.rounds.len();

    let canvas = Canvas {
        colors: [normal, motion, deferred, route],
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
    let choosing = (&pipelines.voxels, Some(&pipelines.share));
    voxels.choose(choosing, encoder, &mut uploads.voxels);
    for layer in layers.iter().flatten().filter(|l| !l.ready) {
        drop(layer.begin(encoder, w::LoadOp::Clear(0.)));
    }
    // Refresh the depth copy before building the pyramid for this frame and the next.
    let see = |encoder: &mut w::CommandEncoder| {
        if let Some(pyramid) = &uploads.meshlets.last.pyramid {
            let hidden = &pipelines.meshlets.hidden;
            pyramid.update(device, hidden, encoder, textures_depth);
        }
    };
    let own = draw::bind_views(device, &pipelines.meshlets, now, before);
    let light_offsets: Vec<_> = lights.iter().map(|(_, _, offset)| offset.offset).collect();
    let bindings = draw::Views {
        own: &own,
        offsets,
        bevy: [bevy_camera, bevy_light],
        lights: &light_offsets,
    };
    if let Some(meshlets) = &meshlets {
        meshlets.record(
            (device, &pipelines.meshlets),
            encoder,
            bindings,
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

    // Draw meshlets first so voxel rays can stop at their depth.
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

    // Recheck hidden meshlets against this frame's depth after drawing everything else.
    if let Some(meshlets) = meshlets.as_ref().filter(|m| m.skips()) {
        see(encoder);
        let own = (device, &pipelines.meshlets);
        meshlets.record_hidden(own, encoder, bindings, |e, view| canvas.begin(e, view));
        copy_depth(encoder);
        uploads.meshlets.last.view = Some(now_seen);
    } else {
        // Without fresh depth the previous view is no longer valid for visibility checks.
        uploads.meshlets.last.view = None;
    }

    // Merge cached model depths into Bevy's shadow maps.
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

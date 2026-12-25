//! Draws combined models from `.lodlets` files, or straight from GPU buffers.
use crate::{
    HandoffMode, LodDrawSettings, LodSampling, ShadowCache, composite::Composite, shaders,
};
use bevy::{
    app::SubApp,
    camera::MainPassResolutionOverride,
    core_pipeline::{
        Core3d, Core3dSystems,
        core_3d::CORE_3D_DEPTH_FORMAT,
        deferred::{
            DEFERRED_LIGHTING_PASS_ID_FORMAT, DEFERRED_PREPASS_FORMAT,
            copy_lighting_id::copy_deferred_lighting_id,
        },
        prepass::{
            MOTION_VECTOR_PREPASS_FORMAT, NORMAL_PREPASS_FORMAT, PreviousViewUniformOffset,
            PreviousViewUniforms, ViewPrepassTextures,
        },
    },
    diagnostic::FrameCount,
    pbr::{
        LATE_SHADOW_PASS, PrepassViewBindGroup, ShadowView, ViewLightEntities, per_view_shadow_pass,
    },
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        camera::{ExtractedCamera, MipBias, TemporalJitter},
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        material_bind_groups::MaterialBindGroupAllocators,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        texture::ColorAttachment,
        view::{
            ExtractedView, RetainedViewEntity, ViewDepthStencilTexture, ViewUniformOffset,
            ViewUniforms,
        },
    },
    tasks::{AsyncComputeTaskPool, IoTaskPool, Task, block_on, futures_lite::future},
};
use lodlets::draw::{
    self, Bindings, Canvas, DrawModel, FarGroup, Formats, FrameSettings, FrameView, GroupId,
    Loader, Loading, Look, Member, Object, ObjectId, Pattern, Program, Programs, Renderer,
    ShadowProgram, StreamStats as LodStreamStats, Streaming as LodStreaming, Targets, Update,
    ViewId,
};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
};
use wgpu as w;

mod assets;
mod hooks;
mod materials;
mod quality;

use assets::FileLoader;
pub use assets::LodModelAsset;
use hooks::Recolor;
pub use hooks::{LodColorPlugin, LodColorValues, LodMovement};
use materials::{Choices, Looks, Made, MaterialSet, Status};
pub use materials::{FadingMaterialPlugin, LodModelMaterials};
pub use quality::{CameraQuality, LodQuality};

/// Formats of Bevy's G-buffer in the order its materials write them: normals, motion
/// vectors, surface properties and lighting pass.
const TARGETS: [w::TextureFormat; 4] = [
    NORMAL_PREPASS_FORMAT,
    MOTION_VECTOR_PREPASS_FORMAT,
    DEFERRED_PREPASS_FORMAT,
    DEFERRED_LIGHTING_PASS_ID_FORMAT,
];

/// What Bevy's cameras draw to. In the last field, the first word disables glow. The second
/// packs reflectance, metallic strength, occlusion and coat.
fn formats() -> Formats {
    Formats {
        colors: TARGETS.to_vec(),
        depth: CORE_3D_DEPTH_FORMAT,
        words: [0, 0x00ff004d],
    }
}

/// Shaders that fill Bevy's G-buffer and shadow maps. Meshlets without a material get a plain
/// matte surface. Pass how to change the colours of voxels and far meshes, if an app does.
fn programs(recolor: Option<Recolor>) -> Programs {
    let [mut model, mut far] = [shaders::MODEL, shaders::FAR].map(Cow::from);
    if let Some(own) = &recolor {
        let sources = [shaders::RECOLORED_MODEL, shaders::RECOLORED_FAR];
        [model, far] = sources.map(|source| format!("{source}\n{}", own.source).into());
    }
    let resources = recolor.map(|own| own.resources);
    Programs {
        meshlets: Program {
            source: shaders::MESHLETS.into(),
            camera: ["camera_corner", "camera", "camera_holes"],
            shadow: Some(ShadowProgram {
                vertex: "shadow_only",
                holes: "shadow_holes",
                clamped: ["shadow_clamped", "shadow_depth"],
            }),
            always_fades: false,
            resources: None,
        },
        far: Program {
            source: far,
            camera: ["corner", "far", "far"],
            shadow: None,
            always_fades: true,
            resources: resources.clone(),
        },
        voxels: draw::VoxelProgram {
            source: model,
            vertex: "corner",
            camera: ["clipped", "camera"],
            shadow: "shadow",
            resources,
        },
    }
}

/// Spawn this component with a [`LodModelAsset`] handle. The model appears once
/// its asset and materials are ready on the GPU.
///
/// A model from a file first appears with coarse voxels, and gets finer ones as they load. When
/// you replace the asset behind the handle, the old model stays until the new one is ready.
///
/// Triangles use a [`StandardMaterial`] for each surface of the model. Add
/// [`LodModelMaterials`] to use your own materials instead.
///
/// Every camera without MSAA and with depth, normal, motion vector and deferred prepasses can see
/// the model, regardless of `RenderLayers`. Set detail with [`LodQuality`] or override it per
/// camera with [`CameraQuality`].
#[derive(Component, Clone, Debug)]
#[require(Transform, Visibility)]
pub struct LodModel {
    pub asset: Handle<LodModelAsset>,
    /// Whether the model casts shadows from directional lights. Defaults to true.
    pub cast_shadows: bool,
    /// Multiplies [`ViewQuality::triangle_error`](crate::ViewQuality::triangle_error). Increase it to draw fewer triangles.
    /// Zero disables triangle simplification and fading of tiny placements. Defaults to 1.
    pub error_scale: f32,
    /// Multiplies [`ViewQuality::voxel_size`](crate::ViewQuality::voxel_size). Lower values
    /// favour finer voxels, down to the smallest size in the model. Defaults to 1.
    pub voxel_scale: f32,
    /// Affects only parts baked with both triangles and voxels. By default they switch
    /// to voxels with distance, according to
    /// [`ViewQuality::voxel_switch`](crate::ViewQuality::voxel_switch) and the tag's `switch`
    /// setting.
    pub mode: HandoffMode,
    /// Seed for voxel sampling and fades. Set it for repeatable patterns across runs.
    /// The default, `None`, derives a seed from the entity ID.
    pub seed: Option<u32>,
    /// Two unsigned integers passed to [`LodColorPlugin`] for this model's voxels. For
    /// example, use one as a highlight flag. You can change them every frame. Both default
    /// to zero.
    ///
    /// Far meshes combine models and always receive zeros. Bevy triangle materials cannot
    /// read these values. Use [`LodModelMaterials`] to give the model its own materials.
    pub custom: [u32; 2],
}

impl LodModel {
    pub fn new(asset: Handle<LodModelAsset>) -> Self {
        Self {
            asset,
            cast_shadows: true,
            error_scale: 1.,
            voxel_scale: 1.,
            mode: HandoffMode::Auto,
            seed: None,
            custom: [0; 2],
        }
    }
}

/// Draws the voxels of nearby models as one mesh in the distance. Put this component on
/// a group entity and give each [`LodModel`] a [`LodFarMember`] pointing to that entity.
///
/// See [`FarGroup`] for how to choose groups and their settings. Set the memory budget with
/// [`LodModelSettings::far_bytes`].
///
/// ```
/// use bevy_lodlets::{FarGroup, LodFarGroup};
///
/// // Cells one and a half units wide, switching later than usual.
/// let group = LodFarGroup(FarGroup { switch_scale: 0.8, ..FarGroup::new(1.5) });
/// ```
#[derive(Component, Deref, DerefMut, Clone, Copy, Debug, PartialEq)]
pub struct LodFarGroup(pub FarGroup);

impl LodFarGroup {
    /// Creates a group with cell width `pitch` in world units and the default quality scales.
    pub fn new(pitch: f32) -> Self {
        Self(FarGroup::new(pitch))
    }
}

/// Add this to a [`LodModel`] and pass the group entity.
/// It has no effect if that entity lacks [`LodFarGroup`].
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LodFarMember(pub Entity);

/// Add this to a camera to skip hidden meshlets without changing the image.
///
/// This helps when hills, buildings or rocks hide many models. The check costs time
/// each frame (about 0.3 ms at 1920×1080 on an Apple M1 Max). Gaps between leaves
/// make it less effective in forests, where disabling it can be faster.
///
/// Bevy's opaque meshes in the prepass and other [`LodModel`]s can hide meshlets.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct SkipHiddenMeshlets;

/// Add this to a camera to check when each [`LodModel`] changes detail. Meshlets
/// appear orange, voxels blue and the far meshes of a [`LodFarGroup`] pink.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct ShowRepresentations;

/// Draws a camera's meshlets with the plain shader that [`ShowRepresentations`] uses. For
/// tests only.
#[doc(hidden)]
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default)]
#[extract_app(RenderApp)]
pub struct MatteMeshlets;

/// GPU memory budgets shared by all [`LodModel`] entities. Set detail with [`LodQuality`].
#[derive(Resource, Clone, Copy, Debug)]
pub struct LodModelSettings {
    /// Target bytes per meshlet selection list. Each of the three lists defaults to
    /// 64 MiB. Larger scenes draw in multiple rounds, which costs time but preserves
    /// the image.
    ///
    /// Lists grow as needed and keep their allocations. Each can reach twice the target
    /// or more if a single mesh placement requires it. Voxel lists are separate and
    /// uncapped. Allow about 256 bytes per model part for each camera and shadow map
    /// containing it.
    pub list_bytes: u64,
    /// How voxels load from files, and how much memory they may use together.
    ///
    /// Cameras and shadows decide which voxels to load. Until those are there, and if they don't
    /// fit, coarser ones are drawn instead.
    pub streaming: LodStreaming,
    /// Target bytes for all [`LodFarGroup`] meshes together. Defaults to 512 MiB.
    ///
    /// Groups without room for a mesh draw their members separately until lower-priority
    /// groups free space. The last mesh can exceed the target. Buffers reserve room for
    /// growth and can take about twice the target. They shrink only when no meshes remain.
    /// Building meshes can temporarily use up to about 1.1 GiB more.
    pub far_bytes: u64,
}

impl Default for LodModelSettings {
    fn default() -> Self {
        Self {
            list_bytes: 64 << 20,
            streaming: default(),
            far_bytes: 512 << 20,
        }
    }
}

/// Model loading, drawing and GPU memory statistics in Bevy's render world.
/// Asset counts include a shared model once, regardless of how many entities use it.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct LodModelStats {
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
    /// camera suggest increasing [`LodModelSettings::list_bytes`].
    pub rounds: usize,
    /// Bytes allocated for meshlet and voxel draw lists.
    pub list_bytes: u64,
    /// Bytes reserved for voxels across all models.
    pub voxel_bytes: u64,
    /// Voxels being loaded from files, and totals since startup.
    pub streaming: LodStreamStats,
    /// Shadow views that reused cached layers this frame. Set [`LodDrawSettings::shadow_cache`]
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
    /// Groups with a far mesh ready to draw. See [`LodFarGroup`].
    pub far_ready: usize,
    /// Groups waiting for a new far mesh. They keep drawing the old mesh or individual models.
    pub far_waiting: usize,
    /// Groups whose far mesh failed to build. Check the log for the cause.
    pub far_failed: usize,
    /// Far meshes drawn in this frame, for all cameras.
    pub far_draws: usize,
    /// Bytes used to store and build far meshes.
    pub far_bytes: u64,
    /// Entries lost to list overflow since startup. Report any nonzero count as a LODlets bug.
    pub missed: u64,
}

type Id = AssetId<LodModelAsset>;

/// A model to draw in this frame.
struct Placed {
    entity: Entity,
    id: Id,
    world: Mat4,
    shadows: bool,
    error_scale: f32,
    voxel_scale: f32,
    mode: HandoffMode,
    seed: u32,
    custom: [u32; 2],
    /// The reach and strength of its [`LodMovement`], or zeros.
    movement: [f32; 2],
    /// Entity holding this model's optional far group.
    group: Option<Entity>,
    /// Index of the materials to draw with, in [`Scene::sets`]. `None` until they exist.
    set: Option<usize>,
    /// The last materials that were ready for this entity and version of the model.
    worn: Option<MaterialSet>,
}

impl Placed {
    fn object_id(&self) -> ObjectId {
        ObjectId(self.entity.to_bits())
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
    groups: HashMap<Entity, LodFarGroup>,
    /// The materials that each entity had in the last frame.
    last: HashMap<(Entity, Id), Option<MaterialSet>>,
    settings: LodModelSettings,
    quality: LodQuality,
    drawing: LodDrawSettings,
}

/// Preparation and upload status for one model asset.
enum State {
    Starting(Task<anyhow::Result<Loading>>),
    Loading(Loading),
    Ready(Arc<DrawModel>),
    Failed,
}

/// Used by both model loading tasks and drawing.
struct Shared {
    loader: Loader,
    composite: Composite,
}

impl Shared {
    /// Pass how to change the colours of voxels and far meshes, if an app does.
    fn new(recolor: Option<Recolor>) -> Self {
        let spawn: draw::Spawn = Arc::new(|job| IoTaskPool::get().spawn(job).detach());
        Self {
            loader: Loader::new(formats(), programs(recolor), Some(spawn)),
            composite: default(),
        }
    }
}

impl Default for Shared {
    fn default() -> Self {
        Self::new(None)
    }
}

/// The objects that cameras draw, kept from frame to frame.
#[derive(Default)]
struct Kept {
    scene: draw::Scene,
    /// The model of each object in the scene.
    ids: HashMap<ObjectId, Id>,
    /// Numbers that sets of materials keep for as long as something uses them. Each one is the
    /// index of a look.
    looks: HashMap<MaterialSet, usize>,
}

impl Kept {
    /// Passes on what changed, once per frame.
    #[expect(
        clippy::mutable_key_type,
        reason = "sets are compared by address and handles, which never change"
    )]
    fn update(&mut self, scene: &Scene) {
        // Keep the numbers of sets that are still in use, and fill the gaps with new ones.
        let mut used = vec![false; scene.sets.len()];
        for set in scene.objects.iter().filter_map(|o| o.set) {
            used[set] = true;
        }
        let used = scene.sets.iter().zip(used).filter(|(_, used)| *used);
        let used: Vec<_> = used.map(|(set, _)| set).collect();
        let all: HashSet<_> = used.iter().copied().collect();
        self.looks.retain(|set, _| all.contains(set));
        let taken: HashSet<_> = self.looks.values().copied().collect();
        let mut free = (0..).filter(|number| !taken.contains(number));
        for set in used {
            if !self.looks.contains_key(set) {
                self.looks.extend(free.next().map(|n| (set.clone(), n)));
            }
        }
        let numbers: Vec<_> = scene.sets.iter().map(|s| self.looks.get(s)).collect();

        let mut old = std::mem::take(&mut self.ids);
        for object in &scene.objects {
            // Keep objects without materials too, so that their motion is right from the start.
            let look = object.set.and_then(|set| numbers[set]).copied();
            let id = object.object_id();
            if old.remove(&id).is_some_and(|model| model != object.id) {
                self.scene.remove(id);
            }
            self.ids.insert(id, object.id);
            self.scene.insert(Object {
                id,
                look,
                world: object.world,
                mode: object.mode,
                seed: object.seed,
                shadows: object.shadows,
                error_scale: object.error_scale,
                voxel_scale: object.voxel_scale,
                reach: object.movement[0],
                strength: object.movement[1],
                custom: object.custom,
            });
        }
        // Slots must not depend on the order of a hash map.
        let mut gone: Vec<_> = old.into_keys().collect();
        gone.sort_unstable();
        for id in gone {
            self.scene.remove(id);
        }
        self.scene.advance();
    }
}

#[derive(Resource, Default)]
struct Models {
    states: HashMap<Id, (LodModelAsset, State)>,
    /// Models whose asset was replaced, while something still draws them.
    replaced: Vec<(LodModelAsset, Arc<DrawModel>)>,
    shared: Arc<Shared>,
    /// What to draw meshes with, in the order of [`Scene::sets`].
    looks: Vec<Status>,
    renderer: Renderer,
    kept: Kept,
    /// Cameras with a preparation error. Log once until preparation succeeds again.
    too_large: HashSet<ViewId>,
}

pub(crate) fn install(app: &mut App) {
    app.init_asset::<LodModelAsset>()
        .init_asset_loader::<FileLoader>()
        .init_resource::<LodModelSettings>()
        .init_resource::<LodQuality>()
        .add_plugins((
            ExtractComponentPlugin::<CameraQuality>::default(),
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
        .init_resource::<LodModelStats>()
        .add_systems(ExtractSchedule, extract)
        .add_systems(Render, load.in_set(RenderSystems::PrepareResources))
        .add_systems(
            Core3d,
            draw_models
                .after(Core3dSystems::Prepass)
                .after(per_view_shadow_pass::<LATE_SHADOW_PASS>)
                .before(copy_deferred_lighting_id),
        );
}

type Instances<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static LodModel,
        &'static GlobalTransform,
        &'static InheritedVisibility,
        Option<&'static LodFarMember>,
        Option<&'static LodModelMaterials>,
        Option<&'static LodMovement>,
    ),
>;

type Sources<'w> = (
    Res<'w, Assets<LodModelAsset>>,
    Res<'w, Made>,
    Option<Res<'w, Assets<StandardMaterial>>>,
);

type Settings<'w> = (
    Res<'w, LodModelSettings>,
    Res<'w, LodQuality>,
    Res<'w, LodDrawSettings>,
);

#[expect(
    clippy::mutable_key_type,
    reason = "sets are compared by address and handles, which never change"
)]
fn extract(
    (mut scene, mut models): (ResMut<Scene>, ResMut<Models>),
    items: Extract<Instances>,
    groups: Extract<Query<(Entity, &LodFarGroup)>>,
    sources: Extract<Sources>,
    mut choices: Local<Choices>,
    settings: Extract<Settings>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    let (assets, made, materials) = &*sources;
    let (settings, quality, drawing) = &*settings;
    let scene = &mut *scene;
    let last = std::mem::take(&mut scene.last);
    let mut numbers = HashMap::new();
    scene.objects.clear();
    scene.sets.clear();
    scene.settings = **settings;
    scene.quality = **quality;
    scene.drawing = **drawing;
    scene.groups.clear();
    scene.groups.extend(groups.iter().map(|(id, g)| (id, *g)));

    // A new asset can take over the ID of an old one. Set the old model aside in that case.
    let Models {
        states, replaced, ..
    } = &mut *models;
    states.retain(|id, (asset, state)| match assets.get(*id) {
        Some(new) if new.is(asset) => true,
        new => {
            if let (Some(_), State::Ready(model)) = (new, state) {
                replaced.push((asset.clone(), model.clone()));
            }
            false
        }
    });

    for (entity, item, transform, visible, member, names, movement) in &items {
        let world = transform.to_matrix();
        if !visible.get() || !world.inverse().is_finite() {
            continue;
        }
        let id = item.asset.id();
        if let Some(asset) = assets.get(id) {
            models.start(id, asset, &device, &queue);
        }

        // Objects with equal materials share a set. Forget the materials of a removed model.
        let movement = movement.filter(|movement| movement.moves());
        let set = choices.choose(made, id, names);
        let set = set.map(|set| set.moved_by(movement.map(|m| m.shader.clone())));
        let worn = last.get(&(entity, id)).cloned().flatten();
        let worn = worn.filter(|_| set.is_some());
        let set = set.map(|set| {
            *numbers.entry(set).or_insert_with_key(|set| {
                scene.sets.push(set.clone());
                scene.sets.len() - 1
            })
        });
        scene.last.insert((entity, id), worn.clone());
        scene.objects.push(Placed {
            entity,
            id,
            world,
            shadows: item.cast_shadows,
            error_scale: item.error_scale,
            voxel_scale: item.voxel_scale,
            mode: item.mode,
            seed: item.seed.unwrap_or_else(|| draw::seed(entity.to_bits())),
            custom: item.custom,
            movement: movement.map_or([0.; 2], |m| [m.reach, m.strength]),
            group: member.map(|m| m.0),
            set,
            worn,
        });
    }
    choices.trim();
    let worn = |asset: &LodModelAsset| {
        let mut worn = scene.last.values().flatten();
        worn.any(|worn| worn.asset().is(asset))
    };
    models.replaced.retain(|(asset, _)| worn(asset));
    let lacks = |set: &MaterialSet| set.lacks(materials.as_ref()?);
    scene.lacks = scene.sets.iter().map(lacks).collect();
}

impl Models {
    /// Starts one background load per asset.
    fn start(&mut self, id: Id, asset: &LodModelAsset, device: &RenderDevice, queue: &RenderQueue) {
        if self.states.contains_key(&id) {
            return;
        }
        let (source, shared) = (asset.clone(), self.shared.clone());
        let (device, queue) = (device.wgpu_device().clone(), (**queue).clone());
        let task = AsyncComputeTaskPool::get().spawn(async move {
            let gpu = (&device, &queue);
            let loading = shared.loader.start(&source.0, gpu)?;
            shared.composite.warm(&device);
            Ok(loading)
        });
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
}

impl State {
    /// Polls preparation and upload without waiting. Propagates errors from either stage.
    fn advance(&mut self) -> anyhow::Result<()> {
        if let Self::Starting(task) = self {
            match block_on(future::poll_once(task)).transpose()? {
                None => return Ok(()),
                Some(loading) => *self = Self::Loading(loading),
            }
        }
        if let Self::Loading(loading) = self
            && let Some(model) = loading.advance()?
        {
            *self = Self::Ready(model);
        }
        Ok(())
    }
}

/// Collects GPU reports from earlier frames, then advances model loads, far mesh builds and
/// voxel loads. Loaded voxels only change here, so all cameras in a frame draw the same ones.
fn load(
    scene: Res<Scene>,
    mut models: ResMut<Models>,
    mut stats: ResMut<LodModelStats>,
    views: Query<&ExtractedView, With<ExtractedCamera>>,
    (device, queue): (Res<RenderDevice>, Res<RenderQueue>),
) {
    let models = &mut *models;
    let mut next = LodModelStats {
        camera_meshlets: stats.camera_meshlets,
        shadow_meshlets: stats.shadow_meshlets,
        hidden_meshlets: stats.hidden_meshlets,
        late_meshlets: stats.late_meshlets,
        camera_voxels: stats.camera_voxels,
        shadow_voxels: stats.shadow_voxels,
        missed: stats.missed,
        ..default()
    };
    let views = views.iter().map(|view| view_id(&view.retained_view_entity));
    let views: HashSet<_> = views.collect();
    models.too_large.retain(|view| views.contains(view));
    for totals in models.renderer.collect(|view| views.contains(&view)) {
        [next.camera_voxels, next.shadow_voxels] = totals.voxels;
        let meshlets = totals.meshlets;
        [next.camera_meshlets, next.shadow_meshlets] = meshlets.drawn;
        next.hidden_meshlets = meshlets.hidden;
        next.late_meshlets = meshlets.late;
        next.missed += meshlets.missed;
    }
    if next.missed > stats.missed {
        tracing::error!("LODlets lost {} meshlets", next.missed - stats.missed);
    }

    let undressed = models.undressed(&scene);
    for (id, (_, state)) in &mut models.states {
        if let Err(error) = state.advance() {
            tracing::error!("a LODlets model can't be drawn: {error:#}");
            *state = State::Failed;
        }
        match (state, undressed.get(id)) {
            (State::Failed, _) | (State::Ready(_), Some(true)) => next.failed += 1,
            (State::Starting(_) | State::Loading(_), _) | (_, Some(false)) => next.loading += 1,
            (State::Ready(_), None) => next.ready += 1,
        }
    }
    let ready = |o: &&Placed| o.set.is_some_and(|set| models.ready(&scene, set).is_some());
    next.waiting = scene.objects.len() - scene.objects.iter().filter(ready).count();

    // Update far groups only after checking which members finished loading.
    if let Some(pipelines) = models.shared.loader.pipelines() {
        let mut update = Update {
            settings: scene
                .groups
                .iter()
                .map(|(&group, own)| (group_id(group), own.0))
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
                        key: (object.object_id(), model.id),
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
        let totals = models.renderer.groups.update(gpu, pipelines, update);
        next.far_ready = totals.ready;
        next.far_waiting = totals.waiting;
        next.far_failed = totals.failed;
        next.far_bytes = totals.bytes;
    }

    let (loader, wants) = (&models.shared.loader, &mut models.renderer.wants);
    next.streaming = loader.update(device.wgpu_device(), wants, &scene.settings.streaming);
    next.voxel_bytes = loader.voxel_bytes();
    next.shadow_cache_bytes = models.renderer.shadow_bytes();
    next.hidden_bytes = models.renderer.hidden_bytes();
    next.list_bytes = models.renderer.list_bytes();
    models.kept.update(&scene);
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
        Option<&'static CameraQuality>,
    ),
);

/// Builds the view used to choose detail. Pass the viewport origin and size in pixels
/// and the frame number used for sampling.
fn describe(
    view: &ExtractedView,
    viewport: UVec4,
    jitter: Option<&TemporalJitter>,
    shadow: bool,
    sampling: LodSampling,
    frame: u32,
) -> FrameView {
    let mut clip_from_view = view.clip_from_view;
    if let Some(jitter) = jitter {
        jitter.jitter_projection(&mut clip_from_view, viewport.zw().as_vec2());
    }
    let world_from_view = view.world_from_view.to_matrix().as_dmat4();
    let view_from_world = world_from_view.inverse();
    let steady = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * view_from_world.as_mat4());
    FrameView {
        id: view_id(&view.retained_view_entity),
        camera: draw::Camera {
            view_from_world,
            clip_from_view,
            clip_from_world: steady,
            viewport,
            shadow,
        },
        detail: 1.,
        pattern: match sampling.resolve(jitter.is_some()) {
            _ if shadow => Pattern::Object,
            LodSampling::Temporal => Pattern::Frame(frame),
            LodSampling::Screen => Pattern::Frame(0),
            LodSampling::Instance | LodSampling::Auto => Pattern::Object,
        },
    }
}

/// Where a camera and its shadow maps are drawn.
struct Screen<'a> {
    /// G-buffer images in the order of [`TARGETS`].
    colors: [&'a ColorAttachment; 4],
    depth: &'a ViewDepthStencilTexture,
    /// The copy of the depth that later passes read.
    snapshot: &'a w::Texture,
    size: w::Extent3d,
    viewport: UVec4,
    lights: &'a [(&'a ShadowView, &'a ExtractedView, &'a ViewUniformOffset)],
}

impl Canvas for Screen<'_> {
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, view: usize) -> w::RenderPass<'e> {
        if let Some(light) = view.checked_sub(1) {
            let (shadow, view, _) = self.lights[light];
            let depth = shadow.depth_attachment.get_attachment(w::StoreOp::Store);
            let pass = w::RenderPassDescriptor {
                label: Some("LODlets model shadows"),
                depth_stencil_attachment: Some(depth),
                ..default()
            };
            return draw::begin(encoder, &pass, view.viewport);
        }
        let depth = self.depth.get_attachment(w::StoreOp::Store);
        let pass = w::RenderPassDescriptor {
            label: Some("LODlets models"),
            color_attachments: &self.colors.map(|c| Some(c.get_attachment())),
            depth_stencil_attachment: Some(depth),
            ..default()
        };
        draw::begin(encoder, &pass, self.viewport)
    }

    fn copy_depth(&self, encoder: &mut w::CommandEncoder) {
        encoder.copy_texture_to_texture(
            self.depth.texture().as_image_copy(),
            self.snapshot.as_image_copy(),
            self.size,
        );
    }
}

fn draw_models(
    camera: ViewQuery<CameraData>,
    shadows: Query<(&ShadowView, &ExtractedView, &ViewUniformOffset), Without<Camera3d>>,
    (scene, number): (Res<Scene>, Res<FrameCount>),
    (mut models, mut stats): (ResMut<Models>, ResMut<LodModelStats>),
    (views, last_views): (Res<ViewUniforms>, Res<PreviousViewUniforms>),
    (bevy_views, groups): (Res<PrepassViewBindGroup>, Res<MaterialBindGroupAllocators>),
    (device, queue, mut ctx): (Res<RenderDevice>, Res<RenderQueue>, RenderContext),
) {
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
    let Some(pipelines) = shared.loader.pipelines() else {
        return;
    };

    // Leave gaps for sets of materials that aren't ready.
    let looks = |set: usize| {
        let (model, own) = models.ready(&scene, set)?;
        // Debug colours need the built-in shader.
        let (materials, version) = if paint || matte {
            (vec![], 0)
        } else {
            (own.materials(&groups)?, own.version)
        };
        Some(Look {
            model: model.clone(),
            materials,
            version,
        })
    };
    let numbers = scene.sets.iter().enumerate();
    let numbers = numbers.filter_map(|(set, own)| Some((set, *models.kept.looks.get(own)?)));
    let numbers: Vec<_> = numbers.collect();
    let count = numbers.iter().map(|(_, number)| number + 1).max();
    let mut all_looks: Vec<_> = (0..count.unwrap_or(0)).map(|_| None).collect();
    for (set, number) in numbers {
        all_looks[number] = looks(set);
    }
    if all_looks.iter().all(Option::is_none) {
        return;
    }

    // The camera comes first, then every shadow map.
    let lights = lights.into_iter().flat_map(|l| &l.lights);
    let lights: Vec<_> = lights.filter_map(|&l| shadows.get(l).ok()).collect();
    let quality = quality.map_or(scene.quality.view, |quality| quality.0);
    let quality = quality.checked();
    let viewport = view.main_pass_viewport(resolution);
    let describe = |view: &ExtractedView, viewport, jitter, shadow| {
        let sampling = scene.drawing.sampling;
        describe(view, viewport, jitter, shadow, sampling, number.0)
    };
    let mut all = vec![describe(view, viewport, jitter, false)];
    let shadow_maps = lights.iter();
    all.extend(shadow_maps.map(|(_, v, _)| describe(v, v.viewport, None, true)));

    let device = device.wgpu_device();
    let id = all[0].id;
    let settings = FrameSettings {
        quality,
        sharpness: bias.map_or(0., |bias| bias.0),
        skip_hidden: skip,
        paint,
        store_shadows: scene.drawing.shadow_cache != ShadowCache::Off,
        crowds: true,
        list_bytes: scene.settings.list_bytes,
    };
    let targets = Targets {
        view: now,
        previous: before,
        depth: textures_depth,
    };
    let frame = models.renderer.prepare(
        (device, &queue),
        pipelines,
        &all,
        &settings,
        (all_looks, &models.kept.scene),
        targets,
    );
    let mut frame = match frame {
        Ok(frame) => frame,
        Err(error) => {
            if models.too_large.insert(id) {
                tracing::error!("LODlets models can't be drawn: {error:#}");
            }
            return;
        }
    };
    models.too_large.remove(&id);
    let counts = frame.counts();
    stats.draws += counts.draws;
    stats.material_draws += counts.material_draws;
    stats.far_draws += counts.far_draws;
    stats.rounds += counts.rounds;

    let screen = Screen {
        colors: [normal, motion, deferred, route],
        depth,
        snapshot: &snapshot.texture.texture,
        size: textures.size,
        viewport,
        lights: &lights,
    };
    let light_offsets: Vec<_> = lights.iter().map(|(_, _, offset)| offset.offset).collect();
    let bindings = Bindings {
        offsets: [offset.offset, last_offset.offset],
        lights: &light_offsets,
        materials: Some([bevy_camera, bevy_light]),
    };
    let clip = scene.drawing.opaque_depth_clipping;
    let encoder = ctx.command_encoder();
    let renderer = &mut models.renderer;
    renderer.record(
        (device, pipelines),
        encoder,
        &mut frame,
        (bindings, clip),
        &screen,
    );

    // Merge cached model depths into Bevy's shadow maps.
    for (light, layer) in frame.layers() {
        let shadow = lights[light].0;
        let depth = shadow.depth_attachment.get_attachment(w::StoreOp::Store);
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("LODlets add model shadows"),
            depth_stencil_attachment: Some(depth),
            ..default()
        });
        let [x, y, width, height] = layer.scissor;
        pass.set_scissor_rect(x, y, width, height);
        let composite = &shared.composite;
        composite.draw(device, &mut pass, &layer.depth, layer.size);
        stats.cached_shadow_views += usize::from(layer.ready);
    }
    stats.shadow_cache_bytes = renderer.shadow_bytes();
}

use super::*;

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

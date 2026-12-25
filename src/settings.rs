//! Settings for how models are drawn, for all cameras.
use bevy::prelude::Resource;

/// How the random pattern that voxels and fades are drawn with changes from frame to frame.
///
/// Voxels don't draw every pixel they cover, so that light can pass between leaves. The pattern
/// decides which ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LodSampling {
    /// Use [`Self::Temporal`] for cameras with temporal anti-aliasing, which smooths the
    /// pattern out, and [`Self::Instance`] for others.
    #[default]
    Auto,
    /// A new pattern in every frame.
    Temporal,
    /// The same pattern in every frame. It moves with each object.
    Instance,
    /// The same pattern in every frame, fixed to the screen. For comparing images.
    Screen,
}

/// Whether to reuse the shadows of models across frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadowCache {
    /// Save a shadow map after two matching frames so later frames can skip redrawing it.
    /// All cameras share a limit of 64 MiB of GPU memory for stored shadows.
    ///
    /// Small camera movements can briefly leave shadows out of sync with models that fade out
    /// or switch from triangles to voxels (3D pixels). If the shadow map moves with the camera,
    /// the renderer redraws it each time it moves.
    #[default]
    Auto,
    /// Draw all shadows in every frame.
    Off,
}

/// How cameras draw [`LodModel`](crate::LodModel)s. For detail, see
/// [`LodQuality`](crate::LodQuality). For memory, see
/// [`LodModelSettings`](crate::LodModelSettings).
#[derive(Resource, Clone, Copy, Debug)]
pub struct LodDrawSettings {
    /// Applies to cameras. Shadows always use [`LodSampling::Instance`].
    pub sampling: LodSampling,
    pub shadow_cache: ShadowCache,
    /// Stop looking for voxels behind meshes that are already drawn. This never changes the
    /// image and is usually faster. Defaults to true.
    pub opaque_depth_clipping: bool,
    /// Maximum number of passes to draw voxels in the camera's view. The default is 4. Values above
    /// 8 have no further effect. The image stays the same apart from tiny rounding errors.
    ///
    /// Enable [`Self::opaque_depth_clipping`] to use multiple passes. Drawing nearby voxels first
    /// lets later passes skip voxels hidden behind them. More passes can speed up dense crowds but
    /// slow down other scenes, especially on Apple GPUs. Try 1 there.
    ///
    /// Set this to 1 to draw voxels from near to far in one pass. Set it to 0 to draw them in no
    /// particular order, including in shadow maps.
    pub voxel_passes: usize,
}

impl Default for LodDrawSettings {
    fn default() -> Self {
        Self {
            sampling: LodSampling::Auto,
            shadow_cache: ShadowCache::Auto,
            opaque_depth_clipping: true,
            voxel_passes: 4,
        }
    }
}

impl LodSampling {
    /// Replaces [`Self::Auto`]. Pass whether the camera uses temporal anti-aliasing.
    pub(crate) fn resolve(self, temporal: bool) -> Self {
        match self {
            Self::Auto if temporal => Self::Temporal,
            Self::Auto => Self::Instance,
            own => own,
        }
    }
}

#[test]
fn automatic_sampling_depends_on_the_camera() {
    use LodSampling::*;
    for (own, still, temporal) in [
        (Auto, Instance, Temporal),
        (Temporal, Temporal, Temporal),
        (Instance, Instance, Instance),
        (Screen, Screen, Screen),
    ] {
        assert_eq!(own.resolve(false), still);
        assert_eq!(own.resolve(true), temporal);
    }
}

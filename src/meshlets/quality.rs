//! Settings that trade image quality for speed.
use bevy::{
    prelude::{Component, Resource},
    render::{RenderApp, extract_component::ExtractComponent},
};

/// The least that some sizes can be, in pixels. It stands for zero, so that they can be used as
/// divisors.
const LEAST: f32 = 1e-6;

/// How much detail to draw of every [`VoxletModel`](super::VoxletModel), for all cameras.
///
/// Start with [`Self::HIGH`], [`Self::MEDIUM`] or [`Self::LOW`], and change single values if
/// needed. It works with any `.voxmodel` file and can change while the app runs. A plain
/// [`Voxlet`](crate::Voxlet) doesn't use it.
///
/// ```
/// use bevy_voxlets::{LodQuality, ViewQuality};
///
/// let quality = LodQuality {
///     view: ViewQuality { shadow_scale: 3., ..ViewQuality::MEDIUM },
///     ..LodQuality::MEDIUM
/// };
/// ```
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct LodQuality {
    /// Detail for every camera without a [`ViewQuality`] of its own. A change shows in the
    /// next frame.
    pub view: ViewQuality,
    /// Detail of the meshes for every [`VoxletFarGroup`](super::VoxletFarGroup), which all
    /// cameras share. After a change they are made again in the background. The old ones stay
    /// until then, and longer while there isn't enough memory for finer ones.
    pub far: FarQuality,
}

/// How much detail one camera and its shadows draw. Sizes are in pixels on screen.
///
/// Set it for every camera in [`LodQuality::view`], or add it to a camera that should differ,
/// such as one for a small map. Values that aren't finite count as those of [`Self::HIGH`],
/// and negative ones as zero. Zero does nothing for a model, group or tag whose own multiplier
/// is infinite.
#[derive(Component, ExtractComponent, Clone, Copy, Debug, PartialEq)]
#[extract_app(RenderApp)]
pub struct ViewQuality {
    /// How large the finest voxel of a part looks when the part is halfway through changing
    /// from meshlets to voxels. Larger values change sooner. Zero keeps the meshlets.
    ///
    /// The `switch` setting of each tag in the bake settings multiplies this.
    pub voxel_switch: f32,
    /// How large a cell of a far mesh looks when the mesh is halfway through taking over from
    /// the voxels. Larger values change sooner. Zero keeps the voxels.
    pub far_switch: f32,
    /// How far simpler triangles may be from the original surface. Larger values draw fewer
    /// triangles. Zero keeps every detail, and then nothing fades out.
    pub triangle_error: f32,
    /// The largest voxel to draw. Smaller values draw finer voxels, as far as a model has
    /// them.
    pub voxel_size: f32,
    /// How wide something drawn only as triangles looks when half of it has faded out for
    /// being too small. Zero keeps it at any distance.
    ///
    /// The `fade_out` setting of each tag in the bake settings multiplies this.
    pub fade_out: f32,
    /// Multiplies `triangle_error` and `voxel_size` for shadows, where they count in pixels of
    /// the shadow map. Larger values are faster, and 1 allows as many pixels as in the camera's
    /// view. [`VoxletSettings::shadow_lod_bias`](crate::VoxletSettings::shadow_lod_bias) comes
    /// on top of this.
    pub shadow_scale: f32,
}

/// How much detail the meshes for every [`VoxletFarGroup`](super::VoxletFarGroup) have.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarQuality {
    /// Multiplies the `pitch` of every group. Larger cells need less memory and draw faster,
    /// but look softer. It must be more than zero, or no group can have a mesh.
    ///
    /// Larger cells alone also make the meshes take over further away. Raise
    /// [`ViewQuality::far_switch`] as well to keep that distance.
    pub pitch_scale: f32,
}

impl LodQuality {
    /// The most detail of the three. This is the default.
    pub const HIGH: Self = Self {
        view: ViewQuality::HIGH,
        far: FarQuality { pitch_scale: 1. },
    };
    /// Between the other two.
    pub const MEDIUM: Self = Self {
        view: ViewQuality::MEDIUM,
        far: FarQuality { pitch_scale: 1.5 },
    };
    /// The fastest of the three.
    pub const LOW: Self = Self {
        view: ViewQuality::LOW,
        far: FarQuality { pitch_scale: 2. },
    };
}

impl Default for LodQuality {
    fn default() -> Self {
        Self::HIGH
    }
}

impl ViewQuality {
    /// The most detail of the three. This is the default.
    pub const HIGH: Self = Self {
        voxel_switch: 1.,
        far_switch: 1.75,
        triangle_error: 1.,
        voxel_size: 1.5,
        fade_out: 1.,
        shadow_scale: 1.,
    };
    /// Between the other two.
    pub const MEDIUM: Self = Self {
        voxel_switch: 1.5,
        far_switch: 3.5,
        triangle_error: 1.25,
        voxel_size: 2.,
        fade_out: 1.5,
        shadow_scale: 2.,
    };
    /// The fastest of the three.
    pub const LOW: Self = Self {
        voxel_switch: 2.,
        far_switch: 5.,
        triangle_error: 1.5,
        voxel_size: 3.,
        fade_out: 3.,
        shadow_scale: 3.,
    };

    /// Replaces values that can't be used.
    pub(super) fn checked(self) -> Self {
        let high = Self::HIGH;
        let check = |own: f32, high: f32, least| {
            if own.is_finite() {
                own.max(least)
            } else {
                high
            }
        };
        Self {
            voxel_switch: check(self.voxel_switch, high.voxel_switch, LEAST),
            far_switch: check(self.far_switch, high.far_switch, LEAST),
            triangle_error: check(self.triangle_error, high.triangle_error, 0.),
            voxel_size: check(self.voxel_size, high.voxel_size, 0.),
            fade_out: check(self.fade_out, high.fade_out, LEAST),
            shadow_scale: check(self.shadow_scale, high.shadow_scale, LEAST),
        }
    }
}

impl Default for ViewQuality {
    fn default() -> Self {
        Self::HIGH
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_that_cant_be_used_are_replaced() {
        let odd = ViewQuality {
            voxel_switch: 0.,
            far_switch: f32::NAN,
            triangle_error: -3.,
            voxel_size: f32::INFINITY,
            fade_out: -1.,
            shadow_scale: 0.,
        };
        let expected = ViewQuality {
            voxel_switch: 1e-6,
            far_switch: 1.75,
            triangle_error: 0.,
            voxel_size: 1.5,
            fade_out: 1e-6,
            shadow_scale: 1e-6,
        };
        assert_eq!(odd.checked(), expected);
        assert_eq!(ViewQuality::LOW.checked(), ViewQuality::LOW);
    }
}

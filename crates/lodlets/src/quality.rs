//! Choose how much detail to draw in combined models and their shadows.

/// Smallest positive value used to avoid division by zero.
const LEAST: f32 = 1e-6;
/// Caps the ratio of shadow to camera settings to limit overflow in scale calculations.
#[cfg(feature = "gpu")]
const MOST: f32 = 1e20;

/// Quality of everything that is drawn.
///
/// Start with [`Self::HIGH`], [`Self::MEDIUM`] or [`Self::LOW`] and adjust individual
/// settings at runtime. The same model files work at every quality.
///
/// ```
/// use lodlets::{Quality, ViewQuality};
///
/// let quality = Quality {
///     view: ViewQuality { voxel_size: 2., ..ViewQuality::MEDIUM },
///     ..Quality::MEDIUM
/// };
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    /// Detail for cameras without a quality of their own.
    pub view: ViewQuality,
    /// All cameras share the far mesh of each group. Changing this setting rebuilds those
    /// meshes in the background. Old meshes stay visible until replacements are ready,
    /// which can take longer if memory runs low.
    pub far: FarQuality,
}

/// Detail for one camera and its shadows. Sizes are in screen pixels.
///
/// Nonfinite values use the corresponding [`Self::HIGH`] setting. Negative finite values
/// act like zero. Zero can't cancel an infinite multiplier on a model, group or tag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewQuality {
    /// Width in screen pixels of the finest voxel when voxels draw half of a part and triangles
    /// draw the rest. Raise this value to switch to voxels closer to the camera. Set it to zero to
    /// keep triangles on parts that have both.
    ///
    /// Each tag's `switch` multiplies this width. Shadows follow the camera unless
    /// [`Self::shadow_switch`] lets them switch earlier.
    pub voxel_switch: f32,
    /// Cell width in pixels halfway through the switch from voxels to a far mesh.
    /// Raise this to switch sooner. Zero keeps the voxels.
    pub far_switch: f32,
    /// Allowed distance in pixels between simplified triangles and the original surface.
    /// Raise this to draw fewer triangles. Zero keeps full detail and disables size-based fading.
    pub triangle_error: f32,
    /// Target maximum voxel width in pixels. Lower values favour finer voxels, down
    /// to the smallest size baked into the model.
    pub voxel_size: f32,
    /// Width in pixels at which a triangle-only placement is halfway faded out.
    /// Zero keeps it at any distance.
    ///
    /// Each tag's `fade_out` multiplies this width.
    pub fade_out: f32,
    /// How far simplified triangles may differ from the original surface, in shadow map pixels.
    /// Raising this can make leaves and twigs stop casting shadows. If [`Self::triangle_error`] is
    /// zero, shadows keep full triangle detail regardless of this setting.
    pub shadow_triangle_error: f32,
    /// Target maximum voxel width in shadow map pixels. Larger voxels draw faster but can make
    /// shadows look blocky. If [`Self::voxel_size`] is zero, shadows use the finest available
    /// voxels regardless of this setting.
    pub shadow_voxel_size: f32,
    /// Maximum width of the finest voxels, in shadow map pixels, for switching shadows to voxels
    /// while the camera still shows triangles. Raise this to draw shadows faster at the risk of
    /// blocky shadows nearby. Set it to zero to switch with the camera.
    ///
    /// Only still objects under parallel light rays, such as sunlight, can switch early. Distant
    /// objects drawn together can switch as soon as the smallest qualifies. Larger objects in the
    /// group may then use voxels up to [`Self::shadow_voxel_size`] pixels wide.
    pub shadow_switch: f32,
}

/// Detail of the far meshes that groups of models share.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarQuality {
    /// Multiplies each group's cell width (`pitch`). Use a positive, finite value to
    /// enable far meshes. Larger cells save memory and draw faster but look softer.
    ///
    /// Larger cells move the switch farther away. Increase [`ViewQuality::far_switch`]
    /// by the same factor to keep the switch distance.
    pub pitch_scale: f32,
}

impl Quality {
    /// Default preset with the most detail and the original far mesh cell width.
    pub const HIGH: Self = Self {
        view: ViewQuality::HIGH,
        far: FarQuality { pitch_scale: 1. },
    };
    /// Switches sooner and makes far mesh cells 1.5 times as wide.
    pub const MEDIUM: Self = Self {
        view: ViewQuality::MEDIUM,
        far: FarQuality { pitch_scale: 1.5 },
    };
    /// Switches earliest and doubles the far mesh cell width.
    pub const LOW: Self = Self {
        view: ViewQuality::LOW,
        far: FarQuality { pitch_scale: 2. },
    };
}

impl Default for Quality {
    fn default() -> Self {
        Self::HIGH
    }
}

impl ViewQuality {
    /// Default view with the finest detail of the three presets.
    pub const HIGH: Self = Self {
        voxel_switch: 1.,
        far_switch: 1.75,
        triangle_error: 1.,
        voxel_size: 1.5,
        fade_out: 1.,
        shadow_triangle_error: 1.,
        shadow_voxel_size: 1.5,
        shadow_switch: 1.,
    };
    /// Switches to voxels closer to the camera than [`Self::HIGH`], draws fewer triangles and uses
    /// coarser voxels for shadows. Small objects fade out sooner.
    pub const MEDIUM: Self = Self {
        voxel_switch: 2.,
        far_switch: 3.5,
        triangle_error: 2.,
        voxel_size: 1.5,
        fade_out: 3.,
        shadow_triangle_error: 1.,
        shadow_voxel_size: 3.,
        shadow_switch: 2.,
    };
    /// Favours speed over detail. Compared with [`Self::MEDIUM`], larger voxels can make objects
    /// and shadows look blockier, and fewer triangles can make outlines less smooth.
    pub const LOW: Self = Self {
        voxel_switch: 2.,
        far_switch: 5.,
        triangle_error: 4.,
        voxel_size: 3.,
        fade_out: 5.,
        shadow_triangle_error: 1.,
        shadow_voxel_size: 6.,
        shadow_switch: 4.,
    };

    /// Whether parts available as both triangles and voxels can switch automatically.
    #[cfg(feature = "gpu")]
    pub(crate) fn switches(&self) -> bool {
        self.voxel_switch > LEAST
    }

    /// Raises values that are too small and replaces nonfinite values with defaults.
    pub fn checked(self) -> Self {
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
            shadow_triangle_error: check(
                self.shadow_triangle_error,
                high.shadow_triangle_error,
                LEAST,
            ),
            shadow_voxel_size: check(self.shadow_voxel_size, high.shadow_voxel_size, LEAST),
            shadow_switch: check(self.shadow_switch, high.shadow_switch, 0.),
        }
    }

    /// Multipliers that convert camera limits to shadow map limits, in order of triangle error and
    /// voxel width.
    #[cfg(feature = "gpu")]
    pub(crate) fn shadow_scales(&self) -> [f32; 2] {
        let times = |shadow: f32, own: f32| (shadow / own.max(LEAST)).min(MOST);
        [
            times(self.shadow_triangle_error, self.triangle_error),
            times(self.shadow_voxel_size, self.voxel_size),
        ]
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
            shadow_triangle_error: 0.,
            shadow_voxel_size: f32::NAN,
            shadow_switch: -1.,
        };
        let expected = ViewQuality {
            voxel_switch: 1e-6,
            far_switch: 1.75,
            triangle_error: 0.,
            voxel_size: 1.5,
            fade_out: 1e-6,
            shadow_triangle_error: 1e-6,
            shadow_voxel_size: 1.5,
            shadow_switch: 0.,
        };
        assert_eq!(odd.checked(), expected);
        assert_eq!(ViewQuality::LOW.checked(), ViewQuality::LOW);
    }
}

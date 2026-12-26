//! Choose how much detail to draw in combined models and their shadows.

/// Use a tiny positive value for settings that would otherwise divide by zero.
const LEAST: f32 = 1e-6;
/// Largest ratio between two settings. Keeps products and inverses finite.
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
    /// Width in pixels of the finest voxel halfway through the switch from meshlets
    /// to voxels. Raise this to switch sooner. Zero keeps meshlets on parts with both.
    ///
    /// Each tag's `switch` multiplies this width.
    ///
    /// Shadows switch when the camera does, or sooner if [`Self::shadow_switch`] allows.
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
    /// Like [`Self::triangle_error`], but for shadows and in shadow map pixels. High values can
    /// remove the shadows of leaves and twigs. Has no effect if `triangle_error` is zero, which
    /// keeps full detail in shadows too.
    pub shadow_triangle_error: f32,
    /// Like [`Self::voxel_size`], but for shadows and in shadow map pixels. Larger voxels are much
    /// faster to draw but make shadows look blocky. Has no effect if `voxel_size` is zero, which
    /// keeps the finest voxels in shadows too.
    pub shadow_voxel_size: f32,
    /// Width in shadow map pixels of the widest voxels that can cast an object's shadow while
    /// the camera still sees its triangles. Voxels are faster to draw into shadow maps, but wide
    /// ones make nearby shadows look blocky. Zero makes shadows switch with the camera.
    ///
    /// Distant objects drawn together switch together, once the smallest is small enough. The
    /// larger ones may then use voxels up to [`Self::shadow_voxel_size`] wide.
    ///
    /// Only applies to still objects, lit by lights with parallel rays such as sunlight.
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
    /// Much faster than [`Self::HIGH`] with changes that are hard to see. Switches to voxels sooner,
    /// simplifies triangles and shadows, and removes small objects in the distance.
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
    /// Favours speed. Adds larger voxels, and simplifies triangles and shadows until it shows.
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

    /// How many times the camera's triangle error and voxel size to allow in shadow maps.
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

//! Quality settings for all cameras and for single ones.
use bevy::{
    prelude::{Component, Deref, DerefMut, Resource},
    render::{RenderApp, extract_component::ExtractComponent},
};
use lodlets::{Quality, ViewQuality};

/// Default quality for all cameras drawing [`VoxletModel`](super::VoxletModel) assets.
///
/// Start with [`Self::HIGH`], [`Self::MEDIUM`] or [`Self::LOW`] and adjust individual
/// settings at runtime. See [`Quality`] for what they do. The same `.voxmodel` files work at
/// every quality. Plain [`Voxlet`](crate::Voxlet) entities ignore these settings.
///
/// Changes to `view` apply in the next frame, except to cameras with a [`CameraQuality`].
///
/// ```
/// use bevy_voxlets::LodQuality;
///
/// let mut quality = LodQuality::MEDIUM;
/// quality.view.shadow_scale = 3.;
/// ```
#[derive(Resource, Deref, DerefMut, Clone, Copy, Debug, Default, PartialEq)]
pub struct LodQuality(pub Quality);

impl LodQuality {
    /// Default preset with the most detail.
    pub const HIGH: Self = Self(Quality::HIGH);
    pub const MEDIUM: Self = Self(Quality::MEDIUM);
    /// Favours speed.
    pub const LOW: Self = Self(Quality::LOW);
}

/// Add this to a camera to replace [`LodQuality`]'s `view` for that camera and its shadows,
/// for example on a minimap.
///
/// [`VoxletSettings::shadow_lod_bias`](crate::VoxletSettings::shadow_lod_bias) also applies to
/// shadows.
#[derive(Component, ExtractComponent, Deref, DerefMut, Clone, Copy, Debug, PartialEq)]
#[extract_app(RenderApp)]
pub struct CameraQuality(pub ViewQuality);

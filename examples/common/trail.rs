//! Identical camera, trail and lighting for comparing the ridge scenes.
use super::terrain;
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    camera::{Hdr, RenderTarget},
    core_pipeline::{
        prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
        tonemapping::{DebandDither, Tonemapping},
    },
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    prelude::*,
};

pub fn view(u: f32) -> Transform {
    let s = -2. + 29. * u;
    let x = terrain::trail(s);
    let eye = Vec3::new(x, terrain::height(x, s) + 1.72, -s);
    let target_x = terrain::trail(s + 10.);
    let pitch = 0.40 - 0.42 * u;
    Transform::from_translation(eye)
        .looking_at(eye + Vec3::new(target_x - x, 10. * pitch, -10.), Vec3::Y)
}

/// Adds the lights and a camera that draws into an image of this size in pixels.
pub fn camera(w: &mut World, size: UVec2) -> (Entity, Handle<Image>) {
    w.insert_resource(ClearColor(Color::srgb(0.66, 0.806, 0.92)));
    w.insert_resource(GlobalAmbientLight {
        brightness: 1460.,
        color: Color::srgb(0.83, 0.9, 1.),
        ..default()
    });
    w.insert_resource(DirectionalLightShadowMap { size: 1024 });
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let picture = Image::new_target_texture(size.x, size.y, format, None);
    let picture = w.resource_mut::<Assets<Image>>().add(picture);
    let camera = w
        .spawn((
            Camera3d::default(),
            Hdr,
            Msaa::Off,
            Tonemapping::None,
            DebandDither::Disabled,
            bevy::camera::Exposure { ev100: 13. },
            DepthPrepass,
            NormalPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            TemporalAntiAliasing::default(),
            Projection::Perspective(PerspectiveProjection {
                fov: 60f32.to_radians(),
                near: 0.08,
                far: 240.,
                ..default()
            }),
            DistanceFog {
                color: Color::srgba(0.68, 0.792, 0.858, 0.79),
                falloff: FogFalloff::ExponentialSquared { density: 0.0044 },
                ..default()
            },
            view(0.),
        ))
        .insert((
            RenderTarget::Image(picture.clone().into()),
            // Finish before the camera of the window shows the picture.
            Camera {
                order: -1,
                ..default()
            },
        ))
        .id();
    w.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 38000.,
            color: Color::srgb(1., 0.946, 0.85),
            ..default()
        },
        Transform::from_xyz(0.63, 0.78, 0.41).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            minimum_distance: 0.08,
            first_cascade_far_bound: 43.,
            maximum_distance: 144.,
            ..default()
        }
        .build(),
    ));
    (camera, picture)
}

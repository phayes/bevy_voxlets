//! An opaque rock and a masked sprig, generated in memory. No downloads required.
#[path = "common/objects.rs"]
mod objects;

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    camera::Hdr,
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
};
use bevy_voxlets::{VoxletHandoff, VoxletHandoffMode, VoxletsPlugin};
use objects::Object;

fn main() {
    App::new()
        .insert_resource(DefaultOpaqueRendererMethod::deferred())
        .insert_resource(ClearColor(Color::srgb(0.76, 0.84, 0.91)))
        .add_plugins((DefaultPlugins, VoxletsPlugin))
        .add_systems(Startup, setup)
        .add_systems(Update, controls)
        .run();
}

fn setup(world: &mut World) {
    let camera = world
        .spawn((
            Camera3d::default(),
            Hdr,
            Msaa::Off,
            DepthPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            NormalPrepass,
            TemporalAntiAliasing::default(),
            Transform::from_xyz(0., 0.75, 3.).looking_at(Vec3::ZERO, Vec3::Y),
        ))
        .id();
    world.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-1., 1.5, 1.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let ground = world
        .resource_mut::<Assets<Mesh>>()
        .add(Plane3d::default().mesh().size(40., 40.));
    let sand = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(Color::srgb(0.74, 0.72, 0.63));
    world.spawn((
        Mesh3d(ground),
        MeshMaterial3d(sand),
        Transform::from_xyz(0., -0.5, 0.),
    ));
    for (object, x, y) in [(Object::Rock, -0.54, -0.24), (Object::Leaves, 0.54, 0.)] {
        let (_, far) =
            objects::spawn(world, object, camera, Transform::from_xyz(x, y, 0.)).unwrap();
        // Exaggerate the transition so both representations are easy to inspect.
        let mut handoff = world.get_mut::<VoxletHandoff>(far).unwrap();
        handoff.switch_pixels = 5.;
        handoff.fade_pixels = 3.;
    }
    world.spawn((
        Text::new("W / S   Zoom     1   Mesh     2   Voxlets     3   Automatic"),
        Node {
            position_type: PositionType::Absolute,
            left: px(20),
            top: px(16),
            ..default()
        },
        TextColor(Color::BLACK),
    ));
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
    mut pairs: Query<&mut VoxletHandoff>,
) {
    use KeyCode::*;
    let zoom = f32::from(keys.pressed(KeyS)) - f32::from(keys.pressed(KeyW));
    if zoom != 0. {
        let distance =
            (camera.translation.length() * (zoom * time.delta_secs()).exp()).clamp(1.5, 36.);
        camera.translation = camera.translation.normalize() * distance;
    }
    for (key, mode) in [
        (Digit1, VoxletHandoffMode::Mesh),
        (Digit2, VoxletHandoffMode::Voxels),
        (Digit3, VoxletHandoffMode::Auto),
    ] {
        if keys.just_pressed(key) {
            for mut pair in &mut pairs {
                pair.mode = mode;
            }
        }
    }
}

#[test]
fn opaque_and_masked_sources_share_the_same_handoff() {
    use bevy_voxlets::{Fit, Voxlet, VoxletAsset, VoxletFadeMaterial};
    let mut world = World::new();
    world.init_resource::<Assets<Mesh>>();
    world.init_resource::<Assets<Image>>();
    world.init_resource::<Assets<VoxletAsset>>();
    world.init_resource::<Assets<VoxletFadeMaterial>>();
    let camera = world.spawn_empty().id();
    for (source, alpha, fit) in [
        (Object::Rock, AlphaMode::Opaque, Fit::Scalar),
        (Object::Leaves, AlphaMode::Mask(0.75), Fit::Directional),
    ] {
        let (parent, far) =
            objects::spawn(&mut world, source, camera, Transform::IDENTITY).unwrap();
        let handoff = world.get::<VoxletHandoff>(far).unwrap();
        assert_eq!(handoff.camera, camera);
        assert_eq!(handoff.fade_pixels, 0.5);
        for child in [handoff.near, far] {
            assert_eq!(world.get::<ChildOf>(child).unwrap().parent(), parent);
        }
        let handle = &world
            .get::<MeshMaterial3d<VoxletFadeMaterial>>(handoff.near)
            .unwrap()
            .0;
        let material = world
            .resource::<Assets<VoxletFadeMaterial>>()
            .get(handle)
            .unwrap();
        assert_eq!(material.base.alpha_mode, alpha);
        let voxlet = world.get::<Voxlet>(far).unwrap();
        let asset = world
            .resource::<Assets<VoxletAsset>>()
            .get(&voxlet.asset)
            .unwrap();
        assert_eq!(asset.data().levels().len(), 2);
        for level in asset.data().levels() {
            assert_eq!(level.fit(), fit);
            assert!(level.occupied() > 0);
        }
    }
}

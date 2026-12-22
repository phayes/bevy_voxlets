//! An opaque rock and a masked sprig, generated in memory. No downloads required.
#[path = "common/measure.rs"]
pub mod measure;
#[path = "common/objects.rs"]
mod objects;

use anyhow::Result;
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::PluginsState,
    camera::{Hdr, RenderTarget},
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{RenderPlugin, pipelined_rendering::PipelinedRenderingPlugin, renderer::RenderDevice},
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_voxlets::{VoxletHandoff, VoxletHandoffMode, VoxletsPlugin};
use clap::Parser;
use objects::Object;
use std::path::{Path, PathBuf};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

#[derive(Parser)]
struct Args {
    /// Save four PNG images to this directory and exit without opening a window.
    #[arg(long)]
    capture: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut app = App::new();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .insert_resource(ClearColor(Color::srgb(0.76, 0.84, 0.91)))
        .add_systems(Startup, setup);
    if let Some(dir) = args.capture {
        return capture(app, &dir);
    }
    app.add_plugins((DefaultPlugins, VoxletsPlugin))
        .add_systems(Update, controls)
        .run();
    Ok(())
}

/// Save two close-ups to compare the original models (meshes) with their voxel
/// versions (voxlets). Two more views show how the demo switches between them
/// automatically as the camera moves farther away.
fn capture(mut app: App, dir: &Path) -> Result<()> {
    let plugins = DefaultPlugins
        .set(RenderPlugin {
            synchronous_pipeline_compilation: true,
            ..default()
        })
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .disable::<WinitPlugin>()
        .disable::<PipelinedRenderingPlugin>();
    app.add_plugins((plugins, VoxletsPlugin));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    app.update();

    // Render each view to an image in memory so it can be saved without a window.
    let world = app.world_mut();
    let target =
        Image::new_target_texture(WIDTH, HEIGHT, wgpu::TextureFormat::Rgba8UnormSrgb, None);
    let target = world.resource_mut::<Assets<Image>>().add(target);
    let camera = world
        .query_filtered::<Entity, With<Camera3d>>()
        .single(world)?;
    world
        .entity_mut(camera)
        .insert(RenderTarget::Image(target.into()));

    std::fs::create_dir_all(dir)?;
    let device = app.world().resource::<RenderDevice>().clone();
    let timer = measure::Timer::install(&mut app, device.wgpu_device(), false)?;
    for (name, mode, distance) in [
        ("mesh", VoxletHandoffMode::Mesh, 3.),
        ("voxlets", VoxletHandoffMode::Voxels, 3.),
        ("fading", VoxletHandoffMode::Auto, 8.),
        ("far", VoxletHandoffMode::Auto, 20.),
    ] {
        let world = app.world_mut();
        for mut pair in world.query::<&mut VoxletHandoff>().iter_mut(world) {
            pair.mode = mode;
        }
        let mut pose = world.get_mut::<Transform>(camera).unwrap();
        pose.translation = pose.translation.normalize() * distance;

        // Render several frames before saving so the camera can combine them
        // to smooth jagged edges.
        world
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());
        for _ in 0..32 {
            app.update();
        }
        timer.capture(
            &mut app,
            device.wgpu_device(),
            &dir.join(format!("{name}.png")),
        )?;
    }
    Ok(())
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

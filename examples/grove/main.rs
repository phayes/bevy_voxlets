//! Interactive foliage viewer and a repeatable 1080p headless stand benchmark.
#[path = "../common/measure.rs"]
pub mod measure;
#[path = "../common/sway.rs"]
mod sway;
use anyhow::{Result, ensure};
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::PluginsState,
    camera::{Hdr, RenderTarget},
    core_pipeline::{
        prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
        tonemapping::Tonemapping,
    },
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderDevice, RenderQueue},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_voxlets::*;
use clap::Parser;
use std::path::PathBuf;
use sway::Sway;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
#[derive(Parser)]
struct Args {
    /// One or more baked .voxlets files.
    #[arg(required = true)]
    files: Vec<PathBuf>,
    /// Timed frame pairs after warmup. Runs headless.
    #[arg(long, default_value_t = 0)]
    pairs: usize,
    /// Read back a still to this PNG path after warmup.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Maximum projected crown extent in pixels at the initial pose.
    #[arg(long, default_value_t = 108.)]
    pixels: f32,
    #[arg(long, default_value_t = 64)]
    count: usize,
    /// Shrink centre spacing to stress interleaved instances.
    #[arg(long, default_value_t = 1.)]
    spacing: f32,
    /// Exclude voxlets from the light passes, retaining the same Bevy setup.
    #[arg(long)]
    no_shadows: bool,
    #[arg(long, default_value_t = 1.5)]
    cell_pixels: f32,
}
#[derive(Component)]
struct Tree(usize);
fn pose(i: usize, t: f32) -> f32 {
    0.022 * (1.7 * t + i as f32 * 0.72).sin()
}
fn update(
    time: Res<Time>,
    mut trees: Query<(&Tree, &mut Sway)>,
    mut cameras: Query<&mut Transform, With<Camera3d>>,
) {
    let t = time.elapsed_secs();
    for (tree, mut sway) in &mut trees {
        sway.0 = pose(tree.0, t);
    }
    for mut camera in &mut cameras {
        camera.translation.x = 1.4 * (t * 0.23).sin();
        camera.translation.z = 4. * (t * 0.29).sin();
    }
}
fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        (1..=4096).contains(&a.count)
            && a.pixels.is_finite()
            && a.pixels > 0.
            && a.spacing.is_finite()
            && a.spacing > 0.
    );
    let headless = a.pairs > 0 || a.capture.is_some();
    let mut app = App::new();
    let mut plugins = DefaultPlugins.set(RenderPlugin {
        synchronous_pipeline_compilation: headless,
        ..default()
    });
    if headless {
        plugins = plugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>();
    } else {
        plugins = plugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Voxlets · independent crowns".into(),
                resolution: bevy::window::WindowResolution::new(WIDTH, HEIGHT)
                    .with_scale_factor_override(1.),
                ..default()
            }),
            ..default()
        });
    }
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins(plugins)
        .add_plugins(VoxletsPlugin)
        .add_systems(
            PostUpdate,
            sway::apply.before(bevy::transform::TransformSystems::Propagate),
        );
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let w = app.world_mut();
    w.insert_resource(ClearColor(Color::srgb(0.77, 0.86, 0.94)));
    w.insert_resource(DirectionalLightShadowMap { size: 1024 });
    let fov = 38f32.to_radians();
    let focal = HEIGHT as f32 * 0.5 / (0.5 * fov).tan();
    let camera = w
        .spawn((
            Camera3d::default(),
            Hdr,
            Msaa::Off,
            Tonemapping::None,
            bevy::core_pipeline::tonemapping::DebandDither::Disabled,
            bevy::camera::Exposure { ev100: 13.0 },
            DepthPrepass,
            NormalPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            TemporalAntiAliasing::default(),
            Projection::Perspective(PerspectiveProjection {
                fov,
                near: 0.05,
                far: 110.,
                ..default()
            }),
            Transform::IDENTITY,
        ))
        .id();
    if headless {
        let h = w
            .resource_mut::<Assets<Image>>()
            .add(Image::new_target_texture(
                WIDTH,
                HEIGHT,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                None,
            ));
        w.entity_mut(camera).insert(RenderTarget::Image(h.into()));
    }
    w.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 42000.,
            ..default()
        },
        Transform::from_xyz(0.3, 0.7, 0.8).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            minimum_distance: 0.05,
            first_cascade_far_bound: 42.,
            maximum_distance: 88.,
            ..default()
        }
        .build(),
    ));
    let mut assets = vec![];
    for file in &a.files {
        let data = Voxels::decode(&std::fs::read(file)?)?;
        let g = data.levels()[0].grid();
        let lo = Vec3::from_array(g.lower.to_array());
        let hi = Vec3::from_array(g.upper().to_array());
        let h = w
            .resource_mut::<Assets<VoxletAsset>>()
            .add(VoxletAsset::from(data));
        assets.push((h, (lo + hi) * 0.5, (hi - lo).max_element()));
    }
    let mut trees = vec![];
    let cols = ((a.count as f32 * 2.).sqrt().ceil() as usize).min(a.count);
    let rows = a.count.div_ceil(cols);
    for i in 0..a.count {
        let (h, center, extent) = &assets[i % assets.len()];
        let z = 36. + (i * 13 % 17) as f32;
        let pitch = a.pixels * a.spacing;
        let offset = Vec2::new(
            (i % cols) as f32 - 0.5 * (cols - 1) as f32,
            0.5 * (rows - 1) as f32 - (i / cols) as f32,
        );
        let target = (offset * pitch * z / focal).extend(-z);
        let scale = a.pixels * z / (focal * extent);
        let rotation = Quat::from_rotation_y(i as f32 * 2.39);
        let mut vox = Voxlet::new(h.clone());
        vox.seed = Some(i as u32 + 101);
        vox.cast_shadows = !a.no_shadows;
        vox.pixel_error = a.cell_pixels;
        let placement = Transform {
            translation: target - rotation * (*center * scale),
            rotation,
            scale: Vec3::splat(scale),
        };
        let (joint, tip) = sway::spawn(w, placement);
        w.entity_mut(joint).insert(Tree(i));
        w.spawn((vox, ChildOf(tip)));
        trees.push(joint);
    }
    if !headless {
        app.add_systems(Update, update);
        app.run();
        return Ok(());
    }
    let device = app.world().resource::<RenderDevice>().clone();
    let queue = app.world().resource::<RenderQueue>().clone();
    let timer = measure::Timer::install(&mut app, device.wgpu_device(), a.pairs > 0)?;
    let mut results = [vec![], vec![]];
    // Reset the temporal history when switching scenes. Warm up both replays.
    let rounds = if a.pairs == 0 { 1 } else { 2 };
    for (r, samples) in results.iter_mut().enumerate().take(rounds) {
        let enabled = r + 1 == rounds;
        for &id in &trees {
            *app.world_mut().get_mut::<Visibility>(id).unwrap() = if enabled {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            };
        }
        app.world_mut()
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());
        for i in 0..(48 + a.pairs) {
            let t = i as f32 / 60.;
            for (j, &id) in trees.iter().enumerate() {
                app.world_mut().get_mut::<Sway>(id).unwrap().0 = pose(j, t);
            }
            app.world_mut()
                .get_mut::<Transform>(camera)
                .unwrap()
                .translation
                .x = 1.4 * (t * 0.23).sin();
            app.update();
            if i >= 48 {
                samples.push(timer.time(device.wgpu_device(), queue.get_timestamp_period())?);
            }
        }
        let stats = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
        println!("{stats:?}");
        ensure!(stats.instances == if enabled { a.count } else { 0 });
        if enabled {
            ensure!(stats.assets > 0 && stats.batches > 0);
        }
    }
    if a.pairs > 0 {
        measure::report(results)?;
    }
    if let Some(path) = a.capture {
        timer.capture(&mut app, device.wgpu_device(), &path)?;
    }
    Ok(())
}

//! A crowd of trees made of voxels, and a repeatable 1080p benchmark without a window.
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
use bevy_lodlets::*;
use clap::Parser;
use lodlets::voxels::{Fit, Grid, Level, Voxels};
use lodlets::{ModelFile, StoredVoxels};
use std::path::PathBuf;
use sway::Sway;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
#[derive(Clone, Copy, clap::ValueEnum)]
enum Gratings {
    Side,
    Stack,
}

// Sparse industrial grating control with holes. Place the same panels
// four deep or side by side at equal nominal projected size.
fn grating() -> Result<Voxels> {
    let grid = Grid {
        lower: [-0.5, -0.5, -0.0625].into(),
        edge: 1. / 64.,
        dims: [64, 64, 8].into(),
    };
    let cells = (0..grid.cells()).filter_map(|i| {
        let c = grid.coords(i);
        (c.z == 4 && (c.x % 8 < 2 || c.y % 8 < 2)).then_some((
            i,
            [
                0x66aa88,
                0x3c00,
                0x3c000000,
                0x3c000000,
                (4.0 / grid.edge).to_bits(),
                0,
            ],
        ))
    });
    Ok(Voxels::new(
        [2; 16],
        vec![Level::pack(grid, Fit::Scalar, cells)?],
    )?)
}

#[derive(Parser)]
struct Args {
    /// One or more .lodlets files with a single voxel part.
    #[arg(required_unless_present = "gratings", conflicts_with = "gratings")]
    files: Vec<PathBuf>,
    /// Built-in non-vegetation control. Use --spacing 1.3 with 64 panels.
    #[arg(long, value_enum)]
    gratings: Option<Gratings>,
    /// Timed frame pairs after warmup. Runs headless.
    #[arg(long, default_value_t = 0)]
    pairs: usize,
    /// Add opaque obstacles in front of the trees in both replays.
    #[arg(long)]
    occluded: bool,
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
    /// Exclude the trees from the light passes, retaining the same Bevy setup.
    #[arg(long)]
    no_shadows: bool,
    #[arg(long, default_value_t = 1.5)]
    cell_pixels: f32,
    /// Keep every crown still, as in a landscape without wind. The camera still moves.
    #[arg(long, requires = "pairs")]
    still: bool,
    /// Limit voxel drawing passes for the camera. Values above 8 have no further effect.
    /// Use 1 for a single pass from near to far or 0 for no particular order, even in shadow maps.
    #[arg(long, default_value_t = LodDrawSettings::default().voxel_passes)]
    passes: usize,
}

fn add(world: &mut World, voxels: StoredVoxels) -> Result<Handle<LodModelAsset>> {
    let file = ModelFile::from_voxels(voxels)?;
    Ok(world.resource_mut::<Assets<LodModelAsset>>().add(file))
}

fn stats(app: &App) -> LodModelStats {
    *app.sub_app(RenderApp).world().resource()
}

/// Draws until every visible model has loaded in full detail.
fn wait_for_models(app: &mut App) -> Result<()> {
    for _ in 0..600 {
        app.update();
        let stats = stats(app);
        let loads = stats.streaming;
        ensure!(stats.failed == 0 && loads.failed == 0 && loads.damaged == 0);
        if stats.waiting == 0 && stats.camera_voxels > 0 && loads.jobs + loads.coarse_parts == 0 {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    anyhow::bail!("the models didn't finish loading");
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
        (1..=250_000).contains(&a.count)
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
                title: "LODlets · independent crowns".into(),
                resolution: bevy::window::WindowResolution::new(WIDTH, HEIGHT)
                    .with_scale_factor_override(1.),
                ..default()
            }),
            ..default()
        });
    }
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins(plugins)
        .add_plugins(LodletsPlugin)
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
    w.resource_mut::<LodDrawSettings>().voxel_passes = a.passes;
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
    if a.occluded {
        let material = w
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::srgb(0.27, 0.25, 0.21),
                ..default()
            });
        // Fixed barriers at different depths. Gaps, edges and moving parallax
        // expose false positives and leave parts of the crowns in view.
        for (x, y, z, width, height) in [
            (-4.2, 0., -18., 6., 12.),
            (3.4, -1.7, -22., 9., 6.),
            (4., 3., -26., 1.5, 4.),
        ] {
            let mesh = w
                .resource_mut::<Assets<Mesh>>()
                .add(Cuboid::new(width, height, 0.5));
            w.spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material.clone()),
                Transform::from_xyz(x, y, z),
            ));
        }
    }
    let mut assets = vec![];
    if a.gratings.is_some() {
        ensure!(
            a.count.is_multiple_of(4),
            "grating count must be divisible by four"
        );
        let voxels = StoredVoxels::new(&grating()?, false);
        assets.push((add(w, voxels)?, Vec3::ZERO, 1.));
    }
    for file in &a.files {
        let model = ModelFile::read(file)?;
        let [Some(voxels)] = model.voxels() else {
            anyhow::bail!("expected one voxel part in {}", file.display());
        };
        let g = voxels.levels()[0].entry.grid;
        let lo = Vec3::from_array(g.lower.to_array());
        let hi = Vec3::from_array(g.upper().to_array());
        let extent = (hi - lo).max_element();
        let handle = w.resource_mut::<Assets<LodModelAsset>>().add(model);
        assets.push((handle, (lo + hi) * 0.5, extent));
    }
    let mut trees = vec![];
    let cols = ((a.count as f32 * 2.).sqrt().ceil() as usize).min(a.count);
    let rows = a.count.div_ceil(cols);
    for i in 0..a.count {
        let (asset, center, extent) = &assets[i % assets.len()];
        let slot = if matches!(a.gratings, Some(Gratings::Stack)) {
            i % (a.count / 4)
        } else {
            i
        };
        let z = if a.gratings.is_some() {
            36. + 5. * (i / (a.count / 4)) as f32
        } else {
            36. + (i * 13 % 17) as f32
        };
        let pitch = a.pixels * a.spacing;
        let offset = Vec2::new(
            (slot % cols) as f32 - 0.5 * (cols - 1) as f32,
            0.5 * (rows - 1) as f32 - (slot / cols) as f32,
        );
        let target = (offset * pitch * z / focal).extend(-z);
        let scale = a.pixels * z / (focal * extent);
        let rotation = if a.gratings.is_some() {
            Quat::IDENTITY
        } else {
            Quat::from_rotation_y(i as f32 * 2.39)
        };
        let placement = Transform {
            translation: target - rotation * (*center * scale),
            rotation,
            scale: Vec3::splat(scale),
        };
        let (joint, tip) = sway::spawn(w, placement);
        w.entity_mut(joint).insert(Tree(i));
        let mut model = LodModel::new(asset.clone());
        model.seed = Some(i as u32 + 101);
        model.cast_shadows = !a.no_shadows;
        model.voxel_scale = a.cell_pixels / ViewQuality::HIGH.voxel_size;
        w.spawn((model, ChildOf(tip)));
        trees.push(joint);
    }
    if !headless {
        if a.gratings.is_none() {
            app.add_systems(Update, update);
        }
        app.run();
        return Ok(());
    }
    let device = app.world().resource::<RenderDevice>().clone();
    let queue = app.world().resource::<RenderQueue>().clone();
    let timer = measure::Timer::install(&mut app, device.wgpu_device(), a.pairs > 0)?;
    let mut results = [vec![], vec![]];
    let mut cpu = [vec![], vec![]];
    let mut steps = vec![];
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
        if enabled {
            wait_for_models(&mut app)?;
        }
        for i in 0..(48 + a.pairs) {
            let t = i as f32 / 60.;
            // Writing a pose marks the crown as changed, even if it stays the same.
            if !a.still {
                for (j, &id) in trees.iter().enumerate() {
                    app.world_mut().get_mut::<Sway>(id).unwrap().0 =
                        if a.gratings.is_some() { 0. } else { pose(j, t) };
                }
            }
            app.world_mut()
                .get_mut::<Transform>(camera)
                .unwrap()
                .translation
                .x = if a.gratings.is_some() {
                0.
            } else {
                1.4 * (t * 0.23).sin()
            };
            let start = std::time::Instant::now();
            app.update();
            let elapsed = 1e3 * start.elapsed().as_secs_f64();
            let period = queue.get_timestamp_period();
            let own = timer.steps(device.wgpu_device(), period)?;
            if i >= 48 {
                cpu[r].push(elapsed);
                samples.push(timer.time(device.wgpu_device(), period)?);
                if enabled {
                    steps.push(own);
                }
                // Time only frames that draw every crown in full detail.
                let stats = stats(&app);
                let loads = stats.streaming;
                ensure!(
                    stats.waiting == 0
                        && loads.jobs == 0
                        && loads.coarse_parts == 0
                        && stats.missed == 0
                        && (stats.camera_voxels > 0) == enabled,
                    "frame {i} doesn't draw every crown in full detail: {stats:?}"
                );
            }
        }
        let stats = stats(&app);
        println!("{stats:?}");
        ensure!(stats.ready == if enabled { assets.len() } else { 0 });
    }
    if a.pairs > 0 {
        measure::report("GPU", results)?;
        measure::report_steps(&steps);
        measure::report("CPU", cpu)?;
    }
    if let Some(path) = a.capture {
        let size = UVec2::new(WIDTH, HEIGHT);
        timer.capture(&mut app, device.wgpu_device(), size, &path)?;
    }
    Ok(())
}

//! Draws a combined model from a `.voxmodel` file.
//!
//! Make one with `voxlets bake tree.glb`, then run:
//!
//! ```sh
//! cargo run --release --example model --features models -- tree.voxmodel
//! ```
#[path = "common/measure.rs"]
pub mod measure;

use anyhow::{Result, ensure};
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::PluginsState,
    camera::{Hdr, RenderTarget},
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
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
use bevy_voxlets::{
    SkipHiddenMeshlets, VoxletFarGroup, VoxletFarMember, VoxletHandoffMode, VoxletModel,
    VoxletModelAsset, VoxletModelSettings, VoxletModelStats, VoxletsPlugin, models::ModelFile,
};
use clap::Parser;
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

#[derive(Parser)]
struct Args {
    /// A `.voxmodel` file.
    model: PathBuf,
    /// Copies to place along each side of a square.
    #[arg(long, default_value_t = 1)]
    copies: u32,
    /// How far simpler triangles may be from the original, in pixels.
    #[arg(long, default_value_t = 1.)]
    pixel_error: f32,
    /// How to draw parts that have both meshlets and voxels: auto, meshlets or voxels.
    #[arg(long, default_value = "auto", value_parser = ["auto", "meshlets", "voxels"])]
    mode: String,
    /// Skip meshlets that other things hide.
    #[arg(long)]
    skip_hidden: bool,
    /// Draw the voxels of nearby copies as one mesh when they are far away. This is the width
    /// of the mesh's cells, in the model's units.
    #[arg(long)]
    far: Option<f32>,
    /// Copies along each side of the squares that share a far mesh.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..))]
    block: u32,
    /// Save images to this directory and print GPU times, without opening a window.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Distances to capture from, as multiples of the model's height.
    #[arg(long, value_delimiter = ',', default_values_t = [0.3, 1.5, 6., 24.])]
    distances: Vec<f32>,
}

/// The box around the model.
#[derive(Resource, Clone, Copy)]
struct Bounds(Vec3, Vec3);

impl Bounds {
    /// Looks at the model from this many heights away.
    fn view(self, distance: f32) -> Transform {
        let size = self.1 - self.0;
        let center = 0.5 * (self.0 + self.1);
        let away = Vec3::new(0.35, 0.12, 1.).normalize();
        let reach = distance * size.max_element() + 0.5 * size.xz().max_element();
        Transform::from_translation(center + away * reach).looking_at(center, Vec3::Y)
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let bytes = std::fs::read(&args.model)?;
    let file = ModelFile::from_bytes(&bytes)?;
    let start = Bounds(Vec3::INFINITY, Vec3::NEG_INFINITY);
    let parts = 0..file.layout().parts.len();
    let bounds = parts.fold(start, |all, part| {
        let (low, high) = file.layout().part_bounds(part);
        Bounds(all.0.min(low), all.1.max(high))
    });

    let mut app = App::new();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .insert_resource(ClearColor(Color::srgb(0.76, 0.84, 0.91)))
        .insert_resource(bounds);
    if let Some(dir) = &args.capture {
        // Make every far mesh, however many there are.
        app.insert_resource(VoxletModelSettings {
            far_bytes: u64::MAX,
            ..default()
        });
        return capture(app, file, &args, dir);
    }
    app.add_plugins((DefaultPlugins, VoxletsPlugin));
    spawn(app.world_mut(), file, &args);
    app.add_systems(Update, zoom).run();
    Ok(())
}

fn spawn(world: &mut World, file: ModelFile, args: &Args) {
    let bounds = *world.resource::<Bounds>();
    let asset = world
        .resource_mut::<Assets<VoxletModelAsset>>()
        .add(VoxletModelAsset::from(file));
    let size = bounds.1 - bounds.0;
    let step = size.xz().max_element();
    let mode = match args.mode.as_str() {
        "meshlets" => VoxletHandoffMode::Mesh,
        "voxels" => VoxletHandoffMode::Voxels,
        _ => VoxletHandoffMode::Auto,
    };
    let blocks = args.copies.div_ceil(args.block);
    let groups: Vec<_> = match args.far {
        Some(pitch) => (0..blocks * blocks)
            .map(|_| {
                let mut group = VoxletFarGroup::new(pitch);
                group.pixel_error *= args.pixel_error;
                world.spawn(group).id()
            })
            .collect(),
        None => vec![],
    };
    for i in 0..args.copies * args.copies {
        let (x, z) = (i % args.copies, i / args.copies);
        let middle = (args.copies / 2) as f32;
        let turn = Quat::from_rotation_y(2.4 * i as f32);
        let mut model = world.spawn((
            VoxletModel {
                pixel_error: args.pixel_error,
                mode,
                ..VoxletModel::new(asset.clone())
            },
            Transform::from_xyz((x as f32 - middle) * step, 0., -(z as f32) * step)
                .with_rotation(turn),
        ));
        let block = x / args.block + z / args.block * blocks;
        if let Some(&group) = groups.get(block as usize) {
            model.insert(VoxletFarMember(group));
        }
    }

    let ground = Plane3d::default().mesh().size(500. * step, 500. * step);
    let ground = world.resource_mut::<Assets<Mesh>>().add(ground);
    let soil = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(Color::srgb(0.45, 0.5, 0.33));
    world.spawn((
        Mesh3d(ground),
        MeshMaterial3d(soil),
        Transform::from_xyz(0., bounds.0.y, 0.),
    ));
    world.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-1., 1.5, 1.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let mut camera = world.spawn_empty();
    if args.skip_hidden {
        camera.insert(SkipHiddenMeshlets);
    }
    camera.insert((
        Camera3d::default(),
        Hdr,
        Msaa::Off,
        DepthPrepass,
        DeferredPrepass,
        MotionVectorPrepass,
        NormalPrepass,
        TemporalAntiAliasing::default(),
        bounds.view(1.5),
    ));
}

/// W and S move the camera closer and farther away.
fn zoom(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    bounds: Res<Bounds>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
    mut distance: Local<Option<f32>>,
) {
    let way = f32::from(keys.pressed(KeyCode::KeyS)) - f32::from(keys.pressed(KeyCode::KeyW));
    let distance = distance.get_or_insert(1.5);
    *distance = (*distance * (way * time.delta_secs()).exp()).clamp(0.01, 200.);
    **camera = bounds.view(*distance);
}

fn capture(mut app: App, file: ModelFile, args: &Args, dir: &Path) -> Result<()> {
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

    // Draw to an image instead of a window.
    spawn(app.world_mut(), file, args);
    let world = app.world_mut();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = Image::new_target_texture(WIDTH, HEIGHT, format, None);
    let target = world.resource_mut::<Assets<Image>>().add(target);
    let mut cameras = world.query_filtered::<Entity, With<Camera3d>>();
    let camera = cameras.single(world)?;
    let target = RenderTarget::Image(target.into());
    world.entity_mut(camera).insert(target);
    if let Some(&first) = args.distances.first() {
        let view = world.resource::<Bounds>().view(first);
        world.entity_mut(camera).insert(view);
    }
    std::fs::create_dir_all(dir)?;

    let device = app.world().resource::<RenderDevice>().clone();
    let device = device.wgpu_device();
    let queue = app.sub_app(RenderApp).world().resource::<RenderQueue>();
    let period = queue.get_timestamp_period();
    let timer = measure::Timer::install(&mut app, device, true)?;
    let stats = |app: &App| {
        *app.sub_app(RenderApp)
            .world()
            .resource::<VoxletModelStats>()
    };

    let start = Instant::now();
    loop {
        app.update();
        let stats = stats(&app);
        ensure!(
            stats.failed == 0 && start.elapsed() < Duration::from_secs(60),
            "the model never appeared {stats:?}"
        );
        if stats.ready > 0 {
            break;
        }
    }
    println!("Ready after {:.0} ms", 1e3 * start.elapsed().as_secs_f64());

    let bounds = *app.world().resource::<Bounds>();
    for &distance in &args.distances {
        let world = app.world_mut();
        *world.get_mut::<Transform>(camera).unwrap() = bounds.view(distance);
        world
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());
        // Far meshes are made once a camera needs them.
        let start = Instant::now();
        app.update();
        app.update();
        while stats(&app).far_waiting > 0 {
            app.update();
            // Wait for each frame, or frames would pile up faster than the GPU draws them.
            timer.time(device, period)?;
            ensure!(
                start.elapsed() < Duration::from_secs(120),
                "a far mesh never appeared {:?}",
                stats(&app)
            );
        }
        if args.far.is_some() {
            println!("Waited {:.0} ms", 1e3 * start.elapsed().as_secs_f64());
        }
        let mut times = vec![];
        for frame in 0..48 {
            app.update();
            let time = timer.time(device, period)?;
            if frame >= 16 {
                times.push(time);
            }
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{distance} heights away: {:.2} ms, {:?}",
            times[times.len() / 2],
            stats(&app)
        );
        timer.capture(&mut app, device, &dir.join(format!("{distance}.png")))?;
    }
    Ok(())
}

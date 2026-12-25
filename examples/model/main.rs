//! Draws a combined model as meshlets up close and voxels further away for parts with both.
//!
//! Run without arguments to bake a tagged bush and rock, or pass `--grow` to generate
//! a tree with a compute shader. The tree's triangles stay on the GPU throughout.
//!
//! ```sh
//! cargo run --release --example model
//! cargo run --release --example model -- --grow
//! cargo run --release --example model -- tree.lodlets
//! ```
//!
//! Make a `.lodlets` file with `lodlets bake tree.glb`.
#[path = "../common/measure.rs"]
pub mod measure;

mod grow;
mod sample;

use anyhow::{Context, Result, bail, ensure};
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
use bevy_lodlets::{
    HandoffMode, LodDrawSettings, LodFarGroup, LodFarMember, LodModel, LodModelAsset,
    LodModelSettings, LodModelStats, LodMovement, LodQuality, LodletsPlugin, ShadowCache,
    ShowRepresentations, SkipHiddenMeshlets,
    models::{Model, ModelBaker, ModelConfig, ModelFile, ModelLayout, ModelPlan},
};
use clap::Parser;
use std::{
    path::{Path, PathBuf},
    thread::JoinHandle,
    time::{Duration, Instant},
};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const QUALITY: [(&str, LodQuality); 3] = [
    ("high", LodQuality::HIGH),
    ("medium", LodQuality::MEDIUM),
    ("low", LodQuality::LOW),
];

#[derive(Parser, Resource, Clone)]
struct Args {
    /// Load a baked `.lodlets` file. The default example bakes a bush and a rock.
    model: Option<PathBuf>,
    /// Generate, bake and draw a tree while keeping its triangles on the GPU.
    #[arg(long, conflicts_with = "model")]
    grow: bool,
    /// Write bush.glb and bush.bake.yaml to this directory and exit without drawing.
    #[arg(long, value_name = "DIRECTORY", conflicts_with_all = ["model", "grow"])]
    save: Option<PathBuf>,
    /// Show meshlets in orange, voxels in blue and far meshes in pink.
    #[arg(long)]
    show: bool,
    /// Number of copies per side of the square grid. Use 4 for 16 models.
    #[arg(long, default_value_t = 1)]
    copies: u32,
    /// Choose high, medium or low detail.
    #[arg(long, default_value = "high", value_parser = QUALITY.map(|(name, _)| name))]
    quality: String,
    /// For parts with both, switch by distance (auto) or force meshlets or voxels.
    #[arg(long, default_value = "auto", value_parser = ["auto", "meshlets", "voxels"])]
    mode: String,
    /// Let the triangles sway in the wind.
    #[arg(long)]
    wind: bool,
    /// Draw all shadows again in every frame instead of storing them.
    #[arg(long)]
    fresh_shadows: bool,
    /// Skip meshlets hidden behind other surfaces.
    #[arg(long)]
    skip_hidden: bool,
    /// Combine nearby copies' voxels into a far mesh. Pass its cell width in world units.
    #[arg(long)]
    far: Option<f32>,
    /// Maximum copies per side of each square group sharing a far mesh. Must be at least 1.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..))]
    block: u32,
    /// Save PNG images in this directory and print GPU times without opening a window.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Comma-separated capture distances in multiples of the model's longest dimension.
    #[arg(long, value_delimiter = ',', default_values_t = [0.3, 1.5, 6., 24.])]
    distances: Vec<f32>,
}

impl Args {
    fn quality(&self) -> LodQuality {
        let named = QUALITY.iter().find(|(name, _)| *name == self.quality);
        named.unwrap().1
    }
}

/// Minimum and maximum corners enclosing all model parts.
#[derive(Resource, Clone, Copy)]
struct Bounds(Vec3, Vec3);

impl Bounds {
    fn new(layout: &ModelLayout) -> Self {
        let start = Bounds(Vec3::INFINITY, Vec3::NEG_INFINITY);
        (0..layout.parts.len()).fold(start, |all, part| {
            let (low, high) = layout.part_bounds(part);
            Bounds(all.0.min(low), all.1.max(high))
        })
    }

    /// Aim at the centre from `distance` times the longest dimension plus half the
    /// larger horizontal extent.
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
    if let Some(dir) = &args.save {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("bush.glb"), sample::file())?;
        std::fs::write(dir.join("bush.bake.yaml"), sample::CONFIG)?;
        println!("Saved {}", dir.join("bush.glb").display());
        return Ok(());
    }

    let mut app = App::new();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .insert_resource(ClearColor(Color::srgb(0.76, 0.84, 0.91)))
        .insert_resource(args.clone())
        .insert_resource(args.quality())
        .add_systems(Startup, start)
        .add_systems(Update, arrive.run_if(resource_exists::<Baking>));
    if args.fresh_shadows {
        app.insert_resource(LodDrawSettings {
            shadow_cache: ShadowCache::Off,
            ..default()
        });
    }
    if let Some(dir) = &args.capture {
        // Remove the far mesh memory budget for captures.
        app.insert_resource(LodModelSettings {
            far_bytes: u64::MAX,
            ..default()
        });
        return capture(app, &args, dir);
    }
    let exit = app
        .add_plugins((DefaultPlugins, LodletsPlugin))
        .add_systems(Update, controls.run_if(resource_exists::<Bounds>))
        .add_systems(Update, change_quality)
        .run();
    ensure!(exit.is_success(), "the example stopped because of an error");
    Ok(())
}

/// Background thread loading or baking the model.
#[derive(Resource)]
struct Baking(Option<JoinHandle<Result<(LodModelAsset, Bounds)>>>);

impl Drop for Baking {
    /// Wait for the worker to finish using the GPU before the app shuts down.
    fn drop(&mut self) {
        if let Some(thread) = self.0.take() {
            _ = thread.join();
        }
    }
}

/// Load or bake on a worker thread so waits for the GPU don't freeze the app.
fn start(
    mut commands: Commands,
    args: Res<Args>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let (args, device, queue) = (args.clone(), device.clone(), queue.clone());
    let thread = std::thread::spawn(move || make(&args, device.wgpu_device(), &queue));
    commands.insert_resource(Baking(Some(thread)));
}

fn make(
    args: &Args,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<(LodModelAsset, Bounds)> {
    if let Some(path) = &args.model {
        let bytes = Context::with_context(std::fs::read(path), || {
            format!("reading {}", path.display())
        })?;
        let file = ModelFile::from_bytes(&bytes)?;
        let bounds = Bounds::new(file.layout());
        return Ok((file.into(), bounds));
    }

    let baker = ModelBaker::new(device, queue)?;
    let start = Instant::now();
    let (import, config) = if args.grow {
        let tree = grow::tree(device, queue)?;
        (baker.importer().start(tree)?, grow::config())
    } else {
        let config = ModelConfig::from_yaml(sample::CONFIG)?;
        let model = Model::from_gltf(&sample::file(), None, &config)?;
        (baker.importer().upload(&model)?, config)
    };
    let source = import.finish()?;
    let plan = ModelPlan::new(&source.scene, &config)?;
    let model = baker.bake(&source, &plan, &config)?;
    println!("Baked in {:.0} ms", 1e3 * start.elapsed().as_secs_f64());
    let bounds = Bounds::new(&model.layout);
    Ok((model.into(), bounds))
}

/// Spawn the finished model or exit with an error if loading or baking failed.
fn arrive(world: &mut World) {
    let mut baking = world.resource_mut::<Baking>();
    let Some(thread) = baking.0.take_if(|thread| thread.is_finished()) else {
        return;
    };
    world.remove_resource::<Baking>();
    match thread.join().expect("baking panicked") {
        Ok((model, bounds)) => {
            world.insert_resource(bounds);
            spawn(world, model, bounds);
        }
        Err(error) => {
            error!("The model can't be drawn: {error:#}");
            world.write_message(AppExit::error());
        }
    }
}

/// Bends a model that is this tall. The top moves by up to 3.4% of the height.
fn wind(shaders: &mut Assets<Shader>, height: f32) -> LodMovement {
    let source = format!("const HEIGHT = {height:?};\n{}", include_str!("wind.wgsl"));
    let shader = shaders.add(LodMovement::shader_from_wgsl(&source));
    LodMovement::new(shader, 0.034 * height)
}

fn spawn(world: &mut World, model: LodModelAsset, bounds: Bounds) {
    let args = &world.resource::<Args>().clone();
    let asset = world.resource_mut::<Assets<LodModelAsset>>().add(model);
    let size = bounds.1 - bounds.0;
    let step = size.xz().max_element();
    let wind = args.wind.then(|| wind(&mut world.resource_mut(), size.y));
    let mode = match args.mode.as_str() {
        "meshlets" => HandoffMode::Mesh,
        "voxels" => HandoffMode::Voxels,
        _ => HandoffMode::Auto,
    };
    let blocks = args.copies.div_ceil(args.block);
    let groups: Vec<_> = match args.far {
        Some(pitch) => (0..blocks * blocks)
            .map(|_| world.spawn(LodFarGroup::new(pitch)).id())
            .collect(),
        None => vec![],
    };
    for i in 0..args.copies * args.copies {
        let (x, z) = (i % args.copies, i / args.copies);
        let middle = (args.copies / 2) as f32;
        let turn = Quat::from_rotation_y(2.4 * i as f32);
        let mut model = world.spawn((
            LodModel {
                mode,
                ..LodModel::new(asset.clone())
            },
            Transform::from_xyz((x as f32 - middle) * step, 0., -(z as f32) * step)
                .with_rotation(turn),
        ));
        if let Some(wind) = &wind {
            model.insert(wind.clone());
        }
        let block = x / args.block + z / args.block * blocks;
        if let Some(&group) = groups.get(block as usize) {
            model.insert(LodFarMember(group));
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
    if args.show {
        camera.insert(ShowRepresentations);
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

    // Keep the controls overlay out of captured images.
    if args.capture.is_none() {
        world.spawn((
            Text::new(
                "W / S   Zoom     1   Meshlets     2   Voxels     3   Automatic\n\
                 Q   High, medium or low quality\n\
                 C   Show meshlets in orange, voxels in blue and far meshes in pink",
            ),
            Node {
                position_type: PositionType::Absolute,
                left: px(20),
                top: px(16),
                ..default()
            },
            TextColor(Color::BLACK),
        ));
    }
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    bounds: Res<Bounds>,
    camera: Single<(Entity, &mut Transform, Has<ShowRepresentations>), With<Camera3d>>,
    mut models: Query<&mut LodModel>,
    mut distance: Local<Option<f32>>,
    mut commands: Commands,
) {
    use KeyCode::*;
    let (camera, mut view, shows) = camera.into_inner();
    let way = f32::from(keys.pressed(KeyS)) - f32::from(keys.pressed(KeyW));
    let distance = distance.get_or_insert(1.5);
    *distance = (*distance * (way * time.delta_secs()).exp()).clamp(0.01, 200.);
    *view = bounds.view(*distance);

    if keys.just_pressed(KeyC) {
        if shows {
            commands.entity(camera).remove::<ShowRepresentations>();
        } else {
            commands.entity(camera).insert(ShowRepresentations);
        }
    }
    for (key, mode) in [
        (Digit1, HandoffMode::Mesh),
        (Digit2, HandoffMode::Voxels),
        (Digit3, HandoffMode::Auto),
    ] {
        if keys.just_pressed(key) {
            models.iter_mut().for_each(|mut model| model.mode = mode);
        }
    }
}

fn change_quality(keys: Res<ButtonInput<KeyCode>>, mut quality: ResMut<LodQuality>) {
    if keys.just_pressed(KeyCode::KeyQ) {
        let now = QUALITY.iter().position(|(_, own)| *own == *quality);
        let (name, next) = QUALITY[now.map_or(0, |i| (i + 1) % QUALITY.len())];
        info!("Quality: {name}");
        *quality = next;
    }
}

fn capture(mut app: App, args: &Args, dir: &Path) -> Result<()> {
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
    app.add_plugins((plugins, LodletsPlugin));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    let start = Instant::now();
    while !app.world().contains_resource::<Bounds>() {
        app.update();
        ensure!(app.should_exit().is_none(), "the model couldn't be made");
        // Allow several minutes for shader compilation on the first bake.
        if start.elapsed() > Duration::from_secs(300) {
            // Detach the worker so shutdown cannot block on a stalled bake.
            app.world_mut().resource_mut::<Baking>().0 = None;
            bail!("making the model took too long");
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    // Draw to an image instead of a window.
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
    let stats = |app: &App| *app.sub_app(RenderApp).world().resource::<LodModelStats>();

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
        // Moving the camera can trigger new far meshes. Wait for them before measuring.
        let start = Instant::now();
        app.update();
        app.update();
        while stats(&app).far_waiting > 0 {
            app.update();
            // Wait for each frame to keep queued work from building up.
            timer.time(device, period)?;
            ensure!(
                start.elapsed() < Duration::from_secs(120),
                "a far mesh never appeared {:?}",
                stats(&app)
            );
        }
        ensure!(stats(&app).far_failed == 0, "a far mesh couldn't be made");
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
            "{distance} sizes away: {:.2} ms, {:?}",
            times[times.len() / 2],
            stats(&app)
        );
        let path = dir.join(format!("{distance}.png"));
        timer.capture(&mut app, device, UVec2::new(WIDTH, HEIGHT), &path)?;
    }
    Ok(())
}

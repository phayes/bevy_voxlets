//! Interactive foliage viewer and a repeatable 1080p headless stand benchmark.
#[cfg(feature = "cut-study")]
#[path = "../common/cuts.rs"]
mod cuts;
#[path = "../common/measure.rs"]
pub mod measure;
#[path = "../common/method.rs"]
mod method;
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
use bevy_lodlets::{models::ModelFile, *};
use clap::Parser;
use std::path::PathBuf;
use sway::Sway;
use voxlets::StoredVoxels;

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
    Ok(Voxels::exact(
        [2; 16],
        vec![Level::pack(grid, Fit::Scalar, cells)?],
    )?)
}

#[derive(Parser)]
struct Args {
    #[command(flatten)]
    experiment: method::Experiment,
    /// One or more baked .voxlets files.
    #[arg(required_unless_present = "gratings", conflicts_with = "gratings")]
    files: Vec<PathBuf>,
    /// Built-in non-vegetation control. Use --spacing 1.3 with 64 panels.
    #[arg(long, value_enum)]
    gratings: Option<Gratings>,
    /// Timed frame pairs after warmup. Runs headless.
    #[arg(long, default_value_t = 0)]
    pairs: usize,
    /// Write GPU pass intervals and paired frame times to CSV. Adds measurement passes.
    #[arg(long, requires = "pairs")]
    profile: Option<PathBuf>,
    /// Replay the fixed candidates with a score file. Write CSVs in --study-dir.
    #[cfg(feature = "cut-study")]
    #[arg(long, requires_all=["pairs","study_dir"], conflicts_with_all=["method","scene_shadows","cut_tolerance","no_depth_clip","gratings","profile","work","capture","no_shadows","cell_pixels"])]
    match_cuts: Option<PathBuf>,
    #[cfg(feature = "cut-study")]
    #[arg(long, requires = "match_cuts")]
    study_dir: Option<PathBuf>,
    /// Replay upload encodings with the same jitter, motion and lights.
    #[cfg(feature = "cut-study")]
    #[arg(long,requires="pairs",conflicts_with_all=["match_cuts","profile","capture","work"])]
    compression_dir: Option<PathBuf>,
    /// Count shader work on one extra untimed frame.
    #[arg(long)]
    work: bool,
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
    /// Exclude voxlets from the light passes, retaining the same Bevy setup.
    #[arg(long)]
    no_shadows: bool,
    #[arg(long, default_value_t = 1.5)]
    cell_pixels: f32,
    /// Draw the crowns with `LodModel` instead of `Voxlet`.
    #[arg(long, conflicts_with_all = ["method", "scene_shadows", "profile", "work"])]
    models: bool,
}
impl Args {
    /// Adds an object that either renderer can draw.
    fn add(&self, world: &mut World, voxels: Voxels) -> Result<Object> {
        Ok(if self.models {
            let file = ModelFile::from_voxels(StoredVoxels::new(&voxels, false))?;
            Object::Model(world.resource_mut::<Assets<LodModelAsset>>().add(file))
        } else {
            let asset = VoxletAsset::from(voxels);
            Object::Voxlet(world.resource_mut::<Assets<VoxletAsset>>().add(asset))
        })
    }
}
#[derive(Clone)]
enum Object {
    Voxlet(Handle<VoxletAsset>),
    Model(Handle<LodModelAsset>),
}
/// Draws until every visible model has loaded in full detail.
fn wait_for_models(app: &mut App) -> Result<()> {
    for _ in 0..600 {
        app.update();
        let stats = *app.sub_app(RenderApp).world().resource::<LodModelStats>();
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
        (1..=4096).contains(&a.count)
            && a.pixels.is_finite()
            && a.pixels > 0.
            && a.spacing.is_finite()
            && a.spacing > 0.
    );
    #[cfg(feature = "cut-study")]
    if a.match_cuts.is_some() {
        ensure!(
            a.files.len() == 1 && a.pairs >= 8 && a.pairs.is_multiple_of(8),
            "use one bake and a positive multiple of eight frame pairs"
        );
    }
    let headless = a.pairs > 0 || a.capture.is_some() || a.work;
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
        .add_plugins(LodletsPlugin)
        .add_systems(
            PostUpdate,
            sway::apply.before(bevy::transform::TransformSystems::Propagate),
        );
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    a.experiment.install(&mut app)?;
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
        assets.push((a.add(w, grating()?)?, Vec3::ZERO, 1.));
    }
    for file in &a.files {
        let data = Voxels::decode(&std::fs::read(file)?)?;
        let g = data.levels()[0].grid();
        let lo = Vec3::from_array(g.lower.to_array());
        let hi = Vec3::from_array(g.upper().to_array());
        let object = a.add(w, data)?;
        let extent = (hi - lo).max_element();
        // Match the bounding-sphere diameter in the source viewer.
        #[cfg(feature = "cut-study")]
        let extent = if a.match_cuts.is_some() {
            (hi - lo).length()
        } else {
            extent
        };
        assets.push((object, (lo + hi) * 0.5, extent));
    }
    let mut trees = vec![];
    let cols = ((a.count as f32 * 2.).sqrt().ceil() as usize).min(a.count);
    let rows = a.count.div_ceil(cols);
    for i in 0..a.count {
        let (object, center, extent) = &assets[i % assets.len()];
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
        let seed = Some(i as u32 + 101);
        match object.clone() {
            Object::Voxlet(asset) => {
                let mut voxlet = Voxlet::new(asset);
                voxlet.seed = seed;
                voxlet.cast_shadows = !a.no_shadows;
                voxlet.pixel_error = a.cell_pixels;
                w.spawn((voxlet, ChildOf(tip)));
            }
            Object::Model(asset) => {
                let mut model = LodModel::new(asset);
                model.seed = seed;
                model.cast_shadows = !a.no_shadows;
                model.voxel_scale = a.cell_pixels / ViewQuality::HIGH.voxel_size;
                w.spawn((model, ChildOf(tip)));
            }
        }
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
    #[cfg(feature = "cut-study")]
    if let Some(path) = &a.match_cuts {
        let Object::Voxlet(handle) = &assets[0].0 else {
            anyhow::bail!("--match-cuts can't be used with --models");
        };
        let asset = app
            .world()
            .resource::<Assets<VoxletAsset>>()
            .get(handle)
            .unwrap()
            .clone();
        return matched::run(&mut app, &a, camera, cuts::candidates(&asset, path)?);
    }
    #[cfg(feature = "cut-study")]
    if let Some(dir) = &a.compression_dir {
        return compression::run(&mut app, &a, camera, &trees, dir);
    }
    let timer = measure::Timer::install(&mut app, device.wgpu_device(), a.pairs > 0)?;
    let mut passes = vec![];
    let mut indices = vec![];
    let probe = if a.profile.is_some() {
        ensure!(a.pairs > 0, "--profile needs a positive pair count");
        let p = VoxletPassProbe::new(device.wgpu_device())
            .ok_or_else(|| anyhow::anyhow!("GPU pass profiling requires timestamp queries"))?;
        app.sub_app_mut(RenderApp).insert_resource(p.clone());
        Some(p)
    } else {
        None
    };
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
        if a.models && enabled {
            wait_for_models(&mut app)?;
        }
        for i in 0..(48 + a.pairs) {
            let t = i as f32 / 60.;
            for (j, &id) in trees.iter().enumerate() {
                app.world_mut().get_mut::<Sway>(id).unwrap().0 =
                    if a.gratings.is_some() { 0. } else { pose(j, t) };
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
            app.update();
            if i >= 48 {
                let period = queue.get_timestamp_period();
                samples.push(timer.time(device.wgpu_device(), period)?);
                if a.models {
                    // Time only frames that draw every crown in full detail.
                    let stats = *app.sub_app(RenderApp).world().resource::<LodModelStats>();
                    let loads = stats.streaming;
                    ensure!(
                        stats.waiting == 0
                            && loads.jobs == 0
                            && loads.coarse_parts == 0
                            && stats.missed == 0
                            && (stats.camera_voxels > 0) == enabled,
                        "frame {i} doesn't draw every crown in full detail: {stats:?}"
                    );
                } else if enabled {
                    let stats = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
                    a.experiment.verify(stats)?;
                    if let Some(p) = &probe {
                        passes.push(measure::pass_details(device.wgpu_device(), p, period)?);
                        indices.push(stats);
                    }
                }
            }
        }
        if a.models {
            let stats = *app.sub_app(RenderApp).world().resource::<LodModelStats>();
            println!("{stats:?}");
            ensure!(stats.ready == if enabled { assets.len() } else { 0 });
            continue;
        }
        let stats = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
        println!("{stats:?}");
        ensure!(stats.instances == if enabled { a.count } else { 0 });
        if enabled {
            ensure!(stats.assets > 0 && stats.batches > 0);
            a.experiment.verify(stats)?;
        }
    }
    if a.pairs > 0 {
        if let Some(path) = a.profile {
            use std::io::Write;
            let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
            writeln!(
                f,
                "frame,empty_ms,full_ms,delta_ms,camera_ms,shadow0_ms,shadow1_ms,copy_interval_ms,indexed_views,query_instances,packed_bytes,index_bytes,index_prepare_us,visibility_ms,camera_mask_ms,shadow0_mask_ms,shadow1_mask_ms,visibility_bytes,camera_mask_bytes,shadow_mask_bytes"
            )?;
            for (i, ([camera, s0, s1, copy], [vis, cm, sm0, sm1])) in passes.into_iter().enumerate()
            {
                let (empty, full) = (results[0][i], results[1][i]);
                let s = indices[i];
                writeln!(
                    f,
                    "{i},{empty},{full},{},{camera},{s0},{s1},{copy},{},{},{},{},{},{vis},{cm},{sm0},{sm1},{},{},{}",
                    full - empty,
                    s.indexed_views,
                    s.query_instances,
                    s.packed_bytes,
                    s.index_bytes,
                    s.index_prepare_us,
                    s.visibility_bytes,
                    s.camera_mask_bytes,
                    s.shadow_mask_bytes
                )?;
            }
            f.flush()?;
        }
        measure::report(results)?;
    }
    app.sub_app_mut(RenderApp)
        .world_mut()
        .remove_resource::<VoxletPassProbe>();
    if a.work {
        let counts = VoxletWorkProbe::new(device.wgpu_device());
        let staging = counts.readback().clone();
        app.sub_app_mut(RenderApp).insert_resource(counts);
        app.update();
        let data = measure::read(device.wgpu_device(), &staging)?;
        app.sub_app_mut(RenderApp)
            .world_mut()
            .remove_resource::<VoxletWorkProbe>();
        println!("pass,rays,intersections,steps,empty_jumps,coarse_steps,hits,reserved,selections");
        for (label, bytes) in ["camera", "shadows"]
            .into_iter()
            .zip(data.as_chunks::<32>().0)
        {
            let counts = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_ne_bytes)
                .map(|x| x.to_string())
                .collect::<Vec<_>>();
            println!("{label},{}", counts.join(","));
        }
    }
    if let Some(path) = a.capture {
        timer.capture(&mut app, device.wgpu_device(), &path)?;
    }
    Ok(())
}

#[cfg(feature = "cut-study")]
mod compression;
#[cfg(feature = "cut-study")]
mod matched;

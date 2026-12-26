//! Times Bevy's share of drawing many models that never move, without a window.
//!
//! ```sh
//! cargo run --release --example still
//! cargo run --release --example still -- --counts 100000
//! ```
//!
//! It prints the CPU time of frames for the same number of entities without models, and with them.
//! Each frame has three steps: the main world, extraction, and rendering, which includes the
//! library. `still_objects` in the `lodlets` crate times the library alone.
#[path = "../model/sample.rs"]
mod sample;

use anyhow::{Result, ensure};
use bevy::{
    app::PluginsState,
    camera::{Hdr, RenderTarget},
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderAdapterInfo, RenderDevice, RenderQueue},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_lodlets::{LodModel, LodModelAsset, LodModelStats, LodletsPlugin};
use clap::Parser;
use lodlets::{ModelConfig, ModelPlan, SourceModel};
use lodlets_wgpu::ModelBaker;
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Distance between neighbouring models.
const SPACING: f32 = 4.5;

#[derive(Parser)]
struct Args {
    /// Comma-separated numbers of models.
    #[arg(long, value_delimiter = ',', default_values_t = [7_000, 25_000, 100_000, 250_000])]
    counts: Vec<u32>,
    /// Frames to time in each case.
    #[arg(long, default_value_t = 30, value_parser = clap::value_parser!(u32).range(1..))]
    frames: u32,
}

fn main() -> Result<()> {
    let args = Args::parse();
    for &count in &args.counts {
        for models in [false, true] {
            let [all, main, extract, render] = run(count, models, args.frames)?;
            let what = if models { "with" } else { "without" };
            println!(
                "{count} entities {what} models: {all:.2} ms = main {main:.2} + extraction \
                 {extract:.2} + rendering {render:.2}"
            );
        }
    }
    Ok(())
}

/// Returns the median CPU times in milliseconds of a frame, the main world, extraction and
/// rendering.
fn run(count: u32, models: bool, frames: u32) -> Result<[f64; 4]> {
    let mut app = App::new();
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
        .disable::<bevy::log::LogPlugin>()
        .disable::<WinitPlugin>()
        .disable::<PipelinedRenderingPlugin>();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins((plugins, LodletsPlugin));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    // Note when extraction starts and ends.
    let extraction = Arc::new(Mutex::new([Instant::now(); 2]));
    let noted = extraction.clone();
    let render = app.sub_app_mut(RenderApp);
    let mut extract = render.take_extract().expect("Bevy sets it");
    render.set_extract(move |main, render| {
        let start = Instant::now();
        extract(main, render);
        *noted.lock().expect("no panics") = [start, Instant::now()];
    });

    let device = app.world().resource::<RenderDevice>().clone();
    let device = device.wgpu_device();
    let queue = app.sub_app(RenderApp).world().resource::<RenderQueue>();
    let info = app.world().resource::<RenderAdapterInfo>();
    eprintln!("{} | {:?}", info.name, info.backend);

    let config = ModelConfig::from_yaml(sample::CONFIG)?;
    let baker = ModelBaker::new(device, queue)?;
    let model = SourceModel::from_gltf(&sample::file(), None, &config)?;
    let source = baker.importer().upload(&model)?.finish()?;
    let plan = ModelPlan::new(&source.scene, &config)?;
    let model: LodModelAsset = baker.bake(&source, &plan, &config)?.into();

    let world = app.world_mut();
    let asset = world.resource_mut::<Assets<LodModelAsset>>().add(model);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = Image::new_target_texture(1920, 1080, format, None);
    let target = world.resource_mut::<Assets<Image>>().add(target);
    let side = f64::from(count).sqrt().ceil() as u32;
    let middle = 0.5 * (side - 1) as f32;
    for i in 0..count {
        let (x, z) = ((i % side) as f32 - middle, (i / side) as f32 - middle);
        let place = Transform::from_xyz(SPACING * x, 0., SPACING * z)
            .with_rotation(Quat::from_rotation_y(2.4 * i as f32));
        let mut entity = world.spawn((place, Visibility::default()));
        if models {
            entity.insert(LodModel::new(asset.clone()));
        }
    }
    world.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(1., 1.5, 0.7).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    world.spawn((
        Camera3d::default(),
        Hdr,
        Msaa::Off,
        (
            DepthPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            NormalPrepass,
        ),
        RenderTarget::Image(target.into()),
        Transform::from_xyz(0., 9., 0.).looking_to(Vec3::new(0., -7., -22.), Vec3::Y),
    ));

    // Let the model load, and the stored shadows settle.
    let start = Instant::now();
    let mut calm = 0;
    while calm < 12 {
        app.update();
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let stats = app.sub_app(RenderApp).world().resource::<LodModelStats>();
        ensure!(stats.failed == 0, "{stats:?}");
        let ready = !models || stats.ready > 0 && stats.waiting == 0;
        calm = if ready { calm + 1 } else { 0 };
        ensure!(start.elapsed() < Duration::from_secs(120), "{stats:?}");
    }
    let mut times = [const { vec![] }; 4];
    for _ in 0..frames {
        let start = Instant::now();
        app.update();
        let end = Instant::now();
        let [from, to] = *extraction.lock().expect("no panics");
        let steps = [end - start, from - start, to - from, end - to];
        for (times, step) in times.iter_mut().zip(steps) {
            times.push(1e3 * step.as_secs_f64());
        }
        // Don't count time spent waiting for the GPU.
        device.poll(wgpu::PollType::wait_indefinitely())?;
    }
    Ok(times.map(|mut times| {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }))
}

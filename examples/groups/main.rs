//! Static aggregate replay. One representation per case for camera and lights.
#[path = "../common/measure.rs"]
pub mod measure;
#[path = "../common/method.rs"]
mod method;
mod models;
mod quality;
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
use std::{fs, io::Write, time::Instant};

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = ".")]
    root: PathBuf,
    #[arg(long, default_value = "bakes/groups")]
    out: PathBuf,
    #[arg(long, default_value = "trees")]
    kind: String,
    #[arg(long, default_value_t = 64)]
    count: usize,
    #[arg(long)]
    stack: bool,
    #[arg(long)]
    partial: bool,
    #[arg(long)]
    occluded: bool,
    #[arg(long, default_value_t = 16)]
    frames: u32,
    #[arg(long, default_value_t = 8)]
    warm: u32,
    #[arg(long, value_delimiter = ',', default_value = "64,32,16,8,4,2")]
    pixels: Vec<u32>,
    #[arg(long, value_delimiter = ',', default_value = "1,4,16,64,256")]
    sizes: Vec<usize>,
    #[arg(long, value_delimiter = ',', default_value = "exact,native,x2,x4,x8")]
    modes: Vec<String>,
    #[arg(long)]
    capture: bool,
    #[arg(long)]
    work: bool,
    /// Integrate the child and parent fields without a GPU.
    #[arg(long)]
    quality: bool,
    /// Bake overlapping, rotated sources into ordinary standalone v3 files.
    #[arg(long, conflicts_with_all=["quality","work","capture"])]
    irregular: bool,
    #[command(flatten)]
    experiment: method::Experiment,
}

fn setup(a: &Args) -> Result<(App, Entity, Option<Entity>, f32)> {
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
        .disable::<WinitPlugin>()
        .disable::<PipelinedRenderingPlugin>();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins(plugins)
        .add_plugins(VoxletsPlugin);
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
    {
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
            first_cascade_far_bound: 32.,
            maximum_distance: 88.,
            ..default()
        }
        .build(),
    ));

    let barrier = if a.occluded {
        let material = w
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());
        let mesh = w.resource_mut::<Assets<Mesh>>().add(Cuboid::default());
        Some(w.spawn((Mesh3d(mesh), MeshMaterial3d(material))).id())
    } else {
        None
    };
    w.resource_mut::<VoxletSettings>().upload_bytes_per_frame = 128 << 20;
    Ok((app, camera, barrier, focal))
}
fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        matches!(a.count, 64 | 256)
            && a.frames >= 8
            && a.frames.is_multiple_of(8)
            && a.warm >= 8
            && a.warm.is_multiple_of(8)
            && a.pixels.iter().all(|p| (2..=64).contains(p))
            && a.sizes.iter().all(|s| matches!(s, 1 | 4 | 16 | 64 | 256))
    );
    fs::create_dir_all(&a.out)?;
    let models = models::inputs(&a.root, &a.kind)?;
    if a.irregular {
        return quality::irregular(&a, &models);
    }
    let (slots, center) = models::layout(a.count, a.stack);
    if a.quality {
        return quality::run(&a, &models, &slots, center);
    }
    let (mut app, camera, barrier, focal) = setup(&a)?;
    ensure!(*app.world().resource::<VoxletExperiment>() == VoxletExperiment::Off);
    let device = app.world().resource::<RenderDevice>().clone();
    let d = device.wgpu_device();
    let period = app.world().resource::<RenderQueue>().get_timestamp_period();
    let timer = measure::Timer::install(&mut app, d, true)?;
    let read = if a.work {
        let counters = VoxletWorkProbe::new(d);
        let staging = counters.readback().clone();
        app.sub_app_mut(RenderApp).insert_resource(counters);
        Some(staging)
    } else {
        None
    };
    let probe =
        VoxletPassProbe::new(d).ok_or_else(|| anyhow::anyhow!("GPU timestamps required"))?;
    if !a.work {
        app.sub_app_mut(RenderApp).insert_resource(probe.clone());
    }
    let mut log = fs::File::create(a.out.join(if a.work { "work.csv" } else { "times.csv" }))?;
    let mut bakes = fs::File::create(a.out.join(if a.work {
        "work-bakes.csv"
    } else {
        "bakes.csv"
    }))?;
    writeln!(bakes, "mode,size,unique,bytes,calibrate_ms,pack_ms")?;
    let prefix = "mode,size,px,round,frame";
    if a.work {
        writeln!(
            log,
            "{prefix},view,rays,intersections,steps,empty,coarse,hits,splats,selections"
        )?;
    } else {
        writeln!(
            log,
            "{prefix},camera,s0,s1,copy,full,fields,instances,index,index_us,draws,batches,cpu_us"
        )?;
    }
    let mut modes = vec![];
    for mode in &a.modes {
        if mode == "native" && models.iter().any(|m| m.len() < 2) {
            continue;
        }
        let start = Instant::now();
        let levels = models::calibrate(&models, mode)?;
        modes.push((mode, levels, 1000. * start.elapsed().as_secs_f64()));
    }
    ensure!(!modes.is_empty());
    let mut cases = vec![];
    for (mode, levels, calibration) in &modes {
        for &size in &a.sizes {
            if size > a.count {
                continue;
            }
            let start = Instant::now();
            let group = models::group(levels, &slots, size)?;
            let pack_ms = 1000. * start.elapsed().as_secs_f64();
            writeln!(
                bakes,
                "{mode},{size},{},{},{calibration},{pack_ms}",
                group.fields.len(),
                group.bytes
            )?;
            let handles = group
                .fields
                .into_iter()
                .map(|v| {
                    app.world_mut()
                        .resource_mut::<Assets<VoxletAsset>>()
                        .add(VoxletAsset::from(v))
                })
                .collect::<Vec<_>>();
            for &px in &a.pixels {
                cases.push((mode, size, px, handles.clone(), group.draws.clone()));
            }
        }
    }
    for _ in 0..8 {
        app.update();
    }
    for round in 0..if a.work { 1 } else { 2 } {
        for (mode, size, px, handles, draws) in &cases {
            let scale = (*px as f32 * 32.) / (64. * focal);
            let origin = Vec3::new(0., 0., -32.);
            let offset = Vec3::from_array(center.to_array()) * scale;
            let mut entities = vec![];
            for (j, (id, base)) in draws.iter().enumerate() {
                let mut v = Voxlet::new(handles[*id].clone());
                v.seed = Some((j as u32 + 1).wrapping_mul(2654435761));
                let t = origin - offset + Vec3::from_array(base.to_array()) * scale;
                entities.push(
                    app.world_mut()
                        .spawn((
                            v,
                            Transform::from_translation(t).with_scale(Vec3::splat(scale)),
                        ))
                        .id(),
                );
            }
            if let Some(id) = barrier {
                let mut t = app.world_mut().get_mut::<Transform>(id).unwrap();
                t.translation =
                    origin + Vec3::new(0.14 * offset.x, 0.14 * offset.y, offset.z + 0.5);
                t.scale = Vec3::new(0.65 * offset.x, 1.2 * offset.y, 0.1);
            }
            app.sub_app_mut(RenderApp)
                .insert_resource(CutTrial::default());
            app.world_mut()
                .entity_mut(camera)
                .insert(TemporalAntiAliasing::default());
            for i in 0..a.warm + a.frames {
                let phase = std::f32::consts::TAU * (i as f32 - a.warm as f32) / a.frames as f32;
                let x = if a.partial {
                    32. * WIDTH as f32 / (2. * focal) - 0.25 * offset.x
                } else {
                    0.
                };
                app.world_mut()
                    .get_mut::<Transform>(camera)
                    .unwrap()
                    .translation = Vec3::new(
                    x + 0.24 * offset.x * phase.sin(),
                    0.04 * offset.y * phase.cos(),
                    0.,
                );
                let start = Instant::now();
                app.update();
                let cpu = start.elapsed().as_micros();
                if i < a.warm {
                    continue;
                }
                let s = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
                ensure!(
                    s.missing_instances == 0
                        && s.fallback_instances == 0
                        && s.uploaded_bytes == 0
                        && s.batches > 0,
                    "unexpected fallback {s:?}"
                );
                a.experiment.verify(s)?;
                let id = format!("{mode},{size},{px},{round},{i}");
                if let Some(staging) = &read {
                    let bytes = measure::read(d, staging)?;
                    for (name, data) in ["camera", "shadow"]
                        .into_iter()
                        .zip(bytes.as_chunks::<32>().0)
                    {
                        write!(log, "{id},{name}")?;
                        for word in data.as_chunks::<4>().0 {
                            write!(log, ",{}", u32::from_ne_bytes(*word))?;
                        }
                        writeln!(log)?;
                    }
                } else {
                    let full = timer.time(d, period)?;
                    let [cam, s0, s1, copy, _] = measure::pass_times(d, &probe, period)?;
                    ensure!(
                        cam > 0. && s0 > 0. && s1 > 0.,
                        "missing pass {id}: {cam} {s0} {s1}"
                    );
                    writeln!(
                        log,
                        "{id},{cam},{s0},{s1},{copy},{full},{},{},{},{},{},{},{cpu}",
                        s.field_bytes,
                        s.instance_bytes,
                        s.index_bytes,
                        s.index_prepare_us,
                        s.instances,
                        s.batches
                    )?;
                }
            }
            if a.capture && round == 0 {
                timer.capture(&mut app, d, &a.out.join(format!("{mode}-{size}-{px}.png")))?;
                for _ in 1..8 {
                    app.update();
                }
            }
            for id in entities {
                app.world_mut().despawn(id);
            }
        }
        println!("{} round {round}, {} cases", a.kind, cases.len());
        cases.reverse();
    }
    Ok(())
}

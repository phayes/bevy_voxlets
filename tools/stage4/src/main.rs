mod data;
mod gpu;
mod suite;
use anyhow::Result;
use bevy::{
    app::PluginsState,
    pbr::{DefaultOpaqueRendererMethod, experimental::meshlet::MeshletPlugin},
    prelude::*,
    render::{
        RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderAdapter, RenderDevice, RenderQueue},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser, Debug, Clone)]
/// Compare Bevy foliage reconstruction paths. Omit --out for the interactive camera.
struct Options {
    /// Repository containing the local assets and observations.
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// TICO5, PISY5, single, cross or branch.
    #[arg(long, default_value = "TICO5")]
    specimen: String,
    /// Voxel edge in metres. For RAMI this selects a precomputed bake.
    #[arg(long)]
    edge: Option<f64>,
    /// Render offscreen and write diagnostic buffers under this directory.
    #[arg(long)]
    out: Option<PathBuf>,
    /// check, full, scale, budget, cards, directional, controls, matrix or followups.
    #[arg(long, default_value = "check")]
    suite: String,
    /// Camera side in pixels. The review uses multiples of 16.
    #[arg(long, default_value_t = 192)]
    size: u32,
    /// Timed samples per configuration after warmup.
    #[arg(long, default_value_t = 9)]
    runs: u32,
    /// 1, 4 or 9 translated crowns.
    #[arg(long, default_value_t = 1)]
    trees: u32,
    /// Procgena source texture mip level (0, 3 or 6).
    #[arg(long, default_value_t = 0)]
    mip: u32,
    /// Report device and meshlet feature support without loading any assets.
    #[arg(long)]
    probe: bool,
}

fn main() -> Result<()> {
    let options = Options::parse();
    let headless = options.out.is_some() || options.probe;
    anyhow::ensure!(
        !matches!(options.suite.as_str(), "matrix" | "followups") || headless,
        "batch suites require --out"
    );
    let size = if headless { options.size } else { 768 };
    let mut app = App::new();
    let mut plugins = DefaultPlugins
        .set(RenderPlugin {
            synchronous_pipeline_compilation: headless,
            ..default()
        })
        .disable::<PipelinedRenderingPlugin>();
    if headless {
        plugins = plugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>();
    } else {
        plugins = plugins.set(WindowPlugin {
            primary_window: Some(Window {
                resolution: bevy::window::WindowResolution::new(size, size)
                    .with_scale_factor_override(1.),
                resizable: false,
                title: String::from("Voxlets"),
                ..default()
            }),
            ..default()
        });
    }
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins(plugins)
        .add_plugins(gpu::LabPlugin);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let world = app.world();
    let adapter = world.resource::<RenderAdapter>();
    let d = world.resource::<RenderDevice>();
    let missing = MeshletPlugin::required_wgpu_features() - adapter.features();
    println!(
        "Adapter {:?}, missing meshlet features {missing:?}, timestamps {}, attachment budget {}",
        adapter.get_info().name,
        d.features().contains(wgpu::Features::TIMESTAMP_QUERY),
        d.limits().max_color_attachment_bytes_per_sample
    );
    if options.probe {
        return Ok(());
    }
    let name = adapter.get_info().name;
    let d = d.clone();
    let q = world.resource::<RenderQueue>().clone();
    anyhow::ensure!((32..=768).contains(&size) && options.runs > 0);
    for options in suite::jobs(&options) {
        let s = data::Stand::load(&options, options.trees, options.mip)?;
        let shadow = if headless {
            size.next_power_of_two()
        } else {
            1024
        };
        let gpu = gpu::Gpu::new(d.wgpu_device(), &q, &s, size, shadow, headless)?;
        let shared = gpu::Shared::default();
        let meta = serde_json::json!({"specimen":options.specimen,"mip":options.mip,"trees":options.trees,
        "edge":s.grid.edge,"dims":s.grid.dims.to_array(),"size":size,"shadow":shadow,"span":s.span,
        "adapter":name,"missing_meshlet":format!("{missing:?}"),"bake_s":s.bake,"fit_s":s.fit,
        "bytes":gpu.bytes,"upload_ms":gpu.upload_ms,"triangles":s.draws.iter().map(|m|m.indices.len()/3*m.instances.len()).sum::<usize>()});
        println!("{meta}");
        app.sub_app_mut(bevy::render::RenderApp)
            .insert_resource(gpu)
            .insert_resource(shared.clone());
        let mut rig = setup(&mut app, &s, headless, size, shadow, shared);
        rig.base.material[3] = u32::from(options.suite == "directional");
        drop(s);
        if headless {
            suite::run(&mut app, &rig, &options, meta, &d, &q)?;
            for e in [rig.camera, rig.light].into_iter().chain(rig.poles) {
                app.world_mut().despawn(e);
            }
        } else {
            app.insert_resource(rig)
                .insert_resource(Frame::default())
                .add_systems(Update, interactive);
            app.run();
            break;
        }
    }
    Ok(())
}

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    camera::{Hdr, RenderTarget},
    core_pipeline::{
        prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
        tonemapping::Tonemapping,
    },
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    render::camera::{MipBias, TemporalJitter},
};
#[derive(Resource)]
struct Rig {
    camera: Entity,
    light: Entity,
    poles: Vec<Entity>,
    span: f32,
    shared: gpu::Shared,
    base: gpu::Config,
}
#[derive(Clone, Copy, Resource, serde::Serialize)]
struct Frame {
    mode: u32,
    az: f32,
    el: f32,
    distance: f32,
    sun: f32,
    lighting: u32,
    normals: u32,
    seed: u32,
    normal_seed: u32,
    fade: f32,
    sway: f32,
    last: f32,
    taa: bool,
    poles: bool,
    transmission: f32,
    normal_map: u32,
    blocked: bool,
}
impl Default for Frame {
    fn default() -> Self {
        Self {
            mode: 1,
            az: 0.,
            el: 0.,
            distance: 1.95,
            sun: 20.,
            lighting: 1,
            normals: 1,
            seed: 1,
            normal_seed: 1,
            fade: 1.,
            sway: 0.,
            last: 0.,
            taa: false,
            poles: false,
            transmission: 0.4,
            normal_map: 2,
            blocked: false,
        }
    }
}
fn direction(az: f32, el: f32) -> Vec3 {
    let (x, z) = az.to_radians().sin_cos();
    let (y, h) = el.to_radians().sin_cos();
    Vec3::new(x * h, y, z * h)
}
fn setup(
    app: &mut App,
    s: &data::Stand,
    headless: bool,
    size: u32,
    shadow: u32,
    shared: gpu::Shared,
) -> Rig {
    let w = app.world_mut();
    w.insert_resource(DirectionalLightShadowMap {
        size: shadow as usize,
    });
    w.insert_resource(ClearColor(if headless {
        Color::BLACK
    } else {
        Color::srgb(0.62, 0.77, 0.89)
    }));
    let span = s.span;
    let camera = w
        .spawn((
            Camera3d::default(),
            Hdr,
            bevy::core_pipeline::tonemapping::DebandDither::Disabled,
            Tonemapping::None,
            Msaa::Off,
            DepthPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            NormalPrepass,
            Projection::Perspective(PerspectiveProjection {
                fov: 36f32.to_radians(),
                near: 0.01 * span,
                far: 10. * span,
                ..default()
            }),
            Transform::from_xyz(0., 0., span * 1.95).looking_at(Vec3::ZERO, Vec3::Y),
        ))
        .id();
    if headless {
        let image =
            Image::new_target_texture(size, size, wgpu::TextureFormat::Rgba8UnormSrgb, None);
        let h = w.resource_mut::<Assets<Image>>().add(image);
        w.entity_mut(camera).insert(RenderTarget::Image(h.into()));
    }
    let light = w
        .spawn((
            DirectionalLight {
                shadow_maps_enabled: true,
                illuminance: 18000.,
                ..default()
            },
            Transform::from_translation(direction(20., 32.)).looking_at(Vec3::ZERO, Vec3::Y),
            CascadeShadowConfigBuilder {
                num_cascades: 1,
                maximum_distance: 3.6 * span,
                minimum_distance: 0.01 * span,
                ..default()
            }
            .build(),
        ))
        .id();
    let mesh = w
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::new(span * 0.028, span, span * 0.025));
    let mat = w
        .resource_mut::<Assets<StandardMaterial>>()
        .add(Color::srgb(0.94, 0.23, 0.06));
    let poles = [(-0.076, 0.51), (0., 0.), (0.14, -0.51)]
        .into_iter()
        .map(|(x, z)| {
            w.spawn((
                Mesh3d(mesh.clone()),
                MeshMaterial3d(mat.clone()),
                Transform::from_xyz(x * span, 0., z * span),
                Visibility::Hidden,
            ))
            .id()
        })
        .collect();
    let base = gpu::Config {
        size: s.grid.dims.extend(0).to_array(),
        lower: s.grid.min.as_vec3().extend(s.grid.edge as f32).to_array(),
        material: [s.cards as u32, 2, 0, 0],
        ..default()
    };
    Rig {
        camera,
        light,
        poles,
        span,
        shared,
        base,
    }
}
impl Rig {
    fn configure(&self, w: &mut World, f: Frame, reset: bool, read: bool, time: bool) {
        let eye = direction(f.az, f.el) * self.span * f.distance;
        let light = direction(f.sun, 32.);
        let mut cam = w.entity_mut(self.camera);
        cam.insert(Transform::from_translation(eye).looking_at(Vec3::ZERO, Vec3::Y));
        if f.taa {
            if reset || !cam.contains::<TemporalAntiAliasing>() {
                cam.insert(TemporalAntiAliasing::default());
            }
        } else if cam.contains::<TemporalAntiAliasing>() {
            cam.remove::<(TemporalAntiAliasing, TemporalJitter, MipBias)>();
        }
        w.entity_mut(self.light)
            .insert(Transform::from_translation(light).looking_at(Vec3::ZERO, Vec3::Y));
        for &e in &self.poles {
            w.entity_mut(e).insert(if f.poles {
                Visibility::Visible
            } else {
                Visibility::Hidden
            });
        }
        let mut cfg = self.base;
        cfg.size[3] = f.mode;
        cfg.seeds = [f.seed, f.normal_seed, f.normals, f.lighting];
        cfg.motion = [
            f.sway,
            f.last,
            if f.mode == 0 { 0. } else { f.fade },
            self.span * 0.008,
        ];
        cfg.sun = light.extend(f.transmission).to_array();
        cfg.material[3] |= 2 * u32::from(f.blocked);
        cfg.material[1] = f.normal_map;
        cfg.material[2] = f.seed;
        *self.shared.0.lock().unwrap() = gpu::Control { cfg, read, time };
    }
}
fn interactive(w: &mut World) {
    let dt = w.resource::<Time>().delta_secs();
    let k = w.resource::<ButtonInput<KeyCode>>();
    let mut f = *w.resource::<Frame>();
    use KeyCode::*;
    let mut reset = false;
    for (i, key) in [Digit1, Digit2, Digit3, Digit4].into_iter().enumerate() {
        if k.just_pressed(key) {
            f.mode = i as u32;
            reset = true;
        }
    }
    if k.just_pressed(KeyT) {
        f.taa = !f.taa;
        reset = true;
    }
    if k.just_pressed(KeyP) {
        f.poles = !f.poles;
    }
    if k.just_pressed(KeyN) {
        f.normals = (f.normals + 1) % 3;
    }
    if k.just_pressed(KeyL) {
        f.lighting = (f.lighting + 1) % 3;
    }
    let axis = |a, b| dt * (k.pressed(a) as i32 - k.pressed(b) as i32) as f32;
    f.az += axis(ArrowRight, ArrowLeft) * 50.;
    f.el = (f.el + axis(ArrowUp, ArrowDown) * 40.).clamp(-88., 88.);
    f.distance = (f.distance + axis(KeyS, KeyW)).clamp(0.8, 3.);
    f.sun += axis(KeyD, KeyA) * 70.;
    f.fade = ((f.distance - 1.5) / 0.35).clamp(0., 1.);
    f.last = f.sway;
    f.sway = if k.pressed(Space) {
        0.08 * (4. * w.resource::<Time>().elapsed_secs()).sin()
    } else {
        0.
    };
    f.seed = f.seed.wrapping_add(1);
    f.normal_seed = f.seed;
    *w.resource_mut::<Frame>() = f;
    w.resource_scope(|w, rig: Mut<Rig>| rig.configure(w, f, reset, false, false));
}

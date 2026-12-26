//! Headless regression check using Bevy's actual prepasses and shadow maps.
mod meshlets;
use anyhow::{Result, ensure};
use bevy::{
    app::PluginsState,
    camera::{Hdr, RenderTarget, ScalingMode},
    core_pipeline::{
        Core3d, Core3dSystems,
        prepass::{
            DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass, ViewPrepassTextures,
        },
    },
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    log::{
        LogPlugin,
        tracing::{self},
        tracing_subscriber::layer::{Context, Layer},
    },
    pbr::{DefaultOpaqueRendererMethod, ShadowView, ViewLightEntities},
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderContext, RenderDevice, ViewQuery},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_lodlets::*;
use std::{fmt::Debug, sync::Mutex};
use wgpu::{self as w, BufferUsages as U};

const SIDE: u32 = 128;
#[derive(Resource, Clone)]
struct Probe {
    pipeline: w::ComputePipeline,
    output: w::Buffer,
    read: w::Buffer,
}
impl Probe {
    fn new(d: &w::Device) -> Self {
        let module = d.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("probe"),
            source: w::ShaderSource::Wgsl(include_str!("read.wgsl").into()),
        });
        let pipeline = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            module: &module,
            entry_point: Some("read_frame"),
            label: None,
            layout: None,
            compilation_options: default(),
            cache: None,
        });
        let buffer = |usage| {
            d.create_buffer(&w::BufferDescriptor {
                label: Some("probe"),
                size: (SIDE * SIDE * 64) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            pipeline,
            output: buffer(U::STORAGE | U::COPY_SRC),
            read: buffer(U::MAP_READ | U::COPY_DST),
        }
    }
    /// Reads every pixel bit for bit, normalizing −0 to +0 in motion vectors.
    /// NVIDIA's Vulkan driver can return either sign for identical inputs.
    fn raw(&self, d: &w::Device) -> Result<Vec<[u32; 16]>> {
        let mut pixels = read_words(d, &self.read)?;
        for motion in pixels.iter_mut().flat_map(|p| &mut p[1..3]) {
            if *motion == (-0f32).to_bits() {
                *motion = 0;
            }
        }
        Ok(pixels)
    }
}

fn read_words(d: &w::Device, buffer: &w::Buffer) -> Result<Vec<[u32; 16]>> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(w::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    d.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    let frame = bytemuck::cast_slice(&buffer.slice(..).get_mapped_range()?).to_vec();
    buffer.unmap();
    Ok(frame)
}

/// Index of the shadow map to read. Zero selects the one covering the nearest distance range.
#[derive(Resource, Default)]
struct ReadShadow(usize);

fn capture(
    camera: ViewQuery<(&ViewLightEntities, &ViewPrepassTextures)>,
    shadows: Query<&ShadowView>,
    d: Res<RenderDevice>,
    (probe, pick): (Res<Probe>, Res<ReadShadow>),
    mut ctx: RenderContext,
) {
    let (lights, pre) = camera.into_inner();
    // One check removes this prepass for a moment.
    let Some(normal) = pre.normal_view() else {
        return;
    };
    let mut shadows = lights.lights.iter().filter_map(|&e| shadows.get(e).ok());
    let Some(shadow) = shadows.nth(pick.0) else {
        return;
    };
    let textures: [&w::TextureView; 5] = [
        pre.depth_only_view().unwrap(),
        pre.motion_vectors_view().unwrap(),
        &pre.deferred_lighting_pass_id
            .as_ref()
            .unwrap()
            .texture
            .default_view,
        pre.deferred_view().unwrap(),
        shadow
            .depth_attachment
            .depth_stencil_views
            .depth_only_view()
            .unwrap(),
    ];
    let mut entries: Vec<_> = textures
        .into_iter()
        .enumerate()
        .map(|(i, t)| w::BindGroupEntry {
            binding: i as u32,
            resource: w::BindingResource::TextureView(t),
        })
        .collect();
    entries.push(w::BindGroupEntry {
        binding: 5,
        resource: probe.output.as_entire_binding(),
    });
    entries.push(w::BindGroupEntry {
        binding: 6,
        resource: w::BindingResource::TextureView(normal),
    });
    let group = d.wgpu_device().create_bind_group(&w::BindGroupDescriptor {
        label: Some("probe"),
        layout: &probe.pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let e = ctx.command_encoder();
    {
        let mut pass = e.begin_compute_pass(&default());
        pass.set_pipeline(&probe.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(SIDE / 8, SIDE / 8, 1);
    }
    e.copy_buffer_to_buffer(&probe.output, 0, &probe.read, 0, probe.read.size());
}

/// Error messages logged since the last call to [`Errors::take`].
struct Errors;

static ERRORS: Mutex<Vec<String>> = Mutex::new(vec![]);

impl Errors {
    fn take() -> Vec<String> {
        std::mem::take(&mut ERRORS.lock().unwrap())
    }
}

impl<S: tracing::Subscriber> Layer<S> for Errors {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        struct Text(String);
        impl tracing::field::Visit for Text {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn Debug) {
                if field.name() == "message" {
                    self.0 = format!("{value:?}");
                }
            }
        }
        if *event.metadata().level() == tracing::Level::ERROR {
            let mut text = Text(String::new());
            event.record(&mut text);
            ERRORS.lock().unwrap().push(text.0);
        }
    }
}

/// Whether to run a part of the checks. Set `CHECK_PARTS` to a comma-separated list to run
/// only some: `surfaces`, `voxels`, `looks`, `custom`, `joined`, `streamed`, `small`, `far`,
/// `quality`, `hidden`, `moves`, `colors` and `reload`.
fn wanted(part: &str) -> bool {
    let parts = std::env::var("CHECK_PARTS");
    parts.map_or(true, |parts| parts.split(',').any(|own| own == part))
}

fn main() -> Result<()> {
    let mut app = App::new();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins(
            DefaultPlugins
                .set(RenderPlugin {
                    synchronous_pipeline_compilation: true,
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .set(LogPlugin {
                    custom_layer: |_| Some(Box::new(Errors)),
                    ..default()
                })
                .disable::<PipelinedRenderingPlugin>()
                .disable::<WinitPlugin>(),
        )
        .add_plugins(LodletsPlugin);
    meshlets::custom::install(&mut app);
    if wanted("colors") {
        meshlets::hooks::install(&mut app);
    }
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let d = app.world().resource::<RenderDevice>().clone();
    let probe = Probe::new(d.wgpu_device());
    app.sub_app_mut(RenderApp)
        .insert_resource(probe.clone())
        .init_resource::<ReadShadow>()
        .add_systems(
            Core3d,
            capture
                .after(Core3dSystems::MainPass)
                .before(Core3dSystems::EarlyPostProcess),
        );
    let world = app.world_mut();
    world.insert_resource(DirectionalLightShadowMap {
        size: SIDE as usize,
    });
    // Most checks expect shadows to switch to voxels with the camera. Use a low threshold so only
    // very small voxels can cast shadows sooner.
    let mut quality = LodQuality::HIGH;
    quality.view.shadow_switch = 0.25;
    world.insert_resource(quality);
    world.insert_resource(LodDrawSettings {
        sampling: LodSampling::Screen,
        shadow_cache: ShadowCache::Off,
        ..default()
    });
    let target = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            SIDE,
            SIDE,
            w::TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let camera = world
        .spawn((
            Camera3d::default(),
            Hdr,
            Msaa::Off,
            RenderTarget::Image(target.into()),
            DepthPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            NormalPrepass,
            Projection::Orthographic(OrthographicProjection {
                scaling_mode: ScalingMode::Fixed {
                    width: 1.,
                    height: 1.,
                },
                near: 0.01,
                far: 12.,
                ..OrthographicProjection::default_3d()
            }),
            Transform::from_xyz(0., 0., 5.),
        ))
        .id();
    // The shadow map fits closely around what the camera sees.
    world.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.5, 0.5, 1.).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 1,
            maximum_distance: 2.5,
            minimum_distance: 0.01,
            ..default()
        }
        .build(),
    ));
    meshlets::verify(&mut app, camera, &probe)
}

// Independent reference for the integer mask used by both shader paths.
fn owns(i: u32, tag: u32, phase: u32) -> bool {
    let (x, y) = (i % SIDE, i / SIDE);
    let key = (x / 8 + 65537 * (y / 8)) ^ ((tag & 65534).wrapping_mul(0xda3e39cb));
    let state = key.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
    let rank = ((word ^ (word >> 22))
        .wrapping_add(49497 * x + 37373 * y)
        .wrapping_add(phase.wrapping_mul(25033)))
        & 65535;
    rank < (tag >> 16)
}

//! Headless regression check using Bevy's actual prepasses and shadow maps.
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
use bevy_voxlets::*;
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
                size: (SIDE * SIDE * 32) as u64,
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
    fn pixels(&self, d: &w::Device) -> Result<Vec<[f32; 8]>> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.read.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        d.poll(w::PollType::wait_indefinitely())?;
        rx.recv()??;
        let frame = bytemuck::cast_slice(&self.read.slice(..).get_mapped_range()?).to_vec();
        self.read.unmap();
        Ok(frame)
    }
}
fn capture(
    camera: ViewQuery<(&ViewLightEntities, &ViewPrepassTextures)>,
    shadows: Query<&ShadowView>,
    d: Res<RenderDevice>,
    probe: Res<Probe>,
    mut ctx: RenderContext,
) {
    let (lights, pre) = camera.into_inner();
    let Some(shadow) = lights.lights.iter().find_map(|&e| shadows.get(e).ok()) else {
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
fn slab() -> VoxletAsset {
    let g = Grid {
        lower: [-0.5; 3].into(),
        edge: 1.,
        dims: [4; 3].into(),
    };
    let packed = [
        0x00ff00,
        0x3c00,
        0x3c000000,
        0x3c000000,
        std::f32::consts::LN_2.to_bits(),
        0,
    ];
    let l = Level::pack(g, Fit::Scalar, [(0, packed)]).unwrap();
    Voxels::new([0; 32], vec![l]).unwrap().into()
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
                .disable::<PipelinedRenderingPlugin>()
                .disable::<WinitPlugin>(),
        )
        .add_plugins(VoxletsPlugin);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let d = app.world().resource::<RenderDevice>().clone();
    let probe = Probe::new(d.wgpu_device());
    app.sub_app_mut(RenderApp)
        .insert_resource(probe.clone())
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
    world.resource_mut::<VoxletSettings>().temporal_sampling = false;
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
    world.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.5, 0.5, 1.).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 1,
            maximum_distance: 10.,
            minimum_distance: 0.01,
            ..default()
        }
        .build(),
    ));
    let asset = world.resource_mut::<Assets<VoxletAsset>>().add(slab());
    let spawn = |world: &mut World, seed, z| {
        let mut instance = Voxlet::new(asset.clone());
        instance.seed = Some(seed);
        world.spawn((instance, Transform::from_xyz(0., 0., z))).id()
    };
    let a = spawn(world, 73, 0.);
    for _ in 0..5 {
        app.update();
    }
    let read = || probe.pixels(d.wgpu_device());
    let sky = |f: &[[f32; 8]]| f.iter().filter(|p| p[0] == 0.).count() as f32 / f.len() as f32;
    let first = read()?;
    let b = spawn(app.world_mut(), 41, -1.4);
    app.update();
    let both = read()?;
    let stats = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
    println!(
        "sky {:.4} → {:.4}, shadow texels {}, {stats:?}",
        sky(&first),
        sky(&both),
        both.iter().filter(|p| p[4] > 0.).count()
    );
    ensure!(
        (sky(&first) - 0.50).abs() < 0.02 && (sky(&both) - 0.25).abs() < 0.02,
        "unexpected coverage"
    );
    ensure!(stats.assets == 1 && stats.instances == 2 && stats.resident_levels == 1);
    ensure!(both.iter().any(|p| p[4] > 0.), "empty shadow");
    for (near, combined) in first.iter().zip(&both) {
        if near[0] > 0. {
            ensure!(
                near[0] == combined[0],
                "rear instance replaced a nearer hit"
            );
        }
        if combined[0] > 0. {
            ensure!(
                combined[3] == 1. && combined[5] == 4. && combined[7] > 0.9,
                "deferred material mismatch"
            );
        }
    }
    app.world_mut().despawn(a);
    app.world_mut().despawn(b);
    let rear = spawn(app.world_mut(), 41, -1.4);
    let c = spawn(app.world_mut(), 73, 0.);
    app.update();
    let reversed = read()?;
    ensure!(
        reversed
            .iter()
            .zip(&both)
            .all(|(x, y)| x[0] == y[0] && x[4] == y[4]),
        "order-dependent depth"
    );
    app.world_mut()
        .get_mut::<Transform>(c)
        .unwrap()
        .translation
        .x = 0.125;
    app.update();
    let moved = read()?;
    let moving = moved
        .iter()
        .filter(|p| (p[1] - 0.125).abs() < 0.001)
        .count();
    ensure!(
        moving > 6000 && moving < 8200,
        "incorrect motion vector count {moving}"
    );
    println!("Order invariant, {moving} moving foreground hits.");
    // Scale local depth and mirror X. An orthographic ray still traverses one
    // full local cell, so the expected sky fraction stays exactly 2^-N.
    app.world_mut()
        .get_mut::<Transform>(c)
        .unwrap()
        .translation
        .x = 0.;
    let mut extra = vec![];
    for i in 2..9 {
        let id = spawn(app.world_mut(), 3001 + i, -0.32 * i as f32);
        app.world_mut().get_mut::<Transform>(id).unwrap().scale =
            Vec3::new(-1., 1., 0.5 + 0.1 * i as f32);
        extra.push(id);
        if i == 3 || i == 8 {
            app.update();
            let measured = sky(&read()?);
            println!("{} layers leave {:.4} sky", i + 1, measured);
            ensure!(
                (measured - 0.5f32.powi(i as i32 + 1)).abs() < if i == 3 { 0.01 } else { 0.002 }
            );
        }
    }
    for id in extra.into_iter().chain([rear]) {
        app.world_mut().despawn(id);
    }
    // An ordinary opaque mesh must occlude all sampled hits behind it.
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::new(0.25, 1., 0.1));
    let paint = app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(1., 0., 0.),
            ..default()
        });
    let pole = app
        .world_mut()
        .spawn((
            Mesh3d(mesh),
            MeshMaterial3d(paint),
            Transform::from_xyz(0., 0., 2.),
        ))
        .id();
    for _ in 0..3 {
        app.update();
    }
    let front = read()?;
    for (i, p) in front.iter().enumerate() {
        if (49..79).contains(&(i % SIDE as usize)) {
            ensure!(
                p[0] > 0.7 && p[6] > 0.95,
                "foreground pole lost depth or material {p:?}"
            );
        }
    }
    // The near hook owns only this sibling. Make both sides of the handoff
    // visible in the counters, including the no-resident-asset fallback.
    app.world_mut()
        .entity_mut(c)
        .insert(NearFoliage::new(camera, pole, 100.));
    app.update();
    let stats = |app: &App| *app.sub_app(RenderApp).world().resource::<VoxletStats>();
    ensure!(
        stats(&app).instances == 0
            && *app.world().get::<Visibility>(pole).unwrap() != Visibility::Hidden
    );
    app.world_mut()
        .get_mut::<NearFoliage>(c)
        .unwrap()
        .switch_pixels = 2000.;
    app.update();
    ensure!(
        stats(&app).instances == 1
            && *app.world().get::<Visibility>(pole).unwrap() == Visibility::Hidden
    );
    app.world_mut().get_mut::<Voxlet>(c).unwrap().asset = Handle::default();
    app.update();
    ensure!(
        stats(&app).resident_levels == 0
            && *app.world().get::<Visibility>(pole).unwrap() != Visibility::Hidden
    );
    println!("Foreground mesh, near handoff and unloaded asset fallback passed.");
    // Hold a fine level back, then admit and evict it without a visible gap.
    let old_asset = slab();
    let fine = old_asset.data().levels()[0].clone();
    let coarse = Level::pack(
        Grid {
            edge: 2.,
            ..fine.grid()
        },
        Fit::Scalar,
        [(
            0,
            [
                0x00ff00,
                0x3c00,
                0x3c000000,
                0x3c000000,
                0.5f32.to_bits(),
                0,
            ],
        )],
    )?;
    let lod = VoxletAsset::from(Voxels::new([9; 32], vec![fine, coarse])?);
    let lod = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(lod);
    app.world_mut().get_mut::<Voxlet>(c).unwrap().asset = lod;
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .upload_bytes_per_frame = 0;
    app.update();
    ensure!(
        stats(&app).resident_levels == 1
            && stats(&app).fallback_instances >= 1
            && stats(&app).missing_instances == 0
    );
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .upload_bytes_per_frame = 64;
    app.update();
    ensure!(stats(&app).resident_levels == 2 && stats(&app).fallback_instances == 0);
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .resident_bytes = 32;
    app.update();
    ensure!(
        stats(&app).resident_bytes == 32
            && stats(&app).fallback_instances >= 1
            && stats(&app).uploaded_bytes == 0
    );
    ensure!(sky(&read()?) < 0.8, "eviction left a hole");
    println!("Cold start, upload deferral, refinement and pressure eviction passed.");
    app.world_mut().entity_mut(camera).remove::<NormalPrepass>();
    app.update();
    ensure!(
        stats(&app).instances == 0
            && *app.world().get::<Visibility>(pole).unwrap() != Visibility::Hidden,
        "incompatible camera lost its near foliage"
    );
    println!("Missing camera prepass preserves the near draw.");
    Ok(())
}

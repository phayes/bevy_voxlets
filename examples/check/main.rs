//! Headless regression check using Bevy's actual prepasses and shadow maps.
mod lifecycle;
#[cfg(feature = "bake")]
mod materials;
#[cfg(all(feature = "bake", feature = "models"))]
mod meshlets;
#[cfg(feature = "bake")]
#[path = "../common/objects.rs"]
mod objects;
mod passes;
mod streaming;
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
use passes::check_passes;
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
    fn pixels(&self, d: &w::Device) -> Result<Vec<[f32; 8]>> {
        Ok(self
            .raw(d)?
            .into_iter()
            .map(|p| std::array::from_fn(|i| f32::from_bits(p[i])))
            .collect())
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
fn capture(
    camera: ViewQuery<(&ViewLightEntities, &ViewPrepassTextures)>,
    shadows: Query<&ShadowView>,
    d: Res<RenderDevice>,
    probe: Res<Probe>,
    mut ctx: RenderContext,
) {
    let (lights, pre) = camera.into_inner();
    // The final compatibility check deliberately removes this prepass.
    let Some(normal) = pre.normal_view() else {
        return;
    };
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
    let parent = Level::pack(voxlets::cluster_grid(g), Fit::Scalar, [(0, packed)]).unwrap();
    Voxels::exact([0; 16], vec![l, parent]).unwrap().into()
}
// Two 50% sheets. The near sheet changes from green to red only in
// cheap clusters. The rear sheet stays fine and uses a separate colour.
// Calibrated and fine hits spend the same total optical depth per layer.
fn stacked() -> Result<VoxletAsset> {
    let grid = Grid {
        lower: Vec3::splat(-0.5),
        edge: 1. / 128.,
        dims: UVec3::new(128, 128, 16),
    };
    let coarse = voxlets::cluster_grid(grid);
    let field = |g: Grid, far, near, colour| {
        let cells = (0..g.cells()).filter_map(|i| {
            let z = g.coords(i).z;
            if z != far && z != near {
                return None;
            }
            let rgb = if z == near { colour } else { 0xff0000 };
            Some((
                i,
                [
                    rgb,
                    0x3c00,
                    0x3c000000,
                    0x3c000000,
                    (std::f32::consts::LN_2 / g.edge).to_bits(),
                    0,
                ],
            ))
        });
        Level::pack(g, Fit::Scalar, cells)
    };
    let fine = field(grid, 5, 13, 0x00ff00)?;
    let costs = (0..coarse.cells() / 64)
        .map(|i| {
            let c = coarse.coords(i * 64);
            // A zero-cost cluster must also stay fine at zero tolerance.
            if c.z == 4 && c.x < 32 {
                if c.y < 32 { 0.02 } else { 0. }
            } else {
                f32::MAX
            }
        })
        .collect();
    let root = voxlets::cluster_grid(coarse);
    // No ordinary adjacent substitution into the last level. The independent
    // hierarchy test below supplies its own direct error for that level.
    Ok(Voxels::from_calibrated(
        [1; 16],
        vec![
            fine,
            field(coarse, 2, 6, 0x0000ff)?,
            field(root, 1, 3, 0x00ffff)?,
        ],
        vec![costs, vec![f32::MAX; root.cells() as usize / 64]],
    )?
    .into())
}

fn select(app: &mut App, method: VoxletTraversal, clip: bool) {
    let mut settings = app.world_mut().resource_mut::<VoxletSettings>();
    settings.traversal = method;
    settings.shadow_traversal = method;
    settings.opaque_depth_clipping = clip;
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
/// only some: `materials`, `surfaces`, `looks`, `custom`, `joined`, `small`, `far`, `quality`,
/// `hidden`, `moves`, `colors`, `reload`, `lifecycle`, `streaming` and `voxlets`.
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
    #[cfg(all(feature = "bake", feature = "models"))]
    {
        meshlets::custom::install(&mut app);
        if wanted("colors") {
            meshlets::hooks::install(&mut app);
        }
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
    world.resource_mut::<VoxletSettings>().shadow_cache = ShadowCache::Off;
    world.resource_mut::<VoxletSettings>().sampling = VoxletSampling::Temporal;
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
    #[cfg(feature = "bake")]
    if wanted("materials") {
        materials::verify(&mut app, camera, &probe)?;
    }
    #[cfg(all(feature = "bake", feature = "models"))]
    meshlets::verify(&mut app, camera, &probe)?;
    if wanted("lifecycle") {
        lifecycle::verify(&mut app, &probe)?;
    }
    if wanted("streaming") {
        streaming::verify(&mut app, &probe)?;
    }
    if !wanted("voxlets") {
        return Ok(());
    }
    let world = app.world_mut();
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
    let mut indexed = vec![VoxletTraversal::TileLists];
    if d.wgpu_device()
        .features()
        .contains(w::Features::EXPERIMENTAL_RAY_QUERY)
    {
        indexed.push(VoxletTraversal::RayQuery);
    } else {
        println!("Skipping native query checks on this device.");
    }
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
    ensure!(stats.assets == 1 && stats.instances == 2 && stats.resident_levels == 2);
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
                combined[3] == 1. && combined[5] == 6. && combined[7] > 0.9,
                "deferred material mismatch"
            );
        }
    }
    // No TAA on this orthographic camera. Panning by eight physical
    // pixels must translate each object's optical sample by eight pixels.
    {
        let mut s = app.world_mut().resource_mut::<VoxletSettings>();
        s.temporal_sampling = true;
        s.sampling = VoxletSampling::Auto;
    }
    app.update();
    let anchored = read()?;
    app.world_mut()
        .get_mut::<Transform>(camera)
        .unwrap()
        .translation
        .x += 8. / SIDE as f32;
    app.update();
    let pan = read()?;
    for (before, after) in anchored
        .as_chunks::<{ SIDE as usize }>()
        .0
        .iter()
        .zip(pan.as_chunks::<{ SIDE as usize }>().0.iter())
    {
        for (a, b) in before[8..].iter().zip(after) {
            ensure!(
                a[0] == b[0],
                "static optical sample changed on an integral pan"
            );
        }
    }
    app.world_mut()
        .get_mut::<Transform>(camera)
        .unwrap()
        .translation
        .x = 0.;
    {
        let mut s = app.world_mut().resource_mut::<VoxletSettings>();
        s.temporal_sampling = false;
        s.sampling = VoxletSampling::Temporal;
        s.shadow_cache = ShadowCache::Auto;
    }
    let status = |app: &App| *app.sub_app(RenderApp).world().resource::<VoxletStats>();
    for method in [VoxletTraversal::PerInstance, VoxletTraversal::TileLists] {
        select(&mut app, method, true);
        app.update();
        let fresh = read()?;
        for _ in 0..2 {
            app.update();
        }
        let state = status(&app);
        ensure!(
            state.cached_shadow_views == 1
                && state.shadow_cache_bytes == 4 * (SIDE * SIDE) as usize,
            "layer not reused {state:?}"
        );
        ensure!(
            read()?.iter().zip(&fresh).all(|(x, y)| x[4] == y[4]),
            "cached depth changed a sample on {method:?}"
        );
        // Same handle and dimensions, new field allocation.
        app.world_mut()
            .resource_mut::<Assets<VoxletAsset>>()
            .insert(asset.id(), slab())
            .unwrap();
        app.update();
        ensure!(status(&app).cached_shadow_views == 0);
        app.update();
        app.update();
        ensure!(status(&app).cached_shadow_views == 1);
        app.world_mut().get_mut::<Voxlet>(b).unwrap().cast_shadows = false;
        app.update();
        ensure!(status(&app).cached_shadow_views == 0);
        let removed = read()?;
        ensure!(
            removed
                .iter()
                .zip(&first)
                .all(|(x, y)| (x[4] == 0.) == (y[4] == 0.)),
            "stale removed caster"
        );
        app.world_mut().get_mut::<Voxlet>(b).unwrap().cast_shadows = true;
    }
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .shadow_lod_bias = 8.;
    app.update();
    let state = status(&app);
    ensure!(
        state.shadow_level == Some(1) && state.camera_level == Some(0),
        "biased {state:?}"
    );
    {
        let mut s = app.world_mut().resource_mut::<VoxletSettings>();
        s.shadow_lod_bias = 0.;
        s.shadow_cache = ShadowCache::Off;
    }
    // Exercise the inline boundary, the shared spill pool and then
    // the same-frame fallback. Both existing slabs are also visible.
    let inline = voxlets::tiles::INLINE as usize;
    let camera_bins = voxlets::tiles::Layout::Linked
        .camera(SIDE, SIDE, u64::MAX)
        .unwrap();
    let tiles = u64::from(SIDE.div_ceil(voxlets::tiles::TILE)).pow(2);
    let pool = ((camera_bins.bytes - camera_bins.clear_bytes) / 8 / tiles) as usize;
    let mut dense = vec![];
    for n in [inline - 2, inline + 1, inline + pool + 16] {
        while dense.len() < n {
            let j = dense.len() as u32;
            dense.push(spawn(app.world_mut(), 4000 + j, 0.02 * j as f32));
        }
        select(&mut app, VoxletTraversal::PerInstance, true);
        app.update();
        let expected = read()?;
        select(&mut app, VoxletTraversal::TileLists, true);
        app.update();
        ensure!(status(&app).indexed_views == 2);
        ensure!(
            read()?
                .iter()
                .zip(&expected)
                .all(|(x, y)| x[..4] == y[..4] && x[5..] == y[5..]),
            "tile spill or overflow lost a hit at {n} copies"
        );
        check_passes(&mut app, &probe, true, &[7])?;
    }
    for id in dense {
        app.world_mut().despawn(id);
    }
    passes::check_automatic_split(&mut app, &probe)?;
    println!("Anchored pan, cached shadows, independent light LOD and GPU list overflow passed.");
    for m in indexed.iter().copied().chain([VoxletTraversal::Auto]) {
        select(&mut app, m, true);
        for sparse in [false, true] {
            let mut settings = app.world_mut().resource_mut::<VoxletSettings>();
            settings.encoding = VoxletEncoding::Lossless;
            settings.sparse_directory = sparse;
            app.update();
            let state = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
            ensure!(state.packed_bytes == 0 && state.index_fallback_views == 0);
            if m != VoxletTraversal::Auto {
                ensure!(state.indexed_views > 0 && state.shared_bytes > 0);
            }
            ensure!(
                read()? == both,
                "lossless constant {m:?} changed a slab attachment"
            );
        }
    }
    {
        let mut settings = app.world_mut().resource_mut::<VoxletSettings>();
        settings.encoding = VoxletEncoding::Original;
        settings.sparse_directory = false;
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
    // A non-uniform parent times a rotated child introduces shear.
    // Keep the projected shape fixed while comparing all depth, deferred
    // and velocity samples. Nine boxes interleave and include mirrors.
    let parent = app
        .world_mut()
        .spawn(Transform::from_scale(Vec3::new(1.15, 0.93, 0.7)))
        .id();
    app.world_mut().entity_mut(extra[0]).insert(ChildOf(parent));
    app.world_mut()
        .get_mut::<Transform>(extra[0])
        .unwrap()
        .rotation = Quat::from_rotation_y(0.31);
    app.update();
    app.update();
    let overlap = read()?;
    for clip in [true, false] {
        check_passes(&mut app, &probe, clip, &[1, 2, 3, 4, 5, 6, 7])?;
    }
    let cuts = VoxletTraversal::Cuts;
    let policies = indexed
        .iter()
        .flat_map(|&m| [(m, m), (cuts, m), (m, cuts)])
        .chain([(cuts, cuts)]);
    for (camera, shadow) in policies {
        for clip in [true, false] {
            select(&mut app, camera, clip);
            app.world_mut()
                .resource_mut::<VoxletSettings>()
                .shadow_traversal = shadow;
            app.update();
            let stats = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
            let cut_views = usize::from(camera == cuts) + usize::from(shadow == cuts);
            ensure!(
                stats.indexed_views == 2 - cut_views
                    && stats.index_fallback_views == 0
                    && (stats.cut_bands.iter().sum::<usize>() > 0) == (cut_views > 0),
                "{camera:?}/{shadow:?} unexpectedly fell back {stats:?}"
            );
            let data = read()?;
            let changed = data.iter().zip(&overlap).filter(|(a, b)| a != b).count();
            let worst: [f32; 8] = std::array::from_fn(|i| {
                data.iter()
                    .zip(&overlap)
                    .map(|(a, b)| (a[i] - b[i]).abs())
                    .fold(0f32, f32::max)
            });
            println!(
                "{camera:?}/{shadow:?} nine overlapping layers, shear, clip={clip}, {changed} differences, maximum by channel {worst:?}"
            );
            for (a, b) in data.iter().zip(&overlap) {
                for k in 0..8 {
                    let depth = matches!(k, 0 | 4);
                    ensure!(
                        a[k] == b[k]
                            || (depth
                                && a[k] > 0.
                                && b[k] > 0.
                                && (a[k] - b[k]).abs() <= 2. * f32::EPSILON),
                        "{camera:?}/{shadow:?} changed sample {a:?} vs {b:?}"
                    );
                }
            }
        }
    }
    select(&mut app, VoxletTraversal::Auto, true);
    for id in extra.into_iter().chain([rear, parent]) {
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
    // Slide a narrow foreground pole in front of, through, and behind
    // the field. Settle its velocity before comparing all attachments.
    for (x, z) in [(0., 4.), (-0.037, 0.1), (0.28, -1.)] {
        app.world_mut()
            .get_mut::<Transform>(pole)
            .unwrap()
            .translation = Vec3::new(x, 0., z);
        app.update();
        app.update();
        let expected = read()?;
        for clip in [true, false] {
            check_passes(&mut app, &probe, clip, &[1, 6, 7])?;
        }
        for method in indexed
            .iter()
            .copied()
            .chain([VoxletTraversal::Cuts, VoxletTraversal::PerInstance])
        {
            select(&mut app, method, true);
            app.update();
            ensure!(
                read()? == expected,
                "{method:?} changed foreground or shadow at {x}, {z}"
            );
        }
        select(&mut app, VoxletTraversal::Auto, false);
        app.update();
        ensure!(
            read()? == expected,
            "opaque clipping changed foreground or shadow"
        );
        select(&mut app, VoxletTraversal::Auto, true);
    }
    app.world_mut()
        .get_mut::<Transform>(pole)
        .unwrap()
        .translation = Vec3::new(0., 0., 2.);
    println!("Depth clipping matches all foreground and shadow samples.");
    // Match every pixel to its actual endpoint, including through holes.
    app.world_mut().entity_mut(pole).insert(Visibility::Hidden);
    // Give each of 64 bricks one opaque cell at a different bit position.
    // Looking through both Z faces exercises all octants, including rays
    // that cross the empty half of a brick before reaching its only hit.
    let grid = Grid {
        lower: Vec3::new(-0.5, -0.5, -0.0625),
        edge: 1. / 32.,
        dims: UVec3::new(32, 32, 4),
    };
    let opaque = [
        0x00ff00,
        0x3c00,
        0x3c000000,
        0x3c000000,
        1024f32.to_bits(),
        0,
    ];
    let cells = (0..64).map(|bit| (64 * bit + bit, opaque));
    let level = Level::pack(grid, Fit::Scalar, cells)?;
    let sparse = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(VoxletAsset::from(Voxels::exact([2; 16], vec![level])?));
    app.world_mut().get_mut::<Voxlet>(c).unwrap().asset = sparse;
    for sign in [-1., 1.] {
        app.world_mut().get_mut::<Transform>(c).unwrap().scale.z = sign;
        check_passes(&mut app, &probe, true, &[1, 6, 7])?;
        app.update();
        for (i, pixel) in read()?.iter().enumerate() {
            let x = (i as u32 % SIDE) * 32 / SIDE;
            let y = (SIDE - 1 - i as u32 / SIDE) * 32 / SIDE;
            let bit = x / 4 + 8 * (y / 4);
            let hit = x % 4 == bit % 4 && y % 4 == (bit / 4) % 4;
            ensure!(
                (pixel[0] > 0.) == hit,
                "brick bit {bit} at {x},{y}, Z scale {sign}"
            );
        }
    }
    passes::check_projection(&mut app, &probe, camera, c, opaque)?;
    let sheets = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(stacked()?);
    // Force the same base mip for both light and camera endpoints.
    let previous_error = app.world().get::<Voxlet>(c).unwrap().pixel_error;
    app.world_mut().get_mut::<Voxlet>(c).unwrap().pixel_error = 0.01;
    app.world_mut().get_mut::<Voxlet>(c).unwrap().asset = sheets;
    app.update();
    let full = read()?;
    select(&mut app, VoxletTraversal::Cuts, true);
    for tolerance in [0., 0.05] {
        app.world_mut()
            .resource_mut::<VoxletSettings>()
            .cut_tolerance = tolerance;
        app.update();
        let label = format!("Cuts {tolerance}");
        let data = read()?;
        ensure!(
            (sky(&data) - 0.25).abs() < 0.025,
            "{label} lost the two-layer gaps: {}",
            sky(&data)
        );
        let mixed = tolerance > 0.;
        if !mixed {
            ensure!(
                data == full,
                "zero-tolerance cuts changed the unmodified mip"
            );
        }
        let mut red = 0;
        let mut green = 0;
        for (i, (p, b)) in data.iter().zip(&full).enumerate() {
            let coarse = mixed && (i as u32 % SIDE) < SIDE / 2;
            let front = p[6] > 0.9 || p[7] > 0.9;
            if front {
                ensure!(
                    (p[6] > 0.9) == coarse,
                    "{label} incorrect cut payload at {i}"
                );
                if coarse {
                    red += 1;
                } else {
                    green += 1;
                }
            }
            ensure!(
                (p[0] > 0.) == (b[0] > 0.) && (coarse || p[0] == b[0]),
                "local LOD seam at {i}"
            );
            if p[0] > 0. {
                let z = 5. - (12. - p[0] * (12. - 0.01));
                let local = (z + 0.5) * 128.;
                let (lo, hi) = if coarse && front {
                    (12., 14.)
                } else if front {
                    (13., 14.)
                } else {
                    (5., 6.)
                };
                ensure!(
                    (lo - 0.001..=hi + 0.001).contains(&local),
                    "{label} hit outside the accepted cell {local}"
                );
            }
        }
        ensure!(
            (7750..8650).contains(&(red + green)),
            "{label} wrong first-hit distribution {red}/{green}"
        );
        if mixed {
            ensure!((3800..4400).contains(&red), "coarse region never selected");
        }
        println!(
            "{label} leaves {:.4} sky, {green} fine and {red} coarse foreground hits.",
            sky(&data)
        );
    }
    let reference = read()?;
    for mode in [VoxletTraversal::Cuts, VoxletTraversal::Auto] {
        select(&mut app, mode, true);
        let expected = if mode == VoxletTraversal::Cuts {
            &reference
        } else {
            &full
        };
        for format in [
            VoxletEncoding::Lossless,
            VoxletEncoding::HalfRate,
            VoxletEncoding::Normals8,
            VoxletEncoding::Compact,
        ] {
            let mut flat = None;
            for sparse in [false, true] {
                let mut settings = app.world_mut().resource_mut::<VoxletSettings>();
                settings.encoding = format;
                settings.sparse_directory = sparse;
                app.update();
                let pixels = read()?;
                if let Some(f) = &flat {
                    ensure!(&pixels == f, "grouped {mode:?} {format:?} changed a hit");
                }
                let different = pixels
                    .iter()
                    .zip(expected)
                    .filter(|(a, b)| (a[0] > 0.) != (b[0] > 0.))
                    .count();
                ensure!(
                    different <= pixels.len() / 1000,
                    "{format:?} changed {different} first hits"
                );
                if format == VoxletEncoding::Lossless {
                    ensure!(
                        &pixels == expected,
                        "{mode:?} lossless mismatch {:?}",
                        pixels.iter().zip(expected).find(|(a, b)| a != b)
                    );
                }
                flat = Some(pixels);
            }
        }
    }
    {
        let mut s = app.world_mut().resource_mut::<VoxletSettings>();
        s.encoding = VoxletEncoding::Original;
        s.sparse_directory = false;
    }
    println!("Compressed fields agree across directories, parent substitutions and indexed views.");
    select(&mut app, VoxletTraversal::Auto, true);
    #[cfg(feature = "cut-study")]
    {
        let world = app.world();
        let sheets = world
            .resource::<Assets<VoxletAsset>>()
            .get(&world.get::<Voxlet>(c).unwrap().asset)
            .unwrap()
            .clone();
        let mut scores = vec![
            sheets.data().cluster(0).unwrap().1.to_vec(),
            sheets.data().cluster(1).unwrap().1.to_vec(),
        ];
        let install = |app: &mut App, policy, direct: &[Vec<f32>]| -> Result<()> {
            let plan = CutPlan::new(&sheets, policy, direct)?;
            app.sub_app_mut(RenderApp)
                .insert_resource(plan.upload(d.wgpu_device())?);
            app.update();
            Ok(())
        };
        for policy in [CutPolicy::Whole(0), CutPolicy::Hierarchy { error: 0. }] {
            install(&mut app, policy, &scores)?;
            let actual = read()?;
            ensure!(
                actual == full,
                "{policy:?} all-fine replay changed attachments {:?}",
                actual.iter().zip(&full).find(|(a, b)| a != b)
            );
        }
        for policy in [
            CutPolicy::Pair {
                level: 0,
                error: 0.05,
            },
            CutPolicy::Hierarchy { error: 0.05 },
        ] {
            install(&mut app, policy, &scores)?;
            let actual = read()?;
            ensure!(
                actual == reference,
                "{policy:?} pair replay changed attachments {:?}",
                actual.iter().zip(&reference).find(|(a, b)| a != b)
            );
        }
        install(&mut app, CutPolicy::Whole(2), &scores)?;
        let root = read()?;
        let g = sheets.data().levels()[2].grid();
        for (i, score) in scores[1].iter_mut().enumerate() {
            if g.coords(64 * i as u32).x < 8 {
                *score = 0.;
            }
        }
        install(&mut app, CutPolicy::Hierarchy { error: 0.05 }, &scores)?;
        let mixed = read()?;
        for (i, pixel) in mixed.iter().enumerate() {
            let target = if i % (SIDE as usize) < SIDE as usize / 4 {
                root[i]
            } else {
                reference[i]
            };
            ensure!(
                // The shadow map projects onto a different axis. Its
                // endpoints were checked above for both uniform and mixed cuts.
                pixel[..4] == target[..4] && pixel[5..] == target[5..],
                "three-level ownership at pixel {i}: {pixel:?} vs {target:?}"
            );
        }
        app.sub_app_mut(RenderApp)
            .world_mut()
            .remove_resource::<CutTrial>();
        println!("Hierarchy matches whole, pair and three-level ownership on both sheets.");
    }
    app.world_mut().get_mut::<Voxlet>(c).unwrap().pixel_error = previous_error;
    app.world_mut().get_mut::<Voxlet>(c).unwrap().asset = asset.clone();
    app.update();
    let original = *app.world().get::<Transform>(c).unwrap();
    *app.world_mut().get_mut::<Transform>(c).unwrap() = Transform::IDENTITY;
    let near = app
        .world_mut()
        .spawn((Transform::IDENTITY, Visibility::Inherited))
        .id();
    let shape = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::new(1.1, 1.1, 0.05));
    let material = app
        .world_mut()
        .resource_mut::<Assets<VoxletFadeMaterial>>()
        .add(VoxletFadeMaterial {
            base: StandardMaterial {
                base_color: Color::srgb(1., 0., 0.),
                ..default()
            },
            ..default()
        });
    let leaf = app
        .world_mut()
        .spawn((
            Mesh3d(shape),
            MeshMaterial3d(material),
            Transform::from_xyz(0., 0., 0.7),
            ChildOf(near),
        ))
        .id();
    let mut fade = VoxletHandoff::new(camera, near, 1.).with_fade(128.);
    fade.mode = HandoffMode::Mesh;
    app.world_mut().entity_mut(c).insert(fade);
    for _ in 0..8 {
        app.update();
    }
    let red = read()?;
    ensure!(red.iter().all(|p| p[6] > 0.95), "missing near material");
    app.world_mut().get_mut::<VoxletHandoff>(c).unwrap().mode = HandoffMode::Voxels;
    app.update();
    let far = read()?;
    ensure!((sky(&far) - 0.5).abs() < 0.02);
    let mut last = None;
    for offset in [-32., 0., 32., 0.] {
        {
            let mut pair = app.world_mut().get_mut::<VoxletHandoff>(c).unwrap();
            pair.mode = HandoffMode::Auto;
            pair.switch_pixels = pair.projected_pixels().unwrap() + offset;
        }
        app.update();
        let mixed = read()?;
        let share = app.world().get::<VoxletHandoff>(c).unwrap().voxel_share();
        let tag = app.world().get::<bevy::mesh::MeshTag>(leaf).unwrap().value;
        let mut shadow_far = 0;
        let mut shadow_near = 0;
        for (i, p) in mixed.iter().enumerate() {
            let expected = if owns(i as u32, tag, 0) {
                shadow_far += usize::from(far[i][4] != red[i][4]);
                far[i]
            } else {
                shadow_near += usize::from(far[i][4] != red[i][4]);
                red[i]
            };
            ensure!(
                p[0] == expected[0] && p[6] == expected[6],
                "wrong camera ownership at {i} {p:?} vs {expected:?}"
            );
            ensure!(
                p[4] == expected[4],
                "wrong shadow ownership at {i} {p:?} vs {expected:?}"
            );
        }
        ensure!(shadow_far > 0 && shadow_near > 0, "shadow fade untested");
        ensure!(
            (sky(&mixed) - 0.5 * share).abs() < 0.02,
            "coverage bias during handoff"
        );
        if offset == 0. {
            if let Some(prev) = last {
                ensure!(mixed == prev, "fade changed on reversal");
            }
            last = Some(mixed);
        }
    }
    check_passes(&mut app, &probe, true, &[1, 6, 7])?;
    // Animated coverage ownership must match the exact frame Bevy uses
    // in the mesh prepass. Shadows stay fixed for a static light.
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .temporal_sampling = true;
    let frozen = last.unwrap();
    for _ in 0..8 {
        app.update();
        let frame = app
            .sub_app(RenderApp)
            .world()
            .resource::<bevy::diagnostic::FrameCount>()
            .0;
        let tag = app.world().get::<bevy::mesh::MeshTag>(leaf).unwrap().value;
        let animated = read()?;
        for (i, p) in animated.iter().enumerate() {
            let far = owns(i as u32, tag, frame);
            ensure!((p[6] < 0.5) == far, "near mask out of phase");
            ensure!(p[4] == frozen[i][4], "stationary shadow flickered");
        }
        ensure!(
            (sky(&animated) - 0.25).abs() < 0.02,
            "temporal ownership disagreement"
        );
    }
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .temporal_sampling = false;
    // Move a parent while only the mesh is showing. On the first volume
    // frame the matrix history must still contain that prior world pose.
    app.world_mut().get_mut::<VoxletHandoff>(c).unwrap().mode = HandoffMode::Mesh;
    let parent = app
        .world_mut()
        .spawn((Transform::from_xyz(-0.125, 0., 0.), Visibility::Inherited))
        .id();
    for child in [near, c] {
        app.world_mut().entity_mut(child).insert(ChildOf(parent));
    }
    app.update();
    app.world_mut()
        .get_mut::<Transform>(parent)
        .unwrap()
        .translation = Vec3::ZERO;
    app.world_mut().get_mut::<VoxletHandoff>(c).unwrap().mode = HandoffMode::Voxels;
    app.update();
    let moved = read()?;
    ensure!(
        moved.iter().filter(|p| p[0] > 0.).count() > 7000
            && moved
                .iter()
                .all(|p| p[0] == 0. || (p[1] - 0.125).abs() < 0.001),
        "parent motion lost on first visible voxel frame"
    );
    // Replay the parent movement with both passes active.
    let saved = *app.world().resource::<VoxletSettings>();
    select(&mut app, VoxletTraversal::TileLists, true);
    app.insert_resource(VoxletPassExperiment {
        split_visibility: true,
        camera_masks: true,
        shadow_masks: true,
    });
    app.world_mut()
        .get_mut::<Transform>(parent)
        .unwrap()
        .translation
        .x = -0.125;
    app.world_mut().get_mut::<VoxletHandoff>(c).unwrap().mode = HandoffMode::Mesh;
    app.update();
    app.world_mut()
        .get_mut::<Transform>(parent)
        .unwrap()
        .translation
        .x = 0.;
    app.world_mut().get_mut::<VoxletHandoff>(c).unwrap().mode = HandoffMode::Voxels;
    app.update();
    ensure!(
        status(&app).visibility_bytes > 0 && read()? == moved,
        "split pass changed handoff motion"
    );
    app.insert_resource(saved);
    app.world_mut().remove_resource::<VoxletPassExperiment>();
    app.world_mut().entity_mut(c).remove::<ChildOf>();
    app.world_mut().despawn(parent);
    *app.world_mut().get_mut::<Transform>(c).unwrap() = original;
    println!("Complementary camera and shadow fades match both endpoints through a zoom reversal.");
    // The near hook owns only this sibling. Make both sides of the handoff
    // visible in the counters, including the no-resident-asset fallback.
    app.world_mut()
        .entity_mut(c)
        .insert(VoxletHandoff::new(camera, pole, 100.));
    app.update();
    let stats = |app: &App| *app.sub_app(RenderApp).world().resource::<VoxletStats>();
    ensure!(
        stats(&app).instances == 0
            && *app.world().get::<Visibility>(pole).unwrap() != Visibility::Hidden
    );
    app.world_mut()
        .get_mut::<VoxletHandoff>(c)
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
    let lod = VoxletAsset::from(Voxels::exact([9; 16], vec![fine, coarse])?);
    let lod = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(lod);
    app.world_mut().get_mut::<Voxlet>(c).unwrap().asset = lod;
    // The 128 px fine cell is below the threshold, while the 256 px
    // coarse replacement would switch the mesh back on if consulted.
    let mut by_voxel = VoxletHandoff::for_camera(camera, pole);
    by_voxel.switch_pixels = SIDE as f32 * 1.5;
    app.world_mut().entity_mut(c).insert(by_voxel);
    let check_handoff = |app: &App| {
        let pair = app.world().get::<VoxletHandoff>(c).unwrap();
        ensure!(
            !pair.showing_near() && pair.projected_voxel_pixels() == Some(SIDE as f32),
            "handoff changed with residency"
        );
        Ok::<_, anyhow::Error>(())
    };
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .upload_bytes_per_frame = 0;
    app.update();
    check_handoff(&app)?;
    ensure!(
        stats(&app).resident_levels == 1
            && stats(&app).fallback_instances >= 1
            && stats(&app).missing_instances == 0
    );
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .upload_bytes_per_frame = 64;
    app.update();
    check_handoff(&app)?;
    ensure!(stats(&app).resident_levels == 2 && stats(&app).fallback_instances == 0);
    // Both levels cover this orthographic camera. Their complementary
    // partition must retain the endpoint coverage, even during eviction.
    {
        let mut v = app.world_mut().get_mut::<Voxlet>(c).unwrap();
        v.pixel_error = SIDE as f32 * 2.;
        v.blend_levels = true;
    }
    let before = read()?;
    app.update();
    let mixed = read()?;
    ensure!(
        stats(&app).blended_views > 0 && stats(&app).camera_level == Some(0),
        "expected adjacent level draws"
    );
    // The coarse slab has twice the path length, k=0.5. Its sky
    // transmission is exp(-1), while the fine slab transmits one half.
    let coarse_sky = (-1.0_f32).exp();
    ensure!(
        (sky(&mixed) - (0.5 + coarse_sky) * 0.5).abs() < 0.025,
        "level fade transmission {}",
        sky(&mixed)
    );
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .resident_bytes = 32;
    app.update();
    ensure!(
        stats(&app).resident_bytes == 32
            && stats(&app).fallback_instances >= 1
            && stats(&app).uploaded_bytes == 0
    );
    ensure!(
        stats(&app).blended_views == 0,
        "nonresident partner was masked"
    );
    check_handoff(&app)?;
    let after = read()?;
    for (i, p) in mixed.iter().enumerate() {
        let transposed = (i as u32 % SIDE) * SIDE + i as u32 / SIDE;
        let coarse = owns(transposed, (32768 << 16) | ((73 << 1) ^ 0xd132), 0);
        ensure!(
            p[0] == if coarse { after[i][0] } else { before[i][0] },
            "incorrect level depth at {i}"
        );
    }
    ensure!(
        (sky(&after) - coarse_sky).abs() < 0.025,
        "eviction left a hole"
    );
    println!("Cold start, upload deferral, refinement and pressure eviction passed.");
    // A three-level chain with each field just one header and one cell.
    // The active child needs a 4-byte table. Evict the intermediate
    // parent while retaining both the requested mip and pinned fallback.
    let fixture = slab();
    let mut levels = fixture.data().levels().to_vec();
    let mut terminal = levels[1].grid();
    terminal.edge *= 2.;
    let record = [
        0x00ff00,
        0x3c00,
        0x3c000000,
        0x3c000000,
        0.25f32.to_bits(),
        0,
    ];
    levels.push(Level::pack(terminal, Fit::Scalar, [(0, record)])?);
    let chain = VoxletAsset::from(Voxels::from_calibrated(
        [12; 16],
        levels,
        vec![vec![0.], vec![0.]],
    )?);
    let chain = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(chain);
    {
        let mut v = app.world_mut().get_mut::<Voxlet>(c).unwrap();
        v.asset = chain;
        v.blend_levels = false;
        v.cast_shadows = false;
        v.pixel_error = 1.5;
    }
    select(&mut app, VoxletTraversal::Cuts, true);
    {
        let mut s = app.world_mut().resource_mut::<VoxletSettings>();
        s.cut_tolerance = 0.05;
        s.upload_bytes_per_frame = 128;
    }
    for (budget, missing) in [(64, 1), (96, 0), (100, 0), (64, 1), (100, 0)] {
        app.world_mut()
            .resource_mut::<VoxletSettings>()
            .resident_bytes = budget;
        app.update();
        let s = stats(&app);
        ensure!(
            s.resident_bytes == budget
                && s.camera_level == Some(0)
                && s.missing_cut_parents == missing
                && s.deferred_cut_tables == usize::from(budget == 96),
            "cut parent residency at {budget} bytes: {s:?}"
        );
        if budget == 100 {
            app.world_mut()
                .resource_mut::<VoxletSettings>()
                .cut_tolerance *= 0.8;
            app.update();
            ensure!(stats(&app).uploaded_bytes == 4 && stats(&app).cut_table_bytes == 4);
            app.update();
            ensure!(stats(&app).uploaded_bytes == 0);
        }
        let image = read()?;
        ensure!(
            image.iter().zip(&before).all(|(a, b)| a[0] == b[0]),
            "missing parent changed foreground"
        );
    }
    // Switch policies without disturbing a warm level, including with
    // uploads suspended. Only the four-byte decision word may change.
    {
        let mut settings = app.world_mut().resource_mut::<VoxletSettings>();
        settings.resident_bytes = 100;
        settings.cut_tolerance = 0.;
    }
    select(&mut app, VoxletTraversal::Auto, true);
    app.update();
    ensure!(stats(&app).uploaded_bytes == 0 && stats(&app).cut_table_bytes == 0);
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .upload_bytes_per_frame = 0;
    select(&mut app, VoxletTraversal::Cuts, true);
    app.update();
    ensure!(
        stats(&app).deferred_cut_tables == 0
            && stats(&app).fine_only_instances == 1
            && stats(&app).cut_table_bytes == 0,
        "zero tolerance needs no table"
    );
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .cut_tolerance = 0.05;
    app.update();
    ensure!(
        stats(&app).deferred_cut_tables == 1
            && stats(&app).camera_level == Some(0)
            && stats(&app).uploaded_bytes == 0
    );
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .upload_bytes_per_frame = 4;
    app.update();
    ensure!(stats(&app).cut_table_bytes == 4 && stats(&app).uploaded_bytes == 4);
    app.update();
    ensure!(stats(&app).uploaded_bytes == 0);
    select(&mut app, VoxletTraversal::Auto, true);
    app.update();
    ensure!(stats(&app).uploaded_bytes == 0 && stats(&app).cut_table_bytes == 0);
    select(&mut app, VoxletTraversal::Cuts, true);
    app.world_mut().get_mut::<Voxlet>(c).unwrap().pixel_error = 1e6;
    app.update();
    ensure!(
        stats(&app).camera_level == Some(2)
            && stats(&app).missing_cut_parents == 0
            && stats(&app).cut_bands[6] == 1,
        "terminal mip must never coarsen"
    );
    println!("Cut parent admission, eviction and terminal mip passed.");
    app.world_mut().entity_mut(camera).remove::<NormalPrepass>();
    app.update();
    ensure!(
        stats(&app).instances == 0
            && *app.world().get::<Visibility>(pole).unwrap() != Visibility::Hidden,
        "incompatible camera lost its near mesh"
    );
    println!("Missing camera prepass preserves the near draw.");
    Ok(())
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

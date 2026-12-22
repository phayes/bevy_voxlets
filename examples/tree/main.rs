//! Inspect a RAMI tree or a masked card through the production Bevy handoff.
#[cfg(feature = "cut-study")]
#[path = "../common/cuts.rs"]
mod cuts;
mod hud;
#[path = "../common/measure.rs"]
pub mod measure;
#[path = "../common/method.rs"]
mod method;
mod review;
mod specimen;
#[path = "../common/sway.rs"]
mod sway;

use anyhow::{Result, ensure};
use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::PluginsState,
    camera::{Hdr, RenderTarget},
    core_pipeline::{
        prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
        tonemapping::{DebandDither, Tonemapping},
    },
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollUnit},
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderDevice, RenderQueue},
    },
    transform::TransformSystems,
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_voxlets::*;
use clap::{Parser, ValueEnum};
use specimen::Specimen;
use std::path::{Path, PathBuf};

const WIDTH: u32 = 1440;
const HEIGHT: u32 = 900;
const FOV: f32 = 36. * std::f32::consts::PI / 180.;
#[derive(ValueEnum, Clone, Copy)]
enum Mode {
    Auto,
    Mesh,
    Voxels,
}
impl From<Mode> for VoxletHandoffMode {
    fn from(m: Mode) -> Self {
        match m {
            Mode::Auto => Self::Auto,
            Mode::Mesh => Self::Mesh,
            Mode::Voxels => Self::Voxels,
        }
    }
}

#[derive(Parser)]
#[command(about = "Inspect the production mesh and voxel handoff. H toggles the controls.")]
struct Options {
    #[command(flatten)]
    experiment: method::Experiment,
    #[arg(long, value_enum, default_value = "TICO5", ignore_case = true)]
    specimen: Specimen,
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// Override the matching bakes/production/*.voxlets file.
    #[arg(long)]
    bake: Option<PathBuf>,
    /// Match the source mip used when baking a Procgena card.
    #[arg(long, default_value_t = 0)]
    mip: u32,
    #[arg(long, value_enum, default_value = "auto")]
    mode: Mode,
    /// Initial projected diameter of the foliage bounding sphere.
    #[arg(long)]
    pixels: Option<f32>,
    /// Frame the specimen at the selected switch point.
    #[arg(long, conflicts_with = "pixels")]
    midpoint: bool,
    /// Override the handoff with a projected bounding diameter in physical pixels.
    #[arg(long, conflicts_with = "voxel_switch")]
    switch: Option<f32>,
    /// Handoff at this projected finest voxel edge in pixels (default 1).
    #[arg(long)]
    voxel_switch: Option<f32>,
    /// Full fade width in the selected metric. Defaults to half the midpoint.
    /// Zero selects a hard switch with hysteresis.
    #[arg(long)]
    fade: Option<f32>,
    /// Pair wood and leaves with a RAMI bake that includes both.
    #[arg(long, requires = "bake")]
    whole_tree: bool,
    /// Limit on cell size for level selection within the volume.
    #[arg(long, default_value_t = 1.5)]
    cell_pixels: f32,
    /// Dither between adjacent voxel levels as well as between mesh and voxels.
    #[arg(long)]
    blend_levels: bool,
    /// Camera azimuth in degrees.
    #[arg(long, default_value_t = 18., allow_hyphen_values = true)]
    angle: f32,
    #[arg(long, default_value_t = 7., allow_hyphen_values = true)]
    elevation: f32,
    /// Sun azimuth in degrees.
    #[arg(long, default_value_t = 53., allow_hyphen_values = true)]
    sun: f32,
    #[arg(long, default_value_t = 39.)]
    sun_height: f32,
    #[arg(long)]
    wind: bool,
    /// Hide ground and separate wood. A whole-tree bake retains the trunk.
    #[arg(long)]
    isolated: bool,
    /// Display nonblocking Core3d GPU time when timestamps are supported.
    #[arg(long)]
    timings: bool,
    /// Save the settled view as a PNG without opening a window.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Compare mesh, auto and voxel foliage in a headless replay directory.
    #[arg(long,conflicts_with_all=["capture","timings"])]
    review: Option<PathBuf>,
    /// Compare fixed cuts and ordinary selection with a direct score file.
    #[cfg(feature = "cut-study")]
    #[arg(long, requires_all=["review","bake","pixels"], conflicts_with_all=["method","scene_shadows","cut_tolerance","no_depth_clip","motion","wind","blend_levels","cell_pixels"])]
    match_cuts: Option<PathBuf>,
    /// Also run a zoom reversal and a separate adjacent-level sweep.
    #[arg(long, requires = "review")]
    motion: bool,
    /// Include the controls in a headless capture.
    #[arg(long, requires = "capture")]
    show_ui: bool,
    /// Number of warmup frames for headless captures.
    #[arg(long, default_value_t = 40)]
    frames: u32,
}
impl Options {
    fn handoff(&self) -> (HandoffMetric, f32, f32) {
        let (metric, switch) = match self.switch {
            Some(px) => (HandoffMetric::Diameter, px),
            None => (HandoffMetric::FinestVoxel, self.voxel_switch.unwrap_or(1.)),
        };
        (metric, switch, self.fade.unwrap_or(switch * 0.5))
    }
    fn validate(&self) -> Result<()> {
        let (_, switch, fade) = self.handoff();
        ensure!(
            !self.whole_tree || self.specimen.tree(),
            "--whole-tree requires a RAMI specimen"
        );
        for x in [self.pixels.unwrap_or(1.), switch, self.cell_pixels] {
            ensure!(
                x.is_finite() && x > 0.,
                "pixel sizes must be positive and finite"
            );
        }
        ensure!(
            self.frames >= 1 && fade.is_finite() && fade >= 0. && fade < 2. * switch,
            "fade must be smaller than twice the switch size, and frames must be positive"
        );
        ensure!(
            self.angle.is_finite()
                && self.sun.is_finite()
                && (-85.0..=85.).contains(&self.elevation)
                && (1.0..=89.).contains(&self.sun_height),
            "invalid viewing or sun angle"
        );
        ensure!(
            self.capture
                .as_ref()
                .is_none_or(|p| p.extension().is_some_and(|e| e == "png")),
            "use a .png capture path"
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Pose {
    angle: f32,
    elevation: f32,
    sun: f32,
    height: f32,
    pixels: f32,
    offset: Vec3,
    metric: HandoffMetric,
    switch: f32,
    fade: f32,
    cell: f32,
    blend: bool,
    mode: VoxletHandoffMode,
    wind: bool,
    ground: bool,
    wood: bool,
}

#[derive(Resource)]
struct Rig {
    specimen: Specimen,
    camera: Entity,
    light: Entity,
    joint: Entity,
    wood: Entity,
    whole_tree: bool,
    ground: Entity,
    field: Entity,
    centre: Vec3,
    target: Vec3,
    span: f32,
    diameter: f32,
    triangles: usize,
    edges: Vec<f32>,
    start: Pose,
    current: Pose,
    phase: f32,
    show_ui: bool,
}

fn direction(angle: f32, elevation: f32) -> Vec3 {
    let (x, z) = angle.to_radians().sin_cos();
    let (y, r) = elevation.to_radians().sin_cos();
    Vec3::new(x * r, y, z * r)
}
impl Rig {
    fn place(&self) -> Transform {
        let pose = self.current;
        let view = direction(pose.angle, pose.elevation);
        let focus =
            ((pose.pixels * self.span / self.diameter / HEIGHT as f32 - 0.8) * 1.6).clamp(0., 1.);
        let target = self.target.lerp(self.centre, focus) + pose.offset;
        // The orbit is centred on the whole tree, the handoff on the crown.
        // Correct for the different centres so --pixels reproduces a transition.
        let focal = HEIGHT as f32 * 0.5 / (0.5 * FOV).tan();
        let distance = self.diameter * focal / pose.pixels + (self.centre - target).dot(view);
        Transform::from_translation(target + view * distance.max(self.span * 0.08))
            .looking_at(target, Vec3::Y)
    }
    fn light(&self) -> Transform {
        Transform::from_translation(direction(self.current.sun, self.current.height))
            .looking_at(Vec3::ZERO, Vec3::Y)
    }
}

fn setup(w: &mut World, a: &Options, headless: bool) -> Result<Rig> {
    let (joint, tip) = sway::spawn(w, Transform::IDENTITY);
    let model = specimen::load(w, a, tip)?;
    let g = model.grid;
    let low = Vec3::from_array(g.lower.to_array());
    let high = Vec3::from_array(g.upper().to_array());
    let centre = (high + low) * 0.5;
    let diameter = (high - low).length();
    let span = if a.specimen.tree() { high.y } else { diameter };
    let target = if a.specimen.tree() && !a.isolated {
        Vec3::new(centre.x, high.y * 0.51, centre.z)
    } else {
        centre
    };

    w.insert_resource(ClearColor(Color::srgb(0.805, 0.871, 0.908)));
    w.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.86, 0.93, 1.),
        brightness: 1800.,
        ..default()
    });
    w.insert_resource(DirectionalLightShadowMap { size: 1024 });
    let camera = w
        .spawn((
            Camera3d::default(),
            Hdr,
            Msaa::Off,
            Tonemapping::None,
            DebandDither::Disabled,
            bevy::camera::Exposure { ev100: 13. },
            DepthPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            NormalPrepass,
            TemporalAntiAliasing::default(),
            Projection::Perspective(PerspectiveProjection {
                fov: FOV,
                near: span * 0.002,
                far: span * 350.,
                ..default()
            }),
        ))
        .id();
    w.entity_mut(camera).insert(DistanceFog {
        color: Color::srgb(0.805, 0.871, 0.908),
        directional_light_color: Color::NONE,
        falloff: FogFalloff::Linear {
            start: span * 4.,
            end: span * 16.,
        },
        ..default()
    });
    if headless {
        let im = w
            .resource_mut::<Assets<Image>>()
            .add(Image::new_target_texture(
                WIDTH,
                HEIGHT,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                None,
            ));
        w.entity_mut(camera).insert(RenderTarget::Image(im.into()));
    }
    let light = w
        .spawn((
            DirectionalLight {
                illuminance: 38500.,
                color: Color::srgb(1., 0.965, 0.89),
                shadow_maps_enabled: true,
                ..default()
            },
            CascadeShadowConfigBuilder {
                num_cascades: 2,
                minimum_distance: 0.002 * span,
                first_cascade_far_bound: 5. * span,
                maximum_distance: 32. * span,
                ..default()
            }
            .build(),
        ))
        .id();
    let plane = w
        .resource_mut::<Assets<Mesh>>()
        .add(Plane3d::default().mesh().size(span * 130., span * 130.));
    let ground_mat = w
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(0.55, 0.61, 0.525),
            perceptual_roughness: 0.96,
            ..default()
        });
    let ground = w
        .spawn((
            Mesh3d(plane),
            MeshMaterial3d(ground_mat),
            Transform::from_xyz(0., -0.001 * span, 0.),
        ))
        .id();
    let mut vox = Voxlet::new(model.handle);
    vox.seed = Some(73);
    let (metric, switch, fade) = a.handoff();
    let mut near = VoxletHandoff::for_camera(camera, model.near).with_fade(fade);
    near.metric = metric;
    near.switch_pixels = switch;
    let midpoint = match metric {
        HandoffMetric::FinestVoxel => switch * diameter / g.edge,
        HandoffMetric::Diameter => switch,
    };
    if a.motion {
        ensure!(
            a.pixels.is_none_or(|px| (px - midpoint).abs() < 0.001) && fade > 0.,
            "motion requires midpoint framing and a positive fade width"
        );
    }
    let field = w.spawn((vox, near, ChildOf(tip))).id();
    let start = Pose {
        angle: a.angle,
        elevation: a.elevation,
        sun: a.sun,
        height: a.sun_height,
        pixels: a.pixels.unwrap_or_else(|| {
            if a.midpoint || a.review.is_some() {
                midpoint
            } else if a.specimen.tree() && !a.isolated {
                0.74 * HEIGHT as f32 * diameter / span
            } else {
                0.78 * HEIGHT as f32
            }
        }),
        offset: Vec3::ZERO,
        metric,
        switch,
        fade,
        cell: a.cell_pixels,
        blend: a.blend_levels,
        mode: a.mode.into(),
        wind: a.wind,
        wood: !a.isolated,
        ground: !a.isolated && a.specimen.tree(),
    };
    Ok(Rig {
        specimen: a.specimen,
        camera,
        light,
        joint,
        wood: model.wood,
        whole_tree: a.whole_tree,
        ground,
        field,
        centre,
        target,
        span,
        diameter,
        triangles: model.count,
        edges: model.edges,
        start,
        current: start,
        phase: 0.,
        show_ui: true,
    })
}

fn input(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    mut rig: ResMut<Rig>,
    mut exit: MessageWriter<AppExit>,
) {
    use KeyCode::*;
    let dt = time.delta_secs().min(0.1);
    let hit = |k| keys.just_pressed(k);
    let axis = |a, b| (i32::from(keys.pressed(a)) - i32::from(keys.pressed(b))) as f32;
    if hit(Escape) {
        exit.write(AppExit::Success);
    }
    if hit(KeyH) {
        rig.show_ui = !rig.show_ui;
    }
    if hit(KeyR) {
        rig.current = rig.start;
    }
    let mut p = rig.current;
    if hit(Digit1) {
        p.mode = VoxletHandoffMode::Mesh;
    }
    if hit(Digit2) {
        p.mode = VoxletHandoffMode::Voxels;
    }
    if hit(Digit3) {
        p.mode = VoxletHandoffMode::Auto;
    }
    if hit(Space) {
        p.wind = !p.wind;
    }
    if hit(KeyG) {
        p.ground = !p.ground;
    }
    if hit(KeyL) {
        p.blend = !p.blend;
    }
    if hit(KeyB) && !rig.whole_tree {
        p.wood = !p.wood;
    }
    if hit(KeyF) {
        p.fade = if p.fade > 0. {
            0.
        } else if rig.start.fade > 0. {
            p.switch * rig.start.fade / rig.start.switch
        } else {
            p.switch * 0.5
        };
    }
    p.angle += dt * 60. * axis(ArrowRight, ArrowLeft);
    p.elevation += dt * 48. * axis(ArrowUp, ArrowDown);
    if buttons.pressed(MouseButton::Left) {
        p.angle -= motion.delta.x * 0.24;
        p.elevation += motion.delta.y * 0.24;
    }
    p.elevation = p.elevation.clamp(-85., 85.);
    let wheel = scroll.delta.y
        * match scroll.unit {
            MouseScrollUnit::Line => 0.12,
            MouseScrollUnit::Pixel => 0.002,
        };
    p.pixels = (p.pixels * (dt * axis(KeyW, KeyS) + wheel).exp()).clamp(10., 6000.);
    if buttons.pressed(MouseButton::Right) {
        let pan = Vec3::new(-motion.delta.x, motion.delta.y, 0.) * rig.diameter / p.pixels;
        p.offset += rig.place().rotation * pan;
    }
    p.sun += dt * 72. * axis(KeyD, KeyA);
    p.height = (p.height + dt * 44. * axis(KeyE, KeyQ)).clamp(1., 89.);
    let adjust = axis(BracketRight, BracketLeft);
    if adjust != 0. {
        let (lo, hi) = match p.metric {
            HandoffMetric::Diameter => (8., 5000.),
            HandoffMetric::FinestVoxel => (0.05, 32.),
        };
        let next = (p.switch * (dt * adjust).exp()).clamp(lo, hi);
        p.fade *= next / p.switch;
        p.switch = next;
    }
    p.cell = (p.cell * (dt * axis(Equal, Minus)).exp()).clamp(0.25, 12.);
    rig.current = p;
    rig.phase += dt;
}

fn drive(
    rig: Res<Rig>,
    mut transforms: Query<&mut Transform>,
    mut visibility: Query<&mut Visibility>,
    mut wind: Query<&mut sway::Sway>,
    mut fog: Single<&mut DistanceFog>,
    mut fields: Query<(&mut Voxlet, &mut VoxletHandoff)>,
) {
    let p = rig.current;
    transforms
        .get_mut(rig.camera)
        .unwrap()
        .set_if_neq(rig.place());
    transforms
        .get_mut(rig.light)
        .unwrap()
        .set_if_neq(rig.light());
    // Soften the ground horizon while keeping the entire test subject
    // inside the clear region at every inspection distance.
    let dist = rig.place().translation.distance(rig.centre);
    fog.falloff = FogFalloff::Linear {
        start: dist + rig.span,
        end: dist + rig.span * 10.,
    };
    let amount = if p.wind {
        0.022 * (1.7 * rig.phase).sin()
    } else {
        0.
    };
    let mut s = wind.get_mut(rig.joint).unwrap();
    if s.0 != amount {
        s.0 = amount;
    }
    for (id, active) in [(rig.ground, p.ground), (rig.wood, p.wood)] {
        visibility.get_mut(id).unwrap().set_if_neq(if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
    let (mut vox, mut pair) = fields.get_mut(rig.field).unwrap();
    vox.pixel_error = p.cell;
    vox.blend_levels = p.blend;
    pair.mode = p.mode;
    pair.fade_pixels = p.fade;
    pair.switch_pixels = p.switch;
}

// Explicit mode changes and resets are cuts. Keep TAA history throughout
// a continuous automatic handoff, including reversals inside the fade.
fn reset_history(
    rig: Res<Rig>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cameras: Query<&mut TemporalAntiAliasing>,
    mut frames: Local<u32>,
    mut last: Local<VoxletHandoffMode>,
) {
    *frames = frames.saturating_add(1);
    if *frames == 16 || *last != rig.current.mode || keys.just_pressed(KeyCode::KeyR) {
        cameras.get_mut(rig.camera).unwrap().reset = true;
    }
    *last = rig.current.mode;
}

fn main() -> Result<()> {
    let mut args = Options::parse();
    args.validate()?;
    if args.review.is_some() {
        args.isolated = true;
        ensure!(
            args.frames.is_multiple_of(8),
            "use multiples of eight frames for the jitter cycle"
        );
    }
    let headless = args.capture.is_some() || args.review.is_some();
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
                title: format!("Voxlets   /   {}", args.specimen.label()),
                resolution: bevy::window::WindowResolution::new(WIDTH, HEIGHT)
                    .with_scale_factor_override(1.),
                ..default()
            }),
            ..default()
        });
    }
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins(plugins)
        .add_plugins(VoxletsPlugin)
        .add_systems(Update, drive)
        .add_systems(PostUpdate, sway::apply.before(TransformSystems::Propagate));
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    args.experiment.install(&mut app)?;
    app.finish();
    let rig = setup(app.world_mut(), &args, headless)?;
    println!(
        "{}   {} source triangles   levels {:?} m",
        args.specimen.label(),
        rig.triangles,
        rig.edges
    );
    app.insert_resource(rig);
    let device = app.world().resource::<RenderDevice>().clone();
    let d = device.wgpu_device();
    if !headless || args.show_ui {
        hud::install(&mut app);
    }
    let live = if args.timings && d.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        let period = app.world().resource::<RenderQueue>().get_timestamp_period();
        Some(measure::Live::install(&mut app, d, period)?)
    } else {
        if args.timings {
            eprintln!("GPU timestamps unavailable");
        }
        None
    };
    // PipelinedRenderingPlugin moves RenderApp to the render thread at
    // cleanup. Install the HUD publisher and live timer before that handoff.
    app.cleanup();
    if let Some(folder) = args.review.as_ref() {
        return review::run(&mut app, &args, folder, d);
    }
    if let Some(path) = args.capture {
        let timer = match live {
            Some(t) => t,
            None => measure::Timer::install(&mut app, d, false)?,
        };
        // Give the geometry and TAA pipelines time to initialise before
        // beginning a repeatable capture. Keep the initial pose fixed.
        for _ in 0..8 {
            app.update();
        }
        let camera = app.world().resource::<Rig>().camera;
        app.world_mut()
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());
        for i in 0..args.frames {
            app.world_mut().resource_mut::<Rig>().phase = i as f32 / 60.;
            app.update();
        }
        timer.capture(&mut app, d, &path)?;
        if let Some(t) = app.world().get_resource::<measure::Live>() {
            ensure!(t.milliseconds() > 0., "no GPU time returned");
        }
        let rig = app.world().resource::<Rig>();
        let pair = app.world().get::<VoxletHandoff>(rig.field).unwrap();
        let stats = app.sub_app(RenderApp).world().resource::<VoxletStats>();
        if pair.voxel_share() > 0. {
            args.experiment.verify(*stats)?;
        }
        println!(
            "Projected {:.1} px   finest voxel {:.3} px   voxels {:.1}%   {stats:?}",
            pair.projected_pixels().unwrap_or(0.),
            pair.projected_voxel_pixels().unwrap_or(0.),
            100. * pair.voxel_share()
        );
        ensure!(
            stats.missing_instances == 0
                && (pair.voxel_share() == 0. || stats.camera_level.is_some()),
            "missing voxel draw"
        );
        return Ok(());
    }
    app.add_systems(Update, (input.before(drive), reset_history.after(input)));
    app.run();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keyboard_and_pointer_controls() {
        use KeyCode::*;
        let mut app = App::new();
        let mut time = Time::<()>::default();
        time.advance_by(std::time::Duration::from_millis(50));
        let start = Pose {
            angle: 0.,
            elevation: 7.,
            sun: 45.,
            height: 45.,
            pixels: 240.,
            offset: Vec3::ZERO,
            metric: HandoffMetric::Diameter,
            switch: 240.,
            fade: 120.,
            cell: 1.5,
            blend: false,
            mode: VoxletHandoffMode::Auto,
            wind: false,
            wood: true,
            ground: true,
        };
        let camera = app
            .world_mut()
            .spawn(TemporalAntiAliasing { reset: false })
            .id();
        app.insert_resource(Rig {
            camera,
            light: Entity::PLACEHOLDER,
            wood: Entity::PLACEHOLDER,
            whole_tree: false,
            joint: Entity::PLACEHOLDER,
            field: Entity::PLACEHOLDER,
            ground: Entity::PLACEHOLDER,
            specimen: Specimen::Linden,
            centre: Vec3::ZERO,
            target: Vec3::ZERO,
            span: 10.,
            diameter: 10.,
            triangles: 0,
            edges: vec![],
            start,
            current: start,
            phase: 0.,
            show_ui: true,
        })
        .insert_resource(time)
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<AccumulatedMouseScroll>()
        .insert_resource(AccumulatedMouseMotion {
            delta: Vec2::new(2., 3.),
        })
        .add_systems(Update, (input, reset_history).chain());
        let run = |app: &mut App, keys: &[KeyCode], button: Option<MouseButton>| {
            let mut input = ButtonInput::default();
            for &key in keys {
                input.press(key);
            }
            let mut mouse = ButtonInput::default();
            if let Some(key) = button {
                mouse.press(key);
            }
            app.insert_resource(input).insert_resource(mouse);
            app.update();
            app.world().resource::<Rig>().current
        };
        let p = run(
            &mut app,
            &[Digit1, Space, KeyF, KeyL, KeyS, KeyD],
            Some(MouseButton::Left),
        );
        assert!(p.wind && p.blend && p.pixels < 240. && p.sun > 45. && p.angle != 0.);
        assert_eq!(p.mode, VoxletHandoffMode::Mesh);
        assert!(
            app.world()
                .get::<TemporalAntiAliasing>(camera)
                .unwrap()
                .reset
        );
        assert_eq!(p.fade, 0.);
        let p = run(
            &mut app,
            &[Digit2, KeyF, KeyG, KeyB],
            Some(MouseButton::Right),
        );
        assert!(!p.ground && !p.wood && p.offset != Vec3::ZERO);
        assert_eq!(p.mode, VoxletHandoffMode::Voxels);
        assert_eq!(p.fade, 120.);
        assert_eq!(run(&mut app, &[Digit3], None).mode, VoxletHandoffMode::Auto);
        let p = run(&mut app, &[KeyR], None);
        assert!(p.wood && p.ground && !p.wind && p.offset == Vec3::ZERO);
    }

    #[test]
    fn command_line() {
        use clap::CommandFactory;
        Options::command().debug_assert();
        let parse =
            |a: &[&str]| Options::try_parse_from(["tree"].into_iter().chain(a.iter().copied()));
        assert_eq!(
            parse(&[]).unwrap().handoff(),
            (HandoffMetric::FinestVoxel, 1., 0.5)
        );
        assert_eq!(
            parse(&["--voxel-switch", "1.5"]).unwrap().handoff(),
            (HandoffMetric::FinestVoxel, 1.5, 0.75)
        );
        assert_eq!(
            parse(&["--switch", "240"]).unwrap().handoff(),
            (HandoffMetric::Diameter, 240., 120.)
        );
        assert!(parse(&["--switch", "240", "--voxel-switch", "1"]).is_err());
        assert!(parse(&["--midpoint", "--pixels", "180"]).is_err());
        assert!(parse(&["--whole-tree"]).is_err());
        for name in [
            "TICO5", "PISY5", "single", "cross", "branch", "pine", "linden", "maple",
        ] {
            let args = Options::try_parse_from([
                "tree",
                "--specimen",
                name,
                "--mode",
                "voxels",
                "--angle",
                "-80",
            ])
            .unwrap();
            args.validate().unwrap();
        }
        for (key, v) in [
            ("--pixels", "0"),
            ("--fade", "500"),
            ("--switch", "NaN"),
            ("--voxel-switch", "0"),
            ("--frames", "0"),
        ] {
            let args = Options::try_parse_from(["tree", key, v]).unwrap();
            assert!(args.validate().is_err());
        }
    }
}

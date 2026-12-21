//! Inspect a RAMI tree or a masked card through the production Bevy handoff.
mod hud;
#[path = "../common/measure.rs"]
pub mod measure;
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
impl From<Mode> for FoliageMode {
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
    /// Fade midpoint in physical pixels.
    #[arg(long, default_value_t = 240.)]
    switch: f32,
    /// Transition width in physical pixels. Set to zero for hysteresis.
    #[arg(long, default_value_t = 120.)]
    fade: f32,
    #[arg(long, default_value_t = 1.5)]
    cell_pixels: f32,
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
    /// Hide the ground and all wood to inspect foliage gaps.
    #[arg(long)]
    isolated: bool,
    /// Display nonblocking Core3d GPU time when timestamps are supported.
    #[arg(long)]
    timings: bool,
    /// Save the settled view as a PNG without opening a window.
    #[arg(long)]
    capture: Option<PathBuf>,
    /// Include the controls in a headless capture.
    #[arg(long, requires = "capture")]
    show_ui: bool,
    /// Number of warmup frames for headless captures.
    #[arg(long, default_value_t = 40)]
    frames: u32,
}
impl Options {
    fn validate(&self) -> Result<()> {
        for x in [self.pixels.unwrap_or(1.), self.switch, self.cell_pixels] {
            ensure!(
                x.is_finite() && x > 0.,
                "pixel sizes must be positive and finite"
            );
        }
        ensure!(
            self.frames >= 1
                && self.fade.is_finite()
                && self.fade >= 0.
                && self.fade < 2. * self.switch,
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
    switch: f32,
    fade: f32,
    cell: f32,
    mode: FoliageMode,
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
    let near = NearFoliage::new(camera, model.near, a.switch).with_fade(a.fade);
    let field = w.spawn((vox, near, ChildOf(tip))).id();
    let start = Pose {
        angle: a.angle,
        elevation: a.elevation,
        sun: a.sun,
        height: a.sun_height,
        pixels: a.pixels.unwrap_or_else(|| {
            if a.specimen.tree() && !a.isolated {
                0.74 * HEIGHT as f32 * diameter / span
            } else {
                0.78 * HEIGHT as f32
            }
        }),
        offset: Vec3::ZERO,
        switch: a.switch,
        fade: a.fade,
        cell: a.cell_pixels,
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
        p.mode = FoliageMode::Mesh;
    }
    if hit(Digit2) {
        p.mode = FoliageMode::Voxels;
    }
    if hit(Digit3) {
        p.mode = FoliageMode::Auto;
    }
    if hit(Space) {
        p.wind = !p.wind;
    }
    if hit(KeyG) {
        p.ground = !p.ground;
    }
    if hit(KeyB) {
        p.wood = !p.wood;
    }
    if hit(KeyF) {
        p.fade = if p.fade > 0. {
            0.
        } else {
            if rig.start.fade > 0. {
                p.switch * rig.start.fade / rig.start.switch
            } else {
                p.switch * 0.5
            }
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
    let next = (p.switch * (dt * axis(BracketRight, BracketLeft)).exp()).clamp(8., 5000.);
    p.fade *= next / p.switch;
    p.switch = next;
    p.cell = (p.cell * (dt * axis(Equal, Minus)).exp()).clamp(0.25, 12.);
    rig.current = p;
    rig.phase += dt;
}

fn drive(
    rig: Res<Rig>,
    mut transforms: Query<&mut Transform>,
    mut visibility: Query<&mut Visibility>,
    mut wind: Query<&mut sway::Sway>,
    mut fields: Query<(&mut Voxlet, &mut NearFoliage)>,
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
    pair.mode = p.mode;
    pair.fade_pixels = p.fade;
    pair.switch_pixels = p.switch;
}

fn main() -> Result<()> {
    let args = Options::parse();
    args.validate()?;
    let headless = args.capture.is_some();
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
    app.finish();
    app.cleanup();
    let rig = setup(app.world_mut(), &args, headless)?;
    println!(
        "{}   {} foliage triangles   levels {:?} m",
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
    if let Some(path) = args.capture {
        let timer = match live {
            Some(t) => t,
            None => measure::Timer::install(&mut app, d, false)?,
        };
        for i in 0..args.frames {
            app.world_mut().resource_mut::<Rig>().phase = i as f32 / 60.;
            app.update();
        }
        timer.capture(&mut app, d, &path)?;
        if let Some(t) = app.world().get_resource::<measure::Live>() {
            ensure!(t.milliseconds() > 0., "no GPU time returned");
        }
        let rig = app.world().resource::<Rig>();
        let pair = app.world().get::<NearFoliage>(rig.field).unwrap();
        let stats = app.sub_app(RenderApp).world().resource::<VoxletStats>();
        println!(
            "Projected {:.1} px   voxels {:.1}%   {stats:?}",
            pair.projected_pixels().unwrap_or(0.),
            100. * pair.voxel_share()
        );
        ensure!(
            stats.missing_instances == 0
                && (pair.voxel_share() == 0. || stats.camera_level.is_some()),
            "missing voxel draw"
        );
        return Ok(());
    }
    app.add_systems(Update, input.before(drive));
    app.run();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn command_line() {
        use clap::CommandFactory;
        Options::command().debug_assert();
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
            ("--frames", "0"),
        ] {
            let args = Options::try_parse_from(["tree", key, v]).unwrap();
            assert!(args.validate().is_err());
        }
    }
}

//! The forest walk with a Voxlet handoff for every piece of scenery.
mod fields;
mod hill;
mod hud;
#[path = "../common/measure.rs"]
pub mod measure;
#[path = "../common/packing.rs"]
mod packing;
mod pressure;
#[path = "../common/rami.rs"]
pub mod rami;
#[path = "../ridge/sky.rs"]
mod sky;
pub mod streamed;
#[path = "../ridge/survey.rs"]
pub mod survey;
pub use survey::Survey;
#[path = "../common/stand.rs"]
pub mod stand;
#[path = "../common/sway.rs"]
mod sway;
#[path = "../forest/terrain.rs"]
pub mod terrain;
#[path = "../common/trail.rs"]
mod trail;
mod trees;

use anyhow::{Result, ensure};
use bevy::{
    app::PluginsState,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_lodlets::*;
use clap::Parser;
use std::path::PathBuf;

const WIDTH: u32 = 1600;
const HEIGHT: u32 = 900;

#[derive(Parser)]
#[command(
    about = "Ridge trail · Space to pause, arrows to scrub, drag to look, WASD and QE to fly. V toggles voxel LOD. O shows the overlook, P visits the pines, F orbits the whole ridge, H hides the panel, R returns to the trail."
)]
pub struct Args {
    #[command(flatten)]
    packing: packing::Packing,
    #[command(flatten)]
    pub streaming: streamed::Streaming,
    /// Repository containing assets/local/rami and the generated cache under bakes/.
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// Position on the original 29 metre walk, from 0 to 1.
    #[arg(long, default_value_t = 0.61)]
    at: f32,
    /// Start with all near meshes hidden.
    #[arg(long)]
    pub voxels: bool,
    /// Precompute the local tree and cover fields without opening a window.
    #[arg(long, conflicts_with_all = ["capture", "streamed"])]
    pub bake_only: bool,
    /// Render this view into a PNG without opening a window.
    #[arg(long)]
    pub capture: Option<PathBuf>,
    /// Replay cuts and evictions and write frame-by-frame allocation counts.
    #[arg(long,conflicts_with_all=["capture","bake_only","pine","overlook","voxels"])]
    stream_report: Option<PathBuf>,
    /// Include elapsed times in the streaming report.
    #[arg(long, requires_all = ["stream_report", "streamed"])]
    stream_timing: bool,
    /// Orbit the whole ridge at a specified screen scale.
    #[arg(long, conflicts_with_all=["overlook","pine","stream_report","bake_only"])]
    pub far: bool,
    /// Physical pixels per metre at the centre of the ridge in orbit mode.
    #[arg(long, default_value_t = 0.6)]
    ppm: f32,
    /// Orbit elevation in degrees above the horizon.
    #[arg(long, default_value_t = 48.)]
    elevation: f32,
    /// Orbit azimuth in degrees, measured from world +Z.
    #[arg(long,default_value_t=-53.,allow_hyphen_values=true)]
    azimuth: f32,
    /// Start above the trail, looking across the slopes.
    #[arg(long)]
    overlook: bool,
    /// Jump to the first row of the Scots pine stand.
    #[arg(long, conflicts_with = "overlook")]
    pine: bool,
    /// Hide the live mesh, fade and voxel counts.
    #[arg(long)]
    no_hud: bool,
    /// Show a stationary view.
    #[arg(long)]
    paused: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Linden,
    Pine,
    Shrub,
    Grass,
    Stone,
    Hill,
}
impl Kind {
    const ALL: [Self; 6] = [
        Self::Linden,
        Self::Pine,
        Self::Shrub,
        Self::Grass,
        Self::Stone,
        Self::Hill,
    ];
    fn name(self) -> &'static str {
        match self {
            Self::Linden => "Linden",
            Self::Pine => "Pine",
            Self::Shrub => "Shrubs",
            Self::Grass => "Grass",
            Self::Stone => "Rocks",
            Self::Hill => "Terrain",
        }
    }
    fn switch(self) -> f32 {
        match self {
            Self::Linden => 4.8,
            Self::Pine => 6.8,
            Self::Shrub => 2.3,
            Self::Grass => 2.7,
            Self::Stone => 3.,
            Self::Hill => 5.,
        }
    }
}

/// Single-camera HUD data for the optional GPU study.
#[derive(Resource, Default)]
pub struct FarStatus {
    pub pitch: f32,
    pub side: u32,
    pub mode: &'static str,
    pub ready: usize,
    pub total: usize,
    pub active: usize,
    pub transitioning: usize,
    pub shares: std::collections::HashMap<Entity, u16>,
    pub error: Option<String>,
}

#[derive(Component)]
struct Item {
    kind: Kind,
    grid: Grid,
}

/// Rest transform and stable index for repeatable comparisons.
#[derive(Component)]
pub struct PlacedTree {
    pub index: usize,
    pub placement: Transform,
}

#[derive(Resource)]
pub struct Walk {
    banner: &'static str,
    pub camera: Entity,
    pub survey: Option<Survey>,
    preset: Survey,
    pub height: f32,
    joints: Vec<Entity>,
    phase: f32,
    time: f32,
    paused: bool,
    pub voxels: bool,
    show_ui: bool,
    factor: f32,
    flight: Option<Transform>,
}
impl Walk {
    fn u(&self) -> f32 {
        1. - (self.phase - 1.).abs()
    }
    fn pose(&self) -> Transform {
        if let Some(v) = self.survey {
            v.pose(self.height)
        } else {
            self.flight.unwrap_or_else(|| trail::view(self.u()))
        }
    }
}

fn overlook() -> Transform {
    Transform::from_xyz(18., 27., 13.).looking_at(Vec3::new(-3., 6., -45.), Vec3::Y)
}

// A clearing on the near edge of the pine stand. Keep the eye level
// with the lower branches so the trunk and adjacent trees are in view.
fn pine_view() -> Transform {
    let h = terrain::height(14.4, 83.24);
    Transform::from_xyz(14.6, h + 9.3, -79.24)
        .looking_at(Vec3::new(15.6, h + 10.4, -83.24), Vec3::Y)
}

fn apply(w: &mut World) {
    let camera = w.resource::<Walk>().camera;
    if let Some(height) = w
        .get::<Camera>(camera)
        .and_then(Camera::physical_viewport_size)
        .map(|v| v.y)
        .filter(|&h| h > 0)
    {
        w.resource_mut::<Walk>().height = height as f32;
    }
    let walk = w.resource::<Walk>();
    let distant = walk.survey.is_some();
    let (pose, only, factor) = (walk.pose(), walk.voxels || distant, walk.factor);
    // Keep the original walk settings when we leave the survey. At
    // 0.6 px/m the eye is over a kilometre from the focal point.
    let far = if distant {
        pose.translation.length() + 512.
    } else {
        240.
    };
    if let Some(mut projection) = w.get_mut::<Projection>(camera)
        && matches!(&*projection,Projection::Perspective(p) if p.far!=far)
        && let Projection::Perspective(p) = &mut *projection
    {
        p.far = far;
    }
    let density = if distant { 0.00012 } else { 0.0044 };
    if let Some(mut fog) = w.get_mut::<DistanceFog>(camera)
        && !matches!(fog.falloff,FogFalloff::ExponentialSquared{density:d} if d==density)
    {
        fog.falloff = FogFalloff::ExponentialSquared { density };
    }
    w.get_mut::<Transform>(camera).unwrap().set_if_neq(pose);
    trees::nearby(w, pose.translation, only);
    w.resource_scope(|w, walk: Mut<Walk>| {
        for (i, &joint) in walk.joints.iter().enumerate() {
            let amount = if distant {
                0.
            } else {
                0.012 * (walk.time + 0.92 * i as f32).sin()
            };
            let mut joint = w.get_mut::<sway::Sway>(joint).unwrap();
            if joint.0 != amount {
                joint.0 = amount;
            }
        }
    });
    for (item, mut pair) in w.query::<(&Item, &mut VoxletHandoff)>().iter_mut(w) {
        pair.switch_pixels = item.kind.switch() * factor;
        pair.fade_pixels = 0.42 * pair.switch_pixels;
        pair.mode = if only {
            HandoffMode::Voxels
        } else {
            HandoffMode::Auto
        };
    }
    trees::distant(w, pose);
}

fn live(w: &mut World) {
    let dt = w.resource::<Time>().delta_secs().min(0.1);
    let keys = w.resource::<ButtonInput<KeyCode>>().clone();
    let wheel = w
        .get_resource::<AccumulatedMouseScroll>()
        .map_or(0., |s| match s.unit {
            bevy::input::mouse::MouseScrollUnit::Line => s.delta.y,
            bevy::input::mouse::MouseScrollUnit::Pixel => s.delta.y * 0.025,
        });
    use KeyCode::*;
    if keys.just_pressed(Escape) {
        w.write_message(AppExit::Success);
        return;
    }
    let axis = |a, b| i32::from(keys.pressed(a)) as f32 - i32::from(keys.pressed(b)) as f32;
    let delta = if w
        .resource::<ButtonInput<MouseButton>>()
        .pressed(MouseButton::Left)
    {
        w.resource::<AccumulatedMouseMotion>().delta
    } else {
        Vec2::ZERO
    };
    {
        let mut walk = w.resource_mut::<Walk>();
        if keys.just_pressed(KeyV) {
            walk.voxels = !walk.voxels;
        }
        if keys.just_pressed(KeyH) {
            walk.show_ui = !walk.show_ui;
        }
        if keys.just_pressed(Space) {
            walk.paused = !walk.paused;
        }
        walk.factor =
            (walk.factor * 2f32.powf(dt * axis(BracketRight, BracketLeft))).clamp(0.65, 2.5);
        if !walk.paused {
            walk.time += dt;
        }
        let step = axis(ArrowRight, ArrowLeft);
        let forward = axis(KeyW, KeyS);
        let side = axis(KeyD, KeyA);
        let lift = axis(KeyE, KeyQ);
        if keys.any_just_pressed([KeyR, KeyP, KeyO, ArrowLeft, ArrowRight]) {
            walk.survey = None;
        }
        if keys.just_pressed(KeyF) {
            walk.survey = Some(walk.preset);
        } else if let Some(survey) = walk.survey.as_mut() {
            if keys.just_pressed(KeyT) {
                survey.elevation = 90.;
            }
            if keys.just_pressed(KeyL) {
                survey.elevation = 7.;
            }
            if keys.just_pressed(KeyG) {
                survey.ppm = 2.5;
            }
            survey.navigate(Vec3::new(side, lift, forward), delta, wheel, dt);
        } else if keys.just_pressed(KeyR) {
            walk.flight = None;
            walk.factor = 1.;
            walk.paused = false;
        } else if keys.just_pressed(KeyO) {
            walk.flight = Some(overlook());
        } else if keys.just_pressed(KeyP) {
            walk.flight = Some(pine_view());
        } else if step != 0. {
            walk.flight = None;
            walk.phase = (walk.u() + step * dt * 0.18).clamp(0., 1.);
            walk.paused = true;
        } else if delta != Vec2::ZERO || forward != 0. || side != 0. || lift != 0. {
            let mut t = walk.pose();
            let (yaw, pitch, _) = t.rotation.to_euler(EulerRot::YXZ);
            t.rotation = Quat::from_euler(
                EulerRot::YXZ,
                yaw - delta.x * 0.003,
                (pitch - delta.y * 0.003).clamp(-1.5, 1.5),
                0.,
            );
            let speed = if keys.pressed(ShiftLeft) { 18. } else { 4. };
            let motion = t.rotation * Vec3::new(side, 0., -forward) + lift * Vec3::Y;
            t.translation += motion.normalize_or_zero() * speed * dt;
            let p = t.translation;
            t.translation.y = p.y.max(terrain::height(p.x, -p.z) + 0.7);
            walk.flight = Some(t);
        } else if !walk.paused && walk.flight.is_none() {
            walk.phase = (walk.phase + dt / 23.) % 2.;
        }
    }
    if keys.any_just_pressed([
        KeyR, KeyP, KeyO, KeyF, KeyL, KeyG, KeyT, KeyV, Digit1, Digit2, Digit3,
    ]) {
        let camera = w.resource::<Walk>().camera;
        if let Some(mut taa) = w.get_mut::<bevy::anti_alias::taa::TemporalAntiAliasing>(camera) {
            taa.reset = true;
        }
    }
    apply(w);
}

pub fn main() -> Result<()> {
    run("Ridge", "R I D G E", stand::layout)
}

pub fn run(
    name: &'static str,
    banner: &'static str,
    layout: fn() -> Vec<stand::Placement>,
) -> Result<()> {
    let args = Args::parse();
    let app = scene(name, banner, layout, &args, args.headless(), |_| {})?;
    show(app, args)
}

impl Args {
    pub fn headless(&self) -> bool {
        self.capture.is_some() || self.bake_only || self.stream_report.is_some()
    }
}

// An external study can attach render passes to exactly the same scene
// without making the standard demo depend on any research packages.
pub fn scene(
    name: &'static str,
    banner: &'static str,
    layout: fn() -> Vec<stand::Placement>,
    args: &Args,
    headless: bool,
    install: impl FnOnce(&mut App),
) -> Result<App> {
    let preset = Survey::new(args.ppm, args.elevation, args.azimuth)?;
    ensure!(
        (0.0..=1.).contains(&args.at),
        "--at must be between zero and one"
    );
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
                title: format!("Voxlets   ·   {name} trail"),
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
        .insert_resource(VoxletSettings {
            resident_bytes: 256 << 20,
            upload_bytes_per_frame: 16 << 20,
            ..default()
        })
        .add_systems(
            PostUpdate,
            sway::apply.before(bevy::transform::TransformSystems::Propagate),
        );
    install(&mut app);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let w = app.world_mut();
    args.packing.set(&mut w.resource_mut::<VoxletSettings>());
    let camera = trail::camera(w, headless);
    sky::add(w, camera);
    let mut fields = fields::Fields::new(w, &args.root)?;
    let joints = trees::spawn(w, camera, &args.root, &mut fields, layout())?;
    fields::scenery(w, camera, &mut fields)?;
    println!(
        "{name} · {} baked, {} cached, {} placements",
        fields.built,
        fields.reused,
        w.query::<&Item>().iter(w).count()
    );
    drop(fields);
    args.streaming.convert(w, &args.root, args.stream_timing)?;
    w.insert_resource(Walk {
        banner,
        camera,
        preset,
        survey: args.far.then_some(preset),
        height: HEIGHT as f32,
        joints,
        phase: args.at,
        time: 0.,
        paused: args.paused,
        voxels: args.voxels,
        show_ui: !args.no_hud,
        factor: 1.,
        flight: args
            .overlook
            .then(overlook)
            .or_else(|| args.pine.then(pine_view)),
    });
    apply(w);
    Ok(app)
}

pub fn show(mut app: App, args: Args) -> Result<()> {
    if args.bake_only {
        return Ok(());
    }
    let camera = app.world().resource::<Walk>().camera;
    hud::install(&mut app)?;
    if let Some(path) = args.stream_report {
        let streamed = args.streaming.streamed;
        return pressure::run(&mut app, &path, streamed, args.stream_timing);
    }
    if let Some(path) = args.capture {
        // Finer detail can arrive on different frames in each run. Compare images
        // once loading settles.
        if args.streaming.streamed {
            streamed::settle(&mut app)?;
        }
        capture(&mut app, camera, path, args.voxels || args.far)?;
    } else {
        app.add_systems(Update, live);
        app.run();
    }
    Ok(())
}

fn capture(app: &mut App, camera: Entity, path: PathBuf, only_voxels: bool) -> Result<()> {
    let target = app
        .world()
        .get::<bevy::camera::RenderTarget>(camera)
        .unwrap()
        .clone();
    for _ in 0..24 {
        app.update();
    }

    // Time the finished view.
    let device = app
        .world()
        .resource::<bevy::render::renderer::RenderDevice>()
        .clone();
    let queue = app
        .sub_app(RenderApp)
        .world()
        .resource::<bevy::render::renderer::RenderQueue>();
    let period = queue.get_timestamp_period();
    let timer = measure::Timer::install(app, device.wgpu_device(), true)?;
    let mut times = vec![];
    for frame in 0..48 {
        app.update();
        let time = timer.time(device.wgpu_device(), period)?;
        if frame >= 16 {
            times.push(time);
        }
    }
    times.sort_by(f64::total_cmp);
    println!("{:.2} ms", times[times.len() / 2]);

    let (send, recv) = std::sync::mpsc::channel();
    app.world_mut()
        .spawn(Screenshot(target))
        .observe(move |event: On<ScreenshotCaptured>| {
            let _ = send.send(event.image.clone());
        });
    let mut captured = None;
    // A headless app may submit faster than the device renders.
    // Finish the copy before pumping screenshot delivery events.
    let device = app
        .world()
        .resource::<bevy::render::renderer::RenderDevice>()
        .clone();
    for _ in 0..12 {
        app.update();
        device.wgpu_device().poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(60)),
        })?;
        if let Ok(image) = recv.try_recv() {
            captured = Some(image);
            break;
        }
    }
    let image = captured.ok_or_else(|| anyhow::anyhow!("capture timed out"))?;
    image
        .try_into_dynamic()?
        .to_rgb8()
        .save_with_format(path, image::ImageFormat::Png)?;
    let w = app.world_mut();
    let mut objects = w.query::<(Entity, &Item, &VoxletHandoff)>();
    let study = w.get_resource::<FarStatus>();
    if let Some(s) = study {
        ensure!(s.error.is_none(), "proxy error: {:?}", s.error);
        println!(
            "{} groups active, {} fading, {} source placements covered",
            s.active,
            s.transitioning,
            s.shares.len()
        );
    }
    for kind in Kind::ALL {
        let mut count = [0; 4];
        for (id, item, pair) in objects.iter(w) {
            if item.kind == kind {
                ensure!(
                    !only_voxels || pair.voxel_share() == 1.,
                    "source mesh owns {kind:?}"
                );
                count[hud::ownership(pair, id, study)] += 1;
            }
        }
        println!("{kind:?} [mesh, fade, voxels, proxy] {count:?}");
        ensure!(count.iter().sum::<usize>() > 0, "missing {kind:?}");
    }
    if only_voxels {
        ensure!(
            w.query_filtered::<&InheritedVisibility, With<Mesh3d>>()
                .iter(w)
                .all(|v| !v.get()),
            "visible source mesh in the all-voxel view"
        );
    }
    let stats = app.sub_app(RenderApp).world().resource::<VoxletStats>();
    println!("{stats:?}");
    ensure!(
        stats.missing_instances == 0 && stats.batches > 0,
        "incomplete volume renderer output"
    );
    println!(
        "{} resident bytes, {} volume instances",
        stats.resident_bytes, stats.instances
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_camera_and_voxels_can_be_reversed() {
        let mut w = World::new();
        w.insert_resource(Time::<()>::default());
        w.resource_mut::<Time>()
            .advance_by(std::time::Duration::from_millis(50));
        w.insert_resource(AccumulatedMouseMotion::default());
        w.insert_resource(ButtonInput::<MouseButton>::default());
        let camera = w.spawn(Transform::IDENTITY).id();
        w.insert_resource(Walk {
            banner: "R I D G E",
            preset: Survey::new(0.6, 48., -53.).unwrap(),
            survey: None,
            height: 900.,
            camera,
            joints: vec![],
            phase: 0.5,
            time: 0.,
            paused: true,
            voxels: false,
            show_ui: true,
            factor: 1.,
            flight: None,
        });
        let press = |w: &mut World, codes: &[KeyCode]| {
            let mut buttons = ButtonInput::default();
            for k in codes {
                buttons.press(*k);
            }
            w.insert_resource(buttons);
            live(w);
        };
        press(&mut w, &[KeyCode::KeyF]);
        assert_eq!(
            *w.get::<Transform>(camera).unwrap(),
            w.resource::<Walk>().preset.pose(900.)
        );
        press(&mut w, &[KeyCode::KeyW]);
        assert!(w.resource::<Walk>().survey.unwrap().ppm > 0.6);
        press(&mut w, &[KeyCode::KeyL]);
        assert_eq!(w.resource::<Walk>().survey.unwrap().elevation, 7.);
        press(&mut w, &[KeyCode::KeyT, KeyCode::KeyG]);
        let v = w.resource::<Walk>().survey.unwrap();
        assert_eq!((v.elevation, v.ppm), (90., 2.5));
        press(&mut w, &[KeyCode::KeyO, KeyCode::KeyV]);
        assert!(w.resource::<Walk>().survey.is_none());
        assert_eq!(*w.get::<Transform>(camera).unwrap(), overlook());
        assert!(w.resource::<Walk>().voxels);
        press(&mut w, &[KeyCode::KeyW]);
        assert_ne!(*w.get::<Transform>(camera).unwrap(), overlook());
        press(&mut w, &[KeyCode::KeyR, KeyCode::KeyV]);
        assert_eq!(*w.get::<Transform>(camera).unwrap(), trail::view(0.5));
        assert!(!w.resource::<Walk>().voxels);
        press(&mut w, &[KeyCode::ArrowLeft]);
        assert!(w.resource::<Walk>().paused && w.resource::<Walk>().u() < 0.5);
    }
}

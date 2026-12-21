//! Walk over a wooded ridge, with actual leaf geometry crossing into voxels.
#[path = "../common/measure.rs"]
pub mod measure;
#[path = "../common/method.rs"]
mod method;
#[path = "../common/rami.rs"]
pub mod rami;
mod regions;
mod replay;
#[path = "../common/stand.rs"]
mod stand;
#[path = "../common/sway.rs"]
mod sway;
mod terrain;
#[path = "../common/trail.rs"]
mod trail;
mod trees;
use trail::view;

use anyhow::{Result, ensure};
use bevy::{
    app::PluginsState,
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{RenderPlugin, pipelined_rendering::PipelinedRenderingPlugin},
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_voxlets::*;
use clap::Parser;
use std::path::PathBuf;
use trees::Tree;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
#[derive(Parser)]
#[command(
    about = "Forest trail. Space pauses, arrows scrub, D toggles depth clipping, T cycles camera traversal."
)]
struct Args {
    #[command(flatten)]
    experiment: method::Experiment,
    /// Root containing assets/local/rami.
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// Directory containing the two 5 cm foliage bakes.
    #[arg(long, default_value = "bakes/forest")]
    bakes: PathBuf,
    /// Check procedural block intersections on the active ray-query backend.
    #[arg(long,conflicts_with_all=["pairs","review"])]
    check_queries: bool,
    /// Replay paired frames with the same near draws, then with voxlets.
    #[arg(long,requires="csv",value_parser=clap::value_parser!(u32).range(2..))]
    pairs: Option<u32>,
    #[arg(long, requires = "pairs")]
    csv: Option<PathBuf>,
    /// Add per-pass timestamps in the populated pass.
    #[arg(long, requires = "pairs")]
    profile: bool,
    /// Write trajectory samples, camera and shadow work and PNGs, without timing.
    #[arg(long, conflicts_with = "pairs")]
    review: Option<PathBuf>,
    /// Steps between captures over the path, including both endpoints.
    #[arg(long, default_value_t=10,value_parser=clap::value_parser!(u32).range(1..))]
    stride: u32,
    /// Number of intervals for the image replay.
    #[arg(long,default_value_t=120,value_parser=clap::value_parser!(u32).range(1..))]
    intervals: u32,
}

#[derive(Resource)]
struct Walk {
    camera: Entity,
    stand: Vec<Tree>,
    phase: f32,
    paused: bool,
}
fn pose(world: &mut World, u: f32) {
    let walk = world.resource::<Walk>();
    let cam = walk.camera;
    *world.get_mut::<Transform>(cam).unwrap() = view(u);
    world.resource_scope(|world, walk: Mut<Walk>| {
        for (i, t) in walk.stand.iter().enumerate() {
            world.get_mut::<sway::Sway>(t.joint).unwrap().0 =
                0.013 * (u * 16. + 0.92 * i as f32).sin();
        }
    });
}
fn live(w: &mut World) {
    let dt = w.resource::<Time>().delta_secs();
    let keys = w.resource::<ButtonInput<KeyCode>>();
    let toggle = keys.just_pressed(KeyCode::KeyD);
    let pause = keys.just_pressed(KeyCode::Space);
    let direction =
        i32::from(keys.pressed(KeyCode::ArrowRight)) - i32::from(keys.pressed(KeyCode::ArrowLeft));
    let cycle = keys.just_pressed(KeyCode::KeyT);
    if (toggle || cycle) && *w.resource::<VoxletExperiment>() == VoxletExperiment::Off {
        let mut settings = w.resource_mut::<VoxletSettings>();
        if toggle {
            settings.opaque_depth_clipping = !settings.opaque_depth_clipping;
        }
        if cycle {
            settings.traversal = match settings.traversal {
                VoxletTraversal::Auto => VoxletTraversal::PerInstance,
                VoxletTraversal::PerInstance => VoxletTraversal::TileLists,
                VoxletTraversal::TileLists => VoxletTraversal::RayQuery,
                VoxletTraversal::RayQuery => VoxletTraversal::Cuts,
                VoxletTraversal::Cuts => VoxletTraversal::Auto,
            };
        }
        println!(
            "Camera {:?}, opaque depth clipping {}",
            settings.traversal, settings.opaque_depth_clipping
        );
    }
    let mut walk = w.resource_mut::<Walk>();
    if pause {
        walk.paused = !walk.paused;
    }
    if direction != 0 {
        walk.paused = true;
        walk.phase = (walk.phase + dt * 0.25 * direction as f32).clamp(0., 1.);
    } else if !walk.paused {
        walk.phase = (walk.phase + dt / 12.) % 2.;
    }
    let u = 1. - (walk.phase - 1.).abs();
    pose(w, u);
}

fn setup(w: &mut World, headless: bool, a: &Args) -> Result<()> {
    let camera = trail::camera(w, headless);
    terrain::spawn(w);
    let stand = trees::spawn(w, a, camera)?;
    w.insert_resource(Walk {
        camera,
        stand,
        phase: 0.,
        paused: false,
    });
    Ok(())
}

fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(a.stride <= a.intervals, "stride exceeds path length");
    let headless = a.check_queries || a.pairs.is_some() || a.review.is_some();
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
                title: "Voxlets · Ridge trail".into(),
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
        .add_systems(
            PostUpdate,
            sway::apply.before(bevy::transform::TransformSystems::Propagate),
        );
    a.experiment.install(&mut app)?;
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    if a.check_queries {
        return regions::check(app.world(), &a.bakes);
    }
    setup(app.world_mut(), headless, &a)?;
    if headless {
        replay::run(&mut app, &a)?;
    } else {
        app.add_systems(Update, live);
        app.run();
    }
    Ok(())
}

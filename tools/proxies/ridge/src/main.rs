//! Experimental Wooded Ridge comparison. The ordinary example keeps the
//! same scene, controls and camera without depending on the proxy baker.
mod bake;
mod draw;
mod sweep;
mod timing;
#[path = "../../../../examples/wooded_ridge.rs"]
pub mod wooded;

use anyhow::{Context, Result};
use bevy::{
    prelude::*,
    render::renderer::{RenderDevice, RenderQueue},
};
use clap::{Parser, ValueEnum};
use ridge::{FarStatus, Walk};
use std::sync::{Arc, OnceLock};
use voxlets_proxies::{
    Mesh, Tile,
    paint::{Fit, Painting, Source},
};
use wooded::ridge;

#[derive(Clone, Copy, ValueEnum, PartialEq, Debug)]
enum Mode {
    Individual,
    Auto,
    Proxy,
}
#[derive(Clone, Copy, ValueEnum)]
enum Input {
    Trace,
    Queue,
    Cells,
    Bricks,
}

#[derive(Parser)]
#[command(group(clap::ArgGroup::new("measurement").args(["sweep","timings"])))]
#[command(
    about = "Wooded Ridge · F for far orbit, 1 individual trees, 2 automatic, 3 projection-only"
)]
struct Cli {
    #[command(flatten)]
    ridge: ridge::Args,
    /// Tree representation in the far orbit only.
    #[arg(long,value_enum,default_value_t=Mode::Auto)]
    trees: Mode,
    /// Submit all views, a three-view preview and a refinement, or one view at a time.
    #[arg(long,value_enum,default_value_t=Schedule::Whole,conflicts_with_all=["timings","sweep"])]
    schedule: Schedule,
    /// Source for the seven projected views, all at the coarsest mip.
    #[arg(long,value_enum,default_value_t=Input::Queue)]
    source: Input,
    /// Projection spacing in the example's world units.
    #[arg(long,default_value_t=0.5,conflicts_with_all=["timings","sweep"])]
    spacing: f32,
    /// Support lattice spacing in metres.
    #[arg(long,default_value_t=bake::PITCH)]
    pitch: f32,
    /// Number of fitted texels along each side of an unmerged face.
    #[arg(long, default_value_t = 1)]
    chart_side: u32,
    /// Write the fixed, tree-only quality sweep into this directory and quit.
    #[arg(long,conflicts_with_all=["capture","stream_report","bake_only","pitch","chart_side","trees","voxels","far","pine","overlook","ppm","azimuth","elevation"])]
    sweep: Option<std::path::PathBuf>,
    /// Measure the fixed recipes and deferred camera views in an optimized build.
    #[arg(long,conflicts_with_all=["capture","stream_report","bake_only","pitch","chart_side","trees","voxels","far","pine","overlook","ppm","azimuth","elevation","sweep","source"])]
    timings: Option<std::path::PathBuf>,
    /// Only profile the projection stages in the 2 m chart comparison.
    #[arg(long, requires = "timings")]
    projection_passes: bool,
    /// Compare projection budgets in a --timings or --sweep run at 2 m and 2x2.
    #[arg(long, requires = "measurement", conflicts_with_all=["source","projection_passes"])]
    trace_study: bool,
    /// Compare whole, progressive and sliced publication on the 2 m/2x2 recipe.
    #[arg(long,requires="timings",conflicts_with_all=["trace_study","projection_passes"])]
    schedule_study: bool,
    /// Compare field bounds with 2 m cells and 2×2 texels per face.
    /// Use `check` to count rays and compare meshes or `time` to measure GPU time.
    #[arg(long,value_enum,requires="timings",conflicts_with_all=["trace_study","schedule_study","projection_passes"])]
    bounds_study: Option<timing::BoundsStudy>,
    /// Choose what to place at each tree location during --bounds-study.
    #[arg(long, value_enum, default_value_t, requires = "bounds_study")]
    bounds_scene: timing::BoundsScene,
}

fn main() -> Result<()> {
    let mut cli = Cli::parse();
    if cli.timings.is_some() {
        cli.ridge.far = true;
    }
    let capture = cli.ridge.capture.is_some();
    let source = match cli.source {
        Input::Trace => Source::Trace,
        Input::Queue => Source::Queue,
        Input::Cells => Source::Cells,
        Input::Bricks => Source::Bricks,
    };
    let mut recipe = bake::Recipe::new(cli.pitch, cli.chart_side)?;
    anyhow::ensure!(
        cli.spacing.is_finite() && cli.spacing > 0.,
        "invalid projection spacing"
    );
    recipe.spacing = cli.spacing;
    recipe.batch = cli.schedule.capacity();
    recipe.reuse = source == Source::Queue;
    recipe.bounds = bake::default_bounds(source);
    let mut app = ridge::scene(
        "Wooded ridge",
        "WOODED RIDGE",
        wooded::layout,
        &cli.ridge,
        cli.ridge.headless() || cli.sweep.is_some() || cli.timings.is_some(),
        draw::install,
    )?;
    if cli.ridge.bake_only {
        return Ok(());
    }
    if let Some(dir) = cli.timings {
        return timing::run(
            &mut app,
            &dir,
            cli.projection_passes,
            cli.trace_study,
            cli.schedule_study,
            cli.bounds_study.map(|mode| (mode, cli.bounds_scene)),
        );
    }
    let w = app.world_mut();
    if let Some(dir) = cli.sweep {
        return sweep::run(w, source, &dir, cli.trace_study);
    }
    let device = w.resource::<RenderDevice>().clone();
    let d = device.wgpu_device();
    let (baker, groups) = bake::Baker::new(d, w, source, recipe, bake::TargetView::Deferred)?;
    let mut study = Study {
        groups,
        baker,
        mode: cli.trees,
        schedule: cli.schedule,
        pending: None,
    };
    if capture {
        let walk = w.resource::<Walk>();
        let queue = w.resource::<RenderQueue>();
        let mut charts = 0;
        let mut baked = 0;
        // Exercise exactly the live scheduling path. Only a requested
        // capture waits on the queue and inspects publication metadata.
        loop {
            study.progress(d, queue, walk)?;
            let Some(job) = &study.pending else { break };
            if let Some(mesh) = &job.slice.publication {
                let n = Context::with_context(bake::check(d, queue, mesh), || {
                    format!("tile {}", job.index)
                })?;
                if job.slice.end == 7 {
                    charts += n;
                    baked += 1;
                }
            } else {
                d.poll(wgpu::PollType::wait_indefinitely())?;
            }
            anyhow::ensure!(
                job.ready.get() == Some(&true),
                "missing or unsuccessful mesh publication"
            );
        }
        let display: u64 = study
            .groups
            .iter()
            .filter_map(|g| g.mesh.as_ref())
            .map(|m| m.bytes.display)
            .sum();
        println!(
            "Projection check · {baked} published nets, {charts} faces, {} triangles, {}×{} charts, {display} display bytes",
            2 * charts,
            recipe.side,
            recipe.side
        );
    }
    app.insert_resource(study)
        .init_resource::<FarStatus>()
        .add_systems(PostUpdate, update);
    ridge::show(app, cli.ridge)
}

struct Group {
    tile: Tile,
    members: Vec<Entity>,
    centre: Vec3,
    mesh: Option<Arc<Mesh>>,
    rejected: bool,
    share: u16,
    published: u16,
}

fn proxy_share(mode: Mode, density: f32) -> u16 {
    match mode {
        Mode::Individual => 0,
        Mode::Proxy => u16::MAX,
        Mode::Auto => {
            // Provisional visual handoff, measured independently per group.
            let t = ((1.05 - density) / (1.05 - 0.72)).clamp(0., 1.);
            (t * t * (3. - 2. * t) * 65535.).round() as u16
        }
    }
}

impl Group {
    fn target(&self, walk: &Walk, mode: Mode) -> u16 {
        if walk.voxels {
            return 0;
        }
        walk.survey.map_or(0, |v| {
            proxy_share(mode, v.density(self.centre, walk.height))
        })
    }
}

/// Only controls allocation and dispatch within one client-owned group.
#[derive(Clone, Copy, Debug, Default, ValueEnum, PartialEq, Eq)]
enum Schedule {
    /// Submit all projections at once.
    #[default]
    Whole,
    /// Publish the three axial views first, then refine with all four diagonals.
    Progressive,
    /// Budget one projection per submission, still publishing at three and seven.
    Sliced,
}
impl Schedule {
    fn capacity(self) -> usize {
        match self {
            Self::Whole => 7,
            Self::Progressive => 4,
            Self::Sliced => 1,
        }
    }
    fn next(self, done: usize) -> usize {
        match self {
            Self::Sliced => (done + 1).min(7),
            Self::Progressive if done < 3 => 3,
            _ => 7,
        }
    }
}
struct Pending {
    index: usize,
    ready: Arc<OnceLock<bool>>,
    slice: Slice,
}

struct Slice {
    job: Option<Painting>,
    publication: Option<Arc<Mesh>>,
    end: usize,
}
fn record(
    baker: &bake::Baker,
    d: &wgpu::Device,
    e: &mut wgpu::CommandEncoder,
    tile: Tile,
    previous: Option<Painting>,
    schedule: Schedule,
    stats: Option<&wgpu::Buffer>,
) -> Result<Slice> {
    let mut job = match previous {
        Some(x) => x,
        None => baker.start(d, e, tile)?,
    };
    let end = schedule.next(job.completed_views());
    while job.completed_views() < end {
        job.advance_batch(e, end - job.completed_views())?;
    }
    // Publish separate immutable atlases. Net vertices and draw commands
    // stay valid while the GPU accumulates more evidence behind the preview.
    let publication = match end {
        3 => Some(Arc::new(job.snapshot(e, Fit::Axes, false)?)),
        7 => Some(Arc::new(job.snapshot(e, Fit::Quadratic, false)?)),
        _ => None,
    };
    if let Some(read) = stats {
        e.copy_buffer_to_buffer(job.counters(), 0, read, 0, 256);
    }
    Ok(Slice {
        job: (end < 7).then_some(job),
        publication,
        end,
    })
}

#[derive(Resource)]
struct Study {
    groups: Vec<Group>,
    baker: bake::Baker,
    mode: Mode,
    pending: Option<Pending>,
    schedule: Schedule,
}

impl Study {
    // One group in flight. Complete its refinement before starting another
    // group. Toggling the view can hide it at any point, without cancelling
    // the last few projections or dropping the only copy of their evidence.
    fn progress(&mut self, d: &wgpu::Device, q: &wgpu::Queue, walk: &Walk) -> Result<()> {
        if self
            .pending
            .as_ref()
            .is_some_and(|p| p.ready.get().is_none())
        {
            return Ok(());
        }
        let mut resume = None;
        if let Some(p) = self.pending.take() {
            if p.ready.get() != Some(&true) {
                // A partial net must never mask its sources. Avoid retrying
                // an invalid generation every frame or starving later groups.
                self.groups[p.index].rejected = true;
                warn!(
                    "Far mesh {} unavailable. Keeping individual Voxlets",
                    p.index
                );
            } else {
                if let Some(mesh) = p.slice.publication {
                    self.groups[p.index].mesh = Some(mesh);
                }
                if let Some(job) = p.slice.job {
                    resume = Some((p.index, Some(job)));
                }
            }
            if resume.is_none() && self.groups.iter().all(|g| g.mesh.is_some() || g.rejected) {
                self.baker.trim();
            }
        }
        let Some((index, previous)) = resume.or_else(|| {
            self.groups
                .iter()
                .enumerate()
                .filter(|(_, g)| !g.rejected && g.mesh.is_none() && g.target(walk, self.mode) > 0)
                .max_by_key(|(_, g)| g.target(walk, self.mode))
                .map(|(i, _)| (i, None))
        }) else {
            return Ok(());
        };
        let mut e = d.create_command_encoder(&default());
        let slice = record(
            &self.baker,
            d,
            &mut e,
            self.groups[index].tile,
            previous,
            self.schedule,
            None,
        )?;
        let ready = Arc::new(OnceLock::new());
        let done = ready.clone();
        // Bevy chooses the source entities on the host. Check only the
        // indirect instance count once per geometry generation. Later
        // refinements reuse that geometry and need only a completion fence.
        if let Some(mesh) = &slice.publication
            && self.groups[index].mesh.is_none()
        {
            let bit = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Far mesh publication"),
                size: 4,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            e.copy_buffer_to_buffer(mesh.commands(), 4, &bit, 0, 4);
            let read = bit.clone();
            e.map_buffer_on_submit(&bit, wgpu::MapMode::Read, .., move |result| {
                let valid = result.is_ok()
                    && read
                        .slice(..)
                        .get_mapped_range()
                        .is_ok_and(|data| bytemuck::pod_read_unaligned::<u32>(&data) == 1);
                let _ = done.set(valid);
            });
        } else {
            e.on_submitted_work_done(move || {
                let _ = done.set(true);
            });
        }
        self.pending = Some(Pending {
            index,
            slice,
            ready,
        });
        q.submit([e.finish()]);
        Ok(())
    }
}

fn update(
    mut study: ResMut<Study>,
    mut hud: ResMut<FarStatus>,
    walk: Res<Walk>,
    keys: Res<ButtonInput<KeyCode>>,
    device: Res<RenderDevice>,
    q: Res<RenderQueue>,
) {
    if keys.just_pressed(KeyCode::Digit1) {
        study.mode = Mode::Individual
    }
    if keys.just_pressed(KeyCode::Digit2) {
        study.mode = Mode::Auto
    }
    if keys.just_pressed(KeyCode::Digit3) {
        study.mode = Mode::Proxy
    }
    if hud.error.is_none()
        && let Err(e) = study.progress(device.wgpu_device(), &q, &walk)
    {
        error!("Ridge projection bake failed: {e:#}");
        hud.error = Some(e.to_string());
    }
    let mode = study.mode;
    hud.side = study.baker.recipe.side;
    hud.pitch = study.baker.recipe.pitch;
    hud.mode = match (mode, walk.voxels) {
        (_, true) => "Individual (V)",
        (Mode::Individual, _) => "Individual",
        (Mode::Auto, _) => "Auto",
        (Mode::Proxy, _) => "Projection",
    };
    hud.total = study.groups.len();
    hud.ready = 0;
    hud.active = 0;
    hud.transitioning = 0;
    hud.shares.clear();
    let preview = study.pending.as_ref().map(|p| p.index);
    for (i, g) in study.groups.iter_mut().enumerate() {
        if g.mesh.is_none() {
            continue;
        }
        if preview != Some(i) {
            hud.ready += 1;
        }
        // Ease in the newly available tile over eight frames. Cached
        // diagnostic toggles remain instant and the camera controls LOD.
        g.published = g.published.saturating_add(8192);
        g.share = g.target(&walk, mode).min(g.published);
        if g.share > 0 {
            hud.active += 1;
            hud.transitioning += usize::from(g.share < u16::MAX);
            hud.shares.extend(g.members.iter().map(|&id| (id, g.share)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_schedule_visits_all_views_once_and_finishes() {
        for (schedule, expected) in [
            (Schedule::Whole, vec![7]),
            (Schedule::Progressive, vec![3, 7]),
            (Schedule::Sliced, vec![1, 2, 3, 4, 5, 6, 7]),
        ] {
            let mut seen = vec![];
            let mut n = 0;
            while n < 7 {
                let next = schedule.next(n);
                assert!(next > n && next <= n + schedule.capacity());
                seen.push(next);
                n = next;
            }
            assert_eq!(seen, expected);
        }
    }
    #[test]
    fn orbit_is_continuous_and_endpoints_can_be_forced() {
        assert_eq!(proxy_share(Mode::Auto, 0.6), u16::MAX);
        assert_eq!(proxy_share(Mode::Auto, 1.05), 0);
        assert_eq!(proxy_share(Mode::Proxy, 2.5), u16::MAX);
        assert_eq!(proxy_share(Mode::Individual, 0.3), 0);
        let mut last = u16::MAX;
        for i in 0..1000 {
            let next = proxy_share(Mode::Auto, 0.5 + i as f32 * 0.001);
            assert!(next <= last && last - next < 305);
            last = next;
        }
    }
}

//! Follow a single asset from its first visible level to full detail. This example
//! needs a GPU and runs without a window.
//!
//! Use `--check` to verify images, distant mesh inputs and transfers without
//! recording timings. Otherwise each trial is timed. Compare `.voxlets` files with
//! variants produced by the `stream` example in separate processes. Clear the
//! operating system's file cache before each `--label cold` run.
#[path = "common/packing.rs"]
mod packing;

use anyhow::{Result, anyhow, bail, ensure};
use bevy::{
    app::PluginsState,
    asset::LoadState,
    camera::{Hdr, RenderTarget},
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    light::CascadeShadowConfigBuilder,
    pbr::DefaultOpaqueRendererMethod,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        renderer::{RenderDevice, RenderQueue},
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_lodlets::*;
use clap::{Parser, ValueEnum};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const WIDTH: u32 = 1600;
const HEIGHT: u32 = 900;
const SETTLED_FRAMES: usize = 120;
/// Stop waiting for a draw after this interval.
const PATIENCE: Duration = Duration::from_secs(60);
/// `first_draw_ms` ends when the GPU finishes the first frame that submitted the
/// asset. Use `--check` for pixel verification. Peak values reset each trial.
const HEADER: &str = "file,label,trial,copies,pixel_error,jobs,batch_kib,staging_mib,compressed_mib,upload_mib,first_draw_ms,far_input_ms,detail_ms,frames,frame_median_ms,frame_p95_ms,frame_max_ms,settled_median_ms,settled_p95_ms,read_bytes,first_read_bytes,uploaded_bytes,decoded_bytes,read_ms,decode_ms,cpu_retained,trial_peak_staging,trial_peak_compressed,trial_peak_workspace,gpu_fields,trial_peak_gpu_fields,build";

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Cache {
    /// Run once after manually clearing the operating system's file cache.
    Cold,
    Warm,
}

#[derive(Parser)]
struct Args {
    /// Load this .voxlets or .voxstream path relative to --root.
    file: String,
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// Match the layout stored in the .voxstream file.
    #[command(flatten)]
    packing: packing::Packing,
    /// Check images and transfers without timing. Use --reference or multiple trials.
    #[arg(long, conflicts_with_all = ["label", "csv"])]
    check: bool,
    /// Require an identical full-detail image from this alternative file under
    /// --root.
    #[arg(long, requires = "check")]
    reference: Option<String>,
    #[arg(long, value_enum, required_unless_present = "check")]
    label: Option<Cache>,
    #[arg(long, default_value_t = 1)]
    trials: usize,
    /// Arrange this many copies of the asset in a square grid.
    #[arg(long, default_value_t = 1)]
    copies: u32,
    /// Set the allowed pixel error. The default requests the finest level.
    #[arg(long, default_value_t = 0.01)]
    pixel_error: f32,
    #[arg(long, default_value_t = 4)]
    jobs: usize,
    #[arg(long, default_value_t = 1024)]
    batch_kib: u32,
    #[arg(long, default_value_t = 8)]
    staging_mib: u32,
    #[arg(long, default_value_t = 4)]
    compressed_mib: u32,
    #[arg(long, default_value_t = 4)]
    upload_mib: u32,
    /// Append each trial's timings to this CSV file.
    #[arg(long, default_value = "bakes/stream/timings.csv")]
    csv: PathBuf,
}

#[derive(Resource)]
struct Shot {
    asset: Handle<VoxletAsset>,
    camera: Entity,
    target: RenderTarget,
    copies: u32,
    pixel_error: f32,
    placed: Vec<Entity>,
}

/// Position the copies and camera in the update that completes the load.
fn place(
    mut shot: ResMut<Shot>,
    assets: Res<Assets<VoxletAsset>>,
    mut poses: Query<&mut Transform>,
    mut commands: Commands,
) {
    if !shot.placed.is_empty() {
        return;
    }
    let Some(asset) = assets.get(&shot.asset) else {
        return;
    };
    let grid = asset.grid(0);
    let size = grid.upper() - grid.lower;
    let centre = (grid.lower + grid.upper()) * 0.5;
    let side = (shot.copies as f32).sqrt().ceil() as u32;
    let step = size.max_element() * 1.05;
    let half = (side - 1) as f32 * 0.5;
    for i in 0..shot.copies {
        let cell = Vec3::new((i % side) as f32 - half, 0., -((i / side) as f32));
        let mut item = Voxlet::new(shot.asset.clone());
        item.seed = Some(i + 1);
        item.pixel_error = shot.pixel_error;
        let id = commands
            .spawn((item, Transform::from_translation(cell * step - centre)))
            .id();
        shot.placed.push(id);
    }
    let distance = size.length() * 0.5 / (std::f32::consts::FRAC_PI_8).sin();
    let mut pose = poses.get_mut(shot.camera).unwrap();
    *pose = Transform::from_translation(Vec3::new(0.35, 0.25, 1.).normalize() * distance)
        .looking_at(Vec3::ZERO, Vec3::Y);
}

fn stats(app: &App) -> (VoxletStats, VoxletStreamStats) {
    let w = app.sub_app(RenderApp).world();
    (*w.resource(), *w.resource())
}

/// Advance one frame and wait for the GPU to finish rendering.
fn frame(app: &mut App, d: &RenderDevice) -> Result<()> {
    app.update();
    d.wgpu_device().poll(wgpu::PollType::wait_indefinitely())?;
    Ok(())
}

/// Measure a full frame in milliseconds during a timed trial.
fn timed_frame(app: &mut App, d: &RenderDevice) -> Result<f64> {
    let start = Instant::now();
    frame(app, d)?;
    Ok(start.elapsed().as_secs_f64() * 1e3)
}

fn percentile(times: &mut [f64], q: usize) -> f64 {
    times.sort_by(f64::total_cmp);
    times[(times.len() * q).div_ceil(100).max(1) - 1]
}

/// Check whether the fallback can be copied into a separate GPU buffer for distant
/// geometry.
fn far_input(app: &App, id: AssetId<VoxletAsset>) -> Result<bool> {
    let w = app.sub_app(RenderApp).world();
    let d = w.resource::<RenderDevice>().wgpu_device();
    let mut e = d.create_command_encoder(&default());
    let ready = w
        .resource::<VoxletFields>()
        .gather(d, &mut e, &[id])
        .is_some();
    if ready {
        w.resource::<RenderQueue>().submit([e.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely())?;
    }
    Ok(ready)
}

/// Capture the camera image after the view has settled.
fn image(app: &mut App, d: &RenderDevice) -> Result<Vec<u8>> {
    let target = app.world().resource::<Shot>().target.clone();
    let (send, recv) = std::sync::mpsc::channel();
    app.world_mut()
        .spawn(Screenshot(target))
        .observe(move |event: On<ScreenshotCaptured>| {
            let _ = send.send(event.image.clone());
        });
    for _ in 0..12 {
        frame(app, d)?;
        if let Ok(image) = recv.try_recv() {
            return image.data.ok_or_else(|| anyhow!("capture has no pixels"));
        }
    }
    bail!("capture timed out")
}

/// Start a fresh trial for `file` with reset counters and peaks.
fn request(app: &mut App, file: &str) -> AssetId<VoxletAsset> {
    app.sub_app_mut(RenderApp)
        .insert_resource(VoxletStreamStats::default());
    let handle: Handle<VoxletAsset> = app.world().resource::<AssetServer>().load(file.to_owned());
    let id = handle.id();
    app.world_mut().resource_mut::<Shot>().asset = handle;
    id
}

/// Require a camera draw with every instance present. Shadows alone are insufficient.
/// Fail on load errors, impossible budgets or timeout.
fn drawn(app: &App, file: &str, id: AssetId<VoxletAsset>, start: Instant) -> Result<bool> {
    if let LoadState::Failed(e) = app.world().resource::<AssetServer>().load_state(id) {
        bail!("{file}: {e}");
    }
    let (s, t) = stats(app);
    ensure!(t.failed_levels == 0, "{file}: streaming fault {t:?}");
    ensure!(
        t.over_budget_levels == 0,
        "{file}: {} mips exceed --staging-mib or --compressed-mib. Raise them or use smaller chunks",
        t.over_budget_levels
    );
    ensure!(
        start.elapsed() < PATIENCE,
        "{file}: no progress after a minute, {s:?} {t:?}"
    );
    Ok(s.camera_level.is_some() && s.missing_instances == 0)
}

fn unload(app: &mut App, d: &RenderDevice) -> Result<()> {
    let w = app.world_mut();
    let placed = std::mem::take(&mut w.resource_mut::<Shot>().placed);
    w.resource_mut::<Shot>().asset = default();
    for id in placed {
        w.despawn(id);
    }
    // Wait for idle buffers to be released before starting the next trial.
    for _ in 0..1000 {
        frame(app, d)?;
        let (s, t) = stats(app);
        if s.resident_levels == 0 && t.staging_bytes == 0 && t.active_jobs == 0 {
            return Ok(());
        }
    }
    bail!("previous trial was not released: {:?}", stats(app))
}

/// Reject a layout mismatch so the warm-up and reference image use the same record
/// format as the streamed file.
fn check_layout(asset: &VoxletAsset, settings: &VoxletSettings) -> Result<()> {
    if let Some(dir) = asset.directory() {
        let l = dir.layout();
        ensure!(
            l.encoding == settings.encoding && l.sparse == settings.sparse_directory,
            "pass --encoding and --sparse-directory for the packaged layout {l:?}"
        );
    }
    Ok(())
}

fn loaded(app: &App, id: AssetId<VoxletAsset>) -> Result<VoxletAsset> {
    let assets = app.world().resource::<Assets<VoxletAsset>>();
    assets
        .get(id)
        .cloned()
        .ok_or_else(|| anyhow!("asset disappeared"))
}

/// Compile the selected layout's rendering pipelines before starting the timer.
fn warm_up(app: &mut App, d: &RenderDevice) -> Result<()> {
    let grid = Grid {
        lower: Vec3::splat(-0.5),
        edge: 0.25,
        dims: UVec3::splat(4),
    };
    let cell = [0xff00, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0];
    let level = Level::pack(grid, Fit::Scalar, (0..64).map(|i| (i, cell)))?;
    let asset = VoxletAsset::from(Voxels::exact([0; 16], vec![level])?);
    let w = app.world_mut();
    let handle = w.resource_mut::<Assets<VoxletAsset>>().add(asset);
    w.resource_mut::<Shot>().asset = handle;
    for _ in 0..30 {
        frame(app, d)?;
    }
    ensure!(stats(app).0.batches > 0, "warm-up drew nothing");
    unload(app, d)
}

fn build(args: &Args, root: &Path) -> App {
    let mut app = App::new();
    app.insert_resource(DefaultOpaqueRendererMethod::deferred())
        .add_plugins(
            DefaultPlugins
                .set(RenderPlugin {
                    synchronous_pipeline_compilation: true,
                    ..default()
                })
                .set(AssetPlugin {
                    file_path: root.to_string_lossy().into_owned(),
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
        .add_plugins(LodletsPlugin)
        .insert_resource(VoxletStreaming {
            paused: false,
            batch_bytes: u64::from(args.batch_kib) << 10,
            staging_bytes: u64::from(args.staging_mib) << 20,
            compressed_bytes: u64::from(args.compressed_mib) << 20,
            jobs: args.jobs,
        })
        .add_systems(Update, place);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    app.sub_app_mut(RenderApp)
        .insert_resource(VoxletFields::default());
    let w = app.world_mut();
    {
        let mut s = w.resource_mut::<VoxletSettings>();
        args.packing.set(&mut s);
        // Keep sampling independent of frame number so different loading times do not
        // change the comparison image.
        s.sampling = VoxletSampling::Instance;
        s.upload_bytes_per_frame = (args.upload_mib as usize) << 20;
    }
    let target = w
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            WIDTH,
            HEIGHT,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let target = RenderTarget::Image(target.into());
    let camera = w
        .spawn((
            Camera3d::default(),
            Hdr,
            Msaa::Off,
            target.clone(),
            DepthPrepass,
            DeferredPrepass,
            MotionVectorPrepass,
            NormalPrepass,
            Transform::default(),
        ))
        .id();
    w.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.5, 1., 0.7).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 2,
            maximum_distance: 100.,
            ..default()
        }
        .build(),
    ));
    w.insert_resource(Shot {
        asset: default(),
        camera,
        target,
        copies: 1,
        pixel_error: args.pixel_error,
        placed: vec![],
    });
    app
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.label != Some(Cache::Cold) || args.trials == 1,
        "a second trial in one process is never cold"
    );
    ensure!(args.trials > 0 && args.copies > 0, "nothing to run");
    ensure!(
        !args.check || args.reference.is_some() || args.trials > 1,
        "one trial has nothing to compare with. Pass --reference or more --trials"
    );
    ensure!(args.upload_mib > 0, "zero upload bytes pause refinement");
    let root = args.root.canonicalize()?;
    let mut app = build(&args, &root);
    let d = app.world().resource::<RenderDevice>().clone();
    warm_up(&mut app, &d)?;
    let empty = image(&mut app, &d)?;
    app.world_mut().resource_mut::<Shot>().copies = args.copies;
    match args.label {
        Some(label) => measure(&mut app, &d, &args, &root, label),
        None => check(&mut app, &d, &args, &empty),
    }
}

/// Wait for the requested detail before capturing the camera image.
fn detailed(app: &mut App, d: &RenderDevice, file: &str) -> Result<Vec<u8>> {
    let id = request(app, file);
    finish(app, d, file, id)?;
    let settings = *app.world().resource::<VoxletSettings>();
    check_layout(&loaded(app, id)?, &settings)?;
    image(app, d)
}

fn finish(app: &mut App, d: &RenderDevice, file: &str, id: AssetId<VoxletAsset>) -> Result<()> {
    let start = Instant::now();
    loop {
        frame(app, d)?;
        if drawn(app, file, id, start)? && stats(app).0.fallback_instances == 0 {
            return Ok(());
        }
    }
}

fn check(app: &mut App, d: &RenderDevice, args: &Args, empty: &[u8]) -> Result<()> {
    let mut expected = None;
    if let Some(file) = &args.reference {
        let pixels = detailed(app, d, file)?;
        ensure!(pixels != empty, "{file}: reference is invisible");
        expected = Some(pixels);
        unload(app, d)?;
    }
    let pause = |app: &mut App, paused| {
        app.world_mut().resource_mut::<VoxletStreaming>().paused = paused;
    };
    let settings = *app.world().resource::<VoxletSettings>();
    for trial in 0..args.trials {
        // Check that the fallback can appear on screen and supply distant geometry by
        // itself.
        pause(app, true);
        let id = request(app, &args.file);
        let start = Instant::now();
        loop {
            frame(app, d)?;
            if drawn(app, &args.file, id, start)? {
                break;
            }
        }
        let asset = loaded(app, id)?;
        check_layout(&asset, &settings)?;
        let first = image(app, d)?;
        ensure!(first != empty, "trial {trial}: the first mip is invisible");
        ensure!(far_input(app, id)?, "trial {trial}: no far mesh input");
        let t = stats(app).1;
        ensure!(
            t.bytes_read == 0 && t.loading_levels == 0,
            "trial {trial}: a finer read was not held back {t:?}"
        );

        pause(app, false);
        finish(app, d, &args.file, id)?;
        let (s, t) = stats(app);
        let limits = *app.world().resource::<VoxletStreaming>();
        ensure!(
            t.peak_staging_bytes <= limits.staging_bytes
                && t.peak_compressed_bytes <= limits.compressed_bytes,
            "trial {trial}: budget exceeded {t:?}"
        );
        if let Some(dir) = asset.directory() {
            ensure!(
                (t.published_levels > 0 || dir.levels().len() == 1)
                    && t.bytes_read + dir.head_len() <= dir.file_len(),
                "trial {trial}: unexpected transfers {t:?}"
            );
        }
        let pixels = image(app, d)?;
        let same = expected.get_or_insert_with(|| pixels.clone());
        ensure!(
            pixels == *same,
            "trial {trial}: full detail differs from the reference"
        );
        println!(
            "{} trial {trial}: fallback visible, far input ready, full detail matches. {} finer bytes read, {} mips published, {} field bytes",
            args.file, t.bytes_read, t.published_levels, s.field_bytes
        );
        unload(app, d)?;
    }
    println!(
        "{} trials passed against {}. Nothing was timed.",
        args.trials,
        args.reference.as_deref().unwrap_or("the first trial")
    );
    Ok(())
}

fn measure(app: &mut App, d: &RenderDevice, args: &Args, root: &Path, label: Cache) -> Result<()> {
    if let Some(dir) = args.csv.parent() {
        fs::create_dir_all(dir)?;
    }
    let exists = args.csv.exists();
    if exists {
        ensure!(
            fs::read_to_string(&args.csv)?.lines().next() == Some(HEADER),
            "{} has other columns. Choose another --csv",
            args.csv.display()
        );
    }
    let mut csv = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.csv)?;
    if !exists {
        writeln!(csv, "{HEADER}")?;
    }
    let build = if cfg!(debug_assertions) {
        println!("Debug build. Use --release for reported times.");
        "debug"
    } else {
        "release"
    };
    let settings = *app.world().resource::<VoxletSettings>();
    for trial in 0..args.trials {
        let start = Instant::now();
        let id = request(app, &args.file);
        let (mut first, mut far, mut detail) = (None, None, None);
        let mut times = vec![];
        let (mut uploaded, mut peak) = (0, 0);
        let (first, far, detail) = loop {
            times.push(timed_frame(app, d)?);
            let now = start.elapsed();
            let s = stats(app).0;
            uploaded += s.uploaded_bytes;
            peak = peak.max(s.peak_field_bytes);
            if drawn(app, &args.file, id, start)? {
                first.get_or_insert(now);
                if s.fallback_instances == 0 {
                    detail.get_or_insert(now);
                }
            }
            if far.is_none() && far_input(app, id)? {
                far = Some(start.elapsed());
            }
            if let (Some(first), Some(far), Some(detail)) = (first, far, detail) {
                break (first, far, detail);
            }
        };
        let mut settled = (0..SETTLED_FRAMES)
            .map(|_| timed_frame(app, d))
            .collect::<Result<Vec<_>>>()?;
        let (s, t) = stats(app);
        let asset = loaded(app, id)?;
        check_layout(&asset, &settings)?;
        let file_bytes = fs::metadata(root.join(&args.file))?.len();
        let (read, head) = asset.directory().map_or((file_bytes, file_bytes), |dir| {
            (dir.head_len() + t.bytes_read, dir.head_len())
        });
        let [first, far, detail] = [first, far, detail].map(|t| t.as_secs_f64() * 1e3);
        let max = times.iter().copied().fold(0., f64::max);
        writeln!(
            csv,
            "{},{label:?},{trial},{},{},{},{},{},{},{},{first:.3},{far:.3},{detail:.3},{},{:.3},{:.3},{max:.3},{:.3},{:.3},{read},{head},{uploaded},{},{:.3},{:.3},{},{},{},{},{},{peak},{build}",
            args.file,
            args.copies,
            args.pixel_error,
            args.jobs,
            args.batch_kib,
            args.staging_mib,
            args.compressed_mib,
            args.upload_mib,
            times.len(),
            percentile(&mut times, 50),
            percentile(&mut times, 95),
            percentile(&mut settled, 50),
            percentile(&mut settled, 95),
            t.bytes_decoded,
            t.read_us as f64 / 1e3,
            t.decode_us as f64 / 1e3,
            asset.cpu_bytes(),
            t.peak_staging_bytes,
            t.peak_compressed_bytes,
            t.peak_workspace_bytes,
            s.field_bytes,
        )?;
        println!(
            "{} {label:?} {trial}: first draw {first:.2} ms, far input {far:.2} ms, detail {detail:.2} ms, {read} bytes read",
            args.file
        );
        unload(app, d)?;
    }
    println!("Rows appended to {}", args.csv.display());
    Ok(())
}

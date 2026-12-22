//! Open each field as a streamed file before the first frame. The scene keeps its
//! placements, distance transitions and camera path.
#[path = "../common/policy.rs"]
mod policy;

use super::*;
use bevy::render::renderer::RenderDevice;
use policy::Policy;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};
use voxlets_core::stream::{Directory, Layout};

const DEFAULT: Policy = if cfg!(feature = "zstd") {
    Policy::Hybrid
} else {
    Policy::Raw
};

#[derive(clap::Args)]
pub struct Streaming {
    /// Stream .voxstream files using the selected encoding and directory layout.
    #[arg(long)]
    pub streamed: bool,
    /// Choose compression. Only raw works without --features zstd.
    #[arg(long, value_enum, default_value_t = DEFAULT, requires = "streamed")]
    policy: Policy,
    /// Set the decoded chunk size in KiB. Zero keeps each field whole.
    #[arg(long, default_value_t = 0, requires = "streamed")]
    chunk_kib: u32,
}

/// Opening time for files just written by this process. Treat this as a warm-cache
/// measurement. Available only with `--stream-timing`.
#[derive(Resource, Clone, Copy)]
pub struct Opened {
    pub files: usize,
    pub time: Duration,
}

/// Find the largest decoded chunk and largest stored read across finer levels, in
/// bytes.
fn needs(d: &Directory) -> (u64, u64) {
    let mut most = (0, 0);
    for k in 0..d.levels().len() - 1 {
        let chunks = d.field_chunks(k);
        let cut = d.cut_chunk(k).map_or(0, |c| u64::from(c.stored));
        for (i, c) in chunks.iter().enumerate() {
            let tail = if i + 1 == chunks.len() { cut } else { 0 };
            most.0 = most.0.max(u64::from(c.decoded));
            most.1 = most.1.max(u64::from(c.stored) + tail);
        }
    }
    most
}

impl Streaming {
    pub(super) fn convert(&self, w: &mut World, root: &Path, timed: bool) -> Result<()> {
        if !self.streamed {
            return Ok(());
        }
        let dir = root.join("bakes/ridge/stream");
        fs::create_dir_all(&dir)?;
        let settings = *w.resource::<VoxletSettings>();
        let layout = Layout {
            encoding: settings.encoding,
            sparse: settings.sparse_directory,
        };
        let label = self.policy.label(layout, self.chunk_kib);
        let mut assets = w.resource_mut::<Assets<VoxletAsset>>();
        let ids: Vec<_> = assets.iter().map(|(id, _)| id).collect();
        let (mut before, mut after, mut stored) = (0, 0, 0);
        let mut most = (0, 0);
        let mut time = Duration::ZERO;
        for (i, id) in ids.iter().copied().enumerate() {
            let asset = assets.get(id).unwrap();
            before += asset.cpu_bytes();
            let path = dir.join(format!("{}-{i}-{label}.voxstream", std::process::id()));
            let mut out = BufWriter::new(File::create(&path)?);
            let data = asset
                .decoded()
                .ok_or_else(|| anyhow::anyhow!("field is already streamed"))?;
            let file = self.policy.write(data, layout, self.chunk_kib, &mut out)?;
            out.flush()?;
            drop(out);
            stored += file.file_len();
            let (staging, compressed) = needs(&file);
            most = (staging.max(most.0), compressed.max(most.1));
            let start = timed.then(Instant::now);
            let asset = VoxletAsset::open_file(&path)?;
            if let Some(start) = start {
                time += start.elapsed();
            }
            // On Unix the open file remains readable after its name is removed.
            #[cfg(unix)]
            fs::remove_file(&path)?;
            after += asset.cpu_bytes();
            assets.insert(id, asset)?;
        }
        println!(
            "{} fields streamed as {label} · {stored} file bytes, {before} → {after} CPU bytes retained",
            ids.len()
        );
        if timed {
            w.insert_resource(Opened {
                files: ids.len(),
                time,
            });
        }
        // Raise each hard limit enough to fit even a field stored as one large chunk.
        let mut limits = w.resource_mut::<VoxletStreaming>();
        if most.0 > limits.staging_bytes || most.1 > limits.compressed_bytes {
            limits.staging_bytes = limits.staging_bytes.max(most.0);
            limits.compressed_bytes = limits.compressed_bytes.max(most.1);
            println!(
                "Raised limits to {} staging and {} compressed bytes for the largest chunk",
                limits.staging_bytes, limits.compressed_bytes
            );
        }
        Ok(())
    }
}

/// Return the current counters or fail on a streaming error or hard limit violation.
pub(super) fn check(app: &App) -> Result<VoxletStreamStats> {
    let limits = app.world().resource::<VoxletStreaming>();
    let t = *app
        .sub_app(RenderApp)
        .world()
        .resource::<VoxletStreamStats>();
    ensure!(
        t.failed_levels == 0
            && t.over_budget_levels == 0
            && t.peak_staging_bytes <= limits.staging_bytes
            && t.peak_compressed_bytes <= limits.compressed_bytes,
        "streaming fault or exceeded budget {t:?}"
    );
    Ok(t)
}

/// Wait for 40 consecutive frames with no active jobs or loading levels. Report
/// deferred detail even when the residency budget prevents further loading. Fail if
/// the stream never settles.
pub(super) fn settle(app: &mut App) -> Result<()> {
    let device = app.world().resource::<RenderDevice>().clone();
    let mut quiet = 0;
    for _ in 0..20_000 {
        app.update();
        device
            .wgpu_device()
            .poll(wgpu::PollType::wait_indefinitely())?;
        let t = check(app)?;
        let busy = t.loading_levels > 0 || t.active_jobs > 0;
        quiet = if busy { 0 } else { quiet + 1 };
        if quiet == 40 {
            let s = app.sub_app(RenderApp).world().resource::<VoxletStats>();
            println!(
                "Streaming settled · {} mips published, {} finer bytes read, {} deferred by budgets, {} fallback instances, {} faults",
                t.published_levels,
                t.bytes_read,
                t.deferred_levels,
                s.fallback_instances,
                t.failed_levels
            );
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    anyhow::bail!("streaming never settled {:?}", check(app)?)
}

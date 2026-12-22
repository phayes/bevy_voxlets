//! Replace every decoded field with a range-readable file before the first
//! frame. Placement, handoff and camera replay stay identical.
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
    /// Range-read fields from .voxstream files instead of keeping them decoded.
    /// Uses --encoding and --sparse-directory.
    #[arg(long)]
    pub streamed: bool,
    /// Compression policy. Everything except raw needs --features zstd.
    #[arg(long, value_enum, default_value_t = DEFAULT, requires = "streamed")]
    policy: Policy,
    /// Decoded KiB per chunk. Zero keeps whole mips.
    #[arg(long, default_value_t = 0, requires = "streamed")]
    chunk_kib: u32,
}

/// Cost of opening the files that this process has just written, so their
/// contents were in the file cache. Never report it as a cold load. Present
/// only with --stream-timing.
#[derive(Resource, Clone, Copy)]
pub struct Opened {
    pub files: usize,
    pub time: Duration,
}

/// Staging and compressed bytes that the largest finer read needs.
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
            // The open handle keeps the data readable for this process only.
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
        // Whole mips can exceed the defaults, which are hard limits.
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

/// Reject faults and exceeded budgets in any frame.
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

/// Update until nothing has been loading for a while. Mips held back by the
/// residency budget are reported, not treated as faults.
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

//! Cold starts, cuts between viewpoints and a temporary budget reduction.
//! Wait for the GPU after each frame so each change in the counters covers one frame.
//! Use `--stream-timing` to record elapsed times.
use super::*;
use bevy::render::renderer::RenderDevice;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

/// Write one row per frame. Streaming adds transfer counters and fails the run on a
/// streaming fault or a hard budget violation. Read completion can vary between runs.
/// Enable `timed` to include elapsed times.
pub(super) fn run(app: &mut App, path: &Path, streamed: bool, timed: bool) -> Result<()> {
    let d = app.world().resource::<RenderDevice>().clone();
    let mut csv = BufWriter::new(File::create(path)?);
    write!(
        csv,
        "frame,budget,indexed,levels,original,fields,shared,index,instances,peak,moved,uploaded,scratch,fallback,missing,over_budget,index_fallback"
    )?;
    if streamed {
        write!(
            csv,
            ",loading,deferred,read,decoded,copied,published,cancelled,stale,failed,staging,run_peak_staging,run_peak_compressed,run_peak_workspace,cut_cpu"
        )?;
    }
    if timed {
        write!(csv, ",ms,read_us,decode_us")?;
    }
    writeln!(csv)?;
    for i in 0..112 {
        let w = app.world_mut();
        let mut walk = w.resource_mut::<Walk>();
        walk.phase = (i as f32 / 55.).min(2.);
        walk.flight = match i {
            24..40 | 80..96 => Some(overlook()),
            40..56 => Some(pine_view()),
            _ => None,
        };
        walk.voxels = (40..56).contains(&i);
        walk.time = i as f32 / 30.;
        let budget = match i {
            48..80 => 32,
            80..96 => 64,
            _ => 128,
        } << 20;
        let indexed = (56..96).contains(&i);
        let mut settings = w.resource_mut::<VoxletSettings>();
        settings.resident_bytes = budget;
        settings.upload_bytes_per_frame = 8 << 20;
        settings.traversal = if indexed {
            VoxletTraversal::TileLists
        } else {
            VoxletTraversal::Auto
        };
        apply(w);
        let start = timed.then(std::time::Instant::now);
        app.update();
        d.wgpu_device().poll(wgpu::PollType::wait_indefinitely())?;
        let time = start.map(|t| t.elapsed());
        let s = app.sub_app(RenderApp).world().resource::<VoxletStats>();
        ensure!(s.missing_instances == 0 && s.packed_bytes == 0 && s.batches > 0);
        write!(
            csv,
            "{i},{budget},{indexed},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            s.resident_levels,
            s.original_bytes,
            s.field_bytes,
            s.shared_bytes,
            s.index_bytes,
            s.instance_bytes,
            s.peak_field_bytes,
            s.moved_bytes,
            s.uploaded_bytes,
            s.encode_scratch_bytes,
            s.fallback_instances,
            s.missing_instances,
            s.pinned_excess_bytes,
            s.index_fallback_views
        )?;
        if streamed {
            let t = streamed::check(app)?;
            write!(
                csv,
                ",{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                t.loading_levels,
                t.deferred_levels,
                t.bytes_read,
                t.bytes_decoded,
                t.bytes_copied,
                t.published_levels,
                t.cancelled_levels,
                t.stale_pieces,
                t.failed_levels,
                t.staging_bytes,
                t.peak_staging_bytes,
                t.peak_compressed_bytes,
                t.peak_workspace_bytes,
                t.cut_bytes
            )?;
            if let Some(time) = time {
                let ms = time.as_secs_f64() * 1e3;
                write!(csv, ",{ms:.3},{},{}", t.read_us, t.decode_us)?;
            }
        }
        writeln!(csv)?;
    }
    csv.flush()?;
    if streamed {
        streamed::settle(app)?;
        ensure!(
            streamed::check(app)?.published_levels > 0,
            "no finer mip was ever published"
        );
        if timed {
            let opened = app.world().resource::<streamed::Opened>();
            println!(
                "Opened {} files in {:.1} ms with a warm file cache. This run had just written them",
                opened.files,
                opened.time.as_secs_f64() * 1e3
            );
        }
    }
    Ok(())
}

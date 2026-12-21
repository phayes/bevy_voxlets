//! Cold starts, cuts between viewpoints and a temporary budget reduction.
//! No frame timers. Poll on each frame so the deltas describe one frame in flight.
use super::*;
use bevy::render::renderer::RenderDevice;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

pub(super) fn run(app: &mut App, path: &Path) -> Result<()> {
    let d = app.world().resource::<RenderDevice>().clone();
    let mut csv = BufWriter::new(File::create(path)?);
    writeln!(
        csv,
        "frame,budget,indexed,levels,original,fields,shared,index,instances,peak,moved,uploaded,scratch,fallback,missing,over_budget,index_fallback"
    )?;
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
        app.update();
        d.wgpu_device().poll(wgpu::PollType::wait_indefinitely())?;
        let s = app.sub_app(RenderApp).world().resource::<VoxletStats>();
        ensure!(s.missing_instances == 0 && s.packed_bytes == 0 && s.batches > 0);
        writeln!(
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
    }
    csv.flush()?;
    Ok(())
}

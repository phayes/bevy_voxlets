//! Static stand replay. Keep atomic counters off every timestamped frame.
use super::*;
use std::{fs, io::Write};

pub(super) fn run(
    app: &mut App,
    args: &Args,
    camera: Entity,
    mut candidates: Vec<cuts::Candidate>,
) -> Result<()> {
    let device = app.world().resource::<RenderDevice>().clone();
    let d = device.wgpu_device();
    let period = app.world().resource::<RenderQueue>().get_timestamp_period();
    let folder = args.study_dir.as_ref().unwrap();
    fs::create_dir_all(folder)?;
    let probe =
        VoxletPassProbe::new(d).ok_or_else(|| anyhow::anyhow!("GPU timestamps required"))?;
    let mut times = fs::File::create(folder.join("times.csv"))?;
    writeln!(
        times,
        "policy,round,frame,camera_ms,shadow0_ms,shadow1_ms,copy_ms,resident_bytes,table_bytes,instance_bytes,levels"
    )?;
    app.sub_app_mut(RenderApp).insert_resource(probe.clone());
    // Select candidates using round zero only. Reverse the order for the
    // independent timing report. Keep jitter, history and seeds paired.
    for round in 0..2 {
        for case in &candidates {
            case.install(app)?;
            app.world_mut()
                .entity_mut(camera)
                .insert(TemporalAntiAliasing::default());
            for _ in 0..32 {
                app.update();
            }
            for frame in 0..args.pairs {
                app.update();
                let [camera, s0, s1, copy, _] = measure::pass_times(d, &probe, period)?;
                let s = case.stats(app, args.count)?;
                ensure!(
                    camera > 0. && s0 > 0. && s1 > 0.,
                    "missing camera or light pass"
                );
                writeln!(
                    times,
                    "{},{round},{frame},{camera},{s0},{s1},{copy},{},{},{},{}",
                    case.id,
                    s.resident_bytes,
                    s.cut_table_bytes,
                    s.instance_bytes,
                    s.resident_levels
                )?;
            }
        }
        candidates.reverse();
    }
    app.sub_app_mut(RenderApp)
        .world_mut()
        .remove_resource::<VoxletPassProbe>();
    let counts = VoxletWorkProbe::new(d);
    let staging = counts.readback().clone();
    app.sub_app_mut(RenderApp).insert_resource(counts);
    let mut work = fs::File::create(folder.join("work.csv"))?;
    writeln!(
        work,
        "policy,frame,pass,rays,intersections,steps,empty_jumps,coarse_steps,hits,splats,selections"
    )?;
    for case in &candidates {
        case.install(app)?;
        app.world_mut()
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());
        for _ in 0..32 {
            app.update();
        }
        for frame in 0..8 {
            app.update();
            case.stats(app, args.count)?;
            let bytes = measure::read(d, &staging)?;
            ensure!(bytes.len() == 64, "unexpected counter size");
            for (label, data) in ["camera", "shadows"]
                .into_iter()
                .zip(bytes.as_chunks::<32>().0)
            {
                let counts = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_ne_bytes)
                    .collect::<Vec<_>>();
                ensure!(
                    counts[0] > 0 && counts[2] > 0 && counts[6] == 0,
                    "invalid work sample"
                );
                write!(work, "{},{frame},{label}", case.id)?;
                for v in counts {
                    write!(work, ",{v}")?;
                }
                writeln!(work)?;
            }
        }
    }
    Ok(())
}

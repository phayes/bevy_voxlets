//! Interleave codecs on the same moving 1080p stand. Reset stochastic
//! phase and warm temporal history before each pass. Reverse the repeat.
use super::*;
use std::{fs, io::Write};
pub(super) fn run(
    app: &mut App,
    args: &Args,
    camera: Entity,
    trees: &[Entity],
    path: &std::path::Path,
) -> Result<()> {
    use VoxletEncoding::*;
    ensure!(args.pairs >= 8 && args.pairs.is_multiple_of(8));
    ensure!(*app.world().resource::<VoxletExperiment>() == VoxletExperiment::Off);
    fs::create_dir_all(path)?;
    let device = app.world().resource::<RenderDevice>().clone();
    let d = device.wgpu_device();
    let period = app.world().resource::<RenderQueue>().get_timestamp_period();
    let timer = measure::Timer::install(app, d, true)?;
    let probe = VoxletPassProbe::new(d).ok_or_else(|| anyhow::anyhow!("timestamps unavailable"))?;
    app.sub_app_mut(RenderApp).insert_resource(probe.clone());
    let mut file = fs::File::create(path.join("samples.csv"))?;
    writeln!(
        file,
        "format,round,frame,full,camera,s0,s1,copy,original,fields,shared,instances,index,tables,uploads,moved,peak,scratch,levels"
    )?;
    let mut cases = [
        ("v3", Original, false),
        ("constant", Lossless, false),
        ("half", HalfRate, false),
        ("normal", Normals8, false),
        ("sparse", Original, true),
        ("packed", Compact, false),
        ("combined", Compact, true),
    ];
    let sun = app
        .world_mut()
        .query_filtered::<Entity, With<DirectionalLight>>()
        .single(app.world())?;
    // Initialize the camera, light, visibility and deferred pipelines once.
    for _ in 0..8 {
        app.update();
    }
    for round in 0..2 {
        for &(id, encoding, sparse) in &cases {
            let mut settings = app.world_mut().resource_mut::<VoxletSettings>();
            settings.encoding = encoding;
            settings.sparse_directory = sparse;
            app.sub_app_mut(RenderApp)
                .insert_resource(CutTrial::default());
            app.world_mut()
                .entity_mut(camera)
                .insert(TemporalAntiAliasing::default());
            let mut peak = 0;
            let mut scratch = 0;
            for i in 0..32 + args.pairs {
                let t = i as f32 / 60.;
                let w = app.world_mut();
                w.get_mut::<Transform>(camera).unwrap().translation.x = 1.4 * (0.23 * t).sin();
                *w.get_mut::<Transform>(sun).unwrap() = Transform::from_translation(
                    Quat::from_rotation_y(0.45 * t) * Vec3::new(0.3, 0.7, 0.8),
                )
                .looking_at(Vec3::ZERO, Vec3::Y);
                for (j, &joint) in trees.iter().enumerate() {
                    w.get_mut::<Sway>(joint).unwrap().0 = pose(j, t);
                }
                app.update();
                let s = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
                peak = peak.max(s.peak_field_bytes);
                scratch = scratch.max(s.encode_scratch_bytes);
                if i < 32 {
                    continue;
                }
                args.experiment.verify(s)?;
                ensure!(
                    s.missing_instances == 0
                        && s.fallback_instances == 0
                        && s.instances == args.count
                        && s.batches > 0
                );
                let full = timer.time(d, period)?;
                let [cam, s0, s1, copy, _] = measure::pass_times(d, &probe, period)?;
                writeln!(
                    file,
                    "{id},{round},{i},{full},{cam},{s0},{s1},{copy},{},{},{},{},{},{},{},{},{peak},{scratch},{}",
                    s.original_bytes,
                    s.field_bytes,
                    s.shared_bytes,
                    s.instance_bytes,
                    s.index_bytes,
                    s.cut_table_bytes,
                    s.uploaded_bytes,
                    s.moved_bytes,
                    s.resident_levels
                )?;
            }
            // An entire jitter cycle outside the timing interval.
            for frame in 0..8 {
                if (round == 0 || id == "v3") && frame < 3 {
                    let label = if round == 0 { id } else { "repeat" };
                    timer.capture(app, d, &path.join(format!("{label}-{frame}.png")))?;
                } else {
                    app.update();
                }
            }
            println!("round {round} {id}, peak {peak}");
        }
        cases.reverse();
    }
    Ok(())
}

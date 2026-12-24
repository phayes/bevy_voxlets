use super::{Args, Walk, measure, pose};
use anyhow::{Context, Result, ensure};
use bevy::anti_alias::taa::TemporalAntiAliasing;
use bevy::{
    prelude::{App, Camera, GlobalTransform, Mut, Visibility, World},
    render::{
        RenderApp,
        renderer::{RenderDevice, RenderQueue},
    },
};
use bevy_lodlets::{VoxletHandoff, VoxletPassProbe, VoxletStats, VoxletWorkProbe};
use std::{
    fs,
    io::{BufWriter, Write},
};

const WARMUP: u32 = 48;

// Count intersecting crown boxes before opaque depth rejection. A tree can
// contribute to a cascade even if its crown lies outside the camera frustum.
fn population(w: &World) -> [usize; 3] {
    let walk = w.resource::<Walk>();
    let cam = w.entity(walk.camera);
    let clip = cam.get::<Camera>().unwrap().clip_from_view()
        * cam.get::<GlobalTransform>().unwrap().to_matrix().inverse();
    let mut n = [0; 3];
    for tree in &walk.stand {
        let e = w.entity(tree.vox);
        if tree.in_frustum(clip * e.get::<GlobalTransform>().unwrap().to_matrix()) {
            let share = e
                .get::<VoxletHandoff>()
                .map_or(1., VoxletHandoff::voxel_share);
            n[if share == 0. {
                0
            } else if share == 1. {
                2
            } else {
                1
            }] += 1;
        }
    }
    n
}
fn stats(app: &App) -> VoxletStats {
    *app.sub_app(RenderApp).world().resource::<VoxletStats>()
}

pub fn run(app: &mut App, a: &Args) -> Result<()> {
    let device = app.world().resource::<RenderDevice>().clone();
    let d = device.wgpu_device();
    let timer = measure::Timer::install(app, d, a.pairs.is_some())?;
    if let Some(folder) = &a.review {
        fs::create_dir_all(folder)?;
        let mut log = BufWriter::new(fs::File::create(folder.join("work.csv"))?);
        writeln!(
            log,
            "frame,near,fade,far,resident_bytes,pass,rays,intersections,steps,empty_jumps,coarse_steps,hits,reserved,selections"
        )?;
        let counts = VoxletWorkProbe::new(d);
        let read = counts.readback().clone();
        app.sub_app_mut(RenderApp).insert_resource(counts);
        pose(app.world_mut(), 0.);
        for _ in 0..WARMUP {
            app.update();
        }
        for i in 0..=a.intervals {
            pose(app.world_mut(), i as f32 / a.intervals as f32);
            if i % a.stride != 0 && i != a.intervals {
                app.update();
                continue;
            }
            timer.capture(app, d, &folder.join(format!("{i:03}.png")))?;
            a.experiment.verify(stats(app))?;
            let [near, fade, far] = population(app.world());
            let bytes = stats(app).resident_bytes;
            let raw = measure::read(d, &read)?;
            for (name, row) in ["camera", "shadow"]
                .into_iter()
                .zip(raw.as_chunks::<32>().0)
            {
                write!(log, "{i},{near},{fade},{far},{bytes},{name}")?;
                for v in row.as_chunks::<4>().0 {
                    write!(log, ",{}", u32::from_ne_bytes(*v))?;
                }
                writeln!(log)?;
            }
            let s = stats(app);
            println!(
                "frame {i} near {near}, fade {fade}, far {far}, cut bands {:?}, missing parents {}",
                s.cut_bands, s.missing_cut_parents
            );
        }
        log.flush()?;
        return Ok(());
    }
    let pairs = a.pairs.context("specify --pairs")?;
    let mut log = BufWriter::new(fs::File::create(a.csv.as_ref().unwrap())?);
    writeln!(
        log,
        "frame,near,fade,far,resident_bytes,baseline_ms,full_ms,delta_ms,camera_ms,shadow0_ms,shadow1_ms,copy_interval_ms,indexed_views,query_instances,packed_bytes,index_bytes,index_prepare_us,visibility_ms,camera_mask_ms,shadow0_mask_ms,shadow1_mask_ms,visibility_bytes,camera_mask_bytes,shadow_mask_bytes"
    )?;
    let period = app.world().resource::<RenderQueue>().get_timestamp_period();
    let probe = if a.profile {
        let p = VoxletPassProbe::new(d).context("timestamp query support required")?;
        app.sub_app_mut(RenderApp).insert_resource(p.clone());
        Some(p)
    } else {
        None
    };
    let mut times = [vec![], vec![]];
    let mut populations = vec![];
    let camera = app.world().resource::<Walk>().camera;
    // Only suppress volume draws. VoxletHandoff still updates the sibling
    // mesh's dither and visibility, so both trajectories pay for near draws.
    for pass in 0..2 {
        app.world_mut().resource_scope(|w, walk: Mut<Walk>| {
            for t in &walk.stand {
                *w.get_mut::<Visibility>(t.vox).unwrap() = if pass == 1 {
                    Visibility::Inherited
                } else {
                    Visibility::Hidden
                };
            }
        });
        app.world_mut()
            .entity_mut(camera)
            .insert(TemporalAntiAliasing::default());
        pose(app.world_mut(), 0.);
        for _ in 0..WARMUP {
            app.update();
        }
        ensure!(
            (stats(app).instances > 0) == (pass == 1),
            "wrong voxlet visibility"
        );
        for i in 0..pairs {
            pose(app.world_mut(), i as f32 / (pairs - 1) as f32);
            app.update();
            let elapsed = timer.time(d, period)?;
            times[pass].push(elapsed);
            let pop = population(app.world());
            if pass == 0 {
                populations.push(pop);
                continue;
            }
            ensure!(
                pop == populations[i as usize],
                "near handoff changed at {i}"
            );
            let [near, fade, far] = pop;
            let baseline = times[0][i as usize];
            let delta = elapsed - baseline;
            write!(
                log,
                "{i},{near},{fade},{far},{},{baseline},{elapsed},{delta}",
                stats(app).resident_bytes
            )?;
            let extra = if let Some(p) = &probe {
                let ([camera, s0, s1, copy], extra) = measure::pass_details(d, p, period)?;
                write!(log, ",{camera},{s0},{s1},{copy}")?;
                Some(extra)
            } else {
                write!(log, ",,,,")?;
                None
            };
            let s = stats(app);
            a.experiment.verify(s)?;
            write!(
                log,
                ",{},{},{},{},{}",
                s.indexed_views,
                s.query_instances,
                s.packed_bytes,
                s.index_bytes,
                s.index_prepare_us
            )?;
            if let Some([vis, cm, sm0, sm1]) = extra {
                write!(log, ",{vis},{cm},{sm0},{sm1}")?;
            } else {
                write!(log, ",,,,")?;
            }
            writeln!(
                log,
                ",{},{},{}",
                s.visibility_bytes, s.camera_mask_bytes, s.shadow_mask_bytes
            )?;
        }
    }
    log.flush()?;
    measure::report(times)
}

//! Release-only paired measurements. Keep image readback and job validation
//! outside timed regions. On Metal use pass-boundary timestamp pairs.
use crate::{
    Mode, Source, Study,
    bake::{Baker, Recipe, TargetView},
    ridge::{FarStatus, Survey, Walk},
    sweep::CASES,
    update,
};
use anyhow::{Result, ensure};
use bevy::{
    prelude::*,
    render::{
        RenderApp,
        renderer::{RenderAdapter, RenderDevice, RenderQueue},
    },
};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};
use voxlets_proxies::{BakeProbe, Mesh};
use wgpu::{self as w, BufferUsages as U};

const WIDTH: u32 = 1600;
const HEIGHT: u32 = 900;
mod bounds;
#[allow(dead_code)]
#[path = "../../../../examples/common/measure.rs"]
mod measure;
pub use bounds::{BoundsScene, BoundsStudy};

fn buffer(d: &w::Device, size: u64, usage: U) -> w::Buffer {
    d.create_buffer(&w::BufferDescriptor {
        label: Some("Ridge timings"),
        size,
        usage,
        mapped_at_creation: false,
    })
}

#[derive(Clone, Resource)]
pub struct PassProbe {
    query: w::QuerySet,
    resolve: w::Buffer,
    read: w::Buffer,
}

impl PassProbe {
    fn new(d: &w::Device, query: w::QuerySet) -> Self {
        let bytes = 8 * query.count() as u64;
        Self {
            query,
            resolve: buffer(d, bytes, U::QUERY_RESOLVE | U::COPY_SRC),
            read: buffer(d, bytes + 64, U::COPY_DST | U::MAP_READ),
        }
    }
    pub fn stamp(&self) -> w::RenderPassTimestampWrites<'_> {
        w::RenderPassTimestampWrites {
            query_set: &self.query,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }
    pub fn resolve(&self, e: &mut w::CommandEncoder) {
        e.resolve_query_set(&self.query, 0..self.query.count(), &self.resolve, 0);
        e.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, self.resolve.size());
    }
    fn read(&self, d: &w::Device) -> Result<(Vec<u64>, [u32; 16])> {
        let data = measure::read(d, &self.read)?;
        let (t, command) = data.split_at(self.resolve.size() as usize);
        let values: Vec<_> = t
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_ne_bytes)
            .collect();
        ensure!(
            values.iter().all(|x| *x != 0) && values[0] <= values[values.len() - 1],
            "bad GPU timestamps {values:?}"
        );
        Ok((values, bytemuck::pod_read_unaligned(command)))
    }
}

struct Variant {
    name: String,
    scene: Study,
    trace: bool,
}
struct Device<'a> {
    d: &'a w::Device,
    q: &'a w::Queue,
    ms: f64,
}

fn timed_mesh(
    dev: &Device,
    scene: &Study,
    i: usize,
    probe: Option<&PassProbe>,
) -> Result<(Mesh, [f64; 6], u32)> {
    let Device { d, q, ms } = *dev;
    let start = Instant::now();
    let mut e = d.create_command_encoder(&default());
    let mesh = scene.baker.encode(d, &mut e, scene.groups[i].tile)?;
    if let Some(p) = probe {
        p.resolve(&mut e);
        e.copy_buffer_to_buffer(mesh.commands(), 0, &p.read, p.resolve.size(), 64);
    }
    let command = e.finish();
    let encode = start.elapsed().as_secs_f64() * 1e3;
    q.submit([command]);
    if let Some(p) = probe {
        let (t, c) = p.read(d)?;
        ensure!(
            c[0] == 6 * c[5] && c[1] == 1 && c[5] > 0 && c[6] == 0,
            "tile {i} fallback {c:?}"
        );
        let span = |a: usize, b: usize| t[b].saturating_sub(t[a]) as f64 * ms;
        let total = span(0, t.len() - 1);
        if t.len() == 4 {
            return Ok((mesh, [total, 0., 0., 0., 0., 0.], c[5]));
        }
        let geo = span(0, 3);
        let gather = (4..18).step_by(2).map(|k| span(k, k + 1)).sum::<f64>();
        let fit = span(18, 19);
        Ok((mesh, [total, geo, gather, fit, 0., 0.], c[5]))
    } else {
        // Exclusive, serial first-use latency of a group with inputs already
        // resident. This includes transient allocation and completion wait.
        d.poll(w::PollType::wait_indefinitely())?;
        Ok((
            mesh,
            [0., 0., 0., 0., encode, start.elapsed().as_secs_f64() * 1e3],
            0,
        ))
    }
}

fn bake_runs(dev: &Device, variants: &mut [Variant], dir: &Path) -> Result<()> {
    let mut csv = BufWriter::new(File::create(dir.join("bakes.csv"))?);
    writeln!(
        csv,
        "case,round,probe,group,faces,total_ms,geometry_ms,gather_ms,fit_ms,encode_ms,wall_ms,display_bytes,paint_scratch_bytes"
    )?;
    let outer = BakeProbe::new(dev.d, false);
    let detail = BakeProbe::new(dev.d, true);
    let whole = PassProbe::new(dev.d, outer.set.clone());
    let phases = PassProbe::new(dev.d, detail.set.clone());
    let order = [
        "gpu", "detail", "wall", "gpu", "wall", "detail", "gpu", "wall",
    ];
    for (round, kind) in order.into_iter().enumerate() {
        let (probe, read) = match kind {
            "gpu" => (Some(outer.clone()), Some(&whole)),
            "detail" => (Some(detail.clone()), Some(&phases)),
            _ => (None, None),
        };
        for var in variants.iter_mut() {
            var.scene.baker.renderer.probe = probe.clone();
        }
        if round == 0 || round == 1 {
            for var in variants.iter() {
                for i in [0, 34, 38] {
                    timed_mesh(dev, &var.scene, i, read)?;
                }
            }
        }
        let n = variants.len();
        let mut totals = vec![0.; n];
        // Rotate the recipe order at each physical group to decorrelate
        // camera-independent changes in GPU frequency or system activity.
        for step in 0..70 {
            let i = (step * 23 + round * 11) % 70;
            for slot in 0..n {
                let j = (slot + step + round * 3) % n;
                let variant = &mut variants[j];
                let (mesh, [gpu, geo, gather, fit, encode, wall], faces) =
                    timed_mesh(dev, &variant.scene, i, read)?;
                totals[j] += gpu + wall;
                writeln!(
                    csv,
                    "{},{round},{kind},{i},{faces},{gpu:.7},{geo:.7},{gather:.7},{fit:.7},{encode:.7},{wall:.7},{},{}",
                    variant.name, mesh.bytes.display, mesh.bytes.scratch
                )?;
                // Keep the last validated trace meshes for the camera pass.
                if round == 6 && variant.trace {
                    let g = &mut variant.scene.groups[i];
                    g.mesh = Some(Arc::new(mesh));
                    g.published = u16::MAX;
                }
            }
        }
        csv.flush()?;
        println!(
            "Bake {round} {kind} · {}",
            variants
                .iter()
                .zip(totals)
                .map(|(v, t)| format!("{} {t:.2}", v.name))
                .collect::<Vec<_>>()
                .join(" / ")
        );
    }
    for v in variants.iter_mut() {
        v.scene.baker.renderer.probe = None;
    }
    Ok(())
}

fn draw_runs(app: &mut App, dev: &Device, mut variants: Vec<Variant>, dir: &Path) -> Result<()> {
    let Device { d, q, ms } = *dev;
    variants.retain(|v| v.trace);
    let timer = measure::Timer::install(app, d, true)?;
    let draw = PassProbe::new(
        d,
        d.create_query_set(&w::QuerySetDescriptor {
            ty: w::QueryType::Timestamp,
            count: 2,
            label: Some("Ridge proxy camera"),
        }),
    );
    app.sub_app_mut(RenderApp).insert_resource(draw.clone());
    app.init_resource::<FarStatus>()
        .add_systems(PostUpdate, update);
    let mut csv = BufWriter::new(File::create(dir.join("draws.csv"))?);
    writeln!(csv, "case,angle,block,frame,view_ms,proxy_ms")?;
    let mut variants: Vec<_> = variants
        .into_iter()
        .map(|v| (v.name, Some(v.scene)))
        .collect();
    let period = q.get_timestamp_period();
    // The individual baseline borrows the same resident control mesh
    // with a zero proxy share. It draws no proxy pass.
    let n = variants.len() + 1;
    for angle in [48., 7., 90.] {
        let survey = Survey::new(0.6, angle, -53.)?;
        let w = app.world_mut();
        let camera = w.resource::<Walk>().camera;
        w.resource_mut::<Walk>().survey = Some(survey);
        *w.get_mut::<Transform>(camera).unwrap() = survey.pose(HEIGHT as f32);
        for block in 0..6 {
            for slot in 0..n {
                let i = (slot + block) % n;
                let (name, scene) = &mut variants[i.saturating_sub(1)];
                let name = if i == 0 { "individual" } else { name.as_str() };
                let mut study = scene.take().unwrap();
                study.mode = if i == 0 {
                    Mode::Individual
                } else {
                    Mode::Proxy
                };
                app.insert_resource(study);
                // Eight frames before sampling and 16 samples keep all
                // methods aligned to the same temporal jitter cycle.
                let mut samples = vec![];
                for frame in 0..24 {
                    app.update();
                    let total = timer.time(d, period)?;
                    if frame < 8 {
                        continue;
                    }
                    let stats = app
                        .sub_app(RenderApp)
                        .world()
                        .resource::<bevy_voxlets::VoxletStats>();
                    ensure!(
                        stats.missing_instances == 0 && stats.uploaded_bytes == 0,
                        "streaming during draw measurement"
                    );
                    let count = app.world().resource::<FarStatus>().shares.len();
                    ensure!(
                        count == if i == 0 { 0 } else { 4219 },
                        "partial proxy set {count}"
                    );
                    let proxy = if i == 0 {
                        0.
                    } else {
                        let (ts, _) = draw.read(d)?;
                        (ts[1] - ts[0]) as f64 * ms
                    };
                    writeln!(csv, "{name},{angle},{block},{frame},{total:.7},{proxy:.7}")?;
                    samples.push(total);
                }
                *scene = app.world_mut().remove_resource::<Study>();
                samples.sort_by(f64::total_cmp);
                println!("View {angle} {block} {name} · {:.3} ms", samples[8]);
                csv.flush()?;
            }
        }
    }
    Ok(())
}

// Per-pass diagnostics are a separate experiment. On tile GPUs the
// intervals may overlap, so they are not added to infer a total.
fn projection_passes(dev: &Device, variants: &mut [Variant], dir: &Path) -> Result<()> {
    let mut output = BufWriter::new(File::create(dir.join("projections.csv"))?);
    writeln!(
        output,
        "case,round,group,total_ms,net_ms,before_pair_ms,pair_ms,bin_ms,trace_ms,gather_ms,fit_ms"
    )?;
    let probe = BakeProbe::projections(dev.d);
    let read = PassProbe::new(dev.d, probe.set.clone());
    for v in variants.iter_mut() {
        v.scene.baker.renderer.probe = Some(probe.clone());
    }
    ensure!(variants.len() == 2);
    for round in 0..3 {
        let mut totals = [[0.; 8]; 2];
        for step in 0..73 {
            let i = (step * 23 + round * 11) % 70;
            for k in 0..2 {
                let j = (step + round + k) % 2;
                let scene = &variants[j].scene;
                let mut e = dev.d.create_command_encoder(&default());
                let mesh = scene.baker.encode(dev.d, &mut e, scene.groups[i].tile)?;
                read.resolve(&mut e);
                e.copy_buffer_to_buffer(mesh.commands(), 0, &read.read, read.resolve.size(), 64);
                dev.q.submit([e.finish()]);
                let (ts, c) = read.read(dev.d)?;
                ensure!(c[1] == 1 && c[6] == 0 && c[5] > 0, "missing net");
                if step < 3 {
                    continue;
                }
                let span = |i: usize, j: usize| ts[j].saturating_sub(ts[i]) as f64 * dev.ms;
                let sum = |first: usize| {
                    (first..first + 14)
                        .step_by(2)
                        .map(|i| span(i, i + 1))
                        .sum::<f64>()
                };
                // A render-pass interval on Metal includes overlapping tile
                // work. Instead observe elapsed time between the surrounding
                // compute passes, including clears and synchronization.
                let before_pair = (0..7).map(|v| span(3 + 2 * v, 18 + 2 * v)).sum::<f64>();
                let values = [
                    span(0, 61),
                    span(0, 3),
                    before_pair,
                    sum(18),
                    sum(32),
                    sum(46),
                    sum(4),
                    span(60, 61),
                ];
                write!(output, "{},{round},{i}", variants[j].name)?;
                for (total, value) in totals[j].iter_mut().zip(values) {
                    *total += value;
                    write!(output, ",{value:.7}")?;
                }
                writeln!(output)?;
            }
        }
        output.flush()?;
        println!("Detailed projections {round} · {totals:.2?}");
    }
    Ok(())
}

pub fn run(
    app: &mut App,
    dir: &Path,
    projections: bool,
    trace_study: bool,
    schedule_study: bool,
    bounds_study: Option<(BoundsStudy, BoundsScene)>,
) -> Result<()> {
    ensure!(
        !cfg!(debug_assertions),
        "use --release for the timing harness"
    );
    fs::create_dir_all(dir)?;
    let w = app.world_mut();
    let device = w.resource::<RenderDevice>().clone();
    let queue = w.resource::<RenderQueue>().clone();
    let d = device.wgpu_device();
    let q = &*queue;
    ensure!(
        d.features().contains(w::Features::TIMESTAMP_QUERY),
        "timestamp queries unavailable"
    );
    let info = w.resource::<RenderAdapter>().get_info();
    let description = format!(
        "{} {:?}, {} ns/tick, 1600 x 900 at 0.6 px/m",
        info.name,
        info.backend,
        q.get_timestamp_period()
    );
    println!("{description}");
    let subgroups = d.features().contains(w::Features::SUBGROUP);
    println!(
        "Subgroups · adapter {} device {subgroups}",
        w.resource::<RenderAdapter>()
            .features()
            .contains(w::Features::SUBGROUP)
    );
    let layout = crate::wooded::layout();
    let mut keys = std::collections::HashSet::new();
    for placement in &layout {
        let linear = Mat3::from_mat4(placement.transform().to_matrix());
        keys.insert((placement.pine, linear.to_cols_array().map(f32::to_bits)));
    }
    fs::write(
        dir.join("device.txt"),
        format!(
            "{description}\nsubgroups enabled={subgroups}\n{} unique asset and linear transform pairs for {} placements\n",
            keys.len(),
            layout.len()
        ),
    )?;
    let dev = Device {
        d,
        q,
        ms: f64::from(q.get_timestamp_period()) * 1e-6,
    };
    if schedule_study {
        return schedules(app, &dev, dir);
    }
    if let Some((mode, scene)) = bounds_study {
        return bounds::run(app, &dev, dir, mode, scene);
    }
    let mut variants = vec![];
    let mut cases = vec![];
    if trace_study {
        cases = crate::bake::timing_cases(subgroups)
            .into_iter()
            .map(|(n, s, r)| (n.to_string(), s, r))
            .collect();
    } else {
        let sources: &[Source] = if projections {
            &[Source::Trace]
        } else {
            &[Source::Trace, Source::Bricks, Source::Cells]
        };
        for &source in sources {
            for (label, pitch, side) in CASES {
                if (projections || source != Source::Trace) && pitch != 2. {
                    continue;
                }
                let name = match source {
                    Source::Trace | Source::Queue => label.to_string(),
                    Source::Bricks => format!("{label}-bricks"),
                    Source::Cells => format!("{label}-cells"),
                };
                cases.push((name, source, Recipe::new(pitch, side)?));
            }
        }
    }
    for (name, source, recipe) in cases {
        let (baker, groups) = Baker::new(d, w, source, recipe, TargetView::Deferred)?;
        ensure!(groups.len() == 70, "incomplete ridge");
        variants.push(Variant {
            name,
            scene: Study {
                baker,
                groups,
                mode: Mode::Proxy,
                schedule: crate::Schedule::Whole,
                pending: None,
            },
            trace: source == Source::Trace,
        });
    }
    d.poll(w::PollType::wait_indefinitely())?;
    if trace_study {
        return trace_runs(&dev, &mut variants, dir);
    }
    if projections {
        return projection_passes(&dev, &mut variants, dir);
    }
    bake_runs(&dev, &mut variants, dir)?;
    draw_runs(app, &dev, variants, dir)
}

fn trace_runs(dev: &Device, variants: &mut [Variant], dir: &Path) -> Result<()> {
    let mut csv = BufWriter::new(File::create(dir.join("trace.csv"))?);
    writeln!(csv, "case,round,group,gpu_ms,faces,scratch")?;
    let outer = BakeProbe::new(dev.d, false);
    let read = PassProbe::new(dev.d, outer.set.clone());
    for v in variants.iter_mut() {
        v.scene.baker.renderer.probe = Some(outer.clone());
        for i in [0, 34, 38] {
            timed_mesh(dev, &v.scene, i, Some(&read))?;
        }
    }
    let n = variants.len();
    for round in 0..3 {
        let mut totals = vec![0.; n];
        for step in 0..70 {
            let i = (step * 23 + round * 11) % 70;
            let mut expected = None;
            for slot in 0..n {
                let j = (slot + step + round) % n;
                let var = &variants[j];
                let (mesh, t, faces) = timed_mesh(dev, &var.scene, i, Some(&read))?;
                totals[j] += t[0];
                ensure!(faces == *expected.get_or_insert(faces), "net changed");
                writeln!(
                    csv,
                    "{},{round},{i},{:.7},{faces},{}",
                    var.name, t[0], mesh.bytes.scratch
                )?;
            }
        }
        csv.flush()?;
        println!("Trace {round} · {totals:.2?}");
    }
    Ok(())
}

fn schedules(app: &mut App, dev: &Device, dir: &Path) -> Result<()> {
    use crate::Schedule::*;
    let mut variants = Vec::new();
    let mut csv = BufWriter::new(File::create(dir.join("slices.csv"))?);
    writeln!(
        csv,
        "case,round,group,views,gpu_ms,encode_ms,wall_ms,scratch,display,fallbacks,faces"
    )?;
    let stats = buffer(dev.d, 256, U::COPY_DST | U::MAP_READ);
    let mut probes = vec![];
    for (name, source, schedule, reuse) in [
        ("original", Source::Trace, Whole, false),
        ("whole", Source::Queue, Whole, false),
        ("reuse", Source::Queue, Whole, true),
        ("progressive", Source::Queue, Progressive, true),
        ("sliced", Source::Queue, Sliced, true),
    ] {
        let recipe = Recipe {
            batch: schedule.capacity(),
            reuse,
            bounds: crate::bake::default_bounds(source),
            ..Recipe::new(2., 2)?
        };
        let (mut baker, groups) =
            Baker::new(dev.d, app.world_mut(), source, recipe, TargetView::Deferred)?;
        let probe = match schedule {
            Whole => BakeProbe::new(dev.d, false),
            Progressive => BakeProbe::sliced(dev.d, false),
            Sliced => BakeProbe::sliced(dev.d, true),
        };
        probes.push(PassProbe::new(dev.d, probe.set.clone()));
        baker.renderer.probe = Some(probe);
        ensure!(groups.len() == 70);
        variants.push((
            name,
            Study {
                groups,
                baker,
                mode: Mode::Proxy,
                pending: None,
                schedule,
            },
        ));
    }
    let n = variants.len();
    for round in 0..3 {
        let mut totals = vec![0.; n];
        for step in 0..(if round == 0 { 73 } else { 70 }) {
            let i = (step * 23 + round * 11) % 70;
            let warm = round == 0 && step < 3;
            let mut expected = None;
            for j in 0..n {
                let k = (j + round + step) % n;
                let (name, study) = &variants[k];
                let tile = study.groups[i].tile;
                let mut state = None;
                let mut preview = None;
                loop {
                    let start = Instant::now();
                    let mut e = dev.d.create_command_encoder(&default());
                    let read = &probes[k];
                    let slice = crate::record(
                        &study.baker,
                        dev.d,
                        &mut e,
                        tile,
                        state.take(),
                        study.schedule,
                        Some(&stats),
                    )?;
                    read.resolve(&mut e);
                    if let Some(m) = &slice.publication {
                        e.copy_buffer_to_buffer(
                            m.commands(),
                            0,
                            &read.read,
                            read.resolve.size(),
                            64,
                        );
                    }
                    let cmd = e.finish();
                    let encode = start.elapsed().as_secs_f64() * 1e3;
                    dev.q.submit([cmd]);
                    let (ts, words) = read.read(dev.d)?;
                    let wall = start.elapsed().as_secs_f64() * 1e3;
                    let gpu = (ts[3] - ts[0]) as f64 * dev.ms;
                    let (mut scratch, mut display, mut faces) = (0, 0, 0);
                    if let Some(m) = &slice.publication {
                        ensure!(
                            words[1] == 1
                                && words[5] > 0
                                && words[0] == words[5] * 6
                                && words[6] == 0,
                            "invalid net"
                        );
                        faces = words[5];
                        ensure!(*expected.get_or_insert(faces) == faces, "mesh mismatch");
                        scratch = m.bytes.scratch;
                        display = m.bytes.display;
                        if let Some(old) = &preview {
                            let old: &Arc<Mesh> = old;
                            ensure!(
                                old.commands() == m.commands()
                                    && old.geometry().material != m.geometry().material
                            );
                        }
                        preview = Some(m.clone());
                    }
                    let data = measure::read(dev.d, &stats)?;
                    let retry = u32::from_le_bytes(data[8..12].try_into()?);
                    if !warm {
                        totals[k] += gpu;
                        writeln!(
                            csv,
                            "{name},{round},{i},{},{gpu:.7},{encode:.7},{wall:.7},{scratch},{display},{retry},{faces}",
                            slice.end
                        )?;
                    }
                    state = slice.job;
                    if state.is_none() {
                        break;
                    }
                }
            }
        }
        csv.flush()?;
        println!("Schedule {round} · {totals:.2?}");
    }
    let timer = measure::Timer::install(app, dev.d, true)?;
    app.init_resource::<FarStatus>()
        .add_systems(PostUpdate, update);
    let mut frames = BufWriter::new(File::create(dir.join("publication.csv"))?);
    writeln!(
        frames,
        "case,frame,group,views,ready,active,fading,view_gpu_ms,synced_wall_ms"
    )?;
    // Each update uses the live callback-driven system. The per-frame
    // readback serializes frames here so we know one submission completed.
    for (name, mut study) in variants {
        if name == "whole" {
            continue;
        }
        study.baker.renderer.probe = None;
        study.mode = Mode::Individual;
        app.insert_resource(study);
        for _ in 0..12 {
            app.update();
            timer.time(dev.d, dev.q.get_timestamp_period())?;
        }
        app.world_mut().resource_mut::<Study>().mode = Mode::Proxy;
        let mut stable = 0;
        for frame in 0..600 {
            let start = Instant::now();
            app.update();
            let view = timer.time(dev.d, dev.q.get_timestamp_period())?;
            let wall = start.elapsed().as_secs_f64() * 1000.;
            let status = app.world().resource::<FarStatus>();
            ensure!(status.error.is_none(), "{:?}", status.error);
            let scene = app.world().resource::<Study>();
            let (id, views) = scene
                .pending
                .as_ref()
                .map_or((-1, 0), |p| (p.index as i32, p.slice.end));
            writeln!(
                frames,
                "{name},{frame},{id},{views},{},{},{},{view:.7},{wall:.7}",
                status.ready, status.active, status.transitioning
            )?;
            if scene.pending.is_none()
                && status.ready == 70
                && status.shares.len() == 4219
                && status.transitioning == 0
            {
                stable += 1;
                if stable == 8 {
                    break;
                }
            }
        }
        ensure!(stable == 8, "incomplete live publication for {name}");
        frames.flush()?;
        app.world_mut().remove_resource::<Study>();
        println!("Publication · {name} complete");
    }
    Ok(())
}

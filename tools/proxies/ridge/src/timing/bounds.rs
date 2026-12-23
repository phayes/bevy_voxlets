//! Compare how many empty rays each type of field bounds can skip.
//! Check that the mesh stays the same before comparing bake times.
use super::*;
use crate::{Schedule, bake::bounds_cases, ridge::PlacedTree};
use bevy_voxlets::{Voxlet, VoxletAsset};
use clap::ValueEnum;
use std::collections::BTreeMap;
use voxlets_core::{Fit, Grid, Level, Voxels};
use voxlets_proxies::paint;

/// Choose whether to check the results or measure GPU time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum BoundsStudy {
    /// Count queued rays and compare finished meshes. Other work can run
    /// at the same time because this check does not time GPU bakes.
    Check,
    /// Time full bakes and individual stages. Keep the machine otherwise idle.
    Time,
}

/// Objects to use at the Ridge's tree locations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum BoundsScene {
    /// Place each of the Ridge's two tree models thousands of times.
    #[default]
    Trees,
    /// Use hundreds of scenery models from the Ridge. Resize each to 8 m
    /// and place it a few times.
    Varied,
    /// Rotate and stretch gratings and pipes, mirroring every third placement.
    Industrial,
}

struct Case {
    name: &'static str,
    study: Study,
}

/// Keep the original trees or substitute the selected models at their locations.
fn dress(w: &mut World, scene: BoundsScene) -> Result<()> {
    let sources = match scene {
        BoundsScene::Trees => return Ok(()),
        BoundsScene::Varied => scenery(w)?,
        BoundsScene::Industrial => vec![industrial(false)?, industrial(true)?],
    };
    let mut assets = w.resource_mut::<Assets<VoxletAsset>>();
    let fields: Vec<_> = sources
        .into_iter()
        .map(|data| assets.add(VoxletAsset::from(data)))
        .collect();
    println!("{} source fields", fields.len());

    for (mut tree, mut field) in w.query::<(&mut PlacedTree, &mut Voxlet)>().iter_mut(w) {
        let i = tree.index;
        field.asset = fields[i % fields.len()].clone();
        if scene == BoundsScene::Industrial {
            // Derive varied rotations and scales from the index so runs are repeatable.
            let mix = |k: f32| (0.5 + i as f32 * k).fract();
            let turn = |k: f32| std::f32::consts::TAU * mix(k);
            let pose = &mut tree.placement;
            pose.rotation =
                Quat::from_euler(EulerRot::XYZ, turn(0.6180), turn(0.7548), turn(0.5698));
            pose.scale = 0.7 + 0.6 * Vec3::new(mix(0.8191), mix(0.6710), mix(0.5497));
            pose.scale.x *= if i.is_multiple_of(3) { -1. } else { 1. };
        }
    }
    Ok(())
}

/// Centre each model's coarsest grid and scale its longest side to 8 m.
fn scenery(w: &mut World) -> Result<Vec<Voxels>> {
    let mut query = w.query_filtered::<&Voxlet, Without<PlacedTree>>();
    let mut ids: Vec<_> = query.iter(w).map(|v| v.asset.id()).collect();
    ids.sort_unstable();
    ids.dedup();
    let assets = w.resource::<Assets<VoxletAsset>>();
    ids.into_iter()
        .map(|id| {
            let asset = assets
                .get(id)
                .ok_or_else(|| anyhow::anyhow!("missing scenery"))?;
            let level = asset.data().levels().last().unwrap();
            let old = level.grid();
            let edge = 8. / old.dims.max_element() as f32;
            let grid = Grid {
                lower: -0.5 * edge * old.dims.as_vec3(),
                edge,
                dims: old.dims,
            };

            // Adjust the rate so each resized cell blocks the same fraction of light.
            ensure!(level.fit() == Fit::Scalar, "scenery needs scalar rates");
            let cells = (0..grid.cells()).filter_map(|i| {
                let source = level.record(grid.coords(i))?;
                let mut cell = [0; 6];
                cell[..5].copy_from_slice(&source[..5]);
                cell[4] = (f32::from_bits(cell[4]) * old.edge / edge).to_bits();
                Some((i, cell))
            });
            Ok(Voxels::exact(
                [0; 16],
                vec![Level::pack(grid, Fit::Scalar, cells)?],
            )?)
        })
        .collect()
}

/// Build either a framed grating or a pair of parallel flanged pipes.
fn industrial(pipes: bool) -> Result<Voxels> {
    let edge = 0.25;
    let dims = UVec3::new(28, 32, 8);
    let grid = Grid {
        lower: -0.5 * edge * dims.as_vec3(),
        edge,
        dims,
    };
    let cells = (0..grid.cells()).filter_map(|i| {
        let UVec3 { x, y, z } = grid.coords(i);
        let solid = if pipes {
            let r = (x % 14).abs_diff(7).pow(2) + z.abs_diff(4).pow(2);
            (4..=9).contains(&r) || (y % 12 < 2 && r <= 12)
        } else {
            (z == 3 && (x % 4 == 0 || y % 4 == 0)) || ((2..5).contains(&z) && !(1..27).contains(&x))
        };
        let rgb = if pipes { 0x3355bb } else { 0xa18b64 };
        let rate = 16f32 / edge;
        solid.then_some((i, [rgb, 0x3c00, 0x3c000000, 0x3c000000, rate.to_bits(), 0]))
    });
    Ok(Voxels::exact(
        [0; 16],
        vec![Level::pack(grid, Fit::Scalar, cells)?],
    )?)
}

/// Measure how long one CPU thread takes to build bounds for all distinct fields.
fn build_cost(w: &mut World, dir: &Path) -> Result<()> {
    let mut query = w.query_filtered::<&Voxlet, With<PlacedTree>>();
    let mut ids: Vec<_> = query.iter(w).map(|v| v.asset.id()).collect();
    ids.sort_unstable();
    ids.dedup();
    let assets = w.resource::<Assets<VoxletAsset>>();
    let levels: Vec<_> = ids
        .iter()
        .filter_map(|&id| assets.get(id)?.data().levels().last())
        .collect();
    let mut csv = BufWriter::new(File::create(dir.join("bounds-build.csv"))?);
    writeln!(csv, "case,fields,cells,record_bytes,median_ms")?;
    for (name, recipe) in bounds_cases() {
        let Some(shape) = recipe.bounds else { continue };
        let mut bytes = 0;
        let mut times: Vec<_> = (0..9)
            .map(|_| {
                let start = Instant::now();
                bytes = levels
                    .iter()
                    .filter_map(|level| voxlets_proxies::bounds::record(level, shape))
                    .map(|record| 8 * record.len())
                    .sum();
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let cells: u32 = levels.iter().map(|l| l.grid().cells()).sum();
        writeln!(
            csv,
            "{name},{},{cells},{bytes},{:.4}",
            levels.len(),
            times[4]
        )?;
    }
    csv.flush()?;
    Ok(())
}

pub fn run(
    app: &mut App,
    dev: &Device,
    dir: &Path,
    mode: BoundsStudy,
    scene: BoundsScene,
) -> Result<()> {
    dress(app.world_mut(), scene)?;
    if mode == BoundsStudy::Time {
        build_cost(app.world_mut(), dir)?;
    }
    let mut cases = Vec::new();
    for (name, mut recipe) in bounds_cases() {
        recipe.count_jobs = mode == BoundsStudy::Check;
        let (baker, groups) = Baker::new(
            dev.d,
            app.world_mut(),
            Source::Queue,
            recipe,
            TargetView::Deferred,
        )?;
        ensure!(groups.len() == 70, "incomplete ridge");
        let study = Study {
            baker,
            groups,
            mode: Mode::Proxy,
            schedule: Schedule::Whole,
            pending: None,
        };
        cases.push(Case { name, study });
    }
    match mode {
        BoundsStudy::Check => check(dev, &cases, dir),
        BoundsStudy::Time => time(dev, &mut cases, dir),
    }
}

/// Mesh data copied from the GPU to compare across cases.
struct Finished {
    /// Match texture samples by face. The GPU can put the same face
    /// at different texture locations on different runs.
    faces: BTreeMap<[u32; 4], Vec<[u32; 4]>>,
    /// Positions of all grid vertices in tile units.
    points: Vec<Vec4>,
}

fn finished(dev: &Device, mesh: &Mesh, count: u32, side: u32) -> Result<Finished> {
    // Read the face descriptions and skip unused rows of the texture.
    let atlas = mesh.geometry().material.texture();
    let texels = count * side * side;
    let (width, rows) = (atlas.width(), texels.div_ceil(atlas.width()));
    let pitch = (16 * width).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let charts = buffer(dev.d, 16 * u64::from(count), U::COPY_DST | U::MAP_READ);
    let pixels = buffer(
        dev.d,
        u64::from(pitch) * u64::from(rows),
        U::COPY_DST | U::MAP_READ,
    );
    let positions = &mesh.geometry().positions;
    let points = buffer(dev.d, positions.size(), U::COPY_DST | U::MAP_READ);
    let mut e = dev.d.create_command_encoder(&default());
    e.copy_buffer_to_buffer(positions, 0, &points, 0, points.size());
    e.copy_buffer_to_buffer(&mesh.geometry().charts, 0, &charts, 0, charts.size());
    e.copy_texture_to_buffer(
        atlas.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &pixels,
            layout: w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: None,
            },
        },
        w::Extent3d {
            width,
            height: rows,
            depth_or_array_layers: 1,
        },
    );
    dev.q.submit([e.finish()]);

    // Store each face's samples in their local texture order.
    let charts = measure::read(dev.d, &charts)?;
    let pixels = measure::read(dev.d, &pixels)?;
    let texel = |i: u32| {
        let at = (i / width * pitch + i % width * 16) as usize;
        bytemuck::pod_read_unaligned(&pixels[at..at + 16])
    };
    let faces: BTreeMap<_, _> = charts
        .as_chunks::<16>()
        .0
        .iter()
        .zip(0..)
        .map(|(key, i)| {
            let first = i * side * side;
            let key = bytemuck::pod_read_unaligned(key);
            (key, (first..first + side * side).map(texel).collect())
        })
        .collect();
    ensure!(faces.len() == count as usize, "duplicate faces");
    let points = measure::read(dev.d, &points)?;
    let points = points
        .as_chunks::<16>()
        .0
        .iter()
        .map(|p| bytemuck::pod_read_unaligned(p))
        .collect();
    Ok(Finished { faces, points })
}

/// Maximum allowed vertex movement in tile units. Positions snap to steps
/// of 1/88 of a cell, so changing the order of addition can shift a vertex by one step.
const MAX_SHIFT: f32 = 0.05;

/// Maximum allowed change in any entry of a texel's [`orientation`] matrix.
/// Texels store direction in steps of 1/63 and spread in steps of 1/15, and
/// one step of either changes an entry by less than this.
const MAX_TURN: f32 = 0.1;

/// Unpack a texel's surface shape. The matrix describes how the surfaces in
/// the texel are oriented. Keep this in step with `moment` in paint.wesl.
fn orientation(code: u32) -> Mat3 {
    let [a, b] = [code & 63, code >> 6 & 63].map(|v| v as f32 / 63. - 0.5);
    let (x, y) = (a + b, a - b);
    let n = Vec3::new(x, y, (1. - x.abs() - y.abs()).max(0.)).normalize();
    let spread = (code >> 12) as f32 / 45.;
    let outer = Mat3::from_cols(n * n.x, n * n.y, n * n.z);
    outer * (1. - 3. * spread) + Mat3::from_diagonal(Vec3::splat(spread))
}

/// Peak differences between the texels of two meshes.
#[derive(Clone, Copy, Default)]
struct Peak {
    /// Byte steps in colour, axial coverage and signed coverage.
    bytes: [u8; 3],
    /// Largest change in any entry of the [`orientation`] matrix.
    shape: f32,
}

/// Return the changed texel count, their peak differences, and the largest
/// vertex movement in tile units.
fn difference(a: &Finished, b: &Finished) -> Result<(usize, Peak, f32)> {
    ensure!(
        a.faces.keys().eq(b.faces.keys()),
        "the bounds changed the faces"
    );
    ensure!(a.points.len() == b.points.len(), "the lattice changed");
    let moved = a.points.iter().zip(&b.points);
    let shift = moved.map(|(p, q)| p.distance(*q)).fold(0., f32::max);
    ensure!(shift <= MAX_SHIFT, "a vertex moved by {shift}");

    // Compare colour and both kinds of coverage byte by byte, and the
    // surface shape in the second word's upper half after unpacking it.
    let mut changed = 0;
    let mut peak = Peak::default();
    let pairs = a.faces.values().flatten().zip(b.faces.values().flatten());
    for (x, y) in pairs.filter(|(x, y)| x != y) {
        changed += 1;
        let shapes = [x, y].map(|v| orientation(v[1] >> 16));
        let turned = (shapes[0] - shapes[1]).to_cols_array();
        peak.shape = turned.iter().fold(peak.shape, |p, v| p.max(v.abs()));
        let [x, y]: [[u8; 16]; 2] = [x, y].map(|v| bytemuck::cast(*v));
        let bytes = &mut peak.bytes;
        for i in 0..3 {
            bytes[0] = bytes[0].max(x[i].abs_diff(y[i]));
            bytes[1] = bytes[1].max(x[i + 3].abs_diff(y[i + 3]));
            bytes[2] = bytes[2].max((x[i + 8] as i8).abs_diff(y[i + 8] as i8));
        }
    }
    Ok((changed, peak, shift))
}

fn check(dev: &Device, cases: &[Case], dir: &Path) -> Result<()> {
    let mut csv = BufWriter::new(File::create(dir.join("bounds-check.csv"))?);
    writeln!(
        csv,
        "case,group,faces,intervals,jobs,useful_jobs,retries,changed_texels,peak_rgb,peak_axial,peak_cross,peak_shape,vertex_shift"
    )?;
    let stats = buffer(dev.d, 256, U::COPY_DST | U::MAP_READ);
    let commands = buffer(dev.d, 64, U::COPY_DST | U::MAP_READ);
    let mut totals = vec![[0u64; 5]; cases.len()];
    let mut peaks = vec![Peak::default(); cases.len()];
    for group in 0..70 {
        let mut reference: Option<Finished> = None;
        let mut hits = None;
        for (j, case) in cases.iter().enumerate() {
            // Read the draw command and ray counts from the same bake.
            let study = &case.study;
            let mut e = dev.d.create_command_encoder(&default());
            let slice = crate::record(
                &study.baker,
                dev.d,
                &mut e,
                study.groups[group].tile,
                None,
                Schedule::Whole,
                Some(&stats),
            )?;
            let mesh = slice
                .publication
                .ok_or_else(|| anyhow::anyhow!("unfinished bake"))?;
            e.copy_buffer_to_buffer(mesh.commands(), 0, &commands, 0, 64);
            dev.q.submit([e.finish()]);
            let command: [u32; 16] =
                bytemuck::pod_read_unaligned(&measure::read(dev.d, &commands)?);
            ensure!(
                command[1] == 1 && command[5] > 0 && command[6] == 0,
                "{} rejected group {group}: {command:?}",
                case.name
            );
            let counts: [u32; 64] = bytemuck::pod_read_unaligned(&measure::read(dev.d, &stats)?);

            // Use the first bake as the reference for geometry and texture comparisons.
            let result = finished(dev, &mesh, command[5], study.baker.recipe.side)?;
            let base = reference.as_ref().unwrap_or(&result);
            let (changed, peak, shift) = difference(base, &result)
                .map_err(|e| e.context(format!("{} in group {group}", case.name)))?;
            reference.get_or_insert(result);
            let intervals: u32 = (0..7).map(|view| counts[8 + 8 * view + 3]).sum();
            let [jobs, useful, retries] = [counts[0], counts[1], counts[2]];

            // Adding coverage in a different order can round a value either way.
            let steps = peak.bytes;
            ensure!(
                steps.iter().all(|&p| p <= 1) && peak.shape <= MAX_TURN,
                "{} changed a texel by {steps:?} and its shape by {} in group {group}",
                case.name,
                peak.shape
            );
            ensure!(retries == 0, "group {group} overflowed the ray queue");
            let expected = *hits.get_or_insert([intervals, useful]);
            ensure!(
                [intervals, useful] == expected,
                "{} met material on {useful} rays instead of {} in group {group}",
                case.name,
                expected[1]
            );
            writeln!(
                csv,
                "{},{group},{},{intervals},{jobs},{useful},{retries},{changed},{},{},{},{},{shift}",
                case.name, command[5], steps[0], steps[1], steps[2], peak.shape
            )?;
            let row = [intervals, jobs, useful, retries, u32::try_from(changed)?];
            for (total, value) in totals[j].iter_mut().zip(row) {
                *total += u64::from(value);
            }
            for (a, b) in peaks[j].bytes.iter_mut().zip(steps) {
                *a = (*a).max(b);
            }
            peaks[j].shape = peaks[j].shape.max(peak.shape);
        }
        csv.flush()?;
    }
    for ((case, [intervals, jobs, useful, retries, changed]), peak) in
        cases.iter().zip(totals).zip(peaks)
    {
        println!(
            "{:>14} · {intervals} intervals, {jobs} jobs, {useful} useful, {retries} retries, {changed} changed texels, peak {:?}, shape {}",
            case.name, peak.bytes, peak.shape
        );
    }
    Ok(())
}

fn time(dev: &Device, cases: &mut [Case], dir: &Path) -> Result<()> {
    let mut csv = BufWriter::new(File::create(dir.join("bounds-time.csv"))?);
    writeln!(csv, "case,probe,round,group,stage,ms")?;
    let n = cases.len();
    for (kind, probe) in [
        ("whole", BakeProbe::new(dev.d, false)),
        ("stages", BakeProbe::queued(dev.d)),
    ] {
        // Warm up each case on three groups to keep compilation out of the timings.
        let read = PassProbe::new(dev.d, probe.set.clone());
        for case in cases.iter_mut() {
            case.study.baker.renderer.probe = Some(probe.clone());
            for i in [0, 34, 38] {
                stages(dev, &case.study, i, &read)?;
            }
        }

        // Change which case runs first for each group so gradual changes
        // in GPU speed affect all cases evenly.
        for round in 0..3 {
            let mut totals = vec![0.; n];
            for step in 0..70 {
                let i = (step * 23 + round * 11) % 70;
                for slot in 0..n {
                    let j = (slot + step + round) % n;
                    let case = &cases[j];
                    let t = stages(dev, &case.study, i, &read)?;
                    let ms = |a: usize, b: usize| t[b].saturating_sub(t[a]) as f64 * dev.ms;
                    let total = ms(0, t.len() - 1);
                    totals[j] += total;
                    let mut row = |stage: &str, value: f64| {
                        writeln!(csv, "{},{kind},{round},{i},{stage},{value:.7}", case.name)
                    };
                    row("total", total)?;
                    if kind == "stages" {
                        for (k, stage) in BakeProbe::QUEUE_STAGES.iter().enumerate() {
                            row(stage, ms(2 * k, 2 * k + 1))?;
                        }
                    }
                }
            }
            csv.flush()?;
            println!(
                "Bounds {kind} {round} · {}",
                cases
                    .iter()
                    .zip(totals)
                    .map(|(case, t)| format!("{} {t:.2}", case.name))
                    .collect::<Vec<_>>()
                    .join(" / ")
            );
        }
    }
    Ok(())
}

// Return raw stage timestamps only if the bake produced a mesh.
fn stages(dev: &Device, study: &Study, group: usize, read: &PassProbe) -> Result<Vec<u64>> {
    let mut e = dev.d.create_command_encoder(&default());
    let mut job = study.baker.start(dev.d, &mut e, study.groups[group].tile)?;
    // All seven views must fit in one batch because each batch reuses the same timestamps.
    ensure!(
        job.advance_batch(&mut e, 7)? == 7,
        "group {group} does not fit in one batch"
    );
    let mesh = job.snapshot(&mut e, paint::Fit::Quadratic, false)?;
    read.resolve(&mut e);
    e.copy_buffer_to_buffer(mesh.commands(), 0, &read.read, read.resolve.size(), 64);
    dev.q.submit([e.finish()]);
    let (t, command) = read.read(dev.d)?;
    ensure!(
        command[1] == 1 && command[5] > 0 && command[6] == 0,
        "group {group} was rejected: {command:?}"
    );
    Ok(t)
}

//! Headless probe. Reuse the recorded views, bakes and CPU reference.
//! Render credit is limited to the visibility dispatch and its output write.
mod gpu;

use anyhow::{Context, Result, ensure};
use bevy_app::App;
use bevy_render::{
    renderer::{RenderDevice, RenderQueue, initialize_renderer},
    settings::WgpuSettings,
};
use clap::Parser;
use glam::DVec3;
use gpu::{Params, ProbePipeline, VoxletsProbePlugin};
use serde_json::{Value, json};
use std::path::PathBuf;
use voxlets_reference::{
    capture,
    film::{self, Accumulator, Camera, Coverage, Frame, Grid, Pixel, Sample},
    ray::Ray,
    voxel::{
        bake::Observations,
        compare::{View, metrics},
        field::{Field, Storage},
        grid::Lattice,
        mask::Mask,
    },
};

#[derive(Parser)]
struct Args {
    bake: PathBuf,
    #[command(flatten)]
    view: View,
    #[arg(long)]
    out: PathBuf,
    /// GPU pixels per output pixel on each axis. Bin after readback.
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..=16))]
    scale: u32,
    #[arg(long, default_value_t = 17)]
    seed: u32,
    /// Repeat the dispatch between timestamp queries after five warmups.
    #[arg(long,default_value_t=32,value_parser=clap::value_parser!(u32).range(1..=256))]
    runs: u32,
    /// Clip rays against three opaque strips before, within and behind the grid.
    #[arg(long)]
    poles: bool,
}

fn draw(key: u32) -> f64 {
    let s = key.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (f64::from(((word >> 22) ^ word) >> 9) + 0.5) / 8388608.
}

fn hit(s: Sample) -> Pixel {
    let mut sum = Accumulator::default();
    sum.add(s);
    sum.finish(1)
}

fn clip(mut p: Pixel, far: f64) -> Pixel {
    let t = p.coverage.sky;
    p.mean_hit_depth = Some((1. - t) * p.mean_hit_depth.unwrap_or(0.) + t * far);
    p.coverage.sky = 0.;
    p.coverage.wood = t;
    p
}

fn bin(frame: &Frame, n: u32) -> Frame {
    let grid = Grid {
        width: frame.grid.width / n,
        height: frame.grid.height / n,
        samples_per_axis: n,
    };
    let mut pixels = Vec::with_capacity((grid.width * grid.height) as usize);
    for y in 0..grid.height {
        for x in 0..grid.width {
            let mut sum = Accumulator::default();
            for j in 0..n {
                for i in 0..n {
                    let index = (y * n + j) * frame.grid.width + x * n + i;
                    sum.add(Sample::Weighted(frame.pixels[index as usize]));
                }
            }
            pixels.push(sum.finish(u64::from(n).pow(2)));
        }
    }
    Frame { grid, pixels }
}

fn pixel([sky, wood, rear, depth]: [f32; 4]) -> Result<Pixel> {
    ensure!(
        [sky, wood, rear].iter().all(|v| (0.0..=1.).contains(v))
            && sky + wood + rear <= 1.00001
            && depth.is_finite()
            && (depth == -1. || depth >= 0.),
        "invalid GPU record {sky} {wood} {rear} {depth}"
    );
    let sky = f64::from(sky);
    let wood = f64::from(wood);
    let rear = f64::from(rear).min(1. - sky - wood);
    Ok(Pixel {
        coverage: Coverage {
            sky,
            wood,
            rear,
            foliage: 1. - sky - wood - rear,
        },
        mean_hit_depth: (depth >= 0.).then_some(f64::from(depth)),
    })
}

fn percentile(v: &[f64], p: f64) -> Option<f64> {
    (!v.is_empty()).then(|| v[((p * v.len() as f64).ceil() as usize).saturating_sub(1)])
}

fn parity(cpu: &Frame, gpu: &Frame) -> Value {
    let mut different = 0;
    let mut depths = vec![];
    let mut peaks = 0_f64;
    let mut aggregate = 0.;
    let mut worst = None;
    let mut largest = 0.;
    let mut large = 0usize;
    for (i, (a, b)) in cpu.pixels.iter().zip(&gpu.pixels).enumerate() {
        for (x, y) in a.coverage.channels().into_iter().zip(b.coverage.channels()) {
            peaks = peaks.max((x - y).abs());
            aggregate += (x - y).abs();
        }
        match (a.mean_hit_depth, b.mean_hit_depth) {
            (Some(x), Some(y)) => {
                let e = (x - y).abs();
                depths.push(e);
                if e > 0.01 {
                    large += 1;
                }
                if e > largest {
                    largest = e;
                    worst = Some(json!({"id":i,"cpu_m":x,"gpu_m":y}));
                }
            }
            (None, None) => {}
            _ => different += 1,
        }
    }
    depths.sort_unstable_by(f64::total_cmp);
    json!({"max_channel_error":peaks,"mean_total_variation_pp":50.*aggregate/cpu.grid.ray_count() as f64,
        "worst_depth":worst,"depth_outliers_over_cm":large,"depth_presence_mismatches":different,
        "paired_depths":depths.len(),"p95_depth_delta_m":percentile(&depths,0.95),
        "max_depth_delta_m":depths.last(),"sky":metrics(gpu,cpu)})
}

struct Probe {
    params: Params,
    grid: Grid,
    camera: Camera,
    centre: f64,
    radius: f64,
}

impl Probe {
    fn new(l: Lattice, g: Grid, c: Camera, args: &Args) -> Result<Self> {
        let grid = Grid {
            width: g.width.checked_mul(args.scale).context("width")?,
            height: g.height.checked_mul(args.scale).context("height")?,
            samples_per_axis: 1,
        };
        ensure!(grid.ray_count() <= 16_777_216, "more than 16M GPU rays");
        let extent = l.dims.as_dvec3() * l.edge;
        let centre = (l.min + extent * 0.5 - c.eye).dot(c.direction);
        let radius = 0.5 * extent.length() + l.edge;
        ensure!(
            !args.poles || (centre > radius && c.far > centre + radius),
            "camera must contain all strips"
        );
        let pack = |v: DVec3, w: f64| v.extend(w).as_vec4().to_array();
        let params = Params {
            size: l.dims.extend(u32::from(args.poles)).to_array(),
            image: [grid.width, grid.height, 0, args.seed],
            eye: pack(
                c.eye + c.direction * centre - (l.min + extent * 0.5),
                c.far - centre,
            ),
            right: pack(c.right_span, centre),
            up: pack(c.up_span, radius),
            dir: pack(c.direction, l.edge),
        };
        Ok(Self {
            params,
            grid,
            camera: c,
            centre,
            radius,
        })
    }

    fn replay(&self, mut ray: Ray, id: u64, field: &Field<f32>, mask: &Mask) -> (Sample, u32) {
        let [w, _, kind, seed] = self.params.image;
        if self.params.size[3] == 1 {
            let band = (21 * (id as u32 % w)) / w;
            ray.far = match band {
                8 => self.centre - self.radius,
                10 => self.centre,
                12 => self.centre + self.radius,
                _ => ray.far,
            };
        }
        let key = id as u32 ^ seed.wrapping_mul(0x9e3779b9);
        let (pixel, n) = match kind {
            0 => field.integrate(ray, |_| {}),
            1 => {
                let (s, n) = field.sample_draws(ray, draw(key), draw(key ^ 0x632be59b));
                (hit(s), n)
            }
            _ => {
                let (s, n) = mask.trace(ray);
                (hit(s), n)
            }
        };
        let p = if ray.far < self.camera.far {
            clip(pixel, ray.far)
        } else {
            pixel
        };
        (Sample::Weighted(p), n)
    }
}

/// Compare two GPU outputs independently of the CPU replay. Empty strips
/// could otherwise pass the depth test even if no foliage was clipped.
fn check_strips(open: &[[f32; 4]], with: &Frame) -> Result<Value> {
    let width = with.grid.width as usize;
    let mut before = [0.; 3];
    let mut after = [0.; 3];
    let mut counts = [0_usize; 3];
    for (i, (&raw, p)) in open.iter().zip(&with.pixels).enumerate() {
        let band = 21 * (i % width) / width;
        let q = pixel(raw)?;
        let a = q.coverage.foliage + q.coverage.rear;
        let b = p.coverage.foliage + p.coverage.rear;
        let strip = match band {
            8 => 0,
            10 => 1,
            12 => 2,
            _ => {
                ensure!(
                    q.coverage.channels() == p.coverage.channels()
                        && q.mean_hit_depth == p.mean_hit_depth,
                    "uncovered pixel changed"
                );
                continue;
            }
        };
        ensure!(
            p.coverage.sky == 0. && p.mean_hit_depth.is_some(),
            "sky remains at strip"
        );
        match strip {
            0 => ensure!(b == 0., "front strip left visible foliage"),
            1 => ensure!(b <= a + 1e-5, "internal strip added foliage"),
            _ => ensure!((b - a).abs() < 1e-5, "back strip removed foliage"),
        }
        before[strip] += a;
        after[strip] += b;
        counts[strip] += 1;
    }
    ensure!(
        before.iter().all(|&v| v > 0.),
        "strip misses the foliage, change test framing"
    );
    ensure!(
        after[1] > 0. && after[1] < before[1],
        "middle strip must split the foliage"
    );
    Ok(json!({"rays":counts,"unclipped_foliage_mass":before,"clipped_foliage_mass":after}))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let (obs, bake) = Observations::load(&args.bake)?;
    let reference = args.view.load(&bake)?;
    let mut probe = Probe::new(obs.spec.grid, reference.frame.grid, reference.camera, &args)?;
    let field = Field::<f32>::sparse(&obs)?;
    let mask = Mask::new(&obs, Some(args.seed))?;
    let Storage::Sparse(packed) = &field.data else {
        unreachable!()
    };
    let rates = packed.words(|(rate, material)| [rate.to_bits(), material.to_bits()]);
    let bits = mask.words(|m| [m]);
    ensure!(
        rates.len() * 4 == field.bytes() && bits.len() * 4 == mask.bytes(),
        "upload size mismatch"
    );
    let opts = WgpuSettings::default();
    let renderer = pollster::block_on(initialize_renderer(
        opts.backends.context("no GPU backend")?,
        None,
        None,
        &opts,
    ));
    let mut report = capture::manifest();
    report["device"] = json!({"adapter":renderer.2.name,"backend":format!("{:?}",renderer.2.backend),
        "timestamps":renderer.0.features().contains(wgpu::Features::TIMESTAMP_QUERY)});
    report["bake"] = json!({"source":args.bake,"spec":obs.spec,"asset_sha256":bake["asset_sha256"],"cells_sha256":bake["cells_sha256"]});
    report["geometry"] = reference.meta.clone();
    report["seed"] = json!(args.seed);
    report["runs"] = json!(args.runs);
    report["poles"] = json!(args.poles);
    report["gpu_grid"] = json!(probe.grid);
    report["scale"] = json!(args.scale);
    let mut app = App::new();
    app.insert_resource(renderer.0)
        .insert_resource(renderer.1)
        .add_plugins(VoxletsProbePlugin)
        .update();
    let world = app.world();
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let pass = world.resource::<ProbePipeline>();
    let mut passed = true;
    for (name, kind, words) in [
        ("scalar", 0, &rates),
        ("random", 1, &rates),
        ("hashed", 2, &bits),
    ] {
        probe.params.image[2] = kind;
        let result = pass.measure(device, queue, &probe.params, words, args.runs)?;
        let gpu = Frame {
            grid: probe.grid,
            pixels: result
                .pixels
                .into_iter()
                .map(pixel)
                .collect::<Result<_>>()?,
        };
        let (cpu, _) = film::render_indexed(probe.grid, probe.camera, |r, i| {
            probe.replay(r, i, &field, &mask)
        });
        let mut delta = parity(&cpu, &gpu);
        if kind == 1
            && !args.poles
            && let Some(id) = delta["worst_depth"]["id"].as_u64()
        {
            let i = id as u32;
            let (x, y) = (i % probe.grid.width, i / probe.grid.width);
            let ray = probe.camera.ray(
                (f64::from(x) + 0.5) / f64::from(probe.grid.width),
                (f64::from(y) + 0.5) / f64::from(probe.grid.height),
            );
            let mut budget = -(-draw(i ^ args.seed.wrapping_mul(0x9e3779b9))).ln_1p();
            let mut bins = vec![];
            field.integrate(ray,|b|{
                budget-=b.rate_per_m*(b.exit_m-b.entry_m);
                bins.push(json!({"entry_m":b.entry_m,"exit_m":b.exit_m,"cell":b.cell,"remaining_budget":budget}));
            });
            delta["worst_depth"]["xy"] = json!([x, y]);
            delta["worst_depth"]["intervals"] = json!(bins);
        }
        let dir = args.out.join(name);
        let binned = bin(&gpu, args.scale);
        let mut method = capture::save(&dir, probe.camera, &binned)?;
        if args.poles {
            let mut open = probe.params;
            open.size[3] = 0;
            let control = pass.measure(device, queue, &open, words, 1)?;
            method["strips"] = check_strips(&control.pixels, &gpu)?;
        } else {
            method["vs_geometry"] = capture::comparison(&dir, &binned, &reference.sky)?;
        }
        let mut times = result.timings_ms;
        times.sort_unstable_by(f64::total_cmp);
        method["timing"] = json!({"upload_and_wait_ms":result.upload_ms,"gpu_ms":times,
            "median_ms":percentile(&times,0.5),"p95_ms":percentile(&times,0.95)});
        method["bytes"] = json!(words.len() * 4);
        method["parity"] = delta;
        let ok = method["parity"]["mean_total_variation_pp"]
            .as_f64()
            .unwrap()
            < 0.1
            && method["parity"]["p95_depth_delta_m"].as_f64().unwrap_or(0.) < 0.001
            && method["parity"]["depth_presence_mismatches"]
                .as_u64()
                .unwrap() as f64
                <= 0.001 * probe.grid.ray_count() as f64;
        method["passed"] = json!(ok);
        passed &= ok;
        println!(
            "{name:<8} {} rays   GPU median {} ms   parity {}",
            probe.grid.ray_count(),
            method["timing"]["median_ms"],
            method["parity"]["mean_total_variation_pp"]
        );
        report["methods"][name] = method;
    }
    capture::save_json(&args.out.join("gpu.json"), &report)?;
    ensure!(passed, "CPU and GPU disagree, inspect gpu.json");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn camera_uniform_matches_shader_words() {
        assert_eq!(size_of::<Params>(), 6 * 16);
        for key in [0, 1, 12345, u32::MAX] {
            let v = draw(key);
            assert!(v > 0. && v < 1. && v == f64::from(v as f32));
        }
    }
    #[test]
    fn empty_or_ineffective_strips_are_rejected() {
        let mut raw = vec![[1., 0., 0., -1.]; 21];
        let mut gpu = Frame {
            grid: Grid {
                width: 21,
                height: 1,
                samples_per_axis: 1,
            },
            pixels: vec![hit(Sample::Sky); 21],
        };
        for (i, depth) in [(8, 1.), (10, 2.), (12, 3.)] {
            gpu.pixels[i] = clip(gpu.pixels[i], depth);
        }
        assert!(check_strips(&raw, &gpu).is_err());
        for i in [8, 10, 12] {
            raw[i] = [0.25, 0., 0., 1.5];
        }
        gpu.pixels[12] = clip(pixel(raw[12]).unwrap(), 3.);
        assert!(check_strips(&raw, &gpu).is_err());
        gpu.pixels[10] = clip(pixel([0.5, 0., 0., 1.]).unwrap(), 2.);
        let stats = check_strips(&raw, &gpu).unwrap();
        assert_eq!(stats["clipped_foliage_mass"], json!([0., 0.5, 0.75]));
    }

    #[test]
    fn pole_receives_only_transmitted_mass() {
        let p = pixel([0.25, 0., 0., 1.]).unwrap();
        let hit = clip(p, 3.);
        assert_eq!(hit.mean_hit_depth, Some(1.5));
        assert_eq!(hit.coverage.channels(), [0., 0.75, 0., 0.25]);
    }
}

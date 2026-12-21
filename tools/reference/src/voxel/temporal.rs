//! Flat-colour estimator checks, isolated from any engine-specific TAA.
//! Integer translations give an exact correspondence for the history test.
use super::{
    bake::Observations,
    compare::{Reference, View, metrics},
    field::Field,
    stochastic::{anchored, varying},
};
use crate::{
    capture,
    film::{self, Accumulator, Camera, Coverage, Frame, Grid, Pixel, Sample},
};
use anyhow::{Result, ensure};
use clap::Args;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

#[derive(Args)]
pub struct Temporal {
    bake: PathBuf,
    #[command(flatten)]
    view: View,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 17)]
    seed: u32,
    /// Independent frames in the still-camera convergence test.
    #[arg(long,default_value_t=256,value_parser=clap::value_parser!(u32).range(2..=4096))]
    frames: u32,
}

fn conditional(f: &Frame) -> Option<f64> {
    let mut sum = Accumulator::default();
    for &p in &f.pixels {
        sum.add(Sample::Weighted(p));
    }
    sum.finish(f.pixels.len() as u64).mean_hit_depth
}

fn estimate(values: &[f64], target: f64) -> Value {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let se = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    json!({"mean":mean,"expected":target,"se":se,"z":(se>0.).then(||(mean-target)/se)})
}

impl Temporal {
    pub fn run(self) -> Result<()> {
        let (observations, bake) = Observations::load(&self.bake)?;
        let reference = self.view.load(&bake)?;
        ensure!(
            reference.frame.grid.width >= 16,
            "need at least 16 output columns"
        );
        let f = Field::<f32>::new(&observations);
        let mut meta = capture::manifest();
        meta["bake"] = json!({"source":self.bake,"cells_sha256":bake["cells_sha256"],"spec":observations.spec,
            "asset_sha256":bake["asset_sha256"]});
        meta["geometry"] = reference.meta.clone();
        meta["seed"] = json!(self.seed);
        meta["frames"] = json!(self.frames);
        meta["sampling"] =
            json!("one pixel-centre ray per frame, unit foliage and zero sky in linear light");
        meta["still"] = self.still(&f, &reference)?;
        for stable in [true, false] {
            let name = if stable { "anchored" } else { "varying" };
            meta[name] = motion(&f, &reference, self.seed, stable, &self.out.join(name))?;
        }
        capture::save_json(&self.out.join("temporal.json"), &meta)
    }

    fn still(&self, field: &Field<f32>, reference: &Reference) -> Result<Value> {
        let camera = reference.camera;
        let grid = Grid {
            samples_per_axis: 1,
            ..reference.frame.grid
        };
        let (truth, _) = film::render_indexed(grid, camera, |ray, _| {
            let (p, n) = field.integrate(ray, |_| {});
            (Sample::Weighted(p), n)
        });
        let out = self.out.join("still");
        capture::save(&out.join("integral"), camera, &truth)?;
        let target: Vec<_> = truth.pixels.iter().map(|p| p.coverage.sky).collect();
        let mean_var = target.iter().map(|p| p * (1. - p)).sum::<f64>() / target.len() as f64;
        let mut sum: Vec<_> = target.iter().map(|_| Accumulator::default()).collect();
        let mut snapshots = vec![];
        let mut sky = vec![];
        let mut depth_residual = vec![];
        let depth = conditional(&truth);
        let mut total_hits = 0.;
        for frame in 0..self.frames {
            let (single, _) = film::render_indexed(grid, camera, |ray, id| {
                field.sample(ray, varying(self.seed, frame, id))
            });
            sky.push(single.mean().sky);
            let mut residual = 0.;
            for (acc, &p) in sum.iter_mut().zip(&single.pixels) {
                acc.add(Sample::Weighted(p));
                if let Some(d) = p.mean_hit_depth {
                    total_hits += 1.;
                    residual += d - depth.unwrap_or_default();
                }
            }
            depth_residual.push(residual);
            let n = frame + 1;
            if n.is_power_of_two() || n == self.frames {
                let pixels = sum.iter().map(|a| a.finish(u64::from(n))).collect();
                let average = Frame { grid, pixels };
                let dir = out.join(format!("{n:04}"));
                capture::save(&dir, camera, &average)?;
                let error = capture::comparison(&dir, &average, &target)?;
                snapshots.push(json!({"frames":n,"vs_integral":error,"vs_geometry":metrics(&average,&reference.frame),
                    "expected_rms_pp":100.*(mean_var/f64::from(n)).sqrt(),
                    "mean_hit_m":conditional(&average),"mean":average.mean()}));
            }
        }
        // Centring the depth sum at the integrated conditional mean tests
        // E[hit * (sample_depth - target_depth)] = 0, including misses.
        let depth_check = if total_hits > 0. {
            let scale = f64::from(self.frames) / total_hits;
            for v in &mut depth_residual {
                *v *= scale;
            }
            estimate(&depth_residual, 0.)
        } else {
            Value::Null
        };
        let colours: Vec<_> = sky.iter().map(|s| 1. - s).collect();
        Ok(
            json!({"snapshots":snapshots,"sky":estimate(&sky,truth.mean().sky),
            "unit_linear_radiance":estimate(&colours,truth.mean().foliage),
            "expected_sky_se":(mean_var/(target.len() as f64 * f64::from(self.frames))).sqrt(),
            "expected_depth_m":depth,"conditional_depth_error_m":depth_check,
            "integral_vs_geometry":metrics(&truth,&reference.frame)}),
        )
    }
}

#[derive(Default, Clone, Copy)]
struct History {
    raw: f64,
    filtered: f64,
    unchecked: f64,
    hidden: bool,
}

const ALPHA: f64 = 1. / 8.;

fn update(previous: Option<History>, raw: f64, hidden: bool) -> History {
    let blend = |v: f64| v + ALPHA * (raw - v);
    let unchecked = previous.map_or(raw, |old| blend(old.unchecked));
    let filtered = previous
        .filter(|old| old.hidden == hidden)
        .map_or(raw, |old| blend(old.filtered));
    History {
        raw,
        filtered,
        unchecked,
        hidden,
    }
}

fn diagnostic(sky: f64, hidden: bool) -> Pixel {
    let coverage = if hidden {
        Coverage {
            wood: 1.,
            ..Default::default()
        }
    } else {
        Coverage {
            sky,
            foliage: 1. - sky,
            ..Default::default()
        }
    };
    Pixel {
        coverage,
        mean_hit_depth: None,
    }
}

/// Eight still frames, pan by one pixel per frame behind a foreground strip,
/// remove it at frame 16 and reverse. Follow with a second still interval.
/// The strip never contributes foliage or sky, so stale foreground is visible.
fn motion(
    field: &Field<f32>,
    reference: &Reference,
    seed: u32,
    stable: bool,
    out: &Path,
) -> Result<Value> {
    let g = Grid {
        samples_per_axis: 1,
        ..reference.frame.grid
    };
    let w = g.width as usize;
    let size = w * g.height as usize;
    let mut prev = vec![History::default(); size];
    let mut current = prev.clone();
    let mut last_offset = 0;
    let mut frames = vec![];
    for t in 0..40_u32 {
        let offset = match t {
            0..=7 => 0,
            8..=15 => t as i32 - 7,
            16..=23 => 23 - t as i32,
            _ => 0,
        };
        let c = reference.camera;
        let camera = Camera {
            eye: c.eye + c.right_span * (f64::from(offset) / f64::from(g.width)),
            ..c
        };
        let mut count = 0;
        let mut raw_error = 0.;
        let mut filtered_error = 0.;
        let mut change = [0.; 2];
        let mut common = 0;
        let mut stale = 0.;
        let mut worst = 0_f64;
        let mut revealed = 0;
        for (i, h) in current.iter_mut().enumerate() {
            let (x, y) = (i % w, i / w);
            let old = x as i32 + offset - last_offset;
            let previous =
                (t > 0 && (0..w as i32).contains(&old)).then(|| prev[y * w + old as usize]);
            let hidden = (8..16).contains(&t) && (w / 3..2 * w / 3).contains(&x);
            if hidden {
                *h = update(previous, 0., true);
                continue;
            }
            let ray = camera.ray(
                (x as f64 + 0.5) / w as f64,
                (y as f64 + 0.5) / f64::from(g.height),
            );
            let key = if stable {
                anchored(field.grid, ray, seed)
            } else {
                varying(seed, t, i as u64)
            };
            let value = if matches!(field.sample(ray, key).0, Sample::Sky) {
                1.
            } else {
                0.
            };
            let exact = field.integrate(ray, |_| {}).0.coverage.sky;
            *h = update(previous, value, false);
            count += 1;
            raw_error += (value - exact).abs();
            filtered_error += (h.filtered - exact).abs();
            let drift = (h.unchecked - h.filtered).abs();
            stale += drift;
            worst = worst.max(drift);
            if let Some(old) = previous {
                if old.hidden {
                    revealed += 1;
                } else {
                    common += 1;
                    change[0] += (value - old.raw).abs();
                    change[1] += (h.filtered - old.filtered).abs();
                }
            }
        }
        let pp = 100. / f64::from(count);
        let step = 100. / f64::from(common.max(1));
        frames.push(
            json!({"frame":t,"offset_pixels":offset,"visible":count,"revealed":revealed,
            "compared":common,"mae_pp":[pp*raw_error,pp*filtered_error],
            "reprojected_change_pp":[step*change[0],step*change[1]],
            "unchecked_history_delta_pp":pp*stale,"worst_unchecked_delta_pp":100.*worst}),
        );
        for (name, channel) in [("raw", 0), ("filtered", 1), ("unchecked", 2)] {
            let pixels = current
                .iter()
                .map(|h| {
                    diagnostic(
                        [h.raw, h.filtered, h.unchecked][channel],
                        h.hidden && channel != 2,
                    )
                })
                .collect();
            capture::save(
                &out.join(format!("{t:04}")).join(name),
                camera,
                &Frame { grid: g, pixels },
            )?;
        }
        std::mem::swap(&mut prev, &mut current);
        last_offset = offset;
    }
    Ok(
        json!({"alpha":ALPHA,"grid":g,"history_bytes_per_pixel":size_of::<History>(),
        "frames":frames,"channels":["raw","filtered"],"foreground_frames":[8,15]}),
    )
}

#[test]
fn history_is_rejected_on_visibility_change() {
    let old = update(None, 0., true);
    let clear = update(Some(old), 1., false);
    assert_eq!(clear.filtered, 1.);
    assert_eq!(clear.unchecked, ALPHA);
    assert_eq!(update(Some(clear), 0., false).filtered, 1. - ALPHA);
}

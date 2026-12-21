//! Compare a bake to the recorded geometry rays. Never refit on the test view.
use super::stochastic::varying;
use super::{
    bake::Observations,
    field::{Field, Rate},
    mask::Mask,
};
use crate::{
    capture,
    film::{self, Accumulator, Camera, Coverage, Frame, Grid, Pixel, Sample},
    ray::Ray,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Args)]
pub struct Compare {
    /// A directory produced by bake.
    bake: PathBuf,
    #[command(flatten)]
    view: View,
    #[arg(long)]
    out: PathBuf,
    /// Regular subpixel samples per output pixel axis, per candidate.
    #[arg(long,default_value_t=8,value_parser=clap::value_parser!(u32).range(1..=128))]
    samples: u32,
    /// Also emit the complete first-hit density for each integrated ray.
    #[arg(long)]
    distributions: bool,
    /// Also render a losslessly packed scalar field and check every pixel.
    #[arg(long)]
    sparse: bool,
    #[arg(long, default_value_t = 17)]
    seed: u32,
}

#[derive(Args)]
pub struct View {
    /// Geometry capture containing report.json and numbered frames.
    #[arg(long)]
    reference: PathBuf,
    #[arg(long, default_value_t = 0)]
    frame: usize,
    /// Average each B x B tile of the recorded geometry before comparison.
    #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u32).range(1..))]
    bin: u32,
}

pub struct Reference {
    pub frame: Frame,
    pub camera: Camera,
    pub sky: Vec<f64>,
    pub meta: Value,
}

fn decode(bytes: &[u8]) -> Result<Pixel> {
    let mut v = [0.; 5];
    for (i, w) in bytes.as_chunks::<4>().0.iter().enumerate() {
        v[i] = f64::from(f32::from_le_bytes(*w));
    }
    let [sky, foliage, rear, wood, depth] = v;
    let total = sky + foliage + rear + wood;
    ensure!(
        v[..4].iter().all(|n| (0.0..=1.0).contains(n)) && wood == 0. && (total - 1.).abs() < 1e-6,
        "bad reference coverage"
    );
    ensure!(
        depth.is_finite()
            && (if foliage + rear > 0. {
                depth >= 0.
            } else {
                depth == -1.
            }),
        "bad reference depth"
    );
    Ok(Pixel {
        coverage: Coverage {
            sky: sky / total,
            foliage: foliage / total,
            rear: rear / total,
            wood,
        },
        mean_hit_depth: (depth >= 0.).then_some(depth),
    })
}

impl View {
    pub(super) fn at(reference: PathBuf, frame: usize, bin: u32) -> Self {
        Self {
            reference,
            frame,
            bin,
        }
    }

    pub fn load(&self, bake: &Value) -> Result<Reference> {
        let src = &self.reference;
        let bytes = fs::read(src.join("report.json")).context("read geometry report")?;
        let meta: Value = serde_json::from_slice(&bytes)?;
        ensure!(
            meta["asset_sha256"].is_string() && meta["asset_sha256"] == bake["asset_sha256"],
            "bake and reference asset mismatch"
        );
        ensure!(
            meta["projection"] == "orthographic"
                && meta["units"] == "metres"
                && meta["include_wood"] == false
                && meta["schema"] == 1,
            "expected an orthographic, foliage-only geometry reference"
        );
        let frame = &meta["frames"][self.frame];
        ensure!(frame["frame"] == self.frame, "missing reference frame");
        let g: Grid = serde_json::from_value(frame["grid"].clone())?;
        let camera: Camera = serde_json::from_value(frame["camera"].clone())?;
        ensure!(
            camera.eye.is_finite()
                && camera.direction.is_normalized()
                && camera.right_span.is_finite()
                && camera.up_span.is_finite()
                && camera.far > 0.,
            "bad camera"
        );
        let b = self.bin;
        ensure!(
            g.width > 0 && g.height > 0 && g.width.is_multiple_of(b) && g.height.is_multiple_of(b),
            "bin must divide both reference dimensions"
        );
        let grid = Grid {
            width: g.width / b,
            height: g.height / b,
            samples_per_axis: g
                .samples_per_axis
                .checked_mul(b)
                .context("sample overflow")?,
        };
        let raw = fs::read(src.join(format!("{:04}", self.frame)).join("pixels.f32le"))?;
        ensure!(
            raw.len().is_multiple_of(20) && raw.len() / 20 == g.width as usize * g.height as usize,
            "reference size mismatch"
        );
        let mut pixels = vec![];
        for y in 0..grid.height {
            for x in 0..grid.width {
                let mut acc = Accumulator::default();
                for dy in 0..b {
                    for dx in 0..b {
                        let i =
                            ((y * b + dy) as usize * g.width as usize + (x * b + dx) as usize) * 20;
                        acc.add(Sample::Weighted(decode(&raw[i..i + 20])?));
                    }
                }
                pixels.push(acc.finish(u64::from(b).pow(2)));
            }
        }
        let frame = Frame { grid, pixels };
        let sky = frame.pixels.iter().map(|p| p.coverage.sky).collect();
        let meta = json!({"capture":src,"frame":self.frame,"bin":self.bin,"binary_sha256":meta["binary_sha256"],
            "report_sha256":format!("{:x}",Sha256::digest(&bytes)),"pixels_sha256":format!("{:x}",Sha256::digest(&raw)),
            "grid":grid,"mean":frame.mean(),"camera":camera});
        Ok(Reference {
            frame,
            camera,
            sky,
            meta,
        })
    }
}

pub fn metrics(candidate: &Frame, reference: &Frame) -> Value {
    let mut depth = 0.;
    let mut mass = 0.;
    let mut crossings = 0;
    let mut signed = 0.;
    let mut abs = 0.;
    let mut squared = 0.;
    for (a, b) in candidate.pixels.iter().zip(&reference.pixels) {
        let x = a.coverage.sky;
        let y = b.coverage.sky;
        let err = (x - y) * 100.;
        signed += err;
        abs += err.abs();
        squared += err * err;
        crossings += usize::from((x >= 0.5) != (y >= 0.5));
        // Shared projected hit mass weights differences between *conditional*
        // mean depths. A miss is never a fictitious surface at distance zero.
        if let (Some(d), Some(e)) = (a.mean_hit_depth, b.mean_hit_depth) {
            let w = 1. - x.max(y);
            depth += w * (d - e).abs();
            mass += w;
        }
    }
    let n = candidate.pixels.len() as f64;
    json!({"signed_pp":signed/n, "mae_pp":abs/n, "rms_pp":(squared/n).sqrt(),
        "silhouette_disagreement":crossings as f64/n,"overlap":mass/n,
        "depth_mae_m":(mass>0.).then(||depth/mass)})
}

struct Run<'a> {
    reference: &'a Reference,
    grid: Grid,
    root: &'a Path,
}

impl Run<'_> {
    fn render(
        &self,
        name: &str,
        bytes: usize,
        trace: impl Fn(Ray, u64) -> (Sample, u32) + Sync,
    ) -> Result<(Frame, Value)> {
        let dir = self.root.join(name);
        let now = Instant::now();
        let (frame, steps) = film::render_indexed(self.grid, self.reference.camera, trace);
        let seconds = now.elapsed().as_secs_f64();
        let mut meta = capture::save(&dir, self.reference.camera, &frame)?;
        meta["bytes"] = json!(bytes);
        meta["seconds"] = json!(seconds);
        meta["steps_per_ray"] = json!(steps as f64 / self.grid.ray_count() as f64);
        meta["error"] = capture::comparison(&dir, &frame, &self.reference.sky)?;
        meta["metrics"] = metrics(&frame, &self.reference.frame);
        println!(
            "{name:<14} {:+7.3} pp bias  {:6.3} pp MAE  {bytes:>9} B  {seconds:6.3}s",
            meta["metrics"]["signed_pp"].as_f64().unwrap(),
            meta["metrics"]["mae_pp"].as_f64().unwrap()
        );
        Ok((frame, meta))
    }

    fn integrated<K: Rate>(
        &self,
        name: &str,
        field: &Field<K>,
        distributions: bool,
    ) -> Result<(Frame, Value)> {
        let (frame, mut meta) = self.render(name, field.bytes(), |ray, _| {
            let (pixel, steps) = field.integrate(ray, |_| {});
            (Sample::Weighted(pixel), steps)
        })?;
        let p = &meta["error"]["worst_pixel"];
        let x = p["x"].as_u64().unwrap() as f64;
        let y = p["y"].as_u64().unwrap() as f64;
        let ray = self.reference.camera.ray(
            (x + 0.5) / f64::from(self.grid.width),
            (y + 0.5) / f64::from(self.grid.height),
        );
        let mut bins = vec![];
        let (centre, _) = field.integrate(ray, |b| bins.push(b));
        meta["worst_pixel_centre_ray"] =
            json!({"bins":bins,"miss":centre.coverage.sky,"mean_hit_m":centre.mean_hit_depth});
        if distributions {
            self.save_distributions(name, field)?;
        }
        Ok((frame, meta))
    }

    /// Optional, since an uncompressed record per nonempty segment per
    /// subpixel can dwarf the field. Rewalk outside the render timer.
    fn save_distributions<K: Rate>(&self, name: &str, field: &Field<K>) -> Result<()> {
        let mut out = BufWriter::new(File::create(self.root.join(name).join("rays.jsonl"))?);
        let g = self.grid;
        let n = g.samples_per_axis;
        let mut bins = vec![];
        for y in 0..g.height {
            for x in 0..g.width {
                for j in 0..n {
                    for i in 0..n {
                        let u = (f64::from(x) + (f64::from(i) + 0.5) / f64::from(n))
                            / f64::from(g.width);
                        let v = (f64::from(y) + (f64::from(j) + 0.5) / f64::from(n))
                            / f64::from(g.height);
                        bins.clear();
                        let ray = self.reference.camera.ray(u, v);
                        let (pixel, _) = field.integrate(ray, |b| bins.push(b));
                        serde_json::to_writer(&mut out, &(x, y, i, j, pixel.coverage.sky, &bins))?;
                        writeln!(out)?;
                    }
                }
            }
        }
        Ok(out.flush()?)
    }
}

impl Compare {
    pub fn run(self) -> Result<()> {
        let (obs, bake) = Observations::load(&self.bake)?;
        let reference = self.view.load(&bake)?;
        let mut report = capture::manifest();
        report["bake"] = json!({"source":self.bake,"spec":obs.spec,"asset_sha256":bake["asset_sha256"],
            "shift":bake["shift"],"cells_sha256":bake["cells_sha256"],"revision":bake["repository_head"]});
        report["geometry"] = reference.meta.clone();
        report["distributions"] = json!(self.distributions);
        let grid = Grid {
            samples_per_axis: self.samples,
            ..reference.frame.grid
        };
        capture::save(
            &self.out.join("geometry"),
            reference.camera,
            &reference.frame,
        )?;
        let run = Run {
            reference: &reference,
            grid,
            root: &self.out,
        };
        let scalar = Field::<f32>::new(&obs);
        let (integral, a) = run.integrated("scalar", &scalar, self.distributions)?;
        let (_, b) = run.integrated("axial", &Field::<[f32; 3]>::new(&obs), self.distributions)?;
        let (random, mut c) = run.render("random", scalar.bytes(), |ray, id| {
            scalar.sample(ray, varying(self.seed, 0, id))
        })?;
        c["vs_integral"] = metrics(&random, &integral);
        report["seed"] = json!(self.seed);
        report["methods"] = json!({"scalar":a,"axial":b,"random":c});
        if self.sparse {
            let sparse = Field::<f32>::sparse(&obs)?;
            let (replay, m) = run.integrated("sparse", &sparse, self.distributions)?;
            ensure!(
                replay.pixels.iter().zip(&integral.pixels).all(|(a, b)| {
                    a.coverage.channels() == b.coverage.channels()
                        && a.mean_hit_depth == b.mean_hit_depth
                }),
                "sparse replay changed the result"
            );
            report["methods"]["sparse"] = m;
        }
        for (name, seed) in [("cutoff", None), ("hashed", Some(self.seed))] {
            let mask = Mask::new(&obs, seed)?;
            let (_, mut result) = run.render(name, mask.bytes(), |ray, _| mask.trace(ray))?;
            result["occupied"] = json!(mask.occupied());
            result["mask_seed"] = json!(seed);
            report["methods"][name] = result;
        }
        capture::save_json(&self.out.join("comparison.json"), &report)
    }
}

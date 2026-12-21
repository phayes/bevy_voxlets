//! Paired line probes. Marching a fresh set of rays in every cell would
//! destroy the very correlations we need to measure.
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::Args;
use glam::{DVec3, UVec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::grid::{Lattice, random};
use crate::{capture, film::Layer, ray::Ray, scene::Scene, tree};

#[derive(Args)]
pub struct Bake {
    /// A RAMI GLB. Bake foliage only.
    asset: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Cell edge in metres.
    #[arg(long)]
    edge: f64,
    /// Shift in cells on all axes. 0.5 tests sensitivity to the grid origin.
    #[arg(long, default_value_t = 0.)]
    shift: f64,
    /// A square stratified grid per projected cell face.
    #[arg(long,default_value_t=8,value_parser=clap::value_parser!(u32).range(1..=64))]
    samples: u32,
    #[arg(long, default_value_t = 1)]
    seed: u32,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Spec {
    pub grid: Lattice,
    pub samples: u32,
    pub seed: u32,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub count: UVec3,
    pub rear: u32,
}

#[derive(Clone, Debug)]
pub struct Observations {
    pub spec: Spec,
    pub cells: Vec<Cell>,
}

#[derive(Default)]
struct Column {
    events: Vec<[u32; 8]>,
    covered: u32,
}

impl Spec {
    pub fn trials(self) -> u32 {
        self.samples * self.samples
    }

    fn column(self, axis: usize, index: u32) -> UVec3 {
        let mut p = UVec3::ZERO;
        let u = (axis + 1) % 3;
        p[u] = index % self.grid.dims[u];
        p[(axis + 2) % 3] = index / self.grid.dims[u];
        p
    }

    /// Reconstruct every ray, including misses, from its axis and id.
    pub fn probe(self, axis: usize, id: u32) -> Ray {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        let mut p = self.column(axis, id / self.trials()).as_dvec3();
        let n = self.samples;
        let key =
            ((self.seed as u64) << 32 | id as u64) ^ (axis as u64).wrapping_mul(0xd6e8feb86659fd93);
        p[u] += (f64::from(id % n) + random(key)) / f64::from(n);
        p[v] += (f64::from(id / n % n) + random(key ^ 0xa0761d6478bd642f)) / f64::from(n);
        p[axis] = f64::from(self.grid.dims[axis]);
        Ray {
            origin: self.grid.min + p * self.grid.edge,
            direction: -DVec3::AXES[axis],
            far: p[axis] * self.grid.edge,
        }
    }

    fn trace_column(self, scene: &Scene, axis: usize, column: u32) -> Column {
        let mut out = Column::default();
        let mut hits = Vec::new();
        let mut p = self.column(axis, column);
        let size = self.grid.dims[axis];
        for j in 0..self.trials() {
            let id = column * self.trials() + j;
            scene.hits(self.probe(axis, id), &mut hits);
            out.covered += u32::from(!hits.is_empty());
            let mut previous = None;
            for &hit in &hits {
                // A leaf at a cell plane belongs to the low-inclusive cell.
                let t = hit.intersection.distance;
                let coord = (f64::from(size) - t / self.grid.edge).floor() as u32;
                p[axis] = coord.min(size - 1);
                if previous == Some(p[axis]) {
                    continue;
                }
                previous = Some(p[axis]);
                let n = scene.geometric_normal(hit).as_vec3();
                let local = t - f64::from(size - 1 - p[axis]) * self.grid.edge;
                let layer = match scene.mesh(hit).layer {
                    Layer::Foliage => 0,
                    Layer::Rear => 1,
                    Layer::Wood => unreachable!("bake foliage only"),
                };
                out.events.push([
                    self.grid.index(p) as u32,
                    id,
                    axis as u32,
                    layer,
                    (local.clamp(0., self.grid.edge) as f32).to_bits(),
                    n.x.to_bits(),
                    n.y.to_bits(),
                    n.z.to_bits(),
                ]);
            }
        }
        out
    }

    pub fn collect(self, scene: &Scene, mut log: impl Write) -> Result<(Observations, Vec<Value>)> {
        self.grid.validate()?;
        ensure!((1..=64).contains(&self.samples), "invalid sample grid");
        let mut cells = vec![Cell::default(); self.grid.cell_count()];
        let mut reports = Vec::new();
        for axis in 0..3 {
            let depth = self.grid.dims[axis];
            let count = self.grid.cell_count() as u32 / depth;
            ensure!(
                count.checked_mul(self.trials()).is_some(),
                "probe id overflow"
            );
            let mut sky = 0.;
            let mut product = 0.;
            let mut absolute = 0.;
            let mut worst = (-1., 0, 0., 0.);
            let mut events = 0_u64;
            // Keep bounded batches and deterministic column order regardless of thread count.
            let batch_size = (65536 / self.trials()).min(256);
            for start in (0..count).step_by(batch_size as usize) {
                let batch: Vec<_> = (start..(start + batch_size).min(count))
                    .into_par_iter()
                    .map(|column| self.trace_column(scene, axis, column))
                    .collect();
                for (j, col) in batch.iter().enumerate() {
                    events += col.events.len() as u64;
                    for event in &col.events {
                        let c = &mut cells[event[0] as usize];
                        c.count[axis] += 1;
                        c.rear += event[3];
                        for word in event {
                            log.write_all(&word.to_le_bytes())?;
                        }
                    }
                    let id = start + j as u32;
                    let mut p = self.column(axis, id);
                    let n = f64::from(self.trials());
                    let actual = 1. - f64::from(col.covered) / n;
                    let mut independent = 1.;
                    for z in 0..depth {
                        p[axis] = z;
                        independent *= 1. - f64::from(cells[self.grid.index(p)].count[axis]) / n;
                    }
                    let error = (independent - actual).abs();
                    if error > worst.0 {
                        worst = (error, id, actual, independent);
                    }
                    absolute += error;
                    sky += actual;
                    product += independent;
                }
            }
            let columns = f64::from(count);
            // Replay a line in the worst column through the camera traversal.
            // Check independence using the cells and path lengths visited there.
            let mut layers = Vec::new();
            let mut replay = 1_f64;
            let mut steps = 0;
            self.grid
                .walk(self.probe(axis, worst.1 * self.trials()), |id, a, b| {
                    steps += 1;
                    let hits = cells[id].count[axis];
                    if hits > 0 {
                        layers.push(
                            json!({"cell":self.grid.coords(id),"hits":hits,"entry_m":a,"exit_m":b}),
                        );
                        replay *= 1. - f64::from(hits) / f64::from(self.trials());
                    }
                    true
                });
            ensure!(
                steps == depth && (replay - worst.3).abs() < 1e-10,
                "column replay disagrees with bake"
            );
            reports.push(json!({
                "axis":axis,"rays":count*self.trials(),"events":events,
                "paired_sky":sky/columns,"independent_sky":product/columns,
                "column_mae_pp":100.*absolute/columns,
                "worst_column":{"id":worst.1, "nonempty_layers":layers,"paired":worst.2,"independent":worst.3,"absolute_pp":100.*worst.0},
            }));
        }
        log.flush()?;
        Ok((Observations { spec: self, cells }, reports))
    }
}

impl Observations {
    pub fn encode(&self) -> Vec<u8> {
        self.cells
            .iter()
            .flat_map(|c| [c.count.x, c.count.y, c.count.z, c.rear])
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    pub fn load(dir: &Path) -> Result<(Self, Value)> {
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("bake.json"))?)?;
        ensure!(
            manifest["format"] == "voxlets-probes-v1",
            "unsupported bake format"
        );
        let spec: Spec = serde_json::from_value(manifest["spec"].clone())?;
        spec.grid.validate()?;
        ensure!((1..=64).contains(&spec.samples), "invalid sample count");
        let data = fs::read(dir.join("cells.u32le"))?;
        ensure!(
            data.len() == spec.grid.cell_count() * 16
                && manifest["cells_sha256"] == format!("{:x}", Sha256::digest(&data)),
            "invalid or mismatched cell file"
        );
        let cells: Vec<_> = data
            .as_chunks::<16>()
            .0
            .iter()
            .map(|bytes| {
                let [x, y, z, rear] = bytes
                    .as_chunks::<4>()
                    .0
                    .try_into()
                    .map(|w: [[u8; 4]; 4]| w.map(u32::from_le_bytes))
                    .unwrap();
                Cell {
                    count: UVec3::new(x, y, z),
                    rear,
                }
            })
            .collect();
        ensure!(
            cells
                .iter()
                .all(|c| c.count.max_element() <= spec.trials() && c.rear <= c.count.element_sum()),
            "invalid probe counts"
        );
        Ok((Self { spec, cells }, manifest))
    }
}

impl Bake {
    pub fn run(self) -> Result<()> {
        let start = std::time::Instant::now();
        let data =
            fs::read(&self.asset).with_context(|| format!("reading {}", self.asset.display()))?;
        let mut report = capture::manifest();
        report["format"] = json!("voxlets-probes-v1");
        report["seed"] = json!(self.seed);
        report["sampling"] = json!("stratified shared lines along negative X, Y and Z");
        report["asset"] = json!(self.asset.file_name().unwrap().to_string_lossy());
        report["asset_sha256"] = json!(format!("{:x}", Sha256::digest(&data)));
        let scene = tree::load(&data, false)?;
        drop(data);
        let grid = Lattice::covering(
            scene.bounds().context("empty scene")?,
            self.edge,
            self.shift,
        )?;
        let spec = Spec {
            grid,
            samples: self.samples,
            seed: self.seed,
        };
        println!(
            "{}  {} m  {:?}  {} probes per face",
            self.asset.display(),
            self.edge,
            grid.dims,
            spec.trials()
        );
        fs::create_dir_all(&self.out)?;
        let log = BufWriter::new(File::create(self.out.join("hits.u32le"))?);
        let (observations, axes) = spec.collect(&scene, log)?;
        let bytes = observations.encode();
        report["spec"] = json!(observations.spec);
        report["shift"] = json!(self.shift);
        report["axes"] = json!(axes);
        report["nonempty"] = json!(
            observations
                .cells
                .iter()
                .filter(|c| c.count != UVec3::ZERO)
                .count()
        );
        report["cells_sha256"] = json!(format!("{:x}", Sha256::digest(&bytes)));
        fs::write(self.out.join("cells.u32le"), bytes)?;
        report["seconds"] = json!(start.elapsed().as_secs_f64());
        capture::save_json(&self.out.join("bake.json"), &report)?;
        let (saved, _) = Observations::load(&self.out)?;
        ensure!(saved.cells == observations.cells, "bake round trip failed");
        println!(
            "{} nonempty cells in {:.2}s",
            report["nonempty"],
            start.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

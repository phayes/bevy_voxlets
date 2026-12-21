//! A scalar Beer–Lambert fit and a diagnostic using three measured axes.
//! Same cell traversal and units for exact integration and sampled depths.
use super::{
    bake::{Cell, Observations, Spec},
    grid::Lattice,
    mask::Packed,
};
use crate::{
    film::{Coverage, Pixel},
    ray::Ray,
};
use glam::DVec3;
use serde::Serialize;

pub trait Rate: Copy + Sync + Default {
    fn fit(cell: Cell, spec: Spec) -> Self;
    fn per_metre(self, direction: DVec3) -> f64;
}

pub fn probability(cell: Cell, spec: Spec) -> f64 {
    f64::from(cell.count.element_sum()) / f64::from(3 * spec.trials())
}

fn fit(p: f64, trials: u32, h: f64) -> f32 {
    // A fully covered face gives only a lower bound on the extinction.
    // Reserve half a miss in that case, without inflating empty cells.
    let bounded = p.min(1. - 0.5 / f64::from(trials));
    (-(-bounded).ln_1p() / h) as f32
}

impl Rate for f32 {
    fn fit(c: Cell, s: Spec) -> Self {
        fit(probability(c, s), 3 * s.trials(), s.grid.edge)
    }
    fn per_metre(self, _: DVec3) -> f64 {
        f64::from(self)
    }
}

impl Rate for [f32; 3] {
    fn fit(c: Cell, s: Spec) -> Self {
        c.count.to_array().map(|v| {
            fit(
                f64::from(v) / f64::from(s.trials()),
                s.trials(),
                s.grid.edge,
            )
        })
    }
    fn per_metre(self, d: DVec3) -> f64 {
        // An ellipsoid aligned with the grid. No off-diagonal terms.
        (DVec3::from_array(self.map(f64::from)) * d).length()
    }
}

pub fn rear_fraction(c: Cell) -> f32 {
    c.rear as f32 / c.count.element_sum().max(1) as f32
}
pub enum Storage<K> {
    Dense(Vec<(K, f32)>),
    Sparse(Packed<(K, f32)>),
}

pub struct Field<K> {
    pub grid: Lattice,
    pub data: Storage<K>,
}

#[derive(Debug, Serialize)]
pub struct Bin {
    pub cell: glam::UVec3,
    pub entry_m: f64,
    pub exit_m: f64,
    pub rate_per_m: f64,
    pub probability: f64,
    pub rear_fraction: f64,
}

fn centroid(tau: f64) -> f64 {
    // Conditional mean position in a unit interval for truncated exponential.
    if tau < 0.001 {
        0.5 - tau / 12. + tau * tau * tau / 720.
    } else {
        tau.recip() - tau.exp_m1().recip()
    }
}

impl<K: Rate> Field<K> {
    pub fn new(obs: &Observations) -> Self {
        Self {
            grid: obs.spec.grid,
            data: Storage::Dense(
                obs.cells
                    .iter()
                    .map(|&c| (K::fit(c, obs.spec), rear_fraction(c)))
                    .collect(),
            ),
        }
    }

    pub fn sparse(obs: &Observations) -> anyhow::Result<Self> {
        let grid = obs.spec.grid;
        let data = Storage::Sparse(Packed::build(grid, |i| {
            let c = obs.cells[i];
            (c.count != glam::UVec3::ZERO).then(|| (K::fit(c, obs.spec), rear_fraction(c)))
        })?);
        Ok(Self { grid, data })
    }

    pub fn cell(&self, i: usize) -> (K, f32) {
        match &self.data {
            Storage::Dense(data) => data[i],
            Storage::Sparse(data) => data.get(self.grid.coords(i)).unwrap_or_default(),
        }
    }

    pub fn bytes(&self) -> usize {
        match &self.data {
            Storage::Dense(data) => size_of_val(&data[..]),
            Storage::Sparse(data) => data.bytes(),
        }
    }

    /// ray.far may be a nearer opaque surface. The remaining transmission
    /// belongs to that background. It is sky for the foliage-only captures.
    pub fn integrate(&self, ray: Ray, mut record: impl FnMut(Bin)) -> (Pixel, u32) {
        let mut survival = 1.;
        let mut steps = 0;
        let mut depth = 0.;
        let mut c = Coverage::default();
        self.grid.walk(ray, |i, a, b| {
            steps += 1;
            let (k, rear) = self.cell(i);
            let rate = k.per_metre(ray.direction);
            if rate > 0. {
                let tau = rate * (b - a);
                let w = survival * -(-tau).exp_m1();
                let r = f64::from(rear);
                c.foliage += w * (1. - r);
                c.rear += w * r;
                depth += w * (a + (b - a) * centroid(tau));
                record(Bin {
                    cell: self.grid.coords(i),
                    entry_m: a,
                    exit_m: b,
                    rate_per_m: rate,
                    probability: w,
                    rear_fraction: r,
                });
                survival *= (-tau).exp();
            }
            survival > 0.
        });
        c.sky = survival;
        let hits = c.foliage + c.rear;
        let mean_hit_depth = (hits > 0.).then(|| depth / hits);
        // A nearly opaque stack can accumulate a few ulps above one.
        c.foliage = c.foliage.min(1.);
        c.rear = c.rear.min(1.);
        (
            Pixel {
                coverage: c,
                mean_hit_depth,
            },
            steps,
        )
    }
}

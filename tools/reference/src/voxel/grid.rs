use crate::ray::{Bounds, Ray};
use anyhow::{Result, ensure};
use glam::{DVec3, IVec3, UVec3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Lattice {
    pub min: DVec3,
    pub dims: UVec3,
    pub edge: f64,
}

impl Lattice {
    /// Pad each side and round up to 4-cell blocks. A shifted grid still
    /// covers the entire source, with the same dimensions and byte cost.
    pub fn covering(b: Bounds, edge: f64, offset: f64) -> Result<Self> {
        ensure!(
            edge.is_finite() && edge > 0. && (0.0..=0.5).contains(&offset),
            "invalid grid spacing or offset"
        );
        let dims = ((b.max - b.min) / edge + 2.).ceil();
        ensure!(dims.max_element() < 65536., "invalid grid dimensions");
        let dims = ((dims.as_uvec3() + 3) / 4) * 4;
        let min = (b.max + b.min - dims.as_dvec3() * edge) * 0.5 + offset * edge;
        let grid = Self { min, dims, edge };
        grid.validate()?;
        Ok(grid)
    }

    pub fn validate(self) -> Result<()> {
        ensure!(
            self.min.is_finite()
                && self.edge.is_finite()
                && self.edge > 0.
                && self.dims.min_element() > 0
                && self.dims.max_element() <= 65536
                && self.dims.as_dvec3().element_product() <= 16_777_216.,
            "invalid grid or more than 16M cells"
        );
        Ok(())
    }

    pub fn cell_count(self) -> usize {
        self.dims.element_product() as usize
    }

    pub fn index(self, p: UVec3) -> usize {
        (p.x + self.dims.x * (p.y + self.dims.y * p.z)) as usize
    }

    pub fn coords(self, i: usize) -> UVec3 {
        let i = i as u32;
        UVec3::new(
            i % self.dims.x,
            (i / self.dims.x) % self.dims.y,
            i / (self.dims.x * self.dims.y),
        )
    }

    pub fn bounds(self) -> Bounds {
        Bounds {
            min: self.min,
            max: self.min + self.edge * self.dims.as_dvec3(),
        }
    }

    /// Visit non-empty intervals in front-to-back order. Cells are half open.
    /// All tied axes advance together so a corner contact adds no path length.
    pub fn walk(self, ray: Ray, mut visit: impl FnMut(usize, f64, f64) -> bool) {
        let b = self.bounds();
        let Some((mut start, end)) = b.interval(ray) else {
            return;
        };
        if start >= end {
            return;
        }
        let p = (ray.origin + ray.direction * start - self.min) / self.edge;
        let mut cell = p
            .floor()
            .as_ivec3()
            .clamp(IVec3::ZERO, self.dims.as_ivec3() - 1);
        let mut step = IVec3::ZERO;
        let mut next = DVec3::splat(f64::INFINITY);
        let mut delta = DVec3::ZERO;
        for i in 0..3 {
            let d = ray.direction[i];
            if d == 0. {
                if ray.origin[i] >= b.max[i] {
                    return;
                }
                continue;
            }
            step[i] = if d > 0. { 1 } else { -1 };
            let plane = cell[i] + i32::from(d > 0.);
            next[i] = (self.min[i] + self.edge * f64::from(plane) - ray.origin[i]) / d;
            delta[i] = self.edge / d.abs();
        }
        loop {
            let exit = next.min_element().min(end);
            if exit > start && !visit(self.index(cell.as_uvec3()), start, exit) {
                break;
            }
            if exit >= end {
                break;
            }
            for i in 0..3 {
                if next[i] <= exit {
                    cell[i] += step[i];
                    if cell[i] < 0 || cell[i] >= self.dims[i] as i32 {
                        return;
                    }
                    next[i] += delta[i];
                }
            }
            start = start.max(exit);
        }
    }
}

/// Stateless, reproducible draws. The conversion uses centres of 32-bit bins.
pub fn random(key: u64) -> f64 {
    let mut x = key.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    (((x ^ (x >> 31)) >> 32) as f64 + 0.5) / 4294967296.
}

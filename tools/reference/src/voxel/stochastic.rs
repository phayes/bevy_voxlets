//! Sample the very same piecewise exponential as field::integrate. A new
//! random number per voxel would be unnecessary and complicate replay.
use super::{
    field::{Field, Rate},
    grid::{Lattice, random},
};
use crate::{
    film::{Layer, Sample},
    ray::Ray,
};

pub fn varying(seed: u32, frame: u32, sample: u64) -> u64 {
    ((u64::from(seed) << 32) | u64::from(frame)).wrapping_mul(0xd6e8feb86659fd93) ^ sample
}

/// Quantise the closest point of the viewing line to the object's centre.
/// Translation along the line and changes in screen pixel leave its key alone.
pub fn anchored(grid: Lattice, ray: Ray, seed: u32) -> u64 {
    let relative = ray.origin - (grid.min + grid.dims.as_dvec3() * (0.5 * grid.edge));
    let p = relative - ray.direction * ray.direction.dot(relative);
    let q = (p * (4096. / grid.edge)).round().as_i64vec3();
    (q.x as u64).wrapping_mul(0x94d049bb133111eb)
        ^ (q.y as u64).wrapping_mul(0xbf58476d1ce4e5b9)
        ^ (q.z as u64).wrapping_mul(0x9e3779b97f4a7c15)
        ^ (u64::from(seed) << 32)
}

impl<K: Rate> Field<K> {
    pub fn sample(&self, ray: Ray, key: u64) -> (Sample, u32) {
        self.sample_draws(ray, random(key), random(key ^ 0x632be59bd9b4e019))
    }

    /// External uniform draws allow the CPU to replay the GPU's exact stream.
    pub fn sample_draws(&self, ray: Ray, extinction: f64, material: f64) -> (Sample, u32) {
        debug_assert!((0.0..1.0).contains(&extinction) && (0.0..1.0).contains(&material));
        let mut budget = -(-extinction).ln_1p();
        let mut result = Sample::Sky;
        let mut steps = 0;
        self.grid.walk(ray, |id, a, b| {
            steps += 1;
            let (k, rear) = self.cell(id);
            let rate = k.per_metre(ray.direction);
            let tau = rate * (b - a);
            if budget < tau {
                let layer = if material < f64::from(rear) {
                    Layer::Rear
                } else {
                    Layer::Foliage
                };
                result = Sample::Surface {
                    layer,
                    depth: a + budget / rate,
                };
                return false;
            }
            budget -= tau;
            true
        });
        (result, steps)
    }
}

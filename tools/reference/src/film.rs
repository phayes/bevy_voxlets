//! Regular pixel-centre quadrature. Each ray contributes once. Pixels can be
//! evaluated in any order, but sums within and across pixels are deterministic.
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::ray::Ray;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Camera {
    pub eye: DVec3,
    pub direction: DVec3,
    pub right_span: DVec3,
    pub up_span: DVec3,
    pub far: f64,
}

impl Camera {
    /// (0, 0) is the upper left corner. Spans are full lengths in metres.
    pub fn ray(&self, u: f64, v: f64) -> Ray {
        Ray {
            origin: self.eye + (u - 0.5) * self.right_span + (0.5 - v) * self.up_span,
            direction: self.direction,
            far: self.far,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
    pub samples_per_axis: u32,
}

impl Grid {
    pub fn ray_count(self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * u64::from(self.samples_per_axis).pow(2)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    Foliage,
    Rear,
    Wood,
}

#[derive(Debug, Clone, Copy)]
pub enum Sample {
    Sky,
    Weighted(Pixel),
    Surface {
        layer: Layer,
        depth: f64,
    },
    /// A closed-form expectation, with no fictitious opaque surface depth.
    Slab {
        transmittance: f64,
    },
}

#[derive(Debug, Default, Copy, Clone, Serialize)]
pub struct Coverage {
    pub sky: f64,
    pub foliage: f64,
    pub rear: f64,
    pub wood: f64,
}

impl Coverage {
    pub fn channels(self) -> [f64; 4] {
        [self.sky, self.foliage, self.rear, self.wood]
    }
}

#[derive(Debug, Default, Copy, Clone)]
pub struct Pixel {
    pub coverage: Coverage,
    pub mean_hit_depth: Option<f64>,
}

#[derive(Default)]
pub struct Accumulator {
    sky: f64,
    foliage: f64,
    rear: f64,
    wood: f64,
    depth: f64,
    surfaces: f64,
}

impl Accumulator {
    pub fn add(&mut self, sample: Sample) {
        match sample {
            Sample::Sky => self.sky += 1.0,
            Sample::Weighted(pixel) => {
                let c = pixel.coverage;
                self.sky += c.sky;
                self.foliage += c.foliage;
                self.rear += c.rear;
                self.wood += c.wood;
                if let Some(d) = pixel.mean_hit_depth {
                    let weight = c.foliage + c.rear + c.wood;
                    self.depth += d * weight;
                    self.surfaces += weight;
                }
            }
            Sample::Surface { layer, depth } => {
                match layer {
                    Layer::Foliage => self.foliage += 1.0,
                    Layer::Rear => self.rear += 1.,
                    Layer::Wood => self.wood += 1.,
                }
                self.surfaces += 1.;
                self.depth += depth;
            }
            Sample::Slab { transmittance } => {
                self.sky += transmittance;
                self.foliage += 1.0 - transmittance;
            }
        }
    }

    pub fn finish(&self, count: u64) -> Pixel {
        let n = count as f64;
        Pixel {
            coverage: Coverage {
                sky: self.sky / n,
                foliage: self.foliage / n,
                rear: self.rear / n,
                wood: self.wood / n,
            },
            mean_hit_depth: (self.surfaces > 0.).then(|| self.depth / self.surfaces),
        }
    }
}

pub struct Frame {
    pub grid: Grid,
    pub pixels: Vec<Pixel>,
}

impl Frame {
    pub fn mean(&self) -> Coverage {
        let mut c = Coverage::default();
        for p in &self.pixels {
            c.sky += p.coverage.sky;
            c.foliage += p.coverage.foliage;
            c.rear += p.coverage.rear;
            c.wood += p.coverage.wood;
        }
        let n = self.pixels.len() as f64;
        Coverage {
            sky: c.sky / n,
            foliage: c.foliage / n,
            rear: c.rear / n,
            wood: c.wood / n,
        }
    }
}

pub fn render(grid: Grid, camera: Camera, trace: impl Fn(Ray) -> Sample + Sync) -> Frame {
    render_indexed(grid, camera, |ray, _| (trace(ray), 0)).0
}

/// Sample indices are invariant under work scheduling. The second return
/// value counts actual voxel intervals visited, including empty space.
pub fn render_indexed(
    grid: Grid,
    camera: Camera,
    trace: impl Fn(Ray, u64) -> (Sample, u32) + Sync,
) -> (Frame, u64) {
    let Grid {
        width,
        height,
        samples_per_axis: n,
    } = grid;
    assert!(width > 0 && height > 0 && n > 0);
    let mut pixels = vec![Pixel::default(); width as usize * height as usize];
    let steps = pixels
        .par_chunks_mut(width as usize)
        .enumerate()
        .map(|(y, row)| {
            let mut visits = 0_u64;
            let mut index = y as u64 * u64::from(width) * u64::from(n).pow(2);
            for (x, pixel) in row.iter_mut().enumerate() {
                let mut sum = Accumulator::default();
                for j in 0..n {
                    let v = (y as f64 + (j as f64 + 0.5) / n as f64) / height as f64;
                    for i in 0..n {
                        let u = (x as f64 + (i as f64 + 0.5) / n as f64) / width as f64;
                        let (s, count) = trace(camera.ray(u, v), index);
                        sum.add(s);
                        visits += u64::from(count);
                        index += 1;
                    }
                }
                *pixel = sum.finish(u64::from(n).pow(2));
            }
            visits
        })
        .sum();
    (Frame { grid, pixels }, steps)
}

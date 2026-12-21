//! Fixed occupancy. A block is 64 bits plus a 32-bit index, with separate
//! arrays to avoid tail padding. Only occupied cells have material records.
use super::{
    bake::Observations,
    field::{probability, rear_fraction},
    grid::{Lattice, random},
};
use crate::{
    film::{Layer, Sample},
    ray::Ray,
};
use anyhow::{Result, ensure};
use glam::UVec3;

pub type Mask = Packed<u32>;

pub struct Packed<T> {
    grid: Lattice,
    masks: Box<[u64]>,
    starts: Box<[u32]>,
    payload: Box<[T]>,
}

fn address(dims: UVec3, p: UVec3) -> (usize, u64) {
    let blocks = dims / 4;
    let q = p / 4;
    let index = q.x + blocks.x * (q.y + blocks.y * q.z);
    let bit = p.x % 4 + 4 * (p.y % 4 + 4 * (p.z % 4));
    (index as usize, 1_u64 << bit)
}

impl<T: Copy> Packed<T> {
    pub fn build(grid: Lattice, mut entry: impl FnMut(usize) -> Option<T>) -> Result<Self> {
        ensure!(grid.dims % 4 == UVec3::ZERO, "mask requires padded blocks");
        let mut masks = vec![0u64; grid.cell_count() / 64];
        let mut starts = Vec::with_capacity(masks.len());
        let mut payload = Vec::new();
        let blocks = grid.dims / 4;
        for (j, bits) in masks.iter_mut().enumerate() {
            starts.push(payload.len() as u32);
            let j = j as u32;
            let base = 4 * UVec3::new(
                j % blocks.x,
                (j / blocks.x) % blocks.y,
                j / (blocks.x * blocks.y),
            );
            for bit in 0..64 {
                let p = base + UVec3::new(bit % 4, bit / 4 % 4, bit / 16);
                let i = grid.index(p);
                if let Some(value) = entry(i) {
                    *bits |= 1_u64 << bit;
                    payload.push(value);
                }
            }
        }
        Ok(Self {
            grid,
            masks: masks.into_boxed_slice(),
            starts: starts.into_boxed_slice(),
            payload: payload.into_boxed_slice(),
        })
    }

    /// Upload order for the probe shader. Each block header occupies three
    /// 32-bit words. Payload indices count records, not individual words.
    pub fn words<const N: usize>(&self, encode: impl Fn(T) -> [u32; N]) -> Vec<u32> {
        let mut words = Vec::with_capacity(self.masks.len() * 3 + self.payload.len() * N);
        for (&bits, &base) in self.masks.iter().zip(&self.starts) {
            words.extend([bits as u32, (bits >> 32) as u32, base]);
        }
        for &record in &self.payload {
            words.extend(encode(record));
        }
        words
    }

    pub fn bytes(&self) -> usize {
        size_of_val(&*self.masks) + size_of_val(&*self.starts) + size_of_val(&*self.payload)
    }

    pub fn occupied(&self) -> usize {
        self.payload.len()
    }

    pub fn get(&self, p: UVec3) -> Option<T> {
        let (j, bit) = address(self.grid.dims, p);
        let bits = self.masks[j];
        if bits & bit == 0 {
            return None;
        }
        let index = self.starts[j] + (bits & (bit - 1)).count_ones();
        Some(self.payload[index as usize])
    }
}

impl Mask {
    pub fn new(obs: &Observations, seed: Option<u32>) -> Result<Self> {
        Self::build(obs.spec.grid, |i| {
            let cell = obs.cells[i];
            let prob = probability(cell, obs.spec);
            if prob == 0. {
                return None;
            }
            let key = (u64::from(seed.unwrap_or(0)) << 32) | i as u64;
            let accepted = match seed {
                None => prob >= 0.5,
                Some(_) => random(key) < prob,
            };
            if accepted {
                let rear = random(key ^ 0x632be59bd9b4e019) < f64::from(rear_fraction(cell));
                Some(u32::from(rear))
            } else {
                None
            }
        })
    }

    pub fn material(&self, p: UVec3) -> Option<Layer> {
        Some(if self.get(p)? == 0 {
            Layer::Foliage
        } else {
            Layer::Rear
        })
    }

    pub fn trace(&self, ray: Ray) -> (Sample, u32) {
        let mut sample = Sample::Sky;
        let mut steps = 0;
        self.grid.walk(ray, |i, entry, _| {
            steps += 1;
            if let Some(layer) = self.material(self.grid.coords(i)) {
                sample = Sample::Surface {
                    layer,
                    depth: entry,
                };
                return false;
            }
            true
        });
        (sample, steps)
    }
}

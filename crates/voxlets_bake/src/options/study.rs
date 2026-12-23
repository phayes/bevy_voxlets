//! Offline experiment only. Compare two-scale and deeper cuts with the
//! same mip payloads, ray segments, source materials and random thresholds.
use super::*;
use glam::{DVec3, UVec3};
use rayon::prelude::*;
use std::fmt::Write;

const N: usize = 80;
const TOLERANCE: f32 = 0.05;

struct Sample {
    start: DVec3,
    d: Vec3,
    length: f64,
    budget: f64,
    truth: [f64; 2],
}

// Six directions held out from the calibration fit. A ray passes through
// each jittered point on a central slice of the original grid.
fn samples(source: &Prepared, grid: Grid) -> Vec<Sample> {
    let directions = [
        [1., -0.34, 0.47],
        [0.5, 1., -0.25],
        [0.11, 0.37, 1.],
        [-1., 0.16, -0.04],
        [0.15, -1., -0.39],
        [0.97, -0.65, -1.],
    ];
    (0..6 * N * N)
        .into_par_iter()
        .map(|id| {
            let k = id / (N * N);
            let d = Vec3::from_array(directions[k]).normalize();
            let mut pos = Vec3::splat(0.5);
            let random = |salt: usize| {
                let x = (id as u32)
                    .wrapping_add(salt as u32)
                    .wrapping_mul(0x9e3779b9);
                let v = (x ^ (x >> 16)).wrapping_mul(0x21f0aaad);
                ((v >> 9) as f32 + 0.5) / 8_388_608.
            };
            pos[(k + 1) % 3] = ((id % N) as f32 + random(123)) / N as f32;
            pos[(k + 2) % 3] = ((id / N % N) as f32 + random(567)) / N as f32;
            let size = grid.dims.as_vec3();
            pos *= size;
            let (a, b) = (-pos / d, (size - pos) / d);
            let t0 = a.min(b).max_element();
            let len = a.max(b).min_element() - t0;
            let start = pos + d * t0;
            let origin = grid.lower + start * grid.edge;
            let hit = source
                .first_hit(origin, d, len * grid.edge)
                .unwrap_or(f32::INFINITY);
            Sample {
                start: start.as_dvec3(),
                d,
                length: len.into(),
                budget: -f64::from(random(891)).ln(),
                truth: [0.5, 1.].map(|t| f64::from(hit >= t * len * grid.edge)),
            }
        })
        .collect()
}

fn occupied(level: &Level, id: usize) -> bool {
    level.words()[3 * id] | level.words()[3 * id + 1] != 0
}

struct Cut {
    // One entry per base block. Assignment consumes no additional voxel records.
    owner: Vec<u8>,
    blocks: [usize; 4],
    rejected: usize,
}

impl Cut {
    // Visit the coarsest blocks first. Descend only where the parent
    // failed its test. A block aligns with an integral range of children.
    fn new(
        levels: &[Level],
        scores: &[&[f32]],
        direct: &[&[f32]],
        pixels: f32,
        floor: usize,
    ) -> Self {
        let base = levels[0].grid();
        let mut owner = vec![u8::MAX; (base.cells() / 64) as usize];
        let mut blocks = [0; 4];
        let mut rejected = 0;
        for k in (floor..=scores.len()).rev() {
            let step = 1u32 << k;
            let l = &levels[k];
            let px = pixels * step as f32;
            if k > floor && px > 3. {
                continue;
            }
            for id in 0..l.grid().cells() / 64 {
                let lo = l.grid().coords(id * 64) * step;
                let i = id as usize;
                if owner[base.index(lo) as usize / 64] != u8::MAX {
                    continue;
                }
                if k > floor && scores[k - 1][i] * px > TOLERANCE {
                    continue;
                }
                if occupied(l, i) {
                    blocks[k] += 1;
                    rejected += usize::from(k > floor && direct[k - 1][i] * px > TOLERANCE);
                }
                for j in 0..step.pow(3) {
                    let c = lo + 4 * UVec3::new(j % step, j / step % step, j / (step * step));
                    if c.cmplt(base.dims).all() {
                        let cell = &mut owner[base.index(c) as usize / 64];
                        assert_eq!(*cell, u8::MAX);
                        *cell = k as u8;
                    }
                }
            }
        }
        assert!(!owner.contains(&u8::MAX));
        Self {
            owner,
            blocks,
            rejected,
        }
    }

    // Trace in base-cell units. Jump across empty blocks, keep a single
    // optical depth, and count work only up to the sampled first event.
    // Continue integrating for the noise-free visibility comparison.
    fn trace(&self, levels: &[Level], r: &Sample) -> ([f64; 2], usize) {
        let base = levels[0].grid();
        let d = r.d.as_dvec3();
        let forward = DVec3::select(d.cmpgt(DVec3::ZERO), DVec3::ONE, DVec3::ZERO);
        let (mut t, mut tau, mut mid, mut steps) = (0f64, 0f64, 0f64, 0usize);
        let bounds = base.dims - UVec3::ONE;
        while t < r.length {
            let c = (r.start + d * (t + 1e-7)).floor().as_uvec3().min(bounds);
            let k = self.owner[base.index(c) as usize / 64] as usize;
            let l = &levels[k];
            let cell = c >> k as u32;
            let empty = !occupied(l, l.grid().index(cell) as usize / 64);
            let stride: u32 = (if empty { 4 } else { 1 }) << k;
            let face = ((c / stride).as_dvec3() + forward) * stride as f64;
            let next = ((face - r.start) / d).min_element().min(r.length);
            if next <= t {
                break;
            }
            steps += usize::from(tau < r.budget);
            if !empty {
                let rate = f64::from(l.rate(cell, r.d)) * f64::from(base.edge);
                tau += rate * (next - t);
                mid += rate * (next.min(r.length * 0.5) - t).max(0.);
            }
            t = next;
        }
        ([(-mid).exp(), (-tau).exp()], steps)
    }
}

impl BakePlan {
    /// Independent reconstruction costs for every parent block, relative
    /// to the finest field and original geometry. No new voxel payloads.
    pub fn direct_cut_scores(&self, asset: &Voxels) -> Result<Vec<Vec<f32>>> {
        ensure!(
            asset.source_hash() == self.prepared.source_key(&self.edges, self.settings),
            "source or recipe mismatch"
        );
        let levels = asset.levels();
        ensure!((3..=4).contains(&levels.len()), "supply three or four mips");
        // Build missing trees once so workers can share them while comparing levels.
        self.prepared.trees();
        let mut scores = vec![asset.cluster(0).unwrap().1.to_vec()];
        for (k, level) in levels.iter().enumerate().skip(2) {
            let costs: Vec<_> = (0..level.grid().cells() / 64)
                .into_par_iter()
                .map(|i| {
                    if k == 2 {
                        calibration::score::<4>(&self.prepared, &levels[0], level, i)
                    } else {
                        calibration::score::<8>(&self.prepared, &levels[0], level, i)
                    }
                })
                .collect();
            scores.push(costs);
        }
        Ok(scores)
    }

    /// Offline work and visibility comparison against held-out geometry.
    /// Requires the same bake recipe and input as the supplied asset.
    pub fn study_cuts(&self, asset: &Voxels) -> Result<String> {
        let scores = self.direct_cut_scores(asset)?;
        let levels = asset.levels();
        let adj: Vec<_> = (0..levels.len() - 1)
            .map(|k| asset.cluster(k).unwrap().1)
            .collect();
        let direct: Vec<_> = scores.iter().map(Vec::as_slice).collect();
        let rays = samples(&self.prepared, levels[0].grid());
        let fine = Cut::new(levels, &[], &direct, 1., 0);
        let reference: Vec<_> = rays.par_iter().map(|r| fine.trace(levels, r)).collect();
        let mut csv = String::from(
            "pixels,policy,rays,steps,active0,active1,active2,active3,disallowed_by_direct,field_bytes,owner_bytes,mae_from_fine,brier_vs_source\n",
        );
        for px in [0.25, 0.5, 0.75, 1., 1.25, 1.5] {
            // Match a cold 1.5 px whole-level choice at constant projected
            // scale, then test the opportunity left after that choice.
            let selected = (0..levels.len())
                .rfind(|&k| px * (1u32 << k) as f32 <= 1.5)
                .unwrap();
            for (label, policy, floor) in [
                ("fine", &adj[..0], 0),
                ("whole", &adj[..selected], selected),
                ("whole_two", &adj[..(selected + 1).min(adj.len())], selected),
                ("two", &adj[..1], 0),
                ("adjacent", &adj[..], 0),
                ("direct", &direct[..], 0),
            ] {
                let cut = Cut::new(levels, policy, &direct, px, floor);
                let results: Vec<_> = rays.par_iter().map(|r| cut.trace(levels, r)).collect();
                let mut steps = 0;
                let mut drift = 0.;
                let mut brier = 0.;
                for (i, (tr, n)) in results.iter().enumerate() {
                    steps += n;
                    for (m, v) in tr.iter().enumerate() {
                        drift += (v - reference[i].0[m]).abs();
                        brier += (v - rays[i].truth[m]).powi(2);
                    }
                }
                let n = rays.len();
                let [a, b, c, d] = cut.blocks;
                let bytes: usize = levels
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| cut.owner.contains(&(*k as u8)))
                    .map(|(_, l)| l.byte_len())
                    .sum();
                writeln!(
                    csv,
                    "{px},{label},{n},{steps},{a},{b},{c},{d},{},{bytes},{},{:.8},{:.8}",
                    cut.rejected,
                    cut.owner.len(),
                    drift / (2 * n) as f64,
                    brier / (2 * n) as f64
                )?;
            }
        }
        Ok(csv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_levels_cover_partial_blocks_once_and_preserve_optical_depth() {
        let mut grid = Grid {
            lower: Vec3::ZERO,
            edge: 0.125,
            dims: UVec3::new(36, 4, 4),
        };
        let mut levels = Vec::new();
        for _ in 0..3 {
            let payload = [0, 0x3c00, 0x3c000000, 0x3c000000, 0.5f32.to_bits(), 0];
            levels.push(
                Level::pack(grid, Fit::Scalar, (0..grid.cells()).map(|i| (i, payload))).unwrap(),
            );
            grid = voxlets_core::cluster_grid(grid);
        }
        let never = f32::MAX;
        let scores: &[&[f32]] = &[&[0., 0., 0., never, never], &[0., never, never]];
        let cut = Cut::new(&levels, scores, scores, 0.5, 0);
        assert_eq!(cut.owner, [2, 2, 2, 2, 1, 1, 0, 0, 0]);
        let ray = Sample {
            start: DVec3::new(36., 2., 2.),
            d: Vec3::new(-1., 0.02, 0.02).normalize(),
            length: 36.,
            budget: 100.,
            truth: [0.; 2],
        };
        let (tr, n) = cut.trace(&levels, &ray);
        assert_eq!(n, 20);
        assert!((tr[1] - (-2.25f64).exp()).abs() < 1e-8);
        assert!((tr[0] - (-1.125f64).exp()).abs() < 1e-8);
        let capped = Cut::new(&levels, scores, scores, 1., 0);
        assert!(!capped.owner.contains(&2));
    }
}

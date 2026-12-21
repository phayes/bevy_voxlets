//! Fit coarse candidates on aligned grids. Score each cluster with independent
//! oblique rays through the original surfaces, including material alpha tests.
use super::*;
use glam::UVec3;
use rayon::prelude::*;
use voxlets_core::cluster_grid;

impl BakePlan {
    /// Experimental local LOD companion. The original level is always available.
    pub fn clusters(&self, base: &Voxels) -> Result<ClusterData> {
        self.calibrate(base, |g| self.cpu_level(g))
    }

    /// Use WESL for the aligned rebakes. The independent reference rays run
    /// on the CPU just as in the CPU-only path.
    #[cfg(feature = "gpu")]
    pub fn clusters_gpu(&self, base: &Voxels, gpu: &GpuBaker) -> Result<ClusterData> {
        self.calibrate(base, |g| gpu.level(&self.prepared, g, self.settings))
    }

    fn calibrate(
        &self,
        base: &Voxels,
        mut bake: impl FnMut(Grid) -> Result<Level>,
    ) -> Result<ClusterData> {
        ensure!(
            self.prepared.source_key(&self.edges, self.settings) == base.source_hash(),
            "cluster source differs from bake"
        );
        let mut levels = vec![];
        let mut errors = vec![];
        for fine in base.levels() {
            let grid = cluster_grid(fine.grid());
            self.validate(grid)?;
            let coarse = bake(grid)?;
            let costs = (0..grid.cells() / 64)
                .into_par_iter()
                .map(|i| score(&self.prepared, fine, &coarse, i))
                .collect();
            levels.push(coarse);
            errors.push(costs);
        }
        Ok(ClusterData::new(base, levels, errors)?)
    }
}

// Integrate optical depth to the middle and end of one ray. A cluster
// spans at most eight cells along each axis, so enumerate its exact cuts.
fn transmittance(l: &Level, o: Vec3, d: Vec3, len: f32) -> [f32; 2] {
    let g = l.grid();
    let start = (o - g.lower) / g.edge;
    let delta = d * (len / g.edge);
    let mut ts = [0.; 28];
    ts[1] = 0.5;
    ts[2] = 1.;
    let mut n = 3;
    for k in 0..3 {
        let a = start[k];
        let b = a + delta[k];
        let plane = a.min(b).floor() as i32 + 1;
        for j in plane..plane + 8 {
            let t = (j as f32 - a) / delta[k];
            if t > 0. && t < 1. {
                ts[n] = t;
                n += 1;
            }
        }
    }
    ts[..n].sort_unstable_by(f32::total_cmp);
    let mut tau = 0.;
    let mut mid = 0.;
    for pair in ts[..n].windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let p = start + delta * (0.5 * (a + b));
        let c = p
            .floor()
            .as_ivec3()
            .clamp(glam::IVec3::ZERO, g.dims.as_ivec3() - 1);
        tau += l.rate(c.as_uvec3(), d) * len * (b - a);
        if b <= 0.5 {
            mid = tau;
        }
    }
    [(-mid).exp(), (-tau).exp()]
}

fn score(source: &Prepared, fine: &Level, coarse: &Level, i: u32) -> f32 {
    let g = fine.grid();
    let lo = coarse.grid().coords(i * 64) * 2;
    let has_fine = (0..8).any(|k| {
        let c = lo + 4 * UVec3::new(k & 1, (k >> 1) & 1, k >> 2);
        if c.cmpge(g.dims).any() {
            return false;
        }
        let a = (g.index(c) / 64 * 3) as usize;
        (fine.words()[a] | fine.words()[a + 1]) != 0
    });
    let a = (3 * i) as usize;
    let has_coarse = coarse.words()[a] | coarse.words()[a + 1] != 0;
    // Never erase the last occupied cell in a cluster or grow a new cluster.
    if has_fine != has_coarse {
        return f32::MAX;
    }
    if !has_fine {
        return 0.;
    }
    let lower = g.lower + lo.as_vec3() * g.edge;
    let size = (g.dims - lo).min(UVec3::splat(8)).as_vec3() * g.edge;
    let mut worst = 0f32;
    let mut total = 0.;
    // Distinct from axial bake samples. Include slanted upward and downward
    // views for masked cards. The viewer replays remain held out.
    for (k, dir) in [
        [1., 0.23, -0.15],
        [-0.18, 1., 0.37],
        [-0.31, 0.19, 1.],
        [-1., -0.74, 0.41],
        [0.54, -1., -0.68],
        [0.71, 0.55, -1.],
    ]
    .into_iter()
    .enumerate()
    {
        let d = Vec3::from_array(dir).normalize();
        let mut change = 0.;
        let mut penalty = 0.;
        for j in 0..64 {
            let mut uv = Vec3::splat(0.5);
            uv[(k + 1) % 3] = ((j % 8) as f32 + 0.37) / 8.;
            uv[(k + 2) % 3] = ((j / 8) as f32 + 0.61) / 8.;
            let p = uv * size;
            let (a, b) = (-p / d, (size - p) / d);
            let t0 = a.min(b).max_element();
            let length = a.max(b).min_element() - t0;
            let origin = lower + (p + d * t0);
            let hit = source.first_hit(origin, d, length).unwrap_or(f32::INFINITY);
            let f = transmittance(fine, origin, d, length);
            let c = transmittance(coarse, origin, d, length);
            for m in 0..2 {
                let truth = f32::from(hit >= length * (0.5 + 0.5 * m as f32));
                change += (c[m] - f[m]).abs();
                penalty += (c[m] - truth).powi(2) - (f[m] - truth).powi(2);
            }
        }
        // Excess Brier loss measures lost prediction quality. Penalise large
        // spatial rearrangements even when the two predictors tie.
        let loss = (penalty.max(0.) + 0.25 * change) / 128.;
        worst = worst.max(loss);
        total += loss;
    }
    0.5 * (worst + total / 6.)
}

#[test]
fn integrated_cdf_splits_oblique_chords() {
    let g = Grid {
        lower: Vec3::splat(-3.),
        edge: 0.25,
        dims: UVec3::splat(8),
    };
    let r = [0, 0x3c00, 0x3c000000, 0x3c000000, 0.5f32.to_bits(), 0];
    let l = Level::pack(g, Fit::Scalar, (0..g.cells()).map(|i| (i, r))).unwrap();
    let dir = Vec3::ONE.normalize();
    for (o, d) in [(g.lower, dir), (g.upper(), -dir)] {
        let len = 2. * 3f32.sqrt();
        let [a, b] = transmittance(&l, o, d, len);
        assert!((a - (-0.25 * len).exp()).abs() < 1e-5 && (b - (-0.5 * len).exp()).abs() < 1e-5);
    }
}

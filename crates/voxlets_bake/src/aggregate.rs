//! Research-only, one generation of static field aggregation. Every ray is
//! integrated through the selected child levels, never through a mesh or a
//! previous parent mip. Distances below are in the common parent frame.
pub mod proxy;

use anyhow::{Result, ensure};
use glam::{IVec3, Mat3};
pub use glam::{Mat4, UVec3, Vec3};
use half::f16;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use voxlets_core::{Fit, Grid, Level, Voxels};

#[derive(Clone, Copy)]
pub struct Child<'a> {
    pub level: &'a Level,
    pub transform: Mat4,
}

struct Placed<'a> {
    level: &'a Level,
    inv: Mat4,
    normal: Mat3,
    lo: Vec3,
    hi: Vec3,
}
impl<'a> Placed<'a> {
    fn new(child: Child<'a>) -> Result<Self> {
        let m = child.transform;
        ensure!(
            m.is_finite() && m.row(3) == glam::Vec4::W && m.determinant().abs() > 0.,
            "expected an invertible affine placement"
        );
        let inv = m.inverse();
        ensure!(inv.is_finite(), "invalid inverse");
        let grid = child.level.grid();
        let a = Mat3::from_mat4(m);
        let extent = a.abs() * (grid.upper() - grid.lower) * 0.5;
        let center = m.transform_point3(grid.lower + (grid.upper() - grid.lower) * 0.5);
        let (lo, hi) = (center - extent, center + extent);
        ensure!(
            lo.is_finite() && hi.is_finite() && lo.cmplt(hi).all(),
            "invalid transformed bounds"
        );
        Ok(Self {
            level: child.level,
            inv,
            normal: Mat3::from_mat4(inv).transpose(),
            lo,
            hi,
        })
    }

    // Slab clip and walk with an unnormalized local direction. The ray
    // parameter stays in world units even under nonuniform scaling.
    fn spans(&self, o: Vec3, d: Vec3, end: f32, spans: &mut Vec<Span>) {
        let grid = self.level.grid();
        let local = self.inv.transform_vector3(d);
        let speed = local.length();
        let p = (self.inv.transform_point3(o) - grid.lower) / grid.edge;
        let v = local / grid.edge;
        let dims = grid.dims.as_vec3();
        let (mut t, mut stop) = (0f32, end);
        for i in 0..3 {
            if v[i] == 0. {
                if p[i] < 0. || p[i] >= dims[i] {
                    return;
                }
            } else {
                let a = -p[i] / v[i];
                let b = (dims[i] - p[i]) / v[i];
                t = t.max(a.min(b));
                stop = stop.min(a.max(b));
            }
        }
        if t >= stop {
            return;
        }
        let mut cell = (p + t * v)
            .floor()
            .as_ivec3()
            .clamp(IVec3::ZERO, grid.dims.as_ivec3() - IVec3::ONE);
        while t < stop && cell.as_uvec3().cmplt(grid.dims).all() {
            let mut next = stop;
            let mut axis = 0;
            for i in 0..3 {
                if v[i] == 0. {
                    continue;
                }
                let face = cell[i] + i32::from(v[i] > 0.);
                let exit = (face as f32 - p[i]) / v[i];
                if exit < next {
                    axis = i;
                    next = exit;
                }
            }
            if next > t
                && let Some(r) = self.level.record(cell.as_uvec3())
            {
                let k = if self.level.fit() == Fit::Scalar {
                    f32::from_bits(r[4]) * speed
                } else {
                    let [x, y] = pair(r[4]);
                    (local * Vec3::new(x, y, pair(r[5])[0])).length()
                };
                if k > 0. {
                    let [a, b] = pair(r[1]);
                    let [c, e] = pair(r[2]);
                    let [f, g] = pair(r[3]);
                    let l = self.normal
                        * Mat3::from_cols(
                            Vec3::new(a, b, c),
                            Vec3::new(0., e, f),
                            Vec3::new(0., 0., g),
                        );
                    let m = l * l.transpose();
                    let rgb = r[0].to_le_bytes();
                    spans.push(Span {
                        start: t,
                        end: next,
                        k,
                        rgb: Vec3::new(rgb[0] as f32, rgb[1] as f32, rgb[2] as f32) / 255.,
                        moment: m * (1. / (m.x_axis.x + m.y_axis.y + m.z_axis.z)),
                    });
                }
            }
            cell[axis] += if v[axis] > 0. { 1 } else { -1 };
            t = t.max(next);
        }
    }
}
fn pair(w: u32) -> [f32; 2] {
    [w as u16, (w >> 16) as u16].map(|v| f16::from_bits(v).to_f32())
}
fn pack(x: f32, y: f32) -> u32 {
    u32::from(f16::from_f32(x).to_bits()) | (u32::from(f16::from_f32(y).to_bits()) << 16)
}
struct Span {
    start: f32,
    end: f32,
    k: f32,
    rgb: Vec3,
    moment: Mat3,
}
#[derive(Clone, Copy)]
pub struct Observation {
    pub opacity: f32,
    /// Premultiplied by the probability of a hit.
    pub color: Vec3,
    pub depth: f32,
    moment: Mat3,
}
impl Default for Observation {
    fn default() -> Self {
        Self {
            opacity: 0.,
            color: Vec3::ZERO,
            depth: 0.,
            moment: Mat3::ZERO,
        }
    }
}
#[derive(Default)]
struct Scratch {
    spans: Vec<Span>,
    ends: Vec<f32>,
}
impl Scratch {
    // Partition at every entry and exit, including simultaneous and nested
    // intervals. Independent exponential clocks compete in proportion to k.
    fn trace(&mut self, children: &[&Placed<'_>], o: Vec3, d: Vec3, end: f32) -> Observation {
        self.trace_segments(children, o, d, end, |_, _, _, _| {})
    }

    // The mesh reference needs the distribution along each ray, including
    // the gaps. Keep the integration and weighting identical to the 3D bake.
    fn trace_segments(
        &mut self,
        children: &[&Placed<'_>],
        o: Vec3,
        d: Vec3,
        end: f32,
        mut segment: impl FnMut(f32, f32, f32, f32),
    ) -> Observation {
        self.spans.clear();
        for child in children {
            child.spans(o, d, end, &mut self.spans);
        }
        let mut obs = Observation::default();
        if self.spans.is_empty() {
            return obs;
        }
        self.ends.clear();
        self.spans
            .sort_unstable_by(|a, b| a.start.total_cmp(&b.start));
        self.ends
            .extend(self.spans.iter().flat_map(|s| [s.start, s.end]));
        self.ends.sort_unstable_by(f32::total_cmp);
        self.ends.dedup();
        let mut first = 0;
        for w in self.ends.windows(2) {
            while first < self.spans.len() && self.spans[first].end <= w[0] {
                first += 1;
            }
            let active = self.spans[first..]
                .iter()
                .take_while(|s| s.start < w[1])
                .filter(|s| s.end > w[0]);
            let total: f32 = active.clone().map(|s| s.k).sum();
            if total == 0. {
                continue;
            }
            let len = w[1] - w[0];
            let tau = total * len;
            segment(w[0], w[1], total, 1. - obs.opacity);
            let hit = (1. - obs.opacity) * -(-tau).exp_m1();
            // Conditional mean of a truncated exponential, stable near zero.
            let offset = if tau < 0.001 {
                len * (0.5 - tau / 12.)
            } else {
                1. / total - len / tau.exp_m1()
            };
            obs.depth += hit * (w[0] + offset);
            obs.opacity += hit;
            for s in active {
                let weight = hit * (s.k / total);
                obs.color += s.rgb * weight;
                obs.moment += s.moment * weight;
            }
            if obs.opacity >= 1. {
                break;
            }
        }
        obs
    }

    fn cell(
        &mut self,
        children: &[&Placed<'_>],
        lo: Vec3,
        h: f32,
        n: u32,
        fit: Fit,
    ) -> Option<[u32; 6]> {
        let mut color = Vec3::ZERO;
        let mut moment = Mat3::ZERO;
        let mut weights = [0f64; 3];
        for (i, weight) in weights.iter_mut().enumerate() {
            let axis = Vec3::AXES[i];
            for y in 0..n {
                for x in 0..n {
                    let p = lo
                        + (Vec3::AXES[(i + 1) % 3] * (x as f32 + 0.5)
                            + Vec3::AXES[(i + 2) % 3] * (y as f32 + 0.5))
                            * (h / n as f32);
                    for (o, d) in [(p, axis), (p + h * axis, -axis)] {
                        let obs = self.trace(children, o, d, h);
                        *weight += obs.opacity as f64;
                        color += obs.color;
                        moment += obs.moment;
                    }
                }
            }
        }
        let total = weights.iter().sum::<f64>();
        if total == 0. {
            return None;
        }
        let rgb = (color * (255. / total as f32))
            .round()
            .clamp(Vec3::ZERO, Vec3::splat(255.))
            .as_uvec3();
        // Child factors already carry regularization. Give the mixture the
        // same trace as the mesh baker, avoiding another smoothing pass.
        let m = moment * (1.015 / total as f32);
        let a = m.x_axis.x.max(1e-6).sqrt();
        let b = m.x_axis.y / a;
        let c = m.x_axis.z / a;
        let e = (m.y_axis.y - b * b).max(1e-6).sqrt();
        let f = (m.y_axis.z - b * c) / e;
        let g = (m.z_axis.z - c * c - f * f).max(1e-6).sqrt();
        let mut r = [
            rgb.x | rgb.y << 8 | rgb.z << 16,
            pack(a, b),
            pack(c, e),
            pack(f, g),
            0,
            0,
        ];
        let rate = |amount: f64| {
            let opacity = (amount / f64::from(2 * n * n)).min(1. - 1e-7);
            (-(-opacity).ln_1p() / f64::from(h)) as f32
        };
        match fit {
            Fit::Scalar => r[4] = rate(total / 3.).to_bits(),
            Fit::Directional => {
                let [x, y, z] = weights.map(rate);
                r[4] = pack(x, y);
                r[5] = pack(z, 0.);
            }
        }
        // Grazing transformed cells can contribute a tiny positive sliver
        // along one axis. A record whose rates all round to zero has the
        // same transfer as empty space and is invalid in a v3 field.
        (r[4] | r[5] != 0).then_some(r)
    }
}

pub struct Scene<'a> {
    children: Vec<Placed<'a>>,
}
impl<'a> Scene<'a> {
    pub fn new(children: &[Child<'a>]) -> Result<Self> {
        ensure!(!children.is_empty(), "missing children");
        Ok(Self {
            children: children
                .iter()
                .copied()
                .map(Placed::new)
                .collect::<Result<_>>()?,
        })
    }
    /// Expected first-hit statistics for an independent quality check.
    pub fn observe(&self, o: Vec3, direction: Vec3, length: f32) -> Observation {
        let all = self.children.iter().collect::<Vec<_>>();
        Scratch::default().trace(&all, o, direction.normalize(), length)
    }
    /// n by n strata per face. The grid explicitly clips the source scene.
    pub fn bake(&self, grid: Grid, fit: Fit, n: u32) -> Result<Level> {
        grid.validate()?;
        ensure!((1..=32).contains(&n), "invalid sampling rate");
        let cells = (0..grid.cells() / 64)
            .into_par_iter()
            .map_init(Scratch::default, |scratch, b| {
                let lo = grid.lower + grid.coords(64 * b).as_vec3() * grid.edge;
                let hi = lo + Vec3::splat(4. * grid.edge);
                let active = self
                    .children
                    .iter()
                    .filter(|s| s.lo.cmplt(hi).all() && s.hi.cmpgt(lo).all())
                    .collect::<Vec<_>>();
                let mut cells = Vec::new();
                if !active.is_empty() {
                    for i in b * 64..(b + 1) * 64 {
                        let p = grid.lower + grid.coords(i).as_vec3() * grid.edge;
                        if let Some(r) = scratch.cell(&active, p, grid.edge, n, fit) {
                            cells.push((i, r));
                        }
                    }
                }
                cells
            })
            .collect::<Vec<_>>();
        Ok(Level::pack(grid, fit, cells.into_iter().flatten())?)
    }
}

/// Content address the actual reconstructed field, independent of the
/// source mesh IDs. One ordinary v3 level, no fabricated cut errors.
pub fn asset(level: Level) -> Result<Voxels> {
    let mut hash = Sha256::new();
    hash.update(b"voxlets-aggregate-v1");
    let g = level.grid();
    for x in g
        .lower
        .to_array()
        .map(f32::to_bits)
        .into_iter()
        .chain([g.edge.to_bits(), level.fit() as u32])
        .chain(g.dims.to_array())
        .chain(level.words().iter().copied())
    {
        hash.update(x.to_le_bytes());
    }
    Ok(Voxels::exact(hash.finalize().into(), vec![level])?)
}

#[cfg(test)]
mod tests {
    use super::*;
    const GRID: Grid = Grid {
        lower: Vec3::ZERO,
        dims: UVec3::splat(4),
        edge: 1.,
    };
    fn scalar(rgb: u32, k: f32) -> Level {
        Level::pack(
            GRID,
            Fit::Scalar,
            [(0, [rgb, 0x3c00, 0x3c000000, 0x3c000000, k.to_bits(), 0])],
        )
        .unwrap()
    }
    fn at(level: &Level, p: Vec3) -> Child<'_> {
        Child {
            level,
            transform: Mat4::from_translation(p),
        }
    }
    #[test]
    fn overlapping_and_stacked_contributors() -> Result<()> {
        let r = scalar(255, std::f32::consts::LN_2);
        let b = scalar(255 << 16, std::f32::consts::LN_2);
        let scene = Scene::new(&[at(&r, Vec3::ZERO), at(&b, Vec3::ZERO)])?;
        let obs = scene.observe(Vec3::new(0.5, 0.5, 0.), Vec3::Z, 2.);
        assert!((obs.opacity - 0.75).abs() < 1e-6);
        assert!(obs.color.abs_diff_eq(Vec3::new(0.375, 0., 0.375), 1e-5));
        let parent = scene.bake(GRID, Fit::Scalar, 2)?;
        assert_eq!(parent.occupied(), 1);
        assert!(((-parent.rate(UVec3::ZERO, Vec3::X)).exp() - 0.25).abs() < 1e-6);
        let asset = asset(parent)?;
        let mut bytes = Vec::new();
        asset.write(&mut bytes)?;
        assert_eq!(Voxels::decode(&bytes)?, asset);
        let scene = Scene::new(&[at(&b, Vec3::Z), at(&r, Vec3::ZERO)])?;
        let obs = scene.observe(Vec3::new(0.5, 0.5, 0.), Vec3::Z, 2.);
        assert!(obs.color.abs_diff_eq(Vec3::new(0.5, 0., 0.25), 1e-5));
        let obs = scene.observe(Vec3::new(0.5, 0.5, 2.), -Vec3::Z, 2.);
        assert!(obs.color.abs_diff_eq(Vec3::new(0.25, 0., 0.5), 1e-5));
        Ok(())
    }
    #[test]
    fn preserve_gaps_before_averaging() -> Result<()> {
        let record = [255, 0x3c00, 0x3c000000, 0x3c000000, 30f32.to_bits(), 0];
        let mask = Level::pack(GRID, Fit::Scalar, [(0, record), (4, record)])?;
        for (x, expected) in [(0., 0.5), (1., 1.)] {
            let scene = Scene::new(&[at(&mask, Vec3::ZERO), at(&mask, Vec3::new(x, 0., 1.))])?;
            let grid = Grid { edge: 2., ..GRID };
            let parent = scene.bake(grid, Fit::Directional, 2)?;
            // Each mask spans half of X and all of Y.
            let coverage = 1. - (-2. * parent.rate(UVec3::ZERO, Vec3::Z)).exp();
            assert!((coverage - expected).abs() < 0.001);
        }
        Ok(())
    }
    #[test]
    fn tiny_rate_can_round_to_vacuum_only_in_directional_storage() -> Result<()> {
        let l = scalar(0xaaaaaa, 1e-9);
        let scene = Scene::new(&[at(&l, Vec3::ZERO)])?;
        assert_eq!(scene.bake(GRID, Fit::Directional, 1)?.occupied(), 0);
        assert_eq!(scene.bake(GRID, Fit::Scalar, 1)?.occupied(), 1);
        Ok(())
    }

    #[test]
    fn transform_rate_and_sggx_with_the_child() -> Result<()> {
        let card = Level::pack(
            GRID,
            Fit::Directional,
            [(
                0,
                [
                    255,
                    pack(1., 0.),
                    pack(0., 0.1),
                    pack(0., 0.1),
                    pack(1., 0.),
                    0,
                ],
            )],
        )?;
        let m = Mat4::from_cols(
            glam::Vec4::Y * 2.,
            -glam::Vec4::X,
            glam::Vec4::Z,
            glam::Vec4::X + glam::Vec4::W,
        );
        let scene = Scene::new(&[Child {
            level: &card,
            transform: m,
        }])?;
        let parent = scene.bake(GRID, Fit::Directional, 2)?;
        assert_eq!(parent.occupied(), 2);
        assert_eq!(parent.rate(UVec3::Y, Vec3::Y), 0.5);
        assert_eq!(parent.rate(UVec3::ZERO, Vec3::X), 0.);
        let r = parent.record(UVec3::ZERO).unwrap();
        assert!(pair(r[2])[1] > 0.9 && pair(r[1])[0] < 0.3);
        assert!(
            Scene::new(&[Child {
                level: &card,
                transform: Mat4::ZERO
            }])
            .is_err()
        );
        assert!(scene.bake(GRID, Fit::Scalar, 0).is_err());
        Ok(())
    }
}

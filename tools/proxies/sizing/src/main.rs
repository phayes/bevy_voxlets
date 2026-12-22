//! Estimate how many rays field bounds could skip on the Ridge.
//! Count each image sample once per placement along the full line,
//! ignoring where the line crosses the mesh.
use glam::*;
use std::collections::BTreeMap;
use voxlets_core::{Level, Voxels};

struct Seq(u32);
impl Seq {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / 16777216.
    }
}
fn trail(s: f32) -> f32 {
    2.25 * (s * 0.146).sin() + 0.7 * (s * 0.31 + 0.8).sin()
}
fn height(x: f32, s: f32) -> f32 {
    let hill = |c: f32, w: f32| (-((s - c) / w).powi(2)).exp();
    let bank = (x - trail(s)).abs();
    let ripple = (x * 0.43 + s * 0.13).sin() * (s * 0.31).cos();
    7.6 * hill(21., 15.) - 7.3 * hill(54., 18.)
        + 14. * hill(119., 33.)
        + (0.14 * x.abs()
            + 1.6 * (s * 0.15 + x * 0.18).cos()
            + 1.2 * ripple
            + 0.13 * (x * 1.28 + s * 0.85).sin() * (x * 0.63 - s * 1.7).cos())
            * (bank / 9.).min(1.)
        + (s - 118.).max(0.)
            * (0.38 + 0.08 * (x * 0.084).sin() + 0.09 * (x * 0.045 + s * 0.11).cos())
        - 0.16 * (-bank * bank * 0.67).exp()
}
struct P {
    x: f32,
    s: f32,
    scale: f32,
    pine: bool,
    yaw: f32,
}
impl P {
    fn model(&self) -> Mat4 {
        let spread = 1.21 + 0.19 * (self.yaw * 5.).cos();
        Mat4::from_scale_rotation_translation(
            Vec3::new(spread, 1., spread) * self.scale,
            Quat::from_rotation_y(self.yaw),
            Vec3::new(self.x, height(self.x, self.s) - 0.32, -self.s),
        )
    }
}
fn layout() -> Vec<P> {
    let mut t = vec![];
    let mut rng = Seq(231877);
    for (row, n) in [3, 5, 6, 6, 6, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17]
        .into_iter()
        .enumerate()
    {
        let depth = 5. + row as f32 * 8.4;
        for i in 0..n {
            let s = depth + 5.6 * (rng.next() - 0.5);
            let mut x = (i as f32 - 0.5 * (n - 1) as f32 + 0.74 * (rng.next() - 0.5)) * 7.35;
            if s < 40. && (x - trail(s)).abs() < 3.7 {
                x = trail(s) + if row % 2 == 0 { 4.1 } else { -4.1 };
            }
            let pine = s > 82. && rng.next() < 0.68;
            let scale = if pine {
                0.88 + 0.26 * rng.next()
            } else {
                0.69 + 0.36 * rng.next()
            };
            t.push(P {
                x,
                s,
                scale,
                pine,
                yaw: rng.next() * std::f32::consts::TAU,
            });
        }
    }
    let mut rng = Seq(70631);
    for row in 0..56 {
        for col in 0..80 {
            for _ in 0..4 {
                let x = -160. + 4. * (col as f32 + rng.next());
                let s = -8. + 4. * (row as f32 + rng.next());
                if (s < 45. && (x - trail(s)).abs() < 3.7) || (x - 14.6).hypot(s - 79.24) < 4. {
                    continue;
                }
                let d2 = |p: &P| (p.x - x).powi(2) + (p.s - s).powi(2);
                if t.iter().any(|p| d2(p) < 2.7 * 2.7) {
                    continue;
                }
                let grove = (0.083 * x + 0.047 * s).sin() * (0.12 * s - 0.034 * x).cos();
                let pine = s > 50.
                    && rng.next() < 0.38 + 0.34 * grove
                    && (x - 14.6).hypot(s - 79.24) > 10.
                    && !t.iter().any(|p| p.pine && d2(p) < 64.);
                let dist = (x - 18.).hypot(s + 13.);
                let growth = 0.48 + 0.52 * ((dist - 8.) / 28.).clamp(0., 1.);
                let scale = growth * (0.73 + 0.37 * rng.next() + 0.09 * grove);
                t.push(P {
                    x,
                    s,
                    scale,
                    pine,
                    yaw: rng.next() * std::f32::consts::TAU,
                });
                break;
            }
        }
    }
    t
}
fn slab(o: Vec3, d: Vec3, lo: Vec3, hi: Vec3) -> Option<(f32, f32)> {
    let (mut a, mut b) = (-1e20f32, 1e20f32);
    for k in 0..3 {
        if d[k].abs() < 1e-8 {
            if o[k] < lo[k] || o[k] >= hi[k] {
                return None;
            }
            continue;
        }
        let (x, y) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
        a = a.max(x.min(y));
        b = b.min(x.max(y));
    }
    (a < b).then_some((a, b))
}
fn kdop(o: Vec3, d: Vec3, dirs: &[Vec3], r: &[(f32, f32)]) -> bool {
    let (mut a, mut b) = (-1e20f32, 1e20f32);
    for (n, &(lo, hi)) in dirs.iter().zip(r) {
        let (p, v) = (o.dot(*n), d.dot(*n));
        if v.abs() < 1e-8 {
            if p < lo || p >= hi {
                return false;
            }
            continue;
        }
        let (x, y) = ((lo - p) / v, (hi - p) / v);
        a = a.max(x.min(y));
        b = b.min(x.max(y));
    }
    a < b
}
thread_local! { static TOUCH: std::cell::Cell<(bool,bool)> = const { std::cell::Cell::new((false,false)) }; }
struct Field {
    level: Level,
    lo: Vec3,
    hi: Vec3,
    dirs: Vec<Vec3>,
    ranges: Vec<(f32, f32)>,
    stacks: Vec<Vec<(Vec3, Vec3)>>,
    masks: Vec<u64>,
}
const STACKS: [u32; 4] = [2, 4, 8, 64];
fn field(level: Level) -> Field {
    let g = level.grid();
    let mut dirs = vec![Vec3::X, Vec3::Y, Vec3::Z];
    dirs.extend([vec3(1., 0., 1.), vec3(1., 0., -1.)]); // Five directions form an octagonal prism.
    dirs.extend([
        vec3(1., 1., 0.),
        vec3(1., -1., 0.),
        vec3(0., 1., 1.),
        vec3(0., 1., -1.),
    ]); // Nine directions can trim every edge.
    dirs.extend([
        vec3(1., 1., 1.),
        vec3(1., -1., 1.),
        vec3(1., 1., -1.),
        vec3(1., -1., -1.),
    ]); // Thirteen directions also trim corners.
    let mut ranges = vec![(1e20f32, -1e20f32); 13];
    let cells: Vec<_> = (0..g.cells())
        .map(|i| g.coords(i))
        .filter(|&c| level.record(c).is_some())
        .collect();
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for c in &cells {
        let a = c.as_vec3() * g.edge;
        lo = lo.min(a);
        hi = hi.max(a + g.edge);
        for (n, r) in dirs.iter().zip(&mut ranges) {
            let m = (a + 0.5 * g.edge).dot(*n);
            let h = 0.5 * g.edge * n.abs().element_sum();
            r.0 = r.0.min(m - h);
            r.1 = r.1.max(m + h);
        }
    }
    let (y0, y1) = (
        (lo.y / g.edge).round() as u32,
        (hi.y / g.edge).round() as u32,
    );
    let stacks = STACKS
        .iter()
        .map(|&n| {
            let n = n.min(y1 - y0);
            (0..n)
                .filter_map(|i| {
                    let (a, b) = (y0 + (y1 - y0) * i / n, y0 + (y1 - y0) * (i + 1) / n);
                    let (mut l, mut h) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
                    for c in cells.iter().filter(|c| c.y >= a && c.y < b) {
                        let p = c.as_vec3() * g.edge;
                        l = l.min(p);
                        h = h.max(p + g.edge);
                    }
                    (l.x < h.x).then_some((l, h))
                })
                .collect()
        })
        .collect();
    let masks: Vec<u64> = level.words()[..g.cells() as usize / 64 * 3]
        .chunks(3)
        .map(|h| h[0] as u64 | (h[1] as u64) << 32)
        .collect();
    println!(
        "dims {:?} edge {} blocks {} (occupied {}) cells {} occupied {} | occupied box {:?}..{:?} cells, volume {:.1}% of grid | {} bytes | flat columns (y) {}",
        g.dims.to_array(),
        g.edge,
        masks.len(),
        masks.iter().filter(|m| **m != 0).count(),
        g.cells(),
        cells.len(),
        (lo / g.edge).to_array(),
        (hi / g.edge).to_array(),
        100. * ((hi - lo) / g.edge).element_product() / g.cells() as f32,
        level.byte_len(),
        g.dims.x * g.dims.z
    );
    Field {
        level,
        lo,
        hi,
        dirs,
        ranges,
        stacks,
        masks,
    }
}
/// Follow `render::walk` and count, in order, total steps, empty blocks,
/// empty octants, empty cells and occupied cells.
fn walk(f: &Field, o: Vec3, d: Vec3, lo: Vec3, hi: Vec3) -> [u64; 5] {
    let g = f.level.grid();
    let h = g.edge;
    let mut n = [0; 5];
    TOUCH.set((false, false));
    let Some((a, end)) = slab(o, d, lo, hi) else {
        return n;
    };
    let mut t = a.max(0.);
    if t >= end {
        return n;
    }
    let dims = g.dims.as_ivec3();
    let mut c = ((o + d * t) / h)
        .floor()
        .as_ivec3()
        .clamp(IVec3::ZERO, dims - 1);
    for _ in 0..(dims.element_sum() + 3) {
        n[0] += 1;
        let q = c / 4;
        let bd = dims / 4;
        let m = f.masks[(q.x + bd.x * (q.y + bd.y * q.z)) as usize];
        let s = c % 4;
        let bit = s.x + 4 * s.y + 16 * s.z;
        let half = if s.z >= 2 { (m >> 32) as u32 } else { m as u32 };
        let empty = (half >> ((s.x & 2) + 4 * (s.y & 2))) & 0x00330033 == 0;
        if m != 0 {
            TOUCH.set((true, TOUCH.get().1 || !empty));
        }
        let width = if m == 0 {
            n[1] += 1;
            4
        } else if empty {
            n[2] += 1;
            2
        } else if m >> bit & 1 == 0 {
            n[3] += 1;
            1
        } else {
            n[4] += 1;
            1
        };
        let bmin = c & IVec3::splat(-width);
        let mut exit = end;
        let mut next = Vec3::splat(1e30);
        let mut bound = bmin;
        for k in 0..3 {
            if d[k].abs() < 1e-8 {
                continue;
            }
            bound[k] = bmin[k] + if d[k] > 0. { width } else { 0 };
            next[k] = (bound[k] as f32 * h - o[k]) / d[k];
            exit = exit.min(next[k]);
        }
        if exit >= end {
            break;
        }
        let along = ((o + d * exit) / h)
            .floor()
            .as_ivec3()
            .clamp(bmin, bmin + width - 1);
        for k in 0..3 {
            c[k] = if next[k] <= exit {
                if d[k] > 0. { bound[k] } else { bound[k] - 1 }
            } else {
                along[k]
            };
        }
        if c.cmplt(IVec3::ZERO).any() || c.cmpge(dims).any() {
            break;
        }
        t = t.max(exit);
    }
    n
}
fn main() {
    let load = |n: &str| {
        let bakes = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../bakes/ridge");
        let v = Voxels::decode(&std::fs::read(format!("{bakes}/{n}")).unwrap()).unwrap();
        print!("{n}: ");
        field(v.levels().last().unwrap().clone())
    };
    let fields = [
        load("linden-2924769641b2a669.voxlets"),
        load("pine-9dcab4a0e2271265.voxlets"),
    ];
    let trees = layout();
    println!(
        "{} trees, {} pines",
        trees.len(),
        trees.iter().filter(|p| p.pine).count()
    );
    let mut groups: BTreeMap<(i32, i32), Vec<usize>> = BTreeMap::new();
    for (i, p) in trees.iter().enumerate() {
        let t = p.model().w_axis;
        groups
            .entry((
                ((-t.z + 8.) / 32.).floor() as i32,
                ((t.x + 160.) / 32.).floor() as i32,
            ))
            .or_default()
            .push(i);
    }
    println!("{} groups", groups.len());
    let names = [
        "binned",
        "grid",
        "occ box",
        "5-slab prism",
        "9-slab",
        "13-slab",
        "2 boxes",
        "4 boxes",
        "8 boxes",
        "per layer",
        "touches cell",
    ];
    println!(
        "{:>5} {}",
        "view",
        names.map(|n| format!("{n:>13}")).join("")
    );
    let axes = Mat3::from_cols(Vec3::X, -Vec3::Z, Vec3::Y);
    let mut touch = [[0u64; 2]; 7];
    let mut used = [[0u64; 5]; 7];
    let mut sum = [0u64; 11];
    let mut steps = [[0u64; 5]; 2];
    for view in 0..7usize {
        let eye = match view {
            0 => Vec3::Z,
            1 => Vec3::X,
            2 => Vec3::Y,
            j => vec3(
                1.,
                if (j - 3) & 1 == 0 { 1. } else { -1. },
                if (j - 3) & 2 == 0 { 1. } else { -1. },
            )
            .normalize(),
        };
        let u = if view == 0 {
            Vec3::X
        } else {
            Vec3::Z.cross(eye).normalize()
        };
        let v = eye.cross(u);
        let (u, v, dir) = (axes * u, axes * v, axes * -eye);
        let mut n = [0u64; 11];
        let mut st = [[0u64; 5]; 2];
        for p in &trees {
            let f = &fields[p.pine as usize];
            let g = f.level.grid();
            let m = p.model();
            let inv = m.inverse();
            let half = g.edge * g.dims.as_vec3() * 0.5;
            let c = m.transform_point3(g.lower + half);
            let lin = Mat3::from_mat4(m);
            let ext = |a: Vec3| (lin.transpose() * a).abs().dot(half);
            // Approximate each tile's 8×8 bins with one grid aligned to the world origin.
            let (pu, pv) = (c.dot(u) / 0.5, c.dot(v) / 0.5);
            let (ru, rv) = (ext(u) / 0.5 + 0.01, ext(v) / 0.5 + 0.01);
            let r = |a: f32| ((a / 8.).floor() * 8.) as i32;
            let e = |a: f32| ((a / 8.).ceil() * 8.) as i32;
            for y in r(pv - rv)..e(pv + rv) {
                for x in r(pu - ru)..e(pu + ru) {
                    n[0] += 1;
                    let w = (x as f32 + 0.5) * 0.5 * u + (y as f32 + 0.5) * 0.5 * v - 1000. * dir;
                    let o = inv.transform_point3(w) - g.lower;
                    let d = inv.transform_vector3(dir).normalize();
                    if slab(o, d, Vec3::ZERO, half * 2.).is_none() {
                        continue;
                    }
                    n[1] += 1;
                    let a = walk(f, o, d, Vec3::ZERO, half * 2.);
                    for k in 0..5 {
                        st[0][k] += a[k];
                    }
                    if slab(o, d, f.lo, f.hi).is_some() {
                        n[2] += 1;
                        let b = walk(f, o, d, f.lo, f.hi);
                        let t = TOUCH.get();
                        touch[view][0] += t.0 as u64;
                        touch[view][1] += t.1 as u64;
                        if b[4] > 0 {
                            for k in 0..5 {
                                used[view][k] += b[k];
                            }
                        }
                        for k in 0..5 {
                            st[1][k] += b[k];
                        }
                    }
                    for (j, k) in [5, 9, 13].into_iter().enumerate() {
                        n[3 + j] += kdop(o, d, &f.dirs[..k], &f.ranges[..k]) as u64;
                    }
                    for (j, s) in f.stacks.iter().enumerate() {
                        n[6 + j] += s.iter().any(|b| slab(o, d, b.0, b.1).is_some()) as u64;
                    }
                    n[10] += (a[4] > 0) as u64;
                }
            }
        }
        println!("{view:>5} {}", n.map(|x| format!("{x:>13}")).join(""));
        println!(
            "      steps/pair on grid: {:?}; on occ box {:?}",
            st[0].map(|x| (100 * x / n[1]) as f32 / 100.),
            st[1].map(|x| (100 * x / n[1]) as f32 / 100.)
        );
        for k in 0..11 {
            sum[k] += n[k];
        }
        for i in 0..2 {
            for k in 0..5 {
                steps[i][k] += st[i][k];
            }
        }
    }
    println!("{:>5} {}", "all", sum.map(|x| format!("{x:>13}")).join(""));
    println!(
        "{:>5} {}",
        "/grid",
        sum.map(|x| format!("{:>12.1}%", 100. * x as f64 / sum[1] as f64))
            .join("")
    );
    for v in 0..7 {
        println!(
            "view {v}: touches brick {} octant {} | steps of useful pairs {:?}",
            touch[v][0], touch[v][1], used[v]
        );
    }
    println!(
        "total steps [iter, empty block, empty octant, empty cell, occupied]\n grid {:?}\n occ  {:?}",
        steps[0], steps[1]
    );
}

use super::*;
use accel::{Instance, Surface};
use glam::{IVec2, UVec3};
use half::f16;
use rayon::prelude::*;

fn jitter(mut x: u32) -> f32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    ((x & 0xffff) as f32 + 0.5) / 65536.
}

/// One grid cell before solid mode decides whether to keep it.
#[derive(Clone, Copy, Default)]
pub(super) struct Cell {
    pub record: [u32; 6],
    /// True if surfaces block at least half the rays in any of six directions
    /// (forward and backward along each of the three axes).
    filled: bool,
}

/// Checks whether surfaces block at least half the rays along any axis.
/// Check forward and backward separately because rays pass through the back
/// of one-sided surfaces. Must match `fills` in `bake.wesl`.
fn fills(hits: UVec3, trials: u32) -> bool {
    /// Minimum percentage of rays that surfaces must block in one direction.
    /// Must match `FILLS` in `bake.wesl`.
    const FILLS: u32 = 50;

    let most = hits.max_element();
    most > 0 && 100 * most >= FILLS * trials
}

/// Makes kept cells opaque and clears the density of dropped cells.
/// Filled cells always stay. Other cells are dropped at random, more often
/// where surfaces are thin. Must match `stays` and `finished` in `field.wesl`.
pub(super) fn solid(grid: Grid, fit: Fit, seed: u32, id: u32, cell: Cell) -> [u32; 6] {
    /// Scales the density that decides how many cells to keep.
    const SHARE: f32 = 0.55;
    /// Optical depth across an opaque cell.
    const OPAQUE: f32 = 1000.;

    let mut record = cell.record;
    let half = |word: u32| f16::from_bits(word as u16).to_f32();
    let density = match fit {
        Fit::Scalar => f32::from_bits(record[4]),
        Fit::Directional => {
            let k = Vec3::new(half(record[4]), half(record[4] >> 16), half(record[5]));
            (k.length_squared() / 3.).sqrt()
        }
    };

    let chance = 1. - (-SHARE * density * grid.edge).exp();
    let opaque = (OPAQUE / grid.edge).min(65504.);
    let stays = cell.filled || jitter(seed ^ id.wrapping_mul(0x9e3779b9)) < chance;
    let [first, second] = match (stays, fit) {
        (false, _) => [0; 2],
        (true, Fit::Scalar) => [opaque.to_bits(), 0],
        (true, Fit::Directional) => {
            let one = u32::from(f16::from_f32(opaque).to_bits());
            [one | one << 16, one]
        }
    };
    record[4] = first;
    record[5] = second;
    record
}

#[derive(Clone, Copy)]
struct Ray {
    o: Vec3,
    d: Vec3,
    end: f32,
}
impl Ray {
    fn intersects(self, lo: Vec3, hi: Vec3) -> bool {
        let (mut a, mut b) = (0f32, self.end);
        for k in 0..3 {
            if self.d[k] == 0. {
                if self.o[k] < lo[k] || self.o[k] > hi[k] {
                    return false;
                }
            } else {
                let t = (lo[k] - self.o[k]) / self.d[k];
                let u = (hi[k] - self.o[k]) / self.d[k];
                a = a.max(t.min(u));
                b = b.min(t.max(u));
            }
        }
        a <= b
    }
}
#[derive(Default)]
struct Hit {
    depth: f32,
    winner: (u32, u32),
    normal: Vec3,
    color: Vec3,
    weight: f32,
    directional: bool,
}

impl Prepared {
    fn query(&self, base: u32, count: u32, ray: Ray, mut leaf: impl FnMut(u32)) {
        let nodes = &self.trees().nodes;
        // The builder reserves enough balanced splits to bound both trees.
        let mut stack = [0u32; accel::MAX_DEPTH as usize + 1];
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let node = nodes[(base + stack[n]) as usize];
            for (flag, index, lo, hi) in [
                (1, node.left, node.lo, node.hi),
                (2, node.right, node.rlo, node.rhi),
            ] {
                if flag == 2 && count == 1 {
                    continue;
                }
                if !ray.intersects(lo, hi) {
                    continue;
                }
                if node.flags & flag != 0 {
                    leaf(index);
                } else {
                    stack[n] = index;
                    n += 1;
                }
            }
        }
    }
    fn texel(&self, m: Surface, uv: Vec2) -> Texel {
        let size = IVec2::new(m.width as i32, m.height as i32);
        let wrap = [m.flags >> 2, m.flags >> 4].map(|flags| match flags & 3 {
            1 => Wrap::Repeat,
            2 => Wrap::Mirror,
            _ => Wrap::Clamp,
        });
        let load = |p: IVec2| {
            let x = wrap[0].index(p.x, size.x) as u32;
            let y = wrap[1].index(p.y, size.y) as u32;
            self.texels[(m.base + y * m.width + x) as usize]
        };
        let st = Vec2::new(wrap[0].place(uv.x), wrap[1].place(uv.y)) * size.as_vec2();
        if m.flags & 2 == 0 {
            return load(st.as_ivec2());
        }
        let p = st - 0.5;
        let base = p.floor().as_ivec2();
        let f = p - p.floor();
        let mix = |a: Texel, b: Texel, t: f32| {
            Texel::new(a.rgba.lerp(b.rgba, t), a.normal.lerp(b.normal, t))
        };
        let row = |p| mix(load(p), load(p + IVec2::X), f.x);
        mix(row(base), row(base + IVec2::Y), f.y)
    }
    fn hit(&self, ray: Ray, reversed: bool) -> Hit {
        let mut best = Hit {
            depth: ray.end,
            winner: (u32::MAX, u32::MAX),
            ..Default::default()
        };
        let placed = &self.placed.instances;
        self.query(self.root(), placed.len() as u32, ray, |inst_id| {
            let Instance {
                inv,
                base,
                count,
                color: tint,
                force_scalar,
            } = placed[inst_id as usize];
            let local = Ray {
                o: inv.transform_point3(ray.o),
                d: inv.transform_vector3(ray.d),
                end: ray.end,
            };
            self.query(base, count, local, |id| {
                let [i, j, k, mat] = self.faces[id as usize];
                let [a, b, c] = [i, j, k].map(|x| self.vertices[x as usize]);
                let u = b.position - a.position;
                let v = c.position - a.position;
                let cross = local.d.cross(v);
                let det = u.dot(cross);
                let m = self.surfaces[mat as usize];
                // Check the front face in mesh coordinates so mirrored copies show the same side.
                if det == 0. || (m.flags & 1 == 0 && det < 0.) {
                    return;
                }
                let delta = local.o - a.position;
                let wb = delta.dot(cross) / det;
                let wc = local.d.dot(delta.cross(u)) / det;
                if wb < 0. || wc < 0. || wb + wc > 1. {
                    return;
                }
                let t = v.dot(delta.cross(u)) / det;
                if t < 0.
                    || t > best.depth
                    || (t == best.depth && (inst_id, id) >= best.winner)
                    || if reversed { t == 0. } else { t == ray.end }
                {
                    return;
                }
                let wa = 1. - wb - wc;
                let tex = self.texel(m, a.uv * wa + b.uv * wb + c.uv * wc);
                if tex.rgba.w < m.cutoff {
                    return;
                }
                let geometric = u.cross(v).normalize();
                let mut n = (a.normal * wa + b.normal * wb + c.normal * wc)
                    .try_normalize()
                    .unwrap_or(geometric);
                let t4 = a.tangent * wa + b.tangent * wb + c.tangent * wc;
                let tangent = t4.truncate() - n * t4.truncate().dot(n);
                if tex.normal.length_squared() > 0.
                    && let Some(x) = tangent.try_normalize()
                {
                    let map = tex.normal;
                    n = (x * map.x + n.cross(x) * t4.w.signum() * map.y + n * map.z)
                        .try_normalize()
                        .unwrap_or(n);
                }
                // Cap the product so a multiplier above 1 can brighten a dark channel.
                let mut color = tex.rgba.truncate();
                if !self.colors.is_empty() {
                    let [a, b, c] = [i, j, k].map(|x| self.colors[x as usize]);
                    color *= a * wa + b * wb + c * wc;
                }
                if self.placed.tinted {
                    color *= accel::unpack_color(tint);
                }
                if self.placed.tinted || !self.colors.is_empty() {
                    color = color.min(Vec3::ONE);
                }
                let normal = |n| inv.transpose().transform_vector3(n).normalize();
                let weight = 1. / normal(geometric).abs().element_sum();
                best = Hit {
                    depth: t,
                    winner: (inst_id, id),
                    color,
                    normal: normal(n),
                    directional: force_scalar == 0,
                    weight,
                };
            });
        });
        best
    }
    pub fn cpu_level(&self, grid: Grid, s: Settings) -> Result<Level> {
        s.validate(grid)?;
        let ids = self.active(grid);
        let cells: Vec<_> = ids.par_iter().map(|&id| self.cell(grid, s, id)).collect();
        Self::pack(grid, s, &ids, &cells)
    }
    fn cell(&self, grid: Grid, s: Settings, id: u32) -> Cell {
        // For each axis, `hits` counts blocked rays in both directions.
        // `back` counts just the blocked rays traveling backward.
        let mut hits = [0u32; 3];
        let mut back = [0u32; 3];
        let mut directional = false;
        let mut color = Vec3::ZERO;
        let mut diag = Vec3::ZERO;
        let mut off = Vec3::ZERO;
        let mut weight = 0.;
        let count = s.samples * s.samples;
        let lower = grid.lower + grid.coords(id).as_vec3() * grid.edge;
        for i in 0..3 * count {
            let key = s.seed ^ id.wrapping_mul(0x9e3779b9) ^ i.wrapping_mul(0x85ebca6b);
            let axis = (i / count) as usize;
            let reversed = !(i % count).is_multiple_of(2);
            let mut p = Vec3::ZERO;
            p[axis] = u32::from(reversed) as f32;
            p[(axis + 1) % 3] = ((i % s.samples) as f32 + jitter(key)) / s.samples as f32;
            p[(axis + 2) % 3] =
                ((i % count / s.samples) as f32 + jitter(key ^ 0x71ad81d1)) / s.samples as f32;
            let mut d = Vec3::ZERO;
            d[axis] = if reversed { -1. } else { 1. };
            let hit = self.hit(
                Ray {
                    o: lower + p * grid.edge,
                    d,
                    end: grid.edge,
                },
                reversed,
            );
            if hit.weight == 0. {
                continue;
            }
            hits[axis] += 1;
            back[axis] += u32::from(reversed);
            directional |= hit.directional;
            let n = hit.normal;
            weight += hit.weight;
            color += hit.color * hit.weight;
            diag += n * n * hit.weight;
            off += Vec3::new(n.x * n.y, n.x * n.z, n.y * n.z) * hit.weight;
        }
        if weight == 0. {
            return Cell::default();
        }
        let d = diag / weight + Vec3::splat(0.005);
        let [xy, xz, yz] = (off / weight).to_array();
        let a = d.x.sqrt();
        let b = xy / a;
        let c = xz / a;
        let e = (d.y - b * b).max(0.00001).sqrt();
        let f = (yz - b * c) / e;
        let g = (d.z - c * c - f * f).max(0.00001).sqrt();
        let pair = |x, y| {
            u32::from(f16::from_f32(x).to_bits()) | (u32::from(f16::from_f32(y).to_bits()) << 16)
        };
        let rgb = (color / weight * 255.).round().as_uvec3();
        let mut out = [
            rgb.x | (rgb.y << 8) | (rgb.z << 16),
            pair(a, b),
            pair(c, e),
            pair(f, g),
            0,
            0,
        ];
        let rate = |n: u32, total: u32| {
            if n == 0 {
                0.
            } else {
                -((total - n) as f32 / total as f32)
                    .max(0.5 / total as f32)
                    .ln()
                    / grid.edge
            }
        };
        match s.fit {
            Fit::Scalar => out[4] = rate(hits.iter().sum(), count * 3).to_bits(),
            Fit::Directional => {
                // Fit the union of accepted first hits. A directional contributor
                // requests the three-axis fit for this cell.
                let [x, y, z] = if directional {
                    hits.map(|n| rate(n, count))
                } else {
                    [rate(hits.iter().sum(), count * 3); 3]
                };
                out[4] = pair(x, y);
                out[5] = pair(z, 0.);
            }
        }
        let [all, back] = [hits, back].map(UVec3::from);
        let filled = fills(all - back, count.div_ceil(2)) || fills(back, count / 2);
        Cell {
            record: out,
            filled,
        }
    }
}

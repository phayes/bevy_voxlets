//! Choose how to store voxel data on the GPU. The data in CPU memory and on disk stays unchanged.
//! A profile scans the immutable asset once, never in the per-view selection loop.
use super::*;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Upload voxel data to the GPU without repacking it.
    #[default]
    Original,
    /// Elide a constant albedo only when all levels agree.
    Lossless,
    /// As Lossless, plus half precision scalar extinction when representable.
    HalfRate,
    /// As Lossless, plus six eight-bit SGGX coefficients when representable.
    Normals8,
    /// Combine HalfRate and Normals8.
    Compact,
}

pub(crate) const CONSTANT: u32 = 1;
pub(crate) const NORMALS: u32 = 2;
pub(crate) const HALF: u32 = 4;
pub(crate) const GROUPS: u32 = 8;

/// Occupied bounds at each voxel size and the storage options common to all levels.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Profile {
    color: Option<u32>,
    half: bool,
    normals: bool,
    nonempty: Vec<usize>,
    occupied: Vec<Option<(Vec3, Vec3)>>,
}

fn factors(r: &[u32]) -> [f32; 6] {
    let [a, b] = pair(r[1]);
    let [c, e] = pair(r[2]);
    let [f, g] = pair(r[3]);
    [a, e, g, b, c, f]
}

impl Profile {
    pub fn new(data: &Voxels) -> Self {
        let mut color = None;
        let mut same = true;
        let mut half = true;
        let mut normals = true;
        let mut nonempty = vec![];
        let mut occupied = vec![];
        for l in data.levels() {
            let (blocks, records) = l.words().split_at(l.header());
            let g = l.grid();
            let mut lo = g.dims;
            let mut hi = UVec3::ZERO;
            let mut count = 0;
            for (block, h) in blocks.as_chunks::<3>().0.iter().enumerate() {
                let mut mask = u64::from(h[0]) | (u64::from(h[1]) << 32);
                if mask == 0 {
                    continue;
                }
                count += 1;
                while mask != 0 {
                    let c = g.coords(block as u32 * 64 + mask.trailing_zeros());
                    lo = lo.min(c);
                    hi = hi.max(c + 1);
                    mask &= mask - 1;
                }
            }
            nonempty.push(count);
            occupied.push((count != 0).then(|| {
                (
                    g.lower + lo.as_vec3() * g.edge,
                    g.lower + hi.as_vec3() * g.edge,
                )
            }));
            for r in records.chunks_exact(l.fit.stride()) {
                same &= *color.get_or_insert(r[0]) == r[0];
                if half && l.fit == Fit::Scalar {
                    // Reject subnormal results too. Some GPUs flush them to zero.
                    let k = f32::from_bits(r[4]);
                    half = (f16::MIN_POSITIVE.to_f32()..=f16::MAX.to_f32()).contains(&k);
                }
                if normals {
                    let v = factors(r);
                    normals = v[..3]
                        .iter()
                        .all(|&x| (0.5 / 254. ..=255. / 254.).contains(&x))
                        && v[3..].iter().all(|x| x.abs() <= 1.);
                }
            }
        }
        Self {
            color: color.filter(|_| same),
            half,
            normals,
            nonempty,
            occupied,
        }
    }

    /// Builds a profile from measurements, for example from a GPU bake.
    ///
    /// Pass the shared colour word or `None` if colours vary. Set `half` only if all densities
    /// fit in half precision and `normals` only if every shading value fits in a byte.
    /// For each level, finest first, give the number of nonempty blocks and the minimum and
    /// maximum corners of the occupied cells in bake coordinates. Use `None` for an empty level.
    pub fn from_parts(
        color: Option<u32>,
        half: bool,
        normals: bool,
        levels: impl IntoIterator<Item = (usize, Option<(Vec3, Vec3)>)>,
    ) -> Self {
        let (nonempty, occupied) = levels.into_iter().unzip();
        Self {
            color,
            half,
            normals,
            nonempty,
            occupied,
        }
    }

    /// Drops the first `levels` entries and renumbers the rest from zero.
    /// Panics if you request more levels than the profile contains.
    pub fn without_finest(mut self, levels: usize) -> Self {
        self.nonempty.drain(..levels);
        self.occupied.drain(..levels);
        self
    }

    /// Outermost occupied cell faces in bake coordinates, before encoding.
    /// Parent substitutions still need the full region's conservative bound.
    pub fn occupied_bounds(&self, level: usize) -> Option<(Vec3, Vec3)> {
        self.occupied[level]
    }

    /// Heap capacity of the per-level profile, shared by every placement.
    pub fn heap_bytes(&self) -> usize {
        self.nonempty.capacity() * size_of::<usize>()
            + self.occupied.capacity() * size_of::<Option<(Vec3, Vec3)>>()
    }

    /// The sparse directory is adaptive per level. Keep the flat one on a tie.
    pub fn plan(&self, l: &Level, k: usize, encoding: Encoding, sparse: bool) -> Plan {
        self.plan_size(l.grid, l.fit, l.occupied(), k, encoding, sparse)
    }

    /// Pass the grid, fit and occupied cell count for level `k` (zero is finest).
    /// With `sparse`, the plan omits empty blocks only if that saves space.
    /// Panics if `k` is outside this profile.
    pub fn plan_size(
        &self,
        grid: Grid,
        fit: Fit,
        occupied: usize,
        k: usize,
        encoding: Encoding,
        sparse: bool,
    ) -> Plan {
        let header = grid.cells() as usize / 64 * 3;
        let constant = self.color.is_some() && encoding != Encoding::Original;
        let half = self.half
            && fit == Fit::Scalar
            && matches!(encoding, Encoding::HalfRate | Encoding::Compact);
        let normals = self.normals && matches!(encoding, Encoding::Normals8 | Encoding::Compact);
        let groups = ((grid.dims + 15) / 16).element_product() as usize;
        let active = groups + self.nonempty[k];
        let grouped = sparse && active * 3 < header;
        let prefix = if encoding == Encoding::Original && !sparse {
            0
        } else {
            4
        };
        let end = prefix + if grouped { active * 3 } else { header };
        let rates = half && !normals;
        let payload = end + if rates { occupied.div_ceil(2) } else { 0 };
        let stride = usize::from(!constant)
            + match (normals, half, fit) {
                (true, true, _) => 2,
                (true, false, _) => 3,
                (false, true, _) => 3,
                _ => fit.stride() - 1,
            };
        let flags = (u32::from(constant) * CONSTANT)
            | (u32::from(normals) * NORMALS)
            | (u32::from(half) * HALF)
            | (u32::from(grouped) * GROUPS);
        Plan {
            flags,
            color: self.color.unwrap_or(0),
            payload,
            end,
            stride,
            words: payload + stride * occupied,
            prefix,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Plan {
    flags: u32,
    color: u32,
    payload: usize,
    end: usize,
    stride: usize,
    words: usize,
    prefix: usize,
}

fn byte(x: f32) -> u32 {
    (x * 254.).round().clamp(1., 255.) as u32
}
fn signed(x: f32) -> u32 {
    (x * 127.).round() as i8 as u8 as u32
}

impl Plan {
    pub fn byte_len(self) -> usize {
        self.words * 4
    }
    /// Returns `None` for an unchanged layout. Otherwise the four header words give the flags
    /// (with words per voxel in the second byte), shared colour, start of voxel data and end
    /// of the block directory. Both offsets count 32-bit words.
    pub fn prefix(self) -> Option<[u32; 4]> {
        (self.prefix > 0).then_some([
            self.flags | ((self.stride as u32) << 8),
            self.color,
            self.payload as u32,
            self.end as u32,
        ])
    }
    pub fn grouped(self) -> bool {
        self.flags & GROUPS != 0
    }
    pub fn variable_color(self) -> bool {
        self.flags & CONSTANT == 0
    }
    pub fn half_rate(self) -> bool {
        self.flags & HALF != 0
    }
    pub fn normals8(self) -> bool {
        self.flags & NORMALS != 0
    }
    pub fn encode(self, level: &Level) -> std::borrow::Cow<'_, [u32]> {
        let Some(prefix) = self.prefix() else {
            return std::borrow::Cow::Borrowed(level.words());
        };
        let (header, records) = level.words().split_at(level.header());
        let mut out = Vec::with_capacity(self.words);
        // Offsets are relative to this mip, including when bound through an index.
        out.extend(prefix);
        if self.grouped() {
            let dims = level.grid.dims / 4;
            let groups = (dims + 3) / 4;
            let n = groups.element_product();
            out.resize(4 + n as usize * 3, 0);
            for group in 0..n {
                let base = out.len() as u32;
                let p = 4 * UVec3::new(
                    group % groups.x,
                    group / groups.x % groups.y,
                    group / groups.x / groups.y,
                );
                let mut mask = 0u64;
                for bit in 0..64 {
                    let b = p + UVec3::new(bit % 4, bit / 4 % 4, bit / 16);
                    if b.cmpge(dims).any() {
                        continue;
                    }
                    let i = 3 * (b.x + dims.x * (b.y + dims.y * b.z)) as usize;
                    if header[i] | header[i + 1] != 0 {
                        mask |= 1 << bit;
                        out.extend_from_slice(&header[i..i + 3]);
                    }
                }
                let i = 4 + group as usize * 3;
                out[i..i + 3].copy_from_slice(&[mask as u32, (mask >> 32) as u32, base]);
            }
        } else {
            out.extend_from_slice(header);
        }
        debug_assert_eq!(out.len(), self.end);
        // Half-only trials pack pairs separately. No per-record 16-bit padding.
        out.resize(self.payload, 0);
        for (i, r) in records.chunks_exact(level.fit.stride()).enumerate() {
            if self.variable_color() {
                out.push(r[0]);
            }
            let rate = if self.half_rate() {
                u32::from(f16::from_f32(f32::from_bits(r[4])).to_bits())
            } else {
                0
            };
            if self.normals8() {
                let [a, e, g, b, c, f] = factors(r);
                let z = if level.fit == Fit::Directional {
                    r[5] & 65535
                } else {
                    rate
                };
                out.extend([
                    byte(a) | (byte(e) << 8) | (byte(g) << 16) | (signed(b) << 24),
                    signed(c) | (signed(f) << 8) | (z << 16),
                ]);
                if !self.half_rate() {
                    out.push(r[4]);
                }
            } else {
                out.extend_from_slice(&r[1..4]);
                if self.half_rate() {
                    out[self.end + i / 2] |= rate << (16 * (i % 2));
                } else {
                    out.extend_from_slice(&r[4..]);
                }
            }
        }
        assert_eq!(out.len(), self.words);
        std::borrow::Cow::Owned(out)
    }

    // Decode a cell on the CPU into the original six-word layout so tests can
    // check cell locations and measure precision loss before running on the GPU.
    pub fn decode(self, l: &Level, words: &[u32], c: UVec3) -> Option<[u32; 6]> {
        if c.cmpge(l.grid.dims).any() {
            return None;
        }
        let id = l.grid.index(c);
        let rank = |h: usize, bit: u32| {
            let mask = u64::from(words[h]) | (u64::from(words[h + 1]) << 32);
            let b = 1u64 << bit;
            (mask & b != 0).then(|| (mask & (b - 1)).count_ones() as usize)
        };
        let block = if self.grouped() {
            let groups = (l.grid.dims + 15) / 16;
            let q = c / 16;
            let h = 4 + 3 * (q.x + groups.x * (q.y + groups.y * q.z)) as usize;
            let b = c / 4 % 4;
            words[h + 2] as usize + 3 * rank(h, b.x + 4 * b.y + 16 * b.z)?
        } else {
            self.prefix + 3 * (id / 64) as usize
        };
        let index = words[block + 2] as usize + rank(block, id % 64)?;
        let start = self.payload + index * self.stride;
        let mut out = [0; 6];
        out[0] = if self.variable_color() {
            words[start]
        } else {
            self.color
        };
        let src = &words[start + usize::from(self.variable_color())..];
        let mut k = 0;
        if self.normals8() {
            let [a, e, g, b] = src[0].to_le_bytes();
            let [c, f, _, _] = src[1].to_le_bytes();
            let diag = |x: u8| f32::from(x) / 254.;
            let off = |x: u8| f32::from(x as i8) / 127.;
            let pack = |x, y| {
                u32::from(f16::from_f32(x).to_bits())
                    | (u32::from(f16::from_f32(y).to_bits()) << 16)
            };
            out[1] = pack(diag(a), off(b));
            out[2] = pack(off(c), diag(e));
            out[3] = pack(off(f), diag(g));
            k = src[1] >> 16;
            if !self.half_rate() {
                out[4] = src[2];
                if l.fit == Fit::Directional {
                    out[5] = k;
                }
            }
        } else {
            out[1..4].copy_from_slice(&src[..3]);
            if self.half_rate() {
                k = words[self.end + index / 2] >> (16 * (index % 2));
            } else {
                out[4..l.fit.stride()].copy_from_slice(&src[3..l.fit.stride() - 1]);
            }
        }
        if self.half_rate() {
            out[4] = f16::from_bits(k as u16).to_f32().to_bits();
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn make(fit: Fit, k: f32, same: bool) -> Voxels {
        let g = Grid {
            dims: UVec3::new(36, 20, 28),
            lower: Vec3::splat(-1.),
            edge: 0.01,
        };
        let mut r = [0x123456, 0xb0003c00, 0x38003000, 0x3400b100, k.to_bits(), 0];
        if fit == Fit::Directional {
            r[4] = 0x40004000;
            r[5] = 0x3c00;
        }
        let ids = [0, 31, 32, 63, 65, g.cells() - 17, g.cells() - 1];
        let fine = Level::pack(g, fit, ids.map(|i| (i, r))).unwrap();
        if !same {
            r[0] = 0x102030;
        }
        let coarse = Level::pack(cluster_grid(g), fit, [(0, r)]).unwrap();
        Voxels::exact([0; 16], vec![fine, coarse]).unwrap()
    }
    #[test]
    fn occupied_bounds_follow_cell_faces_each_mip() {
        let data = make(Fit::Scalar, 1., true);
        let profile = Profile::new(&data);
        let g = data.levels()[0].grid;
        assert_eq!(profile.occupied_bounds(0), Some((g.lower, g.upper())));
        let g = data.levels()[1].grid;
        assert_eq!(
            profile.occupied_bounds(1),
            Some((g.lower, g.lower + Vec3::splat(g.edge)))
        );
        let empty = Level::pack(g, Fit::Scalar, []).unwrap();
        let data = Voxels::exact([0; 16], vec![empty]).unwrap();
        assert!(Profile::new(&data).occupied_bounds(0).is_none());
    }
    #[test]
    fn every_address_and_partial_group() {
        use Encoding::*;
        for fit in [Fit::Scalar, Fit::Directional] {
            for same in [false, true] {
                let data = make(fit, 1.1247, same);
                let p = Profile::new(&data);
                for mode in [Original, Lossless, HalfRate, Normals8, Compact] {
                    for (k, l) in data.levels().iter().enumerate() {
                        let plan = p.plan(l, k, mode, true);
                        assert!(plan.grouped());
                        assert_eq!(plan.variable_color(), !same || mode == Original);
                        let words = plan.encode(l);
                        let flat = p.plan(l, k, mode, false);
                        let plain = flat.encode(l);
                        for i in 0..l.grid.cells() {
                            let c = l.grid.coords(i);
                            let actual = plan.decode(l, &words, c);
                            assert_eq!(actual, flat.decode(l, &plain, c));
                            let Some(r) = actual else {
                                assert!(l.record(c).is_none());
                                continue;
                            };
                            let orig = l.record(c).unwrap();
                            assert!(valid_record(&r, fit));
                            assert_eq!(r[0], orig[0]);
                            if plan.normals8() {
                                for (a, b) in factors(&r).into_iter().zip(factors(orig)) {
                                    assert!((a - b).abs() <= 0.0045);
                                }
                            } else {
                                assert_eq!(r[1..4], orig[1..4]);
                            }
                            if plan.half_rate() {
                                assert!(
                                    (f32::from_bits(r[4]) / f32::from_bits(orig[4]) - 1.).abs()
                                        <= 0.0005
                                );
                            } else {
                                assert_eq!(r[4..fit.stride()], orig[4..]);
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn preserve_extreme_scalar_rates() {
        for rate in [1e-6, 65536., 1e12] {
            let v = make(Fit::Scalar, rate, true);
            let l = &v.levels()[0];
            let plan = Profile::new(&v).plan(l, 0, Encoding::Compact, true);
            assert!(!plan.half_rate());
            assert_eq!(
                plan.decode(l, &plan.encode(l), UVec3::ZERO).unwrap()[4],
                rate.to_bits()
            );
        }
    }
}

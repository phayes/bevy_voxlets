//! The formats in which files and the GPU store voxels.
use super::*;

/// How to store voxels.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Encoding {
    /// With full precision, as in [`Level::words`].
    #[default]
    Original,
    /// Usually a third to a half smaller, with slightly rounded shading and density.
    ///
    /// Each saving only applies where the voxels allow it. A colour that all voxels share is
    /// stored once. Densities take half as much space if they fit in half precision, and
    /// shading values take a byte each if none are too large or too small.
    Compact,
}

impl Encoding {
    /// Reads the number that a file stores for an encoding.
    pub(crate) fn from_tag(tag: u32) -> Result<Self> {
        match tag {
            0 => Ok(Self::Original),
            1 => Ok(Self::Compact),
            _ => Err(Error::Invalid("the voxels have an unsupported format")),
        }
    }
}

pub(crate) const CONSTANT: u32 = 1;
pub(crate) const NORMALS: u32 = 2;
pub(crate) const HALF: u32 = 4;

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
        let mut occupied = vec![];
        for l in data.levels() {
            // Find the outermost occupied cells.
            let g = l.grid();
            let mut lo = g.dims;
            let mut hi = UVec3::ZERO;
            for c in l.occupied_cells() {
                lo = lo.min(c);
                hi = hi.max(c + 1);
            }
            occupied.push((l.occupied() != 0).then(|| {
                (
                    g.lower + lo.as_vec3() * g.edge,
                    g.lower + hi.as_vec3() * g.edge,
                )
            }));

            // Check which savings every voxel allows.
            for r in l.words()[l.header()..].chunks_exact(l.fit.stride()) {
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
            occupied,
        }
    }

    /// Builds a profile from measurements, for example from a GPU bake.
    ///
    /// Pass the shared colour word or `None` if colours vary. Set `half` only if all densities
    /// fit in half precision and `normals` only if every shading value fits in a byte.
    /// For each level, finest first, give the minimum and maximum corners of the occupied cells
    /// in bake coordinates. Use `None` for an empty level.
    pub fn from_parts(
        color: Option<u32>,
        half: bool,
        normals: bool,
        levels: impl IntoIterator<Item = Option<(Vec3, Vec3)>>,
    ) -> Self {
        Self {
            color,
            half,
            normals,
            occupied: levels.into_iter().collect(),
        }
    }

    /// The minimum and maximum corners of the occupied cells in bake coordinates, or `None` if
    /// the level is empty. Panics if there is no such level.
    pub fn occupied_bounds(&self, level: usize) -> Option<(Vec3, Vec3)> {
        self.occupied[level]
    }

    /// Chooses the format for a level of the voxels that this profile describes.
    pub fn plan(&self, l: &Level, encoding: Encoding) -> Plan {
        self.plan_size(l.grid, l.fit, l.occupied(), encoding)
    }

    /// Like [`Self::plan`], for voxels that aren't in memory. Pass the level's grid, fit and
    /// number of occupied cells.
    pub fn plan_size(&self, grid: Grid, fit: Fit, occupied: usize, encoding: Encoding) -> Plan {
        // Take every saving that the voxels allow.
        let compact = encoding == Encoding::Compact;
        let constant = compact && self.color.is_some();
        let normals = compact && self.normals;
        let half = compact && self.half && fit == Fit::Scalar;

        // Densities that don't fit beside the shading values go before all records, in pairs.
        let prefix = if compact { 4 } else { 0 };
        let end = prefix + grid.cells() as usize / 64 * 3;
        let rates = half && !normals;
        let payload = end + if rates { occupied.div_ceil(2) } else { 0 };
        let stride = usize::from(!constant)
            + match (normals, half) {
                (true, true) => 2,
                (true, false) | (false, true) => 3,
                (false, false) => fit.stride() - 1,
            };

        let flags = (u32::from(constant) * CONSTANT)
            | (u32::from(normals) * NORMALS)
            | (u32::from(half) * HALF);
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

/// The format of one level.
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
    pub fn variable_color(self) -> bool {
        self.flags & CONSTANT == 0
    }
    pub fn half_rate(self) -> bool {
        self.flags & HALF != 0
    }
    pub fn normals8(self) -> bool {
        self.flags & NORMALS != 0
    }
    /// Converts the level that this plan was made for.
    pub fn encode(self, level: &Level) -> std::borrow::Cow<'_, [u32]> {
        let Some(prefix) = self.prefix() else {
            return std::borrow::Cow::Borrowed(level.words());
        };
        let (header, records) = level.words().split_at(level.header());
        let mut out = Vec::with_capacity(self.words);
        out.extend(prefix);
        out.extend_from_slice(header);
        debug_assert_eq!(out.len(), self.end);

        // Leave room for densities that are stored separately.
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
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decodes one voxel into the six words that [`Level::pack`] takes.
    fn decode(plan: Plan, l: &Level, words: &[u32], c: UVec3) -> Option<[u32; 6]> {
        // Count the voxels before this one.
        let id = l.grid.index(c);
        let block = plan.prefix + 3 * (id / 64) as usize;
        let mask = u64::from(words[block]) | u64::from(words[block + 1]) << 32;
        let bit = 1u64 << (id % 64);
        if mask & bit == 0 {
            return None;
        }
        let index = words[block + 2] as usize + (mask & (bit - 1)).count_ones() as usize;

        let start = plan.payload + index * plan.stride;
        let mut out = [0; 6];
        out[0] = if plan.variable_color() {
            words[start]
        } else {
            plan.color
        };
        let src = &words[start + usize::from(plan.variable_color())..];
        let mut k = 0;
        if plan.normals8() {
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
            if !plan.half_rate() {
                out[4] = src[2];
                if l.fit == Fit::Directional {
                    out[5] = k;
                }
            }
        } else {
            out[1..4].copy_from_slice(&src[..3]);
            if plan.half_rate() {
                k = words[plan.end + index / 2] >> (16 * (index % 2));
            } else {
                out[4..l.fit.stride()].copy_from_slice(&src[3..l.fit.stride() - 1]);
            }
        }
        if plan.half_rate() {
            out[4] = f16::from_bits(k as u16).to_f32().to_bits();
        }
        Some(out)
    }

    /// Two sizes of voxels with density `k`. Unless `same`, their colours differ. With `large`,
    /// some shading values don't fit in a byte.
    fn make(fit: Fit, k: f32, same: bool, large: bool) -> Voxels {
        let g = Grid {
            dims: UVec3::new(36, 20, 28),
            lower: Vec3::splat(-1.),
            edge: 0.01,
        };
        let first = if large { 0xb0003e00 } else { 0xb0003c00 };
        let mut r = [0x123456, first, 0x38003000, 0x3400b100, k.to_bits(), 0];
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
        Voxels::new([0; 16], vec![fine, coarse]).unwrap()
    }

    #[test]
    fn occupied_bounds_follow_cell_faces_each_mip() {
        let data = make(Fit::Scalar, 1., true, false);
        let profile = Profile::new(&data);
        let g = data.levels()[0].grid;
        assert_eq!(profile.occupied_bounds(0), Some((g.lower, g.upper())));
        let g = data.levels()[1].grid;
        assert_eq!(
            profile.occupied_bounds(1),
            Some((g.lower, g.lower + Vec3::splat(g.edge)))
        );
        let empty = Level::pack(g, Fit::Scalar, []).unwrap();
        let data = Voxels::new([0; 16], vec![empty]).unwrap();
        assert!(Profile::new(&data).occupied_bounds(0).is_none());
    }

    #[test]
    fn every_voxel_survives_in_every_format() {
        for i in 0..32 {
            let is = |bit: u32| i >> bit & 1 != 0;
            let fit = if is(0) { Fit::Directional } else { Fit::Scalar };
            let [same, large, dense, compact] = [is(1), is(2), is(3), is(4)];
            let rate = if dense { 1e12 } else { 1.1247 };
            let data = make(fit, rate, same, large);
            let encoding = if compact {
                Encoding::Compact
            } else {
                Encoding::Original
            };
            let profile = Profile::new(&data);
            for l in data.levels() {
                let plan = profile.plan(l, encoding);
                assert_eq!(plan.variable_color(), !(same && compact));
                assert_eq!(plan.normals8(), compact && !large);
                assert_eq!(plan.half_rate(), compact && !dense && fit == Fit::Scalar);

                let words = plan.encode(l);
                assert_eq!(plan.byte_len(), 4 * words.len());
                for i in 0..l.grid.cells() {
                    let c = l.grid.coords(i);
                    let Some(r) = decode(plan, l, &words, c) else {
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
                        let [a, b] = [r[4], orig[4]].map(f32::from_bits);
                        assert!((a / b - 1.).abs() <= 0.0005);
                    } else {
                        assert_eq!(r[4..fit.stride()], orig[4..]);
                    }
                }
            }
        }
    }

    #[test]
    fn preserve_extreme_scalar_rates() {
        for rate in [1e-6, 65536., 1e12] {
            let v = make(Fit::Scalar, rate, true, false);
            let l = &v.levels()[0];
            let plan = Profile::new(&v).plan(l, Encoding::Compact);
            assert!(!plan.half_rate());
            let record = decode(plan, l, &plan.encode(l), UVec3::ZERO).unwrap();
            assert_eq!(record[4], rate.to_bits());
        }
    }

    #[test]
    fn tags_are_fixed_file_values() {
        assert_eq!(Encoding::from_tag(0).unwrap(), Encoding::Original);
        assert_eq!(Encoding::from_tag(1).unwrap(), Encoding::Compact);
        assert_eq!(
            [Encoding::Original, Encoding::Compact].map(|e| e as u32),
            [0, 1]
        );
        for tag in [2, 4, 256, u32::MAX] {
            assert!(Encoding::from_tag(tag).is_err());
        }
    }
}

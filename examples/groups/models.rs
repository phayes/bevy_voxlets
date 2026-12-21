//! Fixed model pitches let the study change only the grouping. All fields
//! are in a common unit system where the finest input edge is one.
use anyhow::{Result, ensure};
use bevy_voxlets::{
    Fit, Grid, Level, Voxels,
    bake::aggregate::{self, Child, Mat4, Scene, UVec3, Vec3},
};
use half::f16;
use std::{collections::HashMap, path::Path};

pub fn cells(l: &Level) -> impl Iterator<Item = (UVec3, [u32; 6])> + '_ {
    (0..l.grid().cells()).filter_map(|i| {
        let c = l.grid().coords(i);
        let r = l.record(c)?;
        let mut data = [0; 6];
        data[..r.len()].copy_from_slice(r);
        Some((c, data))
    })
}
fn normalized(l: &Level, scale: f32) -> Result<Level> {
    let grid = Grid {
        edge: l.grid().edge / scale,
        lower: Vec3::ZERO,
        ..l.grid()
    };
    Ok(Level::pack(
        grid,
        l.fit(),
        cells(l).map(|(c, mut r)| {
            if l.fit() == Fit::Scalar {
                r[4] = (f32::from_bits(r[4]) * scale).to_bits();
            } else {
                let half = |v: u32| {
                    u32::from(f16::from_f32(f16::from_bits(v as u16).to_f32() * scale).to_bits())
                };
                r[4] = half(r[4]) | (half(r[4] >> 16) << 16);
                r[5] = half(r[5]);
            }
            (grid.index(c), r)
        }),
    )?)
}
fn industrial(pipe: bool) -> Result<Level> {
    let g = Grid {
        lower: Vec3::ZERO,
        edge: 1.,
        dims: UVec3::new(56, 64, 16),
    };
    let cells = (0..g.cells()).filter_map(|i| {
        let c = g.coords(i);
        let (x, y, z) = (c.x, c.y, c.z);
        let solid = if pipe {
            let r = (x % 28).abs_diff(14).pow(2) + z.abs_diff(8).pow(2);
            (20..=36).contains(&r) || (y % 24 < 3 && r <= 49)
        } else {
            (z == 7 && (x % 8 < 2 || y % 8 < 2)) || ((5..10).contains(&z) && !(2..54).contains(&x))
        };
        solid.then_some((
            i,
            [
                if pipe { 0x3355bb } else { 0xa18b64 },
                0x3c00,
                0x3c000000,
                0x3c000000,
                4f32.to_bits(),
                0,
            ],
        ))
    });
    Ok(Level::pack(g, Fit::Scalar, cells)?)
}
pub fn inputs(root: &Path, kind: &str) -> Result<Vec<Vec<Level>>> {
    let files = match kind {
        "industry" => return Ok(vec![vec![industrial(false)?], vec![industrial(true)?]]),
        "trees" => [("forest/linden", 2), ("forest/pine", 1)],
        "cards" => [("production/branch", 0), ("production/maple", 0)],
        _ => anyhow::bail!("unknown specimen"),
    };
    files
        .into_iter()
        .map(|(name, i)| {
            let a = Voxels::decode(&std::fs::read(root.join(format!("bakes/{name}.voxlets")))?)?;
            let base = a.levels()[i].grid();
            ensure!(base.dims.cmple(PITCH).all(), "model exceeds pitch");
            a.levels()[i..]
                .iter()
                .take(2)
                .map(|l| normalized(l, base.edge))
                .collect()
        })
        .collect()
}
pub fn calibrate(models: &[Vec<Level>], mode: &str) -> Result<Vec<Level>> {
    models
        .iter()
        .map(|lods| {
            let l = &lods[0];
            if mode == "exact" {
                return Ok(l.clone());
            }
            if mode == "native" {
                return Ok(lods[1].clone());
            }
            let n: u32 = match mode {
                "x2" => 2,
                "x4" => 4,
                "x8" => 8,
                _ => anyhow::bail!("unknown calibration"),
            };
            let mut grid = l.grid();
            for _ in 0..n.ilog2() {
                grid = voxlets_core::cluster_grid(grid);
            }
            Scene::new(&[Child {
                level: l,
                transform: Mat4::IDENTITY,
            }])?
            .bake(grid, l.fit(), n)
        })
        .collect()
}
pub const PITCH: UVec3 = UVec3::new(64, 64, 32);
#[derive(Clone, Copy)]
pub struct Placement {
    pub at: UVec3,
    pub id: usize,
}

pub fn layout(count: usize, stack: bool) -> (Vec<Placement>, Vec3) {
    let side = (count / if stack { 4 } else { 1 }).isqrt() as u32;
    let extent = UVec3::new(side, side, if stack { 4 } else { 1 }) * PITCH;
    let v = (0..count as u32)
        .map(|i| {
            let index = if stack { i / 4 } else { i };
            let z = if stack { i % 4 } else { 0 };
            let mut pos = UVec3::new(0, 0, z);
            // Morton order keeps each quartet and all larger groups local.
            for j in 0..4 {
                pos.x |= ((index >> (2 * j)) & 1) << j;
                pos.y |= ((index >> (2 * j + 1)) & 1) << j;
            }
            let mut seed = i.wrapping_mul(747796405).wrapping_add(2891336453);
            seed = (seed ^ (seed >> 16)).wrapping_mul(277803737);
            let at = pos * PITCH + UVec3::X * ((seed >> 18) & 1) * 8;
            Placement {
                at,
                id: ((seed >> 15) & 1) as usize,
            }
        })
        .collect();
    (v, extent.as_vec3() * 0.5)
}
pub struct Group {
    pub fields: Vec<Voxels>,
    pub draws: Vec<(usize, Vec3)>,
    pub bytes: usize,
}

// Each slot starts on a parent-cell boundary. Its independently calibrated
// cells can be concatenated without a second filtering pass. Level::pack
// rejects collisions. More general placements must use Scene::bake directly.
fn stitch(levels: &[Level], slots: &[Placement]) -> Result<(Level, Vec3)> {
    let edge = levels[0].grid().edge as u32;
    let lo = slots.iter().fold(UVec3::MAX, |lo, p| lo.min(p.at)) / edge;
    let hi = slots.iter().fold(UVec3::ZERO, |hi, p| {
        hi.max(p.at / edge + levels[p.id].grid().dims)
    });
    let grid = Grid {
        lower: Vec3::ZERO,
        edge: edge as f32,
        dims: ((hi - lo + 3) / 4) * 4,
    };
    grid.validate()?;
    let mut records = vec![];
    for p in slots {
        let l = &levels[p.id];
        ensure!(
            l.fit() == levels[0].fit() && l.grid().edge == grid.edge && p.at % edge == UVec3::ZERO
        );
        let base = p.at / edge - lo;
        records.extend(cells(l).map(|(c, r)| (grid.index(base + c), r)));
    }
    records.sort_unstable_by_key(|v| v.0);
    Ok((
        Level::pack(grid, levels[0].fit(), records)?,
        (lo * edge).as_vec3(),
    ))
}
pub fn group(levels: &[Level], slots: &[Placement], size: usize) -> Result<Group> {
    let mut fields = vec![];
    let mut draws = vec![];
    let mut ids = HashMap::new();
    let mut bytes = 0;
    for chunk in slots.chunks(size) {
        let (field, base) = if size == 1 {
            let slot = chunk[0];
            (levels[slot.id].clone(), slot.at.as_vec3())
        } else {
            stitch(levels, chunk)?
        };
        let a = aggregate::asset(field)?;
        let id = *ids.entry(a.source_hash()).or_insert_with(|| {
            let id = fields.len();
            bytes += a.levels()[0].byte_len() + 80;
            fields.push(a);
            id
        });
        draws.push((id, base));
    }
    Ok(Group {
        fields,
        draws,
        bytes,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_regions_match_joint_ray_bake() -> Result<()> {
        let levels = vec![vec![industrial(false)?], vec![industrial(true)?]];
        let slots = [
            Placement {
                at: UVec3::ZERO,
                id: 0,
            },
            Placement {
                at: UVec3::X * 64,
                id: 1,
            },
        ];
        let parts = calibrate(&levels, "x4")?;
        let merged = stitch(&parts, &slots)?.0;
        let children = slots.map(|s| Child {
            level: &levels[s.id][0],
            transform: Mat4::from_translation(s.at.as_vec3()),
        });
        let direct = Scene::new(&children)?.bake(merged.grid(), Fit::Scalar, 4)?;
        assert_eq!(direct, merged);
        Ok(())
    }
}

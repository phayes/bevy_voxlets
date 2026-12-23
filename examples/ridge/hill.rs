//! Solid heightfield tiles for the ridge. Every level samples the same
//! coloured surface. The voxel shell stops incident rays from above.
use super::*;
use half::f16;
use terrain::Surface;
use twox_hash::XxHash3_128;

const SIDE: usize = 64;
const STEP: f32 = 0.25;
const WIDTH: f32 = SIDE as f32 * STEP;

// Resample the original nonuniform terrain grid on a lattice shared by
// the mesh, the three voxel levels, and both sides of every tile seam.
fn sample(ground: &Surface, x: f32, s: f32) -> (Vec3, Vec3) {
    const ROW: usize = terrain::GROUND_STEPS as usize + 1;
    let p = &ground.positions;
    let find = |pos: f32, coord: &dyn Fn(usize) -> f32| {
        let (mut low, mut high) = (0, ROW - 1);
        while low + 1 < high {
            let mid = (low + high) / 2;
            if coord(mid) < pos {
                low = mid;
            } else {
                high = mid;
            }
        }
        (low, (pos - coord(low)) / (coord(high) - coord(low)))
    };
    let (i, u) = find(x, &|i| p[i][0]);
    let (j, v) = find(s, &|j| -p[j * ROW][2]);
    let a = i + j * ROW;
    let point = |k: usize| {
        Vec4::from_array(ground.colors[k])
            .truncate()
            .extend(p[k][1])
    };
    let c = if u + v <= 1. {
        point(a) * (1. - u - v) + point(a + 1) * u + point(a + ROW) * v
    } else {
        point(a + ROW + 1) * (u + v - 1.) + point(a + 1) * (1. - v) + point(a + ROW) * (1. - u)
    };
    (Vec3::new(x, c.w, -s), c.truncate())
}

fn tile(ground: &Surface, x: f32, s: f32) -> Surface {
    let mut data = Surface::default();
    let row = (SIDE + 1) as u32;
    for j in 0..=SIDE {
        for i in 0..=SIDE {
            let (p, c) = sample(ground, x + STEP * i as f32, s + STEP * j as f32);
            data.add(p, c);
            if i < SIDE && j < SIDE {
                let k = i as u32 + row * j as u32;
                data.indices
                    .extend([k, k + 1, k + row, k + 1, k + row + 1, k + row]);
            }
        }
    }
    // A narrow skirt under the mesh also closes seams against a neighbour
    // whose coarser, independently fading surface has a lower top.
    for (start, stride) in [
        (0, 1),
        (SIDE, SIDE + 1),
        (0, SIDE + 1),
        (SIDE * (SIDE + 1), 1),
    ] {
        for i in 0..=SIDE {
            let idx = start + i * stride;
            let p = Vec3::from_array(data.positions[idx]);
            let c = Vec4::from_array(data.colors[idx]).truncate();
            let k = data.positions.len() as u32;
            data.add(p, c);
            data.add(p - 2. * Vec3::Y, c);
            if i > 0 {
                data.indices.extend([k - 2, k - 1, k, k, k - 1, k + 1]);
            }
        }
    }
    data
}

fn record(color: Vec3, n: Vec3, h: f32) -> [u32; 6] {
    // Cholesky factor of n n^T plus a small positive diagonal. This is
    // a smooth solid surface, with far less normal spread than foliage.
    let d = n * n + 0.0001;
    let a = d.x.sqrt();
    let b = n.x * n.y / a;
    let c = n.x * n.z / a;
    let e = (d.y - b * b).max(1e-6).sqrt();
    let f = (n.y * n.z - c * b) / e;
    let g = (d.z - c * c - f * f).max(1e-6).sqrt();
    let halves = |x: f32, y: f32| {
        u32::from(f16::from_f32(x).to_bits()) | (u32::from(f16::from_f32(y).to_bits()) << 16)
    };
    let rgb = (color * 255.).round().as_uvec3();
    [
        rgb.x | (rgb.y << 8) | (rgb.z << 16),
        halves(a, b),
        halves(c, e),
        halves(f, g),
        (16. / h).to_bits(),
        0,
    ]
}

fn field(mesh: &Surface) -> Result<Voxels> {
    let (min, max) = mesh.positions.iter().map(|p| Vec3::from_array(*p)).fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(a, b), p| (a.min(p), b.max(p)),
    );
    let mut grid = Grid {
        edge: STEP,
        lower: min.with_y(min.y.floor() - 1.),
        dims: UVec3::new(
            SIDE as u32,
            4 * ((max.y.ceil() - min.y.floor()) as u32 + 2),
            SIDE as u32,
        ),
    };
    let mut levels = vec![];
    for stride in [1, 2, 4] {
        let size = SIDE / stride;
        let mut cells = Vec::with_capacity(size * size * 3);
        for j in 0..size {
            for i in 0..size {
                let a = (i + j * (SIDE + 1)) * stride;
                let b = a + stride * (SIDE + 1);
                let ids = [a, a + stride, b, b + stride];
                let [y0, y1, y2, y3] = ids.map(|k| mesh.positions[k][1]);
                let albedo = ids
                    .into_iter()
                    .map(|k| Vec4::from_array(mesh.colors[k]).truncate())
                    .sum::<Vec3>()
                    * 0.25;
                let n = Vec3::new(y0 + y2 - y1 - y3, 2. * grid.edge, y2 + y3 - y0 - y1).normalize();
                let value = record(albedo, n, grid.edge);
                let top = (((y0 + y1 + y2 + y3) * 0.25 - grid.lower.y) / grid.edge).round() as u32;
                let low = ((y0.min(y1).min(y2).min(y3) - grid.lower.y) / grid.edge).floor() as u32;
                for y in low.saturating_sub(2)..top {
                    let index = grid.index(UVec3::new(i as u32, y, (size - 1 - j) as u32));
                    cells.push((index, value));
                }
            }
        }
        cells.sort_unstable_by_key(|c| c.0);
        levels.push(Level::pack(grid, Fit::Scalar, cells)?);
        grid = voxlets_core::cluster_grid(grid);
    }
    let mut hash = XxHash3_128::new();
    hash.write(b"ridge-terrain-v1");
    hash.write(bytemuck::cast_slice(&mesh.positions));
    hash.write(bytemuck::cast_slice(&mesh.colors));
    Ok(Voxels::exact(hash.finish_128().to_be_bytes(), levels)?)
}

pub fn spawn(w: &mut World, camera: Entity, ground: &Surface) -> Result<()> {
    let mat = fields::material(w, Color::WHITE);
    for row in 0..14 {
        for col in -10..10 {
            let patch = tile(ground, WIDTH * col as f32, WIDTH * row as f32 - 8.);
            let data = field(&patch)?;
            fields::patch(w, camera, Kind::Hill, patch.mesh(), &mat, data);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjoining_tiles_share_mesh_edges_and_have_solid_columns_at_every_level() {
        let [ground, ..] = terrain::surfaces();
        let a = tile(&ground, -WIDTH, 8.);
        let b = tile(&ground, 0., 8.);
        for j in 0..=SIDE {
            let i = j * (SIDE + 1);
            assert_eq!(a.positions[i + SIDE], b.positions[i]);
            assert_eq!(a.colors[i + SIDE], b.colors[i]);
        }
        let field = field(&a).unwrap();
        assert_eq!(field.levels().len(), 3);
        for level in field.levels() {
            let grid = level.grid();
            for z in 0..grid.dims.z {
                for x in 0..grid.dims.x {
                    let tau = (0..grid.dims.y)
                        .filter_map(|y| level.record(UVec3::new(x, y, z)))
                        .map(|r| f32::from_bits(r[4]) * grid.edge)
                        .sum::<f32>();
                    assert!(tau >= 16., "open column at {x}, {z}");
                }
            }
        }
    }
}

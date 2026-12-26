//! Mark where a ray could hit voxels so the baker can skip empty space.
//!
//! A bounds record encloses whole occupied cells, including their edges. Reuse one
//! record for every placement of the same voxel field.
use crate::voxels::{Grid, Level};
use glam::{UVec3, Vec3};

/// Largest allowed value of [`Shape::slabs`].
pub const MAX_SLABS: usize = NORMALS.len();

// Keep these directions in the same order as NORMALS in paint.wesl.
const NORMALS: [Vec3; 10] = [
    Vec3::new(1., 0., 1.),
    Vec3::new(1., 0., -1.),
    Vec3::new(1., 1., 0.),
    Vec3::new(1., -1., 0.),
    Vec3::new(0., 1., 1.),
    Vec3::new(0., 1., -1.),
    Vec3::new(1., 1., 1.),
    Vec3::new(1., -1., 1.),
    Vec3::new(1., 1., -1.),
    Vec3::new(1., -1., -1.),
];

/// How closely the bounds follow the occupied cells.
///
/// Start with the default single box. Add diagonal cuts or smaller boxes if it
/// contains a lot of empty space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    /// Number of pairs of parallel planes that trim the box, up to [`MAX_SLABS`].
    /// Use 2 to trim vertical edges, 6 for all edges or 10 to trim corners too.
    pub slabs: usize,
    /// Number of horizontal slices to fit with separate boxes, up to one per cell
    /// layer. Empty slices are skipped. Zero disables slicing.
    pub boxes: u32,
}

/// Encloses the occupied cells of one level. Returns `None` if all cells are empty.
///
/// Append the returned pairs to `Resident::levels`. Use [`with_record`]
/// to store the first pair's index in the coarsest level's entry.
///
/// # Panics
///
/// Panics if `shape.slabs` exceeds [`MAX_SLABS`].
pub fn record(level: &Level, shape: Shape) -> Option<Vec<[u32; 2]>> {
    record_cells(level.grid(), &level.occupied_cells(), shape)
}

/// Pass the indices of occupied cells within `grid`. Returns the same pairs as
/// [`record`], or `None` for an empty list.
///
/// # Panics
///
/// Panics when `shape.slabs` is greater than [`MAX_SLABS`].
pub fn record_cells(grid: Grid, cells: &[UVec3], shape: Shape) -> Option<Vec<[u32; 2]>> {
    assert!(shape.slabs <= MAX_SLABS, "too many slabs");
    let (lo, hi) = extent(cells.iter().copied())?;

    // Divide the height into slices and fit a box to each nonempty slice.
    let height = hi.y - lo.y;
    let count = shape.boxes.min(height);
    let boxes: Vec<_> = (0..count)
        .filter_map(|i| {
            let split = |i| lo.y + (u64::from(height) * i / u64::from(count)) as u32;
            let layers = split(u64::from(i))..split(u64::from(i) + 1);
            extent(cells.iter().copied().filter(|c| layers.contains(&c.y)))
        })
        .collect();

    // Match the ray tracer's order of operations so face positions round identically.
    let pair = |a: f32, b: f32| [a.to_bits(), b.to_bits()];
    let faces = |(a, b): (UVec3, UVec3)| {
        let (a, b) = (a.as_vec3() * grid.edge, b.as_vec3() * grid.edge);
        [pair(a.x, b.x), pair(a.y, b.y), pair(a.z, b.z)]
    };
    let mut out = vec![[shape.slabs as u32, boxes.len() as u32]];
    out.extend(faces((lo, hi)));
    for normal in &NORMALS[..shape.slabs] {
        let radius = 0.5 * normal.abs().element_sum();
        let (mut a, mut b) = (f32::INFINITY, f32::NEG_INFINITY);
        for c in cells {
            let centre = (c.as_vec3() + 0.5).dot(*normal);
            a = a.min(centre - radius);
            b = b.max(centre + radius);
        }
        out.push(pair(a * grid.edge, b * grid.edge));
    }
    out.extend(boxes.into_iter().flat_map(faces));
    Some(out)
}

/// Use this when you know only the box around the occupied cells. Pass its outer
/// corners in the same coordinates as `grid.lower`. Both must lie on cell boundaries.
/// Returns the same format as [`record`] with the default shape.
pub fn record_box(grid: Grid, low: Vec3, high: Vec3) -> Vec<[u32; 2]> {
    // Recover integer cell indices first to match the ray tracer's rounding.
    let cell = |p: Vec3| ((p - grid.lower) / grid.edge).round() * grid.edge;
    let (a, b) = (cell(low).to_array(), cell(high).to_array());
    let faces = [0, 1, 2].map(|k| [a[k].to_bits(), b[k].to_bits()]);
    [[0; 2]].into_iter().chain(faces).collect()
}

/// Returns the second word of the coarsest level's entry. Keep the existing
/// relative mip shift when adding a bounds index.
///
/// Count `index` in pairs from the start of the levels buffer. Use zero
/// when the field has no bounds record.
///
/// # Panics
///
/// Panics if `shift` is at least 32 or `index` needs more than 27 bits.
pub fn with_record(shift: u32, index: usize) -> u32 {
    assert!(shift < 32 && index < 1 << 27, "bounds record out of range");
    shift | (index as u32) << 5
}

// Include the lowest cell and stop one past the highest cell on each axis.
fn extent(cells: impl Iterator<Item = UVec3>) -> Option<(UVec3, UVec3)> {
    cells
        .map(|c| (c, c + 1))
        .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxels::Fit;

    fn field(cells: &[UVec3]) -> Level {
        let grid = Grid {
            lower: Vec3::new(-3., 1., 7.),
            edge: 0.5,
            dims: UVec3::splat(8),
        };
        let mut ids: Vec<_> = cells.iter().map(|&c| grid.index(c)).collect();
        ids.sort_unstable();
        let cell = [0xff, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0];
        Level::pack(grid, Fit::Scalar, ids.into_iter().map(|i| (i, cell))).unwrap()
    }
    fn floats(record: &[[u32; 2]]) -> Vec<[f32; 2]> {
        record.iter().map(|p| p.map(f32::from_bits)).collect()
    }

    #[test]
    fn records_enclose_whole_cells() {
        // Separate the cells along X and Y while keeping Z fixed.
        let level = field(&[UVec3::new(1, 0, 2), UVec3::new(5, 6, 2)]);
        let r = record(&level, Shape { slabs: 4, boxes: 2 }).unwrap();
        assert_eq!(r[0], [4, 2]);
        let v = floats(&r[1..]);
        assert_eq!(v[..3], [[0.5, 3.], [0., 3.5], [1., 1.5]]);
        // Check the ranges of x + z, x - z, x + y and x - y for cells of size 0.5.
        assert_eq!(v[3..7], [[1.5, 4.5], [-1., 2.], [0.5, 6.5], [-1., 1.]]);
        // Each slice holds one cell. Its box should touch all six faces.
        assert_eq!(v[7..10], [[0.5, 1.], [0., 0.5], [1., 1.5]]);
        assert_eq!(v[10..], [[2.5, 3.], [3., 3.5], [1., 1.5]]);
    }

    #[test]
    fn empty_layers_and_empty_fields_add_no_boxes() {
        let level = field(&[UVec3::new(3, 1, 3), UVec3::new(3, 7, 3)]);
        let shape = Shape {
            slabs: 0,
            boxes: 64,
        };
        let r = record(&level, shape).unwrap();
        assert_eq!((r[0], r.len()), ([0, 2], 1 + 3 + 6));
        assert!(record(&field(&[]), shape).is_none());
    }

    #[test]
    fn a_box_gives_the_same_bounds_as_its_cells() {
        // A width of 0.1 exposes differences in floating-point rounding.
        let grid = Grid {
            lower: Vec3::new(-3.3, 1.7, 7.1),
            edge: 0.1,
            dims: UVec3::splat(64),
        };
        let cells = [UVec3::new(3, 60, 7), UVec3::new(41, 11, 63)];
        let corner = |c: UVec3| grid.lower + c.as_vec3() * grid.edge;
        let (low, high) = (corner(UVec3::new(3, 11, 7)), corner(UVec3::new(42, 61, 64)));
        let expected = record_cells(grid, &cells, Shape::default()).unwrap();
        assert_eq!(record_box(grid, low, high), expected);
    }

    #[test]
    fn very_tall_fields_keep_their_top_layer() {
        let grid = Grid {
            lower: Vec3::ZERO,
            edge: 1.,
            dims: UVec3::new(4, 65536, 4),
        };
        let cell = [0xff, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0];
        let ends = [UVec3::ZERO, UVec3::new(3, 65535, 3)].map(|c| (grid.index(c), cell));
        let level = Level::pack(grid, Fit::Scalar, ends).unwrap();
        let shape = Shape {
            slabs: 0,
            boxes: 65536,
        };
        let r = record(&level, shape).unwrap();
        assert_eq!(r[0], [0, 2]);
        assert_eq!(floats(&r[7..]), [[3., 4.], [65535., 65536.], [3., 4.]]);
    }

    #[test]
    fn list_entries_keep_their_mip_shift() {
        assert_eq!(with_record(3, 0), 3);
        assert_eq!(with_record(3, 9), 3 + 9 * 32);
    }
}

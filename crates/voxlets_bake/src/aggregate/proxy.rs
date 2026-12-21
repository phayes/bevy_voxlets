//! Direct child-to-mesh experiments. The only persistent payload is ordinary
//! indexed geometry and a packed material map. No parent voxel asset is read.
use super::{Placed, Scene, Scratch};
use crate::accel::{self, Bounds, Node};
use anyhow::{Result, ensure};
use glam::{IVec2, Mat3, UVec2, UVec3, Vec2, Vec3};
use rayon::prelude::*;

mod nets;
mod project;
mod simplify;
mod trace;
pub use project::{Error, Reference, Views};
pub use simplify::{Edit, Optimization, Optimized};
use trace::{Index, Ray, Sources};

#[cfg(test)]
mod tests;

/// All vertices are in the tile frame, in projection units. Index triples
/// have outward winding in this frame, independent of world handedness.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geometry {
    points: Vec<Vec3>,
    faces: Vec<[u32; 3]>,
}

impl Geometry {
    pub fn positions(&self) -> &[Vec3] {
        &self.points
    }
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.faces
    }
    fn triangle(&self, id: usize) -> [Vec3; 3] {
        self.faces[id].map(|v| self.points[v as usize])
    }
    fn index(&self) -> Index {
        Index::new(
            self.faces
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let [a, b, c] = self.triangle(i);
                    (Bounds(a.min(b).min(c), a.max(b).max(c)), i as u32)
                })
                .collect(),
        )
    }
}

/// Tile coordinates use a shared orthonormal frame and a uniform XY pitch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projection {
    /// Location of the lower corner of global texel (0, 0) at height zero.
    pub origin: Vec3,
    /// Orthonormal U, V and height axes. Either handedness is accepted.
    pub axes: Mat3,
    pub edge: f32,
    pub depth: f32,
}

/// Half-open range in a common grid shared across adjacent tiles.
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub first: IVec2,
    pub size: UVec2,
}

fn validate(proj: Projection, tile: Tile, n: u32) -> Result<()> {
    ensure!(
        proj.origin.is_finite()
            && proj.axes.is_finite()
            && (proj.axes.transpose() * proj.axes).abs_diff_eq(Mat3::IDENTITY, 1e-5)
            && proj.edge.is_finite()
            && proj.edge > 0.
            && proj.depth.is_finite()
            && proj.depth > 0.,
        "expected finite orthonormal axes, positive texel size and depth"
    );
    ensure!((1..=32).contains(&n), "expected 1..=32 strata per axis");
    ensure!(
        tile.size.min_element() > 0
            && tile.size.max_element() <= 16384
            && u64::from(tile.size.x) * u64::from(tile.size.y)
                <= u64::from(voxlets_core::MAX_CELLS),
        "invalid tile size"
    );

    // Global sample positions must be able to distinguish the strata
    // and the shared border. Reject integer overflow before conversion.
    for (first, len) in tile.first.to_array().into_iter().zip(tile.size.to_array()) {
        let end = i64::from(first) + i64::from(len) + 1;
        ensure!(
            (i64::from(first) - 1).abs().max(end.abs()) * i64::from(n) < (1 << 22),
            "rebase the projection to preserve stratified positions"
        );
    }
    Ok(())
}

// SGGX is symmetric under n -> -n. Fold the principal axis into the upper
// hemisphere and store its octahedral diamond as a rotated square (6+6 bits).
// The remaining four bits store the deviation from a single planar normal.
fn encode_axis(m: Mat3) -> u32 {
    let mut axis = m.x_axis;
    for v in [m.y_axis, m.z_axis] {
        if v.length_squared() > axis.length_squared() {
            axis = v;
        }
    }
    for _ in 0..12 {
        axis = (m * axis).normalize_or_zero();
    }
    if axis.z < 0. {
        axis = -axis;
    }
    let spread = (1.5 * (1. - axis.dot(m * axis))).clamp(0., 1.);
    let n = axis / axis.abs().element_sum().max(1e-10);
    let q = |v: f32| ((0.5 * v + 0.5).clamp(0., 1.) * 63.).round() as u32;
    q(n.x + n.y) | (q(n.x - n.y) << 6) | (((spread * 15.).round() as u32) << 12)
}
fn decode_axis(word: u32) -> (Vec3, f32) {
    let a = (word & 63) as f32 / 63. - 0.5;
    let b = ((word >> 6) & 63) as f32 / 63. - 0.5;
    let (x, y) = (a + b, a - b);
    (
        Vec3::new(x, y, (1. - x.abs() - y.abs()).max(0.)).normalize(),
        (word >> 12) as f32 / 15.,
    )
}

#[derive(Clone, Debug)]
pub struct Proxy {
    projection: Projection,
    tile: Tile,
    geometry: Geometry,
    chart_side: u32,
    oblique: bool,
    data: Vec<[u32; 2]>,
}
impl Proxy {
    pub fn projection(&self) -> Projection {
        self.projection
    }
    pub fn tile(&self) -> Tile {
        self.tile
    }
    pub fn chart_side(&self) -> u32 {
        self.chart_side
    }
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }
    /// Linear RGB8, coverage8, reserved16, principal axis12 and spread4.
    pub fn texels(&self) -> &[[u32; 2]] {
        &self.data
    }
    /// Tight CPU payload. GPU uploads include draw metadata and row padding.
    pub fn byte_len(&self) -> usize {
        size_of_val(self.geometry.positions())
            + size_of_val(self.geometry.triangles())
            + size_of_val(self.texels())
    }
    fn sample(&self, face: usize, st: Vec2) -> [u32; 2] {
        let side = self.chart_side;
        let p = (st * side as f32).as_uvec2();
        let y = p.y.min(side - 1);
        let id = face as u32 * chart_len(side) + y * (2 * side + 1 - y) / 2 + p.x.min(side - 1 - y);
        self.data[id as usize]
    }
}

fn chart_len(side: u32) -> u32 {
    side * (side + 1) / 2
}

/// Sampling for the transient support mask and relightable triangle charts.
#[derive(Clone, Copy, Debug)]
pub struct Nets {
    /// Pitch in planar texels. The vertical pitch is adjusted to fit depth.
    pub stride: u32,
    /// Per-axis sample count over a support cell face.
    pub strata: u32,
    /// Minimum mean blocked fraction across the three principal axes.
    pub threshold: f32,
    /// Number of rows in each triangular texture chart.
    pub chart_side: u32,
    /// Fit the normal direction and four oblique directions when enabled.
    pub oblique: bool,
}

fn extent(proj: Projection, tile: Tile) -> Vec3 {
    (tile.size.as_vec2() * proj.edge).extend(proj.depth)
}
fn origin(proj: Projection, tile: Tile) -> Vec3 {
    proj.origin + proj.axes * (tile.first.as_vec2() * proj.edge).extend(0.)
}
fn cells(proj: Projection, tile: Tile, stride: u32) -> Result<UVec2> {
    ensure!(
        stride > 0 && tile.size % stride == UVec2::ZERO,
        "stride must divide the tile"
    );
    let a = origin(proj, tile);
    let b = extent(proj, tile);
    ensure!(
        a.is_finite() && (a.abs() + proj.axes.abs() * b).is_finite() && b.min_element() > 0.,
        "invalid proxy extent"
    );
    Ok(tile.size / stride)
}

impl Scene<'_> {
    /// Use only a temporary mask for topology. Fit appearance through the
    /// original child fields, clipped to the interval owned by each entry.
    pub fn bake_nets(&self, projection: Projection, tile: Tile, settings: Nets) -> Result<Proxy> {
        validate(projection, tile, settings.strata)?;
        let size = cells(projection, tile, settings.stride)?;
        ensure!(
            (1..=64).contains(&settings.chart_side)
                && settings.threshold.is_finite()
                && (0.0..1.).contains(&settings.threshold),
            "invalid chart size or occupancy threshold"
        );
        let sources = Sources::new(self, projection, tile);
        let geometry = nets::extract(&sources, size, settings)?;
        sources.fit(geometry, settings.chart_side, settings.oblique)
    }
}

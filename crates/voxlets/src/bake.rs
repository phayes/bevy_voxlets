//! Bake reusable, object-space voxel LODs from indexed geometry.
//! Both backends use the same input, candidate cells, sampling sequence and asset format.
mod accel;
mod cpu;
mod keep;
mod options;
pub use keep::KeepFilled;
pub use options::{BakeOptions, BakePlan, BakeTags, TagOptions};
#[cfg(feature = "gpu")]
mod gpu;
pub use crate::{Fit, Grid, Level, MAX_LEVELS, Voxels, encoding::Profile};
pub use accel::Prepared;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
#[cfg(feature = "gpu")]
pub use gpu::{
    GpuBake, GpuBaker, GpuInput, GpuLevel, GpuMaterial, GpuMesh, GpuScene, GpuVoxels, Readback,
    VoxelCopy, wait_for,
};
pub use lodlets_core::Vertex;
use twox_hash::XxHash3_128;

#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Texel {
    /// Linear RGB and straight alpha, all in `[0, 1]`.
    pub rgba: Vec4,
    /// Decoded tangent space normal. Zero disables perturbation.
    pub normal: Vec3,
    _pad: f32,
}
impl Texel {
    pub fn new(rgba: Vec4, normal: Vec3) -> Self {
        Self {
            rgba,
            normal,
            _pad: 0.,
        }
    }
}
/// How to sample a texture outside the range 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
#[repr(u32)]
pub enum Wrap {
    /// Extend the nearest edge pixel.
    #[default]
    Clamp = 0,
    /// Tile the image.
    Repeat = 1,
    /// Tile the image, flipping every other copy.
    Mirror = 2,
}
impl Wrap {
    /// Maps a pixel index, including a negative one, into `0..size`.
    /// Pass a positive side length in pixels. For [`Wrap::Mirror`], twice that length
    /// must fit in an `i32`. A zero size panics in every mode.
    pub fn index(self, index: i32, size: i32) -> i32 {
        match self {
            Self::Clamp => index.clamp(0, size - 1),
            Self::Repeat => index.rem_euclid(size),
            Self::Mirror => {
                let k = index.rem_euclid(2 * size);
                k.min(2 * size - 1 - k)
            }
        }
    }
    /// Clamps a texture coordinate or wraps it to one repeat period. A mirrored
    /// period spans two copies so [`Self::index`] can tell which half to flip.
    pub(crate) fn place(self, uv: f32) -> f32 {
        match self {
            Self::Clamp => uv.clamp(0., 1.),
            Self::Repeat => uv - uv.floor(),
            Self::Mirror => uv - 2. * (0.5 * uv).floor(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Material {
    pub width: u32,
    pub height: u32,
    /// Provide the mip appropriate for this specimen or bake scale.
    pub texels: Vec<Texel>,
    /// Pixels with alpha below this value leave holes. Use a finite, nonnegative value.
    /// Zero keeps every pixel and values above 1 hide everything.
    pub cutoff: f32,
    pub bilinear: bool,
    /// Show both sides of each triangle. The front has anticlockwise corners before
    /// placement and stays the front even if you mirror the mesh.
    pub double_sided: bool,
    /// Horizontal and vertical wrap modes, in that order.
    pub wrap: [Wrap; 2],
}
impl Material {
    /// Constant linear RGB, two-sided geometry and no alpha rejection.
    pub fn opaque(color: Vec3) -> Self {
        Self {
            width: 1,
            height: 1,
            texels: vec![Texel::new(color.extend(1.), Vec3::ZERO)],
            cutoff: 0.,
            bilinear: false,
            double_sided: true,
            wrap: [Wrap::Clamp; 2],
        }
    }
}

/// Maximum value of each linear RGB channel in a vertex colour or placement tint.
pub const MAX_COLOR: f32 = 65408.;

/// Returns true if all three channels are in the inclusive range 0 to [`MAX_COLOR`].
pub fn valid_color(color: Vec3) -> bool {
    // The range checks also reject NaN.
    color.cmpge(Vec3::ZERO).all() && color.cmple(Vec3::splat(MAX_COLOR)).all()
}

pub struct Mesh {
    pub vertices: Vec<Vertex>,
    /// Supply one linear RGB multiplier per vertex, or leave empty for no vertex colours.
    /// Each channel must be between 0 and [`MAX_COLOR`]. Values
    /// above 1 brighten the material. Only the final colour is capped at 1 per channel.
    pub colors: Vec<Vec3>,
    pub faces: Vec<[u32; 3]>,
    pub material: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub mesh: usize,
    pub transform: Mat4,
    /// Optional linear RGB tint for this copy. Each channel must be between 0 and [`MAX_COLOR`]
    /// and may exceed 1 to brighten the surface. The baker multiplies the material, vertex
    /// and placement colours before capping each channel at 1.
    pub color: Option<Vec3>,
}
/// A set of meshes with indexed materials and object-space placements.
/// Mesh and material names have no meaning to the baker. Use [`BakeTags`]
/// to apply project-specific inclusion and fitting rules.
pub struct Source {
    pub materials: Vec<Material>,
    pub meshes: Vec<Mesh>,
    pub placements: Vec<Placement>,
}
impl Source {
    pub fn single(vertices: Vec<Vertex>, faces: Vec<[u32; 3]>, material: Material) -> Self {
        Self {
            materials: vec![material],
            meshes: vec![Mesh {
                vertices,
                colors: vec![],
                faces,
                material: 0,
            }],
            placements: vec![Placement {
                mesh: 0,
                transform: Mat4::IDENTITY,
                color: None,
            }],
        }
    }
    pub fn prepare(&self) -> Result<Prepared> {
        Prepared::build(self, None)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub fit: Fit,
    /// Strata per axis. Each cell receives 3 × samples² rays.
    pub samples: u32,
    pub seed: u32,
    /// Whether to make every voxel opaque and leave out some of the thin ones, chosen at random.
    /// This draws faster, takes less space and flickers less, but looks coarser up close.
    /// A thin object that is only a few voxels wide can disappear.
    pub solid: bool,
    /// Protects voxels from random removal based on how much of each voxel is covered.
    /// Lower shares keep more voxels. Has no effect when [`Self::solid`] is false.
    pub keep_filled: KeepFilled,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            fit: Fit::Scalar,
            samples: 8,
            seed: 1,
            solid: false,
            keep_filled: KeepFilled::default(),
        }
    }
}
impl Settings {
    fn validate(self, grid: Grid) -> Result<()> {
        grid.validate()?;
        ensure!(
            (1..=32).contains(&self.samples),
            "samples must be in 1..=32"
        );
        ensure!(
            self.keep_filled.is_valid(),
            "the shares of keep_filled must be from 0 to 1"
        );
        if self.fit == Fit::Directional {
            let peak = (2. * (self.samples * self.samples) as f32).ln() / grid.edge;
            ensure!(peak <= 65504., "extinction would overflow half precision");
        }
        Ok(())
    }

    /// Returns the seed that decides which cells of a solid grid stay. It depends on the grid's
    /// position and cell size, so similar parts don't all lose the same cells.
    fn solid_seed(self, grid: Grid) -> u32 {
        let mut key = XxHash3_128::new();
        key.write(&self.seed.to_le_bytes());
        for value in [grid.edge, grid.lower.x, grid.lower.y, grid.lower.z] {
            key.write(&value.to_le_bytes());
        }
        key.finish_128() as u32
    }
}

fn validate_edges(edges: &[f32]) -> Result<()> {
    ensure!(
        !edges.is_empty()
            && edges.len() <= crate::MAX_LEVELS
            && edges.iter().all(|e| e.is_finite() && *e > 0.)
            && edges.windows(2).all(|w| w[0] * 2. == w[1]),
        "expected mip sizes with each edge exactly twice the preceding edge"
    );
    Ok(())
}

/// Covers the model with voxels of width `edge` in model units. Invalid widths and
/// grids with too many cells return an error.
fn grid_over(accel::Bounds(low, high): accel::Bounds, edge: f32) -> Result<Grid> {
    ensure!(
        edge.is_finite() && edge > 0.,
        "a voxel must have a positive width, not {edge}"
    );

    // Allow half a cell below the lowest corner and round up to blocks of four cells.
    let cells = 4. * (((high - low) / edge + 0.5) / 4.).floor() + 4.;
    let [x, y, z] = cells.to_array();
    ensure!(
        !cells.is_finite() || cells.as_dvec3().element_product() <= f64::from(crate::MAX_CELLS),
        "voxels {edge} wide need a grid of about {x} × {y} × {z}, and a grid can have at most \
         {} voxels. Use wider voxels or a smaller model",
        crate::MAX_CELLS
    );
    Ok(Grid::covering(low, high, edge)?)
}

/// Builds aligned grids from finest to coarsest. Rejects an empty list, too many levels
/// or widths that fail to double at each step.
fn aligned_grids(bounds: accel::Bounds, edges: &[f32]) -> Result<Vec<Grid>> {
    validate_edges(edges)?;
    let finest = grid_over(bounds, edges[0])?;
    let grids = std::iter::successors(Some(finest), |g| Some(crate::cluster_grid(*g)));
    Ok(grids.take(edges.len()).collect())
}

impl Prepared {
    pub fn grid(&self, edge: f32) -> Result<Grid> {
        grid_over(self.placed.bounds, edge)
    }
    pub fn bake(&self, edges: &[f32], settings: Settings) -> Result<Voxels> {
        // Sample the original triangles at every size. Only the grids depend on each other.
        let levels = aligned_grids(self.placed.bounds, edges)?
            .into_iter()
            .map(|grid| self.cpu_level(grid, settings))
            .collect::<Result<Vec<_>>>()?;
        Ok(Voxels::new(self.source_key(edges, settings), levels)?)
    }
    fn source_key(&self, edges: &[f32], s: Settings) -> [u8; 16] {
        let mut key = XxHash3_128::new();
        key.write(b"bevy_voxlets/bake/4");
        key.write(&self.hash);
        for word in [s.fit as u32, s.samples, s.seed, s.solid.into()]
            .into_iter()
            .chain(s.keep_filled.limits().map(f32::to_bits))
            .chain(edges.iter().map(|e| e.to_bits()))
        {
            key.write(&word.to_le_bytes());
        }
        key.finish_128().to_be_bytes()
    }
    fn pack(grid: Grid, s: Settings, ids: &[u32], cells: &[cpu::Cell]) -> Result<Level> {
        ensure!(ids.len() == cells.len(), "incomplete bake result");
        let seed = s.solid_seed(grid);
        let cells = ids.iter().zip(cells).map(|(&id, &cell)| {
            let record = match s.solid {
                true => cpu::solid(grid, s.fit, seed, id, cell),
                false => cell.record,
            };
            (id, record)
        });
        let filled = cells.filter(|(_, w)| w[4] != 0 || w[5] != 0);
        Ok(Level::pack(grid, s.fit, filled)?)
    }
}

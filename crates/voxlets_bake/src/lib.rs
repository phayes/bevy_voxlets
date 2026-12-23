//! Bake reusable, object-space voxel LODs from indexed geometry.
//! Both backends use the same input, candidate cells, sampling sequence and asset format.
mod accel;
#[cfg(feature = "aggregate-study")]
pub mod aggregate;
mod cpu;
mod options;
pub use options::{BakeOptions, BakePlan, BakeTags, TagOptions};
#[cfg(feature = "gpu")]
mod gpu;
pub use accel::Prepared;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
#[cfg(feature = "gpu")]
pub use gpu::{GpuBaker, Readback};
use twox_hash::XxHash3_128;
pub use voxlets_core::{Fit, Grid, Level, MAX_LEVELS, Voxels};

#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub position: Vec3,
    pub uv: Vec2,
    /// Zero selects the geometric normal.
    pub normal: Vec3,
    pub tangent: Vec4,
}
impl Vertex {
    pub fn at(position: Vec3) -> Self {
        Self {
            position,
            ..Default::default()
        }
    }
}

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
/// What a texture shows at positions outside 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Wrap {
    /// The nearest edge pixel.
    #[default]
    Clamp = 0,
    /// The same picture again.
    Repeat = 1,
    /// The picture again, with every other copy reversed.
    Mirror = 2,
}
impl Wrap {
    /// Returns the pixel shown at `index` along a side that is `size` pixels long.
    /// `size` must be positive.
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
    /// Moves a texture position to the first copy of the picture.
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
    /// Texels with less alpha than this are holes. Values above 1 hide everything.
    pub cutoff: f32,
    pub bilinear: bool,
    /// Show the back of each triangle too. The front is the side where its corners
    /// run anticlockwise, and mirroring a placement doesn't swap the two.
    pub double_sided: bool,
    /// What texture positions outside 0 to 1 show, across and down.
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

pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub faces: Vec<[u32; 3]>,
    pub material: usize,
}
#[derive(Clone, Copy)]
pub struct Placement {
    pub mesh: usize,
    pub transform: Mat4,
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
                faces,
                material: 0,
            }],
            placements: vec![Placement {
                mesh: 0,
                transform: Mat4::IDENTITY,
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
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            fit: Fit::Scalar,
            samples: 8,
            seed: 1,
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
        if self.fit == Fit::Directional {
            let peak = (2. * (self.samples * self.samples) as f32).ln() / grid.edge;
            ensure!(peak <= 65504., "extinction would overflow half precision");
        }
        Ok(())
    }
}

fn validate_edges(edges: &[f32]) -> Result<()> {
    ensure!(
        !edges.is_empty()
            && edges.len() <= voxlets_core::MAX_LEVELS
            && edges.iter().all(|e| e.is_finite() && *e > 0.)
            && edges.windows(2).all(|w| w[0] * 2. == w[1]),
        "expected mip sizes with each edge exactly twice the preceding edge"
    );
    Ok(())
}

impl Prepared {
    pub fn grid(&self, edge: f32) -> Result<Grid> {
        Ok(Grid::covering(self.bounds.0, self.bounds.1, edge)?)
    }
    pub fn bake(&self, edges: &[f32], settings: Settings) -> Result<Voxels> {
        self.levels(
            edges,
            settings,
            |grid| self.cpu_level(grid, settings),
            |f, c| Ok(options::calibration::calibrate(self, f, c)),
        )
    }
    fn source_key(&self, edges: &[f32], s: Settings) -> [u8; 16] {
        let mut key = XxHash3_128::new();
        key.write(b"bevy_voxlets/bake/1");
        key.write(&self.hash);
        for word in [s.fit as u32, s.samples, s.seed]
            .into_iter()
            .chain(edges.iter().map(|e| e.to_bits()))
        {
            key.write(&word.to_le_bytes());
        }
        key.finish_128().to_be_bytes()
    }
    fn levels(
        &self,
        edges: &[f32],
        s: Settings,
        mut bake: impl FnMut(Grid) -> Result<Level>,
        mut calibrate: impl FnMut(&Level, &Level) -> Result<Vec<f32>>,
    ) -> Result<Voxels> {
        validate_edges(edges)?;
        let mut grid = self.grid(edges[0])?;
        let mut levels = Vec::with_capacity(edges.len());
        for _ in edges {
            // Trace every resolution against the source. Only the grid
            // layout comes from the preceding level.
            levels.push(bake(grid)?);
            grid = voxlets_core::cluster_grid(grid);
        }
        let errors = levels
            .windows(2)
            .map(|pair| calibrate(&pair[0], &pair[1]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Voxels::from_calibrated(
            self.source_key(edges, s),
            levels,
            errors,
        )?)
    }
    fn pack(grid: Grid, s: Settings, ids: &[u32], records: &[[u32; 6]]) -> Result<Level> {
        ensure!(ids.len() == records.len(), "incomplete bake result");
        Ok(Level::pack(
            grid,
            s.fit,
            ids.iter()
                .copied()
                .zip(records.iter().copied())
                .filter(|(_, w)| w[4] != 0 || w[5] != 0),
        )?)
    }
}

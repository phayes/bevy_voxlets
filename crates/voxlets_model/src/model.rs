//! A model in memory, independent of where it came from.
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use voxlets_bake::{Mesh, Wrap};

/// Decoded pixels, four bytes each, from the top row down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// Red, green, blue and opacity, in that order. For opaque materials set every
    /// opacity byte to 255. Otherwise more opaque pixels contribute more colour
    /// when the texture shrinks.
    pub rgba: Vec<u8>,
    /// Whether the pixels are sRGB colours. False for normal maps.
    pub srgb: bool,
}

/// Surface colour, cutouts and small bumps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub name: Option<String>,
    /// The material's own `bake_tag`.
    pub tag: Option<String>,
    /// Linear colour and opacity, multiplied with the colour texture.
    pub color: Vec4,
    /// Index of the sRGB colour texture in the model's images or GPU texture views.
    pub color_texture: Option<usize>,
    /// Index of the tangent-space normal map in the same list. Use a linear texture.
    pub normal_texture: Option<usize>,
    /// How strongly the normal map tilts the surface.
    pub normal_scale: f32,
    /// Surfaces less opaque than this are holes. `None` ignores opacity.
    pub cutoff: Option<f32>,
    pub double_sided: bool,
    /// Blend neighbouring pixels instead of showing square ones.
    pub smooth: bool,
    /// How to sample outside the texture's 0 to 1 range, horizontally then vertically.
    pub wrap: [Wrap; 2],
}

impl Default for Material {
    /// Plain white, opaque and visible from the front only.
    fn default() -> Self {
        Self {
            name: None,
            tag: None,
            color: Vec4::ONE,
            color_texture: None,
            normal_texture: None,
            normal_scale: 1.,
            cutoff: None,
            double_sided: false,
            smooth: true,
            wrap: [Wrap::Repeat; 2],
        }
    }
}

impl Material {
    /// Whether the material uses a colour texture or a normal map.
    pub fn textured(&self) -> bool {
        self.color_texture.is_some() || self.normal_texture.is_some()
    }

    /// Requires colour and opacity in 0 to 1 and a finite normal map strength.
    pub(crate) fn check(&self) -> anyhow::Result<()> {
        let color = Vec4::ZERO.cmple(self.color) & self.color.cmple(Vec4::ONE);
        anyhow::ensure!(
            color.all() && self.normal_scale.is_finite(),
            "material {} has a colour outside 0 to 1 or an invalid normal map strength",
            self.name.as_deref().unwrap_or("without a name")
        );
        Ok(())
    }
}

/// Describes triangles that share one material. A mesh with several materials
/// becomes several surfaces.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    /// The name of the mesh this came from.
    pub name: Option<String>,
    /// `bake_tag` on this group of triangles.
    pub tag: Option<String>,
    /// `bake_tag` on the whole mesh.
    pub mesh_tag: Option<String>,
    /// Position in [`Scene::materials`].
    pub material: usize,
    pub triangles: u32,
    /// Minimum and maximum triangle coordinates before applying the placement transform.
    pub bounds: (Vec3, Vec3),
}

/// One copy of a surface, placed in the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    /// Position in [`Scene::surfaces`].
    pub surface: usize,
    pub transform: Mat4,
    /// Index of the node in the source scene.
    pub node: usize,
    pub node_name: Option<String>,
    /// `bake_tag` on the scene object.
    pub node_tag: Option<String>,
}

/// Materials, surfaces and their placements. Copies can share a [`Surface`].
/// The triangle and image data live separately on the CPU or GPU.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub materials: Vec<Material>,
    pub surfaces: Vec<Surface>,
    pub placements: Vec<Placement>,
}

/// A model with its triangles and images in ordinary memory.
#[derive(Default)]
pub struct Model {
    pub scene: Scene,
    /// Triangles for each surface, in the same order as [`Scene::surfaces`].
    pub meshes: Vec<Mesh>,
    /// The textures that materials refer to.
    pub images: Vec<Image>,
    /// Import warnings about features the bake ignores.
    pub warnings: Vec<String>,
}

/// Returns the smallest box around a mesh's triangles.
pub(crate) fn bounds(mesh: &Mesh) -> (Vec3, Vec3) {
    mesh.faces.as_flattened().iter().fold(
        (Vec3::INFINITY, Vec3::NEG_INFINITY),
        |(low, high), &i| {
            let p = mesh.vertices[i as usize].position;
            (low.min(p), high.max(p))
        },
    )
}

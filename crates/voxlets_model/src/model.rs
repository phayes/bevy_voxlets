//! A model in memory, independent of where it came from.
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use voxlets_bake::{Mesh, Wrap};

/// Decoded pixels, four bytes each, from the top row down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    /// Colour and opacity. Use an opacity of 255 throughout for materials without a
    /// `cutoff`, or smaller copies of the picture take their colours from its more
    /// opaque pixels.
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
    /// Position of the colour texture in the model's list. Its colours are sRGB.
    pub color_texture: Option<usize>,
    /// Position of the tangent-space normal map in the model's list.
    pub normal_texture: Option<usize>,
    /// How strongly the normal map tilts the surface.
    pub normal_scale: f32,
    /// Surfaces less opaque than this are holes. `None` ignores opacity.
    pub cutoff: Option<f32>,
    pub double_sided: bool,
    /// Blend neighbouring pixels instead of showing square ones.
    pub smooth: bool,
    /// What texture positions outside 0 to 1 show, across and down.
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
    /// Returns whether texture positions affect how the surface looks.
    pub fn textured(&self) -> bool {
        self.color_texture.is_some() || self.normal_texture.is_some()
    }

    /// Returns an error if the voxel baker can't use this colour or normal scale.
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
    /// The smallest box around the triangles, as its lower and upper corners.
    pub bounds: (Vec3, Vec3),
}

/// One copy of a surface, placed in the model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    /// Position in [`Scene::surfaces`].
    pub surface: usize,
    pub transform: Mat4,
    /// The scene object that placed it, as its number in the source.
    pub node: usize,
    pub node_name: Option<String>,
    /// `bake_tag` on the scene object.
    pub node_tag: Option<String>,
}

/// What a model contains and where everything goes, without its triangles or images.
/// Repeated objects share one [`Surface`].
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
    /// Features the bake ignores, worth showing to the person baking the model.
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

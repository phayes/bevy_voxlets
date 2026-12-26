//! Texture coordinates and the surface directions used for normal maps.
use crate::voxels::bake::{Mesh, Vertex};
use anyhow::Result;
use bevy_mikktspace::{Geometry, TangentSpace, generate_tangents};
use glam::{Vec2, Vec4};
use std::collections::HashMap;

/// A material's texture coordinate set and transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TexturePlacement {
    pub set: u32,
    pub offset: Vec2,
    /// Rotation in radians, anticlockwise with the texture's vertical axis pointing down.
    pub rotation: f32,
    pub scale: Vec2,
}

impl Default for TexturePlacement {
    fn default() -> Self {
        Self {
            set: 0,
            offset: Vec2::ZERO,
            rotation: 0.,
            scale: Vec2::ONE,
        }
    }
}

impl TexturePlacement {
    /// Scales, then rotates, then moves a texture position.
    pub fn apply(&self, uv: Vec2) -> Vec2 {
        let (sin, cos) = self.rotation.sin_cos();
        let p = uv * self.scale;
        self.offset + Vec2::new(cos * p.x + sin * p.y, cos * p.y - sin * p.x)
    }

    /// Whether the transform leaves both texture axes pointing in their original directions.
    pub fn keeps_direction(&self) -> bool {
        self.rotation == 0. && self.scale.x > 0. && self.scale.y > 0.
    }
}

/// Corners sharing a vertex can have different normals and tangents at a seam.
struct Corners<'a> {
    vertices: &'a [Vertex],
    faces: &'a [[u32; 3]],
    normals: Vec<[f32; 3]>,
    tangents: Vec<Vec4>,
}

impl Geometry for Corners<'_> {
    fn num_faces(&self) -> usize {
        self.faces.len()
    }
    fn num_vertices_of_face(&self, _: usize) -> usize {
        3
    }
    fn position(&self, face: usize, corner: usize) -> [f32; 3] {
        self.vertices[self.faces[face][corner] as usize]
            .position
            .to_array()
    }
    fn normal(&self, face: usize, corner: usize) -> [f32; 3] {
        self.normals[3 * face + corner]
    }
    fn tex_coord(&self, face: usize, corner: usize) -> [f32; 2] {
        self.vertices[self.faces[face][corner] as usize]
            .uv
            .to_array()
    }
    fn set_tangent(&mut self, space: Option<TangentSpace>, face: usize, corner: usize) {
        // Flip the sign because glTF and the tangent generator use opposite vertical axes.
        let [x, y, z, side] = space.unwrap_or_default().tangent_encoded();
        self.tangents[3 * face + corner] = Vec4::new(x, y, z, -side);
    }
}

/// Generates glTF tangents with MikkTSpace. Splits shared vertices where adjacent
/// triangles need different tangents. Replaces any existing tangents.
pub(crate) fn generate(mesh: Mesh) -> Result<Mesh> {
    let Mesh {
        vertices,
        colors,
        faces,
        material,
    } = mesh;
    // Fall back to the face normal when a vertex normal has zero length.
    let normals = faces
        .iter()
        .flat_map(|face| {
            let [a, b, c] = face.map(|i| vertices[i as usize]);
            let flat = (b.position - a.position)
                .cross(c.position - a.position)
                .normalize_or_zero();
            [a, b, c].map(|v| v.normal.try_normalize().unwrap_or(flat).to_array())
        })
        .collect();
    let mut corners = Corners {
        vertices: &vertices,
        faces: &faces,
        normals,
        tangents: vec![Vec4::ZERO; 3 * faces.len()],
    };
    generate_tangents(&mut corners)?;

    // Share a vertex only where its tangent also matches.
    let mut ids = HashMap::new();
    let mut joined = Vec::with_capacity(vertices.len());
    let mut joined_colors = vec![];
    let tangents = corners.tangents;
    let faces = faces
        .iter()
        .zip(tangents.as_chunks::<3>().0)
        .map(|(face, tangents)| {
            std::array::from_fn(|k| {
                let key = (face[k], tangents[k].to_array().map(f32::to_bits));
                *ids.entry(key).or_insert_with(|| {
                    joined.push(Vertex {
                        tangent: tangents[k],
                        ..vertices[face[k] as usize]
                    });
                    joined_colors.extend(colors.get(face[k] as usize));
                    joined.len() as u32 - 1
                })
            })
        })
        .collect();
    Ok(Mesh {
        vertices: joined,
        colors: joined_colors,
        faces,
        material,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    /// Builds a quad with material 3 and a distinct colour at each vertex.
    fn quad(flip: bool) -> Mesh {
        // The picture stands upright on a wall facing +Z. glTF counts down from its top.
        let corners = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
        let vertices = corners
            .map(|[x, y]| Vertex {
                position: Vec3::new(x, y, 0.),
                normal: Vec3::Z,
                uv: Vec2::new(if flip { 1. - x } else { x }, 1. - y),
                ..Default::default()
            })
            .to_vec();
        Mesh {
            vertices,
            colors: (0..4).map(|i| Vec3::splat(i as f32)).collect(),
            faces: vec![[0, 1, 2], [0, 2, 3]],
            material: 3,
        }
    }

    #[test]
    fn tangents_follow_the_picture() {
        for (flip, across) in [(false, Vec3::X), (true, Vec3::NEG_X)] {
            let mesh = generate(quad(flip)).unwrap();
            assert_eq!((mesh.vertices.len(), mesh.material), (4, 3));
            for v in &mesh.vertices {
                assert!((v.tangent.truncate() - across).length() < 1e-5);
                // Up in the picture must be up on the wall, mirrored or not.
                let up = v.normal.cross(v.tangent.truncate()) * v.tangent.w;
                assert!((up - Vec3::Y).length() < 1e-5, "{up}");
            }
        }
    }

    #[test]
    fn a_mirrored_seam_splits_its_vertices() {
        let mut quad = quad(false);
        // Add a neighbour to the right that shows the same picture reversed.
        for y in [0., 1.] {
            quad.colors.push(Vec3::splat(4. + y));
            quad.vertices.push(Vertex {
                position: Vec3::new(2., y, 0.),
                normal: Vec3::Z,
                uv: Vec2::new(0., 1. - y),
                ..Default::default()
            });
        }
        let faces = [[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]];
        quad.faces = faces.to_vec();
        let mesh = generate(quad).unwrap();
        assert_eq!((mesh.vertices.len(), mesh.colors.len()), (8, 8));
        for ((face, old), side) in mesh.faces.iter().zip(faces).zip([1., 1., -1., -1.]) {
            for (&i, old) in face.iter().zip(old) {
                assert_eq!(mesh.vertices[i as usize].tangent.w, side);
                // Every copy of a vertex keeps its colour.
                assert_eq!(mesh.colors[i as usize], Vec3::splat(old as f32));
            }
        }
    }

    #[test]
    fn texture_placement_matches_the_gltf_matrix() {
        let placed = TexturePlacement {
            set: 0,
            offset: Vec2::new(10., 20.),
            rotation: std::f32::consts::FRAC_PI_2,
            scale: Vec2::new(2., 3.),
        };
        // A quarter turn maps the scaled point (2, 15) to (15, -2).
        let moved = placed.apply(Vec2::new(1., 5.));
        assert!((moved - Vec2::new(25., 18.)).length() < 1e-5, "{moved}");
        assert!(!placed.keeps_direction());
    }
}

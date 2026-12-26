//! Map model parts to placements and share meshlets between parts with compatible settings.
use crate::{Part, Scene, Use};
use anyhow::{Result, bail, ensure};
use glam::{Mat4, Vec3};
use std::collections::BTreeSet;
use voxlets::bake::valid_color;

/// Settings for building all levels of detail from one surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelLod {
    /// Position in [`Scene::surfaces`].
    pub surface: usize,
    /// Higher values preserve surface normals more closely during simplification.
    pub normal_weight: f32,
    /// Higher values preserve texture coordinates more closely during simplification.
    /// Zero for materials that keep no texture coordinates.
    pub uv_weight: f32,
    /// Higher values favour preserving colour differences as triangles are removed.
    /// Zero for surfaces without vertex colours.
    pub color_weight: f32,
    /// Share of the surface area that small separate pieces grow to keep, from 0 to 1. See
    /// [`Policy::grow`](crate::Policy::grow).
    pub grow: f32,
}

/// A set of meshlets and the limit on how far they can simplify when drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelMesh {
    /// Position in [`ModelLayout::lods`].
    pub lod: usize,
    /// Minimum fraction of surface area to keep, from 0 to 1.
    pub keep_area: f32,
}

/// Scene, parts and mesh references for a combined model. Geometry and images live separately.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelLayout {
    pub scene: Scene,
    /// Parts in [`ModelPlan::parts`](crate::ModelPlan::parts) order. Saving and loading
    /// preserve their indices.
    pub parts: Vec<Part>,
    pub lods: Vec<ModelLod>,
    pub meshes: Vec<ModelMesh>,
    /// One list per part, containing indices into [`Self::meshes`] in placement order.
    /// Parts without meshlets have an empty list.
    pub part_meshes: Vec<Vec<usize>>,
}

impl ModelLayout {
    /// Assign each placement to one ordinary part. Merged parts repeat their pieces' placements.
    /// Only voxel-only parts can have no placements.
    ///
    /// Returns an error for missing or duplicate assignments, mismatched merged parts, invalid
    /// materials, surfaces or settings, or transforms that aren't finite, affine and invertible.
    pub fn new(scene: Scene, parts: Vec<Part>) -> Result<Self> {
        check(&scene, &parts)?;
        let mut lods = vec![];
        let mut meshes = vec![];
        let part_meshes = parts
            .iter()
            .map(|part| {
                let placements = part.placements.iter();
                let placements = placements.filter(|_| part.policy.lod.own.meshlets());
                placements
                    .map(|&id| {
                        let surface = scene.placements[id].surface;
                        let own = &scene.surfaces[surface];
                        let has_uvs = scene.materials[own.material].has_uvs();
                        // Ignore weights for missing attributes so these copies can share meshlets.
                        let weight = |has: bool, weight: f32| if has { weight } else { 0. };
                        let lod = place(
                            &mut lods,
                            ModelLod {
                                surface,
                                normal_weight: part.policy.normal_weight,
                                uv_weight: weight(has_uvs, part.policy.uv_weight),
                                color_weight: weight(own.vertex_colors, part.policy.color_weight),
                                grow: part.policy.grow,
                            },
                        );
                        let keep_area = part.policy.keep_area;
                        place(&mut meshes, ModelMesh { lod, keep_area })
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            scene,
            parts,
            lods,
            meshes,
            part_meshes,
        })
    }

    /// Returns the lower and upper corners of the model-space box enclosing the part's
    /// placements. Without any, the lower corner is positive infinity and the upper one negative
    /// infinity. Panics if `part` is outside [`Self::parts`].
    pub fn part_bounds(&self, part: usize) -> (Vec3, Vec3) {
        let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let placements = self.parts[part].placements.iter();
        placements.fold(start, |(low, high), &id| {
            let placement = &self.scene.placements[id];
            let (a, b) = transformed(
                &placement.transform,
                self.scene.surfaces[placement.surface].bounds,
            );
            (low.min(a), high.max(b))
        })
    }

    /// Marks texture slots used by meshlets, up to the highest slot referenced by any
    /// material. Slots used only for baking voxels are false.
    pub fn used_textures(&self) -> Vec<bool> {
        let textures = self.scene.materials.iter().flat_map(|m| m.textures());
        let mut used = vec![false; textures.max().map_or(0, |last| last + 1)];
        for lod in &self.lods {
            let material = self.scene.surfaces[lod.surface].material;
            for id in self.scene.materials[material].textures() {
                used[id] = true;
            }
        }
        used
    }

    /// Returns whether this slot holds sRGB colours instead of plain numbers.
    pub fn is_color(&self, texture: usize) -> bool {
        let mut materials = self.scene.materials.iter();
        materials.any(|m| m.color_textures().any(|t| t == texture))
    }

    /// Returns whether any material uses this texture's alpha to cut holes in the surface.
    #[cfg(feature = "gpu")]
    pub(crate) fn is_masked(&self, texture: usize) -> bool {
        let mut materials = self.scene.materials.iter();
        materials.any(|m| m.color_texture == Some(texture) && m.cutoff.is_some())
    }

    /// Groups meshlet surfaces connected by shared scene nodes, including indirect links.
    /// Each set has at least two surfaces and the sets do not overlap.
    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn neighbours(&self) -> Vec<Vec<usize>> {
        // Give every surface a set of its own, then merge the sets that share an object.
        let mut sets: Vec<_> = (0..self.scene.surfaces.len()).collect();
        let find = |sets: &[usize], mut at: usize| {
            while sets[at] != at {
                at = sets[at];
            }
            at
        };
        let mut objects = std::collections::BTreeMap::new();
        for p in &self.scene.placements {
            let first = *objects.entry(p.node).or_insert(p.surface);
            let (a, b) = (find(&sets, first), find(&sets, p.surface));
            sets[a.max(b)] = a.min(b);
        }

        // Only surfaces with meshlets are simplified.
        let mut members = vec![vec![]; sets.len()];
        for surface in 0..sets.len() {
            if self.lods.iter().any(|lod| lod.surface == surface) {
                members[find(&sets, surface)].push(surface);
            }
        }
        members.retain(|m| m.len() > 1);
        members
    }
}

/// Returns the position of `value`, adding it if it's new.
fn place<T: PartialEq>(list: &mut Vec<T>, value: T) -> usize {
    list.iter().position(|v| *v == value).unwrap_or_else(|| {
        list.push(value);
        list.len() - 1
    })
}

/// Encloses all eight transformed corners in an axis-aligned box.
fn transformed(transform: &Mat4, (low, high): (Vec3, Vec3)) -> (Vec3, Vec3) {
    let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    (0..8).fold(start, |(a, b), corner| {
        let pick = glam::BVec3::new(corner & 1 != 0, corner & 2 != 0, corner & 4 != 0);
        let p = transform.transform_point3(Vec3::select(pick, high, low));
        (a.min(p), b.max(p))
    })
}

/// Limit texture slot indices so a damaged file cannot force a huge allocation.
const MAX_TEXTURES: usize = 1 << 16;

fn check(scene: &Scene, parts: &[Part]) -> Result<()> {
    for (i, material) in scene.materials.iter().enumerate() {
        material.check()?;
        ensure!(
            material.cutoff.is_none_or(|c| c.is_finite() && c >= 0.),
            "material {i} has an invalid cutoff"
        );
        ensure!(
            material.textures().all(|t| t < MAX_TEXTURES),
            "material {i} uses a texture numbered {MAX_TEXTURES} or more"
        );
    }
    let materials = || scene.materials.iter();
    let colors: BTreeSet<_> = materials().flat_map(|m| m.color_textures()).collect();
    let mut values = materials().flat_map(|m| m.value_textures());
    if let Some(texture) = values.find(|t| colors.contains(t)) {
        bail!("texture {texture} is used both for sRGB colours and for plain numbers");
    }
    for (i, surface) in scene.surfaces.iter().enumerate() {
        let (low, high) = surface.bounds;
        ensure!(
            surface.material < scene.materials.len()
                && surface.triangles > 0
                && low.is_finite()
                && high.is_finite()
                && low.cmple(high).all(),
            "surface {i} has no material, no triangles or invalid bounds"
        );
    }
    for (i, placement) in scene.placements.iter().enumerate() {
        let m = &placement.transform;
        ensure!(
            placement.surface < scene.surfaces.len()
                && m.is_finite()
                && m.row(3) == glam::Vec4::W
                && m.inverse().is_finite(),
            "placement {i} has no surface or an invalid transform"
        );
        ensure!(
            placement.color.is_none_or(valid_color),
            "placement {i} has a colour that is negative, too large or not a number"
        );
    }

    // A merged part must list exactly its pieces' placements in sorted order.
    let mut shares = vec![false; parts.len()];
    for (i, part) in parts.iter().enumerate() {
        if part.merges == 0 && part.set.is_none() {
            continue;
        }
        let end = part.merges.checked_add(i + 1);
        let merged = end.and_then(|end| parts.get(i + 1..end));
        let suits = merged.is_some_and(|merged| {
            let single = merged.iter().filter(|p| p.merges == 0);
            let mut own: Vec<_> = single.flat_map(|p| &p.placements).collect();
            own.sort_unstable();
            let pieces_suit = match &part.set {
                // A shared set must include every piece of each merged part it contains.
                Some(_) => merged.iter().zip((0..merged.len()).rev()).all(|(p, rest)| {
                    p.policy.lod.shared == part.set && p.set.is_none() && p.merges <= rest
                }),
                None => merged.iter().all(|p| {
                    p.merges == 0
                        && p.policy.lod.own == Use::Both
                        && p.policy.lod.shared == part.policy.lod.shared
                }),
            };
            part.policy.lod.own == Use::Voxlets
                && !merged.is_empty()
                && own.into_iter().eq(&part.placements)
                && pieces_suit
        });
        ensure!(suits, "part {i} doesn't match the parts it merges");
        if part.set.is_some() {
            shares[i + 1..=i + part.merges].fill(true);
        }
    }
    for (i, (part, shares)) in parts.iter().zip(shares).enumerate() {
        ensure!(
            part.policy.lod.shared.is_some() == shares,
            "part {i} isn't among the parts that its shared voxels replace"
        );
    }

    let mut owned = vec![false; scene.placements.len()];
    let single = parts.iter().filter(|part| part.merges == 0);
    for &id in single.flat_map(|p| &p.placements) {
        let taken = owned.get_mut(id).map(|o| std::mem::replace(o, true));
        ensure!(
            taken == Some(false),
            "placement {id} is missing or in two parts"
        );
    }
    ensure!(owned.iter().all(|&o| o), "a placement isn't in any part");
    let complete = |p: &Part| !p.policy.lod.own.meshlets() || !p.placements.is_empty();
    ensure!(
        parts.iter().all(complete),
        "a part with meshlets has no placements"
    );
    for (i, part) in parts.iter().enumerate() {
        part.policy.validate(&format!("part {i}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Material, ModelConfig, ModelPlan, Placement, Surface};

    /// Two objects made of wood and leaves, then a separate rock.
    fn scene() -> Scene {
        let material = |tag: &str, texture| Material {
            tag: Some(tag.into()),
            color_texture: texture,
            ..Default::default()
        };
        let surface = |material| Surface {
            name: None,
            tag: None,
            mesh_tag: None,
            material,
            vertex_colors: false,
            triangles: 1,
            bounds: (Vec3::ZERO, Vec3::new(1., 2., 3.)),
        };
        let place = |surface, node, x: f32| Placement {
            surface,
            transform: Mat4::from_translation(Vec3::X * x),
            color: None,
            node,
            node_name: None,
            node_tag: None,
        };
        Scene {
            materials: vec![
                material("Wood", None),
                material("Leaf", Some(1)),
                material("Rock", Some(3)),
            ],
            surfaces: vec![surface(0), surface(1), surface(2)],
            placements: vec![
                place(0, 0, 0.),
                place(1, 0, 0.),
                place(0, 1, 5.),
                place(1, 1, 5.),
                place(2, 2, 9.),
            ],
        }
    }

    fn layout(yaml: &str) -> ModelLayout {
        let config = ModelConfig::from_yaml(yaml).unwrap();
        let scene = scene();
        let plan = ModelPlan::new(&scene, &config).unwrap();
        ModelLayout::new(scene, plan.parts).unwrap()
    }

    #[test]
    fn parts_share_the_meshlets_they_can() {
        let layout = layout(
            "voxlets: { edges: [0.1] }
tags: { Wood: {}, Leaf: { lod: [meshlets, voxlets], split: 1, uv_weight: 2 }, Rock: { lod: [voxlets] } }",
        );
        // The two leaf parts share meshlets. A third part combines their voxels.
        let merges: Vec<_> = layout.parts.iter().map(|part| part.merges).collect();
        assert_eq!(merges, [2, 0, 0, 0, 0]);
        let lod = |surface, uv_weight| ModelLod {
            surface,
            normal_weight: 0.5,
            uv_weight,
            color_weight: 0.,
            grow: 0.,
        };
        let mut lods = layout.lods.clone();
        lods.sort_by_key(|l| l.surface);
        assert_eq!(lods, [lod(0, 0.), lod(1, 2.)]);
        assert_eq!(layout.meshes.len(), 2);
        for (part, meshes) in layout.parts.iter().zip(&layout.part_meshes) {
            let expected = match part.tag.as_deref() {
                Some("Rock") => 0,
                _ if part.merges > 0 => 0,
                _ => part.placements.len(),
            };
            assert_eq!(meshes.len(), expected);
            for (&id, &mesh) in part.placements.iter().zip(meshes) {
                let surface = layout.lods[layout.meshes[mesh].lod].surface;
                assert_eq!(surface, layout.scene.placements[id].surface);
            }
        }
        // Voxels don't need the rock's texture.
        assert_eq!(layout.used_textures(), [false, true, false, false]);
        // Wood and leaves of one tree may touch.
        assert_eq!(layout.neighbours(), [[0, 1]]);

        let wood = layout
            .parts
            .iter()
            .position(|p| p.tag.as_deref() == Some("Wood"));
        let bounds = layout.part_bounds(wood.unwrap());
        assert_eq!(bounds, (Vec3::ZERO, Vec3::new(6., 2., 3.)));
    }

    #[test]
    fn every_kind_of_texture_is_found() {
        let mut scene = scene();
        scene.materials[0] = Material {
            tag: Some("Wood".into()),
            normal_texture: Some(5),
            metallic_roughness_texture: Some(4),
            occlusion_texture: Some(0),
            emissive_texture: Some(7),
            ..Default::default()
        };
        let config = ModelConfig::from_yaml(
            "voxlets: { edges: [0.1] }
tags: { Wood: {}, Leaf: { lod: [voxlets] }, Rock: { lod: [voxlets] } }",
        );
        let plan = ModelPlan::new(&scene, &config.unwrap()).unwrap();
        let layout = ModelLayout::new(scene, plan.parts).unwrap();
        let find = |test: &dyn Fn(usize) -> bool| (0..8).filter(|&i| test(i)).collect::<Vec<_>>();
        let used = layout.used_textures();
        assert_eq!(find(&|i| used[i]), [0, 4, 5, 7]);
        assert_eq!(find(&|i| layout.is_color(i)), [1, 3, 7]);
    }

    #[test]
    fn different_area_limits_share_one_build() {
        let mut scene = scene();
        scene.placements[2].node_tag = Some("Bare".into());
        let config = ModelConfig::from_yaml(
            "tags: { Wood: {}, Bare: { keep_area: 0.5 }, Leaf: {}, Rock: {} }",
        );
        let plan = ModelPlan::new(&scene, &config.unwrap()).unwrap();
        let layout = ModelLayout::new(scene, plan.parts).unwrap();
        assert_eq!((layout.lods.len(), layout.meshes.len()), (3, 4));
    }

    #[test]
    fn differently_colored_copies_share_their_meshlets() {
        let mut scene = scene();
        scene.surfaces[1].vertex_colors = true;
        scene.placements[0].color = Some(Vec3::new(4., 0.5, 0.));
        scene.placements[3].color = Some(Vec3::X);
        let yaml = |leaf| format!("tags: {{ Wood: {{}}, Leaf: {{ {leaf} }}, Rock: {{}} }}");
        let layout = |scene: &Scene, leaf| {
            let config = ModelConfig::from_yaml(&yaml(leaf)).unwrap();
            let plan = ModelPlan::new(scene, &config).unwrap();
            ModelLayout::new(scene.clone(), plan.parts).unwrap()
        };
        let own = layout(&scene, "color_weight: 3");
        assert_eq!((own.lods.len(), own.meshes.len()), (3, 3));
        let weights = |surface| {
            let mut lods = own.lods.iter();
            lods.find(|l| l.surface == surface).unwrap().color_weight
        };
        // Only the leaves have vertex colours to preserve.
        assert_eq!([0, 1, 2].map(weights), [0., 3., 0.]);
    }

    #[test]
    fn merged_parts_must_match_the_parts_after_them() {
        let good = layout(
            "voxlets: { edges: [0.1] }
tags: { Wood: {}, Leaf: { lod: [meshlets, voxlets], split: 1 }, Rock: { lod: [voxlets] } }",
        );
        ModelLayout::new(good.scene.clone(), good.parts.clone()).unwrap();
        assert_eq!((good.parts[0].merges, good.parts.len()), (2, 5));
        let breaks: [fn(&mut Vec<Part>); 8] = [
            |parts| parts[0].merges = 1,
            |parts| parts[0].merges = 3,
            |parts| parts[0].merges = 5,
            |parts| parts[0].merges = usize::MAX,
            |parts| parts[0].placements.truncate(1),
            |parts| parts[0].placements.reverse(),
            |parts| parts[0].policy.lod.own = Use::Both,
            |parts| parts[1].policy.lod.own = Use::Voxlets,
        ];
        for (i, change) in breaks.into_iter().enumerate() {
            let mut parts = good.parts.clone();
            change(&mut parts);
            let error = ModelLayout::new(good.scene.clone(), parts).unwrap_err();
            assert!(error.to_string().contains("merges"), "{i}: {error}");
        }
    }

    #[test]
    fn shared_voxels_come_before_everything_they_replace() {
        let good = layout(
            "voxlets: { edges: [0.1, 0.2, 0.4] }
shared: { tree: { finest: 0.2 } }
tags:
  Wood: { lod: [meshlets, tree] }
  Leaf: { lod: [meshlets, voxlets, tree], split: 1 }
  Rock: {}",
        );
        // The rock stands alone. The set covers the merged leaves, both leaf pieces and the wood.
        let parts = good.parts.iter();
        let kinds: Vec<_> = parts.map(|p| (p.tag.as_deref(), p.merges)).collect();
        let (leaf, wood) = (Some("Leaf"), Some("Wood"));
        let expected = [
            (Some("Rock"), 0),
            (None, 4),
            (leaf, 2),
            (leaf, 0),
            (leaf, 0),
            (wood, 0),
        ];
        assert_eq!(kinds, expected);
        assert_eq!(good.parts[1].set.as_deref(), Some("tree"));
        assert_eq!(good.parts[1].placements, [0, 1, 2, 3]);

        let breaks: [fn(&mut Vec<Part>); 9] = [
            |parts| parts[1].merges = 3,
            |parts| parts[1].merges = 0,
            |parts| parts[1].set = None,
            |parts| parts[1].set = Some("bush".into()),
            |parts| parts[1].placements.truncate(3),
            |parts| parts[2].merges = 3,
            |parts| parts[5].policy.lod.shared = None,
            |parts| parts[0].policy.lod.shared = Some("tree".into()),
            |parts| parts[5].set = Some("tree".into()),
        ];
        for (i, change) in breaks.into_iter().enumerate() {
            let mut parts = good.parts.clone();
            change(&mut parts);
            assert!(ModelLayout::new(good.scene.clone(), parts).is_err(), "{i}");
        }
    }

    #[test]
    fn broken_layouts_are_errors() {
        let good = layout("tags: { Wood: {}, Leaf: {}, Rock: {} }");
        ModelLayout::new(good.scene.clone(), good.parts.clone()).unwrap();
        let breaks: [fn(&mut ModelLayout); 23] = [
            |l| l.scene.placements[0].color = Some(Vec3::new(1., -0.1, 1.)),
            |l| l.scene.placements[0].color = Some(Vec3::splat(f32::NAN)),
            |l| l.parts[0].policy.color_weight = f32::INFINITY,
            |l| l.scene.materials[0].metallic = 1.5,
            |l| l.scene.materials[0].roughness = f32::NAN,
            |l| l.scene.materials[0].reflectance = -0.1,
            |l| l.scene.materials[0].emissive.y = -1.,
            |l| l.scene.materials[0].occlusion_texture = Some(1 << 16),
            // Slot 1 already holds the leaf's colours.
            |l| l.scene.materials[0].metallic_roughness_texture = Some(1),
            |l| l.scene.materials[0].color_texture = Some(1 << 16),
            |l| l.scene.materials[0].normal_texture = Some(usize::MAX / 2),
            |l| l.scene.materials[2].color_texture = Some(usize::MAX),
            |l| l.parts[0].policy.split = Some(0),
            |l| l.parts[0].policy.fade_out = -5.,
            |l| l.parts[0].policy.switch = -1.,
            |l| l.parts[0].policy.uv_weight = -1.,
            |l| l.parts[0].placements.push(0),
            |l| l.parts[0].placements.truncate(1),
            |l| l.parts[0].placements.push(99),
            |l| l.scene.placements[0].surface = 3,
            |l| l.scene.placements[0].transform.x_axis.x = 0.,
            |l| l.scene.surfaces[0].material = 3,
            |l| l.scene.surfaces[0].bounds.0.x = f32::NAN,
        ];
        for (i, change) in breaks.into_iter().enumerate() {
            let mut bad = good.clone();
            change(&mut bad);
            assert!(ModelLayout::new(bad.scene, bad.parts).is_err(), "{i}");
        }
    }
}

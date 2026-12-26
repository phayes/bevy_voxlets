//! Matches tags to settings and divides a model into parts.
use crate::voxels::bake::Source;
use crate::{
    Material, ModelConfig, ModelScene, Policy, SourceModel, Use, VOXEL_ROUGHNESS, model::label,
};
use anyhow::{Result, ensure};
use glam::{BVec3, Vec3, Vec3A};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

/// Where a placement's tag came from, in order of priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TagOrigin {
    /// `bake_tag` on the scene object.
    Object,
    /// `bake_tag` on a primitive, the triangles in a mesh that share a material.
    Primitive,
    /// `bake_tag` on the mesh.
    Mesh,
    /// `bake_tag` on the material.
    Material,
    /// The object's name matches a tag in the settings.
    ObjectName,
    /// The mesh's name matches a tag in the settings.
    MeshName,
    /// The material's name matches a tag in the settings.
    MaterialName,
    /// Nothing matched, so the part uses the default settings.
    Default,
}

impl fmt::Display for TagOrigin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Object => "object property",
            Self::Primitive => "primitive property",
            Self::Mesh => "mesh property",
            Self::Material => "material property",
            Self::ObjectName => "object name",
            Self::MeshName => "mesh name",
            Self::MaterialName => "material name",
            Self::Default => "default settings",
        })
    }
}

/// A set of placements that share settings and change detail together.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    /// `None` for placements without a tag.
    pub tag: Option<String>,
    pub policy: Policy,
    /// Positions in [`ModelScene::placements`], in increasing order.
    pub placements: Vec<usize>,
    /// Number of following parts this part replaces, or zero for ordinary parts.
    ///
    /// A merged copy repeats its pieces' placements as voxels. It takes over once all pieces use
    /// only voxels. A shared set can include both the merged copy and its pieces.
    pub merges: usize,
    /// Name in [`ModelConfig::shared`] if this part is a shared set. Its voxels gradually replace
    /// the next `merges` parts, including any triangles.
    pub set: Option<String>,
}

/// Groups placements into parts. Each placement belongs to one ordinary part and may also appear
/// in a merged part for distant views.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelPlan {
    pub parts: Vec<Part>,
    /// Where each placement's tag came from, matching [`ModelScene::placements`].
    pub origins: Vec<TagOrigin>,
}

impl ModelPlan {
    /// Looks for `bake_tag` on the node, primitive, mesh and material, in that order.
    /// If none has a tag, tries the node, mesh and material names in order.
    ///
    /// Returns an error for invalid settings, an unknown explicit tag or missing voxel
    /// sizes when a part needs voxels. Invalid surface or material indices panic.
    pub fn new(scene: &ModelScene, config: &ModelConfig) -> Result<Self> {
        config.validate()?;

        // Group placements by tag. Untagged placements form a group of their own.
        let mut groups = BTreeMap::<Option<String>, Vec<usize>>::new();
        let mut origins = Vec::with_capacity(scene.placements.len());
        for id in 0..scene.placements.len() {
            let (tag, origin) = find_tag(scene, config, id)?;
            groups.entry(tag.map(str::to_owned)).or_default().push(id);
            origins.push(origin);
        }

        // Group parts by shared set, starting with those that belong to none.
        let mut sets = BTreeMap::<Option<String>, Vec<Part>>::new();
        for (tag, placements) in groups {
            let policy = config.policy(tag.as_deref());
            let parts = sets.entry(policy.lod.shared.clone()).or_default();
            Self::divide_group(scene, config, (tag, policy, placements), parts);
        }

        // Each set must directly precede the parts counted by `merges`.
        let mut parts = vec![];
        for (name, members) in sets {
            if let Some(name) = name {
                let single = members.iter().filter(|part| part.merges == 0);
                let mut placements: Vec<_> = single.flat_map(|p| &p.placements).copied().collect();
                placements.sort_unstable();
                parts.push(Part {
                    tag: None,
                    policy: config.shared[&name].policy(),
                    placements,
                    merges: members.len(),
                    set: Some(name),
                });
            }
            parts.extend(members);
        }

        if let Some(part) = parts.iter().find(|p| p.policy.lod.own.voxlets()) {
            ensure!(
                !config.voxlets.edges.is_empty(),
                "{} needs voxels. Set voxlets.edges to the voxel sizes, finest first",
                part.label()
            );
        }
        Ok(Self { parts, origins })
    }

    /// Adds one tag's placements to `parts`. If they exceed the limit, split them into smaller
    /// groups of nearby placements.
    fn divide_group(
        scene: &ModelScene,
        config: &ModelConfig,
        (tag, policy, placements): (Option<String>, Policy, Vec<usize>),
        parts: &mut Vec<Part>,
    ) {
        let part = |policy, placements, merges| Part {
            tag: tag.clone(),
            policy,
            placements,
            merges,
            set: None,
        };
        let limit = policy.split.map(|limit| limit as usize);
        let Some(limit) = limit.filter(|&limit| placements.len() > limit) else {
            parts.push(part(policy, placements, 0));
            return;
        };
        let centers = placements.iter().map(|&id| {
            let p = &scene.placements[id];
            let (low, high) = scene.surfaces[p.surface].bounds;
            p.transform.transform_point3(0.5 * (low + high))
        });
        let pieces: Vec<Vec<_>> = divide(&centers.collect::<Vec<_>>(), limit)
            .into_iter()
            .map(|piece| piece.into_iter().map(|i| placements[i]).collect())
            .collect();

        // If the pieces have a merged copy, list it just before them.
        let merge = policy.merge && policy.lod.own == Use::Both;
        if merge && compact(scene, &placements, &policy, config) {
            let mut voxels = policy.clone();
            voxels.lod.own = Use::Voxlets;
            parts.push(part(voxels, placements, pieces.len()));
        }
        let pieces = pieces.into_iter();
        parts.extend(pieces.map(|piece| part(policy.clone(), piece, 0)));
    }

    /// Lists each part's tag, its source, placement and triangle counts, and how it draws.
    /// Pass the scene used to make this plan. Mismatched indices can panic.
    pub fn describe(&self, scene: &ModelScene) -> String {
        let mut text = String::new();
        for (i, part) in self.parts.iter().enumerate() {
            let triangles: u64 = part
                .placements
                .iter()
                .map(|&id| u64::from(scene.surfaces[scene.placements[id].surface].triangles))
                .sum();
            let mut origins: Vec<_> = part.placements.iter().map(|&id| self.origins[id]).collect();
            origins.sort_unstable();
            origins.dedup();
            let origins: Vec<_> = origins.iter().map(ToString::to_string).collect();
            let merges = match part.merges {
                0 => String::new(),
                count => format!(", merges the next {count} parts"),
            };
            text += &format!(
                "{i:3}  {}  from {}  {} placements  {triangles} triangles  {}{merges}\n",
                part.label(),
                origins.join(" and "),
                part.placements.len(),
                part.policy.lod,
            );
        }
        text
    }

    /// Lists materials that will look different as voxels, because voxels are always matte,
    /// have no metal and don't glow. Pass the scene used to make this plan. Mismatched
    /// indices can panic.
    pub fn warnings(&self, scene: &ModelScene) -> Vec<String> {
        let mut found = BTreeSet::new();
        for part in self.parts.iter().filter(|p| p.policy.lod.own.voxlets()) {
            for id in part.contents(scene).materials {
                let material = &scene.materials[id];
                let lost = lost_as_voxels(material);
                if !lost.is_empty() {
                    let name = label("material", id, material.name.as_deref());
                    let lost = lost.join(", ");
                    found.insert(format!(
                        "{} uses voxels, which can't show this about {name}: {lost}. \
                         \"lod: [meshlets]\" keeps it at every distance",
                        part.label(),
                    ));
                }
            }
        }
        found.into_iter().collect()
    }
}

/// Whether one voxel grid suits the whole group. Widely separated pieces may need different
/// levels of detail. Returns false without voxel sizes.
fn compact(
    scene: &ModelScene,
    placements: &[usize],
    policy: &Policy,
    config: &ModelConfig,
) -> bool {
    // Maximum span in finest voxels when `switch` is 1.
    const LONGEST: f32 = 1024.;
    let Some(&edge) = config.voxlets.edges.first() else {
        return false;
    };

    // Transform all eight corners of each placement's bounds to account for rotation.
    let (mut low, mut high) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for &id in placements {
        let placement = &scene.placements[id];
        let (from, to) = scene.surfaces[placement.surface].bounds;
        for corner in 0..8 {
            let upper = BVec3::new(corner & 1 != 0, corner & 2 != 0, corner & 4 != 0);
            let point = Vec3::select(upper, to, from);
            let point = placement.transform.transform_point3(point);
            (low, high) = (low.min(point), high.max(point));
        }
    }

    (high - low).max_element() * policy.switch <= LONGEST * edge
        && crate::voxels::Grid::covering(low, high, edge).is_ok()
}

/// Describes what stands out about a material that voxels don't store.
fn lost_as_voxels(material: &Material) -> Vec<&'static str> {
    // Smaller differences are hard to see at the distance where voxels take over.
    const NOTICEABLE: f32 = 0.2;
    let mapped = material.metallic_roughness_texture.is_some();
    let mut lost = vec![];
    if material.metallic > NOTICEABLE {
        lost.push(if mapped {
            "it may be metallic"
        } else {
            "it is metallic"
        });
    }
    if material.emissive != Vec3::ZERO {
        lost.push("it glows");
    }
    if mapped {
        lost.push("it has a roughness map");
    } else if material.roughness < VOXEL_ROUGHNESS - NOTICEABLE {
        lost.push("it is shiny");
    }
    lost
}

impl Part {
    fn label(&self) -> String {
        match (&self.set, &self.tag) {
            (Some(set), _) => format!("shared voxels \"{set}\""),
            (None, Some(tag)) => format!("part \"{tag}\""),
            (None, None) => "untagged part".into(),
        }
    }

    /// Copies this part for voxel baking, preserving placement order. Pass the original
    /// model and settings. Invalid indices can panic and material conversion can fail.
    pub fn source(&self, model: &SourceModel, config: &ModelConfig) -> Result<Source> {
        let contents = self.contents(&model.scene);
        let limit = config.voxlets.max_texture;
        let materials = contents.materials.iter();
        let meshes = contents.surfaces.iter();
        Ok(Source {
            materials: materials
                .map(|&id| model.bake_material(id, limit))
                .collect::<Result<_>>()?,
            meshes: meshes
                .map(|&(id, material)| crate::voxels::bake::Mesh {
                    vertices: model.meshes[id].vertices.clone(),
                    colors: model.meshes[id].colors.clone(),
                    faces: model.meshes[id].faces.clone(),
                    material,
                })
                .collect(),
            placements: contents.placements,
        })
    }

    /// Numbers surfaces and materials in order of first use by this part.
    pub fn contents(&self, scene: &ModelScene) -> Contents {
        let mut contents = Contents::default();
        let mut surfaces = BTreeMap::new();
        let mut materials = BTreeMap::new();
        for &id in &self.placements {
            let placement = &scene.placements[id];
            let mesh = *surfaces.entry(placement.surface).or_insert_with(|| {
                let from = scene.surfaces[placement.surface].material;
                let material = *materials.entry(from).or_insert_with(|| {
                    contents.materials.push(from);
                    contents.materials.len() - 1
                });
                contents.surfaces.push((placement.surface, material));
                contents.surfaces.len() - 1
            });
            contents.placements.push(crate::voxels::bake::Placement {
                mesh,
                transform: placement.transform,
                color: placement.color,
            });
        }
        contents
    }
}

/// The share of a scene that one part uses.
#[derive(Default)]
pub struct Contents {
    /// Positions in [`ModelScene::materials`].
    pub materials: Vec<usize>,
    /// Each pair gives the scene surface index and the part's local material index.
    pub surfaces: Vec<(usize, usize)>,
    /// Placements with mesh indices into this part's `surfaces`.
    pub placements: Vec<crate::voxels::bake::Placement>,
}

/// Returns the tag for one placement and where it was found.
fn find_tag<'a>(
    scene: &'a ModelScene,
    config: &ModelConfig,
    id: usize,
) -> Result<(Option<&'a str>, TagOrigin)> {
    let placement = &scene.placements[id];
    let surface = &scene.surfaces[placement.surface];
    let material = &scene.materials[surface.material];

    // An unknown explicit tag is an error even if a name would match.
    let properties = [
        (&placement.node_tag, TagOrigin::Object),
        (&surface.tag, TagOrigin::Primitive),
        (&surface.mesh_tag, TagOrigin::Mesh),
        (&material.tag, TagOrigin::Material),
    ];
    for (tag, origin) in properties {
        if let Some(tag) = tag {
            ensure!(
                config.tags.contains_key(tag),
                "{} has the tag \"{tag}\" ({origin}), which isn't in the settings",
                label("object", placement.node, placement.node_name.as_deref())
            );
            return Ok((Some(tag), origin));
        }
    }

    let names = [
        (&placement.node_name, TagOrigin::ObjectName),
        (&surface.name, TagOrigin::MeshName),
        (&material.name, TagOrigin::MaterialName),
    ];
    Ok(names
        .into_iter()
        .filter_map(|(name, origin)| Some((name.as_deref()?, origin)))
        .find(|(name, _)| config.tags.contains_key(*name))
        .map_or((None, TagOrigin::Default), |(name, origin)| {
            (Some(name), origin)
        }))
}

/// Groups nearby points into sets of at most `limit` points. Each set contains sorted
/// indices into `points`. The same input always gives the same groups. Empty input
/// gives one empty group. Panics if `limit` is zero.
pub fn divide(points: &[Vec3], limit: usize) -> Vec<Vec<usize>> {
    assert!(limit > 0, "a set must hold at least one point");
    let mut done = vec![];
    let mut waiting = vec![(0..points.len()).collect::<Vec<_>>()];
    while let Some(mut set) = waiting.pop() {
        if set.len() <= limit {
            set.sort_unstable();
            done.push(set);
            continue;
        }
        // Split along the longest axis so the left half fills whole groups.
        let (low, high) = set
            .iter()
            .fold((Vec3A::INFINITY, Vec3A::NEG_INFINITY), |(l, h), &i| {
                (l.min(points[i].into()), h.max(points[i].into()))
            });
        let axis = (high - low).max_position();
        set.sort_unstable_by(|&a, &b| points[a][axis].total_cmp(&points[b][axis]).then(a.cmp(&b)));
        let left = set.len().div_ceil(limit).div_ceil(2) * limit;
        let right = set.split_off(left.min(set.len() - 1));
        waiting.extend([right, set]);
    }
    done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warnings_name_what_voxels_lose() {
        let matte = Material {
            roughness: 1.,
            ..Default::default()
        };
        let lost = |change: fn(&mut Material)| {
            let mut material = matte.clone();
            change(&mut material);
            lost_as_voxels(&material).join(", ")
        };
        assert_eq!(lost(|_| ()), "");
        assert_eq!(lost(|m| m.roughness = 0.4), "it is shiny");
        assert_eq!(lost(|m| m.metallic = 1.), "it is metallic");
        assert_eq!(lost(|m| m.emissive.z = 3.), "it glows");
        let map = lost(|m| {
            m.metallic = 1.;
            m.metallic_roughness_texture = Some(0);
        });
        assert_eq!(map, "it may be metallic, it has a roughness map");
    }

    #[test]
    fn division_keeps_neighbours_together() {
        // Two clumps far apart, listed alternately.
        let points: Vec<_> = (0..20)
            .map(|i| Vec3::new((i % 2) as f32 * 100., i as f32 * 0.1, 0.))
            .collect();
        let sets = divide(&points, 10);
        assert_eq!(sets.len(), 2);
        assert_eq!(sets[0], (0..20).step_by(2).collect::<Vec<_>>());
        assert_eq!(sets[1], (1..20).step_by(2).collect::<Vec<_>>());
    }

    #[test]
    fn division_uses_few_sets_and_loses_nothing() {
        // Even points at identical positions must get separate entries.
        let points: Vec<_> = (0..2499)
            .map(|i| Vec3::new((i * 37 % 101) as f32, (i % 7) as f32, (i * 11 % 53) as f32))
            .collect();
        let sets = divide(&points, 256);
        assert_eq!(sets.len(), 10);
        assert!(sets.iter().all(|s| s.len() <= 256));
        let mut all = sets.concat();
        all.sort_unstable();
        assert_eq!(all, (0..2499).collect::<Vec<_>>());
        assert_eq!(divide(&[Vec3::ONE; 5], 2).len(), 3);
        assert_eq!(divide(&[Vec3::ONE; 2], 1), [vec![0], vec![1]]);
    }
}

//! Matches tags to settings and divides a model into parts.
use crate::{Model, ModelConfig, Policy, Scene, import::label};
use anyhow::{Result, ensure};
use glam::{Vec3, Vec3A};
use std::{collections::BTreeMap, fmt};
use voxlets_bake::Source;

/// Where a placement's tag came from, in order of priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TagOrigin {
    /// `bake_tag` on the scene object.
    Object,
    /// `bake_tag` on one group of triangles in the mesh.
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
    /// Positions in [`Scene::placements`], in increasing order.
    pub placements: Vec<usize>,
}

/// How to bake a model: every placement belongs to exactly one part.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelPlan {
    pub parts: Vec<Part>,
    /// Where each placement's tag came from, matching [`Scene::placements`].
    pub origins: Vec<TagOrigin>,
}

impl ModelPlan {
    /// Finds the settings for every placement. A `bake_tag` property wins over names,
    /// and objects win over meshes, which win over materials.
    ///
    /// Returns an error for a `bake_tag` that the settings don't list, and for parts
    /// that need voxels when the settings give no voxel sizes.
    pub fn new(scene: &Scene, config: &ModelConfig) -> Result<Self> {
        config.validate()?;

        // Group placements by tag. Untagged placements form a group of their own.
        let mut groups = BTreeMap::<Option<String>, Vec<usize>>::new();
        let mut origins = Vec::with_capacity(scene.placements.len());
        for id in 0..scene.placements.len() {
            let (tag, origin) = find_tag(scene, config, id)?;
            groups.entry(tag.map(str::to_owned)).or_default().push(id);
            origins.push(origin);
        }

        // Divide the large groups by position.
        let mut parts = vec![];
        for (tag, placements) in groups {
            let policy = config.policy(tag.as_deref());
            let centers = |&id: &usize| {
                let p = &scene.placements[id];
                let (low, high) = scene.surfaces[p.surface].bounds;
                p.transform.transform_point3(0.5 * (low + high))
            };
            let sets = match policy.split {
                Some(limit) if placements.len() > limit as usize => {
                    let centers: Vec<_> = placements.iter().map(centers).collect();
                    divide(&centers, limit as usize)
                        .into_iter()
                        .map(|set| set.into_iter().map(|i| placements[i]).collect())
                        .collect()
                }
                _ => vec![placements],
            };
            parts.extend(sets.into_iter().map(|placements| Part {
                tag: tag.clone(),
                policy,
                placements,
            }));
        }

        if let Some(part) = parts.iter().find(|p| p.policy.uses.voxlets()) {
            ensure!(
                !config.voxlets.edges.is_empty(),
                "{} needs voxels. Set voxlets.edges to the voxel sizes, finest first",
                part.label()
            );
        }
        Ok(Self { parts, origins })
    }

    /// Describes each part in plain text, for checking tags before a long bake.
    pub fn describe(&self, scene: &Scene) -> String {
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
            text += &format!(
                "{i:3}  {}  from {}  {} placements  {triangles} triangles  {:?}\n",
                part.label(),
                origins.join(" and "),
                part.placements.len(),
                part.policy.uses,
            );
        }
        text
    }
}

impl Part {
    fn label(&self) -> String {
        match &self.tag {
            Some(tag) => format!("part \"{tag}\""),
            None => "untagged part".into(),
        }
    }

    /// Copies only this part's geometry and materials, ready for the voxel baker.
    /// Placements keep their order.
    pub fn source(&self, model: &Model, config: &ModelConfig) -> Result<Source> {
        let contents = self.contents(&model.scene);
        let limit = config.voxlets.max_texture;
        let materials = contents.materials.iter();
        let meshes = contents.surfaces.iter();
        Ok(Source {
            materials: materials
                .map(|&id| model.bake_material(id, limit))
                .collect::<Result<_>>()?,
            meshes: meshes
                .map(|&(id, material)| voxlets_bake::Mesh {
                    vertices: model.meshes[id].vertices.clone(),
                    faces: model.meshes[id].faces.clone(),
                    material,
                })
                .collect(),
            placements: contents.placements,
        })
    }

    /// Lists what this part uses, numbered in the order its placements use it.
    pub(crate) fn contents(&self, scene: &Scene) -> Contents {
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
            contents.placements.push(voxlets_bake::Placement {
                mesh,
                transform: placement.transform,
            });
        }
        contents
    }
}

/// The share of a scene that one part uses.
#[derive(Default)]
pub(crate) struct Contents {
    /// Positions in [`Scene::materials`].
    pub materials: Vec<usize>,
    /// Positions in [`Scene::surfaces`], each with a position in `materials`.
    pub surfaces: Vec<(usize, usize)>,
    /// Placements of `surfaces`.
    pub placements: Vec<voxlets_bake::Placement>,
}

/// Returns the tag for one placement and where it was found.
fn find_tag<'a>(
    scene: &'a Scene,
    config: &ModelConfig,
    id: usize,
) -> Result<(Option<&'a str>, TagOrigin)> {
    let placement = &scene.placements[id];
    let surface = &scene.surfaces[placement.surface];
    let material = &scene.materials[surface.material];

    // A property is an explicit request, so a tag missing from the settings is a mistake.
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

/// Divides points into nearby sets of at most `limit`. Each set lists positions in
/// `points` in increasing order. The same points always give the same sets.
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
        // Cut across the longest side, leaving whole multiples of the limit on the
        // left so the sets stay as full as possible.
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
        // Repeated positions check that ties are settled the same way each time.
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

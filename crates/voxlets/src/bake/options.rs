//! Authoring policies. Only the selected geometry and resolved fits reach the bakers.
use super::*;
use std::collections::BTreeMap;

/// Project-defined names, keyed by index in the source. A mesh (one primitive)
/// may override its material's tag. These bindings never use Bevy's MeshTag.
#[derive(Clone, Debug, Default)]
pub struct BakeTags {
    pub materials: BTreeMap<usize, String>,
    pub meshes: BTreeMap<usize, String>,
}

/// Unspecified fields inherit the asset defaults. The base policy is to
/// include all supplied geometry and fit scalar extinction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct TagOptions {
    pub include: Option<bool>,
    pub fit: Option<Fit>,
}

/// One grid per level, shared by every included primitive.
#[derive(Clone, Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default, deny_unknown_fields)
)]
pub struct BakeOptions {
    /// Cell edges in source units, finest first. Double the edge at each mip.
    pub edges: Vec<f32>,
    /// A square grid of strata per axis, for 3 × samples_per_axis² rays per cell.
    pub samples_per_axis: u32,
    pub seed: u32,
    /// Make every voxel opaque and leave out some of the thin ones. See [`Settings::solid`].
    pub solid: bool,
    /// Sets how much of a voxel must be covered to guarantee the baker keeps it.
    /// Applies only when [`Self::solid`] is true. See [`Settings::keep_filled`].
    pub keep_filled: KeepFilled,
    pub defaults: TagOptions,
    pub tags: BTreeMap<String, TagOptions>,
}

impl Default for BakeOptions {
    fn default() -> Self {
        let settings = Settings::default();
        Self {
            edges: vec![],
            samples_per_axis: settings.samples,
            seed: settings.seed,
            solid: settings.solid,
            keep_filled: settings.keep_filled,
            defaults: TagOptions::default(),
            tags: BTreeMap::new(),
        }
    }
}

/// A resolved recipe and its immutable acceleration structure. Reuse this
/// value for CPU and GPU comparisons without resolving names or rebuilding.
pub struct BakePlan {
    prepared: Prepared,
    edges: Vec<f32>,
    settings: Settings,
    mixed: bool,
}

impl BakeOptions {
    /// Return the selected fit, or None when this tag is excluded.
    pub fn resolve(&self, tag: Option<&str>) -> Option<Fit> {
        let local = tag
            .and_then(|name| self.tags.get(name))
            .copied()
            .unwrap_or_default();
        local
            .include
            .or(self.defaults.include)
            .unwrap_or(true)
            .then_some(local.fit.or(self.defaults.fit).unwrap_or(Fit::Scalar))
    }

    /// A mesh tag replaces its material tag. Missing tags use the defaults.
    /// Unused rules are allowed so one recipe can serve multiple specimens.
    pub fn prepare(&self, source: &Source, tags: &BakeTags) -> Result<BakePlan> {
        validate_edges(&self.edges)?;
        ensure!(
            (1..=32).contains(&self.samples_per_axis),
            "samples_per_axis must be in 1..=32"
        );
        ensure!(
            tags.materials.keys().all(|&i| i < source.materials.len()),
            "unknown material index in BakeTags"
        );
        ensure!(
            tags.meshes.keys().all(|&i| i < source.meshes.len()),
            "unknown mesh index in BakeTags"
        );
        ensure!(
            self.tags
                .keys()
                .chain(tags.meshes.values())
                .chain(tags.materials.values())
                .all(|s| !s.trim().is_empty()),
            "empty bake tag"
        );

        let mut placed = vec![false; source.meshes.len()];
        for p in &source.placements {
            ensure!(p.mesh < placed.len(), "missing mesh");
            placed[p.mesh] = true;
        }
        let fits: Vec<_> = source
            .meshes
            .iter()
            .enumerate()
            .map(|(i, mesh)| {
                if !placed[i] {
                    return None;
                }
                let tag = tags
                    .meshes
                    .get(&i)
                    .or_else(|| tags.materials.get(&mesh.material));
                self.resolve(tag.map(String::as_str))
            })
            .collect();
        let directional = fits.contains(&Some(Fit::Directional));
        let scalar = fits.contains(&Some(Fit::Scalar));
        ensure!(scalar || directional, "no included placements");
        let settings = Settings {
            fit: if directional {
                Fit::Directional
            } else {
                Fit::Scalar
            },
            samples: self.samples_per_axis,
            seed: self.seed,
            solid: self.solid,
            keep_filled: self.keep_filled,
        };
        let prepared = Prepared::build(source, Some((&fits, settings.fit)))?;
        let plan = BakePlan {
            prepared,
            edges: self.edges.clone(),
            settings,
            mixed: directional && scalar,
        };
        for &edge in &self.edges {
            plan.validate(plan.prepared.grid(edge)?)?;
        }
        Ok(plan)
    }
}

impl BakePlan {
    fn validate(&self, grid: Grid) -> Result<()> {
        self.settings.validate(grid)?;
        if self.mixed {
            // Replicated scalar rates use all three sets of rays and can
            // exceed the peak of an individually fitted half-precision axis.
            let n = self.settings.samples;
            let peak = (6. * (n * n) as f32).ln() / grid.edge;
            ensure!(
                peak <= 65504.,
                "mixed extinction would overflow half precision"
            );
        }
        Ok(())
    }

    /// Mixed assets use the directional layout. Scalar cells have three equal rates.
    pub fn fit(&self) -> Fit {
        self.settings.fit
    }
    pub fn bake(&self) -> Result<Voxels> {
        self.prepared.bake(&self.edges, self.settings)
    }
    pub fn cpu_level(&self, grid: Grid) -> Result<Level> {
        self.validate(grid)?;
        self.prepared.cpu_level(grid, self.settings)
    }
    #[cfg(feature = "gpu")]
    pub fn bake_gpu(&self, gpu: &GpuBaker) -> Result<Voxels> {
        gpu.bake(&self.prepared, &self.edges, self.settings)
    }
}

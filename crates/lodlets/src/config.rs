//! Bake settings shared by model files and geometry already on the GPU.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};
use voxlets::{Fit, MAX_LEVELS};

/// How to draw a part of a model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Use {
    /// Triangles at every distance, until the part is too small to see.
    #[default]
    Meshlets,
    /// Voxels at every distance.
    Voxlets,
    /// Triangles near the camera and voxels further away.
    Both,
}

impl Use {
    /// Whether to bake meshlets for this part.
    pub fn meshlets(self) -> bool {
        self != Self::Voxlets
    }
    /// Whether to bake voxels for this part.
    pub fn voxlets(self) -> bool {
        self != Self::Meshlets
    }
}

/// Voxel sizes and sampling, shared by the whole model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoxletSettings {
    /// Up to 32 positive voxel widths in model units, finest first. Double each width
    /// to get the next one, for example `[0.05, 0.10, 0.20]`.
    /// Required if any part uses voxels.
    ///
    /// Smaller voxels let triangles turn into voxels closer to the camera. With 5 cm voxels,
    /// high quality and the default [`Policy::switch`], the change is halfway at about 65 m
    /// in a 1080-pixel-high image with a 45° view. Adding a finer size can speed up drawing
    /// at middle distances. It takes about four times the space of the previous finest size.
    pub edges: Vec<f32>,
    /// Samples along each side of a voxel face, from 1 to 32. Doubling this number
    /// quadruples the number of rays per voxel.
    pub samples_per_axis: u32,
    /// Changes the random sample positions. The same seed gives the same bake.
    pub seed: u32,
    /// Maximum texture width and height in pixels. Must be positive. Larger textures are
    /// halved until they fit, which saves memory but can blur fine cutouts.
    pub max_texture: u32,
}

impl Default for VoxletSettings {
    fn default() -> Self {
        Self {
            edges: vec![],
            samples_per_axis: 8,
            seed: 1,
            max_texture: 2048,
        }
    }
}

/// Limits on meshlets, the small groups of triangles drawn or skipped together.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MeshletSettings {
    /// Maximum vertices per meshlet, from 3 to 256.
    pub max_vertices: u32,
    /// Maximum triangles per meshlet, from 1 to 256.
    pub max_triangles: u32,
    /// Number of meshlets to simplify together, from 2 to 64. Larger groups can remove
    /// more triangles but change detail in bigger steps.
    pub group_size: u32,
}

impl Default for MeshletSettings {
    fn default() -> Self {
        Self {
            max_vertices: 128,
            max_triangles: 128,
            group_size: 16,
        }
    }
}

/// Settings for one tag. Missing values come from [`ModelConfig::defaults`], and
/// then from the values described on [`Policy`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TagPolicy {
    #[serde(rename = "use")]
    pub uses: Option<Use>,
    pub switch: Option<f32>,
    pub keep_area: Option<f32>,
    pub grow: Option<f32>,
    pub fade_out: Option<f32>,
    pub split: Option<u32>,
    pub merge: Option<bool>,
    pub fit: Option<Fit>,
    pub solid: Option<bool>,
    pub compact: Option<bool>,
    pub normal_weight: Option<f32>,
    pub uv_weight: Option<f32>,
    pub color_weight: Option<f32>,
    pub far: Option<bool>,
}

/// Complete settings for a part, with every default filled in.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// How to draw the part. Meshlets by default.
    pub uses: Use,
    /// For [`Use::Both`], multiplies the on-screen voxel width at which the change to
    /// voxels is halfway complete. Use 2 to switch at about half the usual distance.
    /// Must be positive. Defaults to 1.
    pub switch: f32,
    /// The share of surface area that simpler triangles must keep, from 0 to 1.
    /// Zero sets no limit. The default is 0.8 for parts using both and 0 for others.
    pub keep_area: f32,
    /// Enlarges the leaves or needles that remain as triangles simplify, to make up for those
    /// that are gone. This is the share of surface area to aim for, from 0 to 1. Try 0.9 for a
    /// tree that takes many triangles or looks bare at a middle distance. Defaults to 0, which
    /// turns it off. Use a value above [`Self::keep_area`], because simpler triangles that keep
    /// less than that are never drawn.
    ///
    /// Use it only for parts made entirely of small separate pieces. Trunks and branches need a
    /// tag of their own without it, or they can swell too.
    pub grow: f32,
    /// For [`Use::Meshlets`], multiplies the width in pixels at which each placement fades.
    /// The width is that of a square covering the same area, so a long, thin twig can
    /// fade while it still looks long. Use 2 to fade sooner or 0 to disable fading.
    /// Must be nonnegative. Defaults to 1.
    pub fade_out: f32,
    /// Maximum placements per part, at least 1. Larger groups split by position so
    /// nearby placements change detail together. Defaults to `None` (no splitting).
    pub split: Option<u32>,
    /// Whether a split group that turns into voxels is also saved as one merged set of voxels,
    /// which replaces the pieces once all of them have turned. It draws much faster from afar,
    /// but takes about as much memory again. Defaults to true.
    ///
    /// Groups that are too spread out are never merged: those longer than 1024 of the finest
    /// voxels, divided by [`Self::switch`], or too large for one voxel grid. Turn this off if
    /// you split a model because it's too large for the GPU to bake at once.
    pub merge: bool,
    /// How much of a voxel looks solid. The default, scalar, uses one value for all
    /// views. Use directional for flat sheets that look thin edge-on.
    pub fit: Fit,
    /// Whether to make every voxel opaque and leave out some of the thin ones, chosen at random.
    /// Such voxels draw faster, take less space and flicker less. Turn this on for leaves,
    /// needles and grass. Leave it off for closed surfaces such as rocks, which would get holes,
    /// and for thin things only a few voxels wide, which could disappear. Far meshes made from
    /// solid voxels are a little coarser. Defaults to false.
    pub solid: bool,
    /// Whether to save the voxels in a smaller format. They then usually need half to two
    /// thirds of the memory, but their shading and density are rounded a little. Models that
    /// go straight from the GPU to the screen ignore this. Defaults to false.
    pub compact: bool,
    /// Weight for preserving shading as triangles simplify. Must be nonnegative. Defaults to 0.5.
    pub normal_weight: f32,
    /// Weight for preserving texture coordinates. Must be nonnegative. Defaults to 1.
    pub uv_weight: f32,
    /// Higher values give vertex colours more influence when reducing the triangle count.
    /// Must be finite and non-negative. Defaults to 0.5. Ignored without vertex colours.
    pub color_weight: f32,
    /// Whether this part's voxels join the group's far mesh. Defaults to true.
    pub far: bool,
}

/// Every setting for baking a model. Load one from YAML with [`ModelConfig::for_model`],
/// or fill it in directly for geometry already on the GPU.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelConfig {
    pub voxlets: VoxletSettings,
    pub meshlets: MeshletSettings,
    /// Used where a tag has no value of its own, and for parts with no tag.
    pub defaults: TagPolicy,
    /// Settings for each tag name. Names match exactly, including capitals.
    pub tags: BTreeMap<String, TagPolicy>,
    /// Names of materials that the app will replace with ones that need texture coordinates
    /// or tangents, such as a bark shader with its own textures. A mesh normally keeps them
    /// only if its material in the model needs them, because they take up memory. Names that
    /// match nothing are ignored.
    pub keep_uvs: BTreeSet<String>,
}

impl ModelConfig {
    /// Parses YAML and rejects unknown settings, invalid values and blank tag names.
    pub fn from_yaml(text: &str) -> Result<Self> {
        let config: Self = yaml_serde::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// For `pine.glb`, looks beside the model for `pine.bake.yaml`, then `bake.yaml`.
    /// Returns `None` if neither file is found.
    pub fn find(model: &Path) -> Option<PathBuf> {
        [
            model.with_extension("bake.yaml"),
            model.with_file_name("bake.yaml"),
        ]
        .into_iter()
        .find(|path| path.is_file())
    }

    /// Returns the settings and their path, or the defaults and `None` if no file is found.
    /// Returns an error if the selected file is unreadable or invalid.
    pub fn for_model(model: &Path) -> Result<(Self, Option<PathBuf>)> {
        let Some(path) = Self::find(model) else {
            return Ok((Self::default(), None));
        };
        let text =
            fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        let config = Self::from_yaml(&text)
            .with_context(|| format!("invalid settings in {}", path.display()))?;
        Ok((config, Some(path)))
    }

    /// Fills in missing settings for a tag. Both `None` and unknown names use the defaults.
    pub fn policy(&self, tag: Option<&str>) -> Policy {
        let own = tag
            .and_then(|name| self.tags.get(name))
            .copied()
            .unwrap_or_default();
        let base = &self.defaults;
        let uses = own.uses.or(base.uses).unwrap_or_default();
        let keep = if uses == Use::Both { 0.8 } else { 0. };
        Policy {
            uses,
            switch: own.switch.or(base.switch).unwrap_or(1.),
            keep_area: own.keep_area.or(base.keep_area).unwrap_or(keep),
            grow: own.grow.or(base.grow).unwrap_or(0.),
            fade_out: own.fade_out.or(base.fade_out).unwrap_or(1.),
            split: own.split.or(base.split),
            merge: own.merge.or(base.merge).unwrap_or(true),
            fit: own.fit.or(base.fit).unwrap_or(Fit::Scalar),
            solid: own.solid.or(base.solid).unwrap_or(false),
            compact: own.compact.or(base.compact).unwrap_or(false),
            normal_weight: own.normal_weight.or(base.normal_weight).unwrap_or(0.5),
            uv_weight: own.uv_weight.or(base.uv_weight).unwrap_or(1.),
            color_weight: own.color_weight.or(base.color_weight).unwrap_or(0.5),
            far: own.far.or(base.far).unwrap_or(true),
        }
    }

    /// Rejects invalid settings and blank tag names. An empty list of voxel sizes is
    /// allowed until a model plan calls for voxels.
    pub fn validate(&self) -> Result<()> {
        let v = &self.voxlets;
        ensure!(
            v.edges.iter().all(|e| e.is_finite() && *e > 0.)
                && v.edges.windows(2).all(|pair| pair[0] * 2. == pair[1]),
            "voxlets.edges must be positive, finest first, each twice the one before"
        );
        ensure!(
            v.edges.len() <= MAX_LEVELS,
            "voxlets.edges has more than {MAX_LEVELS} sizes"
        );
        ensure!(
            (1..=32).contains(&v.samples_per_axis),
            "voxlets.samples_per_axis must be 1 to 32"
        );
        ensure!(v.max_texture > 0, "voxlets.max_texture must be positive");

        let m = &self.meshlets;
        ensure!(
            (3..=256).contains(&m.max_vertices),
            "meshlets.max_vertices must be 3 to 256"
        );
        ensure!(
            (1..=256).contains(&m.max_triangles),
            "meshlets.max_triangles must be 1 to 256"
        );
        ensure!(
            (2..=64).contains(&m.group_size),
            "meshlets.group_size must be 2 to 64"
        );

        self.defaults.validate("defaults")?;
        for (name, policy) in &self.tags {
            ensure!(!name.trim().is_empty(), "a tag has an empty name");
            policy.validate(&format!("tags.{name}"))?;
        }
        Ok(())
    }
}

impl Policy {
    /// Returns an error if any value is out of range.
    pub(crate) fn validate(&self, place: &str) -> Result<()> {
        TagPolicy {
            uses: Some(self.uses),
            switch: Some(self.switch),
            keep_area: Some(self.keep_area),
            grow: Some(self.grow),
            fade_out: Some(self.fade_out),
            split: self.split,
            merge: Some(self.merge),
            fit: Some(self.fit),
            solid: Some(self.solid),
            compact: Some(self.compact),
            normal_weight: Some(self.normal_weight),
            uv_weight: Some(self.uv_weight),
            color_weight: Some(self.color_weight),
            far: Some(self.far),
        }
        .validate(place)
    }
}

impl TagPolicy {
    fn validate(&self, place: &str) -> Result<()> {
        ensure!(
            self.switch.is_none_or(|x| x.is_finite() && x > 0.),
            "{place}.switch must be more than zero"
        );
        for (name, value) in [("keep_area", self.keep_area), ("grow", self.grow)] {
            ensure!(
                value.is_none_or(|x| (0. ..=1.).contains(&x)),
                "{place}.{name} must be 0 to 1"
            );
        }
        ensure!(self.split != Some(0), "{place}.split must be at least 1");
        for (name, value) in [
            ("fade_out", self.fade_out),
            ("normal_weight", self.normal_weight),
            ("uv_weight", self.uv_weight),
            ("color_weight", self.color_weight),
        ] {
            ensure!(
                value.is_none_or(|x| x.is_finite() && x >= 0.),
                "{place}.{name} must be zero or more"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PINE: &str = "
voxlets:
  edges: [0.05, 0.10, 0.20]
meshlets: { group_size: 8 }
defaults: { use: meshlets, uv_weight: 2, grow: 0.5 }
tags:
  Wood: {}
  Foliage: { use: both, split: 256, switch: 1.5, uv_weight: 0, grow: 0.9 }
  Moss: { use: voxlets, fit: directional, solid: true, compact: true, far: false }
  Petals: { color_weight: 4 }
";

    #[test]
    fn tags_override_defaults() {
        let config = ModelConfig::from_yaml(PINE).unwrap();
        assert_eq!(config.voxlets.edges, [0.05, 0.1, 0.2]);
        assert_eq!(config.voxlets.samples_per_axis, 8);
        assert_eq!(config.meshlets.group_size, 8);
        assert_eq!(config.meshlets.max_triangles, 128);

        let foliage = config.policy(Some("Foliage"));
        assert_eq!(foliage.uses, Use::Both);
        assert_eq!(foliage.switch, 1.5);
        assert_eq!((foliage.keep_area, foliage.uv_weight), (0.8, 0.));
        assert_eq!((foliage.split, foliage.grow), (Some(256), 0.9));

        let wood = config.policy(Some("Wood"));
        assert_eq!(wood.uses, Use::Meshlets);
        assert_eq!((wood.keep_area, wood.grow, wood.uv_weight), (0., 0.5, 2.));
        assert_eq!(wood, config.policy(None));
        let petals = config.policy(Some("Petals"));
        assert_eq!((petals.color_weight, wood.color_weight), (4., 0.5));

        let moss = config.policy(Some("Moss"));
        assert_eq!((moss.fit, moss.far), (Fit::Directional, false));
        assert_eq!((moss.compact, wood.compact), (true, false));
        assert_eq!((moss.solid, wood.solid), (true, false));
        assert_eq!(moss.switch, 1.);
    }

    #[test]
    fn mistakes_are_errors() {
        for (text, expected) in [
            ("voxlet: {}", "voxlet"),
            ("tags: { Wood: { uses: both } }", "uses"),
            ("defaults: { use: mesh }", "mesh"),
            ("defaults: { switch: soon }", "soon"),
            ("defaults: { switch: 0 }", "defaults.switch"),
            ("tags: { Wood: { split: 0 } }", "tags.Wood.split"),
            ("tags: { Wood: { keep_area: 1.1 } }", "tags.Wood.keep_area"),
            ("tags: { Leaf: { grow: -0.1 } }", "tags.Leaf.grow"),
            ("defaults: { color_weight: -1 }", "defaults.color_weight"),
            ("tags: { '': {} }", "empty name"),
            ("voxlets: { edges: [0.1, 0.3] }", "voxlets.edges"),
            ("voxlets: { edges: [0.2, 0.1] }", "voxlets.edges"),
            ("voxlets: { samples_per_axis: 33 }", "samples_per_axis"),
            ("meshlets: { max_vertices: 2 }", "max_vertices"),
            ("meshlets: { group_size: 65 }", "group_size"),
        ] {
            let error = format!("{:#}", ModelConfig::from_yaml(text).unwrap_err());
            assert!(error.contains(expected), "{text}: {error}");
        }

        let mut config = ModelConfig::default();
        config.voxlets.edges = (0..33).map(|i| 2f32.powi(i - 20)).collect();
        assert!(config.validate().is_err());
        config.voxlets.edges.pop();
        config.validate().unwrap();
    }

    #[test]
    fn a_saved_config_reads_back_unchanged() {
        let config = ModelConfig::from_yaml(PINE).unwrap();
        let text = yaml_serde::to_string(&config).unwrap();
        assert_eq!(ModelConfig::from_yaml(&text).unwrap(), config);
    }

    #[test]
    fn the_nearest_settings_file_wins() {
        let dir = std::env::temp_dir().join(format!("lodlets-config-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let model = dir.join("old.pine.glb");
        let size = |path: &Path| ModelConfig::for_model(path).unwrap().0.meshlets.group_size;

        assert_eq!(ModelConfig::for_model(&model).unwrap().1, None);
        fs::write(dir.join("bake.yaml"), "meshlets: { group_size: 4 }").unwrap();
        assert_eq!(size(&model), 4);
        fs::write(
            dir.join("old.pine.bake.yaml"),
            "meshlets: { group_size: 6 }",
        )
        .unwrap();
        assert_eq!(size(&model), 6);
        assert_eq!(size(&dir.join("rock.glb")), 4);
        fs::remove_dir_all(&dir).unwrap();
    }
}

//! Bake settings shared by model files and geometry already on the GPU.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
use voxlets_bake::{Fit, MAX_LEVELS};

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
    /// Returns whether the part needs triangles to draw.
    pub fn meshlets(self) -> bool {
        self != Self::Voxlets
    }
    /// Returns whether the part needs a voxel bake.
    pub fn voxlets(self) -> bool {
        self != Self::Meshlets
    }
}

/// When a part that uses both changes from triangles to voxels.
/// In YAML, write `auto` or a number of pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Switch {
    /// Change once simpler triangles would lose too much of the surface.
    #[default]
    Auto,
    /// Change when the smallest voxel is this many pixels wide on screen.
    Pixels(f32),
}

impl Serialize for Switch {
    fn serialize<S: Serializer>(&self, out: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Auto => out.serialize_str("auto"),
            Self::Pixels(size) => out.serialize_f32(*size),
        }
    }
}

impl<'de> Deserialize<'de> for Switch {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Value {
            Pixels(f32),
            Word(String),
        }
        match Value::deserialize(input)? {
            Value::Pixels(size) => Ok(Self::Pixels(size)),
            Value::Word(word) if word == "auto" => Ok(Self::Auto),
            Value::Word(word) => Err(serde::de::Error::custom(format!(
                "expected `auto` or a size in pixels, got `{word}`"
            ))),
        }
    }
}

/// Voxel sizes and sampling, shared by the whole model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VoxletSettings {
    /// Voxel widths in model units, finest first. Each must be twice the one before.
    /// Required if any part uses voxels.
    pub edges: Vec<f32>,
    /// Rays per voxel are three times the square of this number, which can be 1 to 32.
    pub samples_per_axis: u32,
    /// Changes the random sample positions. The same seed gives the same bake.
    pub seed: u32,
    /// The largest texture width or height to read while baking. Larger textures are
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
    /// Most vertices in a meshlet, from 3 to 256.
    pub max_vertices: u32,
    /// Most triangles in a meshlet, from 1 to 256.
    pub max_triangles: u32,
    /// Meshlets simplified together, from 2 to 64. Larger groups simplify better but
    /// change detail in bigger steps.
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
    pub switch: Option<Switch>,
    pub keep_area: Option<f32>,
    pub fade_out: Option<f32>,
    pub split: Option<u32>,
    pub fit: Option<Fit>,
    pub normal_weight: Option<f32>,
    pub uv_weight: Option<f32>,
    pub far: Option<bool>,
}

/// Complete settings for a part, with every default filled in.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// How to draw the part. Meshlets by default.
    pub uses: Use,
    /// When a part using both changes to voxels. Automatic by default.
    pub switch: Switch,
    /// The share of surface area that simpler triangles must keep, from 0 to 1.
    /// Zero sets no limit. The default is 0.8 for parts using both and 0 for others.
    pub keep_area: f32,
    /// The size in pixels at which a part drawn only as triangles fades out.
    /// Zero never fades it. The default is 1.
    pub fade_out: f32,
    /// Most placements in one part. A tag with more is divided into nearby groups that
    /// change detail separately. `None`, the default, never divides.
    pub split: Option<u32>,
    /// How voxels store coverage. Scalar by default. Use directional for flat cards.
    pub fit: Fit,
    /// How strongly simplification protects shading. The default is 0.5.
    pub normal_weight: f32,
    /// How strongly simplification protects texture positions. The default is 1.
    pub uv_weight: f32,
    /// Whether voxels from this part join the distant mesh. True by default.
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
}

impl ModelConfig {
    /// Reads and checks YAML settings. Unknown names are errors, so typing mistakes
    /// don't silently change a bake.
    pub fn from_yaml(text: &str) -> Result<Self> {
        let config: Self = yaml_serde::from_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// Finds the settings file for a model. Looks for `<model>.bake.yaml` beside the
    /// model, then `bake.yaml` in the same folder.
    pub fn find(model: &Path) -> Option<PathBuf> {
        [
            model.with_extension("bake.yaml"),
            model.with_file_name("bake.yaml"),
        ]
        .into_iter()
        .find(|path| path.is_file())
    }

    /// Loads the settings found by [`ModelConfig::find`], or the defaults if there
    /// are none. Also returns the path of the file used.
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

    /// Returns the complete settings for a tag, or for untagged parts if `None`.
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
            switch: own.switch.or(base.switch).unwrap_or_default(),
            keep_area: own.keep_area.or(base.keep_area).unwrap_or(keep),
            fade_out: own.fade_out.or(base.fade_out).unwrap_or(1.),
            split: own.split.or(base.split),
            fit: own.fit.or(base.fit).unwrap_or(Fit::Scalar),
            normal_weight: own.normal_weight.or(base.normal_weight).unwrap_or(0.5),
            uv_weight: own.uv_weight.or(base.uv_weight).unwrap_or(1.),
            far: own.far.or(base.far).unwrap_or(true),
        }
    }

    /// Checks that every value is in range. Missing voxel sizes are allowed here,
    /// because a model may not use voxels.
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
            fade_out: Some(self.fade_out),
            split: self.split,
            fit: Some(self.fit),
            normal_weight: Some(self.normal_weight),
            uv_weight: Some(self.uv_weight),
            far: Some(self.far),
        }
        .validate(place)
    }
}

impl TagPolicy {
    fn validate(&self, place: &str) -> Result<()> {
        if let Some(Switch::Pixels(size)) = self.switch {
            ensure!(
                size.is_finite() && size > 0.,
                "{place}.switch must be `auto` or a positive size in pixels"
            );
        }
        ensure!(
            self.keep_area.is_none_or(|x| (0. ..=1.).contains(&x)),
            "{place}.keep_area must be 0 to 1"
        );
        ensure!(self.split != Some(0), "{place}.split must be at least 1");
        for (name, value) in [
            ("fade_out", self.fade_out),
            ("normal_weight", self.normal_weight),
            ("uv_weight", self.uv_weight),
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
defaults: { use: meshlets, uv_weight: 2 }
tags:
  Wood: {}
  Foliage: { use: both, split: 256, switch: 1.5, uv_weight: 0 }
  Moss: { use: voxlets, fit: directional, far: false }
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
        assert_eq!(foliage.switch, Switch::Pixels(1.5));
        assert_eq!((foliage.keep_area, foliage.uv_weight), (0.8, 0.));
        assert_eq!(foliage.split, Some(256));

        let wood = config.policy(Some("Wood"));
        assert_eq!(wood.uses, Use::Meshlets);
        assert_eq!((wood.keep_area, wood.uv_weight), (0., 2.));
        assert_eq!(wood, config.policy(None));

        let moss = config.policy(Some("Moss"));
        assert_eq!((moss.fit, moss.far), (Fit::Directional, false));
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
        let dir = std::env::temp_dir().join(format!("voxlets-config-{}", std::process::id()));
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

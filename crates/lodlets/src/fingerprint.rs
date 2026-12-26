//! Compare fingerprints to decide whether a saved model needs baking again.
use crate::ModelConfig;
#[cfg(feature = "import")]
use crate::import::used_images;
#[cfg(feature = "import")]
use anyhow::Context;
use anyhow::Result;
#[cfg(feature = "import")]
use gltf::{Gltf, buffer, image};
#[cfg(feature = "import")]
use std::{fs, path::Path};
use twox_hash::XxHash3_128;

/// Bump this whenever a baker change can alter the output for unchanged inputs.
const REVISION: u32 = 9;

impl ModelConfig {
    /// Identifies a bake by its source and settings. Pass `file_identity` for a glTF
    /// file. For a generated model, pass bytes that change with every input, including vertex
    /// and placement colours. Returns an error if the settings cannot be serialised.
    pub fn fingerprint(&self, identity: &[u8]) -> Result<[u8; 16]> {
        let mut hash = XxHash3_128::new();
        add(&mut hash, &REVISION.to_le_bytes());
        add(&mut hash, identity);
        add(&mut hash, &serde_json::to_vec(self)?);
        Ok(hash.finish_128().to_le_bytes())
    }
}

/// Identifies a glTF file by its contents, external buffers and images used for baking.
/// Renaming the file or editing an unused external image leaves the identity unchanged.
/// Returns an error if the model can't be parsed or a required file can't be read.
#[cfg(feature = "import")]
pub fn file_identity(path: &Path) -> Result<[u8; 16]> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let context = || format!("reading the files that {} uses", path.display());
    let document = Gltf::from_slice(&bytes).with_context(context)?.document;
    let mut hash = XxHash3_128::new();
    add(&mut hash, &bytes);

    // Only follow external references. The file bytes already include embedded data.
    let buffers = document.buffers().filter_map(|b| match b.source() {
        buffer::Source::Uri(uri) => Some(uri),
        buffer::Source::Bin => None,
    });
    let used = used_images(&document, &bytes).with_context(context)?;
    let images = document.images().filter(|i| used.contains(&i.index()));
    let images = images.filter_map(|i| match i.source() {
        image::Source::Uri { uri, .. } => Some(uri),
        image::Source::View { .. } => None,
    });
    for uri in buffers
        .chain(images)
        .filter(|uri| !uri.starts_with("data:"))
    {
        let data = buffer::Data::from_source(buffer::Source::Uri(uri), path.parent());
        add(&mut hash, &data.with_context(|| format!("reading {uri}"))?);
    }
    Ok(hash.finish_128().to_le_bytes())
}

/// Prefix each input with its length so the hash distinguishes input boundaries.
fn add(hash: &mut XxHash3_128, bytes: &[u8]) {
    hash.write(&(bytes.len() as u64).to_le_bytes());
    hash.write(bytes);
}

#[cfg(all(test, feature = "import"))]
mod tests {
    use super::*;

    #[test]
    fn every_input_changes_the_fingerprint() {
        let base = "tags: { Leaf: { lod: [meshlets, voxlets] } }\nvoxlets: { edges: [1] }";
        let base = ModelConfig::from_yaml(base).unwrap();
        let first = base.fingerprint(b"tree 1").unwrap();
        assert_eq!(first, base.clone().fingerprint(b"tree 1").unwrap());
        assert_ne!(first, base.fingerprint(b"tree 2").unwrap());

        let changes: [fn(&mut ModelConfig); 12] = [
            |c| {
                c.shared
                    .extend([("tree".into(), crate::SharedVoxels::new(1.))])
            },
            |c| c.defaults.grow = Some(0.9),
            |c| c.defaults.color_weight = Some(0.),
            |c| c.keep_uvs.extend(["Bark".into()]),
            |c| c.voxlets.edges[0] = 2.,
            |c| c.voxlets.seed = 2,
            |c| c.defaults.solid = Some(false),
            |c| c.defaults.keep_filled = Some(crate::KeepFilled::Off),
            |c| c.meshlets.group_size = 8,
            |c| c.defaults.keep_area = Some(0.5),
            |c| c.tags.get_mut("Leaf").unwrap().uv_weight = Some(0.),
            |c| c.tags.extend([("Wood".into(), Default::default())]),
        ];
        for (i, change) in changes.into_iter().enumerate() {
            let mut config = base.clone();
            change(&mut config);
            assert_ne!(first, config.fingerprint(b"tree 1").unwrap(), "{i}");
        }
    }

    #[test]
    fn a_model_includes_the_files_it_uses() {
        let dir = std::env::temp_dir().join(format!("lodlets-identity-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let model = dir.join("rock.gltf");
        let json = |name: &str| {
            format!(
                r#"{{"asset": {{"version": "2.0"}}, "scene": 0, "scenes": [{{"nodes": [0]}}],
                "nodes": [{{"name": "{name}", "mesh": 0}}],
                "accessors": [{{
                    "bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3,
                    "min": [0, 0, 0], "max": [0, 0, 0]
                }}],
                "meshes": [{{"primitives": [{{
                    "attributes": {{"POSITION": 0}}, "material": 0
                }}]}}],
                "materials": [
                    {{"pbrMetallicRoughness": {{
                        "baseColorTexture": {{"index": 0}},
                        "metallicRoughnessTexture": {{"index": 1}}
                    }}}},
                    {{"normalTexture": {{"index": 2}}}}
                ],
                "textures": [{{"source": 2}}, {{"source": 0}}, {{"source": 1}}],
                "images": [
                    {{"uri": "roughness.png"}},
                    {{"uri": "missing and unused.png"}},
                    {{"uri": "rock.png"}}
                ],
                "bufferViews": [{{"buffer": 0, "byteLength": 36}}],
                "buffers": [{{"uri": "rock%201.bin", "byteLength": 36}}]}}"#
            )
        };
        let write = |name: &str, bytes: &[u8]| fs::write(dir.join(name), bytes).unwrap();
        write("rock.gltf", json("a").as_bytes());
        write("rock 1.bin", &[1; 36]);
        write("rock.png", &[5]);
        write("roughness.png", &[5]);

        let first = file_identity(&model).unwrap();
        assert_eq!(first, file_identity(&model).unwrap());
        write("rock 1.bin", &[2; 36]);
        let second = file_identity(&model).unwrap();
        write("rock.png", &[6]);
        let third = file_identity(&model).unwrap();
        write("rock.gltf", json("b").as_bytes());
        let fourth = file_identity(&model).unwrap();
        write("roughness.png", &[6]);
        let fifth = file_identity(&model).unwrap();
        let all = std::collections::BTreeSet::from([first, second, third, fourth, fifth]);
        assert_eq!(all.len(), 5);

        fs::remove_file(dir.join("roughness.png")).unwrap();
        assert!(file_identity(&model).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}

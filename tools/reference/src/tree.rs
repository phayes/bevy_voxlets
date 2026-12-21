//! Load the opaque RAMI fixtures. This deliberately rejects unsupported
//! materials so a masked card cannot silently become a solid rectangle.
use std::{fs, path::PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use glam::{DAffine3, DMat4, DQuat, DVec3};
use gltf::{Gltf, buffer::Source, material::AlphaMode, mesh::Mode};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::{
    capture,
    film::{self, Camera, Grid, Layer},
    scene::{Instance, Mesh, Scene},
};

#[derive(Args)]
pub struct Tree {
    /// Single GLB produced by tools/prepare_rami.py.
    asset: PathBuf,
    /// Output directory, one numbered subdirectory per frame.
    #[arg(long)]
    out: PathBuf,
    /// Include wood in the depth test and report its coverage separately.
    #[arg(long)]
    wood: bool,
    #[arg(long, default_value_t = 192, value_parser = clap::value_parser!(u32).range(1..=8192))]
    width: u32,
    #[arg(long, default_value_t = 192, value_parser = clap::value_parser!(u32).range(1..=8192))]
    height: u32,
    /// Regular grid size per axis, so 4 traces 16 rays per pixel.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=128))]
    samples: u32,
    /// Centre of the frame in world metres, e.g. --centre 0.17,13.9,0.
    #[arg(long, value_parser = centre, allow_hyphen_values = true)]
    centre: Option<DVec3>,
    /// Vertical extent of the orthographic image in metres.
    #[arg(long, default_value_t = 24.0)]
    span: f64,
    /// Degrees from +Z toward +X.
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    azimuth: f64,
    /// Degrees above the horizontal. Use 90 for a light looking down.
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    elevation: f64,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=10000))]
    frames: u32,
    /// Additional degrees of azimuth per frame.
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    orbit_step: f64,
    /// Ratio of initial to final span, interpolated exponentially.
    #[arg(long, default_value_t = 1.)]
    zoom: f64,
}

fn centre(text: &str) -> Result<DVec3, String> {
    let values = text
        .split(',')
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    if values.len() != 3 || !values.iter().all(|x| x.is_finite()) {
        return Err("expected three finite numbers separated by commas".into());
    }
    Ok(DVec3::from_slice(&values))
}

pub fn camera(centre: DVec3, span: f64, aspect: f64, azimuth: f64, elevation: f64) -> Camera {
    let (s, c) = azimuth.to_radians().sin_cos();
    let (u, v) = elevation.to_radians().sin_cos();
    let toward_eye = DVec3::new(s * v, u, c * v);
    let right = DVec3::new(c, 0., -s);
    Camera {
        eye: centre + 50. * toward_eye,
        direction: -toward_eye,
        right_span: span * aspect * right,
        up_span: span * toward_eye.cross(right),
        far: 100.,
    }
}

// The gltf crate exposes node transforms as f32. Preserve the source JSON
// precision through the entire hierarchy, especially the 90-degree root
// rotation and the small shear scales in the pine. Mesh buffers remain f32.
#[derive(serde::Deserialize)]
struct Placements {
    nodes: Vec<Placement>,
}

#[derive(serde::Deserialize)]
struct Placement {
    matrix: Option<DMat4>,
    translation: Option<DVec3>,
    scale: Option<DVec3>,
    rotation: Option<DQuat>,
}

impl Placement {
    fn transform(&self) -> DAffine3 {
        if let Some(m) = self.matrix {
            return DAffine3::from_mat4(m);
        }
        DAffine3::from_scale_rotation_translation(
            self.scale.unwrap_or(DVec3::ONE),
            self.rotation.unwrap_or(DQuat::IDENTITY).normalize(),
            self.translation.unwrap_or(DVec3::ZERO),
        )
    }
}

fn visit(
    placements: &Placements,
    node: gltf::Node,
    parent: DAffine3,
    mesh_ids: &[Vec<usize>],
    instances: &mut Vec<Instance>,
) -> Result<()> {
    let local_to_world = parent * placements.nodes[node.index()].transform();
    ensure!(
        local_to_world.inverse().is_finite(),
        "singular node {}",
        node.index()
    );
    if let Some(mesh) = node.mesh() {
        for &id in &mesh_ids[mesh.index()] {
            instances.push(Instance {
                mesh: id,
                local_to_world,
            });
        }
    }
    for child in node.children() {
        visit(placements, child, local_to_world, mesh_ids, instances)?;
    }
    Ok(())
}

pub fn load(bytes: &[u8], wood: bool) -> Result<Scene> {
    let (meshes, instances) = geometry(bytes, wood)?;
    Ok(Scene::new(meshes, instances))
}

/// Decode the fixture without building the reference ray tracer's BVHs.
/// Consumers such as the baker can use their own acceleration structures.
pub fn geometry(bytes: &[u8], wood: bool) -> Result<(Vec<Mesh>, Vec<Instance>)> {
    let glb = gltf::Glb::from_slice(bytes)?;
    let doc = Gltf::from_slice(&glb.json)?;
    let placements: Placements = serde_json::from_slice(&glb.json)?;
    let blob = glb.bin.as_deref().context("expected binary GLB data")?;
    let mut meshes = vec![];
    let mut mesh_ids = vec![];
    for mesh in doc.meshes() {
        let mut ids = vec![];
        for p in mesh.primitives() {
            let m = p.material();
            let layer = match m.name() {
                Some("Foliage") => Layer::Foliage,
                Some("Wood") if !wood => continue,
                Some("Wood") => Layer::Wood,
                name => bail!("expected RAMI Foliage or Wood material, got {name:?}"),
            };
            ensure!(
                m.alpha_mode() == AlphaMode::Opaque && m.double_sided(),
                "only double-sided opaque RAMI primitives are supported"
            );
            ensure!(p.mode() == Mode::Triangles, "expected triangles");
            let r = p.reader(|b| matches!(b.source(), Source::Bin).then_some(blob));
            let vertices: Vec<_> = r
                .read_positions()
                .context("missing positions")?
                .map(|p| DVec3::from_array(p.map(f64::from)))
                .collect();
            let indices: Vec<_> = r
                .read_indices()
                .context("missing indices")?
                .into_u32()
                .collect();
            ensure!(
                !indices.is_empty()
                    && indices.len().is_multiple_of(3)
                    && indices.iter().all(|&i| (i as usize) < vertices.len()),
                "invalid indices"
            );
            ensure!(vertices.iter().all(|p| p.is_finite()), "nonfinite vertex");
            let faces = indices.as_chunks::<3>().0.to_vec();
            ids.push(meshes.len());
            meshes.push(Mesh {
                layer,
                vertices,
                faces,
            });
        }
        mesh_ids.push(ids);
    }
    let mut instances = vec![];
    for root in doc
        .default_scene()
        .context("GLB needs a default scene")?
        .nodes()
    {
        visit(
            &placements,
            root,
            DAffine3::IDENTITY,
            &mesh_ids,
            &mut instances,
        )?;
    }
    ensure!(!instances.is_empty(), "no selected surfaces");
    Ok((meshes, instances))
}

impl Tree {
    pub fn run(self) -> Result<()> {
        ensure!(
            self.azimuth.is_finite()
                && self.orbit_step.is_finite()
                && (-90.0..=90.0).contains(&self.elevation),
            "invalid camera angles"
        );
        ensure!(
            self.span.is_finite() && self.span > 0. && self.zoom.is_finite() && self.zoom > 0.,
            "span and zoom must be positive and finite"
        );
        let grid = Grid {
            width: self.width,
            height: self.height,
            samples_per_axis: self.samples,
        };
        ensure!(
            grid.width * grid.height <= 16_777_216,
            "limit a capture to 16 megapixels"
        );
        let bytes =
            fs::read(&self.asset).with_context(|| format!("reading {}", self.asset.display()))?;
        let mut report = capture::manifest();
        report["asset"] = json!(self.asset.file_name().and_then(|p| p.to_str()));
        report["asset_sha256"] = json!(format!("{:x}", Sha256::digest(&bytes)));
        report["include_wood"] = json!(self.wood);
        let scene = load(&bytes, self.wood)?;
        drop(bytes);
        let triangles: usize = scene
            .instances
            .iter()
            .map(|i| scene.meshes[i.mesh].faces.len())
            .sum();
        let stored: usize = scene.meshes.iter().map(|m| m.faces.len()).sum();
        println!(
            "{triangles} triangles, {stored} stored, {} primitive instances",
            scene.instances.len()
        );
        report["triangles"] = json!(triangles);
        report["stored_triangles"] = json!(stored);
        let mut frames = Vec::new();
        let centre = self.centre.unwrap_or(DVec3::new(0., 10.5, 0.));
        for k in 0..self.frames {
            let phase = k as f64 / (self.frames - 1).max(1) as f64;
            let span = self.span / self.zoom.powf(phase);
            let azimuth = self.azimuth + self.orbit_step * f64::from(k);
            let cam = camera(
                centre,
                span,
                self.width as f64 / self.height as f64,
                azimuth,
                self.elevation,
            );
            let frame = film::render(grid, cam, |ray| scene.sample(ray));
            let name = format!("{k:04}");
            let mut entry = capture::save(&self.out.join(&name), cam, &frame)?;
            entry["frame"] = json!(k);
            // A point probe keeps its provenance independent of the pixel mean.
            if let Some(hit) = scene.first_hit(cam.ray(0.5, 0.5), |_, _| true) {
                entry["centre_hit"] = json!({
                    "instance":hit.instance, "triangle":hit.face,
                    "barycentric":hit.intersection.barycentric, "distance":hit.intersection.distance
                });
            }
            frames.push(entry);
            let c = frame.mean();
            println!(
                "frame {name}  sky {:.6}%  foliage {:.6}%  wood {:.6}%",
                c.sky * 100.,
                c.foliage * 100.,
                c.wood * 100.
            );
        }
        report["frames"] = json!(frames);
        capture::save_json(&self.out.join("report.json"), &report)
    }
}

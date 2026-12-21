//! A controlled motion sequence. The stem and leaf blades meet along edges,
//! so their projected areas are known throughout a rigid twist.
use std::path::Path;

use anyhow::Result;
use glam::{DAffine3, DQuat, DVec3};
use serde_json::json;

use crate::{
    analytic::CAMERA,
    capture,
    film::{Grid, Layer, render},
    scene::{Instance, Mesh, Scene},
};

pub fn pose(angle: f64) -> Scene {
    // 2 cm wide stem. Six leaves, each with 0.30 × 0.10 m² of frontal area.
    let mut meshes = vec![Mesh::quad(
        Layer::Wood,
        DVec3::new(-0.01, 0., 0.),
        DVec3::X * 0.02,
        DVec3::Y * 0.8,
    )];
    for row in 0..3 {
        for side in [-1., 1.] {
            meshes.push(Mesh::quad(
                Layer::Foliage,
                DVec3::new(0.01 * side, 0.05 + 0.24 * f64::from(row), 0.),
                DVec3::new(0.30 * side, 0.11, 0.),
                DVec3::Y * 0.10,
            ));
        }
    }
    let local_to_world = DAffine3::from_rotation_translation(
        DQuat::from_rotation_y(angle),
        DVec3::new(0.5, 0.1, -1.5),
    );
    let instances = (0..meshes.len())
        .map(|mesh| Instance {
            mesh,
            local_to_world,
        })
        .collect();
    Scene::new(meshes, instances)
}

pub fn run(out: &Path) -> Result<()> {
    let mut report = capture::manifest();
    let grid = Grid {
        width: 128,
        height: 128,
        samples_per_axis: 8,
    };
    let mut frames = Vec::new();
    for k in 0..=24 {
        let degrees = f64::from(k) * 5.;
        let angle = degrees.to_radians();
        let scene = pose(angle);
        let frame = render(grid, CAMERA, |ray| scene.sample(ray));
        let mut entry = capture::save(&out.join(format!("{k:04}")), CAMERA, &frame)?;
        let expected = 1. - 0.196 * angle.cos().abs();
        let error = (frame.mean().sky - expected) * 100.;
        entry["angle_degrees"] = json!(degrees);
        entry["expected_sky"] = json!(expected);
        entry["sky_error_pp"] = json!(error);
        println!(
            "frame {k:04}  angle {degrees:5.1}  sky {:.5}%  error {error:+.5} pp",
            frame.mean().sky * 100.
        );
        frames.push(entry);
    }
    report["scene"] = json!("rotating-branch");
    report["frames"] = json!(frames);
    capture::save_json(&out.join("report.json"), &report)
}

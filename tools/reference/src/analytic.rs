//! The closed-form answers are independent of triangle intersection and sampling.
use std::{f64::consts::LN_2, path::Path};

use anyhow::{Result, ensure};
use serde_json::json;

use glam::DVec3;
use serde::Serialize;

use crate::{
    capture,
    film::{Camera, Coverage, Grid, Layer, Sample, render},
    ray::{Bounds, Ray},
    scene::{Mesh, Scene},
};

pub const CAMERA: Camera = Camera {
    eye: DVec3::new(0.5, 0.5, 0.0),
    direction: DVec3::NEG_Z,
    right_span: DVec3::X,
    up_span: DVec3::Y,
    far: 3.0,
};

pub const SLAB: Bounds = Bounds {
    min: DVec3::new(0.0, 0.0, -2.0),
    max: DVec3::new(1.0, 1.0, -1.0),
};

pub fn transmission(bounds: Bounds, ray: Ray, extinction: f64) -> f64 {
    match bounds.interval(ray) {
        None => 1.0,
        Some((a, b)) => (-extinction * (b - a)).exp(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Case {
    Empty,
    Slab,
    Slanted,
    Aligned,
    Independent,
    Complementary,
}

pub const CASES: [Case; 6] = [
    Case::Empty,
    Case::Slab,
    Case::Slanted,
    Case::Aligned,
    Case::Independent,
    Case::Complementary,
];

impl Case {
    /// Sky, front, visible rear. The parallelogram projects to 0.60 × 0.73 m².
    pub fn expected(self) -> Coverage {
        let (sky, foliage, rear) = match self {
            Self::Empty => (1., 0., 0.),
            Self::Slab => (0.5, 0.5, 0.),
            Self::Slanted => (0.562, 0.438, 0.),
            Self::Aligned => (0.5, 0.5, 0.),
            Self::Independent => (0.25, 0.5, 0.25),
            Self::Complementary => (0., 0.5, 0.5),
        };
        Coverage {
            sky,
            foliage,
            rear,
            wood: 0.0,
        }
    }

    pub fn scene(self) -> Scene {
        let half = |layer, x, z| Mesh::quad(layer, DVec3::new(x, 0., z), 0.5 * DVec3::X, DVec3::Y);
        let meshes = match self {
            Self::Empty | Self::Slab => vec![],
            Self::Slanted => vec![Mesh::quad(
                Layer::Foliage,
                DVec3::new(0.075, 0.125, -1.),
                DVec3::new(0.60, 0., -0.5),
                DVec3::new(0.22, 0.73, -0.25),
            )],
            arrangement => {
                let offset = match arrangement {
                    Self::Aligned => 0.,
                    Self::Independent => 0.25,
                    Self::Complementary => 0.5,
                    _ => unreachable!(),
                };
                // Put the rear layer first to exercise nearest-hit selection.
                vec![
                    half(Layer::Rear, offset, -2.),
                    half(Layer::Foliage, 0., -1.),
                ]
            }
        };
        Scene::untransformed(meshes)
    }

    pub fn trace(self) -> impl Fn(Ray) -> Sample {
        let scene = self.scene();
        move |ray| {
            if self == Self::Slab {
                Sample::Slab {
                    transmittance: transmission(SLAB, ray, LN_2),
                }
            } else {
                scene.sample(ray)
            }
        }
    }
}

/// Exact sky over a pixel rectangle. Integrate the projected shape directly
/// in image space, independently of sampling, triangulation and ray traversal.
pub fn exact_sky(case: Case, x: u32, y: u32, side: u32) -> f64 {
    let n = f64::from(side);
    let (x0, x1) = (f64::from(x) / n, f64::from(x + 1) / n);
    let from = |edge: f64| ((x1 - edge) * n).clamp(0., 1.);
    match case {
        Case::Empty => 1.,
        Case::Slab => 0.5,
        Case::Aligned => from(0.5),
        Case::Independent => from(0.75),
        Case::Complementary => 0.,
        Case::Slanted => {
            let y0 = (1. - f64::from(y + 1) / n).max(0.125);
            let y1 = (1. - f64::from(y) / n).min(0.855);
            if y1 <= y0 {
                return 1.;
            }
            // Each horizontal slice spans 0.60 m. Its left edge shifts
            // 0.22 m over the leaf height. Integrate clipped linear ramps.
            let left = |v| 0.075 + (v - 0.125) * (0.22 / 0.73);
            let integral = |x: f64| {
                let a: f64 = x - left(y0);
                let b: f64 = x - left(y1);
                if a <= 0. {
                    0.
                } else if b >= 0. {
                    (a + b) * 0.5
                } else {
                    0.5 * a * a / (a - b)
                }
            };
            let area =
                (y1 - y0) * (integral(x1) - integral(x0) - integral(x1 - 0.6) + integral(x0 - 0.6));
            (1. - area * n * n).clamp(0., 1.)
        }
    }
}

pub fn run(out: &Path) -> Result<()> {
    let mut report = capture::manifest();
    let mut cases = vec![];
    let mut failures = vec![];
    println!(
        "{:15} {:>11} {:>11} {:>11} {:>11} {:>10}",
        "scene", "near %", "rear %", "sky %", "exact %", "error pp"
    );
    for case in CASES {
        let name = format!("{case:?}").to_lowercase();
        let trace = case.trace();
        let expected = case.expected();
        let mut measurements = vec![];
        let side = 64;
        let truth: Vec<_> = (0..side * side)
            .map(|i| exact_sky(case, i % side, i / side, side))
            .collect();
        let dir = out.join(&name);
        let mut entry = json!({});
        // A regular N × N grid over the entire footprint also gives an
        // N/64 × N/64 quadrature rule for each pixel of the 64² image.
        let finest = if case == Case::Slanted { 4096 } else { 1024 };
        for n in [16, 64, 256, 1024, 4096]
            .into_iter()
            .take_while(|&v| v <= finest)
        {
            let width = if n < side { 1 } else { side };
            let grid = Grid {
                width,
                height: width,
                samples_per_axis: n / width,
            };
            let frame = render(grid, CAMERA, &trace);
            let actual = frame.mean();
            let error = 100. * (actual.sky - expected.sky);
            measurements.push(json!({"samples_per_axis":n, "mean":actual, "sky_error_pp":error}));
            // The tilted shape has at most one row of vertical rounding
            // and one column of horizontal rounding per occupied row.
            let tolerance = if case == Case::Slanted {
                2. / f64::from(n)
            } else {
                1e-12
            };
            if actual
                .channels()
                .into_iter()
                .zip(expected.channels())
                .any(|(v, target)| (v - target).abs() > tolerance)
            {
                failures.push(format!("{name} at {n}"));
            }
            if n == finest {
                entry = capture::save(&dir, CAMERA, &frame)?;
                entry["sky_error"] = capture::comparison(&dir, &frame, &truth)?;
                println!(
                    "{name:15} {:11.5} {:11.5} {:11.5} {:11.5} {error:+10.5}",
                    100. * actual.foliage,
                    100. * actual.rear,
                    100. * actual.sky,
                    100. * expected.sky
                );
            }
        }
        entry["scene"] = json!(name);
        entry["expected"] = json!(expected);
        entry["convergence"] = json!(measurements);
        cases.push(entry);
    }
    report["cases"] = json!(cases);
    capture::save_json(&out.join("report.json"), &report)?;
    ensure!(
        failures.is_empty(),
        "outside coverage tolerance: {failures:?}"
    );
    Ok(())
}

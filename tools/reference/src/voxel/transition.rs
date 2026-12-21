//! Replay the same projected pixel at both LODs. Apply one common selector
//! per output pixel, after spatial quadrature, to isolate the switch policy.
use super::{
    bake::Observations,
    compare::{View, metrics},
    field::Field,
    grid::random,
    mask::Mask,
    stochastic::varying,
};
use crate::{
    capture,
    film::{self, Frame, Sample},
};
use anyhow::{Result, ensure};
use clap::Args;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

#[derive(Args)]
pub struct Transition {
    bake: PathBuf,
    /// Increasing magnification sequence from the geometry captures.
    #[arg(long)]
    reference: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 17)]
    seed: u32,
}

#[derive(Clone, Copy, Default)]
struct Selection {
    near: bool,
    weight: f64,
}

impl Selection {
    // Span is the orthographic view height in metres. A smaller span
    // magnifies the same patch. These thresholds define this experiment.
    fn advance(self, span: f64) -> Self {
        Self {
            near: if self.near { span < 3.3 } else { span <= 2.7 },
            weight: ((3.6 - span) / 1.2).clamp(0., 1.),
        }
    }

    fn choose(self, dither: bool, threshold: f64) -> bool {
        if dither {
            threshold < self.weight
        } else {
            self.near
        }
    }
}

fn mix(
    near: &Frame,
    far: &Frame,
    thresholds: &[f64],
    dither: bool,
    previous: Selection,
    current: Selection,
) -> (Frame, Value) {
    let mut changed = 0usize;
    let mut selected = 0usize;
    let mut absolute = 0.;
    let mut signed = 0.;
    let pixels = near
        .pixels
        .iter()
        .zip(&far.pixels)
        .zip(thresholds)
        .map(|((&a, &b), &threshold)| {
            let use_near = current.choose(dither, threshold);
            selected += usize::from(use_near);
            if use_near != previous.choose(dither, threshold) {
                // Reapply yesterday's selector to today's samples. This isolates
                // the switch from ordinary image change as the camera zooms.
                let diff = a.coverage.sky - b.coverage.sky;
                absolute += diff.abs();
                signed += if use_near { diff } else { -diff };
                changed += 1;
            }
            if use_near { a } else { b }
        })
        .collect();
    let n = near.pixels.len() as f64;
    let frame = Frame {
        grid: near.grid,
        pixels,
    };
    let report = json!({"changed_pixels":changed,"near_pixels":selected,"switch_mae_pp":100.*absolute/n,
        "switch_bias_pp":100.*signed/n,"vs_geometry":metrics(&frame,near)});
    (frame, report)
}

impl Transition {
    pub fn run(self) -> Result<()> {
        let (obs, bake) = Observations::load(&self.bake)?;
        let field = Field::<f32>::new(&obs);
        let mask = Mask::new(&obs, Some(self.seed))?;
        let source: Value = serde_json::from_slice(&fs::read(self.reference.join("report.json"))?)?;
        let count = source["frames"].as_array().map_or(0, Vec::len);
        ensure!((2..=256).contains(&count), "expected a zoom sequence");
        let mut views = vec![];
        let mut thresholds = vec![];
        let mut previous_span = f64::INFINITY;
        for i in 0..count {
            let r = View::at(self.reference.clone(), i, 2).load(&bake)?;
            let g = r.frame.grid;
            let span = r.camera.up_span.length();
            ensure!(
                span < previous_span && g.ray_count() <= 4_000_000,
                "expected decreasing spans and a small view"
            );
            previous_span = span;
            if i == 0 {
                thresholds = (0..r.frame.pixels.len())
                    .map(|id| random(varying(self.seed, 0x36b412aa, id as u64)))
                    .collect();
            }
            ensure!(
                thresholds.len() == r.frame.pixels.len(),
                "changing viewport"
            );
            let integral = film::render_indexed(g, r.camera, |ray, _| {
                let (p, n) = field.integrate(ray, |_| {});
                (Sample::Weighted(p), n)
            })
            .0;
            // Keep the draw fixed at each subpixel so both passes through
            // the same camera have the same underlying first-hit image.
            let hits = film::render_indexed(g, r.camera, |ray, id| {
                field.sample(ray, varying(self.seed, 0, id))
            })
            .0;
            let frozen = film::render_indexed(g, r.camera, |ray, _| mask.trace(ray)).0;
            views.push((r, [integral, hits, frozen]));
        }
        let mut report = capture::manifest();
        report["bake"] = json!({"source":self.bake,"cells_sha256":bake["cells_sha256"],"spec":obs.spec,"asset_sha256":bake["asset_sha256"]});
        report["reference"] = json!({"source":self.reference,"report_sha256":views[0].0.meta["report_sha256"],"bin":2});
        report["seed"] = json!(self.seed);
        report["settings"] = json!({"switch_near_m":2.7,"switch_far_m":3.3,"ramp_m":[3.6,2.4],"dither":"one fixed screen threshold per output pixel"});
        let mut frames = vec![];
        let mut previous = Selection::default().advance(views[0].0.camera.up_span.length());
        for (step, i) in (0..count).chain((0..count - 1).rev()).enumerate() {
            let (reference, candidates) = &views[i];
            let span = reference.camera.up_span.length();
            let current = previous.advance(span);
            let dir = self.out.join(format!("{step:04}"));
            let geometry =
                capture::save(&dir.join("geometry"), reference.camera, &reference.frame)?;
            let mut item = json!({"index":i,"span":span,"near":current.near,"weight":current.weight,"geometry":geometry});
            for (name, far) in ["scalar", "random", "hashed"].into_iter().zip(candidates) {
                for (policy, dither) in [("hard", false), ("dither", true)] {
                    let (frame, mut result) = mix(
                        &reference.frame,
                        far,
                        &thresholds,
                        dither,
                        previous,
                        current,
                    );
                    capture::save(&dir.join(name).join(policy), reference.camera, &frame)?;
                    result["sky"] = json!(frame.mean().sky);
                    item[name][policy] = result;
                }
            }
            frames.push(item);
            previous = current;
        }
        report["frames"] = json!(frames);
        capture::save_json(&self.out.join("transition.json"), &report)
    }
}

#[test]
fn thresholds_survive_reversal_and_complementary_selection_preserves_holes() {
    use crate::film::{Coverage, Grid, Pixel};
    let far = Selection::default().advance(4.);
    let near = far.advance(2.7);
    assert!(near.advance(3.).near);
    assert!(!far.advance(3.).near);
    assert!(!near.advance(3.3).near);
    let image = |sky| Frame {
        grid: Grid {
            width: 2,
            height: 1,
            samples_per_axis: 1,
        },
        pixels: vec![
            Pixel {
                coverage: Coverage {
                    sky,
                    foliage: 1. - sky,
                    ..Default::default()
                },
                mean_hit_depth: (sky < 1.).then_some(2.)
            };
            2
        ],
    };
    let (frame, stats) = mix(
        &image(1.),
        &image(0.),
        &[0.25, 0.75],
        true,
        far,
        far.advance(3.),
    );
    assert_eq!(frame.pixels[0].mean_hit_depth, None);
    assert_eq!(frame.pixels[1].mean_hit_depth, Some(2.));
    assert_eq!(stats["changed_pixels"], 1);
    assert_eq!(stats["switch_mae_pp"], 50.);
    assert_eq!(stats["switch_bias_pp"], 50.);
}

//! The two replays enumerate exactly the same single-asset representations.
use anyhow::{Result, anyhow, ensure};
use bevy::{
    prelude::*,
    render::{RenderApp, renderer::RenderDevice},
};
use bevy_voxlets::*;
use std::{fs, path::Path};

pub struct Candidate {
    pub id: String,
    pub plan: Option<CutPlan>,
}

impl Candidate {
    pub fn install(&self, app: &mut App) -> Result<()> {
        let capped = self.id == "capped";
        let method = if capped {
            VoxletTraversal::Cuts
        } else {
            VoxletTraversal::Auto
        };
        app.insert_resource(VoxletSettings {
            traversal: method,
            shadow_traversal: method,
            cut_tolerance: if capped { 0.05 } else { 0. },
            ..default()
        });
        let trial = if let Some(p) = &self.plan {
            p.upload(app.world().resource::<RenderDevice>().wgpu_device())?
        } else {
            CutTrial::default()
        };
        app.sub_app_mut(RenderApp).insert_resource(trial);
        Ok(())
    }
    pub fn stats(&self, app: &App, count: usize) -> Result<VoxletStats> {
        let s = *app.sub_app(RenderApp).world().resource::<VoxletStats>();
        ensure!(
            s.instances == count
                && s.assets == 1
                && s.missing_instances == 0
                && s.fallback_instances == 0
                && s.missing_cut_parents == 0
                && s.deferred_cut_tables == 0
                && s.uploaded_bytes == 0
                && s.camera_level.is_some()
                && s.shadow_level.is_some(),
            "incomplete replay for {}: {s:?}",
            self.id
        );
        Ok(s)
    }
}

pub fn candidates(asset: &VoxletAsset, path: &Path) -> Result<Vec<Candidate>> {
    let (hash, scores): ([u8; 16], Vec<Vec<f32>>) = serde_json::from_slice(&fs::read(path)?)?;
    let data = asset
        .decoded()
        .ok_or_else(|| anyhow!("cut replays need a decoded .voxlets asset, not a streamed one"))?;
    ensure!(
        data.source_hash() == hash && (3..=4).contains(&data.levels().len()),
        "expected scores from the same three- or four-level bake"
    );
    ensure!(
        scores.first().map(Vec::as_slice) == Some(data.cluster(0).unwrap().1),
        "first-level scores differ from bake"
    );
    let mut out: Vec<_> = ["auto", "capped"]
        .map(|id| Candidate {
            id: id.to_owned(),
            plan: None,
        })
        .into();
    for k in 0..data.levels().len() {
        out.push(Candidate {
            id: format!("whole-{k}"),
            plan: Some(CutPlan::new(asset, CutPolicy::Whole(k), &[])?),
        });
    }
    // Include every adjacent starting pair. The hierarchy gets no starting
    // level and no projected-size ceiling. Sweep error in finest-cell units.
    for k in 0..data.levels().len() {
        let hierarchy = k == data.levels().len() - 1;
        let mut previous = vec![];
        for error in [
            0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64, 1., 1.5, 2.,
            4.,
        ] {
            let (id, policy) = if hierarchy {
                (format!("hierarchy-{error}"), CutPolicy::Hierarchy { error })
            } else {
                (
                    format!("pair-{k}-{error}"),
                    CutPolicy::Pair { level: k, error },
                )
            };
            let plan = CutPlan::new(asset, policy, &scores)?;
            let used = plan.active().iter().filter(|&&n| n > 0).count();
            // A degenerate cut must not win a comparison as a deeper one.
            if used < 2 || plan.owners() == previous {
                continue;
            }
            let id = if hierarchy && used == 2 {
                id.replacen("hierarchy", "shallow", 1)
            } else {
                id
            };
            previous = plan.owners().to_vec();
            out.push(Candidate {
                id,
                plan: Some(plan),
            });
        }
    }
    Ok(out)
}

//! Quality against the original mesh, with a repeated reference to catch drift.
use super::*;

fn absolute(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

pub(super) fn quality(app: &mut App, run: &Run, n: u32, path: &Path) -> Result<()> {
    let w = app.world();
    let field = w.resource::<Rig>().field;
    let asset = w
        .resource::<Assets<VoxletAsset>>()
        .get(&w.get::<Voxlet>(field).unwrap().asset)
        .unwrap();
    let candidates = cuts::candidates(asset, path)?;
    let reference = run.sample_still(app, VoxletHandoffMode::Mesh, n)?;
    ensure!(reference.share == 0., "expected only the source geometry");
    let mesh = &reference.reference;
    // Keep the denominator identical across candidates and charge spurious
    // coverage in source-empty regions. Include both shadow cascades.
    let active = mesh.hits.iter().filter(|&&x| x > 0.).count() as f32;
    let lit = mesh.light.iter().flatten().filter(|&&x| x > 0.).count() as f32;
    ensure!(active > 0. && lit > 0., "empty reference");
    let mut rows = Vec::new();
    writeln!(
        rows,
        "policy,coverage_pp,bias_pp,shadow_pp,luma,flicker,camera_level,shadow_level,active0,active1,active2,active3"
    )?;
    for case in candidates {
        case.install(app)?;
        let image = run.sample_still(app, VoxletHandoffMode::Voxels, n)?;
        ensure!(image.share == 1., "unexpected mesh contribution");
        let stats = case.stats(app, 1)?;
        let s = &image.reference;
        let coverage = 100. * absolute(&s.hits, &mesh.hits) / active;
        let bias = 100. * (mesh.hits.iter().sum::<f32>() - s.hits.iter().sum::<f32>()) / active;
        let shadow = 100.
            * (absolute(&s.light[0], &mesh.light[0]) + absolute(&s.light[1], &mesh.light[1]))
            / lit;
        let luma = absolute(&s.luma, &mesh.luma) / active;
        let [a, b, c, d] = case.plan.as_ref().map_or([0; 4], CutPlan::active);
        writeln!(
            rows,
            "{},{coverage},{bias},{shadow},{luma},{},{},{},{a},{b},{c},{d}",
            case.id,
            image.flicker,
            stats.camera_level.unwrap(),
            stats.shadow_level.unwrap()
        )?;
    }
    app.sub_app_mut(RenderApp)
        .world_mut()
        .remove_resource::<CutTrial>();
    let repeat = run.sample_still(app, VoxletHandoffMode::Mesh, n)?.reference;
    ensure!(
        absolute(&mesh.hits, &repeat.hits) / active < 0.0001
            && absolute(&mesh.luma, &repeat.luma) / active < 0.0001
            && mesh.light == repeat.light,
        "source geometry reference drifted"
    );
    fs::write(run.folder.join("quality.csv"), rows)?;
    Ok(())
}

//! Compare two bakes of the same model at each resolution. The report shows
//! how many voxels appeared or vanished and how color and light transmission changed.
//!
//! Run `cargo run -p voxlets_bake --example compare_bakes -- a.voxlets b.voxlets`.
use anyhow::{Context, Result, ensure};
use glam::Vec3;
use voxlets_bake::Voxels;

fn main() -> Result<()> {
    let mut files = std::env::args().skip(1);
    let mut read = || -> Result<Voxels> {
        let path = files.next().context("give two .voxlets files")?;
        Ok(Voxels::decode(&std::fs::read(path)?)?)
    };
    let (a, b) = (read()?, read()?);
    ensure!(
        a.source_hash() == b.source_hash() && a.levels().len() == b.levels().len(),
        "the files come from different sources or recipes"
    );

    for (k, (x, y)) in a.levels().iter().zip(b.levels()).enumerate() {
        ensure!(x.grid() == y.grid(), "the grids differ");
        let g = x.grid();
        let (mut cells, mut occupancy, mut records) = (0, 0, 0);
        let (mut color, mut peak, mut sum) = (0, 0f32, 0f64);
        let (mut clearer, mut denser) = (0, 0);
        for i in 0..g.cells() {
            let c = g.coords(i);
            let (p, q) = (x.record(c), y.record(c));
            if p.is_none() && q.is_none() {
                continue;
            }
            cells += 1;
            occupancy += usize::from(p.is_some() != q.is_some());
            records += usize::from(p != q);
            if let (Some(p), Some(q)) = (p, q) {
                let bytes = p[0].to_le_bytes().into_iter().zip(q[0].to_le_bytes());
                color = bytes.map(|(m, n)| m.abs_diff(n)).fold(color, u8::max);
            }
            for d in [Vec3::X, Vec3::Y, Vec3::Z] {
                let pass = |rate: f32| (-rate * g.edge).exp();
                let change = pass(y.rate(c, d)) - pass(x.rate(c, d));
                clearer += usize::from(change > 1e-4);
                denser += usize::from(change < -1e-4);
                peak = peak.max(change.abs());
                sum += f64::from(change.abs());
            }
        }
        println!(
            "edge {:.3}: {cells} cells, {records} changed, {occupancy} appear or vanish, \
             color {color}/255, transmittance peak {peak:.5} mean {:.2e}, \
             {clearer} axes clearer and {denser} denser in the second file",
            g.edge,
            sum / (3 * cells).max(1) as f64
        );
        if let (Some((_, m)), Some((_, n))) = (a.cluster(k), b.cluster(k)) {
            let blocked = |e: f32| e == f32::MAX;
            let rules = m
                .iter()
                .zip(n)
                .filter(|(m, n)| blocked(**m) != blocked(**n));
            let worst = m
                .iter()
                .zip(n)
                .filter(|(m, n)| !blocked(**m) && !blocked(**n))
                .map(|(m, n)| (m - n).abs())
                .fold(0f32, f32::max);
            println!(
                "  scores: largest change {worst:.6}, {} blocks change between allowed and forbidden",
                rules.count()
            );
        }
    }
    Ok(())
}

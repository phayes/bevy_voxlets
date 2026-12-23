//! Exhaustive CPU audit of the upload formats. Optional raw per-level
//! payloads are input to tools/quality/frames.py, never runtime assets.
use anyhow::{Result, ensure};
use clap::Parser;
use half::f16;
use std::{fs, io::Write, path::PathBuf};
use voxlets_core::{
    Fit, Voxels,
    encoding::{Encoding::*, Profile},
};

#[derive(Parser)]
struct Args {
    #[arg(required = true)]
    files: Vec<PathBuf>,
    /// Write native and compact mip payloads under this directory.
    #[arg(long)]
    emit: Option<PathBuf>,
}

fn factor(r: &[u32]) -> [f64; 6] {
    std::array::from_fn(|i| f16::from_bits((r[1 + i / 2] >> (i % 2 * 16)) as u16).to_f64())
}

fn main() -> Result<()> {
    let args = Args::parse();
    println!(
        "file,layout,mip,cells,occupied,original,bytes,constant,grouped,half,normals8,max_k_relative,max_transmittance_error,max_factor_error"
    );
    let mut cpu = if let Some(dir) = &args.emit {
        fs::create_dir_all(dir)?;
        let mut f = fs::File::create(dir.join("cpu.csv"))?;
        writeln!(f, "asset,input_capacity,decoded,profile,load_subtotal")?;
        Some(f)
    } else {
        None
    };
    for file in args.files {
        let bytes = fs::read(&file)?;
        let data = Voxels::decode(&bytes)?;
        let profile = Profile::new(&data);
        let name = file.file_stem().unwrap().to_string_lossy();
        if let Some(f) = &mut cpu {
            let decoded = size_of::<Voxels>() + data.heap_bytes();
            let scan = size_of::<Profile>() + profile.heap_bytes();
            writeln!(
                f,
                "{name},{},{decoded},{scan},{}",
                bytes.capacity(),
                bytes.capacity() + decoded + scan
            )?;
        }
        drop(bytes);
        for (label, encoding, grouped) in [
            ("original", Original, false),
            ("constant", Lossless, false),
            ("half", HalfRate, false),
            ("normal", Normals8, false),
            ("sparse", Original, true),
            ("packed", Compact, false),
            ("combined", Compact, true),
        ] {
            for (i, l) in data.levels().iter().enumerate() {
                let plan = profile.plan(l, i, encoding, grouped);
                let words = plan.encode(l);
                ensure!(words.len() * 4 == plan.byte_len());
                let mut err_k = 0f64;
                let mut err_t = 0f64;
                let mut err_n = 0f64;
                let g = l.grid();
                for id in 0..g.cells() {
                    let c = g.coords(id);
                    let actual = plan.decode(l, &words, c);
                    let Some(expected) = l.record(c) else {
                        ensure!(actual.is_none());
                        continue;
                    };
                    let a = actual.ok_or_else(|| anyhow::anyhow!("lost {c}"))?;
                    ensure!(a[0] == expected[0]);
                    if plan.normals8() {
                        for (u, v) in factor(&a).into_iter().zip(factor(expected)) {
                            err_n = err_n.max((u - v).abs());
                        }
                    } else {
                        ensure!(a[1..4] == expected[1..4]);
                    }
                    if plan.half_rate() {
                        let rate = |r: &[u32]| f64::from(f32::from_bits(r[4]));
                        let (u, v) = (rate(&a), rate(expected));
                        err_k = err_k.max((u / v - 1.).abs());
                        for cells in [0.0001, 0.25, 1., 1.732, 8., 64., 512.] {
                            let dist = cells * f64::from(g.edge);
                            err_t = err_t.max(((-u * dist).exp() - (-v * dist).exp()).abs());
                        }
                    } else {
                        ensure!(a[4] == expected[4]);
                        if l.fit() == Fit::Directional {
                            ensure!(a[5] as u16 == expected[5] as u16);
                        }
                    }
                }
                ensure!(err_k < 0.0005 && err_t < 0.00019 && err_n < 0.0045);
                println!(
                    "{name},{label},{i},{},{},{},{},{},{},{},{},{err_k},{err_t},{err_n}",
                    g.cells(),
                    l.occupied(),
                    l.byte_len(),
                    plan.byte_len(),
                    !plan.variable_color(),
                    plan.grouped(),
                    plan.half_rate(),
                    plan.normals8()
                );
                if let Some(path) = &args.emit
                    && matches!(label, "original" | "packed" | "combined")
                {
                    let folder = path.join(format!("{name}-{label}"));
                    fs::create_dir_all(&folder)?;
                    let mut payload: Vec<_> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
                    if let Some((_, scores)) = data.cluster(i) {
                        payload.extend(scores.iter().flat_map(|x| x.to_le_bytes()));
                    }
                    fs::write(folder.join(format!("{i:02}.bin")), payload)?;
                }
            }
        }
    }
    Ok(())
}

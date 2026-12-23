//! Package or compare experimental `.voxstream` files on the CPU.
//!
//! Use `--out` to write one selected variant per input. Omit it to compare layouts,
//! compression policies and chunk sizes in memory. Use `--repeat` to include decode
//! timings.
#[path = "common/policy.rs"]
mod policy;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, ValueEnum};
use policy::Policy;
use std::{
    fs::{self, File},
    io::{BufWriter, Cursor, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use voxlets_core::{
    Voxels,
    encoding::{Encoding, Profile},
    stream::{self, Archive, Codec, Directory, Layout, frames},
};

const FIXTURES: [&str; 7] = [
    "bakes/forest/linden.voxlets",
    "bakes/forest/pine.voxlets",
    "bakes/production/linden-whole.voxlets",
    "bakes/production/pine-whole.voxlets",
    "bakes/production/branch.voxlets",
    "bakes/production/maple.voxlets",
    "bakes/production/cross.voxlets",
];
const CHUNKS_KIB: [u32; 4] = [0, 64, 128, 256];
const BUILD: &str = if cfg!(debug_assertions) {
    "debug"
} else {
    "release"
};

#[derive(Clone, Copy, Debug, PartialEq, ValueEnum)]
enum Format {
    Original,
    Compact,
    CompactSparse,
}
impl Format {
    fn layout(self) -> Layout {
        Layout {
            encoding: match self {
                Self::Original => Encoding::Original,
                _ => Encoding::Compact,
            },
            sparse: self == Self::CompactSparse,
        }
    }
}

#[derive(Parser)]
struct Args {
    /// Input files. Omit to use the seven local samples.
    files: Vec<PathBuf>,
    /// Write the selected variant to this directory. Each filename includes the
    /// variant.
    #[arg(long, conflicts_with_all = ["repeat", "csv"])]
    out: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "compact")]
    layout: Format,
    #[arg(long, value_enum, default_value = "hybrid")]
    policy: Policy,
    /// Set the decoded field chunk size in KiB. Zero keeps each field whole.
    #[arg(long, default_value_t = 0)]
    chunk_kib: u32,
    /// Report median decode times over this many runs. Zero skips timing.
    #[arg(long, default_value_t = 0)]
    repeat: usize,
    /// CSV path. Defaults to bakes/stream/sizes.csv or
    /// bakes/stream/decode-<build>.csv with --repeat.
    #[arg(long)]
    csv: Option<PathBuf>,
}

/// Compare whole and incremental field decodes with the reference bytes. Check
/// regional error scores and the amount of data read.
fn verify(file: &[u8], data: &Voxels, profile: &Profile) -> Result<Directory> {
    let mut decoder = frames::Decoder::new()?;
    let mut scratch = vec![0; 64 << 10];
    let mut archive = Archive::open(Cursor::new(file), 64 << 20)?;
    let dir = archive.directory().clone();
    let last = dir.levels().len() - 1;
    let Layout { encoding, sparse } = dir.layout();
    for k in (0..=last).rev() {
        let level = &data.levels()[k];
        let words = profile.plan(level, k, encoding, sparse).encode(level);
        let expected: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut field = vec![0; expected.len()];
        archive.read_field(k, &mut field, |s, d| decoder.decompress(s, d))?;
        ensure!(field == expected, "field mismatch in mip {k}");
        if k == last {
            ensure!(archive.bytes_read() == dir.head_len(), "extra fallback I/O");
        }
        let mut parts = Vec::with_capacity(expected.len());
        for c in dir.field_chunks(k) {
            let stored = &file[c.offset as usize..][..c.stored as usize];
            match c.codec {
                Codec::Raw => parts.extend_from_slice(stored),
                Codec::Zstd => {
                    let sink = |b: &[u8], _| {
                        parts.extend_from_slice(b);
                        Ok(())
                    };
                    decoder.decompress_parts(stored, c.decoded as usize, &mut scratch, sink)?
                }
            }
        }
        ensure!(parts == expected, "bounded decode mismatch in mip {k}");
        let cuts = archive.read_cuts(k, |s, d| decoder.decompress(s, d))?;
        ensure!(cuts.as_ref().map(|c| c.errors.as_slice()) == data.cluster(k).map(|c| c.1));
    }
    ensure!(archive.bytes_read() == dir.file_len() && dir.file_len() == file.len() as u64);
    Ok(dir)
}

/// Return the middle elapsed time in milliseconds after sorting. `repeat` must be
/// positive.
fn median(repeat: usize, mut run: impl FnMut() -> Result<()>) -> Result<f64> {
    let mut times = Vec::with_capacity(repeat);
    for _ in 0..repeat {
        let start = Instant::now();
        run()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    Ok(times[times.len() / 2])
}

/// Measure the fallback and finer levels separately in milliseconds. Include checksum
/// checks, decompression and field validation. Exclude file I/O.
fn time(file: &[u8], repeat: usize) -> Result<[f64; 2]> {
    let dir = Directory::decode(file)?;
    let last = dir.levels().len() - 1;
    let mut decoder = frames::Decoder::new()?;
    let mut scratch = vec![0; 64 << 10];
    let largest = dir.levels().iter().map(|l| l.field_bytes).max();
    let mut target = vec![0u8; largest.unwrap_or(0) as usize];
    let mut levels = |range: std::ops::Range<usize>| -> Result<()> {
        for k in range.rev() {
            let mut check = stream::FieldCheck::new(dir.levels()[k], dir.layout());
            let mut at = 0;
            for c in dir.field_chunks(k) {
                let stored = &file[c.offset as usize..][..c.stored as usize];
                c.verify(stored)?;
                let mut sink = |bytes: &[u8], _| {
                    check.feed(bytes)?;
                    target[at..at + bytes.len()].copy_from_slice(bytes);
                    at += bytes.len();
                    Ok(())
                };
                match c.codec {
                    Codec::Raw => sink(stored, 0)?,
                    Codec::Zstd => {
                        decoder.decompress_parts(stored, c.decoded as usize, &mut scratch, sink)?
                    }
                }
            }
            check.finish()?;
        }
        std::hint::black_box(&target);
        Ok(())
    };
    Ok([
        median(repeat, || levels(last..last + 1))?,
        median(repeat, || levels(0..last))?,
    ])
}

// Include the parent directory to distinguish samples with the same tree name.
fn name(path: &Path) -> Result<String> {
    let stem = path.file_stem().context("missing file name")?;
    let folder = path.parent().and_then(|p| p.file_name());
    Ok(match folder {
        Some(f) => format!("{}-{}", f.to_string_lossy(), stem.to_string_lossy()),
        None => stem.to_string_lossy().into_owned(),
    })
}

#[derive(Clone, Copy, Default)]
struct Total {
    ordinary: u64,
    file: u64,
    head: u64,
    gpu: u64,
    finer_ms: f64,
}

/// Compare streaming options for each asset and report total sizes relative to the input files.
fn audit(inputs: &[(String, Vec<u8>)], repeat: usize, mut out: impl Write) -> Result<()> {
    write!(
        out,
        "asset,layout,policy,chunk_kib,ordinary_file,file,directory,first_read,fallback_gpu,gpu,finer_gpu,finer_stored,cuts,cuts_stored,chunks,zstd_chunks,largest_stored"
    )?;
    if repeat > 0 {
        write!(out, ",repeat,fallback_ms,finer_ms,ordinary_ms,build")?;
    }
    writeln!(out)?;
    let mut totals: Vec<((Format, Policy, u32), Total)> = vec![];
    for (name, bytes) in inputs {
        let data = Voxels::decode(bytes)?;
        let profile = Profile::new(&data);
        // Time both decoding the `.voxlets` file and scanning its voxels to build the profile.
        let ordinary_ms = if repeat > 0 {
            median(repeat, || {
                let data = Voxels::decode(bytes)?;
                std::hint::black_box(Profile::new(&data));
                Ok(())
            })?
        } else {
            0.
        };
        let last = data.levels().len() - 1;
        for &format in Format::value_variants() {
            for &policy in Policy::value_variants() {
                for kib in CHUNKS_KIB {
                    let mut file = vec![];
                    policy.write(&data, format.layout(), kib, &mut file)?;
                    let dir = verify(&file, &data, &profile)
                        .with_context(|| format!("{name} {format:?} {policy:?} {kib}"))?;
                    let gpu = |k: usize| u64::from(dir.levels()[k].field_bytes);
                    let finer: u64 = (0..last).map(gpu).sum();
                    let fields = (0..last).flat_map(|k| dir.field_chunks(k));
                    let cuts: Vec<_> = (0..last).filter_map(|k| dir.cut_chunk(k)).collect();
                    let all: Vec<_> = (0..=last)
                        .flat_map(|k| dir.field_chunks(k).iter().chain(dir.cut_chunk(k)))
                        .collect();
                    write!(
                        out,
                        "{name},{format:?},{policy:?},{kib},{},{},{},{},{},{},{finer},{},{},{},{},{},{}",
                        bytes.len(),
                        file.len(),
                        dir.directory_len(),
                        dir.head_len(),
                        gpu(last),
                        gpu(last) + finer,
                        fields.map(|c| u64::from(c.stored)).sum::<u64>(),
                        cuts.iter().map(|c| u64::from(c.decoded)).sum::<u64>(),
                        cuts.iter().map(|c| u64::from(c.stored)).sum::<u64>(),
                        all.len(),
                        all.iter().filter(|c| c.codec == Codec::Zstd).count(),
                        all.iter().map(|c| c.stored).max().unwrap_or(0),
                    )?;
                    let mut finer_ms = 0.;
                    if repeat > 0 {
                        let fallback_ms;
                        [fallback_ms, finer_ms] = time(&file, repeat)?;
                        write!(
                            out,
                            ",{repeat},{fallback_ms:.4},{finer_ms:.4},{ordinary_ms:.4},{BUILD}"
                        )?;
                    }
                    writeln!(out)?;
                    let key = (format, policy, kib);
                    let i = totals.iter().position(|t| t.0 == key).unwrap_or_else(|| {
                        totals.push((key, Total::default()));
                        totals.len() - 1
                    });
                    let t = &mut totals[i].1;
                    t.ordinary += bytes.len() as u64;
                    t.file += file.len() as u64;
                    t.head += dir.head_len();
                    t.gpu += gpu(last) + finer;
                    t.finer_ms += finer_ms;
                }
            }
        }
        println!("{name}: every variant matches the encoder");
    }
    out.flush()?;
    print!(
        "{:<14}{:<12}{:>9}{:>12}{:>8}{:>12}{:>12}",
        "layout", "policy", "chunk KiB", "file", "of orig", "first read", "GPU fields"
    );
    println!("{}", if repeat > 0 { "   finer ms" } else { "" });
    for ((format, policy, kib), t) in totals {
        print!(
            "{:<14}{:<12}{kib:>9}{:>12}{:>7.1}%{:>12}{:>12}",
            format!("{format:?}"),
            format!("{policy:?}"),
            t.file,
            100. * t.file as f64 / t.ordinary as f64,
            t.head,
            t.gpu,
        );
        if repeat > 0 {
            print!("{:>11.2}", t.finer_ms);
        }
        println!();
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let files = if args.files.is_empty() {
        FIXTURES.map(PathBuf::from).to_vec()
    } else {
        args.files
    };
    let inputs = files
        .iter()
        .map(|path| {
            let bytes = fs::read(path).with_context(|| path.display().to_string())?;
            Ok((name(path)?, bytes))
        })
        .collect::<Result<Vec<_>>>()?;
    if let Some(dir) = args.out {
        fs::create_dir_all(&dir)?;
        let layout = args.layout.layout();
        let mut names: Vec<_> = inputs.iter().map(|(name, _)| name).collect();
        names.sort_unstable();
        if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            bail!("two inputs would both be written as {}", pair[0]);
        }
        for (name, bytes) in &inputs {
            let data = Voxels::decode(bytes)?;
            let mut file = vec![];
            args.policy
                .write(&data, layout, args.chunk_kib, &mut file)?;
            let packed = verify(&file, &data, &Profile::new(&data))?;
            let fallback = packed.levels().last().map_or(0, |l| l.field_bytes);
            ensure!(
                packed.head_len().max(u64::from(fallback)) <= bevy_voxlets::HEAD_LIMIT,
                "{name}: the coarsest mip is too large for the loader"
            );
            let variant = args.policy.label(layout, args.chunk_kib);
            let out = dir.join(format!("{name}-{variant}.voxstream"));
            fs::write(&out, &file)?;
            println!("{} ({} bytes)", out.display(), file.len());
        }
        return Ok(());
    }
    let csv = args.csv.unwrap_or_else(|| {
        PathBuf::from("bakes/stream").join(match args.repeat {
            0 => "sizes.csv".to_owned(),
            _ => format!("decode-{BUILD}.csv"),
        })
    });
    if let Some(dir) = csv.parent() {
        fs::create_dir_all(dir)?;
    }
    audit(&inputs, args.repeat, BufWriter::new(File::create(&csv)?))?;
    println!("Per-asset rows in {}", csv.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::{UVec3, Vec3};
    use voxlets_core::{Fit, Grid, Level, cluster_grid};

    /// Use enough data to split fields into several 64 KiB chunks and exercise the
    /// hybrid policy's size threshold.
    fn synthetic() -> Voxels {
        let mut grid = Grid {
            lower: Vec3::ZERO,
            edge: 0.25,
            dims: UVec3::splat(64),
        };
        let mut levels = vec![];
        for _ in 0..4 {
            let cells = (0..grid.cells()).step_by(7).map(|i| {
                let color = i.wrapping_mul(2654435761) & 0xffffff;
                let rate = 1. + (i % 97) as f32 / 7.;
                let record = [color, 0x3c00, 0x3c000000, 0x3c000000, rate.to_bits(), 0];
                (i, record)
            });
            levels.push(Level::pack(grid, Fit::Scalar, cells).unwrap());
            grid = cluster_grid(grid);
        }
        Voxels::exact([5; 16], levels).unwrap()
    }

    #[test]
    fn policies_differ_only_where_they_claim_to() {
        let data = synthetic();
        let mut bypassed = 0;
        for &format in Format::value_variants() {
            for kib in CHUNKS_KIB {
                let write = |policy: Policy| {
                    let mut file = vec![];
                    let dir = policy.write(&data, format.layout(), kib, &mut file);
                    (dir.unwrap(), file)
                };
                let [raw, fallback, hybrid, zstd] = [
                    Policy::Raw,
                    Policy::RawFallback,
                    Policy::Hybrid,
                    Policy::Zstd,
                ]
                .map(write);
                let finer =
                    |(dir, file): &(Directory, Vec<u8>)| file[dir.head_len() as usize..].to_vec();
                let head = |(dir, file): &(Directory, Vec<u8>)| {
                    file[dir.directory_len()..dir.head_len() as usize].to_vec()
                };
                // RawFallback should match Raw for the fallback and Zstd for finer
                // data.
                assert!(finer(&fallback) == finer(&zstd));
                assert!(head(&fallback) == head(&raw) && head(&fallback) == head(&hybrid));
                assert!(head(&fallback).len() > head(&zstd).len());
                assert!(finer(&fallback).len() <= finer(&hybrid).len());
                assert!(finer(&hybrid).len() < finer(&raw).len());

                // Use the Zstd sizes to check which finer chunks Hybrid should leave
                // raw.
                let chunks = |dir: &Directory| -> Vec<_> {
                    (0..dir.levels().len() - 1)
                        .flat_map(|k| dir.field_chunks(k).iter().chain(dir.cut_chunk(k)))
                        .copied()
                        .collect()
                };
                for (h, z) in chunks(&hybrid.0).iter().zip(chunks(&zstd.0)) {
                    let saved = z.decoded - z.stored;
                    let small = h.decoded < 4096 || saved * 16 < h.decoded;
                    assert_eq!(h.codec == Codec::Raw, small || z.codec == Codec::Raw);
                    bypassed += usize::from(small && z.codec == Codec::Zstd);
                }
            }
        }
        assert!(bypassed > 0, "no chunk exercised the hybrid bypass");
    }

    #[test]
    fn synthetic_and_local_fixtures_match_in_every_variant() {
        let mut bytes = vec![];
        synthetic().write(&mut bytes).unwrap();
        audit(&[("synthetic".to_owned(), bytes)], 0, std::io::sink()).unwrap();
        let inputs: Vec<_> = FIXTURES
            .iter()
            .filter_map(|p| Some((name(Path::new(p)).unwrap(), fs::read(p).ok()?)))
            .collect();
        println!("{} of 7 local fixtures found", inputs.len());
        if !inputs.is_empty() {
            audit(&inputs, 0, std::io::sink()).unwrap();
        }
    }
}

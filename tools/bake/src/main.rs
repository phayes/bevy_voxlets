//! Small offline front end for the RAMI and Procgena fixtures.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use glam::{Mat4, Vec2, Vec3, Vec4};
use serde::Deserialize;
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use voxlets_bake::*;

#[derive(Parser)]
#[command(about = "Bake a RAMI foliage GLB or a Stage 4 Procgena card export")]
struct Args {
    input: PathBuf,
    output: PathBuf,
    /// Voxel sizes, finest first, separated by commas.
    #[arg(long, value_delimiter = ',', required = true)]
    edges: Vec<f32>,
    #[arg(long, default_value_t = 8)]
    samples: u32,
    #[arg(long, default_value_t = 1)]
    seed: u32,
    /// Use the WESL compute path on the default adapter.
    #[arg(long)]
    gpu: bool,
    /// Also bake on the CPU and report discrepancies.
    #[arg(long, requires = "gpu")]
    compare: bool,
    #[arg(long, default_value_t = 0.5)]
    cutoff: f32,
    #[arg(long, default_value_t = 0)]
    mip: u32,
    #[arg(long)]
    bilinear: bool,
    /// Force a fit. Defaults to directional for cards and scalar for RAMI.
    #[arg(long,value_parser=["scalar","directional"])]
    fit: Option<String>,
}
fn tree(path: &Path) -> Result<Source> {
    let scene = voxlets_reference::tree::load(&fs::read(path)?, false)?;
    let meshes = scene
        .meshes
        .into_iter()
        .map(|m| Mesh {
            vertices: m
                .vertices
                .into_iter()
                .map(|v| Vertex::at(v.as_vec3().to_array().into()))
                .collect(),
            faces: m.faces,
            material: 0,
        })
        .collect();
    let placements = scene
        .instances
        .into_iter()
        .map(|i| Placement {
            mesh: i.mesh,
            transform: Mat4::from(glam::Affine3A::from_cols_array(
                &i.local_to_world.as_affine3a().to_cols_array(),
            )),
        })
        .collect();
    Ok(Source {
        meshes,
        placements,
        materials: vec![Material::opaque(Vec3::new(0.105, 0.32, 0.045))],
    })
}
#[derive(Deserialize)]
struct Card {
    p: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    n: Vec<[f32; 3]>,
    t: Vec<[f32; 4]>,
    i: Vec<u32>,
}
fn cards(a: &Args) -> Result<Source> {
    let g: Card = serde_json::from_slice(&fs::read(&a.input)?)?;
    let species = if a.input.file_stem().unwrap() == "branch" {
        "fir"
    } else {
        "maple"
    };
    let img = |map: &str| -> Result<_> {
        Ok(image::open(
            a.input
                .with_file_name(format!("{species}-{map}-bc7-{}.png", a.mip)),
        )?
        .into_rgba8())
    };
    let color = img("color")?;
    let normal = img("normal")?;
    ensure!(
        color.dimensions() == normal.dimensions(),
        "map size mismatch"
    );
    let linear = |v: u8| {
        let x = v as f32 / 255.;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    let texels = color
        .pixels()
        .zip(normal.pixels())
        .map(|(c, n)| {
            let [r, g, b, alpha] = c.0;
            Texel::new(
                Vec4::new(linear(r), linear(g), linear(b), alpha as f32 / 255.),
                Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32) / 127.5 - 1.,
            )
        })
        .collect();
    ensure!(
        g.p.len() == g.uv.len()
            && g.p.len() == g.n.len()
            && g.p.len() == g.t.len()
            && g.i.len().is_multiple_of(3),
        "invalid card"
    );
    let vertices = (0..g.p.len())
        .map(|i| Vertex {
            position: Vec3::from(g.p[i]),
            normal: Vec3::from(g.n[i]),
            uv: Vec2::from(g.uv[i]),
            tangent: Vec4::from(g.t[i]),
        })
        .collect();
    Ok(Source::single(
        vertices,
        g.i.as_chunks::<3>().0.to_vec(),
        Material {
            width: color.width(),
            height: color.height(),
            texels,
            cutoff: a.cutoff,
            bilinear: a.bilinear,
            double_sided: true,
        },
    ))
}
fn main() -> Result<()> {
    let a = Args::parse();
    ensure!(
        a.input != a.output && a.output.extension().is_some_and(|e| e == "voxlets"),
        "choose a separate .voxlets output"
    );
    let card = a.input.extension().is_some_and(|ext| ext == "json");
    let settings = Settings {
        samples: a.samples,
        seed: a.seed,
        fit: match a.fit.as_deref() {
            Some("directional") => Fit::Directional,
            None if card => Fit::Directional,
            _ => Fit::Scalar,
        },
    };
    let start = Instant::now();
    let data = if card { cards(&a)? } else { tree(&a.input)? }.prepare()?;
    println!(
        "Prepared {:?} field in {:.3}s",
        settings.fit,
        start.elapsed().as_secs_f32()
    );
    let gpu = if a.gpu {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
        println!("GPU {}", adapter.get_info().name);
        let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))?;
        Some(GpuBaker::new(&d, &q)?)
    } else {
        None
    };
    let now = Instant::now();
    let asset = match gpu {
        Some(b) => b.bake(&data, &a.edges, settings)?,
        None => data.bake(&a.edges, settings)?,
    };
    println!(
        "Baked {} levels in {:.3}s",
        a.edges.len(),
        now.elapsed().as_secs_f32()
    );
    for l in asset.levels() {
        let g = l.grid();
        println!(
            "edge {:.4}  {:?}  {} active  {} bytes",
            g.edge,
            g.dims,
            l.occupied(),
            l.byte_len()
        );
        if a.compare {
            let now = Instant::now();
            let cpu = data.cpu_level(g, settings)?;
            let (mut different, mut count, mut sum, mut peak) = (0, 0, 0f64, 0f32);
            for i in 0..g.cells() {
                let c = g.coords(i);
                let (x, y) = (cpu.record(c).is_some(), l.record(c).is_some());
                if !x && !y {
                    continue;
                }
                different += usize::from(x != y);
                for d in [Vec3::X, Vec3::Y, Vec3::Z] {
                    let error =
                        ((-cpu.rate(c, d) * g.edge).exp() - (-l.rate(c, d) * g.edge).exp()).abs();
                    sum += error as f64;
                    peak = peak.max(error);
                    count += 1;
                }
            }
            println!(
                "CPU {:.3}s  occupancy disagreements {different}  transmittance MAE {:.7}  peak {:.7}",
                now.elapsed().as_secs_f32(),
                sum / count.max(1) as f64,
                peak
            );
        }
    }
    if let Some(dir) = a.output.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut file = BufWriter::new(fs::File::create(&a.output).context("creating .voxlets")?);
    asset.write(&mut file)?;
    file.flush()?;
    ensure!(
        Voxels::decode(&fs::read(&a.output)?)? == asset,
        "asset round trip"
    );
    Ok(())
}

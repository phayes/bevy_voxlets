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
    /// YAML recipe. Explicit command line values take precedence.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Voxel sizes separated by commas, finest first. Double the edge at each level.
    #[arg(long, value_delimiter = ',', required_unless_present = "config")]
    edges: Option<Vec<f32>>,
    #[arg(long)]
    samples: Option<u32>,
    #[arg(long)]
    seed: Option<u32>,
    /// Include the RAMI wood material as well as foliage.
    #[arg(long)]
    include_wood: bool,
    /// Use the WESL compute path on the default adapter.
    #[arg(long)]
    gpu: bool,
    /// Disable hardware ray tracing for all jobs in this command. Requires --gpu.
    #[arg(long, requires = "gpu")]
    no_ray_tracing: bool,
    /// Evaluate cuts on the existing output file without replacing it. Emit CSV.
    #[arg(long, conflicts_with = "gpu")]
    study_cuts: bool,
    /// Export direct-to-finest cut errors from an existing bake as JSON on stdout.
    #[arg(long, conflicts_with_all = ["gpu", "study_cuts"])]
    cut_scores: bool,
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
    /// Start another bake. Supply a new input, output and flags. GPU jobs share one device.
    #[arg(long, value_name="ARGS", num_args=1.., allow_hyphen_values=true)]
    next: Vec<std::ffi::OsString>,
}
impl Args {
    fn options(&self, card: bool, mut config: BakeOptions) -> Result<BakeOptions> {
        if let Some(edges) = &self.edges {
            config.edges.clone_from(edges);
        }
        ensure!(
            !config.edges.is_empty(),
            "supply --edges or a recipe with edges"
        );
        if let Some(n) = self.samples {
            config.samples_per_axis = n;
        }
        if let Some(seed) = self.seed {
            config.seed = seed;
        }
        if let Some(fit) = self.fit.as_deref() {
            config.defaults.fit = Some(if fit == "directional" {
                Fit::Directional
            } else {
                Fit::Scalar
            });
            for rule in config.tags.values_mut() {
                rule.fit = None;
            }
        }
        if card {
            ensure!(!self.include_wood, "--include-wood requires a RAMI tree");
            config.defaults.fit.get_or_insert(Fit::Directional);
        } else {
            // Fixture defaults live here, outside the generic baker.
            let wood = config.tags.entry("wood".into()).or_default();
            if self.include_wood {
                wood.include = Some(true);
            } else if config.defaults.include.is_none() {
                wood.include.get_or_insert(false);
            }
        }
        Ok(config)
    }
}

fn tree(path: &Path, wood: bool) -> Result<Source> {
    use voxlets_reference::film::Layer;
    let (meshes, instances) = voxlets_reference::tree::geometry(&fs::read(path)?, wood)?;
    let meshes = meshes
        .into_iter()
        .map(|m| Mesh {
            vertices: m
                .vertices
                .into_iter()
                .map(|v| Vertex::at(v.as_vec3().to_array().into()))
                .collect(),
            faces: m.faces,
            material: usize::from(m.layer == Layer::Wood),
        })
        .collect();
    let placements = instances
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
        materials: vec![
            Material::opaque(Vec3::new(0.105, 0.32, 0.045)),
            // Same sRGB bark as the viewer, converted to linear.
            Material::opaque(Vec3::new(0.39, 0.29, 0.205).map(|c| ((c + 0.055) / 1.055).powf(2.4))),
        ],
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
            wrap: [Wrap::Clamp; 2],
        },
    ))
}
fn init_gpu(ray_tracing: bool) -> Result<GpuBaker> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    println!("GPU {}", adapter.get_info().name);
    // Large trees can exceed wgpu's default 128 MiB storage buffer limit.
    // Request the full buffer sizes the GPU supports.
    let supported = adapter.limits();
    let mut device = wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
            max_buffer_size: supported.max_buffer_size,
            ..Default::default()
        },
        ..Default::default()
    };
    // Ray queries need both the feature and the GPU's limits for ray tracing scenes.
    let rays = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    if ray_tracing && adapter.features().contains(rays) {
        device.required_features |= rays;
        device.required_limits = device
            .required_limits
            .using_acceleration_structure_values(supported);
        // SAFETY: We accept the risk of bugs in wgpu's experimental ray queries.
        // The baker builds every scene it traces.
        device.experimental_features = unsafe { wgpu::ExperimentalFeatures::enabled() };
    }
    let (d, q) = pollster::block_on(adapter.request_device(&device))?;
    let gpu = GpuBaker::new(&d, &q)?;
    println!(
        "Ray tracing {}",
        if gpu.uses_ray_tracing() { "on" } else { "off" }
    );
    Ok(gpu)
}

fn jobs(mut job: Args) -> Result<Vec<Args>> {
    let mut jobs = Vec::new();
    loop {
        let rest = std::mem::take(&mut job.next);
        jobs.push(job);
        if rest.is_empty() {
            break;
        }
        job = Args::parse_from(std::iter::once("voxlets_cli".into()).chain(rest));
    }
    let mut outputs = std::collections::HashSet::new();
    for a in &jobs {
        ensure!(
            jobs.len() == 1 || !(a.study_cuts || a.cut_scores),
            "cut analysis requires a single job"
        );
        ensure!(
            a.output.extension().is_some_and(|e| e == "voxlets")
                && outputs.insert(&a.output)
                && jobs
                    .iter()
                    .all(|j| j.input != a.output && j.config.as_ref() != Some(&a.output)),
            "choose a separate .voxlets output for each job"
        );
    }
    Ok(jobs)
}

fn main() -> Result<()> {
    let jobs = jobs(Args::parse())?;
    let ray_tracing = !jobs.iter().any(|a| a.no_ray_tracing);
    let mut gpu = None;
    for a in &jobs {
        if jobs.len() > 1 {
            println!("Baking {} to {}", a.input.display(), a.output.display());
        }
        bake_job(a, &mut gpu, ray_tracing)?;
    }
    Ok(())
}

fn bake_job(a: &Args, shared: &mut Option<GpuBaker>, ray_tracing: bool) -> Result<()> {
    let card = a.input.extension().is_some_and(|ext| ext == "json");
    let config = if let Some(path) = &a.config {
        ensure!(path != &a.output, "choose a separate output file");
        yaml_serde::from_slice(&fs::read(path)?)
            .with_context(|| format!("invalid recipe {}", path.display()))?
    } else {
        BakeOptions::default()
    };
    let options = a.options(card, config)?;
    let start = Instant::now();
    let tags = BakeTags {
        materials: if card {
            [(0, "card".into())].into()
        } else {
            [(0, "foliage".into()), (1, "wood".into())].into()
        },
        ..BakeTags::default()
    };
    let source = if card {
        cards(a)?
    } else {
        tree(&a.input, options.resolve(Some("wood")).is_some())?
    };
    let plan = options.prepare(&source, &tags)?;
    drop(source);
    if a.cut_scores {
        let asset = Voxels::decode(&fs::read(&a.output)?)?;
        let scores = plan.direct_cut_scores(&asset)?;
        serde_json::to_writer(std::io::stdout().lock(), &(asset.source_hash(), scores))?;
        return Ok(());
    }
    if a.study_cuts {
        let asset = Voxels::decode(&fs::read(&a.output)?)?;
        print!("{}", plan.study_cuts(&asset)?);
        return Ok(());
    }
    println!(
        "Prepared {:?} field in {:.3}s",
        plan.fit(),
        start.elapsed().as_secs_f32()
    );
    if a.gpu && shared.is_none() {
        *shared = Some(init_gpu(ray_tracing)?);
    }
    let gpu = shared.as_ref().filter(|_| a.gpu);
    let now = Instant::now();
    let asset = match gpu {
        Some(b) => plan.bake_gpu(b)?,
        None => plan.bake()?,
    };
    println!(
        "Baked {} levels in {:.3}s",
        options.edges.len(),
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
            let cpu = plan.cpu_level(g)?;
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
    for k in 0..asset.levels().len() - 1 {
        let (level, errors) = asset.cluster(k).unwrap();
        let mut active = errors
            .iter()
            .enumerate()
            .filter_map(|(i, &e)| {
                ((level.words()[3 * i] | level.words()[3 * i + 1]) != 0).then_some(e)
            })
            .collect::<Vec<_>>();
        active.sort_unstable_by(f32::total_cmp);
        if !active.is_empty() {
            println!(
                "L{k} {} nonempty coarse blocks, error quartiles {:?}",
                active.len(),
                [1, 2, 3].map(|q| active[active.len() * q / 4])
            );
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_recipes_and_outputs() {
        let batch = |other: &str| {
            Args::try_parse_from([
                "bake",
                "a.glb",
                "a.voxlets",
                "--gpu",
                "--edges",
                "0.1",
                "--next",
                "b.glb",
                other,
                "--edges",
                "0.2,0.4",
                "--next",
                "c.json",
                "c.voxlets",
                "--gpu",
                "--edges",
                "0.05",
                "--bilinear",
            ])
            .unwrap()
        };
        let j = jobs(batch("b.voxlets")).unwrap();
        assert_eq!(j.len(), 3);
        assert!(j[0].gpu && !j[1].gpu && j[2].gpu);
        assert_eq!(j[1].edges.as_deref(), Some([0.2, 0.4].as_slice()));
        assert!(j[2].bilinear && !j[0].bilinear);
        assert!(jobs(batch("a.voxlets")).is_err());
    }

    #[test]
    fn recipe_and_cli_precedence() {
        let args = |extra: &[&str]| {
            Args::try_parse_from(
                ["bake", "x.glb", "x.voxlets", "--config", "config.yaml"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
            .unwrap()
        };
        let config = || yaml_serde::from_str(include_str!("../foliage-only.yaml")).unwrap();
        let a = args(&[]).options(false, config()).unwrap();
        assert_eq!(a.resolve(Some("wood")), None);
        assert_eq!(a.resolve(Some("foliage")), Some(Fit::Scalar));
        assert_eq!(a.resolve(Some("card")), Some(Fit::Directional));
        let b = args(&[
            "--include-wood",
            "--fit",
            "scalar",
            "--edges",
            "0.4,0.8",
            "--samples",
            "5",
            "--seed",
            "9",
        ])
        .options(false, config())
        .unwrap();
        assert_eq!(b.resolve(Some("wood")), Some(Fit::Scalar));
        assert_eq!(b.resolve(Some("card")), Some(Fit::Scalar));
        assert_eq!(b.edges, [0.4, 0.8]);
        assert_eq!((b.samples_per_axis, b.seed), (5, 9));
        let tree = yaml_serde::from_str(include_str!("../whole-tree.yaml")).unwrap();
        assert_eq!(
            args(&[])
                .options(false, tree)
                .unwrap()
                .resolve(Some("wood")),
            Some(Fit::Scalar)
        );
        for input in [
            "edges: [0.1]\ndefaults: {fit: auto}",
            "tags: { pine: {edge: 0.2} }",
            "samples: 3",
        ] {
            assert!(yaml_serde::from_str::<BakeOptions>(input).is_err());
        }
    }
}

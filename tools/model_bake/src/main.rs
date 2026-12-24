//! Use `voxlets bake` to turn tagged glTF models into `.voxmodel` files.
use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};
use voxlets::bake::GpuBaker;
use voxlets_model::{Model, ModelBaker, ModelConfig, ModelFile, ModelPlan, file_identity};

#[derive(Parser)]
#[command(name = "voxlets", about = "Prepare models for Voxlets")]
enum Command {
    /// Bake glTF models into .voxmodel files with meshlets, voxels or both for each part.
    ///
    /// For pine.glb, look for pine.bake.yaml first, then bake.yaml in the same folder.
    /// Use defaults if neither exists. Skip models whose output is up to date.
    Bake(Bake),
}

#[derive(clap::Args)]
struct Bake {
    /// Pass .glb or .gltf files or folders containing them. Subfolders are skipped.
    #[arg(required = true)]
    models: Vec<PathBuf>,
    /// Choose a .voxmodel path for one model or an output folder for all models.
    /// By default each file goes beside its source.
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Override per-model settings with one YAML file for all inputs.
    #[arg(short, long)]
    config: Option<PathBuf>,
    /// Show parts, tags, settings and output paths without baking or writing files.
    #[arg(long)]
    dry_run: bool,
    /// Rebuild even up-to-date models.
    #[arg(long)]
    force: bool,
    /// Use compute shaders for ray tracing. Add --force to rebuild up-to-date files
    /// because changing this option alone leaves them current.
    #[arg(long)]
    no_ray_tracing: bool,
}

/// Source model and destination file for one bake.
#[derive(Debug, PartialEq)]
struct Job {
    model: PathBuf,
    output: PathBuf,
}

fn main() -> ExitCode {
    let Command::Bake(args) = Command::parse();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::FAILURE
        }
    }
}

/// After setup, continue past individual failures and return an error if any model failed.
fn run(args: &Bake) -> Result<()> {
    let jobs = jobs(&args.models, args.output.as_deref())?;
    let shared = args.config.as_deref().map(settings).transpose()?;
    let mut baker = None;
    let mut failed = 0;
    for job in &jobs {
        println!("{}", job.model.display());
        if let Err(error) = bake(args, job, shared.as_ref(), &mut baker) {
            eprintln!("  error: {error:#}");
            failed += 1;
        }
    }
    ensure!(failed == 0, "{failed} of {} models failed", jobs.len());
    Ok(())
}

/// Expand each folder in sorted order and reject jobs that share an output path.
fn jobs(inputs: &[PathBuf], output: Option<&Path>) -> Result<Vec<Job>> {
    let mut models = vec![];
    for input in inputs {
        if input.is_dir() {
            let context = || format!("reading {}", input.display());
            let files = fs::read_dir(input).with_context(context)?;
            let files = files.map(|file| Ok(file?.path()));
            let mut files = files.collect::<Result<Vec<_>>>().with_context(context)?;
            files.retain(|path| is_model(path) && path.is_file());
            ensure!(
                !files.is_empty(),
                "{} has no .glb or .gltf models",
                input.display()
            );
            files.sort();
            models.extend(files);
        } else {
            ensure!(
                is_model(input),
                "{} isn't a .glb or .gltf model",
                input.display()
            );
            ensure!(input.is_file(), "{} doesn't exist", input.display());
            models.push(input.clone());
        }
    }

    let is_output = |path: &Path| path.extension().is_some_and(|e| e == "voxmodel");
    let single = output.filter(|path| is_output(path));
    ensure!(
        single.is_none() || models.len() == 1,
        "choose a folder for the output, because there are {} models",
        models.len()
    );
    let mut makers = HashMap::new();
    let mut jobs = vec![];
    for model in models {
        let beside = model.with_extension("voxmodel");
        let output = match (single, output) {
            (Some(file), _) => file.to_owned(),
            (None, Some(folder)) => folder.join(beside.file_name().unwrap()),
            (None, None) => beside,
        };
        if let Some(other) = makers.insert(output.clone(), model.clone()) {
            bail!(
                "{} and {} would both become {}",
                other.display(),
                model.display(),
                output.display()
            );
        }
        jobs.push(Job { model, output });
    }
    Ok(jobs)
}

fn is_model(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf"))
}

fn settings(path: &Path) -> Result<ModelConfig> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    ModelConfig::from_yaml(&text).with_context(|| format!("invalid settings in {}", path.display()))
}

fn bake(
    args: &Bake,
    job: &Job,
    shared: Option<&ModelConfig>,
    baker: &mut Option<ModelBaker>,
) -> Result<()> {
    let (config, from) = match shared {
        Some(config) => (config.clone(), args.config.clone()),
        None => ModelConfig::for_model(&job.model)?,
    };
    match from {
        Some(path) => println!("  settings: {}", path.display()),
        None => println!("  settings: defaults"),
    }

    // Fingerprint before loading so a change during loading makes the output stale.
    let fingerprint = config.fingerprint(&file_identity(&job.model)?)?;
    let current = job.output.exists() && is_current(&job.output, fingerprint);
    if current && !args.force && !args.dry_run {
        println!("  {} is up to date", job.output.display());
        return Ok(());
    }

    let model = Model::load(&job.model, &config)?;
    let plan = ModelPlan::new(&model.scene, &config)?;
    for warning in model.warnings.iter().chain(&plan.warnings(&model.scene)) {
        eprintln!("  warning: {warning}");
    }
    if args.dry_run {
        print!("{}", plan.describe(&model.scene));
        let state = if current { ", which is up to date" } else { "" };
        println!("  output: {}{state}", job.output.display());
        return Ok(());
    }

    // Open the GPU on the first actual bake and reuse it for later models.
    if baker.is_none() {
        *baker = Some(open(!args.no_ray_tracing)?);
    }
    let baker = baker.as_ref().unwrap();
    let start = Instant::now();
    let source = baker.importer().upload(&model)?.finish()?;
    let baked = baker.bake(&source, &plan, &config)?;
    let file = baker.read(&baked, fingerprint)?;
    let time = start.elapsed().as_secs_f32();

    if let Some(folder) = job.output.parent() {
        fs::create_dir_all(folder).with_context(|| format!("creating {}", folder.display()))?;
    }
    file.save(&job.output)?;
    let meshlets = baked.lods.iter();
    let meshlets: usize = meshlets.map(|l| l.meshlets.hierarchy.meshlets.len()).sum();
    println!(
        "  {}: {} parts, {meshlets} meshlets, {} voxel fields, {:.1} MB, baked in {time:.2} s",
        job.output.display(),
        baked.layout.parts.len(),
        baked.voxels.iter().flatten().count(),
        fs::metadata(&job.output)?.len() as f32 / 1e6,
    );
    Ok(())
}

/// Only a readable, valid model file with a matching fingerprint counts as current.
fn is_current(output: &Path, fingerprint: [u8; 16]) -> bool {
    let file = fs::read(output)
        .context("it can't be read")
        .and_then(|bytes| ModelFile::from_bytes(&bytes));
    match file {
        Ok(file) => file.fingerprint() == fingerprint,
        Err(error) => {
            eprintln!("  warning: ignoring {}: {error:#}", output.display());
            false
        }
    }
}

fn open(ray_tracing: bool) -> Result<ModelBaker> {
    let options = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    let adapter = wgpu::Instance::new(options).request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    });
    let adapter = pollster::block_on(adapter).context("no suitable GPU")?;
    let options = GpuBaker::device_options(&adapter, ray_tracing);
    let (device, queue) = pollster::block_on(adapter.request_device(&options))?;
    let baker = ModelBaker::new(&device, &queue)?;
    let rays = if baker.uses_ray_tracing() {
        "on"
    } else {
        "off"
    };
    println!("  GPU: {}, ray tracing {rays}", adapter.get_info().name);
    Ok(baker)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Temporary folder containing the requested empty files. Dropping it removes the folder.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str, files: &[&str]) -> Self {
            let id = std::process::id();
            let path = std::env::temp_dir().join(format!("voxlets-cli-{name}-{id}"));
            fs::create_dir_all(&path).unwrap();
            for file in files {
                fs::write(path.join(file), "").unwrap();
            }
            Self(path)
        }

        fn at(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn folders_and_outputs_become_jobs() {
        let files = ["b.glb", "a.GLTF", "a.bin", "bake.yaml", "old.voxmodel"];
        let dir = Folder::new("jobs", &files);
        let job = |model: &str, output: PathBuf| Job {
            model: dir.at(model),
            output,
        };
        let all = jobs(slice(&dir.0), None).unwrap();
        let expected = [
            job("a.GLTF", dir.at("a.voxmodel")),
            job("b.glb", dir.at("b.voxmodel")),
        ];
        assert_eq!(all, expected);

        let out = Path::new("out");
        let all = jobs(slice(&dir.0), Some(out)).unwrap();
        assert_eq!(all[1], job("b.glb", out.join("b.voxmodel")));
        let one = Path::new("tree.voxmodel");
        let all = jobs(&[dir.at("b.glb")], Some(one)).unwrap();
        assert_eq!(all, [job("b.glb", one.into())]);
    }

    fn slice(path: &PathBuf) -> &[PathBuf] {
        std::slice::from_ref(path)
    }

    #[test]
    fn unclear_requests_are_errors() {
        let dir = Folder::new("unclear", &["a.glb", "a.gltf", "b.glb", "notes.txt"]);
        let empty = Folder::new("empty", &["notes.txt"]);
        let [a, b] = ["a.glb", "b.glb"].map(|name| dir.at(name));
        let one = Some(Path::new("all.voxmodel"));
        let error = |inputs: &[PathBuf], output| jobs(inputs, output).unwrap_err().to_string();
        assert!(error(slice(&dir.0), None).contains("would both become"));
        assert!(error(&[a.clone(), a.clone()], None).contains("would both become"));
        assert!(error(&[a, b], one).contains("choose a folder"));
        assert!(error(&[dir.at("notes.txt")], None).contains("isn't a .glb"));
        assert!(error(&[dir.at("missing.glb")], None).contains("doesn't exist"));
        assert!(error(slice(&empty.0), None).contains("has no"));
    }
}

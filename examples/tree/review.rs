//! Untimed, repeatable viewer replay for measuring coverage and stability.
use super::*;
use bevy::{
    core_pipeline::{Core3d, Core3dSystems, prepass::ViewPrepassTextures},
    pbr::{ShadowView, ViewLightEntities},
    render::{
        renderer::{RenderContext, ViewQuery},
        view::ViewTarget,
    },
};
use std::{fs, io::Write};
use wgpu::{self as gpu, BufferUsages as U};

const N: usize = 16 * 16;
const BYTES: u64 = (N + 128 * 128) as u64 * 8;
#[derive(Resource, Clone)]
struct Probe {
    pipe: gpu::ComputePipeline,
    data: gpu::Buffer,
    read: gpu::Buffer,
}
impl Probe {
    fn install(app: &mut App, d: &gpu::Device, tile: u32) -> Self {
        let shader = include_str!("review.wgsl").replace("CAMERA_TILE", &tile.to_string());
        let module = d.create_shader_module(gpu::ShaderModuleDescriptor {
            label: Some("viewer probe"),
            source: gpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipe = d.create_compute_pipeline(&gpu::ComputePipelineDescriptor {
            label: Some("patch measurements"),
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: default(),
            cache: None,
        });
        let buffer = |usage| {
            d.create_buffer(&gpu::BufferDescriptor {
                label: Some("patch data"),
                size: BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        let p = Self {
            pipe,
            data: buffer(U::STORAGE | U::COPY_SRC),
            read: buffer(U::MAP_READ | U::COPY_DST),
        };
        app.sub_app_mut(RenderApp)
            .insert_resource(p.clone())
            .add_systems(Core3d, record.after(Core3dSystems::PostProcess));
        p
    }
    fn sample(&self, d: &gpu::Device) -> Result<Sample> {
        let bytes = measure::read(d, &self.read)?;
        let values: &[[f32; 2]] = bytemuck::cast_slice(&bytes);
        ensure!(values[0..N].iter().any(|x| x[0] > 0.), "no camera hits");
        let mut s = Sample::default();
        for (i, p) in values.iter().take(N).enumerate() {
            s.hits.push(p[0]);
            s.luma.push(p[1]);
            ensure!(p[1].is_finite(), "invalid lighting in patch {i}");
        }
        for sun in &values[N..] {
            for (a, v) in s.light.iter_mut().zip(sun) {
                a.push(*v);
            }
        }
        Ok(s)
    }
}

fn record(
    camera: ViewQuery<(&ViewTarget, &ViewPrepassTextures, &ViewLightEntities)>,
    shadows: Query<&ShadowView>,
    p: Res<Probe>,
    d: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let (target, pre, lights) = camera.into_inner();
    let mut views = lights
        .lights
        .iter()
        .filter_map(|e| shadows.get(*e).ok())
        .filter_map(|v| v.depth_attachment.depth_stencil_views.depth_only_view());
    let (Some(a), Some(b)) = (views.next(), views.next()) else {
        return;
    };
    let textures: [&gpu::TextureView; 4] = [
        pre.depth_only_view().unwrap(),
        target.main_texture_view(),
        a,
        b,
    ];
    let mut entries: Vec<_> = textures
        .into_iter()
        .enumerate()
        .map(|(binding, tex)| gpu::BindGroupEntry {
            binding: binding as u32,
            resource: gpu::BindingResource::TextureView(tex),
        })
        .collect();
    entries.push(gpu::BindGroupEntry {
        binding: 4,
        resource: p.data.as_entire_binding(),
    });
    let group = d
        .wgpu_device()
        .create_bind_group(&gpu::BindGroupDescriptor {
            label: None,
            layout: &p.pipe.get_bind_group_layout(0),
            entries: &entries,
        });
    let encoder = ctx.command_encoder();
    {
        let mut pass = encoder.begin_compute_pass(&default());
        pass.set_pipeline(&p.pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(16, 16, 1);
    }
    encoder.copy_buffer_to_buffer(&p.data, 0, &p.read, 0, BYTES);
}

#[derive(Default)]
struct Sample {
    hits: Vec<f32>,
    luma: Vec<f32>,
    light: [Vec<f32>; 2],
}
fn mean(values: impl Iterator<Item = f32>) -> f32 {
    let (s, n) = values.fold((0., 0), |(s, n), x| (s + x, n + 1));
    s / (n.max(1) as f32)
}
fn average(frames: &[Sample], channel: fn(&Sample) -> &[f32]) -> Vec<f32> {
    (0..N)
        .map(|i| mean(frames.iter().map(|s| channel(s)[i])))
        .collect()
}
fn distance(a: &[f32], b: &[f32], mask: &[f32]) -> f32 {
    mean(
        (0..mask.len())
            .filter(|&i| mask[i] > 0.)
            .map(|i| (a[i] - b[i]).abs()),
    )
}
struct Static {
    reference: Sample,
    flicker: f32,
    share: f32,
    level: Option<usize>,
}

struct Run<'a> {
    device: &'a gpu::Device,
    probe: Probe,
    folder: &'a Path,
    timer: measure::Timer,
}
impl Run<'_> {
    fn step(&self, app: &mut App) -> Result<Sample> {
        app.update();
        let stats = app.sub_app(RenderApp).world().resource::<VoxletStats>();
        ensure!(stats.missing_instances == 0, "nonresident draw");
        self.probe.sample(self.device)
    }
    fn sample_still(&self, app: &mut App, mode: VoxletHandoffMode, n: u32) -> Result<Static> {
        let start = app.world().resource::<Rig>().start;
        reset(app, Pose { mode, ..start });
        // Start each endpoint on the same phase of Bevy's 8-frame jitter.
        for _ in 0..8 {
            app.update();
        }
        let frames = (0..n).map(|_| self.step(app)).collect::<Result<Vec<_>>>()?;
        let hits = average(&frames, |s| &s.hits);
        let luma = average(&frames, |s| &s.luma);
        let flicker = mean(
            frames
                .windows(2)
                .map(|p| distance(&p[0].luma, &p[1].luma, &hits)),
        );
        let light = frames[0].light.clone();
        ensure!(
            frames.iter().all(|s| s.light == light),
            "static shadow changed"
        );
        let reference = Sample { hits, luma, light };
        let rig = app.world().resource::<Rig>();
        let share = app
            .world()
            .get::<VoxletHandoff>(rig.field)
            .unwrap()
            .voxel_share();
        let level = app
            .sub_app(RenderApp)
            .world()
            .resource::<VoxletStats>()
            .camera_level;
        Ok(Static {
            reference,
            flicker,
            share,
            level,
        })
    }
    fn still(&self, app: &mut App, mode: VoxletHandoffMode, n: u32) -> Result<Static> {
        let result = self.sample_still(app, mode, n)?;
        let name = format!("{mode:?}").to_lowercase();
        self.timer
            .capture(app, self.device, &self.folder.join(format!("{name}.png")))?;
        // One additional frame in capture, then align to the next jitter cycle.
        for _ in 0..7 {
            app.update();
        }
        Ok(result)
    }
}

fn reset(app: &mut App, p: Pose) {
    let camera = {
        let mut rig = app.world_mut().resource_mut::<Rig>();
        rig.current = p;
        rig.phase = 0.;
        rig.camera
    };
    app.world_mut()
        .entity_mut(camera)
        .insert(TemporalAntiAliasing::default());
}

pub fn run(app: &mut App, opts: &Options, folder: &Path, d: &gpu::Device) -> Result<()> {
    fs::create_dir_all(folder)?;
    let start = app.world().resource::<Rig>().start;
    let tile = (start.pixels * if opts.motion { 1.45 } else { 1.1 } / 16.).ceil() as u32;
    ensure!(
        (1..=48).contains(&tile),
        "inspection area must fit the viewport. Reduce --pixels, --voxel-switch or --switch"
    );
    let run = Run {
        device: d,
        probe: Probe::install(app, d, tile),
        folder,
        timer: measure::Timer::install(app, d, false)?,
    };
    // Preload mesh materials and the two TAA pipelines, then reset. A
    // cold first history can darken the reference without changing depth.
    reset(
        app,
        Pose {
            mode: VoxletHandoffMode::Mesh,
            ..start
        },
    );
    for _ in 0..16 {
        app.update();
    }
    #[cfg(feature = "cut-study")]
    if let Some(path) = &opts.match_cuts {
        return matched::quality(app, &run, opts.frames, path);
    }
    let n = opts.frames;
    let geometry = run.still(app, VoxletHandoffMode::Mesh, n)?;
    let auto = run.still(app, VoxletHandoffMode::Auto, n)?;
    let volume = run.still(app, VoxletHandoffMode::Voxels, n)?;
    let mesh = &geometry.reference;
    // Diverging references can look like LOD error. Fail the run rather
    // than report measurements contaminated by startup or stale history.
    let repeat = run.still(app, VoxletHandoffMode::Mesh, n)?;
    let repeat_y = distance(&mesh.luma, &repeat.reference.luma, &mesh.hits);
    let repeat_gaps = distance(&mesh.hits, &repeat.reference.hits, &mesh.hits);
    ensure!(
        repeat_y < 0.0001 && repeat_gaps < 0.0001,
        "reference repeat drifted (luminance {repeat_y}, coverage {repeat_gaps})"
    );
    let sun = usize::from(mesh.light[1].iter().sum::<f32>() > mesh.light[0].iter().sum::<f32>());
    let lit = &mesh.light[sun];
    ensure!(lit.iter().any(|&x| x > 0.), "no shadow samples");
    let mut csv = String::from(
        "mode,frames,patch_px,share,camera_level,sky_bias_pp,sky_mae_pp,worst_pp,sun_mae_pp,luma_mae,flicker,mixture_mae_pp\n",
    );
    let mut patches = fs::File::create(folder.join("patches.csv"))?;
    writeln!(patches, "mode,x,y,coverage,luma")?;
    for (name, case) in [("mesh", &geometry), ("auto", &auto), ("voxels", &volume)] {
        let s = &case.reference;
        let bias = mean(
            (0..N)
                .filter(|&i| mesh.hits[i] > 0.)
                .map(|i| mesh.hits[i] - s.hits[i]),
        );
        let mae = distance(&mesh.hits, &s.hits, &mesh.hits);
        let worst = (0..N)
            .map(|i| (mesh.hits[i] - s.hits[i]).abs())
            .fold(0., f32::max);
        let light = distance(lit, &s.light[sun], lit);
        let luma = distance(&mesh.luma, &s.luma, &mesh.hits);
        let expected: Vec<_> = (0..N)
            .map(|i| mesh.hits[i] * (1. - case.share) + volume.reference.hits[i] * case.share)
            .collect();
        let mix = distance(&expected, &s.hits, &mesh.hits);
        let level = case.level.map(|i| i.to_string()).unwrap_or_default();
        csv += &format!(
            "{name},{n},{tile},{:.4},{level},{:.4},{:.4},{:.4},{:.4},{luma:.6},{:.6},{:.4}\n",
            case.share,
            bias * 100.,
            mae * 100.,
            worst * 100.,
            light * 100.,
            case.flicker,
            mix * 100.
        );
        for i in 0..N {
            writeln!(
                patches,
                "{name},{},{},{},{}",
                i % 16,
                i / 16,
                s.hits[i],
                s.luma[i]
            )?;
        }
    }
    print!("{csv}");
    fs::write(folder.join("summary.csv"), csv)?;
    if opts.motion {
        run.motion(app, &mesh.hits)?;
    }
    Ok(())
}

// Move away from the crown, cross the fade, then return to its midpoint.
// Freeze for 40 frames. Compare the moving view against geometry at the
// same poses. Use stationary samples to measure the post-stop residual.
impl Run<'_> {
    fn trajectory(&self, app: &mut App, mode: VoxletHandoffMode, fade: f32) -> Result<Vec<Sample>> {
        let start = app.world().resource::<Rig>().start;
        let initial = Pose {
            mode,
            fade,
            wind: true,
            pixels: start.pixels * 1.35,
            ..start
        };
        reset(app, initial);
        for _ in 0..8 {
            app.update();
        }
        let name = match (mode, fade) {
            (VoxletHandoffMode::Mesh, _) => "reference",
            (_, 0.) => "hard",
            _ => "fade",
        };
        let sequence = self.folder.join(name);
        fs::create_dir_all(&sequence)?;
        let mut frames = Vec::new();
        for i in 0..64 {
            let t = (i as f32 / 12.).min(2.);
            let zoom = if t <= 1. {
                1.35 - 0.7 * t
            } else {
                0.65 + 0.35 * (t - 1.)
            };
            {
                let mut rig = app.world_mut().resource_mut::<Rig>();
                rig.current.pixels = start.pixels * zoom;
                rig.current.angle = start.angle + 3. * t;
                rig.phase = 0.5 * t;
            }
            if i <= 24 {
                // A capture advances exactly one frame. Read its probe result
                // instead of calling step and inadvertently moving time twice.
                self.timer
                    .capture(app, self.device, &sequence.join(format!("{i:02}.png")))?;
                frames.push(self.probe.sample(self.device)?);
            } else {
                frames.push(self.step(app)?);
            }
        }
        Ok(frames)
    }
    fn motion(&self, app: &mut App, mask: &[f32]) -> Result<()> {
        let start = app.world().resource::<Rig>().start;
        let reference = self.trajectory(app, VoxletHandoffMode::Mesh, 0.)?;
        let mut report = fs::File::create(self.folder.join("motion.csv"))?;
        writeln!(
            report,
            "handoff,frame,luma_mae,jump,excess_jump,stop_residual,background_residual"
        )?;
        for (name, fade) in [("hard", 0.), ("fade", start.fade)] {
            let frames = self.trajectory(app, VoxletHandoffMode::Auto, fade)?;
            let settled = average(&frames[56..], |s| &s.luma);
            let mut active = vec![0.; N];
            let mut trail = vec![0.; N];
            for i in 0..N {
                // Keep the same region across comparisons. Restrict the
                // trail test to patches that have become entirely empty.
                active[i] = f32::from(reference.iter().any(|s| s.hits[i] > 0.));
                trail[i] =
                    f32::from(active[i] != 0. && frames[24..].iter().all(|s| s.hits[i] == 0.));
            }
            ensure!(
                trail.iter().any(|&v| v > 0.),
                "trajectory did not uncover any patches"
            );
            for (i, (s, r)) in frames.iter().zip(&reference).enumerate() {
                let error = distance(&s.luma, &r.luma, &active);
                let jump = distance(&s.luma, &frames[i.saturating_sub(1)].luma, &active);
                let old = i.saturating_sub(1);
                let excess = mean((0..N).filter(|&j| active[j] > 0.).map(|j| {
                    ((s.luma[j] - frames[old].luma[j]) - (r.luma[j] - reference[old].luma[j])).abs()
                }));
                write!(report, "{name},{i},{error:.7},{jump:.7},{excess:.7},")?;
                if i >= 24 {
                    let residual = distance(&s.luma, &settled, &active);
                    let bg = distance(&s.luma, &settled, &trail);
                    writeln!(report, "{residual:.7},{bg:.7}")?;
                } else {
                    writeln!(report, ",")?;
                }
            }
        }
        // Vary only the cell limit. Keeping the camera fixed eliminates
        // magnification and parallax as explanations for a discontinuity.
        let rig = app.world().resource::<Rig>();
        if rig.edges.len() < 2 {
            return Ok(());
        }
        let boundary = rig.edges[1] * start.pixels / rig.diameter;
        let mut report = fs::File::create(self.folder.join("levels.csv"))?;
        writeln!(
            report,
            "selection,frame,level,blended_views,coverage_jump_pp,luma_jump"
        )?;
        for blend in [false, true] {
            reset(
                app,
                Pose {
                    mode: VoxletHandoffMode::Voxels,
                    blend,
                    cell: 0.72 * boundary,
                    ..start
                },
            );
            for _ in 0..8 {
                app.update();
            }
            let mut prev = self.step(app)?;
            for i in 1..=48 {
                let u = 1. - (i as f32 / 24. - 1.).abs();
                app.world_mut().resource_mut::<Rig>().current.cell = boundary * (0.72 + 0.56 * u);
                let frame = self.step(app)?;
                let stats = app.sub_app(RenderApp).world().resource::<VoxletStats>();
                let jump = distance(&prev.hits, &frame.hits, mask) * 100.;
                let luma = distance(&prev.luma, &frame.luma, mask);
                writeln!(
                    report,
                    "{},{i},{},{},{jump:.6},{luma:.7}",
                    if blend { "dither" } else { "hard" },
                    stats.camera_level.unwrap(),
                    stats.blended_views
                )?;
                prev = frame;
            }
            for _ in 0..7 {
                app.update();
            }
        }
        Ok(())
    }
}

#[cfg(feature = "cut-study")]
mod matched;

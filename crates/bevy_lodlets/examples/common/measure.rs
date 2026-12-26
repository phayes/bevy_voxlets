//! Timestamp boundaries are ordered by the shared storage and view textures.
//! The optional full-size readback runs on an extra, untimed frame.
use anyhow::{Result, ensure};
use bevy::{
    core_pipeline::{Core3d, Core3dSystems as S},
    pbr::{EARLY_SHADOW_PASS, per_view_shadow_pass},
    render::{
        renderer::{RenderContext, ViewQuery},
        view::ViewTarget,
    },
};
use bevy::{
    prelude::*,
    render::{RenderApp, renderer::RenderDevice},
};
use bevy_lodlets::StepTimes;
use std::path::Path;
use wgpu::{self as w, BufferUsages as U};

const KERNEL: &str = r#"
@group(0) @binding(0) var hdr:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> pixels:array<u32>;
@compute @workgroup_size(1)
fn boundary(){pixels[0]=pixels[0]+bitcast<u32>(textureLoad(hdr,vec2i(0),0).x);}
@compute @workgroup_size(8,8)
fn snapshot(@builtin(global_invocation_id) id:vec3u){
    let size=textureDimensions(hdr);
    if any(id.xy>=size){return;}
    let rgb=max(textureLoad(hdr,vec2i(id.xy),0).rgb,vec3f(0.));
    let srgb=select(1.055*pow(rgb,vec3f(1./2.4))-0.055,12.92*rgb,rgb<=vec3f(0.0031308));
    pixels[id.x+id.y*size.x]=pack4x8unorm(vec4f(srgb,1.));
}
"#;
#[derive(Resource, Clone)]
pub struct Timer {
    query: Option<w::QuerySet>,
    resolve: w::Buffer,
    read: w::Buffer,
    mark: w::ComputePipeline,
    shared: w::Buffer,
    capture: Option<(w::ComputePipeline, w::Buffer, w::Buffer)>,
    /// Times single steps, where the device can.
    steps: Option<Steps>,
}
#[derive(Clone)]
struct Steps {
    times: StepTimes,
    resolve: w::Buffer,
    read: w::Buffer,
}
const MOST_STEPS: u32 = 64;
impl Steps {
    fn new(d: &w::Device) -> Option<Self> {
        let needed = w::Features::TIMESTAMP_QUERY | w::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if !d.features().contains(needed) {
            return None;
        }
        let bytes = 8 * u64::from(MOST_STEPS);
        Some(Self {
            times: StepTimes {
                queries: d.create_query_set(&w::QuerySetDescriptor {
                    label: Some("steps"),
                    ty: w::QueryType::Timestamp,
                    count: MOST_STEPS,
                }),
                steps: default(),
            },
            resolve: buffer(d, bytes, U::QUERY_RESOLVE | U::COPY_SRC),
            read: buffer(d, bytes, U::COPY_DST | U::MAP_READ),
        })
    }
}
fn buffer(d: &w::Device, size: u64, usage: U) -> w::Buffer {
    d.create_buffer(&w::BufferDescriptor {
        label: Some("grove"),
        size,
        usage,
        mapped_at_creation: false,
    })
}
fn pipeline(d: &w::Device, name: &str) -> w::ComputePipeline {
    let module = d.create_shader_module(w::ShaderModuleDescriptor {
        label: Some(name),
        source: w::ShaderSource::Wgsl(KERNEL.into()),
    });
    d.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: &module,
        entry_point: Some(name),
        compilation_options: default(),
        cache: None,
    })
}
pub(crate) fn read(d: &w::Device, b: &w::Buffer) -> Result<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::channel();
    b.slice(..).map_async(w::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    d.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    let bytes = b.slice(..).get_mapped_range()?.to_vec();
    b.unmap();
    Ok(bytes)
}
impl Timer {
    pub fn install(app: &mut App, d: &w::Device, timed: bool) -> Result<Self> {
        let adapter = app
            .world()
            .resource::<bevy::render::renderer::RenderAdapter>();
        let info = adapter.get_info();
        println!(
            "GPU {} | {:?} | {} {}",
            info.name, info.backend, info.driver, info.driver_info
        );
        ensure!(
            !timed || d.features().contains(w::Features::TIMESTAMP_QUERY),
            "timing requires TIMESTAMP_QUERY"
        );
        let query = timed.then(|| {
            d.create_query_set(&w::QuerySetDescriptor {
                label: Some("frame"),
                ty: w::QueryType::Timestamp,
                count: 4,
            })
        });
        let timer = Self {
            query,
            resolve: buffer(d, 32, U::QUERY_RESOLVE | U::COPY_SRC),
            read: buffer(d, 32, U::COPY_DST | U::MAP_READ),
            mark: pipeline(d, "boundary"),
            shared: buffer(d, 4, U::STORAGE),
            capture: None,
            steps: Steps::new(d).filter(|_| timed),
        };
        if let Some(steps) = &timer.steps {
            let render = app.sub_app_mut(RenderApp);
            render.insert_resource(steps.times.clone());
        }
        app.sub_app_mut(RenderApp)
            .insert_resource(timer.clone())
            .add_systems(
                Core3d,
                (
                    begin
                        .before(S::Prepass)
                        .before(per_view_shadow_pass::<EARLY_SHADOW_PASS>),
                    finish.after(S::PostProcess),
                ),
            );
        Ok(timer)
    }
    pub fn time(&self, d: &w::Device, period: f32) -> Result<f64> {
        let bytes = read(d, &self.read)?;
        let ts = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(u64::from_ne_bytes)
            .collect::<Vec<_>>();
        ensure!(ts[3] >= ts[0] && ts[0] > 0, "invalid timestamps {ts:?}");
        Ok((ts[3] - ts[0]) as f64 * period as f64 * 1e-6)
    }
    /// Call this before a frame if [`Self::steps`] wasn't called after the last one.
    pub fn forget_steps(&self) {
        if let Some(own) = &self.steps {
            own.times.steps.lock().unwrap().clear();
        }
    }
    /// How long each step of drawing the models took in the last frame, in milliseconds. Call this
    /// after every frame. Empty if the device can't tell.
    pub fn steps(&self, d: &w::Device, period: f32) -> Result<Vec<(&'static str, f64)>> {
        let Some(own) = &self.steps else {
            return Ok(vec![]);
        };
        let names = std::mem::take(&mut *own.times.steps.lock().unwrap());
        if names.is_empty() {
            return Ok(vec![]);
        }
        let bytes = read(d, &own.read)?;
        let stamps: Vec<u64> = bytemuck::pod_collect_to_vec(&bytes);
        // Several shadow maps can have a step of the same name. Add those up.
        let mut steps: Vec<(&'static str, f64)> = vec![];
        for (pair, &name) in stamps.windows(2).zip(&names[1..]) {
            // Every camera has a start of its own.
            if name == "start" {
                continue;
            }
            let time = pair[1].saturating_sub(pair[0]) as f64 * f64::from(period) * 1e-6;
            match steps.iter_mut().find(|(other, _)| *other == name) {
                Some((_, sum)) => *sum += time,
                None => steps.push((name, time)),
            }
        }
        Ok(steps)
    }
    /// Draws one more frame and saves it as a PNG image. Pass the size of the camera's picture.
    pub fn capture(&self, app: &mut App, d: &w::Device, size: UVec2, path: &Path) -> Result<()> {
        let bytes = 4 * u64::from(size.x) * u64::from(size.y);
        let output = buffer(d, bytes, U::STORAGE | U::COPY_SRC);
        let staging = buffer(d, bytes, U::COPY_DST | U::MAP_READ);
        let mut timer = self.clone();
        timer.capture = Some((pipeline(d, "snapshot"), output, staging.clone()));
        app.sub_app_mut(RenderApp).insert_resource(timer);
        app.update();
        let pixels = read(d, &staging)?;
        app.sub_app_mut(RenderApp).insert_resource(self.clone());
        let mut png = png::Encoder::new(
            std::io::BufWriter::new(std::fs::File::create(path)?),
            size.x,
            size.y,
        );
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        png.write_header()?.write_image_data(&pixels)?;
        Ok(())
    }
}
fn dispatch(
    d: &w::Device,
    e: &mut w::CommandEncoder,
    target: &ViewTarget,
    p: &w::ComputePipeline,
    b: &w::Buffer,
    stamp: Option<(&w::QuerySet, u32)>,
) {
    let group = d.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &p.get_bind_group_layout(0),
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: w::BindingResource::TextureView(target.main_texture_view()),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: b.as_entire_binding(),
            },
        ],
    });
    let mut pass = e.begin_compute_pass(&w::ComputePassDescriptor {
        label: None,
        timestamp_writes: stamp.map(|(query_set, n)| w::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(n),
            end_of_pass_write_index: Some(n + 1),
        }),
    });
    pass.set_pipeline(p);
    pass.set_bind_group(0, &group, &[]);
    if stamp.is_none() {
        let size = target.main_texture().size();
        pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
    } else {
        pass.dispatch_workgroups(1, 1, 1);
    }
}
fn begin(
    t: ViewQuery<&ViewTarget>,
    timer: Res<Timer>,
    d: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    if let Some(q) = &timer.query {
        dispatch(
            d.wgpu_device(),
            ctx.command_encoder(),
            t.into_inner(),
            &timer.mark,
            &timer.shared,
            Some((q, 0)),
        );
    }
}
fn finish(
    t: ViewQuery<&ViewTarget>,
    timer: Res<Timer>,
    d: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let e = ctx.command_encoder();
    let t = t.into_inner();
    if let Some(q) = &timer.query {
        dispatch(
            d.wgpu_device(),
            e,
            t,
            &timer.mark,
            &timer.shared,
            Some((q, 2)),
        );
        e.resolve_query_set(q, 0..4, &timer.resolve, 0);
        e.copy_buffer_to_buffer(&timer.resolve, 0, &timer.read, 0, 32);
    }
    if let Some(own) = &timer.steps {
        let count = own.times.steps.lock().unwrap().len() as u32;
        if count > 0 {
            e.resolve_query_set(&own.times.queries, 0..count, &own.resolve, 0);
            e.copy_buffer_to_buffer(&own.resolve, 0, &own.read, 0, own.read.size());
        }
    }
    if let Some((p, b, cpu)) = &timer.capture {
        dispatch(d.wgpu_device(), e, t, p, b, None);
        e.copy_buffer_to_buffer(b, 0, cpu, 0, b.size());
    }
}
pub fn report(what: &str, [a, b]: [Vec<f64>; 2]) -> Result<()> {
    ensure!(a.len() == b.len() && !a.is_empty());
    let delta: Vec<_> = b.iter().zip(&a).map(|(y, x)| y - x).collect();
    println!("{} paired frames, {what} median / p95 in ms", a.len());
    for (label, mut data) in [("empty", a), ("foliage", b), ("delta", delta)] {
        data.sort_by(f64::total_cmp);
        let p = |q: usize| data[(data.len() * q).div_ceil(100) - 1];
        println!("{label} {:.3} / {:.3}", p(50), p(95));
    }
    Ok(())
}
/// Prints the median of each step. Pass what [`Timer::steps`] returned for several frames.
pub fn report_steps(frames: &[Vec<(&'static str, f64)>]) {
    let Some(first) = frames.first() else { return };
    for &(name, _) in first {
        let own = frames.iter().flatten().filter(|(other, _)| *other == name);
        let mut times: Vec<_> = own.map(|&(_, time)| time).collect();
        times.sort_by(f64::total_cmp);
        println!("    {name}: {:.3}", times[times.len() / 2]);
    }
}

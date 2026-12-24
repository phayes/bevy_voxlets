//! Timestamp boundaries are ordered by the shared storage and view textures.
//! The optional full-size readback runs on an extra, untimed frame.
use super::{HEIGHT, WIDTH};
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
use std::path::Path;
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, Ordering},
};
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
    live: Option<Live>,
    resolve: w::Buffer,
    read: w::Buffer,
    mark: w::ComputePipeline,
    shared: w::Buffer,
    capture: Option<(w::ComputePipeline, w::Buffer, w::Buffer)>,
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
/// Latest nonblocking whole-view measurement. Skip busy readbacks instead of
/// stalling a live camera to get a timestamp every frame.
#[derive(Clone, Resource)]
pub struct Live {
    period: f32,
    pending: Arc<AtomicBool>,
    ms: Arc<AtomicU32>,
}
impl Live {
    pub fn milliseconds(&self) -> f32 {
        f32::from_bits(self.ms.load(Ordering::Relaxed))
    }
    pub fn install(app: &mut App, device: &w::Device, period: f32) -> Result<Timer> {
        let live = Live {
            period,
            pending: default(),
            ms: default(),
        };
        let mut t = Timer::install(app, device, true)?;
        t.live = Some(live.clone());
        app.sub_app_mut(RenderApp).insert_resource(t.clone());
        app.insert_resource(live);
        Ok(t)
    }
}
impl Timer {
    pub fn install(app: &mut App, d: &w::Device, timed: bool) -> Result<Self> {
        // An advertised API feature alone cannot establish whether a GPU
        // has dedicated traversal hardware. Keep the actual algorithm explicit.
        let adapter = app
            .world()
            .resource::<bevy::render::renderer::RenderAdapter>();
        let info = adapter.get_info();
        let queries = w::Features::EXPERIMENTAL_RAY_QUERY;
        let settings = app.world().resource::<bevy_lodlets::VoxletSettings>();
        println!(
            "GPU {} | {:?} | {} {} | ray query advertised={} enabled={} | camera {:?}, light {:?}, clip {} | pass overrides {:?}",
            info.name,
            info.backend,
            info.driver,
            info.driver_info,
            adapter.features().contains(queries),
            d.features().contains(queries),
            settings.traversal,
            settings.shadow_traversal,
            settings.opaque_depth_clipping,
            app.world()
                .get_resource::<bevy_lodlets::VoxletPassExperiment>()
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
            live: None,
            resolve: buffer(d, 32, U::QUERY_RESOLVE | U::COPY_SRC),
            read: buffer(d, 32, U::COPY_DST | U::MAP_READ),
            mark: pipeline(d, "boundary"),
            shared: buffer(d, 4, U::STORAGE),
            capture: None,
        };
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
    pub fn capture(&self, app: &mut App, d: &w::Device, path: &Path) -> Result<()> {
        let size = (WIDTH * HEIGHT * 4) as u64;
        let output = buffer(d, size, U::STORAGE | U::COPY_SRC);
        let staging = buffer(d, size, U::COPY_DST | U::MAP_READ);
        let mut timer = self.clone();
        timer.capture = Some((pipeline(d, "snapshot"), output, staging.clone()));
        app.sub_app_mut(RenderApp).insert_resource(timer);
        app.update();
        let pixels = read(d, &staging)?;
        app.sub_app_mut(RenderApp).insert_resource(self.clone());
        let mut png = png::Encoder::new(
            std::io::BufWriter::new(std::fs::File::create(path)?),
            WIDTH,
            HEIGHT,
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
        pass.dispatch_workgroups(WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1);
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
        if !timer
            .live
            .as_ref()
            .is_some_and(|live| live.pending.swap(true, Ordering::AcqRel))
        {
            e.resolve_query_set(q, 0..4, &timer.resolve, 0);
            e.copy_buffer_to_buffer(&timer.resolve, 0, &timer.read, 0, 32);
            if let Some(live) = timer.live.clone() {
                let b = timer.read.clone();
                e.map_buffer_on_submit(&timer.read, w::MapMode::Read, .., move |status| {
                    if status.is_ok() {
                        if let Ok(data) = b.slice(..).get_mapped_range() {
                            let first = u64::from_ne_bytes(data[..8].try_into().unwrap());
                            let last = u64::from_ne_bytes(data[24..].try_into().unwrap());
                            if first != 0 && last >= first {
                                let ms = (last - first) as f32 * live.period * 1e-6;
                                live.ms.store(ms.to_bits(), Ordering::Relaxed);
                            }
                        }
                        b.unmap();
                    }
                    live.pending.store(false, Ordering::Release);
                });
            }
        }
    }
    if let Some((p, b, cpu)) = &timer.capture {
        dispatch(d.wgpu_device(), e, t, p, b, None);
        e.copy_buffer_to_buffer(b, 0, cpu, 0, b.size());
    }
}
pub fn report([a, b]: [Vec<f64>; 2]) -> Result<()> {
    ensure!(a.len() == b.len() && !a.is_empty());
    let delta: Vec<_> = b.iter().zip(&a).map(|(y, x)| y - x).collect();
    println!("{} paired frames, GPU median / p95 in ms", a.len());
    for (label, mut data) in [("empty", a), ("foliage", b), ("delta", delta)] {
        data.sort_by(f64::total_cmp);
        let p = |q: usize| data[(data.len() * q).div_ceil(100) - 1];
        println!("{label} {:.3} / {:.3}", p(50), p(95));
    }
    Ok(())
}

/// Camera, first two light passes, and depth snapshot interval.
/// These intervals can overlap on a tile-based GPU.
pub fn pass_times(
    device: &w::Device,
    p: &bevy_lodlets::VoxletPassProbe,
    period: f32,
) -> Result<[f64; 4]> {
    Ok(pass_details(device, p, period)?.0)
}

/// Also include visibility, camera mask and two light mask intervals.
/// In split mode the first camera pair covers only the material resolve.
pub fn pass_details(
    device: &w::Device,
    p: &bevy_lodlets::VoxletPassProbe,
    period: f32,
) -> Result<([f64; 4], [f64; 4])> {
    let bytes = read(device, p.readback())?;
    let t = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_ne_bytes)
        .collect::<Vec<_>>();
    ensure!(
        t[0] > 0 && t[1] >= t[0],
        "no voxlet camera timestamps {t:?}"
    );
    let ms = |a: usize, b: usize| t[b].saturating_sub(t[a]) as f64 * period as f64 * 1e-6;
    Ok((
        [ms(0, 1), ms(6, 7), ms(8, 9), ms(3, 4)],
        [ms(12, 13), ms(14, 15), ms(16, 17), ms(18, 19)],
    ))
}

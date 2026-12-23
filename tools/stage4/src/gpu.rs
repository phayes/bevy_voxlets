//! Single-view research plugin. All passes use Bevy's device and Core3d schedule.
use crate::data::Stand;
use anyhow::{Result, ensure};
use bevy::{
    core_pipeline::{
        Core3d, Core3dSystems as S,
        core_3d::CORE_3D_DEPTH_FORMAT,
        deferred::{
            DEFERRED_LIGHTING_PASS_ID_FORMAT, DEFERRED_PREPASS_FORMAT,
            copy_lighting_id::copy_deferred_lighting_id,
        },
        prepass::{
            MOTION_VECTOR_PREPASS_FORMAT, NORMAL_PREPASS_FORMAT, PreviousViewUniformOffset,
            PreviousViewUniforms, ViewPrepassTextures,
        },
    },
    pbr::{
        EARLY_SHADOW_PASS, LATE_SHADOW_PASS, ShadowView, ViewLightEntities, per_view_shadow_pass,
    },
    prelude::{App, IntoScheduleConfigs, Plugin, Query, Res, Resource, default},
    render::{
        RenderApp,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ViewDepthStencilTexture, ViewTarget, ViewUniformOffset, ViewUniforms},
    },
};
use bytemuck::{Pod, Zeroable};
use std::{
    sync::{Arc, Mutex, mpsc},
    time::Instant,
};
use wgpu::{BindingResource as B, BufferUsages as U, TextureFormat as F, util::DeviceExt, *};

pub struct LabPlugin;
impl Plugin for LabPlugin {
    fn build(&self, app: &mut App) {
        app.sub_app_mut(RenderApp).add_systems(
            Core3d,
            (
                start
                    .before(S::Prepass)
                    .before(per_view_shadow_pass::<EARLY_SHADOW_PASS>),
                deferred
                    .after(S::Prepass)
                    .after(per_view_shadow_pass::<LATE_SHADOW_PASS>)
                    .before(copy_deferred_lighting_id),
                light_start
                    .after(copy_deferred_lighting_id)
                    .before(S::MainPass),
                integrate.after(S::MainPass).before(S::EarlyPostProcess),
                capture.after(S::EarlyPostProcess).before(S::PostProcess),
                finish.after(S::PostProcess),
            ),
        );
    }
}

#[derive(Clone, Copy, Pod, Zeroable, Default)]
#[repr(C)]
pub struct Config {
    pub size: [u32; 4],
    pub lower: [f32; 4],
    pub seeds: [u32; 4],
    pub sun: [f32; 4],
    pub motion: [f32; 4],
    pub material: [u32; 4],
}

#[derive(Default, Clone, Resource)]
pub struct Shared(pub Arc<Mutex<Control>>);
#[derive(Default)]
pub struct Control {
    pub cfg: Config,
    pub read: bool,
    pub time: bool,
}
const HDR: F = F::Rgba16Float;
const STAMPS: u32 = 18;

struct Draw {
    vertices: Buffer,
    indices: Buffer,
    instances: Buffer,
    num: u32,
    copies: u32,
}
#[derive(Resource)]
pub struct Gpu {
    near: RenderPipeline,
    opaque: RenderPipeline,
    cast_mesh: RenderPipeline,
    cast_volume: RenderPipeline,
    composite: RenderPipeline,
    probe: ComputePipeline,
    marker: ComputePipeline,
    cfg: Buffer,
    fields: [Buffer; 2],
    textures: [TextureView; 2],
    draws: Vec<Draw>,
    aux: TextureView,
    read: Buffer,
    cpu: Buffer,
    queries: Option<QuerySet>,
    resolve: Buffer,
    counters: Buffer,
    side: u32,
    light: u32,
    pub bytes: [u64; 3],
    pub upload_ms: [f64; 3],
}
fn buffer(d: &Device, label: &str, usage: U, size: u64) -> Buffer {
    d.create_buffer(&BufferDescriptor {
        label: Some(label),
        usage,
        size,
        mapped_at_creation: false,
    })
}
fn pass(
    d: &Device,
    module: &ShaderModule,
    name: &str,
    mesh: bool,
    formats: &[F],
) -> RenderPipeline {
    let layout = [
        Some(VertexBufferLayout {
            array_stride: 48,
            step_mode: VertexStepMode::Vertex,
            attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x2,2=>Float32x3,3=>Float32x4],
        }),
        Some(VertexBufferLayout {
            array_stride: 64,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![4=>Float32x4,5=>Float32x4,6=>Float32x4,7=>Float32x4],
        }),
    ];
    let targets: Vec<_> = formats
        .iter()
        .enumerate()
        .map(|(i, &format)| {
            Some(ColorTargetState {
                format,
                blend: (name == "composite" && i == 0)
                    .then_some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: ColorWrites::ALL,
            })
        })
        .collect();
    d.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(name),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: Some(if mesh { "mesh" } else { "triangle" }),
            buffers: if mesh { &layout } else { &[] },
            compilation_options: default(),
        },
        fragment: Some(FragmentState {
            module,
            entry_point: Some(name),
            targets: &targets,
            compilation_options: default(),
        }),
        primitive: default(),
        depth_stencil: (name != "composite").then_some(DepthStencilState {
            format: if formats.is_empty() {
                F::Depth32Float
            } else {
                CORE_3D_DEPTH_FORMAT
            },
            depth_write_enabled: Some(true),
            depth_compare: Some(CompareFunction::GreaterEqual),
            stencil: default(),
            bias: default(),
        }),
        multisample: default(),
        multiview_mask: None,
        cache: None,
    })
}
fn texture(d: &Device, format: F, w: u32, h: u32, usage: TextureUsages) -> Texture {
    d.create_texture(&TextureDescriptor {
        label: Some("voxlets"),
        size: Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: usage | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}
impl Gpu {
    pub fn new(
        d: &Device,
        q: &Queue,
        s: &Stand,
        side: u32,
        light: u32,
        measure: bool,
    ) -> Result<Self> {
        let module = d.create_shader_module(ShaderModuleDescriptor {
            label: Some("voxlets"),
            source: ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let probe_module = d.create_shader_module(ShaderModuleDescriptor {
            label: Some("diagnostics"),
            source: ShaderSource::Wgsl(include_str!("read.wgsl").into()),
        });
        let probe = d.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("read"),
            layout: None,
            module: &probe_module,
            entry_point: Some("read_frame"),
            compilation_options: default(),
            cache: None,
        });
        let marker = d.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("marker"),
            layout: None,
            module: &probe_module,
            entry_point: Some("marker"),
            compilation_options: default(),
            cache: None,
        });
        let formats = [
            DEFERRED_PREPASS_FORMAT,
            DEFERRED_LIGHTING_PASS_ID_FORMAT,
            NORMAL_PREPASS_FORMAT,
            MOTION_VECTOR_PREPASS_FORMAT,
            HDR,
        ];
        let near = pass(d, &module, "near", true, &formats);
        let opaque = pass(d, &module, "opaque", false, &formats);
        let cast_mesh = pass(d, &module, "cast_mesh", true, &[]);
        let cast_volume = pass(d, &module, "cast_volume", false, &[]);
        let composite = pass(d, &module, "composite", false, &[HDR, HDR]);
        let cfg = buffer(
            d,
            "parameters",
            U::UNIFORM | U::COPY_DST,
            size_of::<Config>() as u64,
        );
        let alloc = |contents: &[u8], usage| {
            d.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("foliage"),
                contents,
                usage,
            })
        };
        let mut bytes = [0; 3];
        let mut upload_ms = [0.; 3];
        d.poll(PollType::wait_indefinitely())?;
        let begin = Instant::now();
        let mut draws = vec![];
        for m in &s.draws {
            let vertices = alloc(bytemuck::cast_slice(&m.vertices), U::VERTEX);
            let indices = alloc(bytemuck::cast_slice(&m.indices), U::INDEX);
            let instances = alloc(bytemuck::cast_slice(&m.instances), U::VERTEX);
            bytes[0] += vertices.size() + indices.size() + instances.size();
            draws.push(Draw {
                vertices,
                indices,
                instances,
                num: m.indices.len() as u32,
                copies: m.instances.len() as u32,
            });
        }
        let textures =
            [(&s.color, F::Rgba8UnormSrgb), (&s.normal, F::Rgba8Unorm)].map(|(img, format)| {
                let tex = texture(
                    d,
                    format,
                    img.width(),
                    img.height(),
                    TextureUsages::COPY_DST,
                );
                q.write_texture(
                    tex.as_image_copy(),
                    img.as_raw(),
                    TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(img.width() * 4),
                        rows_per_image: None,
                    },
                    tex.size(),
                );
                bytes[0] += img.len() as u64;
                tex.create_view(&default())
            });
        q.submit([]);
        d.poll(PollType::wait_indefinitely())?;
        upload_ms[0] = begin.elapsed().as_secs_f64() * 1000.;
        let mut upload = |idx: usize, data: &[u32]| -> Result<Buffer> {
            let len = size_of_val(data) as u64;
            ensure!(
                len <= d.limits().max_storage_buffer_binding_size,
                "field exceeds device storage limit"
            );
            let t = Instant::now();
            let buf = buffer(d, "bricks", U::STORAGE | U::COPY_DST, len);
            q.write_buffer(&buf, 0, bytemuck::cast_slice(data));
            q.submit([]);
            d.poll(PollType::wait_indefinitely())?;
            upload_ms[idx] = t.elapsed().as_secs_f64() * 1000.;
            bytes[idx] = buf.size();
            Ok(buf)
        };
        let fields = [upload(1, &s.probabilistic)?, upload(2, &s.frozen)?];
        let aux =
            texture(d, HDR, side, side, TextureUsages::RENDER_ATTACHMENT).create_view(&default());
        let size = if measure {
            16 * (3 * u64::from(side).pow(2) + u64::from(light).pow(2))
        } else {
            16
        };
        let read = buffer(d, "frame", U::STORAGE | U::COPY_SRC, size);
        let cpu = buffer(d, "capture", U::COPY_DST | U::MAP_READ, size);
        let queries = (measure && d.features().contains(Features::TIMESTAMP_QUERY)).then(|| {
            d.create_query_set(&QuerySetDescriptor {
                label: Some("pass boundaries"),
                ty: QueryType::Timestamp,
                count: STAMPS,
            })
        });
        let resolve = buffer(
            d,
            "resolve",
            U::QUERY_RESOLVE | U::COPY_SRC,
            8 * STAMPS as u64,
        );
        let counters = buffer(
            d,
            "timestamps",
            U::MAP_READ | U::COPY_DST,
            8 * STAMPS as u64,
        );
        Ok(Self {
            near,
            opaque,
            cast_mesh,
            cast_volume,
            composite,
            probe,
            marker,
            cfg,
            fields,
            textures,
            draws,
            aux,
            read,
            cpu,
            queries,
            resolve,
            counters,
            side,
            light,
            bytes,
            upload_ms,
        })
    }
    pub fn frame(&self, d: &Device) -> Result<Vec<u8>> {
        read(d, &self.cpu)
    }
    pub fn times(&self, d: &Device, q: &Queue, mode: u32, taa: bool) -> Result<Vec<f64>> {
        if self.queries.is_none() {
            return Ok(vec![]);
        }
        let bytes = read(d, &self.counters)?;
        let ts: Vec<_> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|x| u64::from_le_bytes(*x))
            .collect();
        // Render intervals can overlap. Keep their native timestamps separate
        // from the ordered HDR boundaries, and measure the total directly.
        let mut ms = vec![];
        for (a, b) in [(2, 3), (4, 5), (7, 9), (10, 11), (13, 15), (0, 17)] {
            // A clear-only deferred pass can have no fragment timestamp on Metal.
            // Report zero foliage draws for this path. Its clear is still in the total.
            if (a == 4 && mode == 1) || (a == 10 && mode != 1) || (a == 13 && !taa) {
                ms.push(0.);
                continue;
            }
            ensure!(ts[a] > 0 && ts[b] >= ts[a], "invalid GPU clock {ts:?}");
            ms.push((ts[b] - ts[a]) as f64 * q.get_timestamp_period() as f64 * 1e-6);
        }
        Ok(ms)
    }
    fn stamps(&self, id: u32, on: bool) -> Option<RenderPassTimestampWrites<'_>> {
        self.queries
            .as_ref()
            .filter(|_| on)
            .map(|query_set| RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(2 * id),
                end_of_pass_write_index: Some(2 * id + 1),
            })
    }
    fn mark(&self, e: &mut CommandEncoder, id: u32, time: bool, d: &Device, source: &TextureView) {
        if let Some(query_set) = &self.queries
            && time
        {
            // A dependency on the current render target and a shared read/write
            // buffer prevents independent marker passes overtaking each other.
            let bind = group(
                d,
                self.marker.get_bind_group_layout(0),
                vec![
                    (0, B::TextureView(source)),
                    (7, self.read.as_entire_binding()),
                ],
            );
            let mut pass = e.begin_compute_pass(&ComputePassDescriptor {
                label: Some("boundary"),
                timestamp_writes: Some(ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(2 * id),
                    end_of_pass_write_index: Some(2 * id + 1),
                }),
            });
            pass.set_pipeline(&self.marker);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }
    fn extras(&self, clear: bool) -> Option<RenderPassColorAttachment<'_>> {
        Some(RenderPassColorAttachment {
            view: &self.aux,
            resolve_target: None,
            depth_slice: None,
            ops: Operations {
                load: if clear {
                    LoadOp::Clear(Color::TRANSPARENT)
                } else {
                    LoadOp::Load
                },
                store: StoreOp::Store,
            },
        })
    }
    fn raster(&self, pass: &mut RenderPass, mesh: bool, p: &RenderPipeline, group: &BindGroup) {
        pass.set_pipeline(p);
        pass.set_bind_group(0, group, &[]);
        if mesh {
            for m in &self.draws {
                pass.set_vertex_buffer(0, m.vertices.slice(..));
                pass.set_vertex_buffer(1, m.instances.slice(..));
                pass.set_index_buffer(m.indices.slice(..), IndexFormat::Uint32);
                pass.draw_indexed(0..m.num, 0, 0..m.copies);
            }
        } else {
            pass.draw(0..3, 0..1);
        }
    }
}
fn read(d: &Device, b: &Buffer) -> Result<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    b.slice(..).map_async(MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    d.poll(PollType::wait_indefinitely())?;
    rx.recv()??;
    let out = b.slice(..).get_mapped_range()?.to_vec();
    b.unmap();
    Ok(out)
}

fn uniform<'a>(b: &'a Buffer, offset: u32, size: u64) -> B<'a> {
    B::Buffer(BufferBinding {
        buffer: b,
        offset: offset.into(),
        size: BufferSize::new(size),
    })
}
fn group(d: &Device, layout: BindGroupLayout, items: Vec<(u32, B<'_>)>) -> BindGroup {
    let entries: Vec<_> = items
        .into_iter()
        .map(|(binding, resource)| BindGroupEntry { binding, resource })
        .collect();
    d.create_bind_group(&BindGroupDescriptor {
        label: Some("voxlets"),
        layout: &layout,
        entries: &entries,
    })
}

fn start(
    d: Res<RenderDevice>,
    g: Res<Gpu>,
    shared: Res<Shared>,
    q: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    let c = shared.0.lock().unwrap();
    q.write_buffer(&g.cfg, 0, bytemuck::bytes_of(&c.cfg));
    g.mark(ctx.command_encoder(), 0, c.time, d.wgpu_device(), &g.aux);
}
fn light_start(d: Res<RenderDevice>, g: Res<Gpu>, shared: Res<Shared>, mut ctx: RenderContext) {
    g.mark(
        ctx.command_encoder(),
        3,
        shared.0.lock().unwrap().time,
        d.wgpu_device(),
        &g.aux,
    );
}
fn finish(
    target: ViewQuery<&ViewTarget>,
    d: Res<RenderDevice>,
    g: Res<Gpu>,
    shared: Res<Shared>,
    mut ctx: RenderContext,
) {
    if shared.0.lock().unwrap().time
        && let Some(q) = &g.queries
    {
        let e = ctx.command_encoder();
        g.mark(
            e,
            8,
            true,
            d.wgpu_device(),
            target.into_inner().main_texture_view(),
        );
        e.resolve_query_set(q, 0..STAMPS, &g.resolve, 0);
        e.copy_buffer_to_buffer(&g.resolve, 0, &g.counters, 0, g.counters.size());
    }
}

#[derive(bevy::ecs::system::SystemParam)]
struct SceneResources<'w> {
    views: Res<'w, ViewUniforms>,
    previous: Res<'w, PreviousViewUniforms>,
    g: Res<'w, Gpu>,
    shared: Res<'w, Shared>,
    d: Res<'w, RenderDevice>,
}

type ShadowQuery<'w, 's> = Query<'w, 's, (&'static ShadowView, &'static ViewUniformOffset)>;
type CameraData = (
    &'static ViewLightEntities,
    &'static ViewUniformOffset,
    &'static ViewDepthStencilTexture,
    &'static ViewPrepassTextures,
    &'static ViewTarget,
);
fn deferred(
    camera: ViewQuery<CameraData>,
    shadows: ShadowQuery,
    prev: ViewQuery<&PreviousViewUniformOffset>,
    scene: SceneResources,
    mut ctx: RenderContext,
) {
    let SceneResources {
        views,
        previous,
        g,
        shared,
        d,
    } = scene;
    let (lights, off, depth, pre, _) = camera.into_inner();
    let Some((sv, offset)) = lights.lights.iter().find_map(|&e| shadows.get(e).ok()) else {
        return;
    };
    let (Some(v), Some(old)) = (views.uniforms.buffer(), previous.uniforms.buffer()) else {
        return;
    };
    let prev = prev.into_inner();
    let c = shared.0.lock().unwrap();
    let mode = c.cfg.size[3];
    let fade = c.cfg.motion[2];
    let dev = d.wgpu_device();
    let e = ctx.command_encoder();
    let shadow = sv
        .depth_attachment
        .depth_stencil_views
        .depth_only_view()
        .unwrap();
    let bindings = |p: &RenderPipeline, casting: bool, mesh: bool| {
        let mut items = vec![
            (0, g.cfg.as_entire_binding()),
            (
                1,
                uniform(v, if casting { offset.offset } else { off.offset }, 496),
            ),
        ];
        if !casting {
            items.extend([
                (2, uniform(old, prev.offset, 192)),
                (7, B::TextureView(shadow)),
                (8, uniform(v, offset.offset, 496)),
            ]);
        }
        if mesh {
            items.push((4, B::TextureView(&g.textures[0])));
            if !casting {
                items.push((5, B::TextureView(&g.textures[1])));
            }
        }
        if !mesh || !casting {
            items.push((3, g.fields[usize::from(mode == 3)].as_entire_binding()));
        }
        group(dev, p.get_bind_group_layout(0), items)
    };

    {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            label: Some("light visibility"),
            timestamp_writes: g.stamps(1, c.time),
            color_attachments: &[],
            depth_stencil_attachment: Some(sv.depth_attachment.get_attachment(StoreOp::Store)),
            ..default()
        });
        if fade < 1. {
            g.raster(
                &mut pass,
                true,
                &g.cast_mesh,
                &bindings(&g.cast_mesh, true, true),
            );
        }
        if fade > 0. {
            g.raster(
                &mut pass,
                false,
                &g.cast_volume,
                &bindings(&g.cast_volume, true, false),
            );
        }
    }

    let colors = [
        Some(pre.deferred.as_ref().unwrap().get_attachment()),
        Some(
            pre.deferred_lighting_pass_id
                .as_ref()
                .unwrap()
                .get_attachment(),
        ),
        Some(pre.normal.as_ref().unwrap().get_attachment()),
        Some(pre.motion_vectors.as_ref().unwrap().get_attachment()),
        g.extras(true),
    ];
    {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            label: Some("foliage deferred"),
            timestamp_writes: g.stamps(2, c.time),
            color_attachments: &colors,
            depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
            ..default()
        });
        if fade < 1. {
            g.raster(&mut pass, true, &g.near, &bindings(&g.near, false, true));
        }
        if mode >= 2 && fade > 0. {
            g.raster(
                &mut pass,
                false,
                &g.opaque,
                &bindings(&g.opaque, false, false),
            );
        }
    }
    if fade < 1. || mode >= 2 {
        e.copy_texture_to_texture(
            depth.texture().as_image_copy(),
            pre.depth.as_ref().unwrap().texture.texture.as_image_copy(),
            pre.size,
        );
    }
}
fn integrate(
    camera: ViewQuery<CameraData>,
    shadows: ShadowQuery,
    prev: ViewQuery<&PreviousViewUniformOffset>,
    scene: SceneResources,
    mut ctx: RenderContext,
) {
    let SceneResources {
        views,
        previous,
        g,
        shared,
        d,
    } = scene;
    let c = shared.0.lock().unwrap();
    let e = ctx.command_encoder();
    let (lights, off, _, pre, target) = camera.into_inner();
    let mark = |e: &mut CommandEncoder, id| {
        g.mark(e, id, c.time, d.wgpu_device(), target.main_texture_view())
    };
    mark(e, 4);
    if c.cfg.size[3] == 1 && c.cfg.motion[2] > 0. {
        let Some((sv, offset)) = lights.lights.iter().find_map(|&e| shadows.get(e).ok()) else {
            return;
        };
        let (Some(v), Some(old)) = (views.uniforms.buffer(), previous.uniforms.buffer()) else {
            return;
        };
        let shadow = sv
            .depth_attachment
            .depth_stencil_views
            .depth_only_view()
            .unwrap();
        let bind = group(
            d.wgpu_device(),
            g.composite.get_bind_group_layout(0),
            vec![
                (0, g.cfg.as_entire_binding()),
                (1, uniform(v, off.offset, 496)),
                (2, uniform(old, prev.into_inner().offset, 192)),
                (3, g.fields[0].as_entire_binding()),
                (6, B::TextureView(pre.depth_only_view().unwrap())),
                (7, B::TextureView(shadow)),
                (8, uniform(v, offset.offset, 496)),
            ],
        );
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            label: Some("integrate foliage"),
            timestamp_writes: g.stamps(5, c.time),
            color_attachments: &[Some(target.get_color_attachment()), g.extras(false)],
            ..default()
        });
        g.raster(&mut pass, false, &g.composite, &bind);
    } else {
        mark(e, 5);
    }
    mark(e, 6);
}
fn capture(
    camera: ViewQuery<CameraData>,
    shadows: ShadowQuery,
    views: Res<ViewUniforms>,
    g: Res<Gpu>,
    shared: Res<Shared>,
    d: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let c = shared.0.lock().unwrap();
    let e = ctx.command_encoder();
    let (lights, off, _, pre, target) = camera.into_inner();
    g.mark(e, 7, c.time, d.wgpu_device(), target.main_texture_view());
    if !c.read {
        return;
    }
    let Some((sv, _)) = lights.lights.iter().find_map(|&e| shadows.get(e).ok()) else {
        return;
    };
    let shadow = sv
        .depth_attachment
        .depth_stencil_views
        .depth_only_view()
        .unwrap();
    let Some(v) = views.uniforms.buffer() else {
        return;
    };
    let bind = group(
        d.wgpu_device(),
        g.probe.get_bind_group_layout(0),
        vec![
            (0, B::TextureView(target.main_texture_view())),
            (1, B::TextureView(&g.aux)),
            (2, B::TextureView(pre.depth_only_view().unwrap())),
            (3, B::TextureView(pre.motion_vectors_view().unwrap())),
            (
                4,
                B::TextureView(
                    &pre.deferred_lighting_pass_id
                        .as_ref()
                        .unwrap()
                        .texture
                        .default_view,
                ),
            ),
            (5, B::TextureView(pre.deferred_view().unwrap())),
            (6, B::TextureView(shadow)),
            (7, g.read.as_entire_binding()),
            (8, uniform(v, off.offset, 448)),
        ],
    );
    {
        let mut pass = e.begin_compute_pass(&ComputePassDescriptor {
            label: Some("measure"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&g.probe);
        pass.set_bind_group(0, &bind, &[]);
        let n = g.side.max(g.light).div_ceil(8);
        pass.dispatch_workgroups(n, n, 1);
    }
    e.copy_buffer_to_buffer(&g.read, 0, &g.cpu, 0, g.read.size());
}

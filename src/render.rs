//! Attachment formats, schedule and view layouts are specific to Bevy 0.20.
use crate::prepare::{Batch, Cache};
use bevy::{
    app::SubApp,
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
    pbr::{LATE_SHADOW_PASS, ShadowView, ViewLightEntities, per_view_shadow_pass},
    prelude::{Commands, Entity, IntoScheduleConfigs, Msaa, Query, Res, Resource, default},
    render::{
        RenderStartup,
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::{ExtractedView, ViewDepthStencilTexture, ViewUniformOffset, ViewUniforms},
    },
};
use wgpu::{self as w, TextureFormat as F};

pub(crate) fn install(app: &mut SubApp) {
    app.add_systems(RenderStartup, init).add_systems(
        Core3d,
        draw.after(S::Prepass)
            .after(per_view_shadow_pass::<LATE_SHADOW_PASS>)
            .before(copy_deferred_lighting_id),
    );
}
#[derive(Resource)]
struct Pipelines {
    camera: w::RenderPipeline,
    shadow: w::RenderPipeline,
}
fn init(mut commands: Commands, d: Res<RenderDevice>) {
    let dev = d.wgpu_device();
    let shader = dev.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("Voxlets"),
        source: w::ShaderSource::Wgsl(voxlets_shaders::RENDER.into()),
    });
    let pipeline = |name: &str, depth: F, formats: &[F]| {
        let targets: Vec<_> = formats
            .iter()
            .map(|&format| {
                Some(w::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: w::ColorWrites::ALL,
                })
            })
            .collect();
        dev.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some(name),
            layout: None,
            vertex: w::VertexState {
                module: &shader,
                entry_point: Some("bounds"),
                compilation_options: default(),
                buffers: &[],
            },
            fragment: Some(w::FragmentState {
                module: &shader,
                entry_point: Some(name),
                compilation_options: default(),
                targets: &targets,
            }),
            primitive: default(),
            depth_stencil: Some(w::DepthStencilState {
                format: depth,
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::GreaterEqual),
                stencil: default(),
                bias: default(),
            }),
            multisample: default(),
            multiview_mask: None,
            cache: None,
        })
    };
    commands.insert_resource(Pipelines {
        camera: pipeline(
            "camera",
            CORE_3D_DEPTH_FORMAT,
            &[
                DEFERRED_PREPASS_FORMAT,
                DEFERRED_LIGHTING_PASS_ID_FORMAT,
                NORMAL_PREPASS_FORMAT,
                MOTION_VECTOR_PREPASS_FORMAT,
            ],
        ),
        shadow: pipeline("shadow", F::Depth32Float, &[]),
    });
}
fn uniform(b: &w::Buffer, offset: u32, size: u64) -> w::BindingResource<'_> {
    w::BindingResource::Buffer(w::BufferBinding {
        buffer: b,
        offset: offset.into(),
        size: w::BufferSize::new(size),
    })
}
struct Draw<'a> {
    device: &'a w::Device,
    views: &'a w::Buffer,
    pipelines: &'a Pipelines,
}
impl Draw<'_> {
    fn batches(
        &self,
        pass: &mut w::RenderPass,
        items: &[Batch],
        view: &ExtractedView,
        offset: u32,
        prev: Option<(&w::Buffer, u32)>,
    ) {
        let pipeline = if prev.is_some() {
            &self.pipelines.camera
        } else {
            &self.pipelines.shadow
        };
        let layout = pipeline.get_bind_group_layout(0);
        let [x, y, width, height] = view.viewport.to_array().map(|v| v as f32);
        pass.set_viewport(x, y, width, height, 0., 1.);
        pass.set_pipeline(pipeline);
        for item in items {
            let mut entries = vec![
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform(self.views, offset, 496),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: item.instances.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: item.field.as_entire_binding(),
                },
            ];
            if let Some((buf, off)) = prev {
                entries.push(w::BindGroupEntry {
                    binding: 1,
                    resource: uniform(buf, off, 192),
                });
            }
            let group = self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets"),
                layout: &layout,
                entries: &entries,
            });
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..6, 0..item.count);
        }
    }
}
#[derive(bevy::ecs::system::SystemParam)]
struct Resources<'w> {
    views: Res<'w, ViewUniforms>,
    previous: Res<'w, PreviousViewUniforms>,
    pipelines: Res<'w, Pipelines>,
    device: Res<'w, RenderDevice>,
    cache: Res<'w, Cache>,
}
type CameraData = (
    &'static ExtractedView,
    &'static ViewUniformOffset,
    &'static ViewDepthStencilTexture,
    Option<&'static ViewPrepassTextures>,
    Option<&'static PreviousViewUniformOffset>,
    Option<&'static ViewLightEntities>,
    &'static Msaa,
);
fn draw(
    camera: ViewQuery<CameraData>,
    shadows: Query<(&ShadowView, &ViewUniformOffset, &ExtractedView)>,
    resources: Resources,
    mut ctx: RenderContext,
) {
    let id: Entity = camera.entity();
    let (view, off, depth, pre, prev, lights, msaa) = camera.into_inner();
    if *msaa != Msaa::Off {
        return;
    }
    let (Some(pre), Some(prev)) = (pre, prev) else {
        return;
    };
    let (Some(deferred), Some(route), Some(normal), Some(motion), Some(snapshot)) = (
        &pre.deferred,
        &pre.deferred_lighting_pass_id,
        &pre.normal,
        &pre.motion_vectors,
        &pre.depth,
    ) else {
        return;
    };
    let (Some(views), Some(old)) = (
        resources.views.uniforms.buffer(),
        resources.previous.uniforms.buffer(),
    ) else {
        return;
    };
    let state = Draw {
        device: resources.device.wgpu_device(),
        views,
        pipelines: &resources.pipelines,
    };
    let cache = &resources.cache;
    let e = ctx.command_encoder();
    // Shadow visibility is independent of camera visibility.
    for &light in lights.into_iter().flat_map(|l| &l.lights) {
        let Some(items) = cache.draws.get(&light) else {
            continue;
        };
        let Ok((sv, offset, light_view)) = shadows.get(light) else {
            continue;
        };
        let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("Voxlets shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(sv.depth_attachment.get_attachment(w::StoreOp::Store)),
            ..default()
        });
        state.batches(&mut pass, items, light_view, offset.offset, None);
    }
    let Some(items) = cache.draws.get(&id) else {
        return;
    };
    let colors = [
        Some(deferred.get_attachment()),
        Some(route.get_attachment()),
        Some(normal.get_attachment()),
        Some(motion.get_attachment()),
    ];
    {
        let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("Voxlets camera"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(depth.get_attachment(w::StoreOp::Store)),
            ..default()
        });
        state.batches(&mut pass, items, view, off.offset, Some((old, prev.offset)));
    }
    // Further passes sample this copy, not the live attachment.
    e.copy_texture_to_texture(
        depth.texture().as_image_copy(),
        snapshot.texture.texture.as_image_copy(),
        pre.size,
    );
}

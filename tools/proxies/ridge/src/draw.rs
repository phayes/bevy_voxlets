//! Read the finished indirect draws on the Bevy device. The camera and
//! the individual fields consume complementary masks from the same extraction.
use crate::Study;
use bevy::{
    core_pipeline::{
        Core3d, Core3dSystems,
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
    diagnostic::FrameCount,
    prelude::*,
    render::{
        Extract, ExtractSchedule, RenderApp, RenderStartup,
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::{ViewDepthStencilTexture, ViewUniformOffset, ViewUniforms},
    },
};
use bevy_lodlets::ProxyHandoff;
use lodlets::far::Mesh;
use std::sync::Arc;
use voxlets_shaders::DEFERRED_DRAW;
use wgpu::{self as w, util::DeviceExt};

/// Byte stride between padded mask rows in the uniform buffer.
const ROW: u32 = 256;

#[derive(Resource, Default)]
struct List {
    /// Pairs of mask row index and the mesh that uses it.
    meshes: Vec<(u32, Arc<Mesh>)>,
    masks: Vec<[u32; 4]>,
}
#[derive(Resource)]
struct Pipeline(w::RenderPipeline);

pub fn install(app: &mut App) {
    app.sub_app_mut(RenderApp)
        .init_resource::<List>()
        .init_resource::<ProxyHandoff>()
        .add_systems(RenderStartup, init)
        .add_systems(ExtractSchedule, extract)
        .add_systems(
            Core3d,
            draw.after(Core3dSystems::Prepass)
                .before(copy_deferred_lighting_id),
        );
}

fn init(mut commands: Commands, device: Res<RenderDevice>) {
    let d = device.wgpu_device();
    let shader = d.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("Ridge projection charts"),
        source: w::ShaderSource::Wgsl(DEFERRED_DRAW.into()),
    });
    let targets = [
        DEFERRED_PREPASS_FORMAT,
        DEFERRED_LIGHTING_PASS_ID_FORMAT,
        NORMAL_PREPASS_FORMAT,
        MOTION_VECTOR_PREPASS_FORMAT,
    ]
    .map(|f| Some(f.into()));
    let name = "net_vertex";
    commands.insert_resource(Pipeline(d.create_render_pipeline(
        &w::RenderPipelineDescriptor {
            label: Some(name),
            layout: None,
            vertex: w::VertexState {
                module: &shader,
                entry_point: Some(name),
                buffers: &[],
                compilation_options: default(),
            },
            fragment: Some(w::FragmentState {
                module: &shader,
                entry_point: Some("display"),
                targets: &targets,
                compilation_options: default(),
            }),
            primitive: default(),
            depth_stencil: Some(w::DepthStencilState {
                format: CORE_3D_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(w::CompareFunction::GreaterEqual),
                stencil: default(),
                bias: default(),
            }),
            multisample: default(),
            multiview_mask: None,
            cache: None,
        },
    )));
}

fn extract(
    study: Extract<Option<Res<Study>>>,
    mut list: ResMut<List>,
    mut handoff: ResMut<ProxyHandoff>,
) {
    list.meshes.clear();
    handoff.clear();
    // While streamed fallbacks load, there may be no mesh study to draw yet.
    let Some(study) = &*study else { return };
    list.masks.resize(study.groups.len(), [0; 4]);
    for g in &study.groups {
        if g.share == 0 {
            continue;
        }
        let Some(mesh) = &g.mesh else { continue };
        let i = g.tile.seed;
        let tag = handoff.insert_group(&g.members, i, g.share);
        // Use the same deferred material words as the individual trees.
        list.masks[i as usize] = [tag, 0, 0, 0x00ff004d];
        list.meshes.push((i, mesh.clone()));
    }
}

fn uniform(b: &w::Buffer, offset: u32, size: u64) -> w::BindingResource<'_> {
    w::BindingResource::Buffer(w::BufferBinding {
        buffer: b,
        offset: offset.into(),
        size: w::BufferSize::new(size),
    })
}
type CameraData = (
    &'static ViewUniformOffset,
    &'static ViewDepthStencilTexture,
    Option<&'static ViewPrepassTextures>,
    Option<&'static PreviousViewUniformOffset>,
);

fn draw(
    camera: ViewQuery<CameraData>,
    mut ctx: RenderContext,
    device: Res<RenderDevice>,
    (views, previous): (Res<ViewUniforms>, Res<PreviousViewUniforms>),
    frame: Res<FrameCount>,
    (list, probe): (Res<List>, Option<Res<crate::timing::PassProbe>>),
    pipeline: Res<Pipeline>,
) {
    if list.meshes.is_empty() {
        return;
    }
    let (off, depth, Some(pre), Some(prev)) = camera.into_inner() else {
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
    let (Some(views), Some(old)) = (views.uniforms.buffer(), previous.uniforms.buffer()) else {
        return;
    };
    let d = device.wgpu_device();
    // The ridge camera uses temporal sampling, like prepare::sample_mode.
    let data = list.masks.iter().map(|m| {
        let mut row = [0u32; ROW as usize / 4];
        row[..4].copy_from_slice(&[m[0], frame.0, m[2], m[3]]);
        row
    });
    let masks = d.create_buffer_init(&w::util::BufferInitDescriptor {
        label: Some("Ridge camera mask and material"),
        contents: bytemuck::cast_slice(&data.collect::<Vec<_>>()),
        usage: w::BufferUsages::UNIFORM,
    });
    let e = ctx.command_encoder();
    {
        let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("Ridge projection proxies"),
            timestamp_writes: probe.as_ref().map(|t| t.stamp()),
            color_attachments: &[
                Some(deferred.get_attachment()),
                Some(route.get_attachment()),
                Some(normal.get_attachment()),
                Some(motion.get_attachment()),
            ],
            depth_stencil_attachment: Some(depth.get_attachment(w::StoreOp::Store)),
            ..default()
        });
        let pipeline = &pipeline.0;
        pass.set_pipeline(pipeline);
        let layouts = [0, 1].map(|i| pipeline.get_bind_group_layout(i));
        for (index, mesh) in &list.meshes {
            let geom = mesh.geometry();
            let frame = [
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform(views, off.offset, 512),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: uniform(old, prev.offset, 192),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: uniform(&masks, index * ROW, 16),
                },
            ];
            let own = [
                w::BindGroupEntry {
                    binding: 0,
                    resource: mesh.grid().as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: geom.positions.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: geom.charts.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: w::BindingResource::TextureView(&geom.material),
                },
            ];
            for (i, entries) in [&frame[..], &own].into_iter().enumerate() {
                let group = d.create_bind_group(&w::BindGroupDescriptor {
                    label: None,
                    layout: &layouts[i],
                    entries,
                });
                pass.set_bind_group(i as u32, &group, &[]);
            }
            pass.set_index_buffer(geom.indices.slice(..), w::IndexFormat::Uint32);
            pass.draw_indexed_indirect(mesh.commands(), 0);
        }
    }
    e.copy_texture_to_texture(
        depth.texture().as_image_copy(),
        snapshot.texture.texture.as_image_copy(),
        pre.size,
    );
    if let Some(t) = probe {
        t.resolve(e);
    }
}

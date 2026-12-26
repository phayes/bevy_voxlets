//! Adds stored shadows to Bevy's shadow maps.
use crate::shaders::COMPOSITE;
use bevy::prelude::default;
use lodlets_wgpu::draw::Layer;
use std::sync::OnceLock;
use wgpu::{self as w, util::DeviceExt};

/// Adds a stored shadow layer to a shadow map.
#[derive(Default)]
pub(crate) struct Composite(OnceLock<w::RenderPipeline>);

impl Composite {
    /// Compiles the pipeline once. Call before the first draw to avoid compiling during it.
    pub fn warm(&self, dev: &w::Device) -> &w::RenderPipeline {
        self.0.get_or_init(|| {
            let shader = dev.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("LODlets shadow composition"),
                source: w::ShaderSource::Wgsl(COMPOSITE.into()),
            });
            dev.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("LODlets shadow composition"),
                layout: None,
                vertex: w::VertexState {
                    module: &shader,
                    entry_point: Some("triangle"),
                    compilation_options: default(),
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &shader,
                    entry_point: Some("composite"),
                    compilation_options: default(),
                    targets: &[],
                }),
                primitive: default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: w::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: default(),
                    bias: default(),
                }),
                multisample: default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Merges stored shadows into the map targeted by `pass`, adjusting for the layer's offset
    /// and depth range. Empty texels preserve the existing depth.
    pub fn draw(&self, dev: &w::Device, pass: &mut w::RenderPass, layer: &Layer) {
        let pipeline = self.warm(dev);
        let shift = dev.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("LODlets shadow composition"),
            contents: bytemuck::bytes_of(&layer.shift),
            usage: w::BufferUsages::UNIFORM,
        });
        let group = dev.create_bind_group(&w::BindGroupDescriptor {
            label: Some("LODlets shadow composition"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&layer.depth),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: shift.as_entire_binding(),
                },
            ],
        });
        let [x, y, width, height] = layer.scissor;
        pass.set_scissor_rect(x, y, width, height);
        let size = layer.size.as_vec2();
        pass.set_viewport(0., 0., size.x, size.y, 0., 1.);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

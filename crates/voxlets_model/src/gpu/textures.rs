//! Uploads images and makes their smaller copies.
use super::Shared;
use crate::Image;
use anyhow::{Result, ensure};
use wgpu as w;

const COLORS: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;
const VALUES: w::TextureFormat = w::TextureFormat::Rgba8Unorm;

/// Draws each texture at half its size until it is one pixel wide.
pub(super) struct Shrink {
    colors: w::RenderPipeline,
    values: w::RenderPipeline,
}

impl Shrink {
    pub fn new(device: &w::Device) -> Self {
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets shrink"),
            source: w::ShaderSource::Wgsl(voxlets_shaders::SHRINK.into()),
        });
        let pipeline = |entry, format: w::TextureFormat| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("Voxlets shrink"),
                layout: None,
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("cover"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            colors: pipeline("colors", COLORS),
            values: pipeline("values", VALUES),
        }
    }

    /// Uploads every image with a full set of smaller copies.
    pub fn upload(&self, shared: &Shared, images: &[Image]) -> Result<Vec<w::TextureView>> {
        let Shared { device, queue, .. } = shared;
        let limit = device.limits().max_texture_dimension_2d;
        let mut encoder = device.create_command_encoder(&Default::default());
        let views = images
            .iter()
            .map(|image| {
                let size = w::Extent3d {
                    width: image.width,
                    height: image.height,
                    depth_or_array_layers: 1,
                };
                let pixels = u64::from(image.width) * u64::from(image.height);
                ensure!(
                    pixels > 0
                        && image.width.max(image.height) <= limit
                        && pixels * 4 == image.rgba.len() as u64,
                    "an image is empty, larger than {limit} pixels or the wrong length"
                );
                let texture = device.create_texture(&w::TextureDescriptor {
                    label: Some("Voxlets model texture"),
                    size,
                    mip_level_count: size.max_mips(w::TextureDimension::D2),
                    sample_count: 1,
                    dimension: w::TextureDimension::D2,
                    format: if image.srgb { COLORS } else { VALUES },
                    usage: w::TextureUsages::TEXTURE_BINDING
                        | w::TextureUsages::COPY_DST
                        | w::TextureUsages::COPY_SRC
                        | w::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                queue.write_texture(
                    texture.as_image_copy(),
                    &image.rgba,
                    w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * image.width),
                        rows_per_image: None,
                    },
                    size,
                );
                self.fill(device, &mut encoder, &texture, image.srgb);
                Ok(texture.create_view(&Default::default()))
            })
            .collect::<Result<_>>()?;
        shared.submit(encoder)?;
        Ok(views)
    }

    /// Records drawing each smaller copy from the one before.
    fn fill(
        &self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        texture: &w::Texture,
        srgb: bool,
    ) {
        let pipeline = if srgb { &self.colors } else { &self.values };
        let level = |level| {
            texture.create_view(&w::TextureViewDescriptor {
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        for target in 1..texture.mip_level_count() {
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets shrink"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&level(target - 1)),
                }],
            });
            let view = level(target);
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("Voxlets shrink"),
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Default::default(),
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

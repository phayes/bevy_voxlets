//! Upload textures, generate smaller versions for distant views and read images back for saving.
use super::Shared;
use crate::Image;
use anyhow::{Result, ensure};
use voxlets::bake::Readback;
use wgpu as w;

const COLORS: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;
const VALUES: w::TextureFormat = w::TextureFormat::Rgba8Unorm;

/// Pipelines for generating texture levels down to 1×1 and converting images for saving.
pub(super) struct Shrink {
    colors: w::RenderPipeline,
    values: w::RenderPipeline,
    same_colors: w::RenderPipeline,
    same_values: w::RenderPipeline,
}

/// Pending copy of a texture from the GPU to the CPU.
pub(super) struct Picture {
    size: w::Extent3d,
    srgb: bool,
    /// Bytes per row, including padding.
    stride: u32,
    read: Readback,
}

impl Picture {
    /// Returns tightly packed RGBA pixels. Submit the copy and wait for it to finish first.
    pub fn wait(self) -> Result<Image> {
        let bytes: Vec<u8> = self.read.wait()?;
        let rows = bytes.chunks(self.stride as usize);
        let used = 4 * self.size.width as usize;
        Ok(Image {
            width: self.size.width,
            height: self.size.height,
            rgba: rows.flat_map(|row| &row[..used]).copied().collect(),
            srgb: self.srgb,
        })
    }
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
            same_colors: pipeline("same", COLORS),
            same_values: pipeline("same", VALUES),
        }
    }

    /// Records a full-resolution copy to the CPU with four bytes per pixel.
    /// Set `srgb` for colour textures and leave it false for normal maps.
    ///
    /// Returns an error if the texture doesn't fit in one of the device's buffers.
    pub fn read(
        &self,
        shared: &Shared,
        encoder: &mut w::CommandEncoder,
        view: &w::TextureView,
        srgb: bool,
    ) -> Result<Picture> {
        let device = &shared.device;
        let format = if srgb { COLORS } else { VALUES };
        let mut texture = view.texture().clone();
        let size = w::Extent3d {
            depth_or_array_layers: 1,
            ..texture.size()
        };

        // Render to a temporary texture if the source format or usage prevents a direct copy.
        if texture.format() != format || !texture.usage().contains(w::TextureUsages::COPY_SRC) {
            texture = device.create_texture(&w::TextureDescriptor {
                label: Some("Voxlets model texture"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format,
                usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let pipeline = if srgb {
                &self.same_colors
            } else {
                &self.same_values
            };
            let target = texture.create_view(&Default::default());
            draw(device, encoder, pipeline, view, &target);
        }

        // Rows in a buffer start at multiples of 256 bytes.
        let stride = (4 * size.width).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
        let bytes = u64::from(stride) * u64::from(size.height);
        let limit = device.limits().max_buffer_size;
        ensure!(
            bytes <= limit,
            "saving a texture needs a buffer of {bytes} bytes, but the device allows {limit}"
        );
        let read = Readback::record_with(device, encoder, bytes, |encoder, buffer| {
            let layout = w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            };
            let target = w::TexelCopyBufferInfo { buffer, layout };
            encoder.copy_texture_to_buffer(texture.as_image_copy(), target, size);
        });
        Ok(Picture {
            size,
            srgb,
            stride,
            read,
        })
    }

    /// Uploads images in input order and generates all smaller texture levels.
    /// Rejects empty or oversized images and data lengths other than four bytes per pixel.
    pub fn upload<'a>(
        &self,
        shared: &Shared,
        images: impl IntoIterator<Item = &'a Image>,
    ) -> Result<Vec<w::TextureView>> {
        let Shared { device, queue, .. } = shared;
        let limit = device.limits().max_texture_dimension_2d;
        let mut encoder = device.create_command_encoder(&Default::default());
        let views = images
            .into_iter()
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

    /// Generate levels in order because each reads the previous level.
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
            draw(
                device,
                encoder,
                pipeline,
                &level(target - 1),
                &level(target),
            );
        }
    }
}

/// Records a full-screen draw from `source` into `target`.
fn draw(
    device: &w::Device,
    encoder: &mut w::CommandEncoder,
    pipeline: &w::RenderPipeline,
    source: &w::TextureView,
    target: &w::TextureView,
) {
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("Voxlets shrink"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: w::BindingResource::TextureView(source),
        }],
    });
    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("Voxlets shrink"),
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: target,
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

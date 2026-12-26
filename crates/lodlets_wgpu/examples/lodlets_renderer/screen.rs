//! The textures that this app draws to.
use glam::UVec2;
use lodlets_wgpu::draw::Canvas;
use wgpu as w;

/// The G-buffer: colour and roughness, normal and light from behind, then motion.
pub const COLORS: [w::TextureFormat; 3] = [
    w::TextureFormat::Rgba8UnormSrgb,
    w::TextureFormat::Rgba8Unorm,
    w::TextureFormat::Rg16Float,
];
pub const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;
pub const CLEAR: w::LoadOp<w::Color> = w::LoadOp::Clear(w::Color::TRANSPARENT);
/// Width and height of the shadow map in pixels.
const SHADOW: u32 = 2048;

pub struct Screen {
    pub colors: [w::Texture; 3],
    pub depth: w::Texture,
    /// Shaders read this copy, because they can't read the depth that they draw to.
    pub depth_copy: w::Texture,
    pub shadow: w::Texture,
    /// The finished picture.
    pub image: w::Texture,
}

impl Screen {
    pub fn new(device: &w::Device, size: UVec2) -> Self {
        let texture = |size: UVec2, format| {
            device.create_texture(&w::TextureDescriptor {
                label: None,
                size: w::Extent3d {
                    width: size.x,
                    height: size.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format,
                usage: w::TextureUsages::RENDER_ATTACHMENT
                    | w::TextureUsages::TEXTURE_BINDING
                    | w::TextureUsages::COPY_SRC
                    | w::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        Self {
            colors: COLORS.map(|format| texture(size, format)),
            depth: texture(size, DEPTH),
            depth_copy: texture(size, DEPTH),
            shadow: texture(UVec2::splat(SHADOW), DEPTH),
            image: texture(size, w::TextureFormat::Rgba8UnormSrgb),
        }
    }

    pub fn shadow_size(&self) -> UVec2 {
        UVec2::splat(SHADOW)
    }

    /// Clears the shadow map and the G-buffer, and returns a pass that draws to the G-buffer.
    pub fn clear<'e>(&self, encoder: &'e mut w::CommandEncoder) -> w::RenderPass<'e> {
        drop(self.pass(encoder, 1, true, None));
        self.pass(encoder, 0, true, None)
    }

    /// Starts a pass for the G-buffer, which is view 0, or for the shadow map, which is view 1.
    /// Supply `times` to record GPU timestamps at the start and end of the pass.
    pub fn pass<'e>(
        &self,
        encoder: &'e mut w::CommandEncoder,
        view: usize,
        clear: bool,
        times: Option<w::RenderPassTimestampWrites>,
    ) -> w::RenderPass<'e> {
        let (colors, target) = match view {
            0 => (&self.colors[..], &self.depth),
            _ => (&[][..], &self.shadow),
        };
        let views = colors.iter().map(|t| t.create_view(&Default::default()));
        let views: Vec<_> = views.collect();
        let load = if clear { CLEAR } else { w::LoadOp::Load };
        let colors: Vec<_> = views.iter().map(|view| Some(color(view, load))).collect();
        encoder.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &colors,
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &target.create_view(&Default::default()),
                depth_ops: Some(w::Operations {
                    // Depth is reversed, so 0 is the farthest.
                    load: match clear {
                        true => w::LoadOp::Clear(0.),
                        false => w::LoadOp::Load,
                    },
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: times,
            ..Default::default()
        })
    }
}

impl Canvas for Screen {
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, view: usize) -> w::RenderPass<'e> {
        // A new pass covers the whole texture, as the camera and the shadow map do here.
        self.pass(encoder, view, false, None)
    }

    fn copy_depth(&self, encoder: &mut w::CommandEncoder) {
        encoder.copy_texture_to_texture(
            self.depth.as_image_copy(),
            self.depth_copy.as_image_copy(),
            self.depth.size(),
        );
    }
}

pub fn color(view: &w::TextureView, load: w::LoadOp<w::Color>) -> w::RenderPassColorAttachment<'_> {
    w::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: w::Operations {
            load,
            store: w::StoreOp::Store,
        },
    }
}

/// Depth settings for the app's own drawing. Nearer things have a greater depth.
pub fn depth() -> w::DepthStencilState {
    w::DepthStencilState {
        format: DEPTH,
        depth_write_enabled: Some(true),
        depth_compare: Some(w::CompareFunction::GreaterEqual),
        stencil: Default::default(),
        bias: Default::default(),
    }
}

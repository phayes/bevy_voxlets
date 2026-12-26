//! Find hidden meshlets using the farthest visible depth in each region of the camera image.
use crate::buffer::whole;
use crate::meshlets::PYRAMID;
use glam::{DMat4, Mat4, UVec2, UVec4, Vec4Swizzles};
use wgpu::{self as w, util::DeviceExt};

const FORMAT: w::TextureFormat = w::TextureFormat::R32Float;

pub struct Pipelines {
    /// Copies the viewport's depth at full resolution.
    copy: w::ComputePipeline,
    /// Keeps the farthest depth in each region as the resolution decreases.
    reduce: w::ComputePipeline,
}

impl Pipelines {
    pub fn new(device: &w::Device) -> Self {
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("LODlets hidden meshlets"),
            source: w::ShaderSource::Wgsl(PYRAMID.into()),
        });
        let entry = |binding, ty| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let texture = |sample_type| w::BindingType::Texture {
            sample_type,
            view_dimension: w::TextureViewDimension::D2,
            multisampled: false,
        };
        let destination = entry(
            0,
            w::BindingType::StorageTexture {
                access: w::StorageTextureAccess::WriteOnly,
                format: FORMAT,
                view_dimension: w::TextureViewDimension::D2,
            },
        );
        let corner = w::BindingType::Buffer {
            ty: w::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let pipeline = |name, entries: &[w::BindGroupLayoutEntry]| {
            let group = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some(name),
                entries,
            });
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let depth = entry(1, texture(w::TextureSampleType::Depth));
        let source = entry(3, texture(SAMPLES));
        Self {
            copy: pipeline("copy", &[destination, depth, entry(2, corner)]),
            reduce: pipeline("reduce", &[destination, source]),
        }
    }
}

/// Read exact depth values without filtering between pixels.
pub const SAMPLES: w::TextureSampleType = w::TextureSampleType::Float { filterable: false };

/// A camera's depth at successively smaller resolutions down to 1×1.
/// With reversed depth, the initial zeros hide nothing.
pub struct Pyramid {
    /// Viewport x, y, width and height in physical pixels.
    viewport: UVec4,
    levels: Vec<w::TextureView>,
    /// Texture view spanning every resolution.
    pub all: w::TextureView,
    corner: w::Buffer,
    /// Bindings for consecutive source and destination levels, largest first.
    groups: Vec<w::BindGroup>,
    bytes: u64,
}

impl Pyramid {
    /// Pass `viewport` as x, y, width and height in pixels. Both dimensions must be
    /// positive. A zero-by-zero viewport panics when computing the level count.
    pub fn new(device: &w::Device, pipelines: &Pipelines, viewport: UVec4) -> Self {
        let size = viewport.zw();
        let count = size.max_element().ilog2() + 1;
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("LODlets hidden meshlets"),
            size: w::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: count,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: FORMAT,
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let levels: Vec<_> = (0..count)
            .map(|level| {
                texture.create_view(&w::TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let view = |binding, view| w::BindGroupEntry {
            binding,
            resource: w::BindingResource::TextureView(view),
        };
        let groups = levels.windows(2).map(|pair| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("LODlets hidden meshlets"),
                layout: &pipelines.reduce.get_bind_group_layout(0),
                entries: &[view(0, &pair[1]), view(3, &pair[0])],
            })
        });
        let groups = groups.collect();
        let texels = |level| u64::from(side(size, level).element_product());
        Self {
            viewport,
            groups,
            all: texture.create_view(&Default::default()),
            corner: device.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("LODlets hidden meshlets"),
                contents: bytemuck::bytes_of(&viewport),
                usage: w::BufferUsages::UNIFORM,
            }),
            bytes: (0..count).map(|level| 4 * texels(level)).sum(),
            levels,
        }
    }

    pub fn viewport(&self) -> UVec4 {
        self.viewport
    }

    /// Bytes of depth data across all levels.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Record a copy of the viewport from `depth`, then build each smaller level in order.
    /// The source depth buffer may extend beyond the viewport.
    pub fn update(
        &self,
        device: &w::Device,
        pipelines: &Pipelines,
        encoder: &mut w::CommandEncoder,
        depth: &w::TextureView,
    ) {
        let view = |binding, view| w::BindGroupEntry {
            binding,
            resource: w::BindingResource::TextureView(view),
        };
        let first = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("LODlets hidden meshlets"),
            layout: &pipelines.copy.get_bind_group_layout(0),
            entries: &[
                view(0, &self.levels[0]),
                view(1, depth),
                whole(&(2, &self.corner)),
            ],
        });
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("LODlets hidden meshlets"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipelines.copy);
        for (level, group) in (0..).zip(std::iter::once(&first).chain(&self.groups)) {
            if level == 1 {
                pass.set_pipeline(&pipelines.reduce);
            }
            let groups = side(self.viewport.zw(), level).map(|n| n.div_ceil(8));
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(groups.x, groups.y, 1);
        }
    }
}

/// Width and height in pixels at this level, each at least one.
fn side(size: UVec2, level: u32) -> UVec2 {
    size.map(|n| (n >> level).max(1))
}

/// Previous frame's depth and camera transforms.
#[derive(Default)]
pub struct Last {
    pub pyramid: Option<Pyramid>,
    /// World-to-camera and camera-to-clip matrices, in that order.
    pub view: Option<(DMat4, Mat4)>,
}

impl Last {
    /// Gets ready for the next frame. Forgets the last one if the viewport changed. Pass
    /// `None` to stop checking for hidden meshlets.
    pub fn fit(&mut self, device: &w::Device, pipelines: &Pipelines, viewport: Option<UVec4>) {
        let viewport = viewport.filter(|v| v.z > 0 && v.w > 0);
        if self.pyramid.as_ref().map(Pyramid::viewport) != viewport {
            *self = Self {
                pyramid: viewport.map(|v| Pyramid::new(device, pipelines, v)),
                view: None,
            };
        }
    }
}

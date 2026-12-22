//! Opt-in GPU measurements for a single headless view. No queries, markers
//! or readback buffers are created in normal rendering.
use bevy::{core_pipeline::prepass::ViewPrepassTextures, prelude::Resource};
use wgpu::{self as w, BufferUsages as U};

/// Optional override for tile-list passes. Without this resource, dense
/// cameras can split shading and use projected masks automatically. Inserting
/// `VoxletPassExperiment::default()` forces the single-pass baseline.
/// Remove the resource to restore the production policy. This override
/// never changes the traversal method selected for a camera or light.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxletPassExperiment {
    /// Write the winning camera sample to an integer texture, then shade it.
    pub split_visibility: bool,
    /// Reject camera candidates outside projected occupied cells.
    pub camera_masks: bool,
    /// Rebuild a separate occupancy mask in each light view.
    pub shadow_masks: bool,
}

/// Install in the render world of a non-pipelined, single-camera replay.
/// Read only after rendering a visible voxlet. Timestamps can overlap on
/// tile-based GPUs, so the individual pass intervals are not additive.
#[derive(Resource, Clone)]
pub struct VoxletPassProbe {
    query: w::QuerySet,
    marker: w::ComputePipeline,
    scratch: w::Buffer,
    resolve: w::Buffer,
    read: w::Buffer,
}
impl VoxletPassProbe {
    pub fn new(d: &w::Device) -> Option<Self> {
        if !d.features().contains(w::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |size, usage| {
            d.create_buffer(&w::BufferDescriptor {
                label: Some("Voxlets probe"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let shader = d.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets depth boundary"),
            source: w::ShaderSource::Wgsl(
                r#"
@group(0) @binding(0) var depth:texture_depth_2d;
@group(0) @binding(1) var color:texture_2d<u32>;
@group(0) @binding(2) var<storage,read_write> scratch:array<u32>;
@compute @workgroup_size(1)
fn boundary(){
    scratch[0]+=bitcast<u32>(textureLoad(depth,vec2i(0),0))+textureLoad(color,vec2i(0),0).x;
}"#
                .into(),
            ),
        });
        let marker = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("Voxlets depth boundary"),
            layout: None,
            module: &shader,
            entry_point: Some("boundary"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            query: d.create_query_set(&w::QuerySetDescriptor {
                label: Some("Voxlets passes"),
                ty: w::QueryType::Timestamp,
                count: 20,
            }),
            marker,
            scratch: buffer(4, U::STORAGE),
            resolve: buffer(256 + 32, U::QUERY_RESOLVE | U::COPY_SRC),
            read: buffer(160, U::MAP_READ | U::COPY_DST),
        })
    }
    pub(crate) fn stamp(&self, i: u32) -> w::RenderPassTimestampWrites<'_> {
        w::RenderPassTimestampWrites {
            query_set: &self.query,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        }
    }
    // Metal supports pass boundaries on this device. Read the camera target
    // and both versions of the depth snapshot to order the two markers.
    pub(crate) fn boundary(
        &self,
        d: &w::Device,
        e: &mut w::CommandEncoder,
        pre: &ViewPrepassTextures,
        i: u32,
    ) {
        let group = d.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &self.marker.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(pre.depth_only_view().unwrap()),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(pre.deferred_view().unwrap()),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: self.scratch.as_entire_binding(),
                },
            ],
        });
        let mut pass = e.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets copy boundary"),
            timestamp_writes: Some(w::ComputePassTimestampWrites {
                query_set: &self.query,
                beginning_of_pass_write_index: Some(i),
                end_of_pass_write_index: Some(i + 1),
            }),
        });
        pass.set_pipeline(&self.marker);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    pub(crate) fn mask_stamp(&self, slot: u32) -> w::ComputePassTimestampWrites<'_> {
        let i = 12 + 2 * slot;
        w::ComputePassTimestampWrites {
            query_set: &self.query,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        }
    }
    pub(crate) fn finish(&self, e: &mut w::CommandEncoder, shadows: u32, extra: [bool; 4]) {
        e.resolve_query_set(&self.query, 4..10, &self.resolve, 0);
        e.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, 48);
        // Preserve the offsets in existing pass reports. Pair 5 is reserved.
        e.clear_buffer(&self.read, 48, None);
        if shadows > 0 {
            e.resolve_query_set(&self.query, 0..shadows * 2, &self.resolve, 256);
            e.copy_buffer_to_buffer(&self.resolve, 256, &self.read, 48, 16 * shadows as u64);
        }
        for (slot, used) in extra.into_iter().enumerate() {
            if used {
                let i = 12 + 2 * slot as u32;
                e.resolve_query_set(&self.query, i..i + 2, &self.resolve, 0);
                e.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 96 + 16 * slot as u64, 16);
            }
        }
    }
    /// Twenty native-endian u64 ticks. Camera (resolve if split), two depth
    /// copy boundaries, two shadow pairs, one reserved pair, visibility and three
    /// mask builds (camera and first two lights). Unused pairs are zero.
    pub fn readback(&self) -> &w::Buffer {
        &self.read
    }
}

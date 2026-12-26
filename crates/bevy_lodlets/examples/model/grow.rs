//! Generates a tree with a compute shader and keeps its triangles on the GPU for baking.
use super::sample::LEAF;
use anyhow::{Result, ensure};
use bevy::prelude::*;
use lodlets::{Material, ModelConfig, TagPolicy, Use, Vertex, VoxletSettings};
use lodlets_wgpu::{
    GeneratedMesh, GeneratedModel, GeneratedPlacement, Region, TriangleCount, TriangleMaterial,
};
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

/// Buffer capacity in triangles. The shader writes the actual count separately.
const MOST: u32 = 16_384;

/// Keeps wood as meshlets and lets leaves switch to voxels with distance.
pub fn config() -> ModelConfig {
    let wood = TagPolicy {
        lod: Some(Use::Meshlets.into()),
        ..default()
    };
    let leaves = TagPolicy {
        lod: Some(Use::Both.into()),
        keep_area: Some(0.8),
        ..default()
    };
    ModelConfig {
        voxlets: VoxletSettings {
            edges: vec![0.025, 0.05, 0.1, 0.2],
            ..default()
        },
        tags: [("Wood".into(), wood), ("Leaf".into(), leaves)].into(),
        ..default()
    }
}

/// Submit the tree generator on the device's queue. The returned model can be imported
/// on that queue without waiting. Returns an error if the GPU refuses the submission.
pub fn tree(device: &w::Device, queue: &w::Queue) -> Result<GeneratedModel> {
    let buffer = |label, size| {
        device.create_buffer(&w::BufferDescriptor {
            label: Some(label),
            size,
            usage: U::STORAGE,
            mapped_at_creation: false,
        })
    };
    let vertices = buffer(
        "tree vertices",
        3 * u64::from(MOST) * size_of::<Vertex>() as u64,
    );
    let materials = buffer("tree materials", 4 * u64::from(MOST));
    let count = buffer("tree triangle count", 4);

    let module = device.create_shader_module(w::include_wgsl!("grow.wgsl"));
    let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: Some("grow a tree"),
        layout: None,
        module: &module,
        entry_point: Some("grow"),
        compilation_options: default(),
        cache: None,
    });
    let entries = [&vertices, &materials, &count].into_iter().enumerate();
    let entries: Vec<_> = entries
        .map(|(i, buffer)| w::BindGroupEntry {
            binding: i as u32,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let bindings = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("grow a tree"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&default());
    let mut pass = encoder.begin_compute_pass(&default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bindings, &[]);
    pass.dispatch_workgroups(1, 1, 1);
    drop(pass);
    let submitted = queue.submit([encoder.finish()]);
    ensure!(submitted.is_some(), "the GPU refused to grow the tree");

    // Upload the sample leaf image. A shader could also supply this texture.
    let leaf = device.create_texture_with_data(
        queue,
        &w::TextureDescriptor {
            label: Some("leaf"),
            size: w::Extent3d {
                width: LEAF,
                height: LEAF,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba8UnormSrgb,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        default(),
        super::sample::leaf().as_flattened(),
    );

    Ok(GeneratedModel {
        // This order must match the shader's material indices, wood first and leaves second.
        materials: vec![
            Material {
                tag: Some("Wood".into()),
                color: Vec4::new(0.16, 0.1, 0.06, 1.),
                ..default()
            },
            Material {
                tag: Some("Leaf".into()),
                color_texture: Some(0),
                cutoff: Some(0.5),
                double_sided: true,
                ..default()
            },
        ],
        textures: vec![leaf.create_view(&default())],
        meshes: vec![GeneratedMesh {
            name: Some("Tree".into()),
            vertices: vertices.into(),
            colors: None,
            vertex_count: 3 * MOST,
            indices: None,
            triangles: TriangleCount::OnGpu {
                count: Region::from(count),
                corners: false,
                capacity: MOST,
            },
            material: TriangleMaterial::PerTriangle(materials.into()),
        }],
        placements: vec![GeneratedPlacement {
            mesh: 0,
            transform: Mat4::IDENTITY,
            color: None,
            name: None,
            tag: None,
        }],
    })
}

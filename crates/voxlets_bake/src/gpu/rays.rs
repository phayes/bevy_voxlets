//! Prepares meshes and their placements so the GPU can find where rays hit them.
use super::*;
use wgpu::{AccelerationStructureFlags, AccelerationStructureGeometryFlags};

/// A 24-bit index can identify this many placements or triangles.
const MAX_ID: usize = 1 << 24;

/// Checks that the device has ray queries enabled and room for a scene and its meshes.
pub(super) fn supported(device: &w::Device) -> bool {
    let limits = device.limits();
    device
        .features()
        .contains(w::Features::EXPERIMENTAL_RAY_QUERY)
        && limits.max_acceleration_structures_per_shader_stage > 0
        && limits.max_blas_geometry_count > 0
}

/// Builds a scene for ray queries. Pass a buffer containing `source.vertices`
/// with `BLAS_INPUT` enabled. Returns `None` if the scene exceeds ray tracing limits,
/// and an error if the GPU rejects the build.
pub(super) fn build(
    device: &w::Device,
    queue: &w::Queue,
    source: &Prepared,
    vertices: &w::Buffer,
) -> Result<Option<w::Tlas>> {
    let limits = device.limits();
    let index_bytes = source.faces.len() as u64 * 12;
    let largest = source.meshes.iter().map(|m| m.len()).max().unwrap_or(0);
    if source.meshes.iter().any(|m| m.is_empty())
        || largest == 0
        || source.instances.len() > MAX_ID.min(limits.max_tlas_instance_count as usize)
        || source.faces.len() > MAX_ID
        || largest > limits.max_blas_primitive_count as usize
        || index_bytes > limits.max_buffer_size
    {
        return Ok(None);
    }

    // Each mesh counts from its first vertex in the shared buffer.
    let mut indices = Vec::<[u32; 3]>::with_capacity(source.faces.len());
    let mut sizes = Vec::with_capacity(source.meshes.len());
    for mesh in &source.meshes {
        let faces = &source.faces[mesh.start as usize..mesh.end as usize];
        let corners = || faces.iter().flat_map(|f| &f[..3]);
        let first = *corners().min().unwrap();
        let last = *corners().max().unwrap();
        indices.extend(
            faces
                .iter()
                .map(|&[a, b, c, _]| [a, b, c].map(|v| v - first)),
        );
        // All triangles in a mesh share one material, so checking the first is enough.
        let flags = if solid(source, faces[0][3]) {
            AccelerationStructureGeometryFlags::OPAQUE
        } else {
            AccelerationStructureGeometryFlags::empty()
        };
        let size = w::BlasTriangleGeometrySizeDescriptor {
            vertex_format: w::VertexFormat::Float32x3,
            vertex_count: last - first + 1,
            index_format: Some(w::IndexFormat::Uint32),
            index_count: Some(3 * faces.len() as u32),
            flags,
        };
        sizes.push((first, size));
    }
    let indices = filled(device, queue, bytemuck::cast_slice(&indices), U::BLAS_INPUT);

    let shapes: Vec<_> = sizes
        .iter()
        .map(|(_, size)| {
            device.create_blas(
                &w::CreateBlasDescriptor {
                    label: Some("Voxlets bake mesh"),
                    flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: w::AccelerationStructureUpdateMode::Build,
                },
                w::BlasGeometrySizeDescriptors::Triangles {
                    descriptors: vec![size.clone()],
                },
            )
        })
        .collect();
    let builds: Vec<_> = shapes
        .iter()
        .zip(&sizes)
        .zip(&source.meshes)
        .map(|((blas, (first, size)), mesh)| w::BlasBuildEntry {
            blas,
            geometry: w::BlasGeometries::TriangleGeometries(vec![w::BlasTriangleGeometry {
                size,
                vertex_buffer: vertices,
                first_vertex: *first,
                vertex_stride: size_of::<Vertex>() as u64,
                index_buffer: Some(&indices),
                first_index: Some(3 * mesh.start),
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        })
        .collect();

    // Keep placement order so the shader can look up each instance. Store the
    // mesh's first face index so the shader can find the hit in the shared face list.
    let mut scene = device.create_tlas(&w::CreateTlasDescriptor {
        label: Some("Voxlets bake scene"),
        max_instances: source.instances.len() as u32,
        flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: w::AccelerationStructureUpdateMode::Build,
    });
    for (i, &(mesh, transform)) in source.placed.iter().enumerate() {
        let transform = transform.transpose().to_cols_array();
        scene[i] = Some(w::TlasInstance::new(
            &shapes[mesh as usize],
            transform[..12].try_into().unwrap(),
            source.meshes[mesh as usize].start,
            255,
            0,
            w::AccelerationStructureInstanceFlags::empty(),
        ));
    }

    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.build_acceleration_structures(&builds, [&scene]);
    ensure!(
        queue.submit([encoder.finish()]).is_some(),
        "the GPU rejected the ray tracing build"
    );
    Ok(Some(scene))
}

/// Returns whether every hit counts, from either side and anywhere on the texture.
fn solid(source: &Prepared, surface: u32) -> bool {
    let s = &source.surfaces[surface as usize];
    let start = s.base as usize;
    let texels = &source.texels[start..start + (s.width * s.height) as usize];
    s.flags & 1 != 0 && texels.iter().all(|t| t.rgba.w >= s.cutoff)
}

//! Prepares meshes and their placements so the GPU can find where rays hit them.
use super::*;
use crate::accel::{Placed, Shape};
use scene::{Finish, Part};
use wgpu::{AccelerationStructureFlags, AccelerationStructureGeometryFlags};

/// A 24-bit index can identify this many placements or triangles.
const MAX_ID: u64 = 1 << 24;
/// The most triangles to build in one submission where meshes can be built separately,
/// unless a single mesh has more. An Apple M1 Max builds 10,000 to 20,000 in a millisecond.
const MOST_BUILT: usize = 250_000;

/// Checks that the device has ray queries enabled and room for a scene and its meshes.
pub(super) fn supported(device: &w::Device) -> bool {
    let limits = device.limits();
    device
        .features()
        .contains(w::Features::EXPERIMENTAL_RAY_QUERY)
        && limits.max_acceleration_structures_per_shader_stage > 0
        && limits.max_blas_geometry_count > 0
}

/// Plans building a scene for ray queries. The buffers hold vertices, then vertex
/// numbers counted from each shape's first vertex, and need `BLAS_INPUT` usage.
///
/// Returns the scene and the parts to submit in order, or `None` if the scene exceeds ray
/// tracing limits. A mesh can't be split, so a very large one keeps the GPU busy for a while.
pub(super) fn plan(
    device: &w::Device,
    shapes: &[Shape],
    placed: &Placed,
    finishes: &[Finish],
    [vertices, indices]: [&w::Buffer; 2],
) -> Option<(w::Tlas, Vec<Part>)> {
    let limits = device.limits();
    let triangles = shapes.last().map_or(0, |s| s.faces.end);
    let largest = shapes.iter().map(|s| s.faces.len()).max().unwrap_or(0);
    if placed.copies.len() as u64 > MAX_ID.min(limits.max_tlas_instance_count.into())
        || u64::from(triangles) > MAX_ID
        || largest as u64 > u64::from(limits.max_blas_primitive_count)
    {
        return None;
    }

    let sizes: Vec<_> = shapes
        .iter()
        .map(|shape| w::BlasTriangleGeometrySizeDescriptor {
            vertex_format: w::VertexFormat::Float32x3,
            vertex_count: shape.vertices.len() as u32,
            index_format: Some(w::IndexFormat::Uint32),
            index_count: Some(3 * shape.faces.len() as u32),
            flags: if finishes[shape.surface as usize].solid {
                AccelerationStructureGeometryFlags::OPAQUE
            } else {
                AccelerationStructureGeometryFlags::empty()
            },
        })
        .collect();
    let meshes: Vec<_> = sizes
        .iter()
        .map(|size| {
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

    // Build as many meshes at once as the budget allows, and the scene with the last ones.
    // On Metal, wgpu neither loads nor waits for meshes that were built in an earlier
    // submission, so build everything in one call there.
    let most = match device.adapter_info().backend {
        w::Backend::Metal => usize::MAX,
        _ => MOST_BUILT,
    };
    let mut parts: Vec<Part> = vec![];
    let mut start = 0;
    while start < shapes.len() {
        let mut end = start + 1;
        let mut built = shapes[start].faces.len();
        while end < shapes.len() && built + shapes[end].faces.len() <= most {
            built += shapes[end].faces.len();
            end += 1;
        }
        let batch: Vec<_> = (start..end)
            .map(|i| (meshes[i].clone(), sizes[i].clone(), shapes[i].clone()))
            .collect();
        let (vertices, indices) = (vertices.clone(), indices.clone());
        let last = end == shapes.len();
        parts.push(Box::new(move |scene, encoder| {
            let builds = batch.iter().map(|(blas, size, shape)| w::BlasBuildEntry {
                blas,
                geometry: w::BlasGeometries::TriangleGeometries(vec![w::BlasTriangleGeometry {
                    size,
                    vertex_buffer: &vertices,
                    first_vertex: shape.vertices.start,
                    vertex_stride: size_of::<Vertex>() as u64,
                    index_buffer: Some(&indices),
                    first_index: Some(3 * shape.faces.start),
                    transform_buffer: None,
                    transform_buffer_offset: None,
                }]),
            });
            let scene = scene.rays.as_ref().filter(|_| last);
            encoder.build_acceleration_structures(&builds.collect::<Vec<_>>(), scene);
        }));
        start = end;
    }

    // Keep placement order so the shader can look up each instance. Store the
    // mesh's first face index so the shader can find the hit in the shared face list.
    let mut scene = device.create_tlas(&w::CreateTlasDescriptor {
        label: Some("Voxlets bake scene"),
        max_instances: placed.copies.len() as u32,
        flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: w::AccelerationStructureUpdateMode::Build,
    });
    for (i, &(shape, transform)) in placed.copies.iter().enumerate() {
        let transform = transform.transpose().to_cols_array();
        scene[i] = Some(w::TlasInstance::new(
            &meshes[shape as usize],
            transform[..12].try_into().unwrap(),
            shapes[shape as usize].faces.start,
            255,
            0,
            w::AccelerationStructureInstanceFlags::empty(),
        ));
    }
    Some((scene, parts))
}

//! Optional API correctness check. Does not time or replace the renderer.
use anyhow::{Result, ensure};
use bevy::{
    prelude::{UVec3, Vec3, World},
    render::renderer::{RenderAdapter, RenderDevice, RenderQueue},
};
use bevy_voxlets::{Fit, Level, Voxels};
use std::{fs, path::Path};
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

fn reference(level: &Level, x: u32, y: u32, clipped: bool) -> f32 {
    let grid = level.grid();
    let end = if clipped { grid.dims.z / 2 } else { 0 };
    for z in (end..grid.dims.z).rev() {
        let cell = UVec3::new(x, y, z);
        let rate = level.rate(cell, Vec3::NEG_Z);
        let seed = grid.index(cell);
        let state = seed.wrapping_mul(747796405).wrapping_add(2891336453);
        let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
        let draw = ((((word >> 22) ^ word) >> 9) as f32 + 0.5) / 8388608.;
        let tau = -(1. - draw).ln();
        if tau < rate * grid.edge {
            return (grid.dims.z - z) as f32 + tau / (rate * grid.edge);
        }
    }
    0.
}

pub fn check(world: &World, folder: &Path) -> Result<()> {
    let adapter = world.resource::<RenderAdapter>();
    let d = world.resource::<RenderDevice>().wgpu_device();
    let q = world.resource::<RenderQueue>();
    let info = adapter.get_info();
    let feature = w::Features::EXPERIMENTAL_RAY_QUERY;
    println!(
        "{} {:?}, query advertised={} enabled={}",
        info.name,
        info.backend,
        adapter.features().contains(feature),
        d.features().contains(feature)
    );
    ensure!(
        d.features().contains(feature),
        "This Bevy device has no ray queries enabled. Regular forest modes remain available."
    );
    let shader = d.create_shader_module(w::ShaderModuleDescriptor {
        label: Some("Voxel block query"),
        source: w::ShaderSource::Wgsl(include_str!("regions.wgsl").into()),
    });
    let pipeline = d.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: Some("Voxel block query"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    for name in ["linden", "pine"] {
        let field = Voxels::decode(&fs::read(folder.join(format!("{name}.voxlets")))?)?;
        let level = &field.levels()[0];
        let grid = level.grid();
        ensure!(
            level.fit() == Fit::Scalar && level.occupied() > 0,
            "expected scalar forest bake"
        );
        let mut ids = Vec::new();
        let mut bounds = Vec::new();
        for block in 0..grid.cells() / 64 {
            let h = (3 * block) as usize;
            if level.words()[h] | level.words()[h + 1] == 0 {
                continue;
            }
            ids.push(block);
            let c = grid.coords(block * 64).as_vec3();
            bounds.extend(c.to_array());
            bounds.extend((c + 4.).to_array());
        }
        let init = |contents: &[u8], usage| {
            d.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("Query input"),
                contents,
                usage,
            })
        };
        let boxes = init(bytemuck::cast_slice(&bounds), U::BLAS_INPUT);
        let mapping = init(bytemuck::cast_slice(&ids), U::STORAGE);
        let mut words = grid.dims.to_array().to_vec();
        words.push(grid.edge.to_bits());
        words.extend(level.words());
        let records = init(bytemuck::cast_slice(&words), U::STORAGE);
        let size = w::BlasAABBGeometrySizeDescriptor {
            primitive_count: ids.len() as u32,
            flags: w::AccelerationStructureGeometryFlags::empty(),
        };
        let flags = w::AccelerationStructureFlags::PREFER_FAST_TRACE;
        let update_mode = w::AccelerationStructureUpdateMode::Build;
        let blas = d.create_blas(
            &w::CreateBlasDescriptor {
                label: Some("Occupied 4x4x4 blocks"),
                flags,
                update_mode,
            },
            w::BlasGeometrySizeDescriptors::AABBs {
                descriptors: vec![size.clone()],
            },
        );
        let mut tlas = d.create_tlas(&w::CreateTlasDescriptor {
            label: Some("Single crown"),
            flags,
            update_mode,
            max_instances: 1,
        });
        tlas[0] = Some(w::TlasInstance::new(
            &blas,
            [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.],
            0,
            255,
            0,
            w::AccelerationStructureInstanceFlags::empty(),
        ));
        let mut encoder = d.create_command_encoder(&Default::default());
        encoder.build_acceleration_structures(
            [&w::BlasBuildEntry {
                blas: &blas,
                geometry: w::BlasGeometries::AabbGeometries(vec![w::BlasAabbGeometry {
                    size: &size,
                    stride: 24,
                    aabb_buffer: &boxes,
                    primitive_offset: 0,
                }]),
            }],
            [&tlas],
        );
        let [width, height, _] = grid.dims.to_array();
        let bytes = u64::from(width) * u64::from(height) * 8;
        let buffer = |usage| {
            d.create_buffer(&w::BufferDescriptor {
                label: Some("Query depths"),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let depths = buffer(U::STORAGE | U::COPY_SRC);
        let staging = buffer(U::MAP_READ | U::COPY_DST);
        let group = d.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: tlas.as_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: mapping.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: records.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: depths.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 2);
        }
        encoder.copy_buffer_to_buffer(&depths, 0, &staging, 0, bytes);
        q.submit([encoder.finish()]);
        let data = super::measure::read(d, &staging)?;
        let mut hits = [0; 2];
        let mut max_error = 0f32;
        for (i, b) in data.as_chunks::<4>().0.iter().enumerate() {
            let i = i as u32;
            let k = (i / (width * height)) as usize;
            let actual = f32::from_ne_bytes(*b);
            let expected = reference(level, i % width, (i / width) % height, k == 1);
            let error = (actual - expected).abs();
            ensure!(
                error < 0.001 && (actual == 0.) == (expected == 0.),
                "{name} ray {i}: {actual} vs {expected}"
            );
            max_error = max_error.max(error);
            hits[k] += u32::from(actual > 0.);
        }
        ensure!(hits[0] > hits[1] && hits[1] > 0);
        println!(
            "{name} | {} blocks | {} rays | {} full hits | {} clipped hits | peak error {max_error} cells",
            ids.len(),
            bytes / 4,
            hits[0],
            hits[1]
        );
    }
    Ok(())
}

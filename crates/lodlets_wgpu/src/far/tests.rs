use super::*;
use wgpu::util::DeviceExt;

#[test]
fn proxy_shaders_validate() {
    for text in [
        BAKE,
        DRAW,
        paint::PAINT,
        vertices::SOURCE,
        include_str!(concat!(env!("OUT_DIR"), "/reserve.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/reserve_subgroups.wgsl")),
        include_str!(concat!(env!("OUT_DIR"), "/paint_reference.wgsl")),
    ] {
        let m = naga::front::wgsl::parse_str(text)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::MULTISAMPLED_SHADING
                | naga::valid::Capabilities::LINEAR_INTERPOLATION
                | naga::valid::Capabilities::SUBGROUP,
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
    }
    assert_eq!(size_of::<Grid>(), 208);
    assert_eq!(size_of::<Camera>(), 192);
}

use crate::voxels::{
    Fit, Level, Voxels,
    encoding::{Encoding, Profile},
};
const SIZE: u32 = 16;

/// Opens the default GPU with the supported subset of `optional`. Set `WGPU_BACKEND`
/// to choose the graphics API and `WGPU_ADAPTER_NAME` to request a particular GPU.
/// Returns an error if the adapter or device cannot be opened.
fn open_gpu(optional: w::Features) -> Result<(w::Device, w::Queue)> {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = pollster::block_on(w::util::initialize_adapter_from_env_or_default(
        &instance, None,
    ))?;
    eprintln!("{:?}", adapter.get_info());
    let descriptor = w::DeviceDescriptor {
        required_features: adapter.features() & optional,
        ..Default::default()
    };
    Ok(pollster::block_on(adapter.request_device(&descriptor))?)
}

fn snapshot(
    d: &w::Device,
    mesh: &Mesh,
    samples: u32,
    e: &mut w::CommandEncoder,
    depth_clear: f32,
) -> w::Buffer {
    let extent = w::Extent3d {
        width: SIZE,
        height: SIZE,
        depth_or_array_layers: 1,
    };
    let texture = |format, usage, sample_count| {
        d.create_texture(&w::TextureDescriptor {
            label: None,
            size: extent,
            mip_level_count: 1,
            sample_count,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let output = texture(w::TextureFormat::Rgba8Unorm, w::TextureUsages::COPY_SRC, 1);
    let final_view = output.create_view(&Default::default());
    let msaa = (samples > 1).then(|| {
        texture(
            w::TextureFormat::Rgba8Unorm,
            w::TextureUsages::empty(),
            samples,
        )
        .create_view(&Default::default())
    });
    let depth = texture(
        w::TextureFormat::Depth32Float,
        w::TextureUsages::empty(),
        samples,
    );
    {
        let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: msaa.as_ref().unwrap_or(&final_view),
                depth_slice: None,
                resolve_target: msaa.as_ref().map(|_| &final_view),
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::TRANSPARENT),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &depth.create_view(&Default::default()),
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Clear(depth_clear),
                    store: w::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        mesh.draw(&mut pass);
    }
    let read = d.create_buffer(&w::BufferDescriptor {
        label: None,
        size: 256 * u64::from(SIZE + 1),
        mapped_at_creation: false,
        usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
    });
    e.copy_buffer_to_buffer(&mesh.control, 0, &read, 0, 64);
    e.copy_texture_to_buffer(
        output.as_image_copy(),
        w::TexelCopyBufferInfo {
            buffer: &read,
            layout: w::TexelCopyBufferLayout {
                offset: 256,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        extent,
    );
    read
}
fn readback(
    d: &w::Device,
    q: &w::Queue,
    e: w::CommandEncoder,
    read: w::Buffer,
) -> Result<([u32; 16], Vec<[u8; 4]>)> {
    q.submit([e.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..)
        .map_async(w::MapMode::Read, move |r| tx.send(r).unwrap());
    d.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    let mapped = read.slice(..).get_mapped_range()?;
    let counts = bytemuck::pod_read_unaligned(&mapped[..64]);
    let rgba = mapped[256..]
        .as_chunks::<256>()
        .0
        .iter()
        .flat_map(|row| row[..SIZE as usize * 4].as_chunks::<4>().0.iter().copied())
        .collect();
    Ok((counts, rgba))
}

fn resident(d: &w::Device, packed: bool, gap: bool) -> Result<[w::Buffer; 3]> {
    let level = |size: u32, edge: f32, rgb: u32, cut: bool| {
        let grid = crate::voxels::Grid {
            lower: Vec3::ZERO,
            edge,
            dims: UVec3::splat(size),
        };
        Level::pack(
            grid,
            Fit::Scalar,
            (0..grid.cells())
                .filter(|&i| !cut || matches!(grid.coords(i).z, 0 | 3))
                .map(|i| (i, [rgb, 0x3c00, 0x3c000000, 0x3c000000, 32f32.to_bits(), 0])),
        )
    };
    let fine = level(8, 0.5, 0xff00, false)?;
    let coarse = level(4, 1., 0xff, gap)?;
    let asset = Voxels::new([0; 16], vec![fine, coarse])?;
    let mut words = Vec::new();
    let mut levels = vec![1u32, 2];
    let profile = Profile::new(&asset);
    for (i, l) in asset.levels().iter().enumerate() {
        levels.extend([words.len() as u32, i as u32]);
        if packed {
            words.extend_from_slice(&profile.plan(l, Encoding::Compact).encode(l));
        } else {
            words.extend_from_slice(l.words());
        }
    }
    let mut item = [0u32; 64];
    item[..16].copy_from_slice(&Mat4::IDENTITY.to_cols_array().map(f32::to_bits));
    item.copy_within(..16, 16);
    item[55] = 0.5f32.to_bits();
    item[56..59].fill(8);
    item[60] = 23;
    let upload = |bytes: &[u32]| {
        d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            usage: w::BufferUsages::STORAGE,
            contents: bytemuck::cast_slice(bytes),
        })
    };
    Ok([upload(&item), upload(&words), upload(&levels)])
}

#[test]
#[ignore = "native GPU correctness only"]
fn resident_pipeline() -> Result<()> {
    let (d, q) = open_gpu(w::Features::empty())?;
    let tile = Tile {
        world_from_tile: Mat4::IDENTITY,
        extent: Vec3::splat(4.),
        cells: UVec3::splat(4),
        first: 0,
        count: 1,
        seed: 73,
        fade: 0xffff0000,
    };
    let settings = Quality {
        chart_side: 2,
        bin_capacity: 1,
        quad_budget: 256,
        threshold: 0.01,
        pixels_per_unit: 4.,
        max_patch_error: 0.01,
    };
    let view = View {
        clip_from_world: Mat4::from_cols(
            Vec4::X * 0.5,
            Vec4::Y * 0.5,
            Vec4::Z * (-0.2),
            Vec4::new(-1., -1., 0.9, 1.),
        ),
        viewport: Vec4::new(0., 0., SIZE as f32, SIZE as f32),
        toward_sun: Vec3::Z,
        ambient: 1.,
        phase: 0,
        pixel_shift: 0,
    };
    let target = Target {
        color: w::TextureFormat::Rgba8Unorm,
        depth: w::TextureFormat::Depth32Float,
        reverse_z: false,
        samples: 1,
    };
    for packed in [false, true] {
        let renderer = Renderer::new(&d, target, packed, view)?;
        // Skip the indirect draw if any child is missing from this generation.
        let [instances, blocks, levels] = resident(&d, packed, false)?;
        let missing = d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            usage: w::BufferUsages::STORAGE,
            contents: bytemuck::cast_slice(&[0u32; 2]),
        });
        for absent in [false, true] {
            let input = Resident {
                instances: &instances,
                blocks: &blocks,
                levels: if absent { &missing } else { &levels },
            };
            // The off-centre box has curved patches. At this magnification,
            // simplification must preserve their shape.
            let mut job = renderer.start(
                &d,
                input,
                Tile {
                    cells: UVec3::splat(8),
                    extent: Vec3::splat(8.),
                    ..tile
                },
                Quality {
                    pixels_per_unit: 128.,
                    max_patch_error: 0.,
                    ..settings
                },
            )?;
            let mut e = d.create_command_encoder(&Default::default());
            while job.advance(&mut e) != Stage::Simplified {}
            let mesh = job.finish();
            let read = snapshot(&d, &mesh, 1, &mut e, 1.);
            let (c, p) = readback(&d, &q, e, read)?;
            if absent {
                assert_eq!((c[1], c[6]), (0, 2));
                assert!(p.iter().all(|p| p[3] == 0));
            } else {
                assert_eq!(c[1], 1);
                assert!(
                    c[7] < 6 && c[0] > 288,
                    "curved patches need their original triangles: {c:?}"
                );
            }
        }
        for (gap, overflow) in [(false, false), (true, false), (false, true)] {
            renderer.set_view(&q, view)?;
            let [instances, blocks, levels] = resident(&d, packed, gap)?;
            let input = Resident {
                instances: &instances,
                blocks: &blocks,
                levels: &levels,
            };
            let mut job = renderer.start(
                &d,
                input,
                tile,
                Quality {
                    quad_budget: if overflow { 1 } else { 256 },
                    ..settings
                },
            )?;
            for stage in [
                Stage::Binned,
                Stage::Support,
                Stage::Charts,
                Stage::Nets,
                Stage::Simplified,
            ] {
                let mut e = d.create_command_encoder(&Default::default());
                assert_eq!(job.advance(&mut e), stage);
                let read = snapshot(&d, job.mesh(), 1, &mut e, 1.);
                let (counts, pixels) = readback(&d, &q, e, read)?;
                let net = matches!(stage, Stage::Nets | Stage::Simplified) && !overflow;
                assert_eq!(counts[1], u32::from(net), "{counts:?}");
                if !net {
                    assert_eq!(counts[0], 0);
                    assert!(pixels.iter().all(|p| p[3] == 0));
                    if overflow && stage == Stage::Simplified {
                        assert_eq!(counts[6], 1);
                    }
                    continue;
                }
                if !gap {
                    assert_eq!(counts[5], 96);
                    assert_eq!(
                        counts[0],
                        if stage == Stage::Nets { 576 } else { 288 },
                        "{counts:?}"
                    );
                }
                for (i, pixel) in pixels.iter().enumerate() {
                    assert_eq!(
                        *pixel,
                        [255, 0, 0, 255],
                        "green would indicate a fine mip read. {packed} {gap} {overflow} {stage:?} pixel {i} {counts:?}"
                    );
                }
            }
            if gap {
                let side = View {
                    clip_from_world: view.clip_from_world
                        * Mat4::from_cols(Vec4::Z, Vec4::X, Vec4::Y, Vec4::W),
                    ..view
                };
                renderer.set_view(&q, side)?;
                let mut e = d.create_command_encoder(&Default::default());
                let read = snapshot(&d, job.mesh(), 1, &mut e, 1.);
                let (_, pixels) = readback(&d, &q, e, read)?;
                for (i, p) in pixels.iter().enumerate() {
                    assert_eq!(
                        p[3],
                        if (4..12).contains(&(i / 16)) { 0 } else { 255 },
                        "side gap pixel {i}"
                    );
                }
            }
            job.mesh().set_fade(&q, 0);
            let mut e = d.create_command_encoder(&Default::default());
            let read = snapshot(&d, job.mesh(), 1, &mut e, 1.);
            assert!(readback(&d, &q, e, read)?.1.iter().all(|p| p[3] == 0));
        }
    }
    Ok(())
}

// Two nonuniformly stretched placements have a combined optical depth
// ln(2) through the tile. Force column overflow and use the mirrored frame.
#[test]
#[ignore = "native GPU correctness only"]
fn scaled_coverage_and_opaque_reverse_depth() -> Result<()> {
    let (d, q) = open_gpu(w::Features::empty())?;
    let grid = crate::voxels::Grid {
        lower: Vec3::ZERO,
        edge: 1.,
        dims: UVec3::splat(4),
    };
    let k = std::f32::consts::LN_2 * 0.25;
    let level = Level::pack(
        grid,
        Fit::Scalar,
        (0..64).map(|i| (i, [0xff, 0x3c00, 0x3c000000, 0x3c000000, k.to_bits(), 0])),
    )?;
    let asset = Voxels::new([1; 16], vec![level])?;
    let level = &asset.levels()[0];
    let data = Profile::new(&asset)
        .plan(level, Encoding::Compact)
        .encode(level);
    let upload = |s: &[u32]| {
        d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(s),
            usage: w::BufferUsages::STORAGE,
        })
    };
    let model = Mat4::from_scale(Vec3::new(1., 1., 2.));
    let mut records = [0u32; 128];
    for (i, record) in records.as_chunks_mut::<64>().0.iter_mut().enumerate() {
        record[..16].copy_from_slice(&model.to_cols_array().map(f32::to_bits));
        record[16..32].copy_from_slice(&model.inverse().to_cols_array().map(f32::to_bits));
        record[55] = 1f32.to_bits();
        record[56..59].fill(4);
        record[60] = 13 + i as u32;
    }
    let input = Resident {
        instances: &upload(&records),
        blocks: &upload(&data),
        levels: &upload(&[2, 1, 2, 1, 0, 0]),
    };
    let tile = Tile {
        world_from_tile: Mat4::from_cols(-Vec4::X, Vec4::Y, Vec4::Z, Vec4::W + 4. * Vec4::X),
        extent: Vec3::splat(4.),
        cells: UVec3::splat(4),
        first: 0,
        count: 2,
        seed: 101,
        fade: 0xffff0000,
    };
    let config = Quality {
        chart_side: 2,
        bin_capacity: 1,
        quad_budget: 256,
        threshold: 0.01,
        pixels_per_unit: 4.,
        max_patch_error: 0.01,
    };
    let view = View {
        clip_from_world: Mat4::from_cols(
            Vec4::X * 0.5,
            Vec4::Y * 0.5,
            Vec4::Z * 0.2,
            Vec4::new(-1., -1., 0.1, 1.),
        ),
        viewport: Vec4::new(0., 0., SIZE as f32, SIZE as f32),
        toward_sun: Vec3::Z,
        ambient: 1.,
        phase: 0,
        pixel_shift: 0,
    };
    let target = Target {
        color: w::TextureFormat::Rgba8Unorm,
        depth: w::TextureFormat::Depth32Float,
        reverse_z: true,
        samples: 4,
    };
    let renderer = Renderer::new(&d, target, true, view)?;
    let mut job = renderer.start(&d, input, tile, config)?;
    // Finish recording and release temporary buffers before the first submission.
    let mut e = d.create_command_encoder(&Default::default());
    while job.advance(&mut e) != Stage::Simplified {}
    let mesh = job.finish();
    let read = snapshot(&d, &mesh, 4, &mut e, 0.);
    let (counts, pixels) = readback(&d, &q, e, read)?;
    assert_eq!(counts[1], 1);
    assert!(
        pixels
            .iter()
            .all(|p| p[0] == p[3] && p[1] == 0 && p[2] == 0)
    );
    assert!(
        pixels.iter().filter(|p| p[3].abs_diff(128) <= 1).count() > 240,
        "{:?}",
        &pixels[..16]
    );
    let mut e = d.create_command_encoder(&Default::default());
    let read = snapshot(&d, &mesh, 4, &mut e, 0.95);
    assert!(readback(&d, &q, e, read)?.1.iter().all(|p| p[3] == 0));
    Ok(())
}

/// Voxels scattered through a grid, with various densities. About a third of the 4x4x4 blocks
/// are empty, some of them next to each other. The rest are about a quarter full.
fn scattered(grid: crate::voxels::Grid, fit: Fit) -> Result<Level> {
    let mut state = 0x2545_f491u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let cells = (0..grid.cells()).filter_map(|i| {
        let [chosen, density] = [next(), next()];
        let own = match fit {
            Fit::Scalar => [(0.1 + (density % 64) as f32 / 16.).to_bits(), 0],
            // A different density along each axis, from 0.5 to 2.
            Fit::Directional => match density % 3 {
                0 => [0x3c00_3800, 0x4000],
                1 => [0x4000_3c00, 0x3800],
                _ => [0x3800_4000, 0x3c00],
            },
        };
        let record = [0xff, 0x3c00, 0x3c00_0000, 0x3c00_0000, own[0], own[1]];
        let block = grid.coords(i) / 4;
        let empty = (block.x + block.y / 2 + block.z) % 3 == 1;
        (!empty && chosen.is_multiple_of(4)).then_some((i, record))
    });
    Ok(Level::pack(grid, fit, cells.collect::<Vec<_>>())?)
}

/// How much of the light along a ray some placed voxels stop. Looks at every voxel.
fn opacity(placed: &[(Level, Mat4)], origin: Vec3, direction: Vec3, length: f64) -> f64 {
    let mut depth = 0.;
    for (level, transform) in placed {
        let grid = level.grid();
        let inverse = transform.as_dmat4().inverse();
        let start = inverse.transform_point3(origin.as_dvec3());
        let along = inverse.transform_vector3(direction.as_dvec3());
        for cell in level.occupied_cells() {
            // Clip the ray to the voxel.
            let low = grid.lower.as_dvec3() + cell.as_dvec3() * f64::from(grid.edge);
            let [a, b] = [low, low + f64::from(grid.edge)].map(|face| (face - start) / along);
            let from = a.min(b).max_element().max(0.);
            let to = a.max(b).min_element().min(length);
            if from < to {
                let speed = along.length();
                let rate = level.rate(cell, (along / speed).as_vec3());
                depth += (to - from) * speed * f64::from(rate);
            }
        }
    }
    1. - f64::exp(-depth)
}

// The resident buffer holds *only* the coarsest levels while the placement
// descriptors deliberately keep the original dimensions and edge.
#[test]
#[ignore = "native GPU correctness only"]
fn coarsest_voxels_match_direct_rays() -> Result<()> {
    let mut records = vec![0u32; 128];
    let mut fields = vec![2u32, 1, 3, 1];
    let mut words = Vec::new();
    let mut placed = Vec::new();
    for (i, fit) in [Fit::Scalar, Fit::Directional].into_iter().enumerate() {
        let fine = crate::voxels::Grid {
            lower: Vec3::new(-0.7, 0.3, 1.1),
            edge: 0.11,
            dims: UVec3::new(36, 52, 32),
        };
        let coarse = crate::voxels::cluster_grid(crate::voxels::cluster_grid(fine));
        let level = scattered(coarse, fit)?;
        let centre = (fine.lower + fine.upper()) * 0.5;
        let model = Mat4::from_translation(Vec3::new(5.21 + 5.3 * i as f32, 7.89, 5.83))
            * Mat4::from_rotation_y(0.42 + i as f32)
            * Mat4::from_rotation_z(0.16)
            * Mat4::from_scale(Vec3::new(1.06, 0.94, 1.3))
            * Mat4::from_translation(-centre);
        let row = &mut records[i * 64..(i + 1) * 64];
        row[..16].copy_from_slice(&model.to_cols_array().map(f32::to_bits));
        row[16..32].copy_from_slice(&model.inverse().to_cols_array().map(f32::to_bits));
        row[52..55].copy_from_slice(&fine.lower.to_array().map(f32::to_bits));
        row[55] = fine.edge.to_bits();
        row[56..59].copy_from_slice(&fine.dims.to_array());
        row[59] = level.fit() as u32;
        row[60] = 17 + i as u32;
        fields.extend([words.len() as u32, 2]);
        words.extend_from_slice(level.words());
        placed.push((level, model));
    }
    let (d, q) = open_gpu(w::Features::empty())?;
    let upload = |s: &[u32]| {
        d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(s),
            usage: w::BufferUsages::STORAGE,
        })
    };
    let input = Resident {
        instances: &upload(&records),
        blocks: &upload(&words),
        levels: &upload(&fields),
    };
    let tile = Tile {
        world_from_tile: Mat4::IDENTITY,
        extent: Vec3::new(16., 16., 12.),
        cells: UVec3::splat(8),
        first: 0,
        count: 2,
        seed: 79,
        fade: 0xffff0000,
    };
    let config = Quality {
        chart_side: 2,
        bin_capacity: 4,
        quad_budget: 3072,
        threshold: 0.005,
        pixels_per_unit: 1.,
        max_patch_error: 0.02,
    };
    let view = View {
        clip_from_world: Mat4::from_cols(
            Vec4::X / 8.,
            Vec4::Y / 8.,
            Vec4::Z * (-1. / 16.),
            Vec4::new(-1., -1., 0.9, 1.),
        ),
        viewport: Vec4::new(0., 0., SIZE as f32, SIZE as f32),
        toward_sun: Vec3::Z,
        ambient: 1.,
        phase: 0,
        pixel_shift: 0,
    };
    let target = Target {
        color: w::TextureFormat::Rgba8Unorm,
        depth: w::TextureFormat::Depth32Float,
        reverse_z: false,
        samples: 1,
    };
    let renderer = Renderer::new(&d, target, false, view)?;
    let painter = paint::Painter::new(&d, false);
    let mut e = d.create_command_encoder(&Default::default());
    let mut job = painter.unpainted(
        &d,
        &renderer,
        &mut e,
        tile,
        config,
        input,
        paint::Source::Queue,
        paint::Settings {
            spacing: 1.,
            batch: 4,
            ..Default::default()
        },
    )?;
    // The Z projection is 18 by 18 samples including a one-sample border.
    job.advance(&mut e)?;
    let audit = job.audit(&mut e)?;
    let read = d.create_buffer(&w::BufferDescriptor {
        label: None,
        size: audit.size(),
        mapped_at_creation: false,
        usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
    });
    e.copy_buffer_to_buffer(&audit, 0, &read, 0, audit.size());
    while job.completed_views() < 7 {
        job.advance_batch(&mut e, 4)?;
    }
    let mesh = job.snapshot(&mut e, paint::Fit::Quadratic, false)?;
    let frame = snapshot(&d, &mesh, 1, &mut e, 1.);
    let (counts, rgba) = readback(&d, &q, e, frame)?;
    assert_eq!((counts[1], counts[6]), (1, 0));
    assert!(rgba.iter().any(|p| p[3] > 0));
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..)
        .map_async(w::MapMode::Read, move |r| tx.send(r).unwrap());
    d.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    let pixels = read.slice(..).get_mapped_range()?;
    let measurements: &[[f32; 4]] = bytemuck::cast_slice(&pixels);
    assert_eq!(measurements.len(), 18 * 18);
    let mut hits = 0;
    for y in 0..16 {
        for x in 0..16 {
            let [full, _, _, err] = measurements[x + 1 + 18 * (y + 1)];
            let origin = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, 12.);
            let expected = opacity(&placed, origin, -Vec3::Z, 12.);
            assert!(
                (f64::from(full) - expected).abs() < 0.001,
                "{x},{y} {full} vs {expected}"
            );
            assert!(err < 0.001, "interval error at {x},{y} {err}");
            if full > 0. {
                hits += 1;
            }
        }
    }
    assert!(hits > 0);
    Ok(())
}

// A green finer mip is deliberately present. The only legal paint is
// red from the coarsest level, including the overflow repair path.
#[test]
#[ignore = "native GPU correctness only"]
fn projection_producers_and_progressive_publication() -> Result<()> {
    use paint::{Fit as PaintFit, Painter, Settings, Source};
    let (d, q) = open_gpu(w::Features::SUBGROUP)?;
    let tile = Tile {
        world_from_tile: Mat4::IDENTITY,
        extent: Vec3::splat(4.),
        cells: UVec3::splat(4),
        first: 0,
        count: 1,
        seed: 73,
        fade: 0xffff0000,
    };
    let view = View {
        clip_from_world: Mat4::from_cols(
            Vec4::X * 0.5,
            Vec4::Y * 0.5,
            Vec4::Z * (-0.2),
            Vec4::new(-1., -1., 0.9, 1.),
        ),
        viewport: Vec4::new(0., 0., SIZE as f32, SIZE as f32),
        toward_sun: Vec3::Z,
        ambient: 1.,
        phase: 0,
        pixel_shift: 0,
    };
    let target = Target {
        color: w::TextureFormat::Rgba8Unorm,
        depth: w::TextureFormat::Depth32Float,
        reverse_z: false,
        samples: 1,
    };
    for packed in [false, true] {
        let renderer = Renderer::new(&d, target, packed, view)?;
        let [instances, blocks, levels] = resident(&d, packed, true)?;
        let input = Resident {
            instances: &instances,
            blocks: &blocks,
            levels: &levels,
        };
        use paint::Reservation::*;
        let mut cases = vec![
            (Source::Trace, 64, 1, Atomic),
            (Source::Queue, 64, 1, Atomic),
            (Source::Queue, 1, 1, Atomic),
            (Source::Queue, 64, 1, Workgroup),
            (Source::Queue, 64, 1, Reduce),
            (Source::Bricks, 64, 2, Atomic),
            (Source::Cells, 64, 2, Atomic),
            (Source::Cells, 1, 1, Atomic),
        ];
        if d.features().contains(w::Features::SUBGROUP) {
            cases.extend([
                (Source::Queue, 64, 1, Subgroups),
                (Source::Queue, 64, 1, ReduceSubgroups),
            ]);
        }
        for (source, cap, side, allocation) in cases {
            let painter = Painter::with_reservation(&d, packed, allocation).serial();
            let retry = source == Source::Queue && cap == 1;
            let quality = Quality {
                chart_side: side,
                bin_capacity: 1,
                quad_budget: 256,
                threshold: 0.01,
                pixels_per_unit: 4.,
                max_patch_error: 0.01,
            };
            let mut e = d.create_command_encoder(&Default::default());
            let mut paint = painter.unpainted(
                &d,
                &renderer,
                &mut e,
                tile,
                quality,
                input,
                source,
                Settings {
                    cell_budget: cap,
                    ray_budget: if retry { 1 } else { u32::MAX },
                    batch: 4,
                    bricks_per_bin: 2,
                    ..Default::default()
                },
            )?;
            assert!(paint.snapshot(&mut e, PaintFit::Axes, false).is_err());
            assert!(paint.advance_batch(&mut e, 0).is_err());
            while paint.completed_views() < 3 {
                paint.advance_batch(&mut e, 3 - paint.completed_views())?;
            }
            assert_eq!(paint.completed_views(), 3);
            let preview = paint.snapshot(&mut e, PaintFit::Axes, false)?;
            assert!(paint.snapshot(&mut e, PaintFit::Quadratic, false).is_err());
            assert!(paint.snapshot(&mut e, PaintFit::Axes, true).is_err());
            q.submit([e.finish()]);
            let mut e = d.create_command_encoder(&Default::default());
            while paint.completed_views() < 7 {
                paint.advance_batch(&mut e, 4)?;
            }
            assert_eq!(paint.completed_views(), 7);
            assert!(paint.advance(&mut e).is_err());
            let final_mesh = paint.snapshot(&mut e, PaintFit::Quadratic, false)?;
            assert_eq!(preview.commands(), final_mesh.commands());
            assert_ne!(preview.geometry().material, final_mesh.geometry().material);
            let counters = d.create_buffer(&w::BufferDescriptor {
                label: None,
                size: 256,
                usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            e.copy_buffer_to_buffer(paint.counters(), 0, &counters, 0, 256);
            q.submit([e.finish()]);
            drop(paint);
            for m in [preview, final_mesh] {
                let mut e = d.create_command_encoder(&Default::default());
                let read = snapshot(&d, &m, 1, &mut e, 1.);
                let (cmd, pixels) = readback(&d, &q, e, read)?;
                assert_eq!((cmd[1], cmd[6]), (1, 0));
                assert!(pixels.iter().all(|p| p[1] == 0 && p[2] == 0));
                assert!(pixels.iter().filter(|p| p[0] == 255).count() > 200);
            }
            let (tx, rx) = std::sync::mpsc::channel();
            counters
                .slice(..)
                .map_async(w::MapMode::Read, move |r| tx.send(r).unwrap());
            d.poll(w::PollType::wait_indefinitely())?;
            rx.recv()??;
            let raw = counters.slice(..).get_mapped_range()?;
            let counts: &[u32] = bytemuck::cast_slice(&raw);
            assert_eq!(counts[2] > 0, retry);
            assert_eq!(counts[5], u32::from(source == Source::Cells && cap == 1));
            assert_eq!(counts[6], 0);
            // Looking down Z, each line crosses two non-adjacent sheets.
            assert_eq!(counts[8], 64);
            assert_eq!(counts[11], 128);
        }
    }
    Ok(())
}

#[test]
#[ignore = "native GPU correctness only"]
fn projected_half_transmission_and_empty_lines() -> Result<()> {
    use paint::{Painter, Settings, Source};
    let (d, q) = open_gpu(w::Features::empty())?;
    let tile = Tile {
        world_from_tile: Mat4::IDENTITY,
        extent: Vec3::splat(4.),
        cells: UVec3::splat(4),
        first: 0,
        count: 2,
        seed: 73,
        fade: 0xffff0000,
    };
    let view = View {
        clip_from_world: Mat4::IDENTITY,
        viewport: Vec4::new(0., 0., 16., 16.),
        toward_sun: Vec3::Z,
        ambient: 1.,
        phase: 0,
        pixel_shift: 0,
    };
    let target = Target {
        color: w::TextureFormat::Rgba8Unorm,
        depth: w::TextureFormat::Depth32Float,
        reverse_z: false,
        samples: 1,
    };
    let renderer = Renderer::new(&d, target, false, view)?;
    let painter = Painter::new(&d, false);
    let grid = crate::voxels::Grid {
        lower: Vec3::ZERO,
        edge: 1.,
        dims: UVec3::splat(4),
    };
    let layer = Level::pack(
        grid,
        Fit::Scalar,
        (0..grid.cells())
            .filter(|&j| {
                let p = grid.coords(j);
                p.x < 2 && p.z == 1
            })
            .map(|j| {
                (
                    j,
                    [
                        0xff,
                        0x3c00,
                        0x3c000000,
                        0x3c000000,
                        std::f32::consts::LN_2.to_bits(),
                        0,
                    ],
                )
            }),
    )?;
    let mut row = [0u32; 64];
    row[..16].copy_from_slice(&Mat4::IDENTITY.to_cols_array().map(f32::to_bits));
    row.copy_within(..16, 16);
    row[55] = 1f32.to_bits();
    row[56..59].fill(4);
    let upload = |data: &[u32]| {
        d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            usage: w::BufferUsages::STORAGE,
            contents: bytemuck::cast_slice(data),
        })
    };
    let instances = upload(&row.repeat(2));
    let levels = upload(&[2, 1, 2, 1, 0, 0]);
    let blocks = upload(layer.words());
    let input = Resident {
        instances: &instances,
        blocks: &blocks,
        levels: &levels,
    };
    let quality = Quality {
        chart_side: 2,
        bin_capacity: 2,
        quad_budget: 128,
        threshold: 0.01,
        pixels_per_unit: 4.,
        max_patch_error: 0.01,
    };
    for (source, cap) in [
        (Source::Trace, 8),
        (Source::Queue, 8),
        (Source::Cells, 8),
        (Source::Bricks, 8),
        (Source::Bricks, 1),
    ] {
        let mut e = d.create_command_encoder(&Default::default());
        let mut p = painter.unpainted(
            &d,
            &renderer,
            &mut e,
            tile,
            quality,
            input,
            source,
            Settings {
                cell_budget: 32,
                bricks_per_bin: cap,
                ..Default::default()
            },
        )?;
        p.advance(&mut e)?;
        let audit = p.audit(&mut e)?;
        let buf = d.create_buffer(&w::BufferDescriptor {
            label: None,
            size: audit.size() + 256,
            usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        e.copy_buffer_to_buffer(p.counters(), 0, &buf, 0, 256);
        e.copy_buffer_to_buffer(&audit, 0, &buf, 256, audit.size());
        q.submit([e.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buf.slice(..)
            .map_async(w::MapMode::Read, move |r| tx.send(r).unwrap());
        d.poll(w::PollType::wait_indefinitely())?;
        rx.recv()??;
        let data = buf.slice(..).get_mapped_range()?;
        let stats: &[u32] = bytemuck::cast_slice(&data[..256]);
        assert_eq!(stats[12] > 0, cap == 1);
        let sample: &[[f32; 4]] = bytemuck::cast_slice(&data[256..]);
        // Two overlapping layers each block half the remaining light. They cover
        // half the area, so expect 75% blocked there and 37.5% overall, excluding the border.
        let mut blocked = 0.;
        let mut observed = 0;
        for [full, owned, _, peak] in sample {
            assert!(*full == 0. || (full - 0.75).abs() < 1e-5);
            assert!(*peak < 0.0001, "{source:?} error {peak}");
            if *owned > 0. {
                observed += 1;
            }
            blocked += full;
        }
        assert!(observed > 20);
        assert!((blocked / 64. - 0.375).abs() < 1e-5);
    }
    Ok(())
}

// Bounds must keep every ray that hits material. Two clusters leave a large
// empty gap. Overlapping copies test rotation, uneven scaling, shear and reflection.
#[test]
#[ignore = "native GPU correctness only"]
fn field_bounds_drop_only_empty_rays() -> Result<()> {
    let (d, q) = open_gpu(w::Features::empty())?;
    let grid = crate::voxels::Grid {
        lower: Vec3::new(-4., -4., -4.),
        edge: 0.5,
        dims: UVec3::splat(16),
    };
    let inside = |c: UVec3, lo: UVec3, hi: UVec3| c.cmpge(lo).all() && c.cmplt(hi).all();
    // Distinct colours reveal when a ray samples the wrong cell.
    let field = Level::pack(
        grid,
        Fit::Scalar,
        (0..grid.cells()).filter_map(|i| {
            let c = grid.coords(i);
            let occupied = inside(c, UVec3::new(1, 0, 2), UVec3::new(5, 5, 6))
                || inside(c, UVec3::new(9, 10, 8), UVec3::new(13, 15, 13));
            let rgb = 16 * (c.x | (c.y << 8) | (c.z << 16));
            let cell = [rgb, 0x3c00, 0x3c000000, 0x3c000000, 1.5f32.to_bits(), 0];
            occupied.then_some((i, cell))
        }),
    )?;
    let shear = Mat4::from_cols(Vec4::X, Vec4::new(0.4, 1., -0.3, 0.), Vec4::Z, Vec4::W);
    let models = [
        Mat4::from_translation(Vec3::new(7., 8., 8.))
            * Mat4::from_euler(glam::EulerRot::XYZ, 0.4, 0.9, -0.3)
            * Mat4::from_scale(Vec3::new(1.2, 0.7, 1.)),
        Mat4::from_translation(Vec3::new(8.5, 7.5, 8.)) * shear,
        Mat4::from_translation(Vec3::new(8., 8., 7.))
            * Mat4::from_rotation_y(2.1)
            * Mat4::from_scale(Vec3::new(-1., 1.1, 0.8)),
    ];
    // Far from the world origin, rounding can shift a ray across a box face.
    for offset in [0., 131072.] {
        let shift = Mat4::from_translation(Vec3::new(offset, 0., 0.));
        compare_bounds(&d, &q, &field, &models.map(|m| shift * m), shift)?;
    }

    // Here the centre of column 7 rounds to x = 8, the first cluster's edge.
    // Include column 7 when assigning the cluster to bins or that ray is lost.
    let shift = Mat4::from_translation(Vec3::new(8388608., 0., 0.));
    let model =
        Mat4::from_translation(Vec3::new(15., 8., 8.)) * Mat4::from_scale(Vec3::new(2., 1., 1.));
    compare_bounds(&d, &q, &field, &[shift * model], shift)
}

// Paint the same mesh with and without bounds. Check coverage, first hits
// and sampled materials from both ends of each interval.
fn compare_bounds(
    d: &w::Device,
    q: &w::Queue,
    field: &Level,
    models: &[Mat4],
    world_from_tile: Mat4,
) -> Result<()> {
    use bounds::Shape;
    use paint::{Painter, Settings, Source};
    let grid = field.grid();
    let mut rows = Vec::new();
    for (i, model) in models.iter().enumerate() {
        let mut row = [0u32; 64];
        row[..16].copy_from_slice(&model.to_cols_array().map(f32::to_bits));
        row[16..32].copy_from_slice(&model.inverse().to_cols_array().map(f32::to_bits));
        row[52..55].copy_from_slice(&grid.lower.to_array().map(f32::to_bits));
        row[55] = grid.edge.to_bits();
        row[56..59].copy_from_slice(&grid.dims.to_array());
        row[60] = 11 + i as u32;
        rows.extend(row);
    }
    let upload = |data: &[u32]| {
        d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            usage: w::BufferUsages::STORAGE,
            contents: bytemuck::cast_slice(data),
        })
    };
    let (instances, blocks) = (upload(&rows), upload(field.words()));

    let tile = Tile {
        world_from_tile,
        extent: Vec3::splat(16.),
        cells: UVec3::splat(16),
        first: 0,
        count: models.len() as u32,
        seed: 73,
        fade: 0xffff0000,
    };
    let quality = Quality {
        chart_side: 1,
        bin_capacity: 4,
        quad_budget: 4096,
        threshold: 0.01,
        pixels_per_unit: 2.,
        max_patch_error: 0.01,
    };
    let view = View {
        clip_from_world: Mat4::IDENTITY,
        viewport: Vec4::new(0., 0., 16., 16.),
        toward_sun: Vec3::Z,
        ambient: 1.,
        phase: 0,
        pixel_shift: 0,
    };
    let target = Target {
        color: w::TextureFormat::Rgba8Unorm,
        depth: w::TextureFormat::Depth32Float,
        reverse_z: false,
        samples: 1,
    };
    let renderer = Renderer::new(d, target, false, view)?;
    let painter = Painter::new(d, false);
    let read = |mut e: w::CommandEncoder, sources: &[(&w::Buffer, u64)]| -> Result<Vec<u8>> {
        let size = sources.iter().map(|s| s.1).sum();
        let out = d.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut at = 0;
        for (source, size) in sources {
            e.copy_buffer_to_buffer(source, 0, &out, at, *size);
            at += size;
        }
        q.submit([e.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        out.slice(..)
            .map_async(w::MapMode::Read, move |r| tx.send(r).unwrap());
        d.poll(w::PollType::wait_indefinitely())?;
        rx.recv()??;
        Ok(out.slice(..).get_mapped_range()?.to_vec())
    };
    let with_bounds = |shape: Option<Shape>| {
        let n = models.len();
        let record = shape.map(|s| bounds::record(field, s).unwrap());
        let link = if record.is_some() { n + 1 } else { 0 };
        let mut levels = vec![[n as u32, 1]; n];
        levels.push([0, bounds::with_record(0, link)]);
        levels.extend(record.into_iter().flatten());
        upload(levels.as_flattened())
    };
    let net = |levels: &w::Buffer| -> Result<(Mesh, u32)> {
        let input = Resident {
            instances: &instances,
            blocks: &blocks,
            levels,
        };
        let mut job = renderer.start_with(d, input, tile, quality, true, true)?;
        let mut e = d.create_command_encoder(&Default::default());
        while job.stage() != Stage::Nets {
            job.advance(&mut e);
        }
        let mesh = job.finish();
        let words = read(e, &[(mesh.commands(), 64)])?;
        let words: [u32; 16] = bytemuck::pod_read_unaligned(&words);
        assert_eq!((words[1], words[6]), (1, 0), "unpublished net");
        Ok((mesh, words[5]))
    };

    // Reuse the mesh to isolate changes in ray tracing.
    let (mesh, faces) = net(&with_bounds(None))?;
    let measure = |shape: Option<Shape>| -> Result<([u32; 2], Vec<[u32; 10]>)> {
        let levels = with_bounds(shape);
        assert_eq!(net(&levels)?.1, faces, "{shape:?} changed the net");
        let input = Resident {
            instances: &instances,
            blocks: &blocks,
            levels: &levels,
        };
        let settings = Settings {
            count_jobs: true,
            ..Default::default()
        };
        let mut job = painter.start(d, &renderer, &mesh, input, Source::Queue, settings)?;
        let mut stats = [0u32; 64];
        let mut intervals = Vec::new();
        while job.completed_views() < 7 {
            let mut e = d.create_command_encoder(&Default::default());
            job.advance(&mut e)?;
            let audit = job.audit(&mut e)?;
            let pixels = audit.size() / 16;
            let sources = [
                (job.counters(), 256),
                (&audit, audit.size()),
                (&job.lines, 4 * pixels),
                (&job.spans, 640 * pixels),
            ];
            let data = read(e, &sources)?;
            let (head, data) = data.split_at(256);
            let (checks, data) = data.split_at(16 * pixels as usize);
            let (counts, spans) = data.split_at(4 * pixels as usize);

            // Check each interval against a separate trace through the full grid.
            stats = bytemuck::pod_read_unaligned(head);
            for check in checks.as_chunks::<16>().0 {
                let [_, _, _, peak]: [f32; 4] = bytemuck::pod_read_unaligned(check);
                assert!(peak < 1e-4, "{shape:?} interval error {peak}");
            }
            let counts = counts.as_chunks::<4>().0;
            for (line, n) in spans.as_chunks::<640>().0.iter().zip(counts) {
                let n = u32::from_ne_bytes(*n) as usize;
                let line = line.as_chunks::<40>().0;
                intervals.extend(
                    line[..n]
                        .iter()
                        .map(|s| bytemuck::pod_read_unaligned::<[u32; 10]>(s)),
                );
            }
        }
        assert_eq!(stats[2], 0, "the queue overflowed");
        Ok(([stats[0], stats[1]], intervals))
    };

    let ([jobs, useful], expected) = measure(None)?;
    assert!(useful > 0 && useful < jobs);
    let compare = |shape| -> Result<u32> {
        let ([jobs, kept], intervals) = measure(shape)?;
        assert_eq!(kept, useful, "{shape:?} lost material");

        // Placement order can change rounding in coverage (word 8 and the high bytes
        // of words 6 and 9). All other values must match exactly.
        assert_eq!(intervals.len(), expected.len());
        for (a, b) in intervals.iter().zip(&expected) {
            let exact = |s: &[u32; 10]| {
                let rgb = [s[6], s[9]].map(|c| c & 0xffffff);
                ([s[0], s[1], s[2], s[3], s[4], s[5], s[7]], rgb)
            };
            assert_eq!(exact(a), exact(b), "{shape:?} changed a hit");
            let [x, y] = [a[8], b[8]].map(f32::from_bits);
            assert!((x - y).abs() < 1e-6, "{shape:?} coverage {x} vs {y}");
        }
        Ok(jobs)
    };

    let shape = |slabs, boxes| Some(Shape { slabs, boxes });
    let mut previous = jobs;
    for shape in [shape(0, 0), shape(6, 0), shape(10, 0), shape(10, 4)] {
        let jobs = compare(shape)?;
        // Far from the origin, extra padding can cancel the savings from tighter bounds.
        let far = world_from_tile != Mat4::IDENTITY;
        assert!(
            jobs < previous || far && jobs == previous,
            "{shape:?} kept {jobs}"
        );
        previous = jobs;
    }
    Ok(())
}

/// Shared vertices must retain the painted colour and coverage, with normals rotated
/// to follow the tile.
#[test]
#[ignore = "native GPU correctness only"]
fn vertices_keep_what_was_painted_around_them() -> Result<()> {
    let (d, q) = open_gpu(w::Features::empty())?;
    // Try the same block at low density and again when it is nearly opaque.
    painted_block(&d, &q, 0.3)?;
    painted_block(&d, &q, 8.)
}

/// Fills half a block with red on the left and green on the right. Its normals
/// concentrate near the diagonal between the Y and Z axes.
fn painted_block(d: &w::Device, q: &w::Queue, density: f32) -> Result<()> {
    let grid = crate::voxels::Grid {
        lower: Vec3::ZERO,
        edge: 1.,
        dims: UVec3::splat(4),
    };
    let solid = density > 1.;
    let half = |a: f32, b: f32| {
        let [a, b] = [a, b].map(|v| u32::from(half::f16::from_f32(v).to_bits()));
        a | b << 16
    };
    // Multiplying this triangular matrix by its transpose gives the expected normal moments.
    let normals = [half(0.3162, 0.), half(0., 0.6708), half(0.5217, 0.4216)];
    let cells = (0..64).filter(|&i| grid.coords(i).z < 2).map(|i| {
        let color = if grid.coords(i).x < 2 { 0xff } else { 0xff00 };
        let [a, b, c] = normals;
        (i, [color, a, b, c, density.to_bits(), 0])
    });
    let level = Level::pack(grid, Fit::Scalar, cells)?;
    let mut item = [0u32; 64];
    item[..16].copy_from_slice(&Mat4::IDENTITY.to_cols_array().map(f32::to_bits));
    item.copy_within(..16, 16);
    item[55] = 1f32.to_bits();
    item[56..59].fill(4);
    let upload = |words: &[u32]| {
        let bytes = bytemuck::cast_slice(words);
        filled(d, "test", bytes, w::BufferUsages::STORAGE)
    };
    let [instances, blocks, levels] = [&item[..], level.words(), &[1, 1, 0, 0]].map(upload);
    let input = Resident {
        instances: &instances,
        blocks: &blocks,
        levels: &levels,
    };

    // The tile's third axis points up.
    let moved = Vec3::new(-2., -2., 6.);
    let axes = Mat3::from_cols(Vec3::X, Vec3::NEG_Z, Vec3::Y);
    let tile = Tile {
        world_from_tile: Mat4::from_mat3_translation(axes, moved),
        extent: Vec3::splat(8.),
        cells: UVec3::splat(8),
        first: 0,
        count: 1,
        seed: 5,
        fade: 0,
    };
    let quality = Quality {
        chart_side: 2,
        bin_capacity: 4,
        quad_budget: 512,
        threshold: 0.01,
        pixels_per_unit: 1.,
        max_patch_error: 0.,
    };
    let view = View {
        clip_from_world: Mat4::IDENTITY,
        viewport: Vec4::ONE,
        toward_sun: Vec3::Z,
        ambient: 1.,
        phase: 0,
        pixel_shift: 0,
    };
    let target = Target {
        color: w::TextureFormat::Rgba8Unorm,
        depth: w::TextureFormat::Depth32Float,
        reverse_z: false,
        samples: 1,
    };
    let renderer = Renderer::new(d, target, false, view)?;
    let painter = paint::Painter::new(d, false);
    let colorer = Colorer::new(d);
    let mut e = d.create_command_encoder(&Default::default());
    let settings = paint::Settings {
        spacing: 0.25,
        ..Default::default()
    };
    let source = paint::Source::Queue;
    let mut job =
        painter.unpainted(d, &renderer, &mut e, tile, quality, input, source, settings)?;
    assert!(colorer.number(d, &mut e, &job).is_err());
    while job.completed_views() < 7 {
        job.advance(&mut e)?;
    }
    let numbered = colorer.number(d, &mut e, &job)?;
    q.submit([e.finish()]);
    let report: Vec<u32> = download(d, q, &numbered.report)?;
    let (corners, faces, errors, count) = (report[0], report[5], report[6], report[8]);
    assert_eq!((errors, corners), (0, 6 * faces));
    // A closed mesh of quads without holes has two more vertices than faces.
    assert_eq!(count, faces + 2);

    let mut e = d.create_command_encoder(&Default::default());
    let mesh = colorer.build(d, &mut e, &job, &numbered, (corners, count))?;
    q.submit([e.finish()]);
    let positions: Vec<Vec4> = download(d, q, &mesh.positions)?;
    let values: Vec<[f32; VALUES]> = download(d, q, &mesh.values)?;
    let packed: Vec<[u32; PACKED as usize / 4]> = download(d, q, &mesh.packed)?;
    let indices: Vec<[u32; 3]> = download(d, q, &mesh.indices)?;
    assert_eq!(
        (positions.len(), values.len()),
        (count as usize, count as usize)
    );
    let world = |i: u32| positions[i as usize].truncate() + moved;

    // Every edge has a triangle on both sides, and all of them face outwards.
    let mut edges = std::collections::HashSet::new();
    let mut volume = 0.;
    for [a, b, c] in &indices {
        for edge in [[a, b], [b, c], [c, a]] {
            assert!(edges.insert(edge), "two triangles on one side of {edge:?}");
        }
        volume += world(*a).dot(world(*b).cross(world(*c))) / 6.;
    }
    assert!(edges.iter().all(|&[a, b]| edges.contains(&[b, a])));
    // The block's volume is 32. The surface lies a little inside, where rays stop on average.
    assert!((15.0..33.).contains(&volume), "{volume}");

    let mean = |k: usize, keep: &dyn Fn(Vec3) -> bool| {
        let own = (0..count).filter(|&i| keep(world(i)));
        let (sum, n) = own.fold((0., 0.), |(sum, n), i| {
            (sum + values[i as usize][k], n + 1.)
        });
        assert!(n > 3.);
        sum / n
    };
    let all = |_: Vec3| true;
    let near = |a: f32, b: f32, most: f32, what: &str| {
        assert!((a - b).abs() < most, "{what}: {a} instead of {b}");
    };
    if solid {
        near(mean(0, &|p| p.x < 1.2), 1., 0.02, "red on the left");
        near(mean(1, &|p| p.x < 1.2), 0., 0.02, "green on the left");
        near(mean(0, &|p| p.x > 2.8), 0., 0.02, "red on the right");
        near(mean(1, &|p| p.x > 2.8), 1., 0.02, "green on the right");
    }

    // The middle of each side shows the whole depth behind it.
    let inner = |p: f32, high: f32| p > 0.9 && p < high - 0.9;
    let through = |depth: f32| 1. - (-density * depth).exp();
    let front = |p: Vec3| inner(p.x, 4.) && inner(p.y, 4.);
    let side = |p: Vec3| inner(p.y, 4.) && inner(p.z, 2.);
    near(mean(5, &front), through(2.), 0.06, "coverage along z");
    near(mean(3, &side), through(4.), 0.06, "coverage along x");

    let normals = [0.1, 0.45, 0.45, 0.35, 0., 0.];
    for (k, expected) in normals.into_iter().enumerate() {
        near(mean(9 + k, &all), expected, 0.03, "normals");
    }

    // Packing should change the vertex values only by rounding.
    for (own, (row, position)) in packed.iter().zip(values.iter().zip(&positions)) {
        assert_eq!(
            [own[0], own[1], own[2]],
            [0, 1, 2].map(|k| position[k].to_bits())
        );
        let bytes = own[3..].iter().flat_map(|word| word.to_le_bytes());
        let bytes: Vec<_> = bytes.collect();
        let unorm = [0, 1, 2, 3, 4, 5, 9, 10].iter().zip(&bytes[..8]);
        // Packed colours store brightness independently of coverage.
        let covered = (row[3] + row[4] + row[5]) / 3.;
        for (&k, &byte) in unorm {
            let scale = if k < 3 { covered } else { 1. };
            near(
                scale * f32::from(byte) / 255.,
                row[k].clamp(0., 1.),
                0.003,
                "packed",
            );
        }
        for (k, at, scale) in [
            (6, 8, 1.),
            (7, 9, 1.),
            (8, 10, 1.),
            (12, 12, 2.),
            (13, 13, 2.),
            (14, 14, 2.),
        ] {
            let value = f32::from(bytes[at] as i8) / 127.;
            near(value, (scale * row[k]).clamp(-1., 1.), 0.005, "packed");
        }
    }
    Ok(())
}

fn download<T: Pod>(d: &w::Device, q: &w::Queue, buffer: &w::Buffer) -> Result<Vec<T>> {
    let staging = d.create_buffer(&w::BufferDescriptor {
        label: None,
        size: buffer.size(),
        usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut e = d.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    q.submit([e.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    let slice = staging.slice(..);
    slice.map_async(w::MapMode::Read, move |r| tx.send(r).unwrap());
    d.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    Ok(bytemuck::pod_collect_to_vec(&slice.get_mapped_range()?))
}

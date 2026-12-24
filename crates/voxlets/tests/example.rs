//! Compares the example with an ordinary renderer that draws the triangles before the bake.
//! This test requires a GPU. Run it with `--ignored`.
#![cfg(feature = "gpu")]
#[path = "../examples/voxlets_only/app.rs"]
mod app;

use app::{App, COLOR, DEPTH, bush};
use glam::{
    DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};
use voxlets::{
    bake::{GpuBaker, Vertex},
    renderer::{Camera, Settings},
};
use wgpu::{self as w, util::DeviceExt};

const SIZE: UVec2 = UVec2::new(1024, 576);
/// Width in pixels of the squares to average before comparing.
const SQUARE: usize = 16;

fn open() -> (w::Device, w::Queue) {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None);
    let adapter = pollster::block_on(adapter).unwrap();
    eprintln!("{:?}", adapter.get_info());
    let options = GpuBaker::device_options(&adapter, false);
    pollster::block_on(adapter.request_device(&options)).unwrap()
}

/// Copies the example's colours to the CPU.
fn read(device: &w::Device, queue: &w::Queue, app: &App) -> Vec<[u8; 4]> {
    let row = 4 * SIZE.x;
    assert!(row.is_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT));
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: u64::from(row * SIZE.y),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let layout = w::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(row),
        rows_per_image: None,
    };
    let target = w::TexelCopyBufferInfo {
        buffer: &buffer,
        layout,
    };
    let texture = &app.screen.color;
    encoder.copy_texture_to_buffer(texture.as_image_copy(), target, texture.size());
    queue.submit([encoder.finish()]);
    buffer.map_async(w::MapMode::Read, .., |result| result.unwrap());
    device.poll(w::PollType::wait_indefinitely()).unwrap();
    let bytes = buffer.get_mapped_range(..).unwrap();
    bytes.as_chunks::<4>().0.to_vec()
}

/// Draws the bush's triangles to the example's screen.
fn plain(device: &w::Device, queue: &w::Queue, app: &App, camera: &Camera, eye: Vec3) {
    let shader = device.create_shader_module(w::include_wgsl!("plain.wgsl"));
    let attribute = |offset: usize, shader_location| w::VertexAttribute {
        format: w::VertexFormat::Float32x3,
        offset: offset as u64,
        shader_location,
    };
    let attributes = [
        attribute(std::mem::offset_of!(Vertex, position), 0),
        attribute(std::mem::offset_of!(Vertex, normal), 1),
    ];
    let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: w::VertexState {
            module: &shader,
            entry_point: Some("corner"),
            compilation_options: Default::default(),
            buffers: &[Some(w::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: w::VertexStepMode::Vertex,
                attributes: &attributes,
            })],
        },
        fragment: Some(w::FragmentState {
            module: &shader,
            entry_point: Some("color"),
            compilation_options: Default::default(),
            targets: &[Some(COLOR.into())],
        }),
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(w::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let (vertices, faces) = bush();
    let vertices = buffer(bytemuck::cast_slice(&vertices), w::BufferUsages::VERTEX);
    let indices = buffer(bytemuck::cast_slice(&faces), w::BufferUsages::INDEX);
    let clip = camera.clip_from_world;
    let uniforms = [
        bytemuck::bytes_of(&clip),
        bytemuck::bytes_of(&eye.extend(1.)),
    ]
    .map(|bytes| buffer(bytes, w::BufferUsages::UNIFORM));
    let entries = [0, 1].map(|k| w::BindGroupEntry {
        binding: k as u32,
        resource: uniforms[k].as_entire_binding(),
    });
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    app.screen.clear(&mut encoder);
    {
        let screen = &app.screen;
        let mut pass = screen.pass(&mut encoder, w::LoadOp::Load, w::LoadOp::Load);
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_index_buffer(indices.slice(..), w::IndexFormat::Uint32);
        pass.draw_indexed(0..3 * faces.len() as u32, 0, 0..1);
    }
    queue.submit([encoder.finish()]);
}

/// Averages each square, and counts the pixels that show the bush.
fn average(image: &[[u8; 4]]) -> (Vec<Vec3>, usize) {
    // Nothing is drawn in the corner.
    let covered = image.iter().filter(|&&p| p != image[0]).count();
    let (width, height) = (SIZE.x as usize, SIZE.y as usize);
    let mut sums = vec![Vec3::ZERO; width / SQUARE * (height / SQUARE)];
    for (i, p) in image.iter().enumerate() {
        let (x, y) = (i % width / SQUARE, i / width / SQUARE);
        let color = Vec3::from_array([p[0], p[1], p[2]].map(f32::from));
        sums[y * (width / SQUARE) + x] += color / (SQUARE * SQUARE) as f32;
    }
    (sums, covered)
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn voxels_look_like_the_original_triangles() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, SIZE).unwrap();
    // The voxels are about as wide as a pixel at the first distance. At the others, coarser
    // ones take over.
    for distance in [7., 14., 28.] {
        let eye = distance * DVec3::new(0.3, 0.5, 0.8).normalize();
        let view = look_at_mat4(eye, DVec3::ZERO, DVec3::Y);
        let shape = SIZE.x as f32 / SIZE.y as f32;
        let lens = perspective_infinite_reverse(0.8, shape, 0.1);
        let camera = Camera::new(view, lens, SIZE);
        let drawn = app
            .draw(camera, &[Mat4::IDENTITY], &Settings::default())
            .unwrap();
        assert_eq!(drawn, 1);
        let (own, own_covered) = average(&read(&device, &queue, &app));
        plain(&device, &queue, &app, &camera, eye.as_vec3());
        let (expected, covered) = average(&read(&device, &queue, &app));

        // Only compare squares where the triangles show something.
        let pairs = own
            .iter()
            .zip(&expected)
            .filter(|(_, b)| **b != expected[0]);
        let pairs: Vec<_> = pairs.collect();
        let sum: Vec3 = pairs.iter().map(|(a, b)| (**a - **b).abs()).sum();
        let mean = sum.max_element() / pairs.len() as f32;
        let ratio = own_covered as f32 / covered as f32;
        eprintln!("{distance}: covers {ratio} of {covered} pixels, colours differ by {mean}");
        assert!(covered > 1000);
        assert!((ratio - 1.).abs() < 0.05);
        assert!(mean < 6.);
    }
}

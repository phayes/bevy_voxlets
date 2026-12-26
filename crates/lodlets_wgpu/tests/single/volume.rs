//! Compares the example with an ordinary renderer that draws the triangles before the bake.
//! This test requires a GPU. Run it with `--ignored`.
use super::{
    COLOR, Camera, DEPTH, Settings,
    bush::{App, bush},
    native::{open, read},
};
use glam::{
    DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};

use crate::voxels::{
    bake::{GpuBaker, GpuVoxels, Material, Source, Vertex},
    draw::{ModelVoxels, VoxelSource, Voxels},
};
use wgpu::{self as w, util::DeviceExt};

const SIZE: UVec2 = UVec2::new(1024, 576);
/// Width in pixels of the squares to average before comparing.
const SQUARE: usize = 16;

/// Draws the bush's triangles to the example's screen.
fn plain(device: &w::Device, queue: &w::Queue, app: &App, camera: &Camera, eye: Vec3) {
    let shader = device.create_shader_module(w::include_wgsl!("volume.wgsl"));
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

/// Looks at the bush from this far away.
fn camera(distance: f64) -> (Camera, Vec3) {
    let eye = distance * DVec3::new(0.3, 0.5, 0.8).normalize();
    let view = look_at_mat4(eye, DVec3::ZERO, DVec3::Y);
    let shape = SIZE.x as f32 / SIZE.y as f32;
    let lens = perspective_infinite_reverse(0.8, shape, 0.1);
    (Camera::new(view, lens, SIZE), eye.as_vec3())
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn jumps_over_empty_blocks_change_nothing() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, SIZE).unwrap();
    let (vertices, faces) = bush();
    let leaves = Material::opaque(Vec3::new(0.16, 0.42, 0.08));
    let source = Source::single(vertices, faces, leaves).prepare().unwrap();
    let baker = GpuBaker::new(&device, &queue).unwrap();
    let scene = baker.upload(&source).unwrap();
    let job = baker.start(&scene, &[0.02], Default::default()).unwrap();
    let baked = job.finish().unwrap().read(&baker, [1; 16]).unwrap();

    // Draw with the real jumps, then with the same number of blocks for every jump.
    let mut longer = 0;
    let images = [None, Some(1), Some(15)].map(|blocks| {
        let voxels = GpuVoxels::upload(&baker, &baked).unwrap();
        for (level, own) in voxels.levels.iter().zip(baked.levels()) {
            let mut words = own.words().to_vec();
            let headers = 3 * (own.grid().cells() / 64) as usize;
            let headers = words[..headers].as_chunks_mut::<3>().0.iter_mut();
            for header in headers.filter(|h| h[0] | h[1] == 0) {
                longer += usize::from(header[2] != 0x1111_1111);
                header[2] = blocks.map_or(header[2], |n| n * 0x1111_1111);
            }
            queue.write_buffer(&level.buffer, 0, bytemuck::cast_slice(&words));
        }
        let part = VoxelSource {
            voxels: Some(Voxels::Loaded(&voxels)),
            switch: 1.,
            grouped: false,
            merges: 0,
            gradual: false,
            solid: false,
        };
        let model = ModelVoxels::new(&device, &app.pipelines.voxels, [part]).unwrap();
        app.models = vec![model.into()];
        let settings = Settings::default();
        app.draw(camera(4.).0, &[Mat4::IDENTITY], &settings)
            .unwrap();
        read(&device, &queue, &app.screen.color)
    });
    assert!(longer > 100);

    let [real, single, wrong] = &images;
    let covered = average(real).1;
    let changed = |other: &[[u8; 4]]| real.iter().zip(other).filter(|(a, b)| a != b).count();
    let [same, holes] = [single, wrong].map(|image| changed(image));
    eprintln!("of {covered} pixels, {same} differ without jumps and {holes} with wrong ones");
    assert!(covered > 50_000);
    // Rounding can move a ray that passes within a hair of a voxel's edge.
    assert!(same * 1000 < covered);
    assert!(holes * 10 > covered);
}

/// The solid drawing hint must give the same image with or without transparency in the baked
/// voxels.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn marking_voxels_as_solid_changes_nothing() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, SIZE).unwrap();
    let (vertices, faces) = bush();
    let leaves = Material::opaque(Vec3::new(0.16, 0.42, 0.08));
    let source = Source::single(vertices, faces, leaves).prepare().unwrap();
    let baker = GpuBaker::new(&device, &queue).unwrap();
    let scene = baker.upload(&source).unwrap();
    let mut covered = vec![];
    for opaque in [false, true] {
        let settings = crate::voxels::bake::Settings {
            solid: opaque,
            ..Default::default()
        };
        let voxels = baker.start(&scene, &[0.04], settings).unwrap();
        let voxels = voxels.finish().unwrap();
        let images = [false, true].map(|solid| {
            let part = VoxelSource {
                voxels: Some(Voxels::Loaded(&voxels)),
                switch: 1.,
                grouped: false,
                merges: 0,
                gradual: false,
                solid,
            };
            let model = ModelVoxels::new(&device, &app.pipelines.voxels, [part]).unwrap();
            app.models = vec![model.into()];
            let settings = Settings::default();
            app.draw(camera(4.).0, &[Mat4::IDENTITY], &settings)
                .unwrap();
            read(&device, &queue, &app.screen.color)
        });
        assert!(images[0] == images[1], "opaque: {opaque}");
        covered.push(average(&images[0]).1);
    }
    assert!(covered[0] != covered[1] && covered.iter().all(|&own| own > 50_000));
}

/// When a bush extends behind the camera, draw only the visible part and skip the box entirely if
/// the bush is out of view.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn boxes_around_the_camera_only_cover_what_is_in_view() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, SIZE).unwrap();
    let draw = |app: &mut App, eye: DVec3| {
        let view = look_at_mat4(eye, eye - DVec3::Z, DVec3::Y);
        let shape = SIZE.x as f32 / SIZE.y as f32;
        let camera = Camera::new(view, perspective_infinite_reverse(0.8, shape, 0.1), SIZE);
        let drawn = app
            .draw(camera, &[Mat4::IDENTITY], &Settings::default())
            .unwrap();
        let own = average(&read(&device, &queue, &app.screen.color)).1;
        plain(&device, &queue, app, &camera, eye.as_vec3());
        let expected = average(&read(&device, &queue, &app.screen.color)).1;
        eprintln!("{eye}: {drawn} boxes cover {own} pixels instead of {expected}");
        (drawn, own as f32, expected as f32)
    };

    let (drawn, own, expected) = draw(&mut app, DVec3::new(-1.3, 0., 0.9));
    assert!(drawn == 1 && expected > 50_000.);
    assert!((own / expected - 1.).abs() < 0.05);
    let (drawn, own, expected) = draw(&mut app, DVec3::new(-2.5, 0., 0.5));
    assert_eq!((drawn, own, expected), (0, 0., 0.));
}

/// Tilting the near clipping plane changes depth values but should leave each pixel looking along
/// the same ray.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn tilted_near_planes_change_nothing() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, SIZE).unwrap();
    let eye = DVec3::new(0.3, 0.2, 4.);
    let view = look_at_mat4(eye, DVec3::ZERO, DVec3::Y);
    let shape = SIZE.x as f32 / SIZE.y as f32;
    let straight = perspective_infinite_reverse(0.8, shape, 0.1);
    let mut tilted = straight.transpose();
    tilted.z_axis += 0.1 * Mat4::IDENTITY.x_axis + 0.1 * tilted.w_axis;
    let images = [straight, tilted.transpose()].map(|lens| {
        let camera = Camera::new(view, lens, SIZE);
        let settings = Settings::default();
        assert_eq!(app.draw(camera, &[Mat4::IDENTITY], &settings).unwrap(), 1);
        read(&device, &queue, &app.screen.color)
    });

    let covered = average(&images[0]).1;
    let apart = images[0].iter().zip(&images[1]).filter(|(a, b)| a != b);
    let apart = apart.count();
    eprintln!("{apart} of {covered} pixels differ");
    // Allow small differences where rounding moves a ray across a voxel boundary.
    assert!(covered > 50_000 && apart < covered / 100);
}

/// A recorded frame must keep its voxels even if another model uses the same shared buffer.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn new_voxels_leave_recorded_frames_alone() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, SIZE).unwrap();
    let baker = GpuBaker::new(&device, &queue).unwrap();
    // Clear unrelated models so the equal-sized bushes can compete for the same space.
    app.models.clear();
    let [green, red] = [Vec3::new(0.16, 0.42, 0.08), Vec3::new(0.6, 0.05, 0.05)].map(|color| {
        let (vertices, faces) = bush();
        let source = Source::single(vertices, faces, Material::opaque(color));
        let scene = baker.upload(&source.prepare().unwrap()).unwrap();
        let job = baker.start(&scene, &[0.04], Default::default()).unwrap();
        job.finish().unwrap()
    });
    let model = |app: &App, voxels: &GpuVoxels| {
        let part = VoxelSource {
            voxels: Some(Voxels::Loaded(voxels)),
            switch: 1.,
            grouped: false,
            merges: 0,
            gradual: false,
            solid: false,
        };
        vec![
            ModelVoxels::new(&device, &app.pipelines.voxels, [part])
                .unwrap()
                .into(),
        ]
    };
    let (camera, places) = (camera(4.).0, [Mat4::IDENTITY]);
    let settings = Settings::default();

    app.models = model(&app, &green);
    app.draw(camera, &places, &settings).unwrap();
    let expected = read(&device, &queue, &app.screen.color);

    // Each outstanding frame needs its own renderer. Both share the pipelines and storage pool.
    // Record green, then drop the model and draw red before submitting the green frame.
    let pending = std::sync::Arc::downgrade(&app.models[0]);
    let commands = app.record(camera, &places, &settings).unwrap();
    app.models.clear();
    drop(std::mem::take(&mut app.renderer));
    // The recorded pass itself must pin the pooled allocation until submission.
    assert!(pending.upgrade().is_some());
    app.models = model(&app, &red);
    app.draw(camera, &places, &settings).unwrap();
    let other = read(&device, &queue, &app.screen.color);
    assert!(other != expected);
    queue.submit([commands]);
    assert!(read(&device, &queue, &app.screen.color) == expected);

    // Once the green frame finishes, its buffer space is available again.
    assert!(pending.upgrade().is_none());
    app.models = model(&app, &green);
    drop(std::mem::take(&mut app.renderer));
    app.draw(camera, &places, &settings).unwrap();
    assert!(read(&device, &queue, &app.screen.color) == expected);
}

/// Checks that drawing bushes from near to far in up to 8 passes produces the same image as
/// drawing them in no particular order, apart from tiny rounding errors.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn passes_change_nothing() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, SIZE).unwrap();
    let (camera, eye) = camera(7.);
    // Arrange the bushes so they overlap at different distances from the camera.
    let places: Vec<_> = (0..600)
        .map(|i| {
            let (sin, cos) = (2.4 * i as f32).sin_cos();
            let away = -0.05 * i as f32 * eye.normalize();
            Mat4::from_translation(away + 3. * Vec3::new(cos, sin, 0.))
        })
        .collect();
    let mut draw = |passes| {
        let settings = Settings {
            passes,
            ..Default::default()
        };
        let drawn = app.draw(camera, &places, &settings).unwrap();
        (drawn, app.passes, read(&device, &queue, &app.screen.color))
    };

    let (all, one, whole) = draw(0);
    let (_, covered) = average(&whole);
    assert!(one == 1 && all > 300 && covered > 100_000);
    for (allowed, expected) in [(1, 1), (4, 4), (8, 8), (100, 8)] {
        let (drawn, passes, image) = draw(allowed);
        assert_eq!((drawn, passes), (all, expected));
        let changed = image.iter().zip(&whole).filter(|(a, b)| a != b).count();
        eprintln!("{passes} passes: {changed} of {covered} pixels differ");
        // Allow rounding to change fewer than one in every 10,000 covered pixels.
        assert!(changed * 10_000 < covered);
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn voxels_look_like_the_original_triangles() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, SIZE).unwrap();
    // The voxels are about as wide as a pixel at the first distance. At the others, coarser
    // ones take over.
    for distance in [7., 14., 28.] {
        let (camera, eye) = camera(distance);
        let drawn = app
            .draw(camera, &[Mat4::IDENTITY], &Settings::default())
            .unwrap();
        assert_eq!(drawn, 1);
        let (own, own_covered) = average(&read(&device, &queue, &app.screen.color));
        plain(&device, &queue, &app, &camera, eye);
        let (expected, covered) = average(&read(&device, &queue, &app.screen.color));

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

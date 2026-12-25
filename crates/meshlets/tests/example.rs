//! Compares the example with an ordinary renderer that draws the same triangles.
//! These tests require a GPU. Run them with `--ignored`.
#![cfg(feature = "gpu")]
#[path = "../examples/meshlets_only/app.rs"]
mod app;

use app::{App, COLOR, DEPTH, Mesh, compile, copies, knot, program};
use glam::{
    DMat4, DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};
use meshlets::{
    Vertex,
    draw::{Kind, Pipelines, Program},
    renderer::{Camera, Formats, Settings},
};
use wgpu::{self as w, util::DeviceExt};

const SIZE: UVec2 = UVec2::new(1024, 576);

fn open() -> (w::Device, w::Queue) {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None);
    let adapter = pollster::block_on(adapter).unwrap();
    eprintln!("{:?}", adapter.get_info());
    pollster::block_on(adapter.request_device(&Default::default())).unwrap()
}

fn camera(eye: DVec3) -> Camera {
    let view = look_at_mat4(eye, DVec3::ZERO, DVec3::Y);
    let shape = SIZE.x as f32 / SIZE.y as f32;
    Camera::new(view, perspective_infinite_reverse(0.8, shape, 0.1), SIZE)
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

/// Draws every triangle of every copy to the example's screen.
fn plain(device: &w::Device, queue: &w::Queue, app: &App, camera: &Camera, places: &[Mat4]) {
    let shader = device.create_shader_module(w::include_wgsl!("plain.wgsl"));
    let attributes = [
        w::VertexAttribute {
            format: w::VertexFormat::Float32x3,
            offset: std::mem::offset_of!(Vertex, position) as u64,
            shader_location: 0,
        },
        w::VertexAttribute {
            format: w::VertexFormat::Float32x3,
            offset: std::mem::offset_of!(Vertex, normal) as u64,
            shader_location: 1,
        },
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
        // The knot is closed, so its back faces are always behind its front faces.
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
    let view = buffer(
        bytemuck::bytes_of(&camera.clip_from_world),
        w::BufferUsages::UNIFORM,
    );
    let rows = places.iter().map(|&m| [m, m.inverse().transpose()]);
    let rows: Vec<_> = rows.collect();
    let rows = buffer(bytemuck::cast_slice(&rows), w::BufferUsages::STORAGE);
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: view.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: rows.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    app.screen.clear(&mut encoder);
    {
        let keep = (w::LoadOp::Load, w::LoadOp::Load);
        let mut pass = app.screen.pass(&mut encoder, keep.0, keep.1);
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.set_vertex_buffer(0, app.mesh.vertices.slice(..));
        pass.set_index_buffer(app.mesh.indices.slice(..), w::IndexFormat::Uint32);
        pass.draw_indexed(0..3 * app.mesh.triangles, 0, 0..places.len() as u32);
    }
    queue.submit([encoder.finish()]);
}

/// Counts pixels that show a knot in `a`, and pixels that clearly differ between the two.
fn compare(a: &[[u8; 4]], b: &[[u8; 4]]) -> [usize; 2] {
    // Nothing is drawn in the corner.
    let sky = a[0];
    let differs = |(a, b): &(&[u8; 4], &[u8; 4])| (0..4).any(|k| a[k].abs_diff(b[k]) > 12);
    [
        a.iter().filter(|&&own| own != sky).count(),
        a.iter().zip(b).filter(differs).count(),
    ]
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn meshlets_look_like_the_original_triangles() {
    let (device, queue) = open();
    let mut app = App::new((&device, &queue), program().unwrap(), SIZE).unwrap();
    let camera = camera(DVec3::new(0., 3., 5.));
    let places = (0..9).map(|i| {
        let place = Vec3::new((i % 3) as f32 - 1., 0., (i / 3) as f32 - 2.);
        // Turn and stretch the copies, and mirror some of them.
        let size = Vec3::new(if i % 2 == 0 { 1. } else { -1. }, 1. + 0.1 * i as f32, 1.);
        Mat4::from_translation(1.7 * place)
            * Mat4::from_rotation_y(i as f32)
            * Mat4::from_scale(size)
    });
    let places: Vec<_> = places.collect();

    let mut drawn = vec![];
    for (error, most) in [(0., 0.001), (1., 0.02)] {
        let settings = Settings {
            error,
            ..Default::default()
        };
        let totals = app.draw(camera, &copies(&places), &settings).unwrap();
        assert!(totals.drawn[0] > 100 && totals.missed == 0, "{totals:?}");
        let own = read(&device, &queue, &app);
        plain(&device, &queue, &app, &camera, &places);
        let expected = read(&device, &queue, &app);
        let [covered, wrong] = compare(&expected, &own);
        eprintln!("error {error}: {wrong} of {covered} pixels differ, {totals:?}");
        assert!(covered > 50_000);
        assert!((wrong as f32) < most * covered as f32);
        drawn.push(totals.drawn[0]);
    }
    // Permitting an error of a pixel saves most of the work.
    assert!(3 * drawn[1] < drawn[0]);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn meshlets_that_miss_the_index_buffer_are_drawn_without_it() {
    let (device, queue) = open();
    let mut app = App::new((&device, &queue), program().unwrap(), SIZE).unwrap();
    let camera = camera(DVec3::new(0., 3., 6.));
    let places = (0..16).map(|i| {
        let place = Vec3::new((i % 4) as f32 - 1.5, 0., (i / 4) as f32 - 2.);
        let mirror = Vec3::new(if i % 2 == 0 { 1. } else { -1. }, 1., 1.);
        Mat4::from_translation(1.5 * place)
            * Mat4::from_rotation_y(i as f32)
            * Mat4::from_scale(mirror)
    });
    let places: Vec<_> = places.collect();
    let settings = Settings {
        error: 0.,
        ..Default::default()
    };

    // The index buffer starts with room for 349,525 triangles.
    let first = app.draw(camera, &copies(&places), &settings).unwrap();
    let small = read(&device, &queue, &app);
    let second = app.draw(camera, &copies(&places), &settings).unwrap();
    let large = read(&device, &queue, &app);
    eprintln!("{first:?}, {second:?}");
    assert!(first.indexed > 200_000 && first.indexed <= 349_525);
    assert!(first.triangles > first.indexed + 100_000);
    assert_eq!(second.triangles, first.triangles);
    assert_eq!(second.indexed, second.triangles);

    plain(&device, &queue, &app, &camera, &places);
    let expected = read(&device, &queue, &app);
    for own in [small, large] {
        let [covered, wrong] = compare(&expected, &own);
        eprintln!("{wrong} of {covered} pixels differ");
        assert!(covered > 50_000 && 1000 * wrong < covered);
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn triangles_without_normals_stay_flat() {
    let (device, queue) = open();
    // Leave out the normals along half of the tube.
    let (mut vertices, faces) = knot();
    let half = vertices.len() / 2;
    vertices[half..]
        .iter_mut()
        .for_each(|v| v.normal = Vec3::ZERO);
    let mesh = (vertices.clone(), faces.clone());
    let mut app = App::with_mesh((&device, &queue), program().unwrap(), SIZE, mesh).unwrap();
    let camera = camera(DVec3::new(0., 1.5, 2.));
    let places = [Mat4::IDENTITY, Mat4::from_translation(Vec3::X)];
    let settings = Settings {
        error: 0.,
        ..Default::default()
    };
    let totals = app.draw(camera, &copies(&places), &settings).unwrap();
    let own = read(&device, &queue, &app);
    eprintln!("{totals:?}");
    // Only triangles that share smooth vertices can use the index buffer.
    let share = totals.indexed as f32 / totals.triangles as f32;
    assert!((0.3..0.55).contains(&share), "{share}");

    // Give every triangle vertices of its own, and the missing ones the triangle's normal.
    let corners = faces.iter().flat_map(|face| {
        let own = face.map(|i| vertices[i as usize]);
        let [a, b, c] = own.map(|v| v.position);
        let flat = (b - a).cross(c - a).normalize();
        own.map(|v| match v.normal == Vec3::ZERO {
            true => Vertex { normal: flat, ..v },
            false => v,
        })
    });
    let corners: Vec<_> = corners.collect();
    let indices: Vec<_> = (0..corners.len() as u32).collect();
    let buffer = |contents, usage| {
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    app.mesh = Mesh {
        vertices: buffer(bytemuck::cast_slice(&corners), w::BufferUsages::VERTEX),
        indices: buffer(bytemuck::cast_slice(&indices), w::BufferUsages::INDEX),
        triangles: faces.len() as u32,
    };
    plain(&device, &queue, &app, &camera, &places);
    let expected = read(&device, &queue, &app);
    let [covered, wrong] = compare(&expected, &own);
    eprintln!("{wrong} of {covered} pixels differ");
    assert!(covered > 50_000 && 1000 * wrong < covered);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn solid_things_need_no_shader_that_fades() {
    let (device, _) = open();
    let program = Program {
        source: "
            @vertex fn vertex() -> @builtin(position) vec4f { return vec4f(0., 0., 0., 1.); }
            @fragment fn solid() -> @location(0) vec4f { return vec4f(1.); }
        "
        .into(),
        camera: ["vertex", "solid", "solid"],
        shadow: None,
        always_fades: false,
        resources: None,
    };
    let formats = Formats {
        colors: vec![COLOR],
        depth: DEPTH,
        words: [0; 2],
    };
    // An invalid pipeline panics.
    let pipelines = Pipelines::new(&device, formats, program);
    pipelines.warm(&device, &pipelines.matte, Kind::new(false, false, false));
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn skipping_hidden_meshlets_keeps_the_image() {
    let (device, queue) = open();
    let mut app = App::new((&device, &queue), program().unwrap(), SIZE).unwrap();
    // A large copy close to the camera hides much of the crowd behind it.
    let crowd = (0..400).map(|i| {
        let place = Vec3::new((i % 20) as f32 - 9.5, 0., -(i / 20) as f32);
        Mat4::from_translation(place)
    });
    let front = Mat4::from_scale_rotation_translation(
        Vec3::splat(3.),
        glam::Quat::from_rotation_x(1.5),
        Vec3::new(0., 0., 3.),
    );
    let objects = copies(&crowd.chain([front]).collect::<Vec<_>>());

    let mut hidden = 0;
    // Move the camera so that meshlets come out from behind the front copy.
    for step in 0..6 {
        let camera = camera(DVec3::new(0.4 * f64::from(step), 1., 9.));
        let mut settings = Settings {
            skip_hidden: true,
            ..Default::default()
        };
        let some = app.draw(camera, &objects, &settings).unwrap();
        let own = read(&device, &queue, &app);
        hidden += some.hidden;

        // Draw everything for comparison, with a renderer that has no earlier frame.
        settings.skip_hidden = false;
        let mut other = App::new((&device, &queue), program().unwrap(), SIZE).unwrap();
        let all = other.draw(camera, &objects, &settings).unwrap();
        assert_eq!(some.drawn[0] + some.hidden, all.drawn[0]);
        let expected = read(&device, &queue, &other);
        assert!(own == expected, "the image changed in step {step}");
        eprintln!("step {step}: {some:?}");
    }
    assert!(hidden > 500);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn shaders_read_the_numbers_of_each_object() {
    let (device, queue) = open();
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests");
    let shader = compile(folder, "package::custom").unwrap();
    let mut app = App::new((&device, &queue), shader, SIZE).unwrap();

    // Each object occupies a fifth of the image. Red and green encode the low bit of each
    // custom value. Blue encodes the high bit of the first value.
    let cases = [
        ([1, 0], [255, 0, 0]),
        ([0, 1], [0, 255, 0]),
        ([0x8000_0001, 0x7001_0000], [255, 0, 255]),
        ([0x8000_0000, 1], [0, 255, 255]),
        // Double the colour, cap each channel at 1, then halve it for display.
        ([2, 0], [188, 160, 97]),
    ];
    let places = [-2., -1., 0., 1., 2.].map(|x| {
        Mat4::from_translation(Vec3::new(2.4 * x, 0., 0.)) * Mat4::from_scale(Vec3::splat(0.6))
    });
    let mut objects = copies(&places);
    for (object, (custom, _)) in objects.iter_mut().zip(cases) {
        object.custom = custom;
    }
    app.draw(
        camera(DVec3::new(0., 0., 8.)),
        &objects,
        &Settings::default(),
    )
    .unwrap();

    let image = read(&device, &queue, &app);
    let mut covered = [0; 5];
    for (i, pixel) in image.iter().enumerate().filter(|(_, p)| **p != image[0]) {
        let k = i % SIZE.x as usize * 5 / SIZE.x as usize;
        let expected = cases[k].1;
        let close = (0..3).all(|c| pixel[c].abs_diff(expected[c]) <= 1);
        assert!(close, "object {k} is {pixel:?} instead of {expected:?}");
        covered[k] += 1;
    }
    assert!(covered.iter().all(|&n| n > 1000), "{covered:?}");
}

/// How far `moved.wesl` moves an object with this origin.
fn offset(root: Vec3) -> Vec3 {
    let towards_middle = |x: f32| if x > 0. { -2.5 } else { 2.5 };
    if root.x.abs() > root.y.abs() {
        Vec3::new(towards_middle(root.x), 0., 0.)
    } else {
        Vec3::new(0., towards_middle(root.y), 0.)
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn moving_in_the_shader_looks_like_moving_the_object() {
    let (device, queue) = open();
    let shader = compile(
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests"),
        "package::moved",
    );
    let mut app = App::new((&device, &queue), shader.unwrap(), SIZE).unwrap();
    let mut other = App::new((&device, &queue), program().unwrap(), SIZE).unwrap();

    // Some of these start out of view, and some behind the wall. The rest turn another side
    // towards the camera when they move.
    let small = (0..140).map(|i| {
        let place = Vec3::new(
            1.2 * ((i % 14) as f32 - 6.5),
            1.2 * ((i / 14) as f32 - 4.5),
            2. - (i * 5 % 7) as f32,
        );
        let mirror = if i % 2 == 0 { 0.7 } else { -0.7 };
        Mat4::from_translation(place)
            * Mat4::from_rotation_y(i as f32)
            * Mat4::from_rotation_x(0.7 * i as f32)
            * Mat4::from_scale(Vec3::new(mirror, 1., 0.4))
    });
    let small: Vec<_> = small.collect();
    // Many copies together make a wall without holes in the left half of the image. They stay
    // where they are, because they have no reach.
    let wall = (0..200).map(|i| {
        let (x, y) = ((i % 10) as f32, (i / 10 % 10) as f32);
        Mat4::from_translation(Vec3::new(0.35 * x - 4.1, 0.4 * y - 1.8, 4.))
            * Mat4::from_rotation_x(1.5 + i as f32)
            * Mat4::from_rotation_y(i as f32)
    });
    let wall: Vec<_> = wall.collect();
    let mut objects = copies(&[&small[..], &wall].concat());
    for object in &mut objects[..small.len()] {
        object.reach = 2.5;
    }
    let ends = small.iter().map(|&place| {
        let root = place.w_axis.truncate();
        Mat4::from_translation(offset(root)) * place
    });
    let ends = copies(&ends.chain(wall).collect::<Vec<_>>());

    let mut hidden = 0;
    for step in 0..6 {
        let mut camera = camera(DVec3::new(0.4 * f64::from(step), 0.5, 8.));
        // A camera can have a scale of its own. Offsets are in world units all the same.
        if step >= 4 {
            let view = DMat4::from_scale(DVec3::splat(3.)) * camera.view_from_world;
            camera = Camera::new(view, camera.clip_from_view, SIZE);
        }
        // Draw every triangle, because a moving object keeps the detail of its first place.
        let mut settings = Settings {
            error: 0.,
            skip_hidden: true,
            ..Default::default()
        };
        let moved = app.draw(camera, &objects, &settings).unwrap();
        settings.skip_hidden = false;
        let expected = other.draw(camera, &ends, &settings).unwrap();
        assert!(moved.missed == 0 && expected.missed == 0);
        hidden += moved.hidden;

        let own = read(&device, &queue, &app);
        let [covered, wrong] = compare(&read(&device, &queue, &other), &own);
        eprintln!("step {step}: {wrong} of {covered} pixels differ, {moved:?}, {expected:?}");
        assert!(covered > 50_000);
        assert!(wrong < 20, "something is missing");
    }
    assert!(hidden > 10_000);
}

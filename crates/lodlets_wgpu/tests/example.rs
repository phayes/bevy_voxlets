//! Compares the example with an ordinary renderer that draws the triangles before the bake.
//! These tests require a GPU. Run them with `--ignored`.
#[path = "../examples/lodlets_renderer/app.rs"]
mod app;
#[path = "../examples/lodlets_renderer/screen.rs"]
mod screen;
#[path = "../examples/lodlets_renderer/tree.rs"]
mod tree;

use app::{App, SWAY, Scene, programs, settings, shadow_camera};
use glam::{
    DVec2, DVec3, Mat4, Quat, UVec2, Vec2, Vec3, Vec3Swizzles, Vec4Swizzles,
    camera::rh::proj::directx::perspective_infinite_reverse, dcamera::rh::view::look_at_mat4,
};
use lodlets::{Use, Vertex, ViewQuality};
use lodlets_wgpu::draw::{
    Camera, FrameSettings, HandoffMode, Object, ObjectId, Program, Source, Totals, VoxelProgram,
};
use screen::{COLORS, Screen, depth};
use std::collections::HashSet;
use wesl::{Compiler, resolver::StandardResolver};
use wgpu::{self as w, util::DeviceExt};

const SIZE: UVec2 = UVec2::new(1024, 576);
/// The tree fills most of a shadow map that shows this much, so its leaves are sharp.
const REACH: f32 = 5.5;
/// Width in pixels of the squares to average before comparing voxels with triangles.
const SQUARE: usize = 16;

/// Draws nothing, in place of the example's shaders for leaves or for voxels.
const NOTHING: &str = "
@id(1) override FADES: bool = false;
struct Output { @location(0) color: vec4f, @location(1) normal: vec4f, @location(2) motion: vec2f }
@vertex fn vertex() -> @builtin(position) vec4f { return vec4f(0., 0., 0., 1.); }
@fragment fn camera() -> Output { return Output(vec4f(), vec4f(), vec2f()); }
@fragment fn shadow() {}
";

/// Opens a device without optional features.
fn open() -> (w::Device, w::Queue) {
    open_with(w::Features::empty()).unwrap()
}

/// Returns `None` if the device lacks one of the features.
fn open_with(features: w::Features) -> Option<(w::Device, w::Queue)> {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None);
    let adapter = pollster::block_on(adapter).unwrap();
    eprintln!("{:?}", adapter.get_info());
    let mut options = lodlets_wgpu::bake::GpuBaker::device_options(&adapter, false);
    options.required_features |= features;
    let able = adapter.features().contains(features);
    able.then(|| pollster::block_on(adapter.request_device(&options)).unwrap())
}

/// Starts the example with its own tree and shaders.
fn start(device: &w::Device, queue: &w::Queue) -> App {
    let source = tree::bake((device, queue)).unwrap();
    App::new((device, queue), programs(device).unwrap(), &source, SIZE).unwrap()
}

/// Copies a texture with four bytes per pixel to the CPU.
fn read<T: bytemuck::Pod>(device: &w::Device, queue: &w::Queue, texture: &w::Texture) -> Vec<T> {
    let row = 4 * texture.width();
    assert!(row.is_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT));
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: u64::from(row * texture.height()),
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
    encoder.copy_texture_to_buffer(texture.as_image_copy(), target, texture.size());
    queue.submit([encoder.finish()]);
    buffer.map_async(w::MapMode::Read, .., |result| result.unwrap());
    device.poll(w::PollType::wait_indefinitely()).unwrap();
    bytemuck::pod_collect_to_vec(&buffer.get_mapped_range(..).unwrap())
}

/// What one frame drew.
#[derive(PartialEq)]
struct Shot {
    color: Vec<[u8; 4]>,
    normal: Vec<[u8; 4]>,
    /// Two half-precision numbers per pixel.
    motion: Vec<[u16; 2]>,
    depth: Vec<f32>,
    shadow: Vec<f32>,
}

impl Shot {
    fn new(device: &w::Device, queue: &w::Queue, screen: &Screen) -> Self {
        Self {
            color: read(device, queue, &screen.colors[0]),
            normal: read(device, queue, &screen.colors[1]),
            motion: read(device, queue, &screen.colors[2]),
            depth: read(device, queue, &screen.depth),
            shadow: read(device, queue, &screen.shadow),
        }
    }

    /// Whether a pixel shows a leaf. Leaves are the only things that let light through.
    fn leaf(&self, pixel: usize) -> bool {
        self.normal[pixel][3] > 0
    }

    /// How many pixels of the shadow map have something in them.
    fn shadowed(&self) -> usize {
        self.shadow.iter().filter(|&&d| d > 0.).count()
    }

    /// Checks that two images are the same. When two triangles have exactly the same depth, the GPU
    /// may show either one, so up to four pixels may show another triangle at the same depth. All
    /// depths and shadows must match exactly.
    fn assert_same(&self, other: &Self, what: &str) {
        assert!(self.depth == other.depth, "{what}: the depth differs");
        assert!(self.shadow == other.shadow, "{what}: the shadows differ");
        let differs = |&i: &usize| {
            self.color[i] != other.color[i]
                || self.normal[i] != other.normal[i]
                || self.motion[i] != other.motion[i]
        };
        let found = (0..self.depth.len()).filter(differs).count();
        assert!(found <= 4, "{what}: {found} pixels differ");
    }

    /// Counts the pixels with another colour, normal, motion vector, depth and shadow depth,
    /// apart from rounding.
    fn differences(&self, other: &Self) -> [usize; 5] {
        fn count<T>(a: &[T], b: &[T], differ: impl Fn(&T, &T) -> bool) -> usize {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).filter(|(a, b)| differ(a, b)).count()
        }
        let differ = |a: &[u8; 4], b: &[u8; 4]| a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > 4);
        let apart = |a: &f32, b: &f32| (a - b).abs() > 1e-3 * a.max(*b);
        [
            count(&self.color, &other.color, differ),
            count(&self.normal, &other.normal, differ),
            count(&self.motion, &other.motion, |a, b| {
                let [a, b] = [a, b].map(|own| own.map(|n| half::f16::from_bits(n).to_f32()));
                (Vec2::from(a) - Vec2::from(b)).length() > 0.05 / SIZE.x as f32
            }),
            count(&self.depth, &other.depth, apart),
            count(&self.shadow, &other.shadow, apart),
        ]
    }

    /// Finds the place in the world that each leaf pixel shows, and checks its motion vector
    /// against where the last camera saw that place.
    fn check_motion(&self, now: &Camera, last: &Camera) {
        self.check_motion_in_wind((now, calm), (last, calm), 0.1);
    }

    /// The same for leaves that move. Pass what moved them in each frame, and how many pixels a
    /// motion vector may be off. The function bends a leaf, but triangles only move its corners.
    /// Returns the fraction of vectors that would be wrong without the wind's part.
    fn check_motion_in_wind(
        &self,
        (now, moves): (&Camera, impl Fn(DVec3) -> DVec3),
        (last, moved): (&Camera, impl Fn(DVec3) -> DVec3),
        most: f64,
    ) -> f64 {
        let size = SIZE.as_dvec2();
        let world_from_clip = now.clip_from_world.as_dmat4().inverse();
        let (mut count, mut wrong, mut total) = (0, 0, 0.);
        let (mut worst, mut blown) = (0f64, 0);
        for i in (0..self.depth.len()).filter(|&i| self.leaf(i)) {
            let pixel = UVec2::new(i as u32 % SIZE.x, i as u32 / SIZE.x);
            let here = (pixel.as_dvec2() + 0.5) / size;
            let clip = (here - 0.5) * DVec2::new(2., -2.);
            let place = world_from_clip * clip.extend(f64::from(self.depth[i])).extend(1.);
            let place = place.xyz() / place.w;

            // Search for the place that moved here, then see where it was in the last frame.
            let rest = (0..40).fold(place, |rest, _| place - moves(rest));
            let seen = |place: DVec3| {
                let before = last.clip_from_world.as_dmat4() * place.extend(1.);
                before.xy() / before.w * DVec2::new(0.5, -0.5) + 0.5
            };
            let before = seen(rest + moved(rest));
            blown += usize::from(((before - seen(place)) * size).length() > most);
            let own = self.motion[i].map(|n| f64::from(half::f16::from_bits(n)));

            // Compare in pixels.
            let expected = (here - before) * size;
            count += 1;
            total += expected.length();
            let error = (DVec2::from(own) * size - expected).length();
            worst = worst.max(error);
            wrong += usize::from(error > most);
        }
        let average = total / count as f64;
        eprintln!(
            "motion: {wrong} of {count} pixels are wrong, by {worst} at worst. They moved \
             {average} pixels on average, and wind moved {blown} too far to ignore"
        );
        assert!(count > 1000 && average > 2.);
        assert!(1000 * wrong < count);
        blown as f64 / count as f64
    }

    /// Averages colours and normals over squares, with zero for pixels that show no leaf. Also
    /// counts the pixels that do.
    fn leaves(&self) -> (Vec<Vec3>, Vec<Vec3>, usize) {
        let (width, height) = (SIZE.x as usize, SIZE.y as usize);
        let zeros = vec![Vec3::ZERO; width / SQUARE * (height / SQUARE)];
        let (mut colors, mut normals, mut count) = (zeros.clone(), zeros, 0);
        for (i, (color, normal)) in self.color.iter().zip(&self.normal).enumerate() {
            if !self.leaf(i) {
                continue;
            }
            count += 1;
            let square = i / width / SQUARE * (width / SQUARE) + i % width / SQUARE;
            let part = |own: &[u8; 4]| {
                Vec3::from_array([own[0], own[1], own[2]].map(f32::from)) / (SQUARE * SQUARE) as f32
            };
            colors[square] += part(color);
            normals[square] += part(normal);
        }
        (colors, normals, count)
    }

    /// Compares the leaves with those in another shot. Returns the ratio of the pixels they
    /// cover, and how much the average colour and normal of a square differ, out of 255.
    fn compare(&self, right: &Self) -> [f32; 3] {
        let (own, right) = (self.leaves(), right.leaves());
        let differ = |a: &[Vec3], b: &[Vec3]| {
            let pairs = a.iter().zip(b).filter(|(_, b)| **b != Vec3::ZERO);
            let sum: Vec3 = pairs.clone().map(|(a, b)| (*a - *b).abs()).sum();
            sum.max_element() / pairs.count() as f32
        };
        [
            own.2 as f32 / right.2 as f32,
            differ(&own.0, &right.0),
            differ(&own.1, &right.1),
        ]
    }
}

/// The function in `wind.wesl`, for a tree at the origin.
fn sway(world: DVec3, time: f32) -> DVec3 {
    let time = f64::from(time);
    let height = (world.y / 5.).clamp(0., 1.);
    let gust = 0.6 + 0.4 * (1.3 * time).sin();
    let bend = 0.35 * gust * height * height * DVec3::new(0.8, 0., 0.6);
    let flutter = DVec3::new(5., 6., 7.) * time + 8. * world.zxy();
    bend + 0.025 * height * flutter.map(f64::sin)
}

/// No wind.
fn calm(_: DVec3) -> DVec3 {
    DVec3::ZERO
}

/// Draws every triangle of one tree at the origin, without the ground. `moves` returns how far
/// wind moves a point.
fn plain(
    device: &w::Device,
    queue: &w::Queue,
    camera: &Camera,
    moves: impl Fn(DVec3) -> DVec3,
) -> Shot {
    let screen = Screen::new(device, SIZE);
    let shader = device.create_shader_module(w::include_wgsl!("plain.wgsl"));
    let attribute = |format, offset: usize, shader_location| w::VertexAttribute {
        format,
        offset: offset as u64,
        shader_location,
    };
    let (two, three) = (w::VertexFormat::Float32x2, w::VertexFormat::Float32x3);
    let attributes = [
        attribute(three, std::mem::offset_of!(Vertex, position), 0),
        attribute(two, std::mem::offset_of!(Vertex, uv), 1),
        attribute(three, std::mem::offset_of!(Vertex, normal), 2),
        // The tree has no tangents, so reuse the tangent slot for the corner colour.
        attribute(three, std::mem::offset_of!(Vertex, tangent), 3),
    ];
    let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: None,
        entries: &[0, 1].map(|binding| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::VERTEX_FRAGMENT,
            ty: w::BindingType::Buffer {
                ty: w::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }),
    });
    let together = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = |entry: Option<&str>, targets: &[_], cull_mode| {
        device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: None,
            layout: Some(&together),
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
            fragment: entry.map(|entry| w::FragmentState {
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets,
            }),
            primitive: w::PrimitiveState {
                cull_mode,
                ..Default::default()
            },
            depth_stencil: Some(depth()),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let colors = COLORS.map(|format| Some(format.into()));
    let back = Some(w::Face::Back);
    // In the order of the tree's materials, for the camera and then for the shadow map.
    let pipelines = [
        [
            pipeline(Some("wood"), &colors, back),
            pipeline(Some("leaf"), &colors, None),
        ],
        [
            pipeline(None, &[], back),
            pipeline(Some("leaf_shadow"), &[], None),
        ],
    ];

    // Put all placements into one list of triangles for each material.
    let model = tree::tree();
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let lists = [0, 1].map(|material| {
        let mut corners: Vec<Vertex> = vec![];
        for placement in &model.scene.placements {
            let mesh = &model.meshes[placement.surface];
            if mesh.material != material {
                continue;
            }
            let place = placement.transform;
            corners.extend(mesh.faces.as_flattened().iter().map(|&i| {
                let own = mesh.vertices[i as usize];
                let rest = place.transform_point3(own.position).as_dvec3();
                let vertex = mesh.colors.get(i as usize).copied();
                let color = vertex.unwrap_or(Vec3::ONE) * placement.color.unwrap_or(Vec3::ONE);
                Vertex {
                    position: (rest + moves(rest)).as_vec3(),
                    // Placements only turn and move.
                    normal: place.transform_vector3(own.normal),
                    tangent: color.extend(0.),
                    ..own
                }
            }));
        }
        let bytes = bytemuck::cast_slice(&corners);
        (corners.len() as u32, buffer(bytes, w::BufferUsages::VERTEX))
    });

    let light = shadow_camera(sun(), (DVec3::ZERO, REACH), screen.shadow_size());
    let mut encoder = device.create_command_encoder(&Default::default());
    drop(screen.clear(&mut encoder));
    for (view, camera) in [camera, &light].into_iter().enumerate() {
        let eye = camera.view_from_world.inverse().w_axis.as_vec4();
        let uniforms = [
            bytemuck::bytes_of(&camera.clip_from_world),
            bytemuck::bytes_of(&eye),
        ]
        .map(|bytes| buffer(bytes, w::BufferUsages::UNIFORM));
        let entries = [0, 1].map(|k| w::BindGroupEntry {
            binding: k as u32,
            resource: uniforms[k].as_entire_binding(),
        });
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        });
        let mut pass = lodlets_wgpu::draw::Canvas::begin(&screen, &mut encoder, view);
        pass.set_bind_group(0, &group, &[]);
        for (pipeline, (count, corners)) in pipelines[view].iter().zip(&lists) {
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(0, corners.slice(..));
            pass.draw(0..*count, 0..1);
        }
    }
    queue.submit([encoder.finish()]);
    Shot::new(device, queue, &screen)
}

fn sun() -> Vec3 {
    Vec3::new(0.5, 0.7, 0.35).normalize()
}

/// Looks at the middle of the tree.
fn camera(distance: f64) -> Camera {
    camera_at(distance, 0.)
}

/// Moves the camera and what it looks at to one side.
fn camera_at(distance: f64, side: f64) -> Camera {
    let target = DVec3::new(side, 2.6, 0.);
    let eye = target + distance * DVec3::new(0.3, 0.2, 0.9).normalize();
    let shape = SIZE.x as f32 / SIZE.y as f32;
    let lens = perspective_infinite_reverse(0.8, shape, 0.1);
    Camera::new(look_at_mat4(eye, target, DVec3::Y), lens, SIZE)
}

/// A single tree in still air. Only the coarsest shadow maps can switch to voxels early, so most
/// tests see shadows switch with the camera.
fn scene(camera: Camera, mode: HandoffMode, triangle_error: f32) -> Scene<'static> {
    Scene {
        camera,
        sun: sun(),
        shadow_reach: REACH,
        shadow_center: DVec3::ZERO,
        trees: &[Mat4::IDENTITY],
        sway: 0.,
        wind: 1.,
        time: 0.,
        mode,
        settings: settings(ViewQuality {
            triangle_error,
            shadow_switch: 0.25,
            ..ViewQuality::HIGH
        }),
        far: None,
    }
}

/// Draws one tree with the example, without wind.
fn tree_at(app: &mut App, camera: Camera, mode: HandoffMode, triangle_error: f32) -> Totals {
    draw(app, &scene(camera, mode, triangle_error))
}

fn draw(app: &mut App, scene: &Scene) -> Totals {
    app.draw(scene).unwrap().0.expect("a report")
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn triangles_look_like_the_model() {
    let (device, queue) = open();
    triangles_look_right(&device, &queue, None);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn triangles_move_in_the_wind() {
    let (device, queue) = open();
    for time in [0.5, 2.3] {
        triangles_look_right(&device, &queue, Some(time));
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn triangles_look_the_same_with_unclipped_shadows() {
    // Devices with this feature use other shaders for shadow maps.
    match open_with(w::Features::DEPTH_CLIP_CONTROL) {
        Some((device, queue)) => {
            triangles_look_right(&device, &queue, None);
            triangles_look_right(&device, &queue, Some(2.3));
        }
        None => eprintln!("skipped, because this device lacks the feature"),
    }
}

/// Compares the example with the ordinary renderer. Pass a time to draw both in the wind.
fn triangles_look_right(device: &w::Device, queue: &w::Queue, wind: Option<f32>) {
    let mut app = start(device, queue);
    // Close up, the leaf's picture is as sharp as the formula in the ordinary renderer.
    let camera = camera(3.2);
    let scene = Scene {
        sway: wind.map_or(0., |_| SWAY),
        time: wind.unwrap_or(0.),
        ..scene(camera, HandoffMode::Mesh, 0.)
    };
    let totals = draw(&mut app, &scene);
    assert_eq!((totals.voxels, totals.meshlets.missed), ([0, 0], 0));
    let own = Shot::new(device, queue, &app.screen);
    let moves = |world| wind.map_or(DVec3::ZERO, |time| sway(world, time));
    let expected = plain(device, queue, &camera, moves);

    let far = |a: [u8; 4], b: [u8; 4]| (0..4).any(|k| a[k].abs_diff(b[k]) > 12);
    // The last number says how many out of 1000 pixels may differ.
    for (leaves, name, most) in [(false, "wood", 1), (true, "leaves", 20)] {
        let shows = |shot: &Shot, i: usize| shot.depth[i] > 0. && shot.leaf(i) == leaves;
        let pixels: Vec<_> = (0..expected.depth.len())
            .filter(|&i| shows(&expected, i))
            .collect();
        // The edges of leaves can differ slightly, and then something else shows there.
        let (same, other): (Vec<_>, Vec<_>) = pixels.iter().partition(|&&i| shows(&own, i));
        let count = |wrong: &dyn Fn(usize) -> bool| same.iter().filter(|&&i| wrong(i)).count();
        let wrong = [
            count(&|i| (own.depth[i] / expected.depth[i] - 1.).abs() > 1e-3),
            count(&|i| far(own.color[i], expected.color[i])),
            count(&|i| far(own.normal[i], expected.normal[i])),
        ];
        let (all, other) = (pixels.len(), other.len());
        eprintln!(
            "{name}: of {all} pixels, {other} show something else and {wrong:?} differ in \
             depth, colour and normal"
        );
        assert!(all > 10_000);
        assert!(100 * other < 4 * all);
        assert!(wrong.iter().all(|&n| 1000 * n < most * all));
    }

    let casters = expected.shadowed();
    let pairs = own.shadow.iter().zip(&expected.shadow);

    // Depth here goes from 1 to 0 over 120 units.
    let wrong = pairs.filter(|(a, b)| (**a - **b).abs() > 1e-4).count();
    eprintln!("shadow map: {wrong} of {casters} pixels differ");
    assert!(casters > 100_000 && 100 * wrong < 4 * casters);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn leaves_keep_their_look_when_they_turn_into_voxels() {
    let (device, queue) = open();
    // Allow larger differences from the triangle image because opaque voxels can leave gaps.
    for (solid, limits) in [(false, [0.08, 8., 15.]), (true, [0.12, 10., 20.])] {
        let source = tree::bake_with((&device, &queue), &leaves(&format!("solid: {solid}")));
        let shaders = programs(&device).unwrap();
        let mut app = App::new((&device, &queue), shaders, &source.unwrap(), SIZE).unwrap();
        // At about 16 units, triangles and voxels each draw roughly half of each leaf.
        // The finest voxels on nearby leaves then span about one pixel each.
        for (distance, mode) in [
            (14., HandoffMode::Voxels),
            (16., HandoffMode::Auto),
            (28., HandoffMode::Auto),
        ] {
            let camera = camera(distance);
            let totals = tree_at(&mut app, camera, mode, 1.);
            let own = Shot::new(&device, &queue, &app.screen);
            let expected = plain(&device, &queue, &camera, calm);
            let [area, color, normal] = own.compare(&expected);
            let shadow = own.shadowed() as f32 / expected.shadowed() as f32;
            eprintln!(
                "solid {solid}, {distance} {mode:?}: {area} of the area, {color} colour, {normal} \
                 normal, {shadow} of the shadow"
            );
            assert_eq!((totals.voxels, totals.meshlets.missed), ([1, 1], 0));
            assert!((area - 1.).abs() < limits[0] && color < limits[1] && normal < limits[2]);
            assert!((shadow - 1.).abs() < 0.08);
        }
    }
}

/// Adds `more` to the leaf settings in the example tree configuration.
fn leaves(more: &str) -> String {
    let own = "keep_area: 0.8";
    tree::CONFIG.replace(own, &format!("{own}, {more}"))
}

/// Compares the same split tree with voxel merging enabled and disabled.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn divided_trees_are_drawn_as_one_from_afar() {
    let (device, queue) = open();
    // Disable opaque voxels so random gaps don't shift when the pieces merge.
    let config = leaves("split: 16, solid: false");
    let Source::Gpu(model) = tree::bake_with((&device, &queue), &config).unwrap() else {
        panic!("the bake should stay on the GPU");
    };
    let merged = model.layout.parts.iter().position(|part| part.merges > 0);
    let merged = merged.unwrap();
    let pieces = model.layout.parts[merged].merges as u64;
    assert!(pieces > 20);
    let mut apart = model.clone();
    apart.layout.parts.remove(merged);
    apart.layout.part_meshes.remove(merged);
    apart.voxels.remove(merged);
    let mut apps = [model, apart].map(|model| {
        let programs = programs(&device).unwrap();
        App::new((&device, &queue), programs, &Source::Gpu(model), SIZE).unwrap()
    });

    let mut turned = None;
    for i in 0..40 {
        let distance = 12. * 1.04f64.powi(i);
        let camera = camera(distance);
        let shots = apps.each_mut().map(|app| {
            let totals = tree_at(app, camera, HandoffMode::Auto, 1.);
            let shot = Shot::new(&device, &queue, &app.screen);
            (totals, app.counts.draws, shot)
        });
        let [(together, draws, own), (alone, other_draws, expected)] = &shots;
        // Merging should preserve the draw count at each distance.
        assert_eq!(draws, other_draws);
        // Both versions draw the same number of meshlets.
        assert_eq!(together.meshlets, alone.meshlets);
        if together.voxels != [1, 1] {
            assert!(turned.is_none(), "the parts came back");
            assert_eq!(together.voxels, alone.voxels);
            continue;
        }

        turned.get_or_insert(distance);
        assert_eq!(alone.voxels, [pieces; 2]);
        let [area, color, normal] = own.compare(expected);
        let shadow = own.shadowed() as f32 / expected.shadowed() as f32;
        eprintln!(
            "{distance}: {area} of the area, {color} colour, {normal} normal, {shadow} of the \
             shadow"
        );
        assert!((area - 1.).abs() < 0.03 && color < 4. && normal < 8.);
        assert!((shadow - 1.).abs() < 0.03);
    }
    // The last leaves switch to voxels about 19 units from the camera.
    let turned = turned.unwrap();
    assert!((17. ..24.).contains(&turned), "drawn as one from {turned}");
}

/// Trees in the same slot use the same memory for their voxel sizes. Cameras must forget those
/// of a tree that is gone.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn trees_in_reused_slots_look_like_new_ones() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let mode = HandoffMode::Voxels;
    let (mut kept, mut steps) = (0, 0);
    // Try many distances, because the last voxel size matters only close to where it changes.
    for i in 0..24 {
        let distance = 16. * 1.04f64.powi(i);
        let (near, own) = (camera(0.6 * distance), camera(distance));
        let empty = Scene {
            trees: &[],
            ..scene(near, mode, 1.)
        };
        // The first tree in a scene without any.
        app.draw(&empty).unwrap();
        app.draw(&empty).unwrap();
        tree_at(&mut app, own, mode, 1.);
        let slot = app.objects.slot(ObjectId(0));
        let expected = Shot::new(&device, &queue, &app.screen);

        // The same tree, but another one had its slot in the last frame.
        let tree = app.objects.get(slot.unwrap()).unwrap().object;
        app.draw(&empty).unwrap();
        app.objects.insert(Object {
            id: ObjectId(7),
            ..tree
        });
        app.draw(&empty).unwrap();
        assert_eq!(app.objects.slot(ObjectId(7)), slot);
        app.objects.remove(ObjectId(7));
        tree_at(&mut app, own, mode, 1.);
        assert_eq!(app.objects.slot(ObjectId(0)), slot);
        let found = Shot::new(&device, &queue, &app.screen);
        assert!(found == expected, "differs at a distance of {distance}");

        // A tree that stays must keep its voxel size for a little longer.
        tree_at(&mut app, near, mode, 1.);
        tree_at(&mut app, own, mode, 1.);
        let stayed = Shot::new(&device, &queue, &app.screen);
        kept += usize::from(stayed.color != expected.color);
        steps += 1;
    }
    eprintln!("{kept} of {steps} trees kept their voxel size");
    assert!(kept > 0 && kept < steps);
}

/// Draws the same frames twice, once with distant trees listed by the GPU and once with every
/// tree on its own.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn trees_look_the_same_in_a_crowd() {
    let (device, queue) = open();
    let mut apps = [true, false].map(|crowds| (crowds, start(&device, &queue)));
    let mut trees: Vec<_> = (0..400)
        .map(|i| {
            let (x, z) = ((i % 20) as f32 - 10., (i / 20) as f32 - 10.);
            let turn = Quat::from_rotation_y(2.4 * i as f32);
            // Some are stretched, and some are mirrored.
            let wide = if i % 7 == 0 { -0.8 } else { 1. };
            let scale = Vec3::new(wide, 0.8 + 0.02 * (i % 20) as f32, 1.);
            let place = Vec3::new(7. * x, 0., 7. * z);
            Mat4::from_scale_rotation_translation(scale, turn, place)
        })
        .collect();
    let (mut crowds, mut objects, mut worst) = (0, 0, [0; 5]);
    let mut wrong = 0;
    // The camera backs away until everything is voxels, and moves to the side.
    for i in 0..48 {
        // One tree moves for a few frames and another disappears.
        if (20..24).contains(&i) {
            trees[45].w_axis.x += 0.5;
        }
        if i == 30 {
            trees.pop();
        }
        let own = Scene {
            shadow_reach: 60.,
            trees: &trees,
            sway: SWAY,
            wind: if i < 36 { 1. } else { 0.5 },
            time: 0.05 * i as f32,
            ..scene(
                camera_at(10. * 1.08f64.powi(i), 0.3 * f64::from(i)),
                HandoffMode::Auto,
                1.,
            )
        };
        let shots = apps.each_mut().map(|(crowds, app)| {
            let settings = FrameSettings {
                crowds: *crowds,
                ..own.settings
            };
            let totals = draw(app, &Scene { settings, ..own });
            (
                Shot::new(&device, &queue, &app.screen),
                totals.meshlets.drawn,
                app.counts,
            )
        });
        let [(together, drawn, counts), (alone, expected, others)] = &shots;
        crowds += counts.crowds;
        objects += counts.objects;
        assert_eq!(others.crowds, 0);
        let found = together.differences(alone);
        eprintln!("{i}: {counts:?}, {drawn:?} instead of {expected:?}, {found:?} pixels differ");
        wrong += usize::from(drawn != expected);
        for (worst, found) in worst.iter_mut().zip(found) {
            *worst = found.max(*worst);
        }
    }
    eprintln!("{crowds} crowds, {objects} objects, {worst:?} pixels at worst, {wrong} counts");
    assert!(crowds > 100 && objects > 1000);
    // Rounding may move single pixels, but never a whole tree or a meshlet.
    assert!(worst.iter().all(|&own| own < 30) && wrong == 0);
}

/// Checks that the trees look the same across draw orders and pass limits. Also checks early
/// depth tests when the GPU can skip hidden pixels before shading them.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn trees_look_the_same_in_slices() {
    let plain = open();
    let early = open_with(w::Features::SHADER_EARLY_DEPTH_TEST);
    if early.is_none() {
        eprintln!("this device lacks early depth tests");
    }
    let devices = [0, 1, 4, 8].map(|allowed| (allowed, &plain)).into_iter();
    let devices = devices.chain(early.iter().map(|own| (4, own)));
    let mut apps: Vec<_> = devices
        .map(|(allowed, own)| (allowed, own, start(&own.0, &own.1)))
        .collect();
    // Move the trees closer together so many overlap in the image.
    let mut trees = forest(40);
    for tree in &mut trees {
        tree.w_axis.x *= 0.2;
        tree.w_axis.z *= 0.2;
    }
    let mut worst = [0; 5];
    // Track each configuration's highest slice count, highest pass count and number of frames that
    // used more than one pass.
    let mut used = vec![(0, 0, 0); apps.len()];
    for i in 0..40 {
        trees[100].w_axis.x += 0.3;
        let camera = camera_at(60. * 1.05f64.powi(i), 0.3 * f64::from(i));
        let own = Scene {
            shadow_reach: 60.,
            trees: &trees,
            ..scene(camera, HandoffMode::Auto, 1.)
        };
        // Run once with the GPU listing distant trees and once with the CPU doing it.
        for crowds in [true, false] {
            let shots = apps.iter_mut().map(|(allowed, (device, queue), app)| {
                let settings = FrameSettings {
                    crowds,
                    voxel_passes: *allowed,
                    ..own.settings
                };
                let totals = draw(app, &Scene { settings, ..own });
                let shot = Shot::new(device, queue, &app.screen);
                (shot, totals, app.counts.passes)
            });
            let shots: Vec<_> = shots.collect();
            let (whole, expected, passes) = &shots[0];
            assert_eq!((expected.slices, *passes), (1, 1));
            for ((sliced, totals, passes), used) in shots.iter().zip(&mut used).skip(1) {
                assert_eq!(totals.voxels, expected.voxels);
                // Changing the pass limit should leave the same number of slices occupied. Some
                // slices can be empty, so fewer slices may contain voxels than there are passes.
                assert_eq!(totals.slices, shots[1].1.slices);
                assert!(
                    totals.slices >= (*passes).min(4),
                    "{} slices",
                    totals.slices
                );
                let found = sliced.differences(whole);
                eprintln!(
                    "{i}: {} slices, {passes} passes, {found:?} pixels differ",
                    totals.slices
                );
                used.0 = used.0.max(totals.slices);
                used.1 = used.1.max(*passes);
                used.2 += usize::from(*passes > 1);
                for (worst, found) in worst.iter_mut().zip(found) {
                    *worst = found.max(*worst);
                }
            }
        }
    }
    eprintln!("slices, passes and split images: {used:?}, {worst:?} pixels at worst");
    for ((allowed, ..), (slices, passes, split)) in apps.iter().zip(&used).skip(1) {
        assert_eq!((slices, passes), (&8, allowed));
        // Views with few trees should take just one pass, even with a higher limit.
        assert!(*allowed == 1 || (5..80).contains(split), "{split} images");
    }
    // Allow a few pixels to differ due to rounding.
    assert!(worst.iter().all(|&own| own < 30));
}

/// Rows of trees around the origin.
fn forest(side: i32) -> Vec<Mat4> {
    let place = |i: i32| {
        Vec3::new(
            (i % side - side / 2) as f32,
            0.,
            (i / side - side / 2) as f32,
        )
    };
    let trees = (0..side * side).map(|i| {
        let turn = Quat::from_rotation_y(2.4 * i as f32);
        Mat4::from_rotation_translation(turn, 7. * place(i))
    });
    trees.collect()
}

/// Cameras share the objects' data in one submission, so none may change it for another.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn cameras_do_not_disturb_each_other() {
    let (device, queue) = open();
    // Without another camera, with one that is prepared first, and with one that comes last.
    let mut apps = [None, Some(true), Some(false)].map(|first| (first, start(&device, &queue)));
    let mut trees = forest(16);
    for i in 0..10 {
        trees[100].w_axis.x += 0.3;
        // One of the cameras is close when the other is far away.
        let (near, far) = (camera_at(9., 0.2 * f64::from(i)), camera(400.));
        for (own, other) in [(near, far), (far, near)] {
            let shots = apps.each_mut().map(|(first, app)| {
                app.other = first.map(|first| (other, first));
                let scene = Scene {
                    shadow_reach: 60.,
                    trees: &trees,
                    ..scene(own, HandoffMode::Auto, 1.)
                };
                draw(app, &scene);
                assert!(app.counts.crowds > 0);
                Shot::new(&device, &queue, &app.screen)
            });
            assert!(shots[0].shadowed() > 1000);
            shots[1].assert_same(&shots[0], &format!("prepared before, frame {i}"));
            shots[2].assert_same(&shots[0], &format!("prepared after, frame {i}"));
        }
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn shadows_that_stay_the_same_are_stored() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let mut trees = forest(30);
    // How many frames draw the shadows again.
    let mut redrawn = |trees: &[Mat4], frames: u32, turn: f64| {
        let mut count = 0;
        for i in 0..frames {
            let angle = turn * f64::from(i);
            let eye = DVec3::new(0., 30., 60.);
            let ahead = DVec3::new(angle.sin(), -0.5, -angle.cos());
            let mut camera = camera(60.);
            let place = look_at_mat4(eye, eye + ahead, DVec3::Y);
            camera = Camera::new(place, camera.clip_from_view, SIZE);
            let mut scene = Scene {
                shadow_reach: 60.,
                trees,
                ..scene(camera, HandoffMode::Auto, 1.)
            };
            scene.settings.store_shadows = true;
            app.draw(&scene).unwrap();
            count += u32::from(!app.stored);
        }
        assert!(app.counts.crowds > 0 && app.counts.objects > 0);
        count
    };
    // Voxels may still load in the first frames.
    redrawn(&trees, 10, 0.);
    assert_eq!(redrawn(&trees, 100, 0.), 0, "a still camera");
    assert_eq!(redrawn(&trees, 60, 0.1), 0, "a camera that turns");

    // Moving the first tree takes one redraw. The next two belong to groups that also change
    // on the following frame, so each needs three redraws before reuse resumes. The last tree
    // is outside the shadow map.
    for (i, count) in [(675, 1), (315, 3), (585, 3), (0, 0)] {
        trees[i].w_axis.x += 0.5;
        assert_eq!(redrawn(&trees, 10, 0.), count, "tree {i} moves");
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn each_pixel_of_a_leaf_is_drawn_once_while_it_changes() {
    let (device, queue) = open();
    let source = tree::bake((&device, &queue)).unwrap();
    // Draw both, then only the triangles of leaves, then only their voxels.
    let shots = [[true, true], [true, false], [false, true]].map(|[triangles, voxels]| {
        let mut shaders = programs(&device).unwrap();
        if !triangles {
            shaders.leaf = Program {
                source: NOTHING.into(),
                vertex: "vertex",
                solid: "camera",
                tested: "camera",
                shadow: None,
                always_fades: false,
                resources: None,
            };
        }
        if !voxels {
            shaders.programs.voxels = VoxelProgram {
                source: NOTHING.into(),
                vertex: "vertex",
                early_depth: None,
                clipped: "camera",
                camera: "camera",
                shadow: "shadow",
                resources: None,
            };
        }
        let mut app = App::new((&device, &queue), shaders, &source, SIZE).unwrap();
        tree_at(&mut app, camera(16.), HandoffMode::Auto, 1.);
        Shot::new(&device, &queue, &app.screen)
    });

    let count = |own: &dyn Fn([bool; 3]) -> bool| {
        let pixels = 0..shots[0].depth.len();
        let shows = pixels.map(|i| shots.each_ref().map(|shot| shot.leaf(i)));
        shows.filter(|&shows| own(shows)).count()
    };
    let [both, triangles, voxels] = [0, 1, 2].map(|k| count(&|shows| shows[k]));
    let twice = count(&|[_, triangles, voxels]| triangles && voxels);
    let lost = count(&|[both, triangles, voxels]| both != (triangles || voxels));
    eprintln!("{both} pixels: {triangles} triangles, {voxels} voxels, {twice} twice, {lost} lost");
    assert!(5 * triangles.min(voxels) > both && both > 10_000);
    assert_eq!((twice, lost), (0, 0));
}

/// At 32 units, the shared tree voxels draw about three quarters of the samples. The trunk
/// triangles and leaf voxels draw the rest.
const SHARED: &str = "
voxlets: { edges: [0.02, 0.04, 0.08, 0.16, 0.32] }
shared: { tree: { finest: 0.04 } }
tags:
  Wood: { lod: [meshlets, tree] }
  Leaf: { lod: [meshlets, voxlets, tree], keep_area: 0.8, split: 16 }
";

/// Draws a tree from 32 units away and returns a pixel mask and the distinct colours in it. Pass
/// `None` for triangles or an entry point from `tests/custom/owners.wesl` for voxels. Each voxel
/// colour encodes a random seed.
fn owners(
    gpu: (&w::Device, &w::Queue),
    source: &Source,
    voxels: Option<&'static str>,
) -> (Vec<bool>, HashSet<[u8; 4]>) {
    owners_in(gpu, source, voxels, "vertex")
}

/// Like [`owners`], but lets the test choose the vertex shader for the voxel boxes.
fn owners_in(
    (device, queue): (&w::Device, &w::Queue),
    source: &Source,
    voxels: Option<&'static str>,
    vertex: &'static str,
) -> (Vec<bool>, HashSet<[u8; 4]>) {
    let mut shaders = programs(device).unwrap();
    let program = |source: String| Program {
        source: source.into(),
        vertex: "vertex",
        solid: "camera",
        tested: "camera",
        shadow: None,
        always_fades: false,
        resources: None,
    };
    let triangles = match voxels {
        Some(_) => program(NOTHING.into()),
        None => program(custom("triangles")),
    };
    shaders.leaf = triangles.clone();
    shaders.programs.meshlets = triangles;
    shaders.programs.voxels = VoxelProgram {
        source: custom("owners").into(),
        vertex,
        early_depth: None,
        clipped: voxels.unwrap_or("rest"),
        camera: voxels.unwrap_or("rest"),
        shadow: "shadow",
        resources: None,
    };
    if voxels.is_none() {
        shaders.programs.voxels.source = NOTHING.into();
        shaders.programs.voxels.camera = "camera";
        shaders.programs.voxels.clipped = "camera";
    }

    let mut app = App::new((device, queue), shaders, source, SIZE).unwrap();
    tree_at(&mut app, camera(32.), HandoffMode::Auto, 1.);
    let [seeds, marks]: [Vec<[u8; 4]>; 2] =
        [0, 1].map(|i| read(device, queue, &app.screen.colors[i]));
    let marks: Vec<_> = marks.iter().map(|pixel| pixel[3] == 255).collect();
    let seeds = seeds.iter().zip(&marks).filter(|(_, own)| **own);
    let seeds = seeds.map(|(&seed, _)| seed).collect();
    (marks, seeds)
}

/// Overlapping leaf parts need independent random seeds. If they all skip the same samples, the
/// tree looks thinner during the switch.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn parts_stay_independent_while_their_voxels_are_shared() {
    let (device, queue) = open();
    let gpu = (&device, &queue);
    let config = SHARED.replace("split: 16", "split: 16, merge: false");
    let source = tree::bake_with(gpu, &config).unwrap();
    let parts = source.layout().parts.iter();
    let leaves = parts
        .filter(|part| part.policy.lod.own == Use::Both)
        .count();
    let [shared, own] = ["share", "rest"].map(|kind| owners(gpu, &source, Some(kind)).1.len());
    eprintln!("{leaves} parts with leaves use {own} seeds, and the shared voxels {shared}");
    assert_eq!(shared, 1);
    assert!(leaves > 4 && own > leaves / 2);
}

/// Checks that shared voxels take pixels from the trunk triangles and leaf voxels without leaving
/// gaps or drawing any of those pixels twice.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn each_pixel_of_a_tree_is_drawn_once_while_its_voxels_are_shared() {
    let (device, queue) = open();
    let gpu = (&device, &queue);
    let source = tree::bake_with(gpu, SHARED).unwrap();
    let apart = SHARED.replace(", tree]", "]");
    let apart = tree::bake_with(gpu, &apart).unwrap();
    let [shared, leaves, trunk] =
        [Some("share"), Some("rest"), None].map(|voxels| owners(gpu, &source, voxels).0);
    let whole_trunk = owners(gpu, &apart, None).0;

    let count = |own: &dyn Fn(usize) -> bool| (0..shared.len()).filter(|&i| own(i)).count();
    // Check for gaps where the leaf and whole-tree boxes overlap on screen.
    let boxes = ["share_box", "rest_box"].map(|kind| owners(gpu, &source, Some(kind)).0);
    let inside = |i: usize| boxes[0][i] && boxes[1][i];
    let both = count(&|i| shared[i] && leaves[i]);
    let neither = count(&|i| inside(i) && !shared[i] && !leaves[i]);
    let share = count(&|i| inside(i) && shared[i]) as f32 / count(&inside) as f32;
    let twice = count(&|i| trunk[i] && shared[i]);
    let lost = count(&|i| whole_trunk[i] && !trunk[i] && !shared[i]);
    let [left, all] = [&trunk, &whole_trunk].map(|own| count(&|i| own[i]));
    eprintln!(
        "{share} of {} pixels are shared, {both} drawn twice, {neither} lost. {left} of {all} \
         trunk pixels remain, {twice} drawn twice, {lost} lost",
        count(&inside)
    );
    assert!((0.1..0.9).contains(&share) && count(&inside) > 5000);
    assert!(left > 50 && left < all);
    assert_eq!([both, neither, twice, lost], [0; 4]);
}

/// Drawing the visible faces of a large box should reveal the same voxels as tracing every pixel in
/// its enclosing rectangle.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn the_faces_of_a_box_cover_all_its_voxels() {
    let (device, queue) = open();
    let gpu = (&device, &queue);
    let source = tree::bake_with(gpu, SHARED).unwrap();
    let hits = |vertex| owners_in(gpu, &source, Some("share_hits"), vertex).0;
    let [faces, flat] = ["vertex", "flat_vertex"].map(hits);
    let covered = flat.iter().filter(|&&own| own).count();
    let apart = faces.iter().zip(&flat).filter(|(a, b)| a != b).count();
    eprintln!("{apart} of {covered} pixels differ");
    // Rounding face corners to the pixel grid can shift a few rays across an edge.
    assert!(covered > 3000 && apart < covered / 500);
}

/// Compares the tree with and without shared voxels as the camera moves away.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn trees_keep_their_look_when_their_voxels_are_shared() {
    let (device, queue) = open();
    let gpu = (&device, &queue);
    let mut apps = [SHARED.to_owned(), SHARED.replace(", tree]", "]")].map(|config| {
        let source = tree::bake_with(gpu, &config).unwrap();
        App::new(gpu, programs(&device).unwrap(), &source, SIZE).unwrap()
    });
    let mut started = None;
    let mut finished = None;
    // Stop before the tree covers too few squares for a useful comparison.
    for i in 0..24 {
        let distance = 20. * 1.05f64.powi(i);
        let camera = camera(distance);
        let shots = apps.each_mut().map(|app| {
            let totals = tree_at(app, camera, HandoffMode::Auto, 1.);
            (totals, Shot::new(&device, &queue, &app.screen))
        });
        let [(totals, own), (_, expected)] = &shots;
        // During the switch, expect one box for the merged leaves and one for the whole tree.
        let camera_draws = (totals.voxels[0], totals.meshlets.drawn[0] > 0);
        match camera_draws {
            (1, true) => assert!(started.is_none(), "the leaves came back at {distance}"),
            (2, true) => assert!(finished.is_none(), "the parts came back at {distance}"),
            (1, false) => _ = finished.get_or_insert(distance),
            // Nearby leaf pieces may still be switching to voxels independently.
            _ => assert!(
                started.is_none() && distance < 26.,
                "{distance}: {totals:?}"
            ),
        }
        if camera_draws == (2, true) {
            started.get_or_insert(distance);
        }

        // Use the empty scene to exclude background squares from the colour comparison.
        let empty = draw(
            &mut apps[1],
            &Scene {
                trees: &[],
                ..scene(camera, HandoffMode::Auto, 1.)
            },
        );
        assert_eq!(empty.voxels, [0, 0]);
        let ground = Shot::new(&device, &queue, &apps[1].screen);
        let [own_squares, expected_squares, ground_squares] =
            [own, expected, &ground].map(|shot| squares(&shot.color));
        let (mut differ, mut tree, mut count) = (0., 0., 0);
        for ((a, b), c) in own_squares
            .iter()
            .zip(&expected_squares)
            .zip(&ground_squares)
        {
            if b != c {
                differ += (*a - *b).abs().max_element();
                tree += (*c - *b).abs().max_element();
                count += 1;
            }
        }
        let shadow = own.shadowed() as f32 / expected.shadowed() as f32;
        let (differ, tree) = (differ / count as f32, tree / count as f32);
        eprintln!(
            "{distance}: {camera_draws:?}, {differ} apart where the tree changes the ground by \
             {tree}, in {count} squares. {shadow} of the shadow"
        );
        assert!(count > 10 && differ < 0.15 * tree, "{distance}");
        assert!((shadow - 1.).abs() < 0.05, "{distance}");
    }
    // Shared voxels start to appear near 26 units and take over by about 40.
    let (started, finished) = (started.unwrap(), finished.unwrap());
    eprintln!("from {started} to {finished}");
    assert!((22. ..30.).contains(&started) && (36. ..46.).contains(&finished));
}

/// Returns the mean colour of each square of [`SQUARE`] by [`SQUARE`] pixels.
fn squares(image: &[[u8; 4]]) -> Vec<Vec3> {
    let width = SIZE.x as usize;
    let mut colors = vec![Vec3::ZERO; image.len() / (SQUARE * SQUARE)];
    for (i, pixel) in image.iter().enumerate() {
        let square = i / width / SQUARE * (width / SQUARE) + i % width / SQUARE;
        let color = Vec3::from_array([pixel[0], pixel[1], pixel[2]].map(f32::from));
        colors[square] += color / (SQUARE * SQUARE) as f32;
    }
    colors
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn motion_vectors_follow_the_camera() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    for (distance, mode) in [(3.2, HandoffMode::Mesh), (14., HandoffMode::Voxels)] {
        let (last, now) = (
            camera(distance),
            camera_at(1.02 * distance, 0.02 * distance),
        );
        tree_at(&mut app, last, mode, 1.);
        tree_at(&mut app, now, mode, 1.);
        Shot::new(&device, &queue, &app.screen).check_motion(&now, &last);
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn motion_vectors_follow_the_wind() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let (last, now) = (camera(3.2), camera_at(3.25, 0.05));
    let windy = |camera, time, mode| Scene {
        sway: SWAY,
        time,
        ..scene(camera, mode, 0.)
    };
    draw(&mut app, &windy(last, 1., HandoffMode::Mesh));
    draw(&mut app, &windy(now, 1.4, HandoffMode::Mesh));
    let shot = Shot::new(&device, &queue, &app.screen);
    let blown = shot.check_motion_in_wind((&now, |p| sway(p, 1.4)), (&last, |p| sway(p, 1.)), 3.);
    assert!(blown > 0.7);

    // Trees made of voxels stand still. Triangles that replace them were there too.
    draw(&mut app, &windy(last, 1.5, HandoffMode::Voxels));
    draw(&mut app, &windy(now, 1.6, HandoffMode::Mesh));
    let shot = Shot::new(&device, &queue, &app.screen);
    let blown = shot.check_motion_in_wind((&now, |p| sway(p, 1.6)), (&last, calm), 3.);
    assert!(blown > 0.7);

    // The wind can also change its strength between two frames.
    let weaker = |camera, time, wind| Scene {
        wind,
        ..windy(camera, time, HandoffMode::Mesh)
    };
    draw(&mut app, &weaker(last, 1.7, 0.9));
    draw(&mut app, &weaker(now, 1.8, 0.4));
    let shot = Shot::new(&device, &queue, &app.screen);
    let moves = (|p| 0.4 * sway(p, 1.8), |p| 0.9 * sway(p, 1.7));
    let blown = shot.check_motion_in_wind((&now, moves.0), (&last, moves.1), 3.);
    assert!(blown > 0.7);

    // After a frame without any drawing, the old strength no longer counts.
    draw(&mut app, &weaker(last, 1., 0.3));
    app.renderer.collect(|_| true);
    draw(&mut app, &weaker(now, 1.4, 1.));
    let shot = Shot::new(&device, &queue, &app.screen);
    let moves = (|p| sway(p, 1.4), |p| sway(p, 1.));
    let blown = shot.check_motion_in_wind((&now, moves.0), (&last, moves.1), 3.);
    assert!(blown > 0.7);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn wind_leaves_nothing_out() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let trees = [0., -3., -6.].map(|z| Mat4::from_translation(Vec3::new(0.4 * z, 0., z)));
    // Each view cuts through the trees at its edges, and so does the shadow map.
    let (mut fewest, mut hidden) = (f32::INFINITY, 0);
    for (distance, side, triangle_error) in [
        (0.6, 3.6, 0.),
        (1.2, 0.5, 0.),
        (2., -1.8, 1.),
        (3., 2.6, 0.),
        (6., -4.5, 1.),
        (7., 0., 4.),
    ] {
        for time in [0.4, 1.7, 3.3] {
            // Nothing can be skipped if leaves might have come from very far away.
            let [own, all] = [SWAY, 1e4].map(|sway| {
                let scene = Scene {
                    shadow_reach: 2.5,
                    trees: &trees,
                    sway,
                    time,
                    ..scene(camera_at(distance, side), HandoffMode::Mesh, triangle_error)
                };
                // The second frame can use the depth of the first.
                draw(&mut app, &scene);
                let totals = draw(&mut app, &scene).meshlets;
                assert_eq!(totals.missed, 0);
                (totals, Shot::new(&device, &queue, &app.screen))
            });
            let share = own.0.drawn[0] as f32 / all.0.drawn[0] as f32;
            eprintln!("{distance} {side} {time}: {:?} of {:?}", own.0, all.0);
            assert_eq!(all.0.hidden, 0);
            if triangle_error == 0. {
                // The camera and the light see it from different sides, so equal numbers mean
                // that neither skips what faces away.
                assert_eq!(all.0.drawn[0], all.0.drawn[1]);
            }
            assert!(2 * own.0.drawn[1] < all.0.drawn[1]);
            assert!(own.1.color == all.1.color && own.1.normal == all.1.normal);
            assert!(own.1.depth == all.1.depth && own.1.motion == all.1.motion);
            assert!(own.1.shadow == all.1.shadow);
            (fewest, hidden) = (fewest.min(share), hidden + own.0.hidden);
        }
    }
    assert!(fewest < 0.7 && hidden > 0);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn wind_dies_down_before_leaves_turn_into_voxels() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let mut moved = |distance, mode| {
        let shots = [SWAY, 0.].map(|sway| {
            let scene = Scene {
                sway,
                time: 2.3,
                ..scene(camera(distance), mode, 1.)
            };
            let totals = draw(&mut app, &scene);
            let shot = Shot::new(&device, &queue, &app.screen);
            (shot, totals)
        });
        let [windy, calm] = &shots;
        let pixels = windy.0.depth.iter().zip(&calm.0.depth);
        let casters = windy.0.shadow.iter().zip(&calm.0.shadow);
        let count = pixels.filter(|(a, b)| a != b).count();
        let shadows = casters.filter(|(a, b)| a != b).count();
        eprintln!("{distance} {mode:?}: {count} pixels and {shadows} in the shadow map moved");
        ([count, shadows], windy.1.voxels)
    };
    let near = moved(6., HandoffMode::Auto);
    assert!(near.0[0] > 10_000 && near.0[1] > 100_000 && near.1 == [0, 0]);
    let middle = moved(9., HandoffMode::Auto);
    assert!(middle.0[0] > 1000 && middle.1 == [0, 0]);
    // Triangles and voxels each draw a part of the leaves here.
    assert_eq!(moved(16., HandoffMode::Auto), ([0, 0], [1, 1]));
    assert_eq!(moved(6., HandoffMode::Voxels), ([0, 0], [1, 1]));
}

/// Compiles one of the shaders in `tests/custom`.
fn custom(module: &str) -> String {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/custom");
    let mut resolver = StandardResolver::new(folder);
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    let module = format!("package::{module}").parse().unwrap();
    compiler.compile_module(&module).unwrap().to_string()
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn triangles_and_voxels_read_the_numbers_of_their_tree() {
    let (device, queue) = open();
    let source = tree::bake((&device, &queue)).unwrap();
    let mut shaders = programs(&device).unwrap();
    let triangles = Program {
        source: custom("triangles").into(),
        vertex: "vertex",
        solid: "camera",
        tested: "camera",
        shadow: None,
        always_fades: false,
        resources: None,
    };
    shaders.leaf = triangles.clone();
    shaders.programs.meshlets = triangles;
    shaders.programs.voxels = VoxelProgram {
        source: custom("voxels").into(),
        vertex: "vertex",
        early_depth: None,
        clipped: "camera",
        camera: "camera",
        shadow: "shadow",
        resources: None,
    };
    let mut app = App::new((&device, &queue), shaders, &source, SIZE).unwrap();

    // Each third of the image contains one tree. Its ID comes from the example's `custom` field.
    let trees = [-8., 0., 8.].map(|x| Mat4::from_translation(Vec3::new(x, 0., 0.)));
    for (mode, blue) in [(HandoffMode::Mesh, 0), (HandoffMode::Voxels, 255)] {
        let mut scene = scene(camera(20.), mode, 1.);
        scene.trees = &trees;
        draw(&mut app, &scene);
        let image: Vec<[u8; 4]> = read(&device, &queue, &app.screen.colors[1]);
        let mut covered = [0; 3];
        for (i, pixel) in image.iter().enumerate().filter(|(_, p)| p[3] == 255) {
            let tree = i % SIZE.x as usize * 3 / SIZE.x as usize;
            assert_eq!(pixel[..2], [tree as u8, 0], "{mode:?}");
            covered[tree] += usize::from(pixel[2] == blue);
        }
        eprintln!("{mode:?}: {covered:?} pixels");
        assert!(covered.iter().all(|&n| n > 1000));
    }
}

/// Draws until this many far meshes are ready and have faded in.
fn wait_for_far_meshes(app: &mut App, scene: &Scene, count: usize) {
    let mut done = 0;
    for _ in 0..6000 {
        let (_, far) = app.draw(scene).unwrap();
        assert_eq!(far.failed, 0);
        done = if far.ready == count { done + 1 } else { 0 };
        if done == 32 {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the far meshes take too long");
}

/// Each square we check must show more than 78% of the expected leaf pixels.
/// At 130 units, a tree nearly fills a square, so a missing tree usually fails this check.
const LEAST: f64 = 0.78;

/// Returns the lowest ratio of observed to expected leaf pixel counts across overlapping
/// squares. Comparing small regions helps catch a single missing tree in a grove.
fn least_leaves(own: &Shot, expected: &Shot) -> f64 {
    // Combine four 16×16 blocks per square, sliding one block at a time.
    let (across, down) = (SIZE.x as usize / SQUARE, SIZE.y as usize / SQUARE);
    let [own, expected] = [own, expected].map(|shot| {
        let mut quarters = vec![0; across * down];
        for i in (0..shot.depth.len()).filter(|&i| shot.leaf(i)) {
            let (x, y) = (i % SIZE.x as usize, i / SIZE.x as usize);
            quarters[y / SQUARE * across + x / SQUARE] += 1;
        }
        let starts = (0..down - 1).flat_map(|y| (0..across - 1).map(move |x| y * across + x));
        let squares = starts.map(|i| [0, 1, across, across + 1].map(|k| quarters[i + k]));
        let squares = squares.map(|four| four.iter().sum::<u32>());
        squares.collect::<Vec<_>>()
    });
    // Skip squares with 200 or fewer expected leaf pixels. Small changes at the edge
    // of a tree can otherwise cause large swings in the ratio.
    let pairs = own.iter().zip(&expected).filter(|(_, all)| **all > 200);
    let parts = pairs.map(|(&own, &all)| f64::from(own) / f64::from(all));
    let (count, least) = parts.fold((0, f64::INFINITY), |(n, least), own| {
        (n + 1, least.min(own))
    });
    assert!(count > 0, "there are no leaves");
    least
}

/// Rows of trees, 5 units apart, on the square of ground for one far mesh.
fn grove(side: i32, corner: Vec3) -> Vec<Mat4> {
    let place = |i: i32| 5. * Vec3::new((i % side) as f32, 0., (i / side) as f32) + 2.;
    let trees = (0..side * side).map(|i| corner + place(i).with_y(0.));
    trees.map(Mat4::from_translation).collect()
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn trees_can_move_away_from_their_far_mesh() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let trees = grove(6, Vec3::ZERO);
    let still = Scene {
        shadow_reach: 24.,
        settings: settings(ViewQuality::LOW),
        far: Some(0.3),
        trees: &trees,
        ..scene(camera(130.), HandoffMode::Auto, 1.)
    };
    // A small step, and one to other ground.
    for (step, groups) in [(Vec3::new(0.7, 0., 0.4), 1), (Vec3::new(-20., 0., 0.), 2)] {
        wait_for_far_meshes(&mut app, &still, 1);
        assert_eq!(app.counts.far_draws, 1);
        let mut moved = trees.clone();
        moved[14] = Mat4::from_translation(step) * moved[14];

        // This scene never had a far mesh.
        let mut fresh = start(&device, &queue);
        let alone = |trees| Scene {
            far: None,
            trees,
            ..still
        };
        draw(&mut fresh, &alone(&trees));
        for frame in 0..3 {
            let trees = &moved;
            app.draw(&Scene { trees, ..still }).unwrap();
            assert_eq!(
                app.counts.far_draws, 0,
                "the mesh shows the tree in its old place"
            );
            let own = Shot::new(&device, &queue, &app.screen);
            assert!(draw(&mut fresh, &alone(&moved)).voxels[0] >= 36);
            let expected = Shot::new(&device, &queue, &fresh.screen);
            let found = own.differences(&expected);
            eprintln!("{step}, frame {frame}: {found:?} pixels differ");
            assert!(found.iter().all(|&own| own < 30));
        }

        // The next mesh shows the tree in its new place.
        let trees = &moved;
        let scene = Scene { trees, ..still };
        wait_for_far_meshes(&mut app, &scene, groups);
        assert_eq!(draw(&mut app, &scene).voxels[0], 0);
        assert_eq!(app.counts.far_draws, groups);
        let own = Shot::new(&device, &queue, &app.screen);
        let least = least_leaves(&own, &Shot::new(&device, &queue, &fresh.screen));
        eprintln!("{step}: the new mesh has at least {least} of the leaves in every square");
        assert!(least > LEAST);
    }
}

/// Checks that the far mesh includes the trunk when the whole tree shares voxels, even with trunk
/// fading disabled.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn shared_voxels_bring_trunks_into_a_far_mesh() {
    let (device, queue) = open();
    let gpu = (&device, &queue);
    let trees = grove(6, Vec3::ZERO);
    let scene = Scene {
        shadow_reach: 24.,
        settings: settings(ViewQuality {
            fade_out: 0.,
            ..ViewQuality::LOW
        }),
        trees: &trees,
        ..scene(camera(130.), HandoffMode::Auto, 1.)
    };
    // Only trees without shared voxels should need separate trunk draws.
    for (config, trunks) in [
        (SHARED.to_owned(), false),
        (SHARED.replace(", tree]", "]"), true),
    ] {
        let source = tree::bake_with(gpu, &config).unwrap();
        let mut app = App::new(gpu, programs(&device).unwrap(), &source, SIZE).unwrap();
        assert_eq!(draw(&mut app, &scene).voxels[0], 36);
        assert_eq!(app.counts.material_draws > 0, trunks);
        let expected = Shot::new(&device, &queue, &app.screen);

        let far = Scene {
            far: Some(0.3),
            ..scene
        };
        wait_for_far_meshes(&mut app, &far, 1);
        assert_eq!(draw(&mut app, &far).voxels[0], 0);
        assert_eq!(app.counts.far_draws, 1);
        assert_eq!(app.counts.material_draws > 0, trunks);
        let least = least_leaves(&Shot::new(&device, &queue, &app.screen), &expected);
        eprintln!("trunks: {trunks}, at least {least} of the voxels in every square");
        assert!(least > LEAST);
    }
}

/// Far meshes have only the leaves.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn trunks_stay_with_a_far_mesh() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let trees = grove(6, Vec3::ZERO);
    let mut scene = Scene {
        shadow_reach: 24.,
        settings: settings(ViewQuality {
            // Trunks never fade.
            fade_out: 0.,
            ..ViewQuality::LOW
        }),
        trees: &trees,
        ..scene(camera(130.), HandoffMode::Auto, 1.)
    };
    // Looks straight ahead at the height of the bare trunks, which start below all branches.
    // Leaves further up can hide different parts of a trunk.
    let target = DVec3::new(14.5, 0.7, 14.5);
    let eye = target + 130. * DVec3::new(0.3, 0., 0.95).normalize();
    let place = look_at_mat4(eye, target, DVec3::Y);
    scene.camera = Camera::new(place, scene.camera.clip_from_view, SIZE);
    let world_from_clip = scene.camera.clip_from_world.as_dmat4().inverse();
    let bare = |i: usize, depth: f32| {
        let pixel = DVec2::new((i % SIZE.x as usize) as f64, (i / SIZE.x as usize) as f64);
        let at = (pixel + 0.5) / SIZE.as_dvec2() * DVec2::new(2., -2.) + DVec2::new(-1., 1.);
        depth > 0. && (world_from_clip.project_point3(at.extend(depth.into())).y) < 1.
    };
    let empty = Scene {
        trees: &[],
        ..scene
    };
    app.draw(&empty).unwrap();
    let ground = Shot::new(&device, &queue, &app.screen);
    let wood = |shot: &Shot| -> Vec<bool> {
        let pixels = shot.color.iter().zip(&ground.color).enumerate();
        let pixels = pixels.map(|(i, (a, b))| !shot.leaf(i) && a != b && bare(i, shot.depth[i]));
        pixels.collect()
    };
    let count = |pixels: &[bool]| pixels.iter().filter(|&&own| own).count();

    draw(&mut app, &scene);
    draw(&mut app, &scene);
    let alone = Shot::new(&device, &queue, &app.screen);
    let expected = wood(&alone);
    for crowds in [true, false] {
        scene.far = Some(0.3);
        scene.settings.crowds = crowds;
        wait_for_far_meshes(&mut app, &scene, 1);
        assert_eq!(
            (app.counts.far_draws, app.counts.crowds),
            (1, usize::from(crowds))
        );
        // The mesh has replaced all leaves.
        assert_eq!(draw(&mut app, &scene).voxels[0], 0);
        let own = Shot::new(&device, &queue, &app.screen);
        let found = wood(&own);
        let both = expected.iter().zip(&found).filter(|(a, b)| **a && **b);
        let (all, found, both) = (count(&expected), count(&found), both.count());
        let shadow = own.differences(&alone)[4];
        eprintln!("{found} pixels of wood instead of {all}, {both} in both, {shadow} of shadow");
        assert!(all > 100 && 50 * both > 49 * all && 50 * found < 51 * all);
        assert!(alone.shadowed() > 1000 && shadow < 30);
    }

    // The test really does look at trunks, because they are gone when they can fade.
    scene.settings.quality.fade_out = 100.;
    app.draw(&scene).unwrap();
    let faded = wood(&Shot::new(&device, &queue, &app.screen));
    assert!(10 * count(&faded) < count(&expected));
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn trees_come_back_when_their_far_mesh_is_dropped() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let mut plain = start(&device, &queue);
    let corners = [(-64., 0.), (-32., 0.), (0., 0.), (32., 0.)];
    let trees = corners.map(|(x, z)| grove(4, Vec3::new(x, 0., z))).concat();
    let mut scene = Scene {
        shadow_reach: 24.,
        settings: settings(ViewQuality::LOW),
        far: Some(0.3),
        trees: &trees,
        ..scene(camera(130.), HandoffMode::Auto, 1.)
    };
    wait_for_far_meshes(&mut app, &scene, 4);
    assert_eq!(app.counts.far_draws, 4);

    let (mut frame, mut least) = (0, f64::INFINITY);
    let mut check = |bytes: u64| {
        app.far_bytes = bytes;
        scene.camera = camera_at(130., 20. * (0.05 * f64::from(frame)).sin());
        let (_, far) = app.draw(&scene).unwrap();
        plain.draw(&Scene { far: None, ..scene }).unwrap();
        let own = Shot::new(&device, &queue, &app.screen);
        least = least.min(least_leaves(
            &own,
            &Shot::new(&device, &queue, &plain.screen),
        ));
        // Far meshes and voxels don't cover exactly the same pixels.
        assert!(
            least > LEAST,
            "frame {frame}: only {least} of the leaves in a square"
        );
        frame += 1;
        far.ready
    };
    for _ in 0..2 {
        // Room for a single mesh.
        for _ in 0..30 {
            assert_eq!(check(1), 1);
        }
        // Room for all of them, until they have faded in again.
        let mut done = 0;
        for _ in 0..2000 {
            done += usize::from(check(512 << 20) == 4);
            if done == 32 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(done, 32, "the far meshes take too long");
    }
    eprintln!("at least {least} of the leaves in every square, in {frame} frames");
}

/// Trees belong to the tile that has their origin, but reach into the next one.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn trees_are_drawn_across_the_edge_of_their_tile() {
    let (device, queue) = open();
    let shape = SIZE.x as f32 / SIZE.y as f32;
    let lens = perspective_infinite_reverse(0.8, shape, 0.1);
    let half = f64::from(0.4f32.tan() * shape).atan();
    for mode in [HandoffMode::Mesh, HandoffMode::Voxels] {
        // The last one handles the trees one by one, each with its own bounds.
        let shots = [(0., true), (16., true), (0., false)].map(|(shift, crowds)| {
            let mut app = start(&device, &queue);
            // The trees stand just inside of the edge at 32, or in the middle of a tile. They are
            // so close together that only their leaves reach into view, and not even a sphere
            // around their origins.
            let at = |x: f64, z: f64| DVec3::new(x - shift, 2.6, z);
            let trees: Vec<_> = (0..5)
                .map(|i| at(31.9, -2. - 0.1 * f64::from(i)).with_y(0.).as_vec3())
                .map(Mat4::from_translation)
                .collect();
            // The left edge of the image runs along the edge of the tile, a little further out.
            let eye = at(32.3, 8.);
            let ahead = DVec3::new((half + 0.001).sin(), 0., -(half + 0.001).cos());
            let camera = Camera::new(look_at_mat4(eye, eye + ahead, DVec3::Y), lens, SIZE);
            for tree in &trees {
                let place = camera.clip_from_world * tree.w_axis;
                assert!(place.x < -place.w, "the origin is in view");
            }
            let mut scene = Scene {
                trees: &trees,
                ..scene(camera, mode, 1.)
            };
            scene.settings.crowds = crowds;
            draw(&mut app, &scene);
            let expected = if crowds { (0, 1) } else { (5, 0) };
            assert_eq!((app.counts.objects, app.counts.crowds), expected);
            Shot::new(&device, &queue, &app.screen)
        });
        let found = shots[0].differences(&shots[2]);
        eprintln!("{mode:?}: {found:?} pixels differ without crowds");
        assert!(found.iter().all(|&own| own < 30));
        let [edge, middle, _] = shots.each_ref().map(|shot| {
            let leaves = (0..shot.depth.len()).filter(|&i| shot.leaf(i));
            leaves.count()
        });
        eprintln!("{mode:?}: {edge} pixels of leaves at the edge, {middle} in the middle");
        assert!(middle > 5000 && edge.abs_diff(middle) * 50 < middle);
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_hundred_thousand_trees_are_all_drawn() {
    const COUNT: u64 = 100_000;
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let place = |i: i32| Vec3::new((i % 317 - 158) as f32, 0., (i / 317 - 158) as f32);
    let trees = (0..COUNT as i32).map(|i| Mat4::from_translation(4.5 * place(i)));
    let trees: Vec<_> = trees.collect();
    // From high above, everything is in view.
    let eye = DVec3::new(0., 1750., 1.);
    let lens = camera(1.).clip_from_view;
    let camera = Camera::new(look_at_mat4(eye, DVec3::ZERO, DVec3::Y), lens, SIZE);
    for tree in &trees {
        let place = camera.clip_from_world * tree.w_axis;
        assert!(place.x.abs() < place.w && place.y.abs() < place.w);
    }
    let mut shoot = |crowds: bool| {
        let mut scene = Scene {
            shadow_reach: 420.,
            trees: &trees,
            ..scene(camera, HandoffMode::Auto, 1.)
        };
        scene.settings.crowds = crowds;
        // Later frames reuse the lists and the voxel sizes of the first.
        for _ in 0..3 {
            let voxels = match app.draw(&scene) {
                Ok((totals, _)) => totals.expect("a report").voxels,
                // Too many for the device is fine, as long as the app hears about it.
                Err(error) => {
                    let error = format!("{error:#}");
                    assert!(error.contains("but this device allows"), "{error}");
                    eprintln!("skipped: {error}");
                    return None;
                }
            };
            eprintln!("{:?}, {voxels:?} voxels", app.counts);
            assert_eq!(voxels[0], COUNT);
        }
        let shot = Shot::new(&device, &queue, &app.screen);
        Some((app.counts, shot))
    };
    let (Some((counts, own)), Some((others, expected))) = (shoot(true), shoot(false)) else {
        return;
    };
    // Grouping distant trees in larger tiles should bring the crowd count below 1,000.
    assert!((100..1000).contains(&counts.crowds) && counts.objects < 1000);
    assert_eq!((others.crowds, others.objects), (0, COUNT as usize));
    // The number alone could hide that one tile is drawn twice and another isn't. A missing tile
    // changes about 60 pixels.
    let found = own.differences(&expected);
    let leaves = (0..own.depth.len()).filter(|&i| own.leaf(i)).count();
    eprintln!("{found:?} pixels differ, and {leaves} show leaves");
    assert!(leaves > 50_000 && found.iter().all(|&own| own < 10));
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn far_meshes_look_like_the_trees() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    // All of these stand on the same square of ground, so they share one far mesh.
    let trees: Vec<_> = (0..36)
        .map(|i| {
            let (x, z) = ((i % 6) as f32, (i / 6) as f32);
            Mat4::from_translation(Vec3::new(5. * x + 2., 0., 5. * z + 2.))
        })
        .collect();
    let mut scene = Scene {
        camera: camera(130.),
        sun: sun(),
        shadow_reach: 24.,
        shadow_center: DVec3::ZERO,
        trees: &trees,
        sway: 0.,
        wind: 0.,
        time: 0.,
        mode: HandoffMode::Auto,
        settings: settings(ViewQuality::LOW),
        far: None,
    };
    let (alone, _) = app.draw(&scene).unwrap();
    let expected = Shot::new(&device, &queue, &app.screen);
    let alone = alone.expect("a report");
    assert!(alone.voxels[0] >= 36);

    // Making the mesh takes several frames, and then it fades in over several more.
    scene.far = Some(0.3);
    let (mut totals, mut done) = (alone, 0);
    for _ in 0..3000 {
        let (next, far) = app.draw(&scene).unwrap();
        assert_eq!(far.failed, 0);
        (totals, done) = (next.unwrap_or(totals), done + far.ready);
        if done == 32 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(done, 32, "the far mesh takes too long");
    let own = Shot::new(&device, &queue, &app.screen);
    let [area, color, normal] = own.compare(&expected);
    eprintln!("far mesh: {area} of the area, {color} colour, {normal} normal");
    assert_eq!(totals.voxels[0], 0);
    assert!((area - 1.).abs() < 0.08 && color < 8. && normal < 15.);

    let last = std::mem::replace(&mut scene.camera, camera_at(130., 2.));
    app.draw(&scene).unwrap();
    let own = Shot::new(&device, &queue, &app.screen);
    own.check_motion(&scene.camera, &last);

    // The mesh fades in with distance. It makes no difference whether the CPU handles the trees
    // one by one.
    let (mut partly, mut meshes) = (0, 0);
    for i in 0..30 {
        let mut shoot = |crowds: bool| {
            scene.camera = camera(45. + 3. * f64::from(i));
            scene.settings.crowds = crowds;
            // The first frame is only for the voxel sizes that the next one starts from.
            draw(&mut app, &scene);
            let totals = draw(&mut app, &scene);
            let shot = Shot::new(&device, &queue, &app.screen);
            (shot, app.counts, totals.voxels[0])
        };
        let (alone, others, expected) = shoot(false);
        let (together, counts, voxels) = shoot(true);
        assert_eq!((others.crowds, others.objects), (0, 36));
        assert_eq!((counts.far_draws, voxels), (others.far_draws, expected));
        let found = together.differences(&alone);
        assert!(found.iter().all(|&own| own < 30), "{i}: {found:?}");
        meshes += counts.far_draws;
        let crowd = (counts.objects, counts.crowds) == (0, 1);
        partly += usize::from(crowd && counts.far_draws == 1 && voxels > 0);
        // Once the mesh stands for them, the trees have to be a crowd.
        assert!(crowd || counts.far_draws == 0);
    }
    eprintln!("{meshes} of 30 frames have the far mesh, and {partly} have voxels too");
    assert!(meshes < 30 && partly > 0);

    // Trees out of view count too. From far away they are voxels as well, so the mesh stays.
    let lens = scene.camera.clip_from_view;
    let looks_at = |eye: DVec3, target: DVec3| {
        let place = look_at_mat4(eye, target, DVec3::Y);
        Camera::new(place, lens, SIZE)
    };
    let mut draws = |scene: &Scene| {
        let totals = draw(&mut app, scene);
        (app.counts.far_draws, totals.voxels[0])
    };
    // The edge of the image goes through the middle of the trees.
    let beside = looks_at(DVec3::new(15., 15., 130.), DVec3::new(-72., 0., 15.));
    scene.camera = beside;
    assert_eq!(draws(&scene), (1, 0));
    // From between the trees, those behind the camera are too close to be voxels.
    scene.camera = looks_at(DVec3::new(14.5, 3., 14.5), DVec3::new(60., 3., 14.5));
    assert_eq!(draws(&scene).0, 0);
    // Some trees really were out of view.
    (scene.camera, scene.far) = (beside, None);
    let (drawn, voxels) = draws(&scene);
    assert_eq!(drawn, 0);
    assert!(voxels > 0 && voxels < alone.voxels[0]);
}

/// Compares each frame with and without grouping. The trees are sparse enough that most groups
/// need tiles larger than the smallest size.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn scattered_trees_look_the_same_in_a_crowd() {
    compare_scattered_trees(tree::CONFIG);
}

/// Checks that grouping scattered trees into crowds preserves each frame as the trees switch to
/// shared voxels.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn scattered_trees_with_shared_voxels_look_the_same_in_a_crowd() {
    compare_scattered_trees(SHARED);
}

fn compare_scattered_trees(config: &str) {
    const COUNT: usize = 3000;
    let (device, queue) = open();
    let gpu = (&device, &queue);
    let mut apps = [true, false].map(|crowds| {
        let source = tree::bake_with(gpu, config).unwrap();
        let app = App::new(gpu, programs(&device).unwrap(), &source, SIZE);
        (crowds, app.unwrap())
    });
    let mut state = 1u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / (1 << 24) as f32
    };
    // Scatter trees across a square of hills 2.4 km on each side.
    let mut trees: Vec<_> = (0..COUNT)
        .map(|_| {
            let (x, z) = (2400. * (random() - 0.5), 2400. * (random() - 0.5));
            let y = 40. * (0.004 * x).sin() * (0.005 * z).cos();
            let turn = Quat::from_rotation_y(6. * random());
            let scale = Vec3::splat(0.8 + 0.6 * random());
            Mat4::from_scale_rotation_translation(scale, turn, Vec3::new(x, y, z))
        })
        .collect();
    let lens = camera(1.).clip_from_view;
    let (mut worst, mut fewest) = ([0; 5], usize::MAX);
    // Turn and climb from a low viewpoint to a view straight down over the whole forest.
    for i in 0..36 {
        let part = f64::from(i) / 35.;
        let eye = DVec3::new(4., 45. * 90f64.powf(part), 9.);
        let angle = 5. * part;
        let ahead = DVec3::new(angle.sin(), 0., angle.cos());
        let target = eye + ahead.lerp(-DVec3::Y, part) - 0.05 * DVec3::Y;
        // Exercise tile updates by moving some trees across boundaries and removing others.
        for tree in trees.iter_mut().skip(i as usize % 7).step_by(400) {
            tree.w_axis.x += 11.;
        }
        trees.truncate(COUNT - 10 * i as usize);
        let own = Scene {
            shadow_reach: 420.,
            trees: &trees,
            sway: SWAY,
            time: 0.05 * i as f32,
            ..scene(
                Camera::new(look_at_mat4(eye, target, DVec3::Z), lens, SIZE),
                HandoffMode::Auto,
                1.,
            )
        };
        let shots = apps.each_mut().map(|(crowds, app)| {
            let settings = FrameSettings {
                crowds: *crowds,
                ..own.settings
            };
            let totals = draw(app, &Scene { settings, ..own });
            let shot = Shot::new(&device, &queue, &app.screen);
            (shot, totals, app.counts)
        });
        let [(together, totals, counts), (alone, expected, others)] = &shots;
        let found = together.differences(alone);
        let leaves = (0..alone.depth.len()).filter(|&i| alone.leaf(i)).count();
        eprintln!("{i}: {counts:?}, {found:?} of {leaves} pixels differ");
        assert_eq!(totals.meshlets.drawn, expected.meshlets.drawn);
        assert_eq!(others.crowds, 0);
        assert!(leaves > 100 && counts.objects < others.objects);
        for (worst, found) in worst.iter_mut().zip(found) {
            *worst = found.max(*worst);
        }
        fewest = fewest.min(counts.objects + counts.crowds);
        // Both rendering paths should include every remaining tree in the overhead view.
        if i == 35 {
            let all = trees.len() as u64;
            assert_eq!([totals.voxels[0], expected.voxels[0]], [all; 2]);
            assert_eq!(others.objects, trees.len());
        }
    }
    eprintln!("{worst:?} pixels at worst, and at least {fewest} crowds and single trees");
    // Allow a few pixels to differ because of rounding.
    assert!(worst.iter().all(|&own| own < 30) && fewest < 150);
}

/// For both a single tree and a forest, a coarse shadow map can use voxels while the camera still
/// draws nearby trees as triangles.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn coarse_shadow_maps_draw_only_voxels() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let one = vec![Mat4::IDENTITY];
    let many = forest(30);
    for (trees, name) in [(&one, "one tree"), (&many, "a forest")] {
        let mut shoot = |reach: f32, mode: HandoffMode, change: &dyn Fn(&mut Scene)| {
            let mut own = Scene {
                shadow_reach: reach,
                trees,
                ..scene(camera(4.), mode, 1.)
            };
            change(&mut own);
            draw(&mut app, &own);
            let totals = draw(&mut app, &own);
            let shot = Shot::new(&device, &queue, &app.screen);
            (shot, totals, app.counts.crowds)
        };
        let same = |_: &mut Scene| {};
        let coarse = shoot(150., HandoffMode::Auto, &same);
        let fine = shoot(30., HandoffMode::Auto, &same);
        assert_eq!(coarse.2 > 0, trees.len() > 1);

        // Compare the coarse map with a forced voxel render and check that the camera still draws
        // triangles.
        let voxels = shoot(150., HandoffMode::Voxels, &same);
        assert!(coarse.0.shadow == voxels.0.shadow, "{name}");
        assert_eq!(coarse.1.meshlets.drawn[1], voxels.1.meshlets.drawn[1]);
        assert_eq!(coarse.1.voxels[1], voxels.1.voxels[1]);
        assert!(coarse.1.meshlets.drawn[0] > voxels.1.meshlets.drawn[0]);
        assert_eq!(coarse.1.meshlets.drawn[0], fine.1.meshlets.drawn[0]);
        assert_eq!(coarse.1.voxels[0], fine.1.voxels[0]);
        assert!(coarse.0.depth == fine.0.depth, "{name}");

        let triangles = shoot(150., HandoffMode::Mesh, &same);
        assert!(coarse.1.meshlets.drawn[1] < triangles.1.meshlets.drawn[1]);
        if trees.len() == 1 {
            // The voxel shadow should cover about the same area as a detailed triangle shadow.
            let sharp = shoot(REACH, HandoffMode::Mesh, &same);
            let area = |shot: &Shot, reach: f32| shot.shadowed() as f32 * reach.powi(2);
            let sharp = area(&sharp.0, REACH);
            let ratios = [&coarse, &triangles].map(|own| area(&own.0, 150.) / sharp);
            eprintln!("voxels and triangles cover {ratios:?} times the right area");
            assert!((0.95..1.05).contains(&ratios[0]));
        }

        // Nearby trees still cast triangle shadows in detailed maps.
        let voxels = shoot(30., HandoffMode::Voxels, &same);
        assert!(fine.1.meshlets.drawn[1] > voxels.1.meshlets.drawn[1]);

        // Keep triangles for swaying trees because voxels cannot sway, and when switching is
        // disabled.
        let sways = shoot(150., HandoffMode::Auto, &|own| own.sway = SWAY);
        assert!(sways.1.meshlets.drawn[1] > coarse.1.meshlets.drawn[1]);
        let never = shoot(150., HandoffMode::Auto, &|own| {
            own.settings.quality.voxel_switch = 0.;
        });
        assert_eq!(never.1.voxels, [0; 2]);
        assert!(never.0.shadow == triangles.0.shadow, "{name}");
    }
}

/// If the shared tree voxels are too coarse for the shadow map, the leaves can cast shadows with
/// their finer voxels while the trunk still casts a shadow with triangles.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn leaves_cast_shadows_with_their_own_voxels() {
    let (device, queue) = open();
    let source = tree::bake_with((&device, &queue), SHARED).unwrap();
    let shaders = programs(&device).unwrap();
    let mut app = App::new((&device, &queue), shaders, &source, SIZE).unwrap();
    // At this scale the finest leaf voxels span 1.4 shadow map pixels. Shared voxels span twice
    // that.
    let reach = app.screen.shadow_size().x as f32 / 140.;
    let many = forest(16);
    for (trees, name) in [(&vec![Mat4::IDENTITY], "one tree"), (&many, "a forest")] {
        let mut shoot = |mode: HandoffMode, shadow_switch: f32| {
            let mut own = Scene {
                shadow_reach: reach,
                trees,
                ..scene(camera(4.), mode, 1.)
            };
            own.settings.quality.shadow_switch = shadow_switch;
            draw(&mut app, &own);
            let totals = draw(&mut app, &own);
            (Shot::new(&device, &queue, &app.screen), totals)
        };
        let triangles = shoot(HandoffMode::Mesh, 2.);
        let follows = shoot(HandoffMode::Auto, 1.);
        let own = shoot(HandoffMode::Auto, 2.);

        // The camera should see the same geometry. Only the leaves switch to voxels in the shadow
        // map.
        assert!(own.0.depth == follows.0.depth, "{name}");
        assert_eq!(own.1.meshlets.drawn[0], follows.1.meshlets.drawn[0]);
        let drawn = [&triangles, &follows, &own].map(|shot| shot.1.meshlets.drawn[1]);
        let voxels = [&follows, &own].map(|shot| shot.1.voxels[1]);
        eprintln!("{name}: {drawn:?} meshlets and {voxels:?} voxel boxes in shadow maps");
        assert!(0 < drawn[2] && 2 * drawn[2] < drawn[1], "{name}");
        assert!(voxels[1] > 0, "{name}");
        let covers = own.0.shadowed() as f32 / triangles.0.shadowed() as f32;
        eprintln!("the voxels cover {covers} times the area");
        assert!((0.9..1.1).contains(&covers), "{name}");
    }
}

/// Walking through the forest changes which trees the camera draws as triangles. The coarse map
/// keeps using voxels and can reuse the same shadows.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn coarse_shadow_maps_ignore_a_walking_camera() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let trees = forest(30);
    let mut redrawn = |reach: f32| {
        let mut count = 0;
        for i in -10..40 {
            // Wait for voxel loading to finish so only camera motion can cause redraws.
            let eye = DVec3::new(1.3 + 0.5 * f64::from(i.max(0)), 9., 2.1);
            let place = look_at_mat4(eye, eye + DVec3::new(0., -0.3, -1.), DVec3::Y);
            let lens = camera(1.).clip_from_view;
            let mut scene = Scene {
                shadow_reach: reach,
                trees: &trees,
                ..scene(Camera::new(place, lens, SIZE), HandoffMode::Auto, 1.)
            };
            scene.settings.store_shadows = true;
            app.draw(&scene).unwrap();
            count += u32::from(i > 0 && !app.stored);
        }
        count
    };
    assert_eq!(redrawn(150.), 0);
    assert!(redrawn(60.) > 10);
}

/// Checks how closely reused shadows match freshly drawn ones as the camera walks through
/// a forest and trees switch between triangles and voxels.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn stored_shadows_stay_close_to_fresh_ones() {
    let (device, queue) = open();
    let mut apps = [start(&device, &queue), start(&device, &queue)];
    let mut trees = forest(30);
    // Draw the same scene with shadow storage off and on.
    let mut shoot = |trees: &[Mat4], walk: f64, mode: HandoffMode, sway: f32, far: Option<f32>| {
        let eye = DVec3::new(1.3 + walk, 9., 2.1);
        let lens = perspective_infinite_reverse(0.8, SIZE.x as f32 / SIZE.y as f32, 0.1);
        let place = look_at_mat4(eye, eye + DVec3::new(0., -0.3, -1.), DVec3::Y);
        let mut own = Scene {
            shadow_reach: 60.,
            trees,
            sway,
            time: walk as f32,
            far,
            ..scene(Camera::new(place, lens, SIZE), mode, 1.)
        };
        let shots = [0, 1].map(|i| {
            own.settings.store_shadows = i == 1;
            apps[i].draw(&own).unwrap();
            Shot::new(&device, &queue, &apps[i].screen)
        });
        (shots, apps[1].stored)
    };

    // Use a full switch from triangles to voxels as a baseline for counting changed pixels.
    let [triangles, voxels] = [HandoffMode::Mesh, HandoffMode::Voxels].map(|mode| {
        for _ in 0..3 {
            shoot(&trees, 0., mode, 0., None);
        }
        shoot(&trees, 0., mode, 0., None).0[0].shadow.clone()
    });
    let apart = |a: &[f32], b: &[f32]| {
        let differ = |(a, b): &(&f32, &f32)| (*a - *b).abs() > 1e-3 * a.max(**b);
        a.iter().zip(b).filter(differ).count()
    };
    let all = apart(&triangles, &voxels);

    for (sway, far, least) in [(0., None, 32), (SWAY, None, 10), (0., Some(0.3), 32)] {
        for _ in 0..10 {
            shoot(&trees, 0., HandoffMode::Auto, sway, far);
        }
        let (mut kept, mut worst) = (0, [0; 2]);
        for i in 0..40 {
            // Moving a tree should update its shadow immediately.
            let moves = i % 20 == 19;
            if moves {
                trees[465].w_axis.x += 1.;
            }
            let walk = 0.05 * f64::from(i);
            let ([fresh, own], stored) = shoot(&trees, walk, HandoffMode::Auto, sway, far);
            let found = apart(&fresh.shadow, &own.shadow);
            // Distant meshes may load a frame apart. They only affect the camera image.
            let image = fresh.differences(&own);
            assert!(image[0] < 30 || far.is_some(), "{image:?} at {i}");
            // Nearby swaying trees always get fresh shadows, even when other shadows are reused.
            assert!(!moves || !stored || sway > 0., "a tree has moved");
            kept += u32::from(stored);
            worst[usize::from(stored)] = found.max(worst[usize::from(stored)]);
        }
        eprintln!("{kept} of 40 frames kept their shadows, {worst:?} of {all} pixels at worst");
        assert!((least..40).contains(&kept));
        // Allow a small fraction of the baseline pixel changes when reusing shadows.
        assert!(worst[0] < 30 && worst[1] < all / 400);
        assert!(worst[1] > 0, "no tree was switching");
    }
}

/// Checks that a shadow map following the camera through a forest reuses stored shadows
/// and stays close to a fresh rendering.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn shadow_maps_that_follow_the_camera_are_reused() {
    let (device, queue) = open();
    let mut apps = [start(&device, &queue), start(&device, &queue)];
    let trees = forest(30);
    let reach = 40.;
    let size = apps[0].screen.shadow_size().x;
    let texel = 2. * f64::from(reach) / f64::from(size);
    // World directions for moving right and up across the shadow map.
    let across = DVec3::Y.cross(sun().as_dvec3()).normalize();
    let up = sun().as_dvec3().cross(across);

    let mut shoot = |step: DVec3, (mode, sway): (HandoffMode, f32), store: bool| {
        // Move in whole texels to keep the two pixel grids aligned. Movement along the light
        // also tests the depth conversion.
        let moved = step.x * texel * across + step.y * texel * up + step.z * sun().as_dvec3();
        let eye = DVec3::new(1.3, 9., 2.1) + DVec3::new(moved.x, 0., moved.z);
        let lens = perspective_infinite_reverse(0.8, SIZE.x as f32 / SIZE.y as f32, 0.1);
        let place = look_at_mat4(eye, eye + DVec3::new(0., -0.3, -1.), DVec3::Y);
        let mut own = Scene {
            shadow_reach: reach,
            shadow_center: moved,
            trees: &trees,
            sway,
            time: step.x as f32,
            ..scene(Camera::new(place, lens, SIZE), mode, 1.)
        };
        let shots = [0, 1].map(|i| {
            own.settings.store_shadows = i == 1 && store;
            apps[i].draw(&own).unwrap();
            Shot::new(&device, &queue, &apps[i].screen).shadow
        });
        (shots, apps[1].stored)
    };
    let apart = |a: &[f32], b: &[f32]| {
        let differ = |(a, b): &(&f32, &f32)| (*a - *b).abs() > 1e-3 * a.max(**b);
        a.iter().zip(b).filter(differ).count()
    };

    // Allow for rounding. During a switch between triangles and voxels, pixel coordinates
    // affect which representation draws each pixel, so a shifted map can differ more.
    for (mode, sway, most, least) in [
        (HandoffMode::Mesh, 0., 5000, 50),
        (HandoffMode::Voxels, 0., 5000, 50),
        (HandoffMode::Auto, 0., 100, 40),
        (HandoffMode::Auto, SWAY, 100, 30),
    ] {
        let own = (mode, sway);
        for _ in 0..10 {
            shoot(DVec3::ZERO, own, false);
        }
        let first = shoot(DVec3::ZERO, own, false).0[0].clone();
        let (mut kept, mut worst, mut last) = (0, [0; 2], vec![]);
        for i in 0..60 {
            let step = f64::from(i) * DVec3::new(3., -1., 0.02);
            let ([fresh, own], stored) = shoot(step, own, true);
            let found = apart(&fresh, &own);
            kept += u32::from(stored);
            worst[usize::from(stored)] = found.max(worst[usize::from(stored)]);
            last = fresh;
        }
        // Measure the error relative to the change between the first and last fresh maps.
        let all = apart(&first, &last);
        eprintln!("{mode:?} {sway}: kept in {kept} of 60 frames, {worst:?} of {all} pixels");
        assert!(worst.iter().all(|&own| own < all / most), "{mode:?} {sway}");
        // Expect some redraws at startup and as the map approaches the stored layer's edge.
        assert!((least..60).contains(&kept), "{kept} for {mode:?} {sway}");
    }
}

/// After a camera jump, the tree's shadow should match a fresh drawing even if the stored
/// shadow caught the tree midway through a switch to voxels.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn stored_shadows_follow_a_camera_that_jumps() {
    let (device, queue) = open();
    let mut apps = [start(&device, &queue), start(&device, &queue)];
    let mut shoot = |away: f64, mode: HandoffMode, frames: u32| {
        let shots = [0, 1].map(|i| {
            let mut own = scene(camera(away), mode, 1.);
            own.settings.store_shadows = i == 1;
            for _ in 0..frames {
                draw(&mut apps[i], &own);
            }
            Shot::new(&device, &queue, &apps[i].screen)
        });
        shots[0].differences(&shots[1])[4]
    };
    // Load the tree's voxels at both distances before comparing shadows.
    shoot(100., HandoffMode::Voxels, 3);
    shoot(3., HandoffMode::Voxels, 3);

    let mut most = 0;
    for mode in [HandoffMode::Auto, HandoffMode::Mesh] {
        for i in 0..24 {
            // Store the shadow, back away slightly, then jump close to the tree.
            let away = 8. * 1.15f64.powi(i);
            shoot(away, mode, 3);
            most = shoot(1.04 * away, mode, 2).max(most);
            let found = shoot(3., mode, 2);
            assert!(
                found < 30,
                "{found} pixels after a jump from {away} in {mode:?}"
            );
        }
    }
    eprintln!("up to {most} pixels were out of date before a jump");
    assert!(most > 0, "the tree never changed");
}

/// Turning in place should preserve shadows for trees scaled equally in all directions.
/// Walking or zooming changes their apparent size, so some frames need new shadows.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn moving_among_trees_mostly_keeps_their_shadows() {
    let (device, queue) = open();
    let mut app = start(&device, &queue);
    let trees = forest(30);
    // Start each camera motion at the same spot in the forest.
    let camera = |turn: f64, walk: f64, zoom: f32| {
        let eye = DVec3::new(1.3 + walk, 9., 2.1);
        let ahead = DVec3::new(turn.sin(), -0.3, -turn.cos());
        let lens = perspective_infinite_reverse(0.8 * zoom, SIZE.x as f32 / SIZE.y as f32, 0.1);
        Camera::new(look_at_mat4(eye, eye + ahead, DVec3::Y), lens, SIZE)
    };
    fn own(camera: Camera, trees: &[Mat4]) -> Scene<'_> {
        Scene {
            shadow_reach: 60.,
            trees,
            ..scene(camera, HandoffMode::Auto, 1.)
        }
    }
    let mut redrawn = |trees: &[Mat4], step: [f64; 3]| {
        let mut count = 0;
        for i in -10..40 {
            // Give the voxels time to load before counting redraws.
            let [turn, walk, zoom] = step.map(|step| step * f64::from(i.max(0)));
            let mut scene = own(camera(turn, walk, 1. + zoom as f32), trees);
            scene.settings.store_shadows = true;
            app.draw(&scene).unwrap();
            count += u32::from(i > 0 && !app.stored);
        }
        count
    };
    assert_eq!(redrawn(&trees, [0.; 3]), 0, "a still camera");
    assert_eq!(redrawn(&trees, [0.1, 0., 0.]), 0, "a camera that turns");
    // Small steps accumulate until the renderer needs fresh shadows.
    for (step, name) in [([0., 0.05, 0.], "walks"), ([0., 0., 0.005], "zooms")] {
        let count = redrawn(&trees, step);
        eprintln!("a camera that {name} draws new shadows in {count} of 39 frames");
        assert!((2..13).contains(&count), "{count} for a camera that {name}");
    }
    assert_eq!(redrawn(&trees, [0., 2., 0.]), 39, "a camera that races");

    // Flatten each tree along one axis so turning can change its apparent size. If they were much
    // flatter, this shadow map would be coarse enough to always draw them as voxels.
    let flat = trees
        .iter()
        .map(|tree| *tree * Mat4::from_scale(Vec3::new(1., 1., 0.8)));
    let flat: Vec<_> = flat.collect();
    assert_eq!(redrawn(&flat, [0.1, 0., 0.]), 39, "among flat trees");

    // Draw fresh shadow maps to check that turning changes only a few pixels,
    // while walking changes many more.
    let mut fresh = start(&device, &queue);
    let mut shoot = |camera| {
        for _ in 0..3 {
            draw(&mut fresh, &own(camera, &trees));
        }
        Shot::new(&device, &queue, &fresh.screen)
    };
    let first = shoot(camera(0., 0., 1.));
    for turn in [0.5, 1.7, 3., 4.4] {
        let found = shoot(camera(turn, 0., 1.)).differences(&first)[4];
        eprintln!("{found} pixels of the shadow map differ after turning by {turn}");
        assert!(found < 30);
    }
    let found = shoot(camera(0., 2., 1.)).differences(&first)[4];
    eprintln!("{found} pixels of the shadow map differ after walking");
    assert!(found > 100);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn staged_recording_preserves_each_policy_and_refreshes_depth() {
    use lodlets_wgpu::draw::Stage;
    let (device, queue) = open();
    for policy in ["meshlets", "voxlets", "meshlets, voxlets"] {
        let config = format!(
            "voxlets: {{ edges: [0.02,0.04,0.08] }}\ntags:\n  Wood: {{ lod: [{policy}] }}\n  Leaf: {{ lod: [{policy}] }}"
        );
        let source = tree::bake_with((&device, &queue), &config).unwrap();
        let mut app =
            App::new((&device, &queue), programs(&device).unwrap(), &source, SIZE).unwrap();
        let mut view = scene(camera(16.), HandoffMode::Auto, 0.5);
        view.settings.list_bytes = 64 << 10;
        view.settings.crowds = false;
        let trees = [Mat4::IDENTITY, Mat4::from_translation(Vec3::X * 3.)];
        view.trees = &trees;
        draw(&mut app, &view);
        let totals = draw(&mut app, &view);
        let whole = Shot::new(&device, &queue, &app.screen);
        let mut stages = vec![];
        let staged = app
            .draw_with(&view, Some(&mut |stage, _, _| stages.push(stage)))
            .unwrap()
            .0
            .unwrap();
        assert_eq!(
            stages,
            [
                Stage::Selected,
                Stage::Meshlets,
                Stage::DepthReady,
                Stage::Voxels,
                Stage::Complete
            ]
        );
        assert_eq!(staged.voxels, totals.voxels);
        assert_eq!(staged.meshlets.drawn, totals.meshlets.drawn);
        whole.assert_same(&Shot::new(&device, &queue, &app.screen), policy);
        if policy == "meshlets" {
            assert!(app.counts.rounds > 1, "expected multiple rounds");
        }
        if policy != "voxlets" {
            continue;
        }
        assert!(whole.normal.iter().any(|p| p[3] != 0));
        // Draw an opaque rectangle across the left half of the screen. Verify the
        // snapshot itself as well as the final colour so depth testing cannot mask a stale copy.
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: None,
            source: w::ShaderSource::Wgsl(
                "
            @vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
                let uv=vec2f(f32((i<<1u)&2u),f32(i&2u));
                return vec4f(uv*2.-1.,0.9,1.);
            }"
                .into(),
            ),
        });
        let pipe = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: None,
            primitive: Default::default(),
            depth_stencil: Some(depth()),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let mut snapshot = None;
        app.draw_with(
            &view,
            Some(&mut |stage, screen, encoder| {
                if stage == Stage::DepthReady {
                    let bytes = u64::from(SIZE.x) * u64::from(SIZE.y) * 4;
                    snapshot = Some(lodlets_wgpu::readback::Readback::record_with(
                        &device,
                        encoder,
                        bytes,
                        |e, buffer| {
                            e.copy_texture_to_buffer(
                                screen.depth_copy.as_image_copy(),
                                w::TexelCopyBufferInfo {
                                    buffer,
                                    layout: w::TexelCopyBufferLayout {
                                        offset: 0,
                                        bytes_per_row: Some(SIZE.x * 4),
                                        rows_per_image: None,
                                    },
                                },
                                screen.depth_copy.size(),
                            );
                        },
                    ));
                }
                if stage != Stage::Meshlets {
                    return;
                }
                let depth = screen.depth.create_view(&Default::default());
                let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                    depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(w::Operations {
                            load: w::LoadOp::Load,
                            store: w::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&pipe);
                pass.set_scissor_rect(0, 0, SIZE.x / 2, SIZE.y);
                pass.draw(0..3, 0..1);
            }),
        )
        .unwrap();
        let masked = Shot::new(&device, &queue, &app.screen);
        let copy: Vec<f32> = snapshot.unwrap().wait().unwrap();
        for (i, d) in masked.depth.iter().enumerate() {
            if (i as u32) % SIZE.x < SIZE.x / 2 {
                assert_eq!(*d, 0.9);
                assert_eq!(copy[i], 0.9);
                assert!(!masked.leaf(i));
            } else {
                assert_eq!(*d, whole.depth[i]);
            }
        }
    }
}

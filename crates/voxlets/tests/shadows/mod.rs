//! A shadow map records how far light travels before it hits something. Check that voxels
//! between a spot or point light and the start of its normal depth range (the near plane)
//! still block the light.
use crate::app::{App, DEPTH, Screen, extent};
use crate::native::{open, read};
use glam::{
    DVec3, Mat4, UVec2, Vec3,
    camera::rh::proj::directx::{perspective, perspective_infinite_reverse},
    dcamera::rh::view::look_at_mat4,
};
use std::f32::consts::FRAC_PI_2;
use voxlets::{
    bake::{Fit, GpuBaker, Material, Source, Vertex},
    draw::{ModelVoxels, VoxelSource, Voxels},
    renderer::{
        Bindings, Camera, Canvas, FrameView, Object, ObjectId, PreviousUniform, Settings, Targets,
        ViewId, ViewUniform,
    },
};
use wgpu::{self as w, util::DeviceExt};

/// Side length of the square shadow map in pixels.
const SIDE: u32 = 256;
/// Distance from the light to the closest plane its shadow map normally records.
const NEAR: f32 = 0.1;
/// Length of one voxel edge in scene units.
const EDGE: f32 = 0.005;

/// The renderer draws the camera view to `screen` and the light’s depth map to `shadow`.
struct Maps<'a> {
    screen: &'a Screen,
    shadow: w::Texture,
}

impl Canvas for Maps<'_> {
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, view: usize) -> w::RenderPass<'e> {
        if view == 0 {
            return self.screen.pass(encoder, w::LoadOp::Load, w::LoadOp::Load);
        }
        self.pass(encoder, w::LoadOp::Load)
    }

    fn copy_depth(&self, encoder: &mut w::CommandEncoder) {
        self.screen.copy_depth(encoder);
    }
}

impl Maps<'_> {
    fn pass<'e>(
        &self,
        encoder: &'e mut w::CommandEncoder,
        load: w::LoadOp<f32>,
    ) -> w::RenderPass<'e> {
        let view = self.shadow.create_view(&Default::default());
        encoder.begin_render_pass(&w::RenderPassDescriptor {
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(w::Operations {
                    load,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        })
    }
}

/// Builds a plate from four layers to block almost all light. On the first layer, `x` and `y`
/// point from `center` to the middle of two adjacent edges. Each layer steps one voxel along `out`.
fn plate(center: Vec3, x: Vec3, y: Vec3, out: Vec3) -> [[Vertex; 4]; 4] {
    [0., 1., 2., 3.].map(|layer| {
        let center = center + layer * EDGE * out;
        [-x - y, x - y, x + y, y - x].map(|corner| Vertex::at(center + corner))
    })
}

/// Converts the opaque plates to voxels and uses them as the only model in the scene.
fn show(device: &w::Device, queue: &w::Queue, app: &mut App, plates: &[[Vertex; 4]]) {
    let faces = (0..plates.len() as u32).flat_map(|i| {
        let corner = |k| 4 * i + k;
        [[0, 1, 2], [0, 2, 3]].map(|face| face.map(corner))
    });
    let source = Source::single(
        plates.concat(),
        faces.collect(),
        Material::opaque(Vec3::ONE),
    );
    let baker = GpuBaker::new(device, queue).unwrap();
    let scene = baker.upload(&source.prepare().unwrap()).unwrap();
    // Use a directional fit to reduce light leaking through flat plates.
    let settings = voxlets::bake::Settings {
        fit: Fit::Directional,
        ..Default::default()
    };
    let voxels = baker.start(&scene, &[EDGE], settings).unwrap();
    let voxels = voxels.finish().unwrap();
    let part = VoxelSource {
        voxels: Some(Voxels::Loaded(&voxels)),
        switch: 1.,
        grouped: false,
        merges: 0,
        gradual: false,
        solid: false,
    };
    app.models = vec![
        ModelVoxels::new(device, &app.pipelines, [part])
            .unwrap()
            .into(),
    ];
}

/// Applies `world` to the model and renders it from the light’s viewpoint. Returns the depth
/// at each shadow map pixel and the number of voxel boxes drawn for the light.
fn shadow(
    device: &w::Device,
    queue: &w::Queue,
    app: &mut App,
    world: Mat4,
    light: Camera,
) -> (Vec<f32>, u64) {
    let texture = |usage| {
        device.create_texture(&w::TextureDescriptor {
            label: None,
            size: extent(UVec2::splat(SIDE)),
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: DEPTH,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    };
    let maps = Maps {
        screen: &app.screen,
        shadow: texture(w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC),
    };

    // Only the shadow map matters here, so the camera can share the light’s viewpoint.
    let camera = Camera {
        shadow: false,
        ..light
    };
    let views = [ViewUniform::new(&camera), ViewUniform::new(&light)];
    let buffer = |contents: &[u8]| {
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: w::BufferUsages::UNIFORM,
        })
    };
    let views = buffer(bytemuck::cast_slice(&views));
    let previous = buffer(bytemuck::bytes_of(&PreviousUniform::new(&camera)));
    let object = Object {
        id: ObjectId(0),
        model: 0,
        world,
        previous: world,
        seed: 0,
        shadows: true,
        custom: [0; 2],
    };
    let depth = texture(w::TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
    let mut frame = app
        .renderer
        .prepare(
            (device, queue),
            &app.pipelines,
            &[
                FrameView::new(ViewId([0; 3]), camera),
                FrameView::new(ViewId([0, 1, 0]), light),
            ],
            &Settings::default(),
            (&app.models, &[object]),
            Targets {
                view: &views,
                previous: &previous,
                depth: &depth,
            },
        )
        .unwrap();

    let mut encoder = device.create_command_encoder(&Default::default());
    app.screen.clear(&mut encoder);
    drop(maps.pass(&mut encoder, w::LoadOp::Clear(0.)));
    let bindings = Bindings {
        offsets: [0, 0],
        lights: &[size_of::<ViewUniform>() as u32],
        materials: None,
    };
    app.renderer.record(
        (device, &app.pipelines),
        &mut encoder,
        &mut frame,
        (bindings, false),
        &maps,
    );
    queue.submit([encoder.finish()]);
    device.poll(w::PollType::wait_indefinitely()).unwrap();
    let [_, boxes] = *app.renderer.collect(&mut app.wants).last().unwrap();
    let depths = read(device, queue, &maps.shadow);
    (depths.into_iter().map(f32::from_ne_bytes).collect(), boxes)
}

/// Places the light at `eye` and aims it along `along`.
fn light(eye: DVec3, along: DVec3, lens: Mat4) -> Camera {
    let up = along.any_orthonormal_vector();
    Camera::shadow(look_at_mat4(eye, eye + along, up), lens, UVec2::splat(SIDE))
}

/// Returns projections for a finite-range spot light and one of a point light’s six views.
fn lenses() -> [(&'static str, Mat4); 2] {
    [
        // Pass the far distance first so closer surfaces have larger depth values.
        ("spot light", perspective(1.4, 1., 20., NEAR)),
        (
            "point light",
            perspective_infinite_reverse(FRAC_PI_2, 1., NEAR),
        ),
    ]
}

/// The near plate should register at depth 1, the farther plate at its usual depth, and the
/// plate behind the light should leave the map unchanged.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn voxels_in_front_of_the_near_plane_cast_shadows() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, UVec2::splat(SIDE)).unwrap();
    let own = |center, reach| plate(center, reach * Vec3::X, reach * Vec3::Y, -Vec3::Z);
    let near = Vec3::new(0.001, 0.001, -0.051);
    let far = Vec3::new(0.301, 0.001, -0.601);
    let behind = Vec3::new(0.001, 0.001, 0.301);
    let plates = [own(near, 0.012), own(far, 0.05), own(behind, 0.1)];
    show(&device, &queue, &mut app, &plates.concat());

    // Keep the plates in the same positions relative to the light as the scene moves and rotates.
    let world = Mat4::from_translation(Vec3::new(3., 2., -1.)) * Mat4::from_rotation_y(0.7);
    for (name, lens) in lenses() {
        let view = world.as_dmat4().inverse();
        let light = Camera::shadow(view, lens, UVec2::splat(SIDE));
        let (depths, boxes) = shadow(&device, &queue, &mut app, world, light);
        assert_eq!(boxes, 1, "{name}");

        // Check plate interiors and clear gaps. Voxels can extend slightly past the plate edges.
        let expected = lens.project_point3(far).z;
        let (mut counts, mut wrong) = ([0; 3], [0; 3]);
        for (i, &depth) in depths.iter().enumerate() {
            let at = |i: u32| (i as f32 + 0.5) / SIDE as f32 * 2. - 1.;
            let (x, y) = (at(i as u32 % SIDE), -at(i as u32 / SIDE));
            // At z = -1 in the light’s view, this point lies on the ray through the pixel.
            let ray = Vec3::new(x / lens.x_axis.x, y / lens.y_axis.y, -1.);
            let apart = |center: Vec3| {
                let offset = (ray * -center.z - center).abs();
                offset.x.max(offset.y)
            };
            let [first, last] = [apart(near), apart(far)];
            let (kind, right) = if first < 0.007 {
                (0, depth == 1.)
            } else if first > 0.02 && last < 0.04 {
                (1, (depth / expected - 1.).abs() < 0.02)
            } else if first > 0.02 && last > 0.07 {
                (2, depth == 0.)
            } else {
                continue;
            };
            counts[kind] += 1;
            wrong[kind] += usize::from(!right);
        }
        eprintln!("{name}: {wrong:?} of {counts:?} pixels are wrong");
        assert!(counts.iter().all(|&count| count > 250), "{name}");
        assert_eq!(wrong, [0; 3], "{name}");
    }
}

/// A wall extending behind the light should cast an unbroken shadow on its side of the map
/// and leave the opposite side clear.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn walls_beside_a_light_cast_whole_shadows() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, UVec2::splat(SIDE)).unwrap();
    let wall = plate(0.051 * Vec3::X, 0.3 * Vec3::Y, 0.5 * Vec3::Z, Vec3::X);
    show(&device, &queue, &mut app, &wall);

    for (name, lens) in lenses() {
        let light = light(DVec3::ZERO, -DVec3::Z, lens);
        let (depths, boxes) = shadow(&device, &queue, &mut app, Mat4::IDENTITY, light);
        assert_eq!(boxes, 1, "{name}");

        let (mut inside, mut outside) = (0, 0);
        let world_from_clip = light.clip_from_world.inverse();
        for (i, &depth) in depths.iter().enumerate() {
            let at = |i: u32| (i as f32 + 0.5) / SIDE as f32 * 2. - 1.;
            let (x, y) = (at(i as u32 % SIDE), -at(i as u32 / SIDE));
            // Trace the pixel’s ray to the plane of the wall’s first layer at x = 0.051.
            let ray = world_from_clip.project_point3(Vec3::new(x, y, 1.));
            let hit = ray * (0.051 / ray.x);
            if ray.x <= 0. {
                assert_eq!(depth, 0., "{name}");
                outside += 1;
            } else if hit.y.abs() < 0.2 && hit.z > -0.35 {
                // Allow for the wall’s thickness and voxels extending past its surfaces.
                // The first hit should fall between x = 0.046 and x = 0.076.
                let [front, back] = [0.046, 0.076].map(|x| {
                    let place = light.clip_from_world.project_point3(hit * (x / 0.051));
                    place.z.min(1.)
                });
                assert!((back..=front).contains(&depth), "{name}: {hit} {depth}");
                inside += 1;
            }
        }
        assert!(inside > 10_000 && outside > 30_000, "{name}");
    }
}

/// A small closed box should block light in every direction, even when the light sits
/// in a wall. Every hit should be close enough to register at depth 1.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn lights_inside_a_box_are_dark() {
    let (device, queue) = open();
    let mut app = App::new(&device, &queue, UVec2::splat(SIDE)).unwrap();
    let axes = [Vec3::X, Vec3::Y, Vec3::Z];
    let walls = [0, 1, 2].map(|i| {
        let [out, x, y] = [0, 1, 2].map(|k| axes[(i + k) % 3]);
        [out, -out].map(|out| plate(0.04 * out, 0.055 * x, 0.055 * y, out))
    });
    show(&device, &queue, &mut app, &walls.concat().concat());

    for (name, lens) in lenses() {
        for eye in [DVec3::new(0.01, 0.02, 0.013), DVec3::new(0.04, 0.02, 0.013)] {
            for along in [DVec3::X, DVec3::Y, DVec3::Z]
                .into_iter()
                .flat_map(|v| [v, -v])
            {
                let light = light(eye, along, lens);
                let world = Mat4::IDENTITY;
                let (depths, _) = shadow(&device, &queue, &mut app, world, light);
                let lit = depths.iter().filter(|&&depth| depth < 1.).count();
                assert_eq!(lit, 0, "{name} at {eye} along {along}");
            }
        }
    }
}

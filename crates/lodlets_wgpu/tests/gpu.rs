//! Compare GPU-generated models with their glTF equivalents, from import through baking.
//! These tests require a GPU. Run them with `--ignored`.
use bytemuck::Pod;
use glam::{Mat4, Vec3, Vec4};
use lodlets::{
    Image, Material, ModelConfig, ModelMesh, ModelPlan, Part, Placement, SourceModel, Surface, Use,
};
use lodlets_wgpu::bake::{GpuBaker, Settings, Vertex, Voxels, Wrap};
use lodlets_wgpu::*;
use serde_json::json;
use std::collections::HashSet;
use wgpu::{self as w, BufferUsages as U, util::DeviceExt};

mod combined;
#[allow(dead_code)]
#[path = "../../lodlets/tests/glb/mod.rs"]
mod glb;
use glb::Glb;

fn open() -> (w::Device, w::Queue) {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = pollster::block_on(w::util::initialize_adapter_from_env_or_default(
        &instance, None,
    ))
    .unwrap();
    eprintln!("{:?}", adapter.get_info());
    // Request the adapter's buffer limits so a whole tree fits.
    let most = adapter.limits();
    let options = w::DeviceDescriptor {
        required_limits: w::Limits {
            max_buffer_size: most.max_buffer_size,
            max_storage_buffer_binding_size: most.max_storage_buffer_binding_size,
            ..Default::default()
        },
        ..Default::default()
    };
    pollster::block_on(adapter.request_device(&options)).unwrap()
}

#[test]
#[ignore = "uses a native wgpu adapter and local tree files"]
fn whole_trees_keep_their_triangles() {
    let (device, queue) = open();
    let importer = Importer::new(&device, &queue).unwrap();
    for name in ["TICO5.glb", "PISY5.glb"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/local/rami")
            .join(name);
        if !path.exists() {
            eprintln!("skipping {}, which isn't here", path.display());
            continue;
        }
        let model = SourceModel::load(&path, &ModelConfig::default()).unwrap();
        let start = std::time::Instant::now();
        let source = importer.upload(&model).unwrap().finish().unwrap();
        eprintln!("{name}: {:.3}s", start.elapsed().as_secs_f32());
        assert_eq!(source.scene, model.scene);
        for (surface, mesh) in source.surfaces.iter().zip(&model.meshes) {
            eprintln!(
                "  {} triangles, {} vertices, {} after joining",
                mesh.faces.len(),
                mesh.vertices.len(),
                surface.vertex_count
            );
            let expected: Vec<_> = mesh
                .faces
                .as_flattened()
                .iter()
                .map(|&i| mesh.vertices[i as usize])
                .collect();
            assert!(close(&corners(&device, &queue, surface), &expected));
        }
    }
}

fn buffer(device: &w::Device, bytes: &[u8]) -> w::Buffer {
    device.create_buffer_init(&w::util::BufferInitDescriptor {
        label: None,
        contents: bytes,
        usage: U::STORAGE | U::COPY_SRC | U::INDIRECT,
    })
}

fn read<T: Pod>(device: &w::Device, queue: &w::Queue, buffer: &w::Buffer) -> Vec<T> {
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut copy = lodlets_wgpu::bake::Readback::record(device, &mut encoder, buffer);
    queue.submit([encoder.finish()]).unwrap();
    device.poll(w::PollType::wait_indefinitely()).unwrap();
    copy.take().unwrap().unwrap()
}

/// Reads colours in vertex order. Returns an empty vector for an uncoloured surface.
fn colors(device: &w::Device, queue: &w::Queue, surface: &GpuSurface) -> Vec<Vec3> {
    let colors: Option<Vec<Vec3>> = surface.colors.as_ref().map(|b| read(device, queue, b));
    let colors = colors.unwrap_or_default();
    assert!([0, surface.vertex_count as usize].contains(&colors.len()));
    colors
}

/// Expands indices in triangle order so meshes can share vertices differently.
fn corners(device: &w::Device, queue: &w::Queue, surface: &GpuSurface) -> Vec<Vertex> {
    let vertices: Vec<Vertex> = read(device, queue, &surface.vertices);
    let indices: Vec<u32> = read(device, queue, &surface.indices);
    assert_eq!(vertices.len(), surface.vertex_count as usize);
    indices.iter().map(|&i| vertices[i as usize]).collect()
}

fn bits(v: &Vertex) -> [u32; 12] {
    // Give positive and negative zero the same bits before comparing vertices.
    bytemuck::cast::<_, [f32; 12]>(*v).map(|x| (x + 0.).to_bits())
}

fn close(a: &[Vertex], b: &[Vertex]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| bits(a) == bits(b))
}

const MOST: usize = 4096;
const LEAF: [[u8; 4]; 4] = [[30, 140, 20, 255], [0; 4], [40, 160, 30, 255], [0; 4]];
/// The leaf's occlusion, roughness and metal, with an opacity that must not matter.
const FINISH: [[u8; 4]; 2] = [[200, 90, 10, 77], [100, 250, 0, 0]];

fn materials() -> Vec<Material> {
    vec![
        Material {
            tag: Some("Wood".into()),
            color: Vec4::new(0.4, 0.3, 0.2, 1.),
            metallic: 0.25,
            roughness: 0.9,
            reflectance: 0.5,
            ..Default::default()
        },
        Material {
            tag: Some("Leaf".into()),
            color_texture: Some(0),
            metallic: 0.,
            roughness: 0.4,
            reflectance: 0.5,
            metallic_roughness_texture: Some(1),
            occlusion_texture: Some(1),
            emissive: Vec3::new(0.5, 0.25, 0.),
            emissive_texture: Some(0),
            cutoff: Some(0.5),
            double_sided: true,
            wrap: [Wrap::Clamp; 2],
            ..Default::default()
        },
    ]
}

/// Computes the test colour from the vertex position, including channels above 1.
fn paint(position: Vec3) -> Vec3 {
    (3. * position).map(f32::sin) + 1.
}
/// The colour of the second grown tree.
const TINT: Vec3 = Vec3::new(0.5, 1.5, 0.25);

/// Grows a tree on the GPU. Invalid numbers mark unused buffer space.
fn grow(device: &w::Device, queue: &w::Queue) -> GeneratedModel {
    let vertices = buffer(device, &vec![0xff; MOST * 3 * size_of::<Vertex>()]);
    let ids = buffer(device, &vec![0xff; MOST * 4]);
    // Use a nonzero offset so reading the start of the buffer would give the wrong count.
    let draw = buffer(device, &[0xff; 512]);

    let module = device.create_shader_module(w::include_wgsl!("grow.wgsl"));
    let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: vertices.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: ids.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: w::BindingResource::Buffer(w::BufferBinding {
                    buffer: &draw,
                    offset: 256,
                    size: None,
                }),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(1, 1, 1);
    drop(pass);
    queue.submit([encoder.finish()]).unwrap();
    let all: Vec<Vertex> = read(device, queue, &vertices);
    let colors: Vec<_> = all.iter().map(|v| paint(v.position)).collect();
    let colors = buffer(device, bytemuck::cast_slice(&colors));

    let texture = |format, pixels: &[[u8; 4]]| {
        let texture = device.create_texture_with_data(
            queue,
            &w::TextureDescriptor {
                label: None,
                size: w::Extent3d {
                    width: 2,
                    height: pixels.len() as u32 / 2,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format,
                usage: w::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            Default::default(),
            pixels.as_flattened(),
        );
        texture.create_view(&Default::default())
    };
    GeneratedModel {
        materials: materials(),
        textures: vec![
            texture(w::TextureFormat::Rgba8UnormSrgb, &LEAF),
            texture(w::TextureFormat::Rgba8Unorm, &FINISH),
        ],
        meshes: vec![GeneratedMesh {
            name: Some("Tree".into()),
            vertices: vertices.into(),
            colors: Some(colors.into()),
            vertex_count: 3 * MOST as u32,
            indices: None,
            triangles: TriangleCount::OnGpu {
                count: Region {
                    buffer: draw,
                    offset: 256,
                },
                corners: true,
                capacity: MOST as u32,
            },
            material: TriangleMaterial::PerTriangle(ids.into()),
        }],
        placements: [(0., None), (5., Some(TINT))]
            .map(|(x, color)| GeneratedPlacement {
                mesh: 0,
                transform: Mat4::from_translation(Vec3::X * x),
                color,
                name: None,
                tag: None,
            })
            .to_vec(),
    }
}

/// Returns glTF bytes grouped by material and the number of triangles the shader wrote.
fn save(device: &w::Device, queue: &w::Queue, model: &GeneratedModel) -> (Vec<u8>, usize) {
    let mesh = &model.meshes[0];
    let TriangleCount::OnGpu { count, .. } = &mesh.triangles else {
        unreachable!()
    };
    let TriangleMaterial::PerTriangle(ids) = &mesh.material else {
        unreachable!()
    };
    let live = read::<u32>(device, queue, &count.buffer)[64] as usize / 3;
    let vertices: Vec<Vertex> = read(device, queue, &mesh.vertices.buffer);
    let ids: Vec<u32> = read(device, queue, &ids.buffer);
    let mut glb = Glb::default();
    let parts: Vec<_> = [0, 1]
        .map(|material| {
            let own: Vec<_> = (0..live)
                .filter(|&t| ids[t] == material)
                .flat_map(|t| &vertices[3 * t..3 * t + 3])
                .collect();
            let position: Vec<_> = own.iter().map(|v| v.position.to_array()).collect();
            let normal: Vec<_> = own.iter().map(|v| v.normal.to_array()).collect();
            let uv: Vec<_> = own.iter().map(|v| v.uv.to_array()).collect();
            let color: Vec<_> = own.iter().map(|v| paint(v.position).to_array()).collect();
            let mut attributes = json!({
                "POSITION": glb.floats(&position), "NORMAL": glb.floats(&normal),
                "COLOR_0": glb.floats(&color)
            });
            if material == 1 {
                attributes["TEXCOORD_0"] = json!(glb.floats(&uv));
            }
            json!({"attributes": attributes, "material": material})
        })
        .into();
    let images = [glb.png(2, &LEAF), glb.png(2, &FINISH)];
    let images = images.map(|view| json!({"bufferView": view, "mimeType": "image/png"}));
    let edge = json!({"wrapS": 33071, "wrapT": 33071});
    let bytes = glb.finish(json!({
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"mesh": 0},
            {"mesh": 0, "translation": [5, 0, 0], "extras": {"bake_color": TINT.to_array()}}
        ],
        "meshes": [{"name": "Tree", "primitives": parts}],
        "images": images,
        "samplers": [edge],
        "textures": [{"source": 0, "sampler": 0}, {"source": 1, "sampler": 0}],
        "materials": [
            {"extras": {"bake_tag": "Wood"}, "pbrMetallicRoughness": {
                "baseColorFactor": [0.4, 0.3, 0.2, 1],
                "metallicFactor": 0.25, "roughnessFactor": 0.9}},
            {"extras": {"bake_tag": "Leaf"}, "alphaMode": "MASK", "doubleSided": true,
             "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1},
                "metallicFactor": 0, "roughnessFactor": 0.4},
             "occlusionTexture": {"index": 1},
             "emissiveTexture": {"index": 0}, "emissiveFactor": [0.5, 0.25, 0]}
        ]
    }));
    (bytes, live)
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_grown_tree_matches_the_same_tree_from_a_file() {
    let (device, queue) = open();
    let importer = Importer::new(&device, &queue).unwrap();
    let grown = grow(&device, &queue);
    let (file, live) = save(&device, &queue, &grown);
    assert!((500..MOST).contains(&live), "{live} triangles");

    // Treat each call to `advance` as one frame and cap the wait.
    let mut job = importer.start(grown).unwrap();
    let mut frames = 0;
    let source = loop {
        if let Some(source) = job.advance().unwrap() {
            break source;
        }
        frames += 1;
        assert!(frames < 10_000, "the import never finished");
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    assert!(job.advance().is_err(), "the result must be given only once");

    let model = SourceModel::from_gltf(&file, None, &ModelConfig::default()).unwrap();
    let uploaded = importer.upload(&model).unwrap().finish().unwrap();
    assert_eq!(uploaded.scene, model.scene);
    assert_eq!(source.scene, model.scene);

    // The generated model and the file should produce identical bake plans.
    let config = ModelConfig::from_yaml(
        "voxlets: { edges: [0.1] }
tags: { Wood: {}, Leaf: { lod: [meshlets, voxlets], split: 1 } }",
    )
    .unwrap();
    let plan = ModelPlan::new(&source.scene, &config).unwrap();
    assert_eq!(plan, ModelPlan::new(&model.scene, &config).unwrap());
    // The trees share one wood part and have two individual foliage parts plus a merged one.
    let parts = plan.parts.iter().map(|p| (p.placements.clone(), p.merges));
    let mut parts: Vec<_> = parts.collect();
    parts.sort();
    let expected = [(vec![0, 2], 0), (vec![1], 0), (vec![1, 3], 2), (vec![3], 0)];
    assert_eq!(parts, expected);

    // Preserve triangle order and store each distinct vertex once.
    let mut total = 0;
    for ((made, sent), mesh) in source
        .surfaces
        .iter()
        .zip(&uploaded.surfaces)
        .zip(&model.meshes)
    {
        let expected: Vec<_> = mesh
            .faces
            .as_flattened()
            .iter()
            .map(|&i| mesh.vertices[i as usize])
            .collect();
        assert!(close(&corners(&device, &queue, made), &expected));
        assert!(close(&corners(&device, &queue, sent), &expected));
        for own in [made, sent] {
            let vertices: Vec<Vertex> = read(&device, &queue, &own.vertices);
            let colors = colors(&device, &queue, own);
            assert_eq!(colors.len(), vertices.len());
            for (vertex, color) in vertices.iter().zip(colors) {
                assert_eq!(color, paint(vertex.position));
            }
        }
        let different: HashSet<_> = expected.iter().map(bits).collect();
        assert_eq!(made.vertex_count as usize, different.len());
        assert_eq!(sent.vertex_count, made.vertex_count);
        assert!(made.vertex_count < expected.len() as u32 / 2 + expected.len() as u32 / 4);
        total += expected.len() / 3;
    }
    assert_eq!(total, live);
}

/// Two triangles with texture coordinates and tangents at each corner.
fn square() -> Vec<Vertex> {
    [[0., 0.], [1., 0.], [1., 1.], [0., 1.]]
        .map(|[x, y]| Vertex {
            position: Vec3::new(x, y, 0.),
            uv: [x, y].into(),
            normal: Vec3::Z,
            tangent: Vec4::new(1., 0., 0., 1.),
        })
        .to_vec()
}

struct Case {
    vertices: Vec<Vertex>,
    /// Empty without vertex colours.
    colors: Vec<Vec3>,
    indices: Vec<u32>,
    materials: Vec<u32>,
    count: u32,
    corners: bool,
    bumpy: bool,
}

impl Default for Case {
    fn default() -> Self {
        Self {
            vertices: square(),
            colors: vec![],
            indices: vec![0, 1, 2, 0, 2, 3],
            materials: vec![0, 0],
            count: 2,
            corners: false,
            bumpy: false,
        }
    }
}

fn import(device: &w::Device, importer: &Importer, case: Case) -> anyhow::Result<GpuSource> {
    let texture = device.create_texture(&w::TextureDescriptor {
        label: None,
        size: Default::default(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: w::TextureDimension::D2,
        format: w::TextureFormat::Rgba8Unorm,
        usage: w::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let region = |bytes: &[u8]| Region::from(buffer(device, bytes));
    importer
        .start(GeneratedModel {
            materials: vec![
                Material {
                    normal_texture: case.bumpy.then_some(0),
                    ..Default::default()
                },
                Material::default(),
            ],
            textures: vec![texture.create_view(&Default::default())],
            meshes: vec![GeneratedMesh {
                name: Some("Kite".into()),
                vertices: region(bytemuck::cast_slice(&case.vertices)),
                colors: (!case.colors.is_empty())
                    .then(|| region(bytemuck::cast_slice(&case.colors))),
                vertex_count: case.vertices.len() as u32,
                indices: Some(region(bytemuck::cast_slice(&case.indices))),
                triangles: TriangleCount::OnGpu {
                    count: region(bytemuck::bytes_of(&case.count)),
                    corners: case.corners,
                    capacity: case.indices.len() as u32 / 3,
                },
                material: TriangleMaterial::PerTriangle(region(bytemuck::cast_slice(
                    &case.materials,
                ))),
            }],
            placements: vec![GeneratedPlacement {
                mesh: 0,
                transform: Mat4::IDENTITY,
                color: None,
                name: None,
                tag: None,
            }],
        })?
        .finish()
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn bad_geometry_is_reported() {
    let (device, queue) = open();
    let importer = Importer::new(&device, &queue).unwrap();
    let broken = |edit: fn(&mut Vertex)| {
        let mut vertices = square();
        edit(&mut vertices[3]);
        vertices
    };
    // Colours the last vertex, which only the second triangle uses.
    let colored = |last: f32| Case {
        colors: vec![Vec3::ONE, Vec3::ZERO, 5. * Vec3::X, Vec3::new(1., last, 1.)],
        ..Default::default()
    };
    let cases = [
        (
            colored(-0.5),
            "vertex colour that is negative, too large or not a number (first at triangle 1)",
        ),
        (colored(f32::NAN), "not a number (first at triangle 1)"),
        (colored(65409.), "too large"),
        (
            Case {
                colors: vec![Vec3::ONE; 3],
                ..Default::default()
            },
            "smaller than the mesh says",
        ),
        (
            Case {
                count: 3,
                ..Default::default()
            },
            "more triangles",
        ),
        (
            Case {
                count: 5,
                corners: true,
                ..Default::default()
            },
            "partway",
        ),
        (
            Case {
                materials: vec![0, 2],
                ..Default::default()
            },
            "material number that doesn't exist (first at triangle 1)",
        ),
        (
            Case {
                indices: vec![0, 1, 2, 0, 2, 4],
                ..Default::default()
            },
            "vertex that doesn't exist (first at triangle 1)",
        ),
        (
            Case {
                vertices: broken(|v| v.position.y = f32::NAN),
                ..Default::default()
            },
            "finite number (first at triangle 1)",
        ),
        (
            Case {
                vertices: broken(|v| v.normal.x = f32::INFINITY),
                ..Default::default()
            },
            "finite number (first at triangle 1)",
        ),
        (
            Case {
                vertices: broken(|v| v.tangent.x = f32::NAN),
                bumpy: true,
                ..Default::default()
            },
            "finite number (first at triangle 1)",
        ),
        (
            Case {
                count: 0,
                ..Default::default()
            },
            "no triangles",
        ),
    ];
    for (case, expected) in cases {
        let error = import(&device, &importer, case).unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains(expected), "{expected}: {error}");
        assert!(
            expected == "no triangles" || error.contains("Kite"),
            "{error}"
        );
    }

    // Ignore invalid values outside the range the importer reads.
    for case in [
        colored(-0.),
        colored(lodlets_wgpu::bake::MAX_COLOR),
        Case {
            count: 1,
            ..colored(f32::NAN)
        },
        Case {
            vertices: broken(|v| v.position.y = f32::NAN),
            count: 1,
            ..Default::default()
        },
        Case {
            vertices: broken(|v| v.tangent.x = f32::NAN),
            ..Default::default()
        },
    ] {
        import(&device, &importer, case).unwrap();
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn only_matching_vertices_are_shared() {
    let (device, queue) = open();
    let importer = Importer::new(&device, &queue).unwrap();
    // Start with six vertices. Two pairs coincide along the shared edge.
    let pair = |edit: fn(&mut Vertex)| {
        let all = square();
        let mut vertices: Vec<_> = [0, 1, 2, 0, 2, 3].map(|i| all[i]).to_vec();
        edit(&mut vertices[3]);
        vertices
    };
    // Each case specifies a corner edit, whether to use a normal map and the expected count.
    type Change = (fn(&mut Vertex), bool, u32);
    let cases: [Change; 6] = [
        (|_| (), false, 4),
        (|v| v.position.x = -0., false, 4),
        (|v| v.position.x = 1e-30, false, 5),
        (|v| v.normal.x = 0.1, false, 5),
        // A plain material ignores UVs. A normal map needs the tangent's handedness.
        (|v| v.uv.x = 0.5, false, 4),
        (|v| v.tangent.w = -1., true, 5),
    ];
    for (i, (edit, bumpy, expected)) in cases.into_iter().enumerate() {
        let case = Case {
            vertices: pair(edit),
            indices: vec![0, 1, 2, 3, 4, 5],
            bumpy,
            ..Default::default()
        };
        let source = import(&device, &importer, case).unwrap();
        assert_eq!(source.surfaces[0].vertex_count, expected, "case {i}");
        assert!(source.surfaces[0].colors.is_none());
    }

    // The fourth vertex equals the first, and the fifth equals the third.
    for (color, expected) in [(Vec3::ONE, 4), (Vec3::new(1., 1., 0.9), 5)] {
        let mut own = vec![Vec3::ONE; 6];
        own[3] = color;
        own[5] = Vec3::Y;
        let case = Case {
            vertices: pair(|_| ()),
            colors: own,
            indices: vec![0, 1, 2, 3, 4, 5],
            ..Default::default()
        };
        let source = import(&device, &importer, case).unwrap();
        assert!(source.scene.surfaces[0].vertex_colors);
        let found = colors(&device, &queue, &source.surfaces[0]);
        assert_eq!(found.len(), expected, "{color}");
        assert_eq!(found[expected - 1], Vec3::Y);
        assert_eq!(
            found[expected - 2],
            if expected == 5 { color } else { Vec3::ONE }
        );
    }

    // Group alternating materials while preserving triangle order within each group.
    let case = Case {
        indices: vec![0, 1, 2, 0, 2, 3, 1, 2, 3],
        materials: vec![1, 0, 1],
        count: 3,
        ..Default::default()
    };
    let source = import(&device, &importer, case).unwrap();
    let materials: Vec<_> = source.scene.surfaces.iter().map(|s| s.material).collect();
    assert_eq!(materials, [0, 1]);
    let first: Vec<_> = corners(&device, &queue, &source.surfaces[1])
        .iter()
        .map(|v| v.position.truncate().to_array())
        .collect();
    let [a, b, c, d] = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    assert_eq!(first, [a, b, c, b, c, d]);
    assert_eq!(
        source.scene.surfaces[0].bounds,
        (Vec3::ZERO, Vec3::new(1., 1., 0.))
    );
}

/// Wraps the supplied geometry in one plain surface with placeholder counts and bounds.
fn plain(vertices: Vec<Vertex>, faces: Vec<[u32; 3]>) -> SourceModel {
    let mut model = SourceModel::default();
    model.scene.materials.push(Material::default());
    model.scene.surfaces.push(Surface {
        name: Some("Plain".into()),
        tag: None,
        mesh_tag: None,
        material: 0,
        vertex_colors: false,
        triangles: 1,
        bounds: (Vec3::ZERO, Vec3::new(1., 1., 0.)),
    });
    model.scene.placements.push(Placement {
        surface: 0,
        transform: Mat4::IDENTITY,
        color: None,
        node: 0,
        node_name: None,
        node_tag: None,
    });
    model.meshes.push(lodlets_wgpu::bake::Mesh {
        vertices,
        colors: vec![],
        faces,
        material: 0,
    });
    model
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn millions_of_vertices_are_joined_in_order() {
    let (device, queue) = open();
    let importer = Importer::new(&device, &queue).unwrap();
    // Alternate between two copies of the vertices on successive rows of squares.
    const SIDE: u32 = 1000;
    let row = SIDE + 1;
    let sheet = (0..row * row).map(|i| Vertex {
        normal: Vec3::Z,
        ..Vertex::at(Vec3::new((i % row) as f32, (i / row) as f32, 0.))
    });
    let vertices: Vec<_> = sheet.clone().chain(sheet).collect();
    let faces: Vec<_> = (0..SIDE * SIDE)
        .flat_map(|i| {
            let (x, y) = (i % SIDE, i / SIDE);
            let a = y % 2 * row * row + y * row + x;
            [[a, a + 1, a + row + 1], [a, a + row + 1, a + row]]
        })
        .collect();
    // Force the dispatch to span multiple rows of workgroups.
    let limit = device.limits().max_compute_workgroups_per_dimension;
    assert!(faces.len() as u32 * 3 > limit * 64);

    // Assign indices in order of first appearance.
    let mut places = std::collections::HashMap::new();
    let expected: Vec<u32> = faces
        .as_flattened()
        .iter()
        .map(|&i| {
            let next = places.len() as u32;
            *places.entry(i % (row * row)).or_insert(next)
        })
        .collect();

    let model = plain(vertices, faces);
    let start = std::time::Instant::now();
    let source = importer.upload(&model).unwrap().finish().unwrap();
    eprintln!("{:.3}s", start.elapsed().as_secs_f32());
    let surface = &source.surfaces[0];
    assert_eq!(surface.vertex_count, row * row);
    let indices: Vec<u32> = read(&device, &queue, &surface.indices);
    assert!(indices == expected);
    let joined: Vec<Vertex> = read(&device, &queue, &surface.vertices);
    for (place, id) in places {
        let position = joined[id as usize].position;
        assert_eq!(position, model.meshes[0].vertices[place as usize].position);
    }
    // Replace the placeholder triangle count and bounds with the measured values.
    let far = Vec3::new(SIDE as f32, SIDE as f32, 0.);
    let described = &source.scene.surfaces[0];
    assert_eq!(described.triangles, 2 * SIDE * SIDE);
    assert_eq!(described.bounds, (Vec3::ZERO, far));
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn meshes_too_large_for_the_device_are_errors() {
    let instance = w::Instance::new(w::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(w::util::initialize_adapter_from_env_or_default(
        &instance, None,
    ))
    .unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let importer = Importer::new(&device, &queue).unwrap();
    // Choose a legal buffer size that exceeds the limit for a single shader binding.
    let vertex_count = 3_000_000;
    let size = u64::from(vertex_count) * size_of::<Vertex>() as u64;
    let limits = device.limits();
    assert!(size > limits.max_storage_buffer_binding_size && size <= limits.max_buffer_size);
    let vertices = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size,
        usage: U::STORAGE,
        mapped_at_creation: false,
    });
    let start = |vertex_count: u32, triangles: u32| {
        let started = importer.start(GeneratedModel {
            materials: vec![Material::default()],
            meshes: vec![GeneratedMesh {
                name: Some("Giant".into()),
                vertices: vertices.clone().into(),
                colors: None,
                vertex_count,
                indices: None,
                triangles: TriangleCount::Known(triangles),
                material: TriangleMaterial::One(0),
            }],
            placements: vec![GeneratedPlacement {
                mesh: 0,
                transform: Mat4::IDENTITY,
                color: None,
                name: None,
                tag: None,
            }],
            ..Default::default()
        });
        format!("{:#}", started.err().unwrap())
    };
    for (triangles, vertices, expected) in [
        (vertex_count / 3, vertex_count, "this device allows"),
        (2, 3, "only 3 vertices"),
        (u32::MAX, 3, "too many triangles"),
    ] {
        let error = start(vertices, triangles);
        assert!(
            error.contains("Giant") && error.contains(expected),
            "{error}"
        );
    }
}

/// Requires matching occupancy and density. Allow small colour and shading differences
/// because the importer and GPU round texture values separately.
fn same_voxels(a: &Voxels, b: &Voxels) {
    assert_eq!(a.levels().len(), b.levels().len());
    for (k, (a, b)) in a.levels().iter().zip(b.levels()).enumerate() {
        assert_eq!((a.grid(), a.occupied()), (b.grid(), b.occupied()));
        assert!(a.occupied() > 0);
        for cell in a.occupied_cells() {
            let [a, b] = [a, b].map(|level| level.record(cell).unwrap());
            for (x, y) in a[0].to_le_bytes().into_iter().zip(b[0].to_le_bytes()) {
                assert!(x.abs_diff(y) <= 1, "level {k}, {cell}: {a:x?} and {b:x?}");
            }
            let halves = |word: u32| [word as u16, (word >> 16) as u16];
            for (x, y) in a[1..4].iter().zip(&b[1..4]) {
                for (x, y) in halves(*x).into_iter().zip(halves(*y)) {
                    let [x, y] = [x, y].map(|v| half::f16::from_bits(v).to_f32());
                    assert!((x - y).abs() < 0.005, "level {k}, {cell}: {x} and {y}");
                }
            }
            assert_eq!(a[4..], b[4..], "level {k}, {cell}");
        }
    }
}

/// Compares GPU bakes of one part from uploaded and GPU-generated geometry.
fn bake_both(
    importer: &Importer,
    baker: &GpuBaker,
    config: &ModelConfig,
    part: &Part,
    model: &SourceModel,
    source: &GpuSource,
) {
    let edges = &config.voxlets.edges;
    let settings = Settings {
        fit: part.policy.fit,
        solid: part.policy.solid,
        ..Default::default()
    };
    let expected = part.source(model, config).unwrap().prepare().unwrap();
    let expected = baker.bake(&expected, edges, settings).unwrap();

    // Advance the bake one frame at a time.
    let scene = importer.scene(baker, source, part, config).unwrap();
    let mut job = baker.start(&scene, edges, settings).unwrap();
    let mut frames = 0;
    let field = loop {
        if let Some(field) = job.advance().unwrap() {
            break field;
        }
        frames += 1;
        assert!(frames < 10_000, "the bake never finished");
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    let made = field.read(baker, [7; 16]).unwrap();
    assert_eq!(made.source_hash(), [7; 16]);
    same_voxels(&made, &expected);

    // Compare the reported sizes and bounds with the voxels read back from the GPU.
    for (k, (level, own)) in field.levels.iter().zip(made.levels()).enumerate() {
        assert_eq!(level.words as usize, own.words().len());
        assert_eq!(level.cells as usize, own.occupied());
        let grid = own.grid();
        let cells = own.occupied_cells();
        let low = cells.iter().copied().reduce(|a, b| a.min(b)).unwrap();
        let high = cells.iter().copied().reduce(|a, b| a.max(b)).unwrap() + 1;
        let corner = |cell: glam::UVec3| grid.lower + cell.as_vec3() * grid.edge;
        let bounds = field.profile.occupied_bounds(k);
        assert_eq!(bounds, Some((corner(low), corner(high))));
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_grown_tree_bakes_like_the_same_tree_from_a_file() {
    let (device, queue) = open();
    let importer = Importer::new(&device, &queue).unwrap();
    let baker = GpuBaker::new(&device, &queue).unwrap();
    let grown = grow(&device, &queue);
    let (file, _) = save(&device, &queue, &grown);
    let source = importer.start(grown).unwrap().finish().unwrap();
    let model = SourceModel::from_gltf(&file, None, &ModelConfig::default()).unwrap();
    let config = ModelConfig::from_yaml(
        "voxlets: { edges: [0.05, 0.1, 0.2] }
tags:
  Wood: { lod: [voxlets] }
  Leaf: { lod: [meshlets, voxlets], fit: directional, split: 1, solid: true }",
    )
    .unwrap();
    let plan = ModelPlan::new(&source.scene, &config).unwrap();
    // Count the shared wood, two sets of foliage and their merged copy.
    assert_eq!(plan.parts.len(), 4);
    for part in &plan.parts {
        bake_both(&importer, &baker, &config, part, &model, &source);
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn converted_textures_bake_like_the_importers() {
    let (device, queue) = open();
    let importer = Importer::new(&device, &queue).unwrap();
    let baker = GpuBaker::new(&device, &queue).unwrap();
    // Use different map sizes to exercise resampling of the smaller map.
    let picture = |width: u32, height: u32, srgb| Image {
        width,
        height,
        rgba: (0..width * height)
            .flat_map(|i| [i * 53, i * 29 + 90, 128 + i * 31 % 128, 60 + i * 37 % 196])
            .map(|v| v as u8)
            .collect(),
        srgb,
    };
    for (smooth, wrap) in [
        (true, [Wrap::Mirror, Wrap::Repeat]),
        (false, [Wrap::Repeat, Wrap::Clamp]),
    ] {
        // Extend the texture coordinates beyond one tile.
        let mut vertices = square();
        for v in &mut vertices {
            v.uv = 2.3 * v.uv - 0.4;
        }
        let mut model = plain(vertices, vec![[0, 1, 2], [0, 2, 3]]);
        model.images = vec![picture(12, 5, true), picture(4, 9, false)];
        model.scene.materials[0] = Material {
            color: Vec4::new(0.9, 0.5, 1., 0.9),
            color_texture: Some(0),
            normal_texture: Some(1),
            normal_scale: 0.7,
            cutoff: Some(0.4),
            double_sided: true,
            smooth,
            wrap,
            ..Default::default()
        };
        let source = importer.upload(&model).unwrap().finish().unwrap();
        for limit in [64, 9] {
            let text = format!(
                "voxlets: {{ edges: [0.02, 0.04], max_texture: {limit} }}
defaults: {{ lod: [voxlets] }}"
            );
            let config = ModelConfig::from_yaml(&text).unwrap();
            let plan = ModelPlan::new(&source.scene, &config).unwrap();
            bake_both(&importer, &baker, &config, &plan.parts[0], &model, &source);
        }
    }

    // An oversized texture needs a smaller mip level to meet the limit.
    let source = import(
        &device,
        &importer,
        Case {
            bumpy: true,
            ..Default::default()
        },
    );
    let mut source = source.unwrap();
    source.textures[0] = device
        .create_texture(&w::TextureDescriptor {
            label: None,
            size: w::Extent3d {
                width: 32,
                ..Default::default()
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba8Unorm,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let text = "voxlets: { edges: [0.1], max_texture: 16 }\ndefaults: { lod: [voxlets] }";
    let config = ModelConfig::from_yaml(text).unwrap();
    let plan = ModelPlan::new(&source.scene, &config).unwrap();
    let error = importer.scene(&baker, &source, &plan.parts[0], &config);
    let error = error.err().unwrap().to_string();
    assert!(
        error.contains("32×1") && error.contains("max_texture"),
        "{error}"
    );
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn smaller_textures_match_the_baker() {
    let (device, queue) = open();
    let importer = Importer::new(&device, &queue).unwrap();
    // Odd dimensions and sharp colour and alpha changes expose rounding differences.
    let (width, height) = (13, 6);
    let pixels: Vec<[u8; 4]> = (0..width * height)
        .map(|i: u32| {
            [
                i * 53,
                i * 29 + 90,
                i * 101,
                if i.is_multiple_of(5) { 0 } else { i * 17 },
            ]
            .map(|v| v as u8)
        })
        .collect();
    for srgb in [true, false] {
        let mut model = plain(square(), vec![[0, 1, 2]]);
        model.images.push(Image {
            width,
            height,
            rgba: pixels.as_flattened().to_vec(),
            srgb,
        });
        let texture = Some(0);
        model.scene.materials[0] = Material {
            color_texture: texture.filter(|_| srgb),
            normal_texture: texture.filter(|_| !srgb),
            cutoff: Some(0.5),
            ..Default::default()
        };
        let source = importer.upload(&model).unwrap().finish().unwrap();
        let texture = source.textures[0].texture();
        assert_eq!(texture.mip_level_count(), 4);
        for level in 0..4 {
            let size = [width >> level, (height >> level).max(1)];
            let expected = model.bake_material(0, size[0]).unwrap();
            assert_eq!([expected.width, expected.height], size);

            // Pad each row to the GPU's copy alignment.
            let copy = device.create_buffer(&w::BufferDescriptor {
                label: None,
                size: 256 * u64::from(size[1]),
                usage: U::COPY_DST | U::COPY_SRC,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                w::TexelCopyTextureInfo {
                    mip_level: level,
                    ..texture.as_image_copy()
                },
                w::TexelCopyBufferInfo {
                    buffer: &copy,
                    layout: w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: None,
                    },
                },
                w::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
            );
            queue.submit([encoder.finish()]).unwrap();
            let bytes: Vec<[u8; 4]> = read(&device, &queue, &copy);
            for (i, texel) in expected.texels.iter().enumerate() {
                let at = i / size[0] as usize * 64 + i % size[0] as usize;
                let encode = |v: f32| {
                    if v <= 0.0031308 {
                        v * 12.92
                    } else {
                        1.055 * v.powf(1. / 2.4) - 0.055
                    }
                };
                // Compare only RGB for normal maps because the baker discards their alpha.
                let want = if srgb {
                    let color = texel.rgba.truncate().map(encode);
                    vec![color.x, color.y, color.z, texel.rgba.w]
                } else {
                    ((texel.normal + 1.) / 2.).to_array().to_vec()
                };
                // Allow rounding error to accumulate with each smaller mip level.
                for (a, b) in bytes[at].iter().zip(want.iter().map(|v| v * 255.)) {
                    let slack = 1. + 1.5 * level as f32;
                    assert!(
                        (f32::from(*a) - b).abs() <= slack,
                        "level {level}, pixel {i}: {:?} for {want:?}",
                        bytes[at]
                    );
                }
            }
        }
    }
}

use glam::{Mat4, UVec3, Vec2, Vec3, Vec4};
use voxlets_bake::*;

fn quad(z: f32, mat: usize) -> Mesh {
    Mesh {
        vertices: [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]
            .map(|uv| Vertex {
                position: uv.extend(z),
                uv,
                normal: Vec3::Z,
                tangent: Vec4::new(1., 0., 0., 1.),
            })
            .to_vec(),
        faces: vec![[0, 1, 2], [0, 2, 3]],
        material: mat,
    }
}
fn cards(behind: bool, filtered: bool) -> Source {
    let m = Material {
        width: 2,
        height: 1,
        texels: vec![
            Texel::new(Vec4::new(1., 0., 1., 0.45), Vec3::X),
            Texel::new(Vec4::new(0., 1., 0., 1.), Vec3::Z),
        ],
        cutoff: 0.5,
        bilinear: filtered,
        double_sided: true,
        wrap: [Wrap::Clamp; 2],
    };
    let mut placements = vec![Placement {
        mesh: 0,
        transform: Mat4::IDENTITY,
    }];
    if behind {
        placements.push(Placement {
            mesh: 1,
            transform: Mat4::IDENTITY,
        });
    }
    Source {
        meshes: vec![quad(0.25, 0), quad(0.75, 1)],
        placements,
        materials: vec![m, Material::opaque(Vec3::Y)],
    }
}
fn grid() -> Grid {
    Grid {
        lower: Vec3::ZERO,
        edge: 1.,
        dims: UVec3::splat(4),
    }
}
fn settings() -> Settings {
    Settings {
        fit: Fit::Directional,
        ..Default::default()
    }
}
#[test]
fn masked_holes_pass_through_to_a_second_surface() {
    let mut s = cards(false, false);
    let masked = s.prepare().unwrap().cpu_level(grid(), settings()).unwrap();
    assert_eq!(masked.occupied(), 1);
    assert!((masked.rate(UVec3::ZERO, Vec3::Z) - 2f32.ln()).abs() < 0.001);
    assert_eq!(masked.rate(UVec3::ZERO, Vec3::X), 0.);
    assert_eq!(masked.record(UVec3::ZERO).unwrap()[0], 0xff00);
    s.materials[0].cutoff = 0.43;
    let accepted = s.prepare().unwrap().cpu_level(grid(), settings()).unwrap();
    let behind = cards(true, false)
        .prepare()
        .unwrap()
        .cpu_level(grid(), settings())
        .unwrap();
    assert_eq!(
        accepted.rate(UVec3::ZERO, Vec3::Z),
        behind.rate(UVec3::ZERO, Vec3::Z)
    );
    assert!(behind.rate(UVec3::ZERO, Vec3::Z) > 4.);
    assert_eq!(behind.record(UVec3::ZERO).unwrap()[0], 0xff00);
    assert_ne!(accepted.record(UVec3::ZERO).unwrap()[0], 0xff00);
}

/// A flat card showing four pixels in a row: a hole, then red, green and blue.
/// `tiles` is how many copies fit across the card.
fn strip(wrap: Wrap, start: f32, tiles: f32) -> Source {
    let mut card = quad(0.5, 0);
    for v in &mut card.vertices {
        v.uv.x = start + tiles * v.uv.x;
    }
    let texels = [
        [0., 0., 0., 0.],
        [1., 0., 0., 1.],
        [0., 1., 0., 1.],
        [0., 0., 1., 1.],
    ]
    .map(|c| Texel::new(c.into(), Vec3::ZERO));
    Source::single(
        card.vertices,
        card.faces,
        Material {
            width: 4,
            height: 1,
            texels: texels.to_vec(),
            cutoff: 0.5,
            bilinear: false,
            double_sided: true,
            wrap: [wrap, Wrap::Clamp],
        },
    )
}

/// Reads the colour of each eighth of a card, or `None` where there is a hole.
fn colors(level: &Level) -> [Option<u32>; 8] {
    std::array::from_fn(|x| {
        let cell = UVec3::new(x as u32, 4, 3);
        level.record(cell).map(|r| r[0] & 0xffffff)
    })
}

/// Cells whose sides line up with the pixels of two copies of the strip.
fn eighths() -> Grid {
    Grid {
        lower: Vec3::Z * 0.03,
        edge: 0.125,
        dims: UVec3::splat(12),
    }
}

const NONE: Option<u32> = None;
const RED: Option<u32> = Some(0xff);
const GREEN: Option<u32> = Some(0xff00);
const BLUE: Option<u32> = Some(0xff0000);

/// Each wrap mode, where the card starts in the texture, and what it should show.
const WRAPPED: [(Wrap, f32, [Option<u32>; 8]); 5] = [
    (
        Wrap::Repeat,
        0.,
        [NONE, RED, GREEN, BLUE, NONE, RED, GREEN, BLUE],
    ),
    (
        Wrap::Repeat,
        -1.25,
        [BLUE, NONE, RED, GREEN, BLUE, NONE, RED, GREEN],
    ),
    (
        Wrap::Mirror,
        0.,
        [NONE, RED, GREEN, BLUE, BLUE, GREEN, RED, NONE],
    ),
    (
        Wrap::Mirror,
        -1.,
        [BLUE, GREEN, RED, NONE, NONE, RED, GREEN, BLUE],
    ),
    (
        Wrap::Clamp,
        0.25,
        [RED, GREEN, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE],
    ),
];

#[test]
fn textures_repeat_mirror_and_clamp() {
    for (wrap, start, expected) in WRAPPED {
        let source = strip(wrap, start, 2.).prepare().unwrap();
        let level = source.cpu_level(eighths(), Settings::default()).unwrap();
        assert_eq!(colors(&level), expected, "{wrap:?} from {start}");
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_textures_repeat_mirror_and_clamp() {
    for gpu in open_gpu() {
        for (wrap, start, expected) in WRAPPED {
            let source = strip(wrap, start, 2.).prepare().unwrap();
            let level = gpu.level(&source, eighths(), Settings::default()).unwrap();
            assert_eq!(colors(&level), expected, "{wrap:?} from {start}");
        }
        // Blending across the join must read the first copy's far side.
        for (wrap, expected) in [(Wrap::Repeat, 0x7f007f), (Wrap::Mirror, 0xff)] {
            let mut source = strip(wrap, 1., 0.);
            source.materials[0].bilinear = true;
            source.materials[0].texels[0].rgba = Vec4::new(1., 0., 0., 1.);
            if wrap == Wrap::Mirror {
                source.materials[0].texels[3].rgba = Vec4::new(1., 0., 0., 1.);
            }
            let source = source.prepare().unwrap();
            let cpu = source.cpu_level(eighths(), Settings::default()).unwrap();
            let device = gpu.level(&source, eighths(), Settings::default()).unwrap();
            for level in [cpu, device] {
                let color = colors(&level)[3].unwrap();
                for (a, b) in color
                    .to_le_bytes()
                    .into_iter()
                    .zip(u32::to_le_bytes(expected))
                {
                    assert!(a.abs_diff(b) <= 1, "{wrap:?}: {color:06x}");
                }
            }
        }
    }
}

/// A red card that shows only its +Z side, under a green card that hides it from +Z.
/// Red appears only when `transform` turns the red card over.
fn covered(transform: Mat4) -> Source {
    let mut red = Material::opaque(Vec3::X);
    red.double_sided = false;
    let card = |mesh, transform| Placement { mesh, transform };
    Source {
        meshes: vec![quad(0., 0), quad(0.75, 1)],
        placements: vec![
            card(0, Mat4::from_translation(Vec3::Z * 0.5) * transform),
            card(1, Mat4::IDENTITY),
        ],
        materials: vec![red, Material::opaque(Vec3::Y)],
    }
}

/// Each placement of the red card and whether it turns over.
fn turned() -> [(Mat4, bool); 3] {
    let mirrored = Mat4::from_translation(Vec3::X) * Mat4::from_scale(Vec3::new(-1., 1., 1.));
    [
        (Mat4::IDENTITY, false),
        (mirrored, false),
        (Mat4::from_scale(Vec3::new(1., 1., -1.)), true),
    ]
}

fn check_sides(level: &Level, turned: bool) {
    let color = level.record(UVec3::ZERO).unwrap()[0] & 0xffffff;
    assert_eq!(color != 0xff00, turned, "{color:06x}");
}

#[test]
fn mirrored_copies_show_the_same_side() {
    for (transform, turned) in turned() {
        let source = covered(transform).prepare().unwrap();
        check_sides(&source.cpu_level(grid(), settings()).unwrap(), turned);
    }
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_mirrored_copies_show_the_same_side() {
    for gpu in open_gpu() {
        for (transform, turned) in turned() {
            let source = covered(transform).prepare().unwrap();
            check_sides(&gpu.level(&source, grid(), settings()).unwrap(), turned);
        }
    }
}

#[test]
fn unusable_voxel_widths_say_what_is_wrong() {
    let source = cards(false, false).prepare().unwrap();
    let error = |edge| source.grid(edge).unwrap_err().to_string();

    // The card is one unit wide and high, and flat.
    let large = error(0.0001);
    assert!(large.contains("10004 × 10004 × 4"), "{large}");
    for edge in [0., -1., f32::NAN] {
        let invalid = error(edge);
        assert!(invalid.contains("positive width"), "{invalid}");
    }
    assert_eq!(source.grid(0.25).unwrap().dims, UVec3::new(8, 8, 4));
}
#[test]
fn a_cutoff_above_one_hides_everything() {
    let mut source = cards(false, false);
    source.materials[0].cutoff = 1.1;
    let level = source
        .prepare()
        .unwrap()
        .cpu_level(grid(), settings())
        .unwrap();
    assert_eq!(level.occupied(), 0);
}

#[test]
fn round_trip_and_reject_corrupt_assets() {
    let p = cards(true, true).prepare().unwrap();
    let baked = p.bake(&[0.125, 0.25], settings()).unwrap();
    let mut bytes = Vec::new();
    baked.write(&mut bytes).unwrap();
    assert_eq!(Voxels::decode(&bytes).unwrap(), baked);
    for n in [0, 8, 44, 100, bytes.len() - 1] {
        assert!(Voxels::decode(&bytes[..n]).is_err());
    }
    for index in [0, 40, 60, 72, 76, 44 + 2 * 36 + 8] {
        let mut b = bytes.clone();
        b[index..index + 4].fill(255);
        assert!(
            Voxels::decode(&b).is_err(),
            "accepted corrupt field at {index}"
        );
    }
    assert!(p.bake(&[0.5, 0.25], settings()).is_err());
    assert!(
        p.bake(
            &[0.5],
            Settings {
                samples: 0,
                ..settings()
            }
        )
        .is_err()
    );
    assert!(p.bake(&[f32::NAN], settings()).is_err());
    assert_ne!(
        baked.source_hash(),
        p.bake(&[0.125, 0.25], Settings::default())
            .unwrap()
            .source_hash()
    );
}

/// Tests the compute shader on the default GPU and ray tracing if available.
/// Set `WGPU_BACKEND` to choose a graphics API or `WGPU_ADAPTER_NAME` to pick
/// a GPU. The test fails if no GPU matches the name.
#[cfg(feature = "gpu")]
fn open_gpu() -> Vec<GpuBaker> {
    let devices = open_devices(&wgpu::Limits::default());
    devices.into_iter().map(|(_, _, gpu)| gpu).collect()
}

/// Like [`open_gpu`], but also returns the devices. They have no more than these limits.
#[cfg(feature = "gpu")]
fn open_devices(limits: &wgpu::Limits) -> Vec<(wgpu::Device, wgpu::Queue, GpuBaker)> {
    let options = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = wgpu::Instance::new(options);
    // An adapter is only meant to create one device, so look it up for each.
    let find = || {
        pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(
            &instance, None,
        ))
        .unwrap()
    };
    let adapter = find();
    let most = adapter.limits();
    eprintln!(
        "{:?}\nlargest buffer {}, largest storage binding {}, storage buffers per stage {}, features {:?}",
        adapter.get_info(),
        most.max_buffer_size,
        most.max_storage_buffer_binding_size,
        most.max_storage_buffers_per_shader_stage,
        adapter.features()
    );
    let open = |options: &wgpu::DeviceDescriptor| {
        let (d, q) = pollster::block_on(find().request_device(options)).unwrap();
        let gpu = GpuBaker::new(&d, &q).unwrap();
        let rays = !options.required_features.is_empty();
        assert_eq!(gpu.uses_ray_tracing(), rays);
        (d, q, gpu)
    };
    let mut opened = vec![open(&wgpu::DeviceDescriptor {
        required_limits: limits.clone(),
        ..Default::default()
    })];
    let rays = wgpu::Features::EXPERIMENTAL_RAY_QUERY;
    if adapter.features().contains(rays) {
        opened.push(open(&wgpu::DeviceDescriptor {
            required_features: rays,
            required_limits: limits.clone().using_acceleration_structure_values(most),
            // SAFETY: the tests accept that experimental features may have bugs.
            experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
            ..Default::default()
        }));
    } else {
        eprintln!("No ray tracing hardware support, so only the compute shader is tested");
    }
    opened
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_matches_cpu() {
    for gpu in open_gpu() {
        matches_cpu(&gpu);
    }
}

#[cfg(feature = "gpu")]
fn matches_cpu(gpu: &GpuBaker) {
    let (options, tags) = recipe();
    for x in [0., 1.] {
        let mut src = cards(true, false);
        src.placements[1].transform = Mat4::from_translation(Vec3::X * x);
        let plan = options.prepare(&src, &tags).unwrap();
        let cpu = plan.bake().unwrap();
        let device = plan.bake_gpu(gpu).unwrap();
        for k in 0..cpu.levels().len() - 1 {
            let (c1, e1) = cpu.cluster(k).unwrap();
            let (c2, e2) = device.cluster(k).unwrap();
            assert_eq!(c1.grid(), c2.grid());
            assert_eq!(c1.occupied(), c2.occupied());
            assert!(e1.iter().zip(e2).all(|(x, y)| (x - y).abs() < 0.002));
        }
        assert_eq!(cpu.source_hash(), device.source_hash());
        for (a, b) in cpu.levels().iter().zip(device.levels()) {
            assert_eq!(a.grid(), b.grid());
            for i in 0..a.grid().cells() {
                let c = a.grid().coords(i);
                for dir in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE.normalize()] {
                    assert!((a.rate(c, dir) - b.rate(c, dir)).abs() < 0.002);
                }
            }
        }
    }
    let mut rotated = cards(true, true);
    rotated.placements.push(Placement {
        mesh: 0,
        transform: Mat4::from_translation(Vec3::new(0.7, 0., 0.15))
            * Mat4::from_rotation_y(0.46)
            * Mat4::from_scale(Vec3::new(-1.1, 1.3, 0.8)),
    });
    for src in [cards(false, false), cards(true, false), rotated] {
        let p = src.prepare().unwrap();
        for fit in [Fit::Scalar, Fit::Directional] {
            let s = Settings { fit, ..settings() };
            for g in [grid(), p.grid(0.14).unwrap()] {
                let cpu = p.cpu_level(g, s).unwrap();
                let device = gpu.level(&p, g, s).unwrap();
                assert!(cpu.occupied() > 0);
                assert_eq!(cpu.occupied(), device.occupied());
                for i in 0..g.cells() {
                    let c = g.coords(i);
                    assert_eq!(g.index(c), i);
                    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                        assert!(
                            (cpu.rate(c, axis) - device.rate(c, axis)).abs() < 0.01,
                            "cell {c}, axis {axis}, {fit:?}: CPU {}, GPU {}",
                            cpu.rate(c, axis),
                            device.rate(c, axis)
                        );
                    }
                    if let Some(a) = cpu.record(c) {
                        let b = device.record(c).unwrap();
                        for (x, y) in a[0].to_le_bytes().into_iter().zip(b[0].to_le_bytes()) {
                            assert!(x.abs_diff(y) <= 1);
                        }
                        for k in 1..4 {
                            for shift in [0, 16] {
                                let f = |v: u32| half::f16::from_bits((v >> shift) as u16).to_f32();
                                assert!((f(a[k]) - f(b[k])).abs() < 0.002);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn recipe() -> (BakeOptions, BakeTags) {
    let options = BakeOptions {
        edges: vec![0.25, 0.5],
        defaults: TagOptions {
            include: Some(false),
            fit: Some(Fit::Scalar),
        },
        tags: [
            (
                "scrim".into(),
                TagOptions {
                    include: Some(true),
                    fit: Some(Fit::Directional),
                },
            ),
            (
                "post".into(),
                TagOptions {
                    include: Some(true),
                    fit: None,
                },
            ),
        ]
        .into(),
        ..BakeOptions::default()
    };
    let tags = BakeTags {
        materials: [(0, "scrim".into()), (1, "post".into())].into(),
        ..BakeTags::default()
    };
    (options, tags)
}

#[test]
fn inclusion_filters_bounds_materials_and_cache_keys() {
    let (options, mut tags) = recipe();
    let mut src = cards(true, false);
    src.placements[1].transform = Mat4::from_translation(Vec3::X * 500.);
    tags.meshes.insert(1, "omit".into());
    let baked = options.prepare(&src, &tags).unwrap().bake().unwrap();
    // Unused geometry, even a bad texture, must never enter the GPU upload.
    src.materials[1].texels.clear();
    src.meshes[1].faces.clear();
    assert_eq!(options.prepare(&src, &tags).unwrap().bake().unwrap(), baked);
    src.materials.truncate(1);
    src.meshes.truncate(1);
    src.placements.truncate(1);
    let direct = src
        .prepare()
        .unwrap()
        .bake(&options.edges, settings())
        .unwrap();
    assert_eq!(direct, baked);
    assert!(options.prepare(&src, &tags).is_err());
    assert!(options.prepare(&src, &BakeTags::default()).is_err());
}

#[test]
fn tagged_fits_follow_first_hits_and_primitive_precedence() {
    let (options, mut tags) = recipe();
    let mut src = cards(true, false);
    let union = options
        .prepare(&src, &tags)
        .unwrap()
        .cpu_level(grid())
        .unwrap();
    let direct = src
        .prepare()
        .unwrap()
        .cpu_level(grid(), settings())
        .unwrap();
    assert_eq!(union, direct);
    // Both tags use the same material but the second mesh overrides it.
    src.meshes[1].material = 0;
    tags.meshes.insert(1, "post".into());
    src.placements[1].transform = Mat4::from_translation(Vec3::X);
    let plan = options.prepare(&src, &tags).unwrap();
    let level = plan.cpu_level(grid()).unwrap();
    assert_eq!(level.fit(), Fit::Directional);
    assert_eq!(level.rate(UVec3::ZERO, Vec3::X), 0.);
    let k = level.rate(UVec3::X, Vec3::X);
    assert!(k > 0.);
    assert_eq!(k, level.rate(UVec3::X, Vec3::Z));
    assert!((k - level.rate(UVec3::X, Vec3::ONE.normalize())).abs() < 1e-6);
    let hash = plan.bake().unwrap().source_hash();
    tags.meshes.clear();
    assert_ne!(
        hash,
        options
            .prepare(&src, &tags)
            .unwrap()
            .bake()
            .unwrap()
            .source_hash()
    );
    // A fully rejected directional card cannot change the scalar fit behind it.
    let mut rejected = cards(true, false);
    for t in &mut rejected.materials[0].texels {
        t.rgba.w = 0.;
    }
    let only_post = options
        .prepare(&rejected, &tags)
        .unwrap()
        .cpu_level(grid())
        .unwrap();
    assert!((only_post.rate(UVec3::ZERO, Vec3::X) - 1.5f32.ln()).abs() < 0.001);
    assert_eq!(
        only_post.rate(UVec3::ZERO, Vec3::X),
        only_post.rate(UVec3::ZERO, Vec3::Z)
    );
}

#[test]
fn tagged_bakes_validate_the_recipe_and_custom_grid() {
    let (mut options, mut tags) = recipe();
    let src = cards(true, false);
    let plan = options.prepare(&src, &tags).unwrap();
    // The maximum directional rate fits, but a replicated scalar would overflow.
    let tiny = Grid {
        edge: 0.00008,
        ..grid()
    };
    assert!(plan.cpu_level(tiny).is_err());
    tags.meshes.insert(1, "scrim".into());
    assert!(
        options
            .prepare(&src, &tags)
            .unwrap()
            .cpu_level(tiny)
            .is_ok()
    );
    tags.meshes.insert(1, " ".into());
    assert!(options.prepare(&src, &tags).is_err());
    tags.meshes.clear();
    options.edges.reverse();
    assert!(options.prepare(&src, &tags).is_err());
    options.edges.reverse();
    options.samples_per_axis = 0;
    assert!(options.prepare(&src, &tags).is_err());
}

#[test]
fn aligned_mips_retrace_source_and_score_only_adjacent_pairs() {
    let (mut recipe, bindings) = recipe();
    recipe.edges = vec![0.07, 0.15, 0.33];
    let src = cards(true, true);
    assert!(recipe.prepare(&src, &bindings).is_err());
    recipe.edges = vec![0.07, 0.14, 0.28];
    let plan = recipe.prepare(&src, &bindings).unwrap();
    let base = plan.bake().unwrap();
    for (k, level) in base.levels().iter().enumerate() {
        let Some((coarse, scores)) = base.cluster(k) else {
            assert_eq!(k + 1, base.levels().len());
            continue;
        };
        assert!(std::ptr::eq(coarse, &base.levels()[k + 1]));
        assert!(coarse.grid().upper().cmpge(level.grid().upper()).all());
        assert_eq!(coarse.grid().edge, level.grid().edge * 2.);
        assert_eq!(coarse.grid().lower, level.grid().lower);
        assert_eq!(coarse, &plan.cpu_level(coarse.grid()).unwrap());
        assert!(scores.iter().all(|s| s.is_finite() && *s >= 0.));
        assert_eq!(scores.len(), coarse.grid().cells() as usize / 64);
    }
    recipe.seed += 1;
    let other = recipe.prepare(&src, &bindings).unwrap();
    assert_ne!(other.bake().unwrap().source_hash(), base.source_hash());
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_dense_overflow_and_partial_blocks() {
    for gpu in open_gpu() {
        dense_overflow_and_partial_blocks(&gpu);
    }
}

#[cfg(feature = "gpu")]
fn dense_overflow_and_partial_blocks(gpu: &GpuBaker) {
    // Repeated transparent layers must never hide a later solid hit, even
    // when the set of possible triangles exceeds the short-list capacity.
    let mut source = cards(true, false);
    for texel in &mut source.materials[0].texels {
        texel.rgba.w = 0.;
    }
    for i in 0..48 {
        source.placements.push(Placement {
            mesh: 0,
            transform: Mat4::from_translation(Vec3::Z * (i as f32 * 0.007)),
        });
    }
    let p = source.prepare().unwrap();
    for samples in [1, 3, 8, 12, 32] {
        let s = Settings {
            samples,
            ..settings()
        };
        let cpu = p.cpu_level(grid(), s).unwrap();
        let device = gpu.level(&p, grid(), s).unwrap();
        assert_eq!(cpu.occupied(), 1);
        assert_eq!(device.occupied(), 1);
        assert_eq!(device.record(UVec3::ZERO).unwrap()[0], 0xff00);
        let [cpu, device] = [&cpu, &device].map(|level| level.rate(UVec3::ZERO, Vec3::Z));
        assert!(
            (device - cpu).abs() < 0.002,
            "{samples} samples: CPU {cpu}, GPU {device}"
        );
    }
    // Exercise a submission tail, upper padding, scalar and directional
    // scoring and both empty and occupied parents in the same dispatch.
    let mut source = cards(false, false);
    source.placements.push(Placement {
        mesh: 0,
        transform: Mat4::from_translation(Vec3::new(1.2, 0.1, 0.6)),
    });
    let p = source.prepare().unwrap();
    for fit in [Fit::Scalar, Fit::Directional] {
        let s = Settings { fit, ..settings() };
        let edges = [0.008, 0.016, 0.032, 0.064];
        let a = p.bake(&edges, s).unwrap();
        let b = gpu.bake(&p, &edges, s).unwrap();
        assert_eq!(a.source_hash(), b.source_hash());
        assert_eq!(a.levels()[0].occupied(), b.levels()[0].occupied());
        for i in 0..edges.len() - 1 {
            let left = a.cluster(i).unwrap().1;
            let right = b.cluster(i).unwrap().1;
            assert_eq!(left.len(), right.len());
            for (j, (&x, &y)) in left.iter().zip(right).enumerate() {
                assert!((x - y).abs() < 0.002, "mip {i} block {j}: {x} vs {y}");
            }
        }
    }
}

/// Places a small card first so the sheet's tree starts at a nonzero index.
/// The sheet has 80,000 triangles. Splitting it into several meshes gives it different trees
/// without changing the geometry.
fn sheet(pieces: usize) -> Source {
    waves(200, pieces)
}

/// Like [`sheet`], with this many squares along each side.
fn waves(side: u32, pieces: usize) -> Source {
    let vertices: Vec<_> = (0..=side)
        .flat_map(|y| (0..=side).map(move |x| Vec2::new(x as f32, y as f32) / side as f32))
        .map(|p| Vertex::at(p.extend(0.3 + 0.1 * (9. * p.x).sin() * (7. * p.y).cos())))
        .collect();
    let mut faces: Vec<_> = (0..side * side)
        .flat_map(|i| {
            let a = i / side * (side + 1) + i % side;
            let b = a + side + 1;
            [[a, a + 1, b + 1], [a, b + 1, b]]
        })
        .collect();
    // Repeat a triangle across a sorting block boundary to test equal keys.
    faces[1000..1300].fill([0, side, side * (side + 1)]);
    let mut meshes = vec![quad(0.75, 0)];
    meshes.extend(faces.chunks(faces.len() / pieces).map(|part| Mesh {
        vertices: vertices.clone(),
        faces: part.to_vec(),
        material: 0,
    }));
    Source {
        placements: (0..meshes.len())
            .map(|mesh| Placement {
                mesh,
                transform: Mat4::IDENTITY,
            })
            .collect(),
        meshes,
        materials: vec![Material::opaque(Vec3::Y)],
    }
}

#[test]
fn cpu_bakes_large_meshes() {
    let [whole, split] = [1, 2].map(|pieces| {
        let p = sheet(pieces).prepare().unwrap();
        p.bake(&[0.04, 0.08], settings()).unwrap()
    });
    assert!(whole.levels()[0].occupied() > 625);
    assert_eq!(whole.levels(), split.levels());
    assert_eq!(whole.cluster(0).unwrap().1, split.cluster(0).unwrap().1);
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_builds_trees_for_large_meshes() {
    for gpu in open_gpu() {
        let edges = [0.01, 0.02, 0.04];
        let [whole, split] = [1, 2].map(|pieces| {
            let p = sheet(pieces).prepare().unwrap();
            gpu.bake(&p, &edges, settings()).unwrap()
        });
        assert!(whole.levels()[0].occupied() > 10_000);
        let scores = |v: &Voxels, i| v.cluster(i).unwrap().1.to_vec();
        if !gpu.uses_ray_tracing() {
            assert_eq!(whole.levels(), split.levels());
            for i in 0..edges.len() - 1 {
                assert_eq!(scores(&whole, i), scores(&split, i));
            }
            continue;
        }
        // Allow small differences because ray tracing hardware can produce
        // slightly different voxel values even between identical bakes.
        for (a, b) in whole.levels().iter().zip(split.levels()) {
            assert!(most_different(a, b) < 0.05);
        }
        for i in 0..edges.len() - 1 {
            let (a, b) = (scores(&whole, i), scores(&split, i));
            assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 0.002));
        }
    }
}

/// Returns the largest difference in the light that passes through any cell.
#[cfg(feature = "gpu")]
fn most_different(a: &Level, b: &Level) -> f32 {
    assert_eq!(a.grid(), b.grid());
    let grid = a.grid();
    (0..grid.cells())
        .flat_map(|i| [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| (grid.coords(i), axis)))
        .map(|(cell, axis)| {
            let [a, b] = [a, b].map(|level| (-level.rate(cell, axis) * grid.edge).exp());
            (a - b).abs()
        })
        .fold(0., f32::max)
}

/// Checks the smallest search trees, and many trees built together. A tree over one item
/// has no branches, so it's laid out differently.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_builds_trees_of_every_size() {
    // Each mesh is a row of separate triangles, each at its own height.
    let row = |count: u32| {
        let vertices = (0..count).flat_map(|i| {
            let low = Vec3::new(0.11 * i as f32, 0.02 * i as f32, 0.013 * i as f32);
            [Vec3::ZERO, Vec3::new(0.1, 0., 0.03), Vec3::new(0., 0.4, 0.)]
                .map(|p| Vertex::at(low + p))
        });
        Mesh {
            vertices: vertices.collect(),
            faces: (0..count).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect(),
            material: 0,
        }
    };
    let bakers = open_gpu();
    for (sizes, copies) in [
        (vec![1], 1),
        (vec![1], 2),
        (vec![2], 1),
        (vec![1, 1, 1], 1),
        (vec![1, 2, 1, 3, 40, 1, 7], 1),
        (vec![5, 1, 2], 20),
    ] {
        let placements = (0..sizes.len() * copies).map(|i| Placement {
            mesh: i % sizes.len(),
            transform: Mat4::from_translation(Vec3::new(
                0.,
                0.31 * i as f32,
                0.17 * (i % 5) as f32,
            )) * Mat4::from_rotation_z(0.2 * i as f32),
        });
        let source = Source {
            placements: placements.collect(),
            meshes: sizes.iter().map(|&n| row(n)).collect(),
            materials: vec![Material::opaque(Vec3::Y)],
        };
        let source = source.prepare().unwrap();
        let grid = source.grid(0.05).unwrap();
        let cpu = source.cpu_level(grid, settings()).unwrap();
        assert!(cpu.occupied() > sizes.len() * copies);
        for gpu in &bakers {
            let device = gpu.level(&source, grid, settings()).unwrap();
            let different = most_different(&cpu, &device);
            assert!(different < 0.05, "{sizes:?} × {copies}: {different}");
        }
    }
}

/// Checks each compact format against the one that the CPU writes from the same voxels.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_stores_the_same_formats_as_the_cpu() {
    use voxlets_core::encoding::{Encoding, Profile};
    let hidden = {
        let mut source = cards(false, false);
        source.materials[0].cutoff = 1.1;
        source
    };
    // Tilted cards, so every shading value is large enough to fit in a byte. The low cutoff
    // shows both colours of the texture.
    let tilted = |scale: f32| {
        let mut source = cards(false, false);
        source.materials[0].cutoff = 0.4;
        source.placements[0].transform = Mat4::from_scale(Vec3::splat(scale))
            * Mat4::from_rotation_x(0.7)
            * Mat4::from_rotation_y(0.6);
        (source, vec![0.1 * scale, 0.2 * scale])
    };
    let models = [
        (sheet(1), vec![0.01, 0.02, 0.04]),
        (cards(true, false), vec![0.05, 0.1]),
        (hidden, vec![0.1, 0.2]),
        tilted(1.),
        // Voxels this large have a density too low for half precision.
        tilted(1e6),
    ];

    // How often each choice was made, so that none goes untested.
    let mut seen = std::collections::HashSet::new();
    for (device, queue, gpu) in open_devices(&wgpu::Limits::default()) {
        for ((source, edges), fit) in models
            .iter()
            .flat_map(|model| [Fit::Scalar, Fit::Directional].map(|fit| (model, fit)))
        {
            let scene = gpu.upload(&source.prepare().unwrap()).unwrap();
            let s = Settings { fit, ..settings() };
            let field = gpu.start(&scene, edges, s).unwrap().finish().unwrap();
            let voxels = field.read(&gpu, [0; 16]).unwrap();
            let profile = Profile::new(&voxels);
            for (encoding, sparse) in [
                Encoding::Original,
                Encoding::Lossless,
                Encoding::HalfRate,
                Encoding::Normals8,
                Encoding::Compact,
            ]
            .into_iter()
            .flat_map(|encoding| [false, true].map(|sparse| (encoding, sparse)))
            {
                let stored = field.encode(&gpu, encoding, sparse).unwrap();
                assert_eq!(stored.len(), voxels.levels().len());
                let mut encoder = device.create_command_encoder(&Default::default());
                let mut copies: Vec<_> = stored
                    .iter()
                    .map(|(buffer, _)| Readback::record(&device, &mut encoder, buffer))
                    .collect();
                queue.submit([encoder.finish()]).unwrap();
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                for (k, (level, copy)) in voxels.levels().iter().zip(&mut copies).enumerate() {
                    let plan = profile.plan(level, k, encoding, sparse);
                    let mut words = copy.take::<u32>().unwrap().unwrap();
                    words.truncate(stored[k].1.byte_len() / 4);
                    assert!(
                        words[..] == plan.encode(level)[..],
                        "{fit:?} level {k} as {encoding:?}, sparse {sparse}: {plan:?} and {:?}",
                        stored[k].1
                    );
                    assert_eq!(field.profile.occupied_bounds(k), profile.occupied_bounds(k));
                    let choices = [
                        plan.grouped(),
                        plan.variable_color(),
                        plan.half_rate(),
                        plan.normals8(),
                    ];
                    if encoding == Encoding::Compact && level.occupied() > 0 {
                        seen.extend(choices.into_iter().enumerate().map(|c| (fit as u32, c)));
                    }
                }
            }
        }
    }
    for fit in [Fit::Scalar, Fit::Directional] {
        for (choice, name) in ["grouped", "coloured", "half", "bytes"].iter().enumerate() {
            for on in [false, true] {
                // Only scalar voxels use half precision, and the baker never makes shading
                // values that don't fit in a byte.
                let possible = match *name {
                    "half" => fit == Fit::Scalar || !on,
                    "bytes" => on,
                    _ => true,
                };
                let tested = seen.contains(&(fit as u32, (choice, on)));
                assert_eq!(tested, possible, "{fit:?}, {name}: {on}");
            }
        }
    }
}

/// Checks that a job can be dropped at any point, even while the GPU is working on it, without
/// harming other bakes of the same model.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_bakes_can_be_cancelled() {
    let source = cards(true, false).prepare().unwrap();
    let edges = [0.05, 0.1];
    let expected = source.bake(&edges, settings()).unwrap();
    for (device, _, gpu) in open_devices(&wgpu::Limits::default()) {
        // Cancel after every number of steps, up to a whole bake. Use a new model each time,
        // so that the first steps prepare it.
        let whole = (0..100).find(|&steps| {
            let scene = gpu.upload(&source).unwrap();
            let start = || gpu.start(&scene, &edges, settings()).unwrap();
            let (mut job, other) = (start(), start());
            let mut done = false;
            for _ in 0..steps {
                // Let the GPU catch up before each step, so that every step does something.
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                done = job.advance().unwrap().is_some();
            }
            drop(job);
            let field = other.finish().unwrap().read(&gpu, [0; 16]).unwrap();
            for (a, b) in expected.levels().iter().zip(field.levels()) {
                assert!(most_different(a, b) < 0.05);
            }
            done
        });
        // It prepares the model, marks both levels, then counts, lists, traces both, keeps,
        // packs and scores.
        assert!(whole.unwrap() > 9, "{whole:?} steps");
    }
}

/// Checks two bakes that share a model while it is still being prepared. This model has
/// 720,000 triangles, so preparing it takes several submissions.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_bakes_can_share_an_unprepared_model() {
    // Four meshes, so that ray tracing hardware can prepare them in several submissions too.
    let source = waves(600, 4).prepare().unwrap();
    let edges = [[0.04, 0.08], [0.06, 0.12]];
    let expected = edges.map(|edges| source.bake(&edges, settings()).unwrap());
    for (device, _, gpu) in open_devices(&wgpu::Limits::default()) {
        let scene = gpu.upload(&source).unwrap();
        let mut jobs = edges.map(|edges| gpu.start(&scene, &edges, settings()).unwrap());
        let mut fields = [None, None];
        for _ in 0..1000 {
            // Take turns, so that each job submits part of the preparation.
            for (job, field) in jobs.iter_mut().zip(&mut fields) {
                if field.is_none() {
                    *field = job.advance().unwrap();
                }
            }
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        for ((field, job), expected) in fields.into_iter().zip(&mut jobs).zip(&expected) {
            let field = field.expect("the bake never finished");
            let field = field.read(&gpu, [0; 16]).unwrap();
            for (a, b) in expected.levels().iter().zip(field.levels()) {
                assert!(a.occupied() > 100);
                assert!(most_different(a, b) < 0.05);
            }
            assert!(job.advance().is_err(), "a finished job went on");
        }
    }
}

/// Checks that a bake can advance in a callback that runs while another bake of the same
/// model submits work.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_bakes_can_advance_in_callbacks() {
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    let source = sheet(1).prepare().unwrap();
    let edges = [0.04, 0.08];
    let expected = source.bake(&edges, settings()).unwrap();
    for (device, queue, gpu) in open_devices(&wgpu::Limits::default()) {
        let scene = gpu.upload(&source).unwrap();
        let start = || gpu.start(&scene, &edges, settings()).unwrap();
        let first = start();
        let second = Arc::new(Mutex::new(start()));

        // Once the GPU has nothing left to do, a new callback runs inside the next submission.
        queue.submit([]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let (called, result) = mpsc::channel();
        let job = second.clone();
        queue.on_submitted_work_done(move || {
            let result = job.lock().unwrap().advance();
            drop(job);
            called.send(result).unwrap();
        });
        assert!(result.try_recv().is_err(), "the callback ran too early");

        // A deadlock would never end, so wait for another thread instead.
        let (done, finished) = mpsc::channel();
        std::thread::spawn(move || done.send(first.finish()));
        let first = finished.recv_timeout(Duration::from_secs(20));
        let first = first.expect("the bakes are waiting for each other");
        assert!(result.recv().unwrap().unwrap().is_none());

        let second = Arc::into_inner(second).unwrap().into_inner().unwrap();
        for field in [first, second.finish()] {
            let field = field.unwrap().read(&gpu, [0; 16]).unwrap();
            for (a, b) in expected.levels().iter().zip(field.levels()) {
                assert!(a.occupied() > 100);
                assert!(most_different(a, b) < 0.05);
            }
        }
    }
}

/// Checks grids with too many blocks for one dispatch of each shader.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_bakes_grids_with_many_blocks() {
    // Spread the triangles out, so that every part of the grid has some.
    let triangle = [
        Vec3::ZERO,
        Vec3::new(0.09, 0.02, 0.),
        Vec3::new(0.01, 0.04, 0.08),
    ];
    let vertices = (0..125).flat_map(|i| {
        let cell = Vec3::new((i % 5) as f32, (i / 5 % 5) as f32, (i / 25) as f32);
        triangle.map(|p| Vertex::at(0.22 * cell + p))
    });
    let source = Source::single(
        vertices.collect(),
        (0..125).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect(),
        Material::opaque(Vec3::Y),
    );
    let source = source.prepare().unwrap();
    let edges = [0.005, 0.01];
    let expected = source.bake(&edges, settings()).unwrap();
    // More than the most blocks in one dispatch, and more than the most to compare at once.
    assert!(expected.levels()[0].grid().cells() / 64 > 65_535);
    assert!(expected.levels()[1].grid().cells() / 64 > 8_192);
    for gpu in open_gpu() {
        let field = gpu.bake(&source, &edges, settings()).unwrap();
        for (a, b) in expected.levels().iter().zip(field.levels()) {
            assert!(a.occupied() > 1000);
            assert!(a.occupied().abs_diff(b.occupied()) < 5);
            assert!(most_different(a, b) < 0.05);
        }
        let [a, b] = [&expected, &field].map(|v| v.cluster(0).unwrap().1);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.005));
    }
}

/// Checks that a model or a grid too large for the device is an error rather than a crash
/// or a slower bake.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_refuses_bakes_that_do_not_fit() {
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: 1 << 20,
        ..Default::default()
    };
    let large = sheet(1).prepare().unwrap();
    let small = cards(true, false).prepare().unwrap();
    let other = &open_devices(&limits)[0].2;
    for (_, _, gpu) in open_devices(&limits) {
        let scene = other.upload(&small).unwrap();
        let error = gpu.start(&scene, &[0.1], settings()).err().unwrap();
        assert!(error.to_string().contains("another device"), "{error}");
        let error = gpu.upload(&large).err().unwrap().to_string();
        assert!(error.contains("for its vertices"), "{error}");
        // A small bake fits.
        gpu.bake(&small, &[0.1], settings()).unwrap();
        // The settings allow this many cells, but their directory takes over 1 MB.
        let error = gpu
            .bake(&small, &[0.004], settings())
            .unwrap_err()
            .to_string();
        assert!(error.contains("for its voxels"), "{error}");
    }

    // Here the grid fits, but the voxels found in it don't.
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: 2 << 20,
        ..Default::default()
    };
    for (device, _, gpu) in open_devices(&limits) {
        let scene = gpu.upload(&small).unwrap();
        let mut job = gpu.start(&scene, &[0.004], settings()).unwrap();
        let error = (0..1000).find_map(|_| {
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            job.advance().err()
        });
        let error = error.expect("the bake went on").to_string();
        assert!(error.contains("for its voxels"), "{error}");
        assert!(job.advance().is_err(), "a failed job went on");
    }
}

/// Checks that rounding errors don't make rays miss nearly flat meshes
/// placed far from the origin.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_keeps_hits_on_nearly_flat_placements() {
    let vertices = [[0., 0., 0.], [1., 0., 0.3], [0.2, 1., 1.], [0.9, 0.8, 0.1]]
        .map(|p| Vertex::at(p.into()))
        .to_vec();
    let mut source = Source::single(
        vertices,
        vec![[0, 1, 2], [1, 3, 2]],
        Material::opaque(Vec3::Y),
    );
    // Stack 40 copies to exceed the 32-triangle limit per cell and trigger
    // a full search, which uses ray tracing when available.
    source.placements = (0..12)
        .flat_map(|i| [i; 40])
        .map(|i| {
            let turn = Mat4::from_rotation_y(i as f32 * 0.5) * Mat4::from_rotation_x(i as f32);
            let flat = Mat4::from_cols(
                Vec4::X,
                Vec4::new(0.6, 0.8, 0., 0.),
                Vec4::new(0.3, 0.95, 0.001, 0.),
                Vec4::W,
            );
            Placement {
                mesh: 0,
                transform: Mat4::from_translation(Vec3::new(9., 21., 7. + 0.1 * i as f32))
                    * turn
                    * flat,
            }
        })
        .collect();
    let p = source.prepare().unwrap();
    let g = p.grid(0.1).unwrap();
    let cpu = p.cpu_level(g, Settings::default()).unwrap();
    for gpu in open_gpu() {
        let device = gpu.level(&p, g, Settings::default()).unwrap();
        let (mut sum, mut peak) = (0., 0f32);
        for i in 0..g.cells() {
            let c = g.coords(i);
            let pass = |level: &Level| (-level.rate(c, Vec3::X) * g.edge).exp();
            let error = (pass(&cpu) - pass(&device)).abs();
            sum += error;
            peak = peak.max(error);
        }
        let mean = sum / cpu.occupied() as f32;
        eprintln!(
            "rays {}: {} cells, mean {mean:.6}, peak {peak:.5}",
            gpu.uses_ray_tracing(),
            cpu.occupied()
        );
        assert!(mean < 0.002 && peak < 0.05);
    }
}

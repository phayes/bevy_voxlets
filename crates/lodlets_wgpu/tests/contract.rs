#[path = "../../lodlets/tests/fixtures/mod.rs"]
mod fixtures;
use fixtures::*;
use glam::{Mat4, UVec3, Vec2, Vec3, Vec4};
use lodlets_wgpu::bake::*;

/// Builds a closed sphere of radius 1 centered at the origin.
fn ball(double_sided: bool) -> Source {
    let (rows, columns) = (48, 96);
    let at = |row: u32, column: u32| {
        let up = std::f32::consts::PI * row as f32 / rows as f32;
        let around = std::f32::consts::TAU * column as f32 / columns as f32;
        Vec3::new(up.sin() * around.cos(), up.cos(), up.sin() * around.sin())
    };
    let points = (0..=rows).flat_map(|row| (0..columns).map(move |column| at(row, column)));
    let vertices = points.map(|p| Vertex {
        position: p,
        normal: p,
        uv: Vec2::ZERO,
        tangent: Vec4::ZERO,
    });
    let faces = (0..rows).flat_map(|row| {
        (0..columns).flat_map(move |column| {
            let next = (column + 1) % columns;
            let [a, b] = [row * columns + column, row * columns + next];
            [[a, b, a + columns], [b, b + columns, a + columns]]
        })
    });
    let material = Material {
        double_sided,
        ..Material::opaque(Vec3::ONE)
    };
    Source::single(vertices.collect(), faces.collect(), material)
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_textures_repeat_mirror_and_clamp() {
    for gpu in open_gpu() {
        for (wrap, start, expected) in WRAPPED {
            let source = strip(wrap, start, 2.).prepare().unwrap();
            let level = gpu.level(&source, eighths(), Settings::default()).unwrap();
            assert_eq!(colors(&level), expected, "{wrap:?} from {start}");
        }
        // At the seam, repeat blends opposite ends and mirror samples the same end twice.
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
fn round_trip_and_reject_invalid_settings() {
    let p = cards(true, true).prepare().unwrap();
    let baked = p.bake(&[0.125, 0.25], settings()).unwrap();
    let stored = lodlets::StoredVoxels::new(&baked, false);
    assert_eq!(stored.voxels().unwrap(), baked);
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
fn open_gpu() -> Vec<GpuBaker> {
    let devices = open_devices(&wgpu::Limits::default());
    devices.into_iter().map(|(_, _, gpu)| gpu).collect()
}

/// Opens bakers with the requested device limits and returns their devices and queues.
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

#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_matches_cpu() {
    for gpu in open_gpu() {
        matches_cpu(&gpu);
    }
}

fn matches_cpu(gpu: &GpuBaker) {
    let (mut options, tags) = recipe();
    for (x, solid) in [(0., false), (0., true), (1., false), (1., true)] {
        options.solid = solid;
        let mut src = cards(true, false);
        src.placements[1].transform = Mat4::from_translation(Vec3::X * x);
        let plan = options.prepare(&src, &tags).unwrap();
        let cpu = plan.bake().unwrap();
        let device = gpu.bake_plan(&plan).unwrap();
        assert_eq!(cpu.source_hash(), device.source_hash());
        assert_eq!(cpu.levels().len(), device.levels().len());
        for (a, b) in cpu.levels().iter().zip(device.levels()) {
            assert_eq!((a.grid(), a.occupied()), (b.grid(), b.occupied()));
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
        color: None,
    });
    // Only one mesh has vertex colours and only one placement has a tint.
    let mut colored = cards(true, true);
    colored.meshes[0].colors = [[0.2, 0.9, 0.4], [3., 0.1, 1.], [0.; 3], [1., 0.5, 2.]]
        .map(Vec3::from)
        .to_vec();
    colored.placements.push(Placement {
        mesh: 1,
        transform: Mat4::from_translation(Vec3::new(1.3, 0.2, -0.3)),
        color: Some(Vec3::new(0.3, 0.7, 4.)),
    });
    let sources = [
        cards(false, false),
        cards(true, false),
        rotated,
        colored,
        ball(false),
        ball(true),
    ];
    for src in sources {
        let p = src.prepare().unwrap();
        let usual = KeepFilled::default();
        for (fit, solid, keep_filled) in [
            (Fit::Scalar, false, usual),
            (Fit::Scalar, true, usual),
            (Fit::Scalar, true, KeepFilled::Off),
            (Fit::Directional, false, usual),
            (Fit::Directional, true, usual),
            (Fit::Directional, true, KeepFilled::from(0.5)),
        ] {
            let s = Settings {
                fit,
                solid,
                keep_filled,
                ..settings()
            };
            for g in [grid(), p.grid(0.14).unwrap()] {
                let cpu = p.cpu_level(g, s).unwrap();
                let device = gpu.level(&p, g, s).unwrap();
                // The large grid has few voxels, and solid voxels can leave out all of them.
                assert!(cpu.occupied() > 0 || solid && g == grid());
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

#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_dense_overflow_and_partial_blocks() {
    for gpu in open_gpu() {
        dense_overflow_and_partial_blocks(&gpu);
    }
}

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
            color: None,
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
    // Exercise a submission tail, upper padding and both fits.
    let mut source = cards(false, false);
    source.placements.push(Placement {
        mesh: 0,
        transform: Mat4::from_translation(Vec3::new(1.2, 0.1, 0.6)),
        color: None,
    });
    let p = source.prepare().unwrap();
    for fit in [Fit::Scalar, Fit::Directional] {
        let s = Settings { fit, ..settings() };
        let edges = [0.008, 0.016, 0.032, 0.064];
        let a = p.bake(&edges, s).unwrap();
        let b = gpu.bake(&p, &edges, s).unwrap();
        assert_eq!(a.source_hash(), b.source_hash());
        assert_eq!(a.levels().len(), b.levels().len());
        for (a, b) in a.levels().iter().zip(b.levels()) {
            assert_eq!(a.occupied(), b.occupied());
            assert!(most_different(a, b) < 0.002);
        }
    }
}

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
        if !gpu.uses_ray_tracing() {
            assert_eq!(whole.levels(), split.levels());
            continue;
        }
        // Allow small differences because ray tracing hardware can produce
        // slightly different voxel values even between identical bakes.
        for (a, b) in whole.levels().iter().zip(split.levels()) {
            assert!(most_different(a, b) < 0.05);
        }
    }
}

/// Compares matching grids along all three axes and returns the largest difference
/// in the fraction of light transmitted through one cell. Panics if the grids differ.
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

/// Checks batches of search trees, including single-item trees with no branches.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_builds_trees_of_every_size() {
    // Stagger the triangles in each row so their heights are distinct.
    let row = |count: u32| {
        let vertices = (0..count).flat_map(|i| {
            let low = Vec3::new(0.11 * i as f32, 0.02 * i as f32, 0.013 * i as f32);
            [Vec3::ZERO, Vec3::new(0.1, 0., 0.03), Vec3::new(0., 0.4, 0.)]
                .map(|p| Vertex::at(low + p))
        });
        Mesh {
            vertices: vertices.collect(),
            colors: vec![],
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
            color: None,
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

/// Two voxels with shading values too large for the byte format. Baking never makes these.
/// Their densities only fit in half precision if `thin`.
fn oversized(fit: Fit, thin: bool) -> Voxels {
    let rates = match (fit, thin) {
        (Fit::Scalar, true) => [2f32.to_bits(), 0],
        (Fit::Scalar, false) => [1e12f32.to_bits(), 0],
        (Fit::Directional, _) => [0x4000_3c00, 0x3800],
    };
    let record = |rgb| [rgb, 0x3e00, 0x3c00_0000, 0x3c00_0000, rates[0], rates[1]];
    let cells = [(0, record(0xff)), (37, record(0xff00)), (70, record(0xff))];
    let grid = Grid {
        lower: Vec3::ZERO,
        edge: 0.1,
        dims: UVec3::new(8, 4, 4),
    };
    Voxels::new([0; 16], vec![Level::pack(grid, fit, cells).unwrap()]).unwrap()
}

/// Compares GPU and CPU encodings of the same voxels in each compact format.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_stores_the_same_formats_as_the_cpu() {
    use lodlets::voxels::encoding::{Encoding, Profile};
    let hidden = {
        let mut source = cards(false, false);
        source.materials[0].cutoff = 1.1;
        source
    };
    // Tilt the cards to exercise byte-sized shading values. Lower the opacity cutoff
    // so both texture colours survive.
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

    // Track which formats appear so a missing case fails the test.
    let mut seen = std::collections::HashSet::new();
    let mut colors = std::collections::HashSet::new();
    for (device, queue, gpu) in open_devices(&wgpu::Limits::default()) {
        let mut fields = vec![];
        for fit in [Fit::Scalar, Fit::Directional] {
            for (source, edges) in &models {
                let scene = gpu.upload(&source.prepare().unwrap()).unwrap();
                let s = Settings { fit, ..settings() };
                fields.push(gpu.start(&scene, edges, s).unwrap().finish().unwrap());
            }
            for thin in [false, true] {
                fields.push(GpuVoxels::upload(&gpu, &oversized(fit, thin)).unwrap());
            }
        }
        for field in fields {
            let fit = field.fit;
            let voxels = field.read(&gpu, [0; 16]).unwrap();
            let profile = Profile::new(&voxels);
            for encoding in [Encoding::Original, Encoding::Compact] {
                let stored = field.encode(&gpu, encoding).unwrap();
                assert_eq!(stored.len(), voxels.levels().len());
                let mut encoder = device.create_command_encoder(&Default::default());
                let mut copies: Vec<_> = stored
                    .iter()
                    .map(|(buffer, _)| Readback::record(&device, &mut encoder, buffer))
                    .collect();
                queue.submit([encoder.finish()]).unwrap();
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                for (k, (level, copy)) in voxels.levels().iter().zip(&mut copies).enumerate() {
                    let plan = profile.plan(level, encoding);
                    let words = copy.take::<u32>().unwrap().unwrap();
                    assert!(
                        words[..] == plan.encode(level)[..],
                        "{fit:?} level {k} as {encoding:?}: {plan:?} and {:?}",
                        stored[k].1
                    );
                    assert_eq!(stored[k].1.byte_len(), 4 * words.len());
                    assert_eq!(field.profile.occupied_bounds(k), profile.occupied_bounds(k));
                    if encoding == Encoding::Compact && level.occupied() > 0 {
                        seen.insert((fit as u32, plan.half_rate(), plan.normals8()));
                        colors.insert((fit as u32, plan.variable_color()));
                    }
                }
            }
        }
    }
    // Four formats for one density per voxel, and two for three densities, which are always in
    // half precision already.
    assert_eq!(seen.len(), 6, "{seen:?}");
    assert_eq!(colors.len(), 4, "{colors:?}");
}

/// Cancelling one bake mid-flight must leave other bakes of the same model usable.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_bakes_can_be_cancelled() {
    let source = cards(true, false).prepare().unwrap();
    let edges = [0.05, 0.1];
    let expected = source.bake(&edges, settings()).unwrap();
    for (device, _, gpu) in open_devices(&wgpu::Limits::default()) {
        // Try every cancellation point on a fresh scene to include preparation.
        let whole = (0..100).find(|&steps| {
            let scene = gpu.upload(&source).unwrap();
            let start = || gpu.start(&scene, &edges, settings()).unwrap();
            let (mut job, other) = (start(), start());
            let mut done = false;
            for _ in 0..steps {
                // Wait before advancing so each call can make progress.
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
        // Both levels need separate marking and tracing steps in addition to shared work.
        assert!(whole.unwrap() > 9, "{whole:?} steps");
    }
}

/// Two bakes share the work of preparing a 720,000-triangle model across submissions.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_bakes_can_share_an_unprepared_model() {
    // Four meshes allow separate ray tracing builds on backends that support them.
    let source = waves(600, 4).prepare().unwrap();
    let edges = [[0.04, 0.08], [0.06, 0.12]];
    let expected = edges.map(|edges| source.bake(&edges, settings()).unwrap());
    for (device, _, gpu) in open_devices(&wgpu::Limits::default()) {
        let scene = gpu.upload(&source).unwrap();
        let mut jobs = edges.map(|edges| gpu.start(&scene, &edges, settings()).unwrap());
        let mut fields = [None, None];
        for _ in 0..1000 {
            // Alternate jobs so both contribute to preparation.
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

/// A callback must be able to advance a second bake while the first submits shared work.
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

        // Empty the queue first so the callback runs during the next submission.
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

        // Finish on another thread so the timeout can detect a deadlock.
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

/// Checks that batches cover the whole grid when one shader dispatch cannot.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_bakes_grids_with_many_blocks() {
    // Spread triangles across the grid to catch skipped batches.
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
    // The fine level needs more than one dispatch.
    assert!(expected.levels()[0].grid().cells() / 64 > 65_535);
    for gpu in open_gpu() {
        let field = gpu.bake(&source, &edges, settings()).unwrap();
        for (a, b) in expected.levels().iter().zip(field.levels()) {
            assert!(a.occupied() > 1000);
            assert!(a.occupied().abs_diff(b.occupied()) < 5);
            assert!(most_different(a, b) < 0.05);
        }
    }
}

/// Oversized models and grids must return errors when they exceed device limits.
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
        // The grid meets the cell limit but its block directory exceeds 1 MiB.
        let error = gpu
            .bake(&small, &[0.004], settings())
            .unwrap_err()
            .to_string();
        assert!(error.contains("for its voxels"), "{error}");
    }

    // With 2 MiB the directory fits, but the occupied cells still need more space.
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
                color: None,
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

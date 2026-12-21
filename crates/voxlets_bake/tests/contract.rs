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

#[test]
fn round_trip_and_reject_corrupt_assets() {
    let p = cards(true, true).prepare().unwrap();
    let baked = p.bake(&[0.125, 0.5], settings()).unwrap();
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
        p.bake(&[0.125, 0.5], Settings::default())
            .unwrap()
            .source_hash()
    );
}

#[cfg(feature = "gpu")]
#[test]
#[ignore = "uses a native wgpu adapter"]
fn gpu_matches_cpu() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    eprintln!("adapter {:?}", adapter.get_info().name);
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let gpu = GpuBaker::new(&d, &q).unwrap();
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
                            "cell {c}, axis {axis}"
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

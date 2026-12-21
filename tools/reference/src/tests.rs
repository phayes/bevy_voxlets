use glam::DVec3;
use std::f64::consts::LN_2;

use super::{
    analytic::{self, CAMERA, Case, SLAB},
    film::{Grid, Layer, Sample, render},
    ray::{Bounds, Projection, Ray},
    scene::{Mesh, Scene},
};

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() < 1e-12,
        "got {value}, expected {expected}"
    );
}

fn one_pixel(case: Case, samples_per_axis: u32) -> super::film::Pixel {
    render(
        Grid {
            width: 1,
            height: 1,
            samples_per_axis,
        },
        CAMERA,
        case.trace(),
    )
    .pixels[0]
}

#[test]
fn empty_and_uniform_slab() {
    for (case, sky) in [(Case::Empty, 1.0), (Case::Slab, 0.5)] {
        let p = one_pixel(case, 7);
        close(p.coverage.sky, sky);
        close(p.coverage.foliage, 1.0 - sky);
        assert!(p.mean_hit_depth.is_none());
    }
}

#[test]
fn half_layers_have_equal_individual_area_but_distinct_gaps() {
    for (case, rear, sky, mean_depth) in [
        (Case::Aligned, 0.0, 0.50, 1.0),
        (Case::Independent, 0.25, 0.25, 4.0 / 3.0),
        (Case::Complementary, 0.50, 0.0, 1.5),
    ] {
        // Measure each layer alone as well. A missing back leaf would pass
        // a visibility-only test of the aligned case.
        for mesh in case.scene().meshes {
            let scene = Scene::untransformed(vec![mesh]);
            let frame = render(
                Grid {
                    width: 1,
                    height: 1,
                    samples_per_axis: 8,
                },
                CAMERA,
                |r| scene.sample(r),
            );
            close(frame.mean().sky, 0.5);
        }
        for n in [4, 16, 64] {
            let p = one_pixel(case, n);
            assert_eq!(p.coverage.channels(), [sky, 0.5, rear, 0.]);
            close(p.mean_hit_depth.unwrap(), mean_depth);
        }
    }
}

#[test]
fn spatial_order_and_subpixel_averages() {
    // The middle pixel straddles the near edge. The right pixel has
    // just one quarter of its width covered by the rear rectangle.
    let frame = render(
        Grid {
            width: 3,
            height: 2,
            samples_per_axis: 4,
        },
        CAMERA,
        Case::Independent.trace(),
    );
    for row in frame.pixels.chunks(3) {
        assert_eq!(row[0].coverage.channels(), [0., 1., 0., 0.]);
        assert_eq!(row[1].coverage.channels(), [0., 0.5, 0.5, 0.]);
        assert_eq!(row[2].coverage.channels(), [0.75, 0., 0.25, 0.]);
        close(row[1].mean_hit_depth.unwrap(), 1.5);
    }
}

#[test]
fn projected_leaf_area_depth_and_misses() {
    // 0.60 by 0.73 in projection. Centroid depth = 1 + (0.5 + 0.25) / 2.
    let p = one_pixel(Case::Slanted, 256);
    assert!((p.coverage.sky - 0.562).abs() < 0.001);
    assert!((p.mean_hit_depth.unwrap() - 1.375).abs() < 0.001);
    let trace = Case::Slanted.trace();
    // One quarter across the leaf, halfway up. Camera V increases downward.
    let Sample::Surface { depth, .. } = trace(CAMERA.ray(0.335, 0.51)) else {
        panic!("lost the leaf")
    };
    close(depth, 1.25);
    assert!(matches!(trace(CAMERA.ray(0.10, 0.2)), Sample::Sky));
    assert!(matches!(
        trace(CAMERA.ray(0.10, 0.85)),
        Sample::Surface { .. }
    ));
}

#[test]
fn a_rejected_intersection_does_not_hide_the_next_leaf() {
    let mut scene = Case::Aligned.scene();
    scene.instances.reverse();
    let ray = CAMERA.ray(0.125, 0.5);
    let hit = scene
        .first_hit(ray, |mesh, h| {
            let [a, b, c] = mesh.triangle(h.face);
            let w = h.intersection.barycentric;
            let p = w.x * a + w.y * b + w.z * c;
            mesh.layer == Layer::Rear || p.x > 0.2
        })
        .unwrap();
    close(hit.intersection.distance, 2.);
    assert!(scene.first_hit(ray, |_, _| false).is_none());
}

#[test]
fn oblique_slab_distance_clipping_and_subdivision() {
    // The centre ray travels 1.25 m inside the slab and leaves through its back.
    let ray = Ray {
        origin: DVec3::new(0.125, 0.5, -1.),
        direction: DVec3::new(0.6, 0., -0.8),
        far: 4.,
    };
    close(analytic::transmission(SLAB, ray, LN_2), 0.42044820762685725);
    close(
        analytic::transmission(SLAB, Ray { far: 0.5, ..ray }, LN_2),
        0.5_f64.sqrt(),
    );
    close(analytic::transmission(SLAB, ray, 0.), 1.);
    let mut product = 1.;
    for i in 0..7 {
        let mut b = SLAB;
        b.max.z = -1. - f64::from(i) / 7.;
        b.min.z = -1. - f64::from(i + 1) / 7.;
        product *= analytic::transmission(b, ray, LN_2);
    }
    close(product, 0.42044820762685725);
}

#[test]
fn parallel_face_inside_tangent_and_outside() {
    let ray = CAMERA.ray(0., 0.);
    assert_eq!(SLAB.interval(ray), Some((1., 2.)));
    let inside = Ray {
        origin: DVec3::new(0.5, 0.5, -1.5),
        ..ray
    };
    assert_eq!(SLAB.interval(inside), Some((0., 0.5)));
    assert!(SLAB.interval(CAMERA.ray(-1e-12, 0.)).is_none());
    assert!(SLAB.interval(Ray { far: 0.9, ..ray }).is_none());
    let point = Bounds {
        min: DVec3::ZERO,
        max: DVec3::ZERO,
    };
    assert_eq!(point.interval(CAMERA.ray(0., 1.)), Some((0., 0.)));
}

#[test]
fn grazing_backface_diagonal_and_degenerate() {
    let scene = Scene::untransformed(vec![Mesh::quad(
        Layer::Foliage,
        DVec3::ZERO,
        DVec3::X,
        DVec3::Y,
    )]);
    let ray = Ray {
        origin: DVec3::new(-0.5, 0.5, -1e-10),
        direction: DVec3::new(1., 0., 1e-10),
        far: 2.,
    };
    close(
        scene
            .first_hit(ray, |_, _| true)
            .unwrap()
            .intersection
            .distance,
        1.,
    );
    assert!(
        scene
            .first_hit(Ray { far: 0.999, ..ray }, |_, _| true)
            .is_none()
    );
    assert!(
        Projection::new(ray.direction)
            .intersect(ray, [DVec3::ZERO; 3])
            .is_none()
    );
    for i in 0..=64 {
        let t = f64::from(i) / 64.;
        let r = Ray {
            origin: DVec3::new(t, t, 1.),
            direction: DVec3::NEG_Z,
            far: 2.,
        };
        close(
            scene
                .first_hit(r, |_, _| true)
                .unwrap()
                .intersection
                .distance,
            1.,
        );
    }
}

#[test]
fn exact_projected_area_matches_global_answers_on_odd_and_even_grids() {
    for case in analytic::CASES {
        for n in [1, 3, 16, 63] {
            let mut sum = 0.;
            for y in 0..n {
                for x in 0..n {
                    let sky = analytic::exact_sky(case, x, y, n);
                    assert!((0.0..=1.0).contains(&sky));
                    sum += sky;
                }
            }
            close(sum / f64::from(n * n), case.expected().sky);
        }
    }
}

#[test]
fn sample_grid_resolves_the_correct_edge_pixels() {
    // Check local coverage. A mirrored leaf would have the correct total area.
    let n = 16;
    let grid = Grid {
        width: n,
        height: n,
        samples_per_axis: 32,
    };
    for case in analytic::CASES {
        let frame = render(grid, CAMERA, case.trace());
        for (i, p) in frame.pixels.iter().enumerate() {
            let exact = analytic::exact_sky(case, i as u32 % n, i as u32 / n, n);
            let error = (p.coverage.sky - exact).abs();
            if case == Case::Slanted {
                assert!(error < 1. / 32., "pixel {i}, error {error}");
            } else {
                close(error, 0.);
            }
        }
    }
}

#[test]
fn moving_branch_rotates_through_edge_on_and_preserves_both_sides() {
    let grid = Grid {
        width: 64,
        height: 64,
        samples_per_axis: 8,
    };
    for (degrees, foliage, wood) in [
        (0_f64, 0.18, 0.016),
        (60., 0.09, 0.008),
        (90., 0., 0.),
        (120., 0.09, 0.008),
    ] {
        let scene = super::branch::pose(degrees.to_radians());
        let c = render(grid, CAMERA, |r| scene.sample(r)).mean();
        // Pixel-centre sampling rounds each horizontal or vertical interval
        // by at most one sample. Bound the summed area of six leaf blades.
        assert!((c.foliage - foliage).abs() < 6. * (0.30 + 0.10) / 512.);
        assert!((c.wood - wood).abs() < (0.8 + 0.02) / 512.);
        if degrees == 90. {
            close(c.sky, 1.);
        }
    }
}

#[test]
fn centred_rays_use_world_distance_through_nested_bounds_and_shear() {
    use super::scene::Instance;
    use glam::{DAffine3, DMat3};
    // More than one BVH leaf at both levels. The mesh lies at local Z=1.
    // Reflected X, sheared Y and a non-unit Z scale exercise local ray length.
    let mut mesh = Mesh {
        layer: Layer::Foliage,
        vertices: vec![],
        faces: vec![],
    };
    for x in 0..10 {
        let j = mesh.vertices.len() as u32;
        let p = DVec3::new(x as f64, 0., 1.);
        mesh.vertices.extend([p, p + DVec3::X, p + DVec3::Y]);
        mesh.faces.push([j, j + 1, j + 2]);
    }
    let matrix3 = DMat3::from_cols(-DVec3::X, DVec3::new(0.5, 1., 0.), DVec3::Z * 2.);
    let instances = (0..10)
        .rev()
        .map(|k| Instance {
            mesh: 0,
            local_to_world: DAffine3 {
                matrix3,
                translation: DVec3::new(2.5, 0., -3. - k as f64),
            },
        })
        .collect();
    let scene = Scene::new(vec![mesh], instances);
    let ray = CAMERA.ray(0.25, 0.75);
    let front = scene.first_hit(ray, |_, _| true).unwrap();
    assert_eq!((front.instance, front.face), (9, 2));
    close(front.intersection.distance, 1.);
    let back = scene.first_hit(ray, |_, h| h.instance != 9).unwrap();
    close(back.intersection.distance, 2.);
    assert!(
        scene
            .first_hit(Ray { far: 0.75, ..ray }, |_, _| true)
            .is_none()
    );
}

#[test]
fn looking_down_preserves_camera_handedness() {
    let cam = super::tree::camera(DVec3::ZERO, 2., 1.5, 0., 90.);
    let r = cam.ray(0., 0.);
    close(r.origin.x, -1.5);
    close(r.origin.y, 50.);
    close(r.origin.z, -1.);
    close(r.direction.y, -1.);
    close(cam.right_span.cross(cam.up_span).dot(cam.direction), -6.);
}

#[test]
#[ignore = "requires the two local RAMI GLBs, run in release mode"]
fn rami_patch_visibility_matches_independent_rasterization() {
    use super::tree;
    use sha2::{Digest, Sha256};
    // A separate projected-triangle rasterizer produced these masks.
    // Hash the *decoded visibility*, independent of GLB and PNG encoding.
    for (name, x, y, sky_count, digest) in [
        (
            "PISY5",
            0.17,
            13.9,
            2_811_749,
            "a2f2994ab30045a0d1533c65a1b5e673c5c46defe05e06a3885504b25c555d6e",
        ),
        (
            "TICO5",
            0.34,
            15.1,
            1_866_277,
            "a8d85b55b965b6271b85a6a76321b2e0387704cfd3903409d815dace71fffd3c",
        ),
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/local/rami")
            .join(format!("{name}.glb"));
        let scene = tree::load(
            &std::fs::read(path).expect("see docs/test-assets.md"),
            false,
        )
        .unwrap();
        let camera = tree::camera(DVec3::new(x, y, 0.), 1., 1.5, 0., 0.);
        let frame = render(
            Grid {
                width: 3000,
                height: 2000,
                samples_per_axis: 1,
            },
            camera,
            |r| scene.sample(r),
        );
        let mask: Vec<u8> = frame.pixels.iter().map(|p| p.coverage.sky as u8).collect();
        assert_eq!(
            mask.iter().filter(|&&v| v == 1).count(),
            sky_count,
            "{name}"
        );
        assert_eq!(format!("{:x}", Sha256::digest(&mask)), digest, "{name}");
    }
}

#[test]
fn cutout_rejection_keeps_the_rear_surface_from_both_sides() {
    for side in [-1.0, 1.0] {
        let quad = |z| Mesh::quad(Layer::Foliage, DVec3::new(0., 0., z), DVec3::X, DVec3::Y);
        let scene = Scene::untransformed(vec![quad(0.), quad(-0.5 * side)])
            .with_coverage(|h| h.instance != 0 || h.intersection.barycentric.x < 0.1);
        let ray = Ray {
            origin: DVec3::new(0.25, 0.15, side),
            direction: -side * DVec3::Z,
            far: 2.,
        };
        assert_eq!(scene.first_hit(ray, |_, _| true).unwrap().instance, 1);
        let mut hits = vec![];
        scene.hits(ray, &mut hits);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].instance, 1);
    }
}

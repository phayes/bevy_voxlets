use super::{bake::Spec, grid::Lattice};
use crate::{
    analytic::{self, Case},
    film::Layer,
    ray::Ray,
    scene::{Mesh, Scene},
};
use glam::{DVec3, UVec3};

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-10, "{x} vs {y}");
}
fn unit(n: u32) -> Lattice {
    Lattice {
        min: DVec3::ZERO,
        dims: UVec3::splat(n),
        edge: 1. / f64::from(n),
    }
}

#[test]
fn traversal_preserves_oblique_length_and_depth_clip() {
    let ray = Ray {
        origin: DVec3::new(0., 0.1, 0.3),
        direction: DVec3::new(0.8, 0.6, 0.),
        far: 1.1,
    };
    for n in [1, 3, 4, 17] {
        let mut distance = 0.;
        let mut transmission = 1.;
        unit(n).walk(ray, |_, a, b| {
            close(a, distance);
            assert!(b > a);
            transmission *= (-0.7 * (b - a)).exp();
            distance += b - a;
            true
        });
        close(distance, 1.1);
        close(transmission, 0.46301306831122807);
    }
}

#[test]
fn corner_face_and_reverse_traversal() {
    let grid = unit(4);
    let path = |origin, direction| {
        let mut cells = vec![];
        grid.walk(
            Ray {
                origin,
                direction,
                far: 4.,
            },
            |id, a, b| {
                assert!(b > a);
                assert_eq!(grid.index(grid.coords(id)), id);
                cells.push(id);
                true
            },
        );
        cells
    };
    let diagonal = DVec3::ONE.normalize();
    assert_eq!(path(DVec3::ZERO, diagonal), vec![0, 21, 42, 63]);
    assert_eq!(path(DVec3::ONE, -diagonal), vec![63, 42, 21, 0]);
    assert_eq!(path(DVec3::splat(0.5), -DVec3::X), vec![41, 40]);
    assert!(path(DVec3::new(1., 0., 0.), DVec3::Y).is_empty());
    assert_eq!(path(DVec3::new(0., 0.25, 0.), DVec3::X), vec![4, 5, 6, 7]);
}

fn layers() -> Spec {
    Spec {
        grid: Lattice {
            min: DVec3::new(0., 0., -2.5),
            dims: UVec3::new(1, 1, 2),
            edge: 1.,
        },
        samples: 8,
        seed: 8,
    }
}

#[test]
fn shared_lines_recover_the_three_different_sky_fractions() {
    let spec = layers();
    for (case, answer) in [
        (Case::Aligned, 0.5),
        (Case::Independent, 0.25),
        (Case::Complementary, 0.),
    ] {
        let mut log = vec![];
        let (obs, axes) = spec.collect(&case.scene(), &mut log).unwrap();
        assert_eq!(obs.cells[0].count, UVec3::new(0, 0, 32));
        assert_eq!(obs.cells[1].count, obs.cells[0].count);
        assert_eq!(obs.cells[0].rear, 32);
        let mut rays = [false; 64];
        for record in log.as_chunks::<32>().0 {
            let f = |i: usize| u32::from_le_bytes(record[i * 4..i * 4 + 4].try_into().unwrap());
            let ray = spec.probe(2, f(1));
            assert_eq!(f(2), 2);
            assert_eq!(f(3), 1 - f(0));
            assert_eq!(f32::from_bits(f(4)), 0.5);
            assert_eq!(f32::from_bits(f(7)), 1.);
            if f(3) == 0 {
                assert!(ray.origin.x < 0.5);
            }
            rays[f(1) as usize] = true;
        }
        close(rays.iter().filter(|v| !**v).count() as f64 / 64., answer);
        close(axes[2]["paired_sky"].as_f64().unwrap(), answer);
        close(axes[2]["independent_sky"].as_f64().unwrap(), 0.25);
    }
}

#[test]
fn retain_only_first_intersection_in_each_cell() {
    let spec = layers();
    let scene = Scene::untransformed(vec![
        Mesh::quad(Layer::Rear, DVec3::new(0., 0., -1.25), DVec3::X, DVec3::Y),
        Mesh::quad(
            Layer::Foliage,
            DVec3::new(0., 0., -0.75),
            DVec3::X,
            DVec3::Y,
        ),
    ]);
    let (obs, _) = spec.collect(&scene, std::io::sink()).unwrap();
    assert_eq!(obs.cells[1].rear, 0);
    assert_eq!(obs.cells[1].count.z, 64);
    assert_eq!(obs.cells[0].count, UVec3::ZERO);
}

#[test]
fn empty_grid_and_uniform_slab_share_the_camera_traversal() {
    let spec = layers();
    let (obs, _) = spec.collect(&Case::Empty.scene(), std::io::sink()).unwrap();
    assert!(obs.cells.iter().all(|c| c.count == UVec3::ZERO));
    let mut grid = unit(8);
    grid.min = analytic::SLAB.min;
    let mut t = 1.;
    grid.walk(analytic::CAMERA.ray(0.5, 0.5), |_, a, b| {
        t *= (-std::f64::consts::LN_2 * (b - a)).exp();
        true
    });
    close(t, 0.5);
}

use super::field::{Field, Storage};

#[test]
fn fitted_axial_layers_drop_correlations_exactly_as_predicted() {
    for case in [Case::Aligned, Case::Independent, Case::Complementary] {
        let (obs, _) = layers().collect(&case.scene(), std::io::sink()).unwrap();
        let field = Field::<[f32; 3]>::new(&obs);
        let mut bins = vec![];
        let ray = analytic::CAMERA.ray(0.5, 0.5);
        let (pixel, steps) = field.integrate(ray, |b| bins.push(b));
        assert_eq!(steps, 2);
        assert_eq!(bins.len(), 2);
        assert!((pixel.coverage.sky - 0.25).abs() < 1e-8);
        assert!((pixel.coverage.foliage - 0.5).abs() < 1e-8);
        assert!((pixel.coverage.rear - 0.25).abs() < 1e-8);
        close(bins[0].probability, pixel.coverage.foliage);
        close(bins[1].probability, pixel.coverage.rear);
        let (scalar, _) = Field::<f32>::new(&obs).integrate(ray, |_| {});
        assert!((scalar.coverage.sky - 25. / 36.).abs() < 1e-7);
    }
}

#[test]
fn integrated_slab_depth_and_transmission_survive_clipping_and_subdivision() {
    let ray = Ray {
        origin: DVec3::new(-0.1, 0.12, 0.55),
        direction: DVec3::X,
        far: 0.85,
    };
    for n in [1, 2, 7, 31] {
        let grid = unit(n);
        for rate in [0., 1e-7_f32, 0.5, 1000.] {
            let f = Field {
                grid,
                data: Storage::Dense(vec![(rate, 0.25); grid.cell_count()]),
            };
            let (p, _) = f.integrate(ray, |_| {});
            let tau = 0.75 * f64::from(rate);
            close(p.coverage.sky, (-tau).exp());
            close(p.coverage.rear, 0.25 * (1. - p.coverage.sky));
            if rate == 0. {
                assert_eq!(p.mean_hit_depth, None);
            } else {
                let m = if tau < 1e-6 {
                    0.5 - tau / 12.
                } else {
                    1. / tau - 1. / tau.exp_m1()
                };
                close(p.mean_hit_depth.unwrap(), 0.1 + 0.75 * m);
            }
        }
    }
}

#[test]
fn weighted_depth_counts_only_hit_mass() {
    use crate::film::{Accumulator, Coverage, Pixel, Sample};
    let mut sum = Accumulator::default();
    for (sky, d) in [(0.25, 1.), (0.75, 3.), (1., 0.)] {
        sum.add(Sample::Weighted(Pixel {
            coverage: Coverage {
                sky,
                foliage: 1. - sky,
                ..Default::default()
            },
            mean_hit_depth: (sky < 1.).then_some(d),
        }));
    }
    let p = sum.finish(3);
    close(p.coverage.sky, 2. / 3.);
    close(p.mean_hit_depth.unwrap(), 1.5);
}

use super::stochastic::{anchored, varying};
use crate::film::{Accumulator, Sample};
#[test]
fn one_optical_budget_recovers_both_layers_and_depth() {
    let (obs, _) = layers()
        .collect(&Case::Aligned.scene(), std::io::sink())
        .unwrap();
    let f = Field::<[f32; 3]>::new(&obs);
    let ray = analytic::CAMERA.ray(0.5, 0.5);
    let (expected, _) = f.integrate(ray, |_| {});
    let mut sum = Accumulator::default();
    for i in 0..131072 {
        let (s, n) = f.sample(ray, varying(17, 0, i));
        if let Sample::Surface { depth, layer } = s {
            assert!((0.5..2.5).contains(&depth));
            assert_eq!(n == 1, layer == Layer::Foliage);
            assert_eq!(depth >= 1.5, layer == Layer::Rear);
        }
        sum.add(s);
    }
    let actual = sum.finish(131072);
    for (a, b) in actual
        .coverage
        .channels()
        .into_iter()
        .zip(expected.coverage.channels())
    {
        assert!((a - b).abs() < 0.005);
    }
    assert!((actual.mean_hit_depth.unwrap() - expected.mean_hit_depth.unwrap()).abs() < 0.005);
}

#[test]
fn fixed_line_and_budget_survive_translation_clipping_and_subdivision() {
    let ray = Ray {
        origin: DVec3::new(0.25, 0.64, 2.),
        direction: -DVec3::Z,
        far: 5.,
    };
    let offset = Ray {
        origin: ray.origin + 13. * ray.direction,
        ..ray
    };
    assert_eq!(anchored(unit(1), ray, 33), anchored(unit(1), offset, 33));
    assert_ne!(
        anchored(unit(1), ray, 33),
        anchored(
            unit(1),
            Ray {
                origin: ray.origin + DVec3::X * 0.01,
                ..ray
            },
            33
        )
    );
    let f = |n| Field {
        grid: unit(n),
        data: Storage::Dense(vec![(1.5_f32, 0.3); unit(n).cell_count()]),
    };
    let (single, many) = (f(1), f(11));
    for key in 0..1024 {
        let a = single.sample(ray, key).0;
        let b = many.sample(ray, key).0;
        let clipped = many.sample(Ray { far: 1.4, ..ray }, key).0;
        match (a, b) {
            (Sample::Sky, Sample::Sky) => assert!(matches!(clipped, Sample::Sky)),
            (Sample::Surface { layer, depth }, Sample::Surface { layer: l, depth: d }) => {
                assert_eq!(l, layer);
                close(d, depth);
                assert_eq!(depth >= 1.4, matches!(clipped, Sample::Sky));
            }
            _ => panic!("inconsistent subdivision"),
        }
    }
}

use super::{
    bake::{Cell, Observations},
    mask::Mask,
};
#[test]
fn compact_rank_across_word_and_block_boundaries() {
    let grid = unit(8);
    let spec = Spec {
        grid,
        samples: 2,
        seed: 1,
    };
    let mut obs = Observations {
        spec,
        cells: vec![Cell::default(); grid.cell_count()],
    };
    for (p, rear) in [
        ([0, 0, 0], 0),
        ([3, 3, 1], 6),
        ([0, 0, 2], 0),
        ([3, 3, 3], 6),
        ([4, 0, 0], 0),
        ([7, 7, 7], 6),
    ] {
        obs.cells[grid.index(p.into())] = Cell {
            count: UVec3::splat(2),
            rear,
        };
    }
    let m = Mask::new(&obs, None).unwrap();
    assert_eq!(m.bytes(), 12 * 8 + 6 * 4);
    for (i, c) in obs.cells.iter().enumerate() {
        let expected = if c.count.x == 0 {
            None
        } else if c.rear == 0 {
            Some(Layer::Foliage)
        } else {
            Some(Layer::Rear)
        };
        assert_eq!(m.material(grid.coords(i)), expected);
    }
    let ray = Ray {
        origin: DVec3::new(0.01, 0.01, 2.),
        direction: -DVec3::Z,
        far: 4.,
    };
    assert!(matches!(
        m.trace(ray),
        (
            Sample::Surface {
                layer: Layer::Foliage,
                depth: 1.625
            },
            6
        )
    ));
    assert!(matches!(m.trace(Ray { far: 1.625, ..ray }).0, Sample::Sky));
}

#[test]
fn frozen_threshold_uses_one_draw_per_cell_and_no_runtime_noise() {
    let grid = unit(16);
    let spec = Spec {
        grid,
        samples: 2,
        seed: 1,
    };
    let obs = Observations {
        spec,
        cells: vec![
            Cell {
                count: UVec3::ONE,
                rear: 0
            };
            grid.cell_count()
        ],
    };
    let a = Mask::new(&obs, Some(27)).unwrap();
    let b = Mask::new(&obs, Some(27)).unwrap();
    let c = Mask::new(&obs, Some(28)).unwrap();
    assert_eq!(Mask::new(&obs, None).unwrap().occupied(), 0);
    assert!((900..1150).contains(&a.occupied()));
    let material = |m: &Mask| {
        (0..grid.cell_count())
            .map(|i| m.material(grid.coords(i)))
            .collect::<Vec<_>>()
    };
    assert_eq!(material(&a), material(&b));
    assert_ne!(material(&a), material(&c));
}

#[test]
fn pack_preserves_fitted_coefficients_and_empty_voxels() {
    let grid = unit(8);
    let spec = Spec {
        grid,
        samples: 2,
        seed: 42,
    };
    let mut obs = Observations {
        spec,
        cells: vec![Cell::default(); grid.cell_count()],
    };
    for (i, c) in obs.cells.iter_mut().enumerate().step_by(7) {
        c.count = UVec3::new((i % 5) as u32, 1, 4);
        c.rear = (i % 6) as u32;
    }
    let dense = Field::<f32>::new(&obs);
    let packed = Field::<f32>::sparse(&obs).unwrap();
    assert_eq!(packed.bytes(), 12 * 8 + 8 * 512_usize.div_ceil(7));
    for i in 0..grid.cell_count() {
        assert_eq!(dense.cell(i), packed.cell(i));
    }
}

#[test]
fn shader_headers_address_both_halves_and_next_payload() {
    let grid = unit(8);
    let packed = super::mask::Packed::build(grid, |i| {
        let p = grid.coords(i);
        (p == UVec3::ZERO || p == UVec3::splat(3) || p == UVec3::new(4, 0, 0)).then_some(i as u32)
    })
    .unwrap();
    let words = packed.words(|v| [v]);
    assert_eq!(&words[..6], &[1, 1 << 31, 0, 1, 0, 2]);
    assert_eq!(&words[24..], &[0, 219, 4]);
}

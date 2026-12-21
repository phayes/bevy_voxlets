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

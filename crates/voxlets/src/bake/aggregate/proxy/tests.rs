use super::*;
use crate::bake::aggregate::{Child, pack};
use crate::{Fit, Grid, Level};
use glam::Mat4;
use std::f32::consts::LN_2;

const P: Projection = Projection {
    origin: Vec3::ZERO,
    axes: Mat3::IDENTITY,
    edge: 1.,
    depth: 4.,
};
const TILE: Tile = Tile {
    first: IVec2::ZERO,
    size: UVec2::splat(4),
};
const NET: Nets = Nets {
    stride: 1,
    strata: 1,
    threshold: 0.01,
    chart_side: 2,
    oblique: false,
};
const OVERHEAD: Views<'static> = Views {
    eyes: &[Vec3::Z],
    pixels: 8,
    shift: Vec2::ZERO,
};
fn field(dims: UVec3, select: impl Fn(UVec3) -> Option<(u32, f32)>) -> Level {
    let g = Grid {
        lower: Vec3::ZERO,
        edge: 1.,
        dims,
    };
    Level::pack(
        g,
        Fit::Scalar,
        (0..g.cells()).filter_map(|i| {
            let (rgb, k) = select(g.coords(i))?;
            Some((
                i,
                [
                    rgb,
                    pack(0.1, 0.),
                    pack(0., 0.1),
                    pack(0., 1.),
                    k.to_bits(),
                    0,
                ],
            ))
        }),
    )
    .unwrap()
}
fn child(level: &Level) -> Child<'_> {
    Child {
        level,
        transform: Mat4::IDENTITY,
    }
}
fn sheets() -> Level {
    field(UVec3::splat(4), |p| match p.z {
        0 => Some((0xff, LN_2)),
        3 => Some((0xff0000, LN_2)),
        _ => None,
    })
}

#[test]
fn chart_normal_shape_and_projection_validation() -> Result<()> {
    for n in [Vec3::X, Vec3::Z, Vec3::new(-0.8, 0.4, -0.1).normalize()] {
        let m = Mat3::from_cols(n * n.x, n * n.y, n * n.z);
        let (axis, spread) = decode_axis(encode_axis(m));
        assert!(n.dot(axis).abs() > 0.998);
        assert_eq!(spread, 0.);
    }
    let l = sheets();
    let scene = Scene::new(&[child(&l)])?;
    for bad in [
        Projection { edge: 0., ..P },
        Projection {
            depth: f32::NAN,
            ..P
        },
        Projection {
            axes: Mat3::ZERO,
            ..P
        },
    ] {
        assert!(scene.bake_nets(bad, TILE, NET).is_err());
    }
    for strata in [0, 33] {
        assert!(scene.bake_nets(P, TILE, Nets { strata, ..NET }).is_err());
    }
    Ok(())
}

#[test]
fn each_sheet_owns_only_its_interval_and_preserves_the_gap() -> Result<()> {
    let l = sheets();
    let scene = Scene::new(&[child(&l)])?;
    let b = scene.bake_nets(P, TILE, NET)?;
    assert_eq!(b.geometry.faces.len(), 192);
    assert_eq!(b.texels().len(), 192 * 3);
    let overhead = scene.proxy_reference(P, TILE, OVERHEAD)?;
    let error = overhead.measure(&b)?;
    // Two half-covered layers yield 75% including shared diagonals.
    assert!(error.coverage < 0.003 && error.color < 0.003, "{error:?}");
    assert!(error.depth_cdf > 0.01);
    let side = scene.proxy_reference(
        P,
        TILE,
        Views {
            eyes: &[Vec3::X, -Vec3::X],
            ..OVERHEAD
        },
    )?;
    let side_error = side.measure(&b)?;
    assert_eq!(side_error.silhouette, 0.);
    assert!(side_error.coverage < 0.003, "{side_error:?}");
    Ok(())
}

#[test]
fn projection_distinguishes_equal_opacities_at_different_depths() -> Result<()> {
    let l = field(UVec3::splat(4), |p| (p.z == 0).then_some((0x12, LN_2)));
    let scene = Scene::new(&[child(&l)])?;
    let elevated = Scene::new(&[Child {
        transform: Mat4::from_translation(2. * Vec3::Z),
        level: &l,
    }])?;
    let r = scene.proxy_reference(P, TILE, OVERHEAD)?;
    let e = r.measure_fields(&elevated);
    assert!(e.coverage < 1e-6 && e.color < 1e-6 && e.depth_cdf > 0.2);
    Ok(())
}

#[test]
fn refits_and_keeps_seams_and_cumulative_error_bound() -> Result<()> {
    let l = sheets();
    let scene = Scene::new(&[child(&l)])?;
    let b = scene.bake_nets(P, TILE, NET)?;
    let train = scene.proxy_reference(
        P,
        TILE,
        Views {
            eyes: &[Vec3::Z, Vec3::X],
            ..OVERHEAD
        },
    )?;
    let config = Optimization {
        target: 152,
        rounds: 5,
        max_extra_loss: 0.003,
    };
    let c = scene.optimize_proxy(&b, &train, config)?;
    let count = c.mesh.geometry.faces.len();
    assert!(count < b.geometry.faces.len() && count >= config.target);
    assert_eq!(c.mesh.data.len(), 3 * count);
    assert_eq!(c.initial, train.measure(&b)?);
    for trial in &c.trials {
        assert_eq!(
            trial.accepted,
            trial.error.loss() <= c.initial.loss() + config.max_extra_loss
        );
    }
    assert!(train.measure(&c.mesh)?.loss() <= c.initial.loss() + config.max_extra_loss);
    for &v in &b.geometry.points {
        if v.x == 0. || v.y == 0. || v.x == 4. || v.y == 4. {
            assert!(c.mesh.geometry.points.contains(&v));
        }
    }
    let check = scene.proxy_reference(
        P,
        TILE,
        Views {
            eyes: &[Vec3::new(1., 1., 2.).normalize()],
            shift: Vec2::new(0.2, -0.1),
            ..OVERHEAD
        },
    )?;
    assert!(check.measure(&c.mesh)?.loss().is_finite());
    let repeat = scene.optimize_proxy(&b, &train, config)?;
    assert_eq!(c.mesh.geometry, repeat.mesh.geometry);
    assert_eq!(c.mesh.data, repeat.mesh.data);
    Ok(())
}

#[test]
fn rotated_nonuniform_children_and_reflected_projection() -> Result<()> {
    let l = sheets();
    let axes = Mat3::from_cols(Vec3::X, Vec3::Z, Vec3::Y);
    let p = Projection {
        axes,
        origin: Vec3::new(7., 8., 9.),
        depth: 8.,
        ..P
    };
    let transform =
        Mat4::from_mat3_translation(axes * Mat3::from_diagonal(Vec3::new(1., 1., 2.)), p.origin);
    let scene = Scene::new(&[Child {
        level: &l,
        transform,
    }])?;
    let b = scene.bake_nets(p, TILE, NET)?;
    let r = scene.proxy_reference(p, TILE, OVERHEAD)?;
    let error = r.measure(&b)?;
    assert!(error.coverage < 0.003 && error.color < 0.003, "{error:?}");
    let multi = scene.bake_nets(
        p,
        TILE,
        Nets {
            oblique: true,
            ..NET
        },
    )?;
    assert_ne!(b.data, multi.data);
    Ok(())
}

#[test]
fn invalid_inputs_and_empty_tile() -> Result<()> {
    let l = sheets();
    let scene = Scene::new(&[child(&l)])?;
    for stride in [0, 3, 5] {
        assert!(scene.bake_nets(P, TILE, Nets { stride, ..NET }).is_err());
    }
    assert!(
        scene
            .bake_nets(
                P,
                TILE,
                Nets {
                    threshold: f32::NAN,
                    ..NET
                }
            )
            .is_err()
    );
    assert!(
        scene
            .bake_nets(
                P,
                TILE,
                Nets {
                    chart_side: 0,
                    ..NET
                }
            )
            .is_err()
    );
    assert!(
        scene
            .proxy_reference(
                P,
                TILE,
                Views {
                    eyes: &[],
                    ..OVERHEAD
                }
            )
            .is_err()
    );
    let far = Tile {
        first: IVec2::splat(-20),
        ..TILE
    };
    let empty = scene.bake_nets(P, far, NET)?;
    assert_eq!(empty.byte_len(), 0);
    let r = scene.proxy_reference(P, far, OVERHEAD)?;
    assert_eq!(r.measure(&empty)?, Error::default());
    Ok(())
}

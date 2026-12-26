//! Reads a moving shadow map from a larger, fixed layer. A texel offset accounts for sideways
//! movement, and a depth conversion accounts for movement along the light direction.
use super::view::Camera;
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, IVec2, Mat4, UVec2, UVec4, Vec3, Vec4, Vec4Swizzles};

/// Margin on each side as a fraction of the map's longer dimension, rounded up to whole texels.
const MARGIN: f64 = 1. / 16.;

/// Extra depth at each end as a fraction of the original depth range, plus the side margin
/// in world units.
const DEPTH_MARGIN: f64 = 1. / 8.;

/// Tolerance in texels for small differences in scale, rotation or tilt across the map.
const SLACK: f64 = 0.05;

/// Maps a shadow map pixel to a stored texel (texture pixel) and converts its depth back.
/// Skip empty texels (stored depth zero). Clamp the converted depth to the range 0 to 1.
///
/// WGSL shaders can bind this as `struct Shift { texels: vec2i, scale: f32, add: f32 }`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Shift {
    /// Add this offset to the current pixel coordinates to find the stored texel.
    pub texels: IVec2,
    /// Multiply the stored depth by this factor.
    pub scale: f32,
    /// Add this value after scaling. A result at or below zero casts no shadow.
    pub add: f32,
}

impl Shift {
    /// Use when the layer and shadow map have identical coordinates and depth ranges.
    pub const NONE: Self = Self {
        texels: IVec2::ZERO,
        scale: 1.,
        add: 0.,
    };
}

/// Position and depth range of camera `a` in camera `b`'s image.
struct Relation {
    /// Top left corner of `a` in fractional texel coordinates of `b`.
    corner: [f64; 2],
    /// Depths of the far and near planes of `a`, in that order, as measured by `b`.
    depths: [f64; 2],
}

/// Returns `None` unless both cameras have parallel rays and the same viewport origin.
/// Their orientations and texel sizes must also match within `SLACK`.
fn relate(a: &Camera, b: &Camera) -> Option<Relation> {
    if !parallel(a) || !parallel(b) || a.viewport.xy() != b.viewport.xy() {
        return None;
    }
    let clip = |own: &Camera| own.clip_from_view.as_dmat4() * own.view_from_world;
    let m = clip(b) * clip(a).inverse();
    let [x, y, z] = [0, 1, 2].map(|i| m.row(i));
    let [from, to] = [a, b].map(|own| own.viewport.zw().as_dvec2());

    // Measure how much scaling and rotation would misalign the two images after a shift.
    let stretched = [x.x * to.x - from.x, y.y * to.y - from.y];
    let turned = [
        to.x * (x.y.abs() + x.z.abs()),
        to.y * (y.x.abs() + y.z.abs()),
    ];
    let stray = stretched.into_iter().chain(turned);
    let stray = stray.fold(0f64, |most, own| most.max(own.abs()));
    // Express the depth change caused by tilt in texel widths for the same tolerance.
    let row = b.clip_from_view.row(2).truncate().length() as f64;
    let texel = 2. / (b.clip_from_view.row(0).truncate().length() as f64 * to.x);
    let sloped = (z.x.abs() + z.y.abs()) / (row * texel);
    if !(stray <= SLACK && sloped <= SLACK && z.z > 0.) {
        return None;
    }
    Some(Relation {
        corner: [0.5 * (x.w - x.x + 1.) * to.x, 0.5 * (1. - y.w - y.y) * to.y],
        depths: [z.w, z.w + z.z],
    })
}

/// Checks whether two shadow views with the same viewport differ at most by a translation.
/// Both must have parallel rays. This check places no limit on the distance moved.
pub fn only_moved(a: &Camera, b: &Camera) -> bool {
    a.shadow && b.shadow && a.viewport == b.viewport && relate(a, b).is_some()
}

fn parallel(camera: &Camera) -> bool {
    let clip = camera.clip_from_view;
    clip.row(3) == Vec4::W && clip.row(0).truncate() != Vec3::ZERO
}

/// Adds room for movement on all sides and along the light direction without changing texel size.
/// Returns `None` unless this is a shadow camera with parallel rays and viewport origin `(0, 0)`.
pub fn widen(camera: &Camera) -> Option<Camera> {
    let size = camera.viewport.zw();
    if !camera.shadow || !parallel(camera) || camera.viewport.xy() != UVec2::ZERO {
        return None;
    }
    let size = size.as_dvec2();
    let margin = (MARGIN * size.max_element()).ceil();
    let wide = size + 2. * margin;

    // Add the side margin to the depth allowance so the map can move just as far along the light.
    let rows = [0, 1, 2].map(|i| camera.clip_from_view.row(i).truncate().length() as f64);
    let sideways = 2. * margin / (rows[0] * size.x);
    let more = DEPTH_MARGIN + sideways * rows[2];
    let depth = (1. + 2. * more).recip();
    let scale = DVec3::new(size.x / wide.x, size.y / wide.y, depth);
    let along = DVec3::new(0., 0., more * depth);
    let change = Mat4::from_translation(along.as_vec3()) * Mat4::from_scale(scale.as_vec3());
    let wide = wide.as_uvec2();
    Some(Camera {
        clip_from_view: change * camera.clip_from_view,
        clip_from_world: change * camera.clip_from_world,
        viewport: UVec4::new(0, 0, wide.x, wide.y),
        ..*camera
    })
}

/// Returns the shift for reading `map` from its [widened](widen) layer and the fraction of the
/// side margin used. The fraction is 0 at the center and 1 when any side reaches the edge.
///
/// Returns `None` if the cameras are incompatible or if the map exceeds the layer's depth range
/// or image bounds after rounding the offset to the nearest texel.
pub fn between(map: &Camera, wide: &Camera) -> Option<(Shift, f32)> {
    let Relation { corner, depths } = relate(map, wide)?;
    let room = (wide.viewport.zw().as_ivec2() - map.viewport.zw().as_ivec2()).as_dvec2();
    let texels = corner.map(f64::round);
    let used = |at: f64, room: f64| (2. * at / room.max(1.) - 1.).abs();
    let used = used(texels[0], room.x).max(used(texels[1], room.y));
    // Require both planes to fit. Depths clipped at the stored near plane can't be recovered.
    let deep = depths[0] >= 0. && depths[1] <= 1.;
    if used > 1. || !deep {
        return None;
    }
    let scale = (depths[1] - depths[0]).recip();
    let shift = Shift {
        texels: IVec2::new(texels[0] as i32, texels[1] as i32),
        scale: scale as f32,
        add: (-depths[0] * scale) as f32,
    };
    Some((shift, used as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{
        DVec4,
        camera::rh::proj::directx::{orthographic, perspective_infinite_reverse},
        dcamera::rh::view::look_at_mat4,
    };

    const SIZE: UVec2 = UVec2::new(1024, 512);
    /// Half the map width in world units.
    const HALF: f32 = 40.;
    /// Full depth range in world units.
    const DEPTH: f32 = 300.;

    /// Moves the map sideways and up in fractional texels and toward the light in world units.
    fn map(texels: [f64; 2], nearer: f64) -> Camera {
        let sun = DVec3::new(0.5, 0.7, 0.35).normalize();
        let across = DVec3::Y.cross(sun).normalize();
        let up = sun.cross(across);
        let texel = 2. * f64::from(HALF) / f64::from(SIZE.x);
        let moved = texel * (texels[0] * across + texels[1] * up) + nearer * sun;
        let target = DVec3::new(120., 3., -70.) + moved;
        let view = look_at_mat4(target + 150. * sun, target, DVec3::Y);
        let tall = 0.5 * HALF;
        let lens = orthographic(-HALF, HALF, -tall, tall, DEPTH, 0.);
        Camera::shadow(view, lens, SIZE)
    }

    /// Projects a world point to texel coordinates and depth.
    fn project(camera: &Camera, point: DVec4) -> DVec3 {
        let clip = camera.clip_from_view.as_dmat4() * camera.view_from_world * point;
        let size = camera.viewport.zw().as_dvec2();
        DVec3::new(
            (0.5 * clip.x + 0.5) * size.x,
            (0.5 - 0.5 * clip.y) * size.y,
            clip.z,
        )
    }

    /// Both cameras must agree on a point's position and depth after applying the shift.
    #[test]
    fn a_shift_finds_the_same_point_in_the_stored_map() {
        let wide = widen(&map([0.; 2], 0.)).unwrap();
        assert!(wide.viewport.z == 1152 && wide.viewport.w == 640);
        for (texels, nearer) in [([0., 0.], 0.), ([17., -40.], 3.), ([-64., 64.], -5.)] {
            let own = map(texels, nearer);
            let (shift, used) = between(&own, &wide).unwrap();
            let most = texels[0].abs().max(texels[1].abs()) as f32;
            assert!((used - most / 64.).abs() < 1e-3, "{used} at {texels:?}");
            for at in [[0., 0., 0.], [9., 4., -11.], [-20., 2., 8.]] {
                let point = DVec3::new(120., 3., -70.) + DVec3::from_array(at);
                let [seen, stored] = [&own, &wide].map(|c| project(c, point.extend(1.)));
                let moved = seen.truncate() + shift.texels.as_dvec2();
                assert!(moved.distance(stored.truncate()) < 0.02, "{texels:?}");
                let depth = stored.z * f64::from(shift.scale) + f64::from(shift.add);
                assert!((depth - seen.z).abs() < 1e-5, "{depth} is not {}", seen.z);
            }
        }
    }

    #[test]
    fn partial_texels_round_to_the_nearest() {
        let wide = widen(&map([0.; 2], 0.)).unwrap();
        let texels = |x: f64| between(&map([x, 0.], 0.), &wide).unwrap().0.texels.x;
        assert_eq!(
            [0., 0.4, 0.6, 1.].map(|x| (texels(x) - 64).abs()),
            [0, 0, 1, 1]
        );
    }

    #[test]
    fn maps_outside_the_margin_need_new_shadows() {
        let own = map([0.; 2], 0.);
        let wide = widen(&own).unwrap();
        assert!(between(&map([66., 0.], 0.), &wide).is_none());
        assert!(between(&map([0., -66.], 0.), &wide).is_none());
        // The depth margin is 5 + 300 / 8 = 42.5 world units at each end.
        assert!(between(&map([0.; 2], 42.), &wide).is_some());
        assert!(between(&map([0.; 2], 43.), &wide).is_none());
        assert!(between(&map([0.; 2], -43.), &wide).is_none());

        // A single offset can't correct rotation, tilt or zoom.
        let view = own.view_from_world;
        let turned = glam::DMat4::from_rotation_z(0.001) * view;
        let turned = Camera {
            view_from_world: turned,
            ..own
        };
        let tilted = Camera {
            view_from_world: glam::DMat4::from_rotation_x(0.001) * view,
            ..own
        };
        let lens = Mat4::from_scale(Vec3::new(1.01, 1.01, 1.)) * own.clip_from_view;
        let zoomed = Camera::shadow(view, lens, SIZE);
        for other in [turned, tilted, zoomed] {
            assert!(between(&other, &wide).is_none() && !only_moved(&other, &own));
        }
        assert!(only_moved(&map([500., 3.], 8.), &own));
    }

    #[test]
    fn only_parallel_shadow_maps_can_be_wider() {
        let own = map([0.; 2], 0.);
        assert!(
            widen(&Camera {
                shadow: false,
                ..own
            })
            .is_none()
        );
        let inside = UVec4::new(8, 0, SIZE.x, SIZE.y);
        assert!(
            widen(&Camera {
                viewport: inside,
                ..own
            })
            .is_none()
        );
        let lens = perspective_infinite_reverse(1., 1., 0.1);
        assert!(widen(&Camera::shadow(own.view_from_world, lens, SIZE)).is_none());
    }
}

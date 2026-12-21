//! A continuous sky gradient and a thin layer of clouds. This is the
//! environment background, so it contributes no opaque scene geometry.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    light::Skybox,
    render::render_resource::{
        Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
    },
};

fn noise(p: Vec2) -> f32 {
    let hash = |q: IVec2| {
        let x = (q.x as u32).wrapping_mul(0x9e3779b9) ^ (q.y as u32).wrapping_mul(0x85ebca6b);
        let a = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
        ((a ^ (a >> 15)).wrapping_mul(0x846ca68b) >> 8) as f32 / 16777216.
    };
    let q = p.floor().as_ivec2();
    let t = p - p.floor();
    let t = t * t * (3. - 2. * t);
    let a = hash(q).lerp(hash(q + IVec2::X), t.x);
    let b = hash(q + IVec2::Y).lerp(hash(q + IVec2::ONE), t.x);
    a.lerp(b, t.y)
}
fn sky(d: Vec3) -> Vec3 {
    let h = d.y.max(0.);
    let blue = Vec3::new(0.91, 0.92, 0.87).lerp(Vec3::new(0.24, 0.52, 0.78), h.sqrt());
    let p = d.xz() / (0.16 + h) * Vec2::new(2.1, 3.);
    let mut f = 0.;
    for k in 0..6 {
        let scale = (1 << k) as f32;
        f += noise(p * scale) * (0.5 / scale);
    }
    let clouds = ((f - 0.51) * 4.).clamp(0., 1.) * (h * 5.).min(1.);
    blue.lerp(Vec3::new(0.985, 0.98, 0.95), clouds * 0.82)
}
pub fn add(w: &mut World, camera: Entity) {
    const SIDE: u32 = 192;
    let mut pixels = Vec::with_capacity((SIDE * SIDE * 6 * 4) as usize);
    for face in 0..6 {
        let uv = |i: u32| 2. * (i as f32 + 0.5) / SIDE as f32 - 1.;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let (u, v) = (uv(x), uv(y));
                let d = match face {
                    0 => Vec3::new(1., -v, -u),
                    1 => Vec3::new(-1., -v, u),
                    2 => Vec3::new(u, 1., v),
                    3 => Vec3::new(u, -1., -v),
                    4 => Vec3::new(u, -v, 1.),
                    _ => Vec3::new(-u, -v, -1.),
                };
                let c = sky(d.normalize());
                pixels.extend(c.extend(1.).to_array().map(|x| (x * 255.).round() as u8));
            }
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..default()
    });
    let image = w.resource_mut::<Assets<Image>>().add(image);
    w.entity_mut(camera).insert(Skybox {
        image: Some(image),
        brightness: 9800.,
        ..default()
    });
}

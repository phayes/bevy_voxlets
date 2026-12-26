//! Same branch skeleton in the shader-only and full renderer examples.
use glam::Vec3;

pub fn branches() -> impl Iterator<Item = [Vec3; 2]> {
    (0..56).map(|i| {
        let height = i as f32 / 55.;
        let (sin, cos) = (2.399963 * i as f32).sin_cos();
        let foot = (1.3 + 2.4 * height) * Vec3::Y;
        let out = Vec3::new(cos, 0.35 + 0.5 * height, sin);
        [foot, foot + (1.7 - 1.2 * height) * out]
    })
}

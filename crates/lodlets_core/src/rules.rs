//! Rules that every way of drawing an object must follow in the same way.
use glam::{Mat4, Vec2};

/// Chooses between triangles and voxels for something that has both.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffMode {
    /// Change from triangles to voxels as the object gets smaller on screen.
    #[default]
    Auto,
    /// Always draw triangles.
    Mesh,
    /// Prefer voxels at every distance. Triangles can still appear while voxels load,
    /// when they don't fit in memory or when a handoff camera lacks voxel support.
    Voxels,
}

/// Voxel share when voxels draw every pixel of a part.
pub const ALL: u32 = 65535;
/// The GPU must calculate this part's voxel share during the transition.
pub const UNDECIDED: u32 = u32::MAX;

/// How many pixels one unit of an object covers on screen, in the direction where it covers
/// most. Pass the matrix from the object to clip space, the size of the image in pixels and the
/// distance from the camera. For a parallel projection, pass 1 as the distance.
pub fn pixel_scale(clip: Mat4, viewport: Vec2, depth: f32) -> f32 {
    (clip.row(0).truncate().length() * viewport.x).max(clip.row(1).truncate().length() * viewport.y)
        / (2. * depth.abs().max(1e-5))
}

/// Derives a sampling seed from a number that identifies an object.
pub fn seed(id: u64) -> u32 {
    (id ^ (id >> 32)) as u32
}

/// Encodes a far mesh's sampling pattern and the fraction left to the individual objects.
pub fn far_tag(seed: u32, mesh_share: u16) -> u32 {
    let salt = seed.wrapping_mul(31337).wrapping_add(1) & 32767;
    (u32::from(u16::MAX - mesh_share) << 16) | (salt << 1)
}

/// The seed that an object needs to follow the pattern in `tag` while it keeps independent
/// samples. Must match `far_seed` in `scene.wesl`.
pub fn far_seed(seed: u32, tag: u32) -> u32 {
    let hi = seed.wrapping_mul(0x9e3779b9) >> 16;
    (hi << 16) | (hi ^ ((tag >> 1) & 32767))
}

#[test]
fn pixel_scale_follows_distance_zoom_resolution_and_shear() {
    use glam::{Vec3, Vec4};
    let close = |clip, size, depth, expected: f32| {
        let own = pixel_scale(clip, size, depth);
        assert!((own - expected).abs() < 1e-3, "{own} instead of {expected}");
    };
    // An image twice as wide as high. At a zoom of 1, it shows a height of 200 at a distance
    // of 100.
    let view = |zoom: f32| Mat4 {
        x_axis: Vec4::new(zoom / 2., 0., 0., 0.),
        y_axis: Vec4::new(0., zoom, 0., 0.),
        z_axis: Vec4::new(0., 0., 0., -1.),
        w_axis: Vec4::new(0., 0., 0.1, 0.),
    };
    let wide = view(1.);
    let size = Vec2::new(1600., 800.);
    close(wide, size, 100., 4.);
    close(wide, size, 200., 2.);
    close(wide, 2. * size, 100., 8.);
    // Only the width of the image counts double here.
    close(wide, Vec2::new(3200., 800.), 100., 8.);
    close(view(4.), size, 100., 16.);

    // Mirrored and twice as wide, with one unit of shear.
    let mut object = Mat4::from_scale(Vec3::new(-2., 1., 1.));
    object.y_axis.x = 1.;
    close(wide * object, size, 100., 4. * 5f32.sqrt());
    close(Mat4::IDENTITY, size, 1., 800.);
}

#[test]
fn far_patterns_survive_the_shader() {
    for seed in [0, 1, 7919, u32::MAX] {
        for salt in 0..32768 {
            let tag = 0xabcd0000 | (salt << 1);
            let s = far_seed(seed, tag);
            assert_eq!(((s ^ (s >> 16)) << 1) & 65534, tag & 65534);
        }
    }
}

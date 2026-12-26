//! Describes cameras and shadow maps, and bounds what they can see.
use crate::ids::ViewId;
use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DMat4, DVec3, Mat3A, Mat4, UVec2, UVec4, Vec2, Vec3, Vec3A, Vec4, Vec4Swizzles};

/// A camera or shadow map, as an app describes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub view_from_world: DMat4,
    /// Must reverse depth, so that it's 1 at the near plane and falls towards 0 with distance.
    /// `glam` has [`perspective_infinite_reverse`] for this. For a parallel projection, swap the
    /// near and far distances. Include any jitter for temporal anti-aliasing.
    ///
    /// [`perspective_infinite_reverse`]:
    ///     glam::camera::rh::proj::directx::perspective_infinite_reverse
    pub clip_from_view: Mat4,
    /// World space to clip space, without jitter.
    pub clip_from_world: Mat4,
    /// The pixels to draw to, as left, top, width and height.
    pub viewport: UVec4,
    /// Set this for a shadow map. Anything between the light and its near plane then casts
    /// shadows too.
    pub shadow: bool,
}

impl Camera {
    /// A camera without jitter that fills an image of this size in pixels.
    pub fn new(view_from_world: DMat4, clip_from_view: Mat4, size: UVec2) -> Self {
        Self {
            view_from_world,
            clip_from_view,
            clip_from_world: clip_from_view * view_from_world.as_mat4(),
            viewport: UVec4::new(0, 0, size.x, size.y),
            shadow: false,
        }
    }

    /// A shadow map of this size in pixels.
    pub fn shadow(view_from_world: DMat4, clip_from_view: Mat4, size: UVec2) -> Self {
        Self {
            shadow: true,
            ..Self::new(view_from_world, clip_from_view, size)
        }
    }

    /// Describes the camera for choosing detail. `error_scale` multiplies the error that each
    /// object permits.
    pub fn view(&self, error_scale: f32) -> View {
        View {
            view_from_world: self.view_from_world,
            clip_from_view: self.clip_from_view,
            last: None,
            image: self.viewport.zw().as_vec2(),
            shadow: self.shadow,
            error_scale,
        }
    }
}

/// Which pixels to leave out of something that is only partly covered. Voxels do this at soft
/// edges, and triangles while they fade.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pattern {
    /// The pattern is the same in every frame. Use it for shadow maps, and for cameras without
    /// temporal anti-aliasing. For voxels, it also moves with the object.
    #[default]
    Object,
    /// The pattern depends on this number. Pass the number of the frame if temporal
    /// anti-aliasing then averages the frames.
    Frame(u32),
}

impl Pattern {
    /// The number that shaders mix into the pattern.
    pub fn phase(self) -> u32 {
        match self {
            Self::Object => 0,
            Self::Frame(number) => number,
        }
    }
}

/// A camera or one of its shadow maps, and how much detail it needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameView {
    pub id: ViewId,
    pub camera: Camera,
    /// Raise this to draw smaller triangles and voxels than the quality settings ask for.
    /// Must be positive. [`Self::new`] sets it to 1.
    pub detail: f32,
    pub pattern: Pattern,
}

impl FrameView {
    pub fn new(id: ViewId, camera: Camera) -> Self {
        Self {
            id,
            camera,
            detail: 1.,
            pattern: Pattern::Object,
        }
    }

    /// Scales sizes on screen before choosing a level of detail. `shadow_scale` is how much
    /// coarser shadow maps may be than cameras.
    pub fn bias(&self, shadow_scale: f32) -> f32 {
        let coarser = if self.camera.shadow { shadow_scale } else { 1. };
        self.detail / coarser
    }

    /// Describes the view for choosing detail.
    pub fn view(&self, shadow_scale: f32) -> View {
        self.camera.view(1. / self.bias(shadow_scale))
    }
}

/// What shaders read about a camera or shadow map. Put these in a uniform buffer, each at a
/// multiple of 512 bytes. Matches `View` in `view.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct ViewUniform {
    clip_from_world: Mat4,
    unjittered_clip_from_world: Mat4,
    world_from_clip: Mat4,
    world_from_view: Mat4,
    view_from_world: Mat4,
    clip_from_view: Mat4,
    view_from_clip: Mat4,
    position: Vec3,
    exposure: f32,
    image: Vec4,
    viewport: Vec4,
    pad: Vec4,
}

impl ViewUniform {
    /// Byte offsets of shader fields in declaration order, excluding trailing padding.
    pub const OFFSETS: [u64; 11] = [
        std::mem::offset_of!(Self, clip_from_world) as u64,
        std::mem::offset_of!(Self, unjittered_clip_from_world) as u64,
        std::mem::offset_of!(Self, world_from_clip) as u64,
        std::mem::offset_of!(Self, world_from_view) as u64,
        std::mem::offset_of!(Self, view_from_world) as u64,
        std::mem::offset_of!(Self, clip_from_view) as u64,
        std::mem::offset_of!(Self, view_from_clip) as u64,
        std::mem::offset_of!(Self, position) as u64,
        std::mem::offset_of!(Self, exposure) as u64,
        std::mem::offset_of!(Self, image) as u64,
        std::mem::offset_of!(Self, viewport) as u64,
    ];

    pub fn new(camera: &Camera) -> Self {
        let clip_from_view = camera.clip_from_view.as_dmat4();
        let clip_from_world = clip_from_view * camera.view_from_world;
        let world_from_view = camera.view_from_world.inverse();
        let viewport = camera.viewport.as_vec4();
        Self {
            clip_from_world: clip_from_world.as_mat4(),
            unjittered_clip_from_world: camera.clip_from_world,
            world_from_clip: clip_from_world.inverse().as_mat4(),
            world_from_view: world_from_view.as_mat4(),
            view_from_world: camera.view_from_world.as_mat4(),
            clip_from_view: camera.clip_from_view,
            view_from_clip: clip_from_view.inverse().as_mat4(),
            position: world_from_view.w_axis.truncate().as_vec3(),
            exposure: 1.,
            image: viewport,
            viewport,
            pad: Vec4::ZERO,
        }
    }
}

/// What shaders read about the camera in the last frame, for motion vectors. Matches
/// `Previous` in `view.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct PreviousUniform {
    view_from_world: Mat4,
    clip_from_world: Mat4,
    unjittered_clip_from_world: Mat4,
}

impl PreviousUniform {
    /// Byte offsets of shader fields in declaration order, excluding trailing padding.
    pub const OFFSETS: [u64; 3] = [
        std::mem::offset_of!(Self, view_from_world) as u64,
        std::mem::offset_of!(Self, clip_from_world) as u64,
        std::mem::offset_of!(Self, unjittered_clip_from_world) as u64,
    ];

    /// Pass the camera of the last frame. In the first frame, pass the current one.
    pub fn new(camera: &Camera) -> Self {
        let view_from_world = camera.view_from_world.as_mat4();
        Self {
            view_from_world,
            clip_from_world: camera.clip_from_view * view_from_world,
            unjittered_clip_from_world: camera.clip_from_world,
        }
    }
}

/// What a camera or shadow map needs for choosing detail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub view_from_world: DMat4,
    pub clip_from_view: Mat4,
    /// Previous world-to-view and view-to-clip matrices, if available. The renderer
    /// rechecks anything they predict is hidden against the current frame.
    pub last: Option<(DMat4, Mat4)>,
    /// View width and height in pixels.
    pub image: Vec2,
    pub shadow: bool,
    /// Multiplier for each object's permitted error in this view.
    pub error_scale: f32,
}

/// Returns an upper limit on how much a matrix stretches a vector. It is exact when the
/// columns are at right angles. Pecania's shaders use the same formula.
pub fn stretch(m: Mat3A) -> f32 {
    let squares = m.transpose() * m;
    let sum = |v: Vec3A| v.abs().element_sum();
    let most = sum(squares.x_axis)
        .max(sum(squares.y_axis))
        .max(sum(squares.z_axis));
    most.sqrt()
}

/// Bounds the ratio of the largest to smallest stretch of an invertible transform.
pub fn uneven(m: Mat3A) -> f32 {
    // Transposing the inverse preserves its maximum stretch and gives an exact bound
    // when the original matrix has perpendicular columns.
    stretch(m) * stretch(m.inverse().transpose())
}

/// Bounds on changes in length from object to view coordinates.
pub struct Stretch {
    /// Lower and upper bounds on the scale of a vector in any direction.
    pub least: f32,
    pub most: f32,
    /// Upper bound on the ratio of largest to smallest stretch.
    pub ratio: f32,
    /// Whether the scale is nearly uniform across directions.
    pub even: bool,
    /// Upper bound on the distance from the object's origin to the eye, for rounding error.
    offset: f32,
}

impl Stretch {
    /// Allows a small rounding margin for uniform scale and wider bounds for uneven scale.
    pub fn new(lens: &Lens, view_from_object: DMat4) -> Self {
        let linear = Mat3A::from_mat4(view_from_object.as_mat4());
        let own = stretch(linear);
        let ratio = uneven(linear);
        let even = ratio < 1.0001;
        let wide = 3f32.sqrt();
        let [least, most] = if even {
            [0.999 * own, 1.001 * own]
        } else {
            [own / ratio / wide, own * wide]
        };
        Self {
            least,
            most,
            ratio,
            even,
            offset: view_from_object.w_axis.truncate().length() as f32 + lens.eye.length(),
        }
    }

    /// Pass the bounds from world to view coordinates. Returns those from object to view
    /// coordinates for any object whose own transform `m` has these properties: the limits in
    /// `stretch` contain `1 / stretch(m⁻ᵀ)` and [`stretch(m)`](stretch), and `uneven` is at least
    /// [`uneven(m)`](uneven).
    pub fn over(self, stretch: [f32; 2], uneven: f32) -> Self {
        let even = self.even && uneven < 1.0001;
        let wide = 3f32.sqrt();
        let [low, high, ratio] = match (even, self.even) {
            (true, _) => [0.999, 1.001, 1.],
            // Turning an object or scaling it evenly afterwards doesn't change how far off the
            // estimates are, so allow for as much as `new` does.
            (false, true) => [0.999 / wide, 1.001 * wide, 1.001],
            // The estimates can be too high by the square root of 3 for each transform, and the
            // ratio by twice that.
            (false, false) => [1. / 27f32.sqrt(), 3., 3.],
        };
        Self {
            least: low * self.least * stretch[0],
            most: high * self.most * stretch[1],
            ratio: ratio * self.ratio * uneven,
            even,
            offset: self.offset,
        }
    }

    /// Bounds the radius in view units for a sphere given in object coordinates.
    /// Allow for shader rounding when large translations nearly cancel and place a
    /// copy close to the camera.
    pub fn reach(&self, center: Vec3, radius: f32) -> f32 {
        let inside = self.most * (center.length() + radius);
        self.most * radius + 1e-6 * (inside + self.offset)
    }
}

/// The planes around what a view can see, in world space. For quick tests of many spheres that
/// may pass a few too many.
pub struct Frustum {
    planes: Vec<Vec4>,
    /// How far the eye is from the origin.
    away: f32,
}

impl Frustum {
    pub fn new(view: &View) -> Self {
        let turn = view.view_from_world.transpose();
        let lens = Lens::new(view);
        let planes = lens.planes.iter().map(|&(normal, offset)| {
            let plane = turn * normal.extend(offset).as_dvec4();
            (plane / plane.truncate().length()).as_vec4()
        });
        let eye = view.view_from_world.inverse().w_axis.truncate();
        Self {
            planes: planes.collect(),
            away: eye.length() as f32,
        }
    }

    /// Pass a sphere with its radius in W. A false result rules out the entire sphere, and always
    /// does so for a radius of negative infinity.
    pub fn sees(&self, sphere: Vec4) -> bool {
        let center = sphere.truncate();
        // Allow for rounding in large worlds, at least as much as `Lens` and `Stretch` do.
        let size = center.abs().element_sum() + self.away;
        self.planes.iter().all(|plane| {
            let slack = 1.2e-5 * (size + plane.w.abs());
            plane.truncate().dot(center) + plane.w >= -(sphere.w + slack)
        })
    }

    /// Tests whether the entire sphere fits inside the view. Pass its world-space center in XYZ
    /// and radius in W. Rounding can affect spheres touching a boundary.
    pub fn holds(&self, sphere: Vec4) -> bool {
        let mut planes = self.planes.iter();
        planes.all(|plane| plane.truncate().dot(sphere.truncate()) + plane.w >= sphere.w)
    }
}

/// Which views of a frame might see something. Can name a few too many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen(u64);

impl Seen {
    pub const ALL: Self = Self(u64::MAX);
    /// An empty selection of views.
    pub const NONE: Self = Self(0);

    /// Tests a sphere against every view, as in [`Frustum::sees`].
    pub fn new(views: &[Frustum], sphere: Vec4) -> Self {
        Self::which(views.len(), |view| views[view].sees(sphere))
    }

    /// Selects indices in `0..count` that pass `test`. Indices 63 and higher share one bit, so
    /// selecting any of them selects them all.
    pub fn which(count: usize, test: impl Fn(usize) -> bool) -> Self {
        let passed = (0..count).filter(|&view| test(view));
        Self(passed.fold(0, |all, view| all | Self::bit(view)))
    }

    /// Keeps only views selected by both sets.
    pub fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Selects every view that appears in either set.
    pub fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Removes all views selected by `other` from this set.
    pub fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Whether the view with this number might see it.
    pub fn by(self, view: usize) -> bool {
        self.0 & Self::bit(view) != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The last bit stands for all views that have none of their own.
    fn bit(view: usize) -> u64 {
        1 << view.min(63)
    }
}

/// What a view can see, in its own space.
pub struct Lens {
    /// Inward unit normals and offsets for the planes bounding the view.
    planes: Vec<(Vec3, f32)>,
    pub perspective: bool,
    /// Distance to the near plane in view units.
    pub near: f32,
    /// Pixels per view unit, measured one unit from the eye for perspective views.
    pub scale: f32,
    /// Origin of perspective rays in view coordinates. Zero for parallel rays.
    pub eye: Vec3,
}

impl Lens {
    pub fn new(view: &View) -> Self {
        let clip = view.clip_from_view;
        let rows = [0, 1, 2, 3].map(|i| clip.row(i));
        let near = rows[3] - rows[2];
        let mut planes = vec![
            rows[3] + rows[0],
            rows[3] - rows[0],
            rows[3] + rows[1],
            rows[3] - rows[1],
            rows[2],
        ];
        if !view.shadow {
            planes.push(near);
        }
        // Skip a far plane at infinity. It has no usable normal and excludes nothing.
        let planes = planes.into_iter().filter_map(|p| {
            let length = p.truncate().length();
            (length > 1e-15).then(|| (p.truncate() / length, p.w / length))
        });

        // Perspective rays meet where clip coordinates X, Y and W are all zero.
        let perspective = rows[3].truncate() != Vec3::ZERO;
        let mut eye = DVec3::ZERO;
        if perspective {
            let [x, y, w] = [rows[0], rows[1], rows[3]].map(Vec4::as_dvec4);
            let across = DMat3::from_cols(x.truncate(), y.truncate(), w.truncate());
            eye = across.transpose().inverse() * -DVec3::new(x.w, y.w, w.w);
        }
        let near = near.as_dvec4();
        let distance = (near.truncate().dot(eye) + near.w) / near.truncate().length();
        let distance = distance.abs() as f32;

        // Match the pixel scale in Pecania's `meshlet_view`.
        let [mut across, mut down] = [rows[0], rows[1]].map(Vec4::truncate);
        let mut weight = rows[3].w.abs();
        if perspective {
            weight = rows[3].truncate().length();
            let ahead = rows[3].truncate() / weight;
            across -= across.dot(ahead) * ahead;
            down -= down.dot(ahead) * ahead;
        }
        let x = 0.5 * view.image.x / weight * across;
        let y = 0.5 * view.image.y / weight * down;
        let (xx, yy) = (x.length_squared(), y.length_squared());
        let most = 0.5 * (xx + yy) + Vec2::new(0.5 * (xx - yy), x.dot(y)).length();
        Self {
            planes: planes.collect(),
            perspective,
            near: distance.max(1e-6),
            scale: most.sqrt(),
            eye: eye.as_vec3(),
        }
    }

    /// Pass a sphere in view coordinates. A false result rules out the entire sphere.
    pub fn sees(&self, center: Vec3, radius: f32) -> bool {
        let slack = 1e-5 * (center.length() + radius);
        let inside = |&(normal, offset): &(Vec3, f32)| {
            normal.dot(center) + offset >= -(radius + slack + 1e-5 * offset.abs())
        };
        self.planes.iter().all(inside)
    }

    /// Pass a sphere in object coordinates. A false result rules out the entire sphere.
    pub fn sees_inside(&self, view_from_object: DMat4, center: Vec3, radius: f32) -> bool {
        let reach = Stretch::new(self, view_from_object).reach(center, radius);
        let center = view_from_object.transform_point3(DVec3::from(center));
        self.sees(center.as_vec3(), reach)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{
        DQuat, Quat, camera::rh::proj::directx::perspective_infinite_reverse,
        dcamera::rh::view::look_at_mat4,
    };

    /// Numbers from 0 to 1 that look random.
    fn random(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*state >> 8) as f32 / (1 << 24) as f32
    }

    #[test]
    fn quick_tests_pass_all_that_exact_tests_do() {
        let depth = Vec4::new(0., 0., 10. / 9.9, 1.);
        let parallel = Mat4::from_cols(Vec4::X / 6., Vec4::Y / 9., Vec4::Z / 9.9, depth);
        let perspective = perspective_infinite_reverse(1., 1.5, 0.1);
        let mut state = 1;
        for eye in [DVec3::ZERO, DVec3::new(20_000., -300., 7_000.)] {
            let look = look_at_mat4(eye, eye + DVec3::new(1., -0.4, 0.3), DVec3::Y);
            let scaled = DMat4::from_scale(DVec3::splat(2.)) * look;
            let turned = DMat4::from_quat(DQuat::from_rotation_z(0.8)) * look;
            for view_from_world in [look, scaled, turned] {
                for lens in [parallel, perspective] {
                    for kind in [Camera::new, Camera::shadow] {
                        let camera = kind(view_from_world, lens, UVec2::splat(100));
                        let view = camera.view(1.);
                        let (exact, quick) = (Lens::new(&view), Frustum::new(&view));
                        let (mut seen, mut extra) = (0, 0);
                        for _ in 0..20_000 {
                            let mut side = || 40. * random(&mut state) - 20.;
                            let place = Vec3::new(side(), side(), side());
                            let center = (eye + place.as_dvec3()).as_vec3();
                            let radius = 2. * random(&mut state);
                            let own = exact.sees_inside(view_from_world, center, radius);
                            let all = quick.sees(center.extend(1.01 * radius));
                            assert!(all || !own, "{center} with radius {radius}");
                            seen += u32::from(own);
                            extra += u32::from(all && !own);
                        }
                        assert!(seen > 20 && extra < 1000, "{seen} seen, {extra} extra");
                    }
                }
            }
        }
    }

    #[test]
    fn bounds_for_many_objects_contain_those_of_each_one() {
        let mut state = 5;
        for odd in [0., 0.5] {
            for squash in [1., 0.7] {
                let look = DMat4::from_scale(DVec3::new(1.5, 1.5 * squash, 1.5))
                    * DMat4::from_quat(DQuat::from_rotation_z(0.8));
                let lens = Mat4::from_scale(Vec3::splat(0.1));
                let lens = Lens::new(&Camera::shadow(look, lens, UVec2::splat(100)).view(1.));
                for _ in 0..1000 {
                    let mut point =
                        || Vec3::new(random(&mut state), random(&mut state), random(&mut state));
                    let turn = Quat::from_scaled_axis(6. * point());
                    let scale = 3. * (Vec3::ONE - odd * point());
                    let world = Mat4::from_scale_rotation_translation(scale, turn, point());
                    let linear = Mat3A::from_mat4(world);
                    let ends = [
                        stretch(linear.inverse().transpose()).recip(),
                        stretch(linear),
                    ];
                    let many = Stretch::new(&lens, look).over(ends, uneven(linear));
                    let own = Stretch::new(&lens, look * world.as_dmat4());
                    let slack = 1.0001;
                    assert!(many.least <= slack * own.least && own.most <= slack * many.most);
                    assert!(own.ratio <= slack * many.ratio && many.even <= own.even);
                    // Loose bounds would make the GPU test far more meshlets than it needs to.
                    if squash == 1. {
                        assert!(many.most < 1.01 * own.most && many.ratio < 1.01 * own.ratio);
                        assert!(many.least > 0.99 * own.least);
                    }
                }
            }
        }
    }

    #[test]
    fn quick_tests_allow_for_rounding_far_from_the_eye() {
        // The origin is far from the eye, on the edge of the image.
        let (height, aspect) = (1f32, 1.5);
        let half = (aspect * (0.5 * height).tan()).atan();
        let lens = perspective_infinite_reverse(height, aspect, 0.1);
        let eye = DVec3::new(0., 0., 20_000.);
        let toward = DQuat::from_rotation_y(f64::from(half)) * -eye;
        let view_from_world = look_at_mat4(eye, eye + toward, DVec3::Y);
        let view = Camera::new(view_from_world, lens, UVec2::splat(100)).view(1.);
        let (exact, quick) = (Lens::new(&view), Frustum::new(&view));
        let (mut state, mut seen) = (1, 0);
        for _ in 0..20_000 {
            let mut side = || 4. * random(&mut state) - 2.;
            let center = Vec3::new(side(), side(), side());
            let radius = 0.1 * random(&mut state);
            let own = exact.sees_inside(view_from_world, center, radius);
            assert!(!own || quick.sees(center.extend(radius)), "{center}");
            seen += u32::from(own);
        }
        assert!((1000..19_000).contains(&seen), "{seen} seen");
    }

    #[test]
    fn views_without_their_own_bit_share_the_last() {
        let frustum = |planes| Frustum { planes, away: 0. };
        let everything = || frustum(vec![]);
        let nothing = || frustum(vec![Vec4::new(1., 0., 0., -10.)]);
        let mut views: Vec<_> = (0..70).map(|_| nothing()).collect();
        assert!(Seen::new(&views, Vec4::ZERO).is_empty());
        views[2] = everything();
        views[68] = everything();
        let seen = Seen::new(&views, Vec4::ZERO);
        let by: Vec<_> = (0..70).filter(|&view| seen.by(view)).collect();
        assert_eq!(by, [2, 63, 64, 65, 66, 67, 68, 69]);
        assert!(Seen::ALL.by(0) && Seen::ALL.by(69));

        // Removing view 2 leaves only the bit shared by views 63 and above.
        let second = Seen::which(70, |view| view == 2);
        assert_eq!(seen.and(second), second);
        assert_eq!(seen.without(second), Seen::which(70, |view| view == 65));
        assert!(second.without(seen).is_empty());
    }

    #[test]
    fn views_hold_only_what_is_entirely_inside() {
        // The camera faces negative Z with a 45° half-angle on each side.
        let lens = perspective_infinite_reverse(std::f32::consts::FRAC_PI_2, 1., 0.1);
        let view = Camera::new(DMat4::IDENTITY, lens, UVec2::splat(100)).view(1.);
        let view = Frustum::new(&view);
        let edge = 10. / 2f32.sqrt();
        for (center, radius, sees, holds) in [
            (Vec3::new(0., 0., -10.), 0.99 * edge, true, true),
            (Vec3::new(0., 0., -10.), 1.01 * edge, true, false),
            (Vec3::new(10., 0., -10.), 1., true, false),
            (Vec3::new(0., 13., -10.), 1., false, false),
            (Vec3::ZERO, 1., true, false),
            (Vec3::new(0., 0., 10.), 1., false, false),
        ] {
            let sphere = center.extend(radius);
            assert_eq!((view.sees(sphere), view.holds(sphere)), (sees, holds));
        }
    }
}

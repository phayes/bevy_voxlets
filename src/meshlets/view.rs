//! Describes cameras and shadow maps, and bounds what they can see.
use glam::{DMat3, DMat4, DVec3, Mat3A, Mat4, Vec2, Vec3, Vec3A, Vec4};

/// A camera or shadow map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct View {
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
pub(super) fn stretch(m: Mat3A) -> f32 {
    let squares = m.transpose() * m;
    let sum = |v: Vec3A| v.abs().element_sum();
    let most = sum(squares.x_axis)
        .max(sum(squares.y_axis))
        .max(sum(squares.z_axis));
    most.sqrt()
}

/// Bounds the ratio of the largest to smallest stretch of an invertible transform.
pub(super) fn uneven(m: Mat3A) -> f32 {
    // Transposing the inverse preserves its maximum stretch and gives an exact bound
    // when the original matrix has perpendicular columns.
    stretch(m) * stretch(m.inverse().transpose())
}

/// Bounds on changes in length from object to view coordinates.
pub(super) struct Stretch {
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

    /// Bounds the radius in view units for a sphere given in object coordinates.
    /// Allow for shader rounding when large translations nearly cancel and place a
    /// copy close to the camera.
    pub fn reach(&self, center: Vec3, radius: f32) -> f32 {
        let inside = self.most * (center.length() + radius);
        self.most * radius + 1e-6 * (inside + self.offset)
    }
}

/// What a view can see, in its own space.
pub(super) struct Lens {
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

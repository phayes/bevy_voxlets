//! All geometry is tested in f64. A world ray has unit direction. A local ray
//! keeps the parameter of its world ray, even under shear or nonuniform scale.
use glam::{DVec2, DVec3};

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: DVec3,
    pub direction: DVec3,
    pub far: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub min: DVec3,
    pub max: DVec3,
}

impl Bounds {
    pub fn interval(self, ray: Ray) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (0_f64, ray.far);
        for axis in 0..3 {
            let (p, d) = (ray.origin[axis], ray.direction[axis]);
            let (a, b) = (self.min[axis], self.max[axis]);
            if d == 0.0 {
                // Parallel rays on either face are inside. Avoid 0 * infinity.
                if p < a || p > b {
                    return None;
                }
            } else {
                let (u, v) = ((a - p) / d, (b - p) / d);
                lo = lo.max(u.min(v));
                hi = hi.min(u.max(v));
                if lo > hi {
                    return None;
                }
            }
        }
        Some((lo, hi))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Intersection {
    pub distance: f64,
    pub barycentric: DVec3,
}

/// Project along the dominant ray axis. Adjacent triangles evaluate the same
/// edge function with opposite signs, including for a ray on a shared edge.
pub struct Projection {
    axes: [usize; 3],
    shear: DVec2,
    inv_z: f64,
}

impl Projection {
    pub fn new(d: DVec3) -> Self {
        let z = d.abs().max_position();
        let (x, y) = ((z + 1) % 3, (z + 2) % 3);
        Self {
            axes: [x, y, z],
            shear: DVec2::new(d[x], d[y]) / d[z],
            inv_z: d[z].recip(),
        }
    }

    pub fn intersect(&self, ray: Ray, vertices: [DVec3; 3]) -> Option<Intersection> {
        let [x, y, z] = self.axes;
        let local = vertices.map(|v| v - ray.origin);
        let [a, b, c] = local.map(|v| DVec2::new(v[x], v[y]) - v[z] * self.shear);
        let edge = DVec3::new(b.perp_dot(c), c.perp_dot(a), a.perp_dot(b));
        if edge.min_element() < 0.0 && edge.max_element() > 0.0 {
            return None;
        }
        let det = edge.element_sum();
        if det == 0.0 {
            return None;
        }
        let barycentric = edge / det;
        let distance = DVec3::from_array(local.map(|v| v[z])).dot(barycentric) * self.inv_z;
        (0.0..=ray.far).contains(&distance).then_some(Intersection {
            distance,
            barycentric,
        })
    }
}

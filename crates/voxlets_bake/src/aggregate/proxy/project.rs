//! Deterministic first-event images. The last CDF plane measures total
//! coverage. The interior planes probe foreground occlusion at finite depths.
use super::trace::Work;
use super::*;
const PLANES: usize = 15;

/// Orthographic views in tile coordinates, with one ray per pixel.
/// Use disjoint direction lists and different offsets for validation.
#[derive(Clone, Copy)]
pub struct Views<'a> {
    /// Unit vectors toward the camera, in the projection frame.
    pub eyes: &'a [Vec3],
    /// Width in pixels of the tile's longer planar side.
    pub pixels: u32,
    /// Subpixel displacement of pixel centres, each component in [-0.5,0.5].
    pub shift: Vec2,
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Error {
    pub coverage: f32,
    pub bias: f32,
    /// Fraction of samples disagreeing at 10% coverage.
    pub silhouette: f32,
    pub depth_cdf: f32,
    /// Mean absolute difference in premultiplied linear RGB.
    pub color: f32,
    /// RMS difference in premultiplied second moments over light directions.
    pub lighting: f32,
}

impl Error {
    /// Fixed study weights. Keep individual channels for independent gates.
    pub fn loss(self) -> f32 {
        loss(
            [
                self.coverage,
                self.bias,
                self.silhouette,
                self.depth_cdf,
                self.color,
                self.lighting,
            ]
            .map(f64::from),
        ) as f32
    }
}

#[derive(Clone, Copy)]
struct Pixel {
    coverage: f32,
    cdf: [f32; PLANES],
    color: Vec3,
    moment: Mat3,
}
impl Default for Pixel {
    fn default() -> Self {
        Self {
            coverage: 0.,
            cdf: [0.; PLANES],
            color: Vec3::ZERO,
            moment: Mat3::ZERO,
        }
    }
}
impl Pixel {
    fn error(self, other: Self) -> [f64; 6] {
        let diff = other.coverage - self.coverage;
        let depth = self
            .cdf
            .into_iter()
            .zip(other.cdf)
            .map(|(x, y)| (x - y).abs())
            .sum::<f32>()
            / PLANES as f32;
        let m = self.moment - other.moment;
        // E[(l^T M l)^2] for a uniformly distributed unit light l.
        let trace = m.x_axis.x + m.y_axis.y + m.z_axis.z;
        let energy =
            m.x_axis.length_squared() + m.y_axis.length_squared() + m.z_axis.length_squared();
        [
            diff.abs(),
            diff,
            if (self.coverage >= 0.1) != (other.coverage >= 0.1) {
                1.
            } else {
                0.
            },
            depth,
            (self.color - other.color).abs().element_sum() / 3.,
            ((trace * trace + 2. * energy) / 15.).sqrt(),
        ]
        .map(f64::from)
    }
}

fn plane(i: usize, end: f32) -> f32 {
    end * ((i + 1) as f32 / (PLANES + 1) as f32)
}

impl<'a, 'b> Sources<'a, 'b> {
    fn pixel(&self, work: &mut Work<'a, 'b>, ray: Ray) -> Pixel {
        let mut p = Pixel::default();
        let obs = self.observe(work, ray, |a, b, k, incoming| {
            for (i, f) in p.cdf.iter_mut().enumerate() {
                let len = plane(i, ray.end).min(b) - a;
                if len > 0. {
                    *f += incoming * -(-k * len).exp_m1();
                }
            }
        });
        p.coverage = obs.opacity;
        p.moment = obs.moment;
        p.color = obs.color;
        p
    }
}

impl Proxy {
    fn pixel(&self, index: &Index, events: &mut Vec<(f32, usize, Vec2)>, ray: Ray) -> Pixel {
        // Start just outside so clip-plane triangles survive roundoff.
        let pad = extent(self.projection, self.tile).length() * 1e-5;
        self.events(
            index,
            Ray {
                o: ray.o - ray.d * pad,
                end: ray.end + 2. * pad,
                ..ray
            },
            events,
        );
        self.integrate(events, ray, None)
    }
    fn integrate(&self, events: &[(f32, usize, Vec2)], ray: Ray, skip: Option<usize>) -> Pixel {
        let pad = extent(self.projection, self.tile).length() * 1e-5;
        let mut p = Pixel::default();
        for &(t, face, st) in events.iter() {
            if Some(face) == skip {
                continue;
            }
            let t = (t - pad).clamp(0., ray.end);
            let [rgba, shape] = self.sample(face, st);
            let [r, g, b, a] = rgba.to_le_bytes();
            let mass = (1. - p.coverage) * f32::from(a) / 255.;
            if mass == 0. {
                continue;
            }
            p.coverage += mass;
            p.color += Vec3::new(r as f32, g as f32, b as f32) * (mass / 255.);
            let (axis, spread) = decode_axis(shape >> 16);
            let axis_moment = Mat3::from_cols(axis * axis.x, axis * axis.y, axis * axis.z);
            p.moment += (axis_moment * (1. - spread) + Mat3::IDENTITY * (spread / 3.)) * mass;
            for (i, f) in p.cdf.iter_mut().enumerate() {
                if t < plane(i, ray.end) {
                    *f += mass;
                }
            }
        }
        p
    }
}

/// Cache optical reference rays, independent of any mesh or trial edits.
pub struct Reference {
    projection: Projection,
    tile: Tile,
    rays: Vec<(Ray, Pixel)>,
}
impl Scene<'_> {
    pub fn proxy_reference(
        &self,
        projection: Projection,
        tile: Tile,
        views: Views<'_>,
    ) -> Result<Reference> {
        validate(projection, tile, 1)?;
        cells(projection, tile, 1)?;
        ensure!(
            !views.eyes.is_empty()
                && views.eyes.iter().all(|v| v.is_normalized())
                && (1..=4096).contains(&views.pixels)
                && views.shift.is_finite()
                && views.shift.abs().max_element() <= 0.5,
            "invalid view set"
        );
        let sources = Sources::new(self, projection, tile);
        let size = extent(projection, tile);
        let pitch = size.truncate().max_element() / views.pixels as f32;
        let mut rays = Vec::new();
        for &eye in views.eyes {
            let (right, up) = eye.any_orthonormal_pair();
            let side = |axis: Vec3| (size.dot(axis.abs()) / pitch).ceil().max(1.) as u32;
            let (w, h) = (side(right), side(up));
            ensure!(
                w as u64 * h as u64 <= 4_194_304 - rays.len() as u64,
                "split the view set"
            );
            let distance = size.length();
            for y in 0..h {
                for x in 0..w {
                    let dx = (x as f32 + 0.5 - 0.5 * w as f32 + views.shift.x) * pitch;
                    let dy = (y as f32 + 0.5 - 0.5 * h as f32 + views.shift.y) * pitch;
                    let o = size * 0.5 + eye * distance + dx * right + dy * up;
                    let r = Ray {
                        o,
                        d: -eye,
                        end: 2. * distance,
                    };
                    if let Some((a, b)) = r.clip(Vec3::ZERO, size)
                        && b > a
                    {
                        rays.push(Ray {
                            o: o - eye * a,
                            d: -eye,
                            end: b - a,
                        });
                    }
                }
            }
        }
        ensure!(!rays.is_empty(), "view set misses tile");
        let rays = rays
            .into_par_iter()
            .map_init(Work::default, |work, ray| (ray, sources.pixel(work, ray)))
            .collect();
        Ok(Reference {
            projection,
            tile,
            rays,
        })
    }
}
impl Reference {
    pub fn ray_count(&self) -> usize {
        self.rays.len()
    }
    fn average(&self, samples: Vec<[f64; 6]>) -> Error {
        let mut sums = [0.; 6];
        // Fixed summation order for reproducible candidate acceptance.
        for sample in samples {
            for (s, v) in sums.iter_mut().zip(sample) {
                *s += v;
            }
        }
        let [coverage, bias, silhouette, depth_cdf, color, lighting] =
            sums.map(|v| (v / self.rays.len() as f64) as f32);
        Error {
            coverage,
            bias,
            silhouette,
            depth_cdf,
            color,
            lighting,
        }
    }
    pub fn measure(&self, mesh: &Proxy) -> Result<Error> {
        ensure!(
            self.projection == mesh.projection
                && self.tile.first == mesh.tile.first
                && self.tile.size == mesh.tile.size,
            "reference covers another tile"
        );
        let index = mesh.geometry.index();
        Ok(self.average(
            self.rays
                .par_iter()
                .map_init(Vec::new, |events, (ray, pixel)| {
                    pixel.error(mesh.pixel(&index, events, *ray))
                })
                .collect(),
        ))
    }
    /// Control for alternative child mips or a 3D aggregate in the same frame.
    pub fn measure_fields(&self, scene: &Scene<'_>) -> Error {
        let sources = Sources::new(scene, self.projection, self.tile);
        self.average(
            self.rays
                .par_iter()
                .map_init(Work::default, |work, (ray, pixel)| {
                    pixel.error(sources.pixel(work, *ray))
                })
                .collect(),
        )
    }
}

fn loss([a, _, s, d, c, l]: [f64; 6]) -> f64 {
    a + 0.5 * s + d + c + 0.5 * l
}
impl Reference {
    /// Change in projected loss if a face vanishes, with other faces fixed.
    /// This ranks proposals only. Acceptance always re-bakes and re-renders.
    pub(super) fn importance(&self, mesh: &Proxy) -> Vec<f32> {
        let mut weights = vec![0.; mesh.geometry.faces.len()];
        let index = mesh.geometry.index();
        let mut events = Vec::new();
        for &(ray, reference) in &self.rays {
            let actual = mesh.pixel(&index, &mut events, ray);
            let initial = loss(reference.error(actual));
            for &(_, face, _) in &events {
                let removed = mesh.integrate(&events, ray, Some(face));
                weights[face] += (loss(reference.error(removed)) - initial) as f32;
            }
        }
        weights
    }
}

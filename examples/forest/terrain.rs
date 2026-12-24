//! Deterministic ground cover shared by the forest benchmark and ridge demo.
//! The benchmark keeps all four surfaces as ordinary opaque Bevy meshes.
use bevy::{asset::RenderAssetUsages, mesh::Indices, prelude::*};

pub struct Sequence(u32);
impl Sequence {
    pub fn new(seed: u32) -> Self {
        Self(seed)
    }
    pub(crate) fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / 16777216.
    }
}

pub fn trail(s: f32) -> f32 {
    2.25 * (s * 0.146).sin() + 0.7 * (s * 0.31 + 0.8).sin()
}

// s increases along the walk, towards world -Z.
pub fn height(x: f32, s: f32) -> f32 {
    let hill = |centre: f32, width: f32| (-((s - centre) / width).powi(2)).exp();
    let bank = (x - trail(s)).abs();
    let ripple = (x * 0.43 + s * 0.13).sin() * (s * 0.31).cos();
    7.6 * hill(21., 15.) - 7.3 * hill(54., 18.)
        + 14. * hill(119., 33.)
        + (0.14 * x.abs()
            + 1.6 * (s * 0.15 + x * 0.18).cos()
            + 1.2 * ripple
            + 0.13 * (x * 1.28 + s * 0.85).sin() * (x * 0.63 - s * 1.7).cos())
            * (bank / 9.).min(1.)
        + (s - 118.).max(0.)
            * (0.38 + 0.08 * (x * 0.084).sin() + 0.09 * (x * 0.045 + s * 0.11).cos())
        - 0.16 * (-bank * bank * 0.67).exp()
}

/// Shades of grass. Each colour of a blade is a mix of these two at some brightness.
pub const BLADES: [Vec3; 2] = [Vec3::new(0.075, 0.17, 0.029), Vec3::new(0.26, 0.33, 0.066)];
/// Shades of shrub leaves, mixed in the same way.
pub const LEAVES: [Vec3; 2] = [
    Vec3::new(0.037, 0.132, 0.017),
    Vec3::new(0.188, 0.29, 0.037),
];
/// Sandstone and the moss on it, mixed in the same way.
pub const STONE: [Vec3; 2] = [Vec3::new(0.174, 0.145, 0.109), Vec3::new(0.09, 0.14, 0.04)];
/// The colour of all shrub stems.
pub const BARK: Vec3 = Vec3::new(0.092, 0.059, 0.037);

#[derive(Default)]
pub struct Surface {
    // Independent tufts, shrubs or outcrops. No triangle spans a boundary.
    pub ends: Vec<(usize, usize)>,
    pub positions: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}
impl Surface {
    fn finish_part(&mut self) {
        self.ends.push((self.positions.len(), self.indices.len()));
    }
    pub fn add(&mut self, pos: Vec3, albedo: Vec3) {
        self.positions.push(pos.to_array());
        self.colors.push(albedo.extend(1.).to_array());
    }
    pub fn mesh(self) -> Mesh {
        let mut m = Mesh::new(
            wgpu::PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        );
        m.insert_attribute(Mesh::ATTRIBUTE_POSITION, self.positions);
        m.insert_attribute(Mesh::ATTRIBUTE_COLOR, self.colors);
        m.insert_indices(Indices::U32(self.indices));
        m.compute_smooth_normals();
        m
    }
}
pub const GROUND_STEPS: u32 = 400;
fn ground(rng: &mut Sequence) -> Surface {
    // Spend the triangles near the track. Adjacent strips share vertices.
    let mut surface = Surface::default();
    const N: u32 = GROUND_STEPS;
    for j in 0..=N {
        let t = j as f32 / N as f32;
        let s = -10. + 65. * t + 173. * t.powi(4);
        for i in 0..=N {
            let u = (i as f32 / N as f32) * 2. - 1.;
            let x = 21. * u + 209. * u.powi(3);
            let y = height(x, s);
            let mottling =
                0.5 + 0.25 * (0.6 * x + 0.18 * s).cos() + 0.25 * (0.8 * s - 0.28 * x).sin();
            let soil = Vec3::new(0.235, 0.144, 0.072);
            let moss = Vec3::new(0.062, 0.109, 0.024).lerp(Vec3::new(0.18, 0.22, 0.055), mottling);
            let width = 1.03 + 0.11 * (s * 1.5).cos() + 0.07 * (s * 3.2).sin();
            let track = ((width - (x - trail(s)).abs()) * 2.5 + rng.next() * 0.43).clamp(0., 1.)
                * (1. - (s - 34.) / 15.).clamp(0., 1.);
            let albedo = moss.lerp(soil, track) * (0.69 + 0.61 * rng.next());
            surface.add(Vec3::new(x, y, -s), albedo);
            if i > 0 && j > 0 {
                let a = (j - 1) * (N + 1) + i - 1;
                surface
                    .indices
                    .extend([a, a + 1, a + N + 1, a + 1, a + N + 2, a + N + 1]);
            }
        }
    }
    surface
}

fn cover(rng: &mut Sequence) -> Surface {
    let mut grass = Surface::default();
    for _ in 0..22400 {
        let s = 50. * rng.next() - 5.;
        let x = trail(s) + (rng.next() - 0.5) * 24.;
        let bank = (x - trail(s)).abs();
        if bank < 0.83 + 0.42 * rng.next() {
            continue;
        }
        let h = (0.075 + 0.24 * rng.next()) * (1. + 0.31 * (s * 0.9 + x).sin());
        let shade = BLADES[0].lerp(BLADES[1], rng.next());
        for _ in 0..6 {
            let angle = std::f32::consts::TAU * rng.next();
            let d = Vec3::new(angle.sin(), 0., angle.cos());
            let start = Vec3::new(x, height(x, s) - 0.045, -s) + d * (rng.next() * 0.11);
            let tip =
                start + h * (Vec3::Y * (0.7 + 0.6 * rng.next()) + d * (0.25 + 0.55 * rng.next()));
            let side = d.cross(Vec3::Y) * (h * 0.064);
            let k = grass.positions.len() as u32;
            grass.add(start - side, shade * 0.33);
            grass.add(start + side, shade * 0.33);
            grass.add(tip, shade * 1.2);
            grass.indices.extend([k, k + 1, k + 2]);
        }
        grass.finish_part();
    }
    grass
}
pub fn spawn(w: &mut World) {
    let mat = w
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            double_sided: true,
            cull_mode: None,
            perceptual_roughness: 0.98,
            ..default()
        });
    for surface in surfaces() {
        let h = w.resource_mut::<Assets<Mesh>>().add(surface.mesh());
        w.spawn((Mesh3d(h), MeshMaterial3d(mat.clone())));
    }
}

pub fn surfaces() -> [Surface; 4] {
    let mut rng = Sequence::new(358);
    [
        ground(&mut rng),
        cover(&mut rng),
        understorey(&mut rng),
        outcrops(&mut rng),
    ]
}

fn outcrops(rng: &mut Sequence) -> Surface {
    // Broken sandstone outcrops, with clusters of scree at the track edge.
    let mut stone = Surface::default();
    for (x, s, r) in [
        (-3.1, 9., 2.05),
        (5.3, 15., 2.1),
        (-6., 23., 3.4),
        (1.95, 28., 1.8),
        (10., 36., 5.),
        (-17., 41., 6.),
    ] {
        for i in 0..27 {
            let radius = if i == 0 {
                r
            } else {
                r * (0.025 + 0.48 * rng.next().powi(3))
            };
            let x = x + (rng.next() - 0.5) * r * 1.4;
            let s = s + (rng.next() - 0.5) * r * 2.6;
            if (x - trail(s)).abs() < radius + 1.1 {
                continue;
            }
            let center = Vec3::new(x, height(x, s) - 0.14 * radius, -s);
            let tint = STONE[0] * (0.52 + 0.55 * rng.next());
            let k = stone.positions.len() as u32;
            for j in 0..3 {
                for a in 0..8 {
                    let theta = (a as f32 + 0.18 * rng.next()) * std::f32::consts::FRAC_PI_4;
                    let size = [0.93, 1., 0.58][j] * (0.78 + 0.31 * rng.next());
                    let p = Vec3::new(
                        theta.sin() * size,
                        [-0.6, 0.34, 0.91][j] + 0.21 * rng.next(),
                        theta.cos() * size * 1.25,
                    );
                    stone.add(
                        center + p * radius,
                        tint.lerp(STONE[1], if j == 2 { rng.next() * 0.75 } else { 0. }),
                    );
                    let from = k + (8 * j + a) as u32;
                    let next = k + (8 * j + (a + 1) % 8) as u32;
                    if j < 2 {
                        stone
                            .indices
                            .extend([from, next, from + 8, next, next + 8, from + 8]);
                    } else if a > 0 && a < 7 {
                        stone.indices.extend([k + 16, from, next]);
                    }
                }
            }
        }
        stone.finish_part();
    }
    stone
}

// Clumps of shrubs break up the bare space below the mature crowns.
// Small, two-sided leaf blades make perforated foreground occluders.
fn understorey(rng: &mut Sequence) -> Surface {
    let mut brush = Surface::default();
    for clump in 0..680 {
        let s = if clump < 120 {
            36. * rng.next()
        } else {
            24. + rng.next() * 107.
        };
        let x = trail(s) + (0.5 - rng.next()) * (26. + 1.14 * s);
        let size = 0.35 + 1.85 * rng.next().powi(2);
        if (x - trail(s)).abs() < 1.8 + size * 0.65 && s < 40. {
            continue;
        }
        let tint = LEAVES[0].lerp(LEAVES[1], rng.next());
        let base = Vec3::new(x, height(x, s) - 0.15, -s);
        for stem in 0..10 {
            let a = stem as f32 * 2.4 + rng.next() * 0.38;
            let lean = Vec3::new(a.sin(), 0., a.cos()) * (0.44 + rng.next() * 0.53);
            let extent = size * (1.3 + 0.6 * rng.next());
            let point =
                |f: f32| base + extent * (Vec3::Y * (f - 0.36 * f * f) + lean * (0.1 + f * 0.53));
            let tip = point(1.);
            let k = brush.positions.len() as u32;
            let side = lean.cross(Vec3::Y) * 0.018 * extent;
            brush.add(point(0.) + side, BARK);
            brush.add(point(0.) - side, BARK);
            brush.add(tip, BARK);
            brush.indices.extend([k, k + 1, k + 2]);
            for leaf in 0..17 {
                let f = 0.30 + 0.040 * leaf as f32;
                let b = leaf as f32 * 2.4 + a;
                let axis = Vec3::new(b.sin(), 0., b.cos());
                let start = point(f);
                let length = extent * (0.11 + 0.13 * rng.next()) * (1.23 - 0.53 * f);
                let cross = axis.cross(Vec3::Y) * (length * 0.39);
                let tang = axis + Vec3::Y * (rng.next() - 0.29);
                let mid = start + length * (0.44 * tang + Vec3::Y * 0.21);
                let colour = tint * (0.43 + f * 0.6 + rng.next() * 0.37);
                let k = brush.positions.len() as u32;
                brush.add(start, colour * 0.5);
                brush.add(mid + cross, colour);
                brush.add(mid - cross, colour);
                brush.add(start + tang * length, colour * 1.13);
                brush.indices.extend([k, k + 1, k + 2, k + 1, k + 3, k + 2]);
            }
        }
        brush.finish_part();
    }
    brush
}

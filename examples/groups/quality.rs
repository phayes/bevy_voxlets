//! Compare expected coverage, conditional depth and premultiplied colour
//! without confusing a changed stochastic seed with a changed distribution.
use super::{
    Args,
    models::{self, Placement},
};
use anyhow::{Result, ensure};
use bevy_lodlets::{
    Level,
    bake::aggregate::{Child, Mat4, Scene, Vec3},
};
use std::{fs::File, io::Write};

#[derive(Copy, Clone, Default)]
struct Pixel {
    alpha: f64,
    depth: f64,
    rgb: [f64; 3],
}
impl Pixel {
    fn add(&mut self, p: Self) {
        self.alpha += p.alpha;
        self.depth += p.depth;
        for (d, c) in self.rgb.iter_mut().zip(p.rgb) {
            *d += c;
        }
    }
}
struct Plane {
    origin: Vec3,
    dir: Vec3,
    x: Vec3,
    y: Vec3,
    w: usize,
    h: usize,
    length: f32,
}
impl Plane {
    fn new(center: Vec3, dir: Vec3) -> Self {
        let dir = dir.normalize();
        let x = dir.cross(Vec3::Y).normalize();
        let y = x.cross(dir);
        let length = 2. * center.length() + 8.;
        let dim = |v: Vec3| ((2. * v.abs().dot(center)).ceil() as usize).next_multiple_of(128);
        let (w, h) = (dim(x), dim(y));
        let origin = center - 0.5 * (dir * length + x * w as f32 + y * h as f32);
        Self {
            origin,
            dir,
            x,
            y,
            w,
            h,
            length,
        }
    }
    fn image(&self, ls: &[Level], slots: &[Placement]) -> Result<Vec<Pixel>> {
        let g = models::group(ls, slots, slots.len())?;
        let l = &g.fields[0].levels()[0];
        let scene = Scene::new(&[Child {
            level: l,
            transform: Mat4::from_translation(g.draws[0].1),
        }])?;
        let reference = Scene::new(
            &slots
                .iter()
                .map(|s| Child {
                    level: &ls[s.id],
                    transform: Mat4::from_translation(s.at.as_vec3()),
                })
                .collect::<Vec<_>>(),
        )?;
        self.sample(&scene, Some(&reference))
    }
    fn sample(&self, scene: &Scene<'_>, reference: Option<&Scene<'_>>) -> Result<Vec<Pixel>> {
        // One exact column integral per finest cell for the front view.
        // Jitter the oblique quadrature deterministically to avoid aliasing.
        let mut img = Vec::with_capacity(self.w * self.h);
        let mut checked = 0;
        let mut check_err = 0f64;
        for j in 0..self.h {
            for i in 0..self.w {
                let n = j * self.w + i;
                let hash = (n as u32).wrapping_mul(2654435761);
                let jitter = |v: u32| ((v & 65535) as f32 + 0.5) / 65536.;
                let p = self.origin
                    + self.x * (i as f32 + jitter(hash))
                    + self.y * (j as f32 + jitter(hash >> 16));
                let o = scene.observe(p, self.dir, self.length);
                if n.is_multiple_of(127)
                    && let Some(reference) = reference
                {
                    let r = reference.observe(p, self.dir, self.length);
                    check_err += f64::from((r.opacity - o.opacity).abs());
                    checked += 1;
                }
                img.push(Pixel {
                    alpha: o.opacity as f64,
                    depth: o.depth as f64,
                    rgb: o.color.to_array().map(f64::from),
                });
            }
        }
        ensure!(
            reference.is_none() || (checked > 0 && check_err / (checked as f64) < 0.0001),
            "stitch mismatch {check_err} across {checked} samples"
        );
        Ok(img)
    }
    fn compare(&self, ref_img: &[Pixel], test: &[Pixel], px: u32) -> [f64; 6] {
        // 4x4 projected pixel patches. Convert the conditional mean depth
        // displacement to projected finest-cell units at the centre.
        let width = 256 / px as usize;
        let mut total = 0.;
        let mut signed = 0.;
        let mut worst = 0f64;
        let mut depth = 0.;
        let mut shared = 0.;
        let mut weight = 0.;
        let mut rgb = 0.;
        let mut count = 0.;
        for y in (0..self.h).step_by(width) {
            for x in (0..self.w).step_by(width) {
                let mut a = Pixel::default();
                let mut b = Pixel::default();
                for j in y..y + width {
                    let i = j * self.w + x;
                    for k in i..i + width {
                        a.add(ref_img[k]);
                        b.add(test[k]);
                    }
                }
                let area = (width * width) as f64;
                if a.alpha.max(b.alpha) < 1e-6 {
                    continue;
                }
                let diff = 100. * (b.alpha - a.alpha) / area;
                signed += diff;
                total += diff.abs();
                worst = worst.max(diff.abs());
                let common = a.alpha.min(b.alpha);
                if common > 0. {
                    depth += common * (a.depth / a.alpha - b.depth / b.alpha).abs();
                    shared += common;
                }
                rgb += a
                    .rgb
                    .into_iter()
                    .zip(b.rgb)
                    .map(|(i, j)| (i - j).abs())
                    .sum::<f64>()
                    / (3. * area);
                weight += a.alpha;
                count += 1.;
            }
        }
        [
            signed / count,
            total / count,
            worst,
            depth / shared * (px as f64 / 64.),
            rgb / count,
            weight / (count * (width * width) as f64),
        ]
    }
}

fn density(a: &Args, levels: &[Level], slots: &[Placement], center: Vec3) -> Result<()> {
    // Exact central orthographic projection. The GPU work pass reports
    // the intersections after perspective projection and opaque clipping.
    let (w, h) = (center.x as usize * 2, center.y as usize * 2);
    let mut coverage = vec![0usize; w * h];
    for p in slots {
        let g = levels[p.id].grid();
        let end = p.at + g.dims;
        for y in p.at.y..end.y {
            for x in p.at.x..end.x {
                coverage[y as usize * w + x as usize] += 1;
            }
        }
    }
    let mut file = File::create(a.out.join("density.csv"))?;
    writeln!(file, "bounds,area")?;
    for i in 0..=4 {
        writeln!(file, "{i},{}", coverage.iter().filter(|&&v| v == i).count())?;
    }
    Ok(())
}
pub(super) fn run(
    a: &Args,
    models: &[Vec<Level>],
    slots: &[Placement],
    center: Vec3,
) -> Result<()> {
    ensure!(
        a.pixels.iter().all(|p| p.is_power_of_two()),
        "use dyadic sizes"
    );
    let exact = models::calibrate(models, "exact")?;
    density(a, &exact, slots, center)?;
    let mut out = File::create(a.out.join("quality.csv"))?;
    writeln!(
        out,
        "mode,view,px,bias_pp,mae_pp,worst_pp,depth_px,rgb,reference_coverage"
    )?;
    for (view, dir) in [
        ("camera", -Vec3::Z),
        ("light", Vec3::new(-0.3, -0.7, -0.8)),
        ("grazing", Vec3::new(-4., 0., -1.)),
    ] {
        let plane = Plane::new(center, dir);
        let reference = plane.image(&exact, slots)?;
        for mode in &a.modes {
            if mode == "native" && models.iter().any(|m| m.len() < 2) {
                continue;
            }
            let ls = models::calibrate(models, mode)?;
            let image = plane.image(&ls, slots)?;
            for &px in &a.pixels {
                let values = plane.compare(&reference, &image, px);
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "invalid comparison {mode} {view}"
                );
                write!(out, "{mode},{view},{px}")?;
                for x in values {
                    write!(out, ",{x:.6}")?;
                }
                writeln!(out)?;
            }
        }
    }
    Ok(())
}

/// The regular lattice isolates draw grouping. Here multiple fields can
/// occupy the very same parent cell, with different axes and local scales.
pub(super) fn irregular(a: &Args, models: &[Vec<Level>]) -> Result<()> {
    use bevy_lodlets::{
        Fit, Grid, Voxels,
        bake::aggregate::{UVec3, asset},
    };
    use std::time::Instant;
    ensure!(a.pixels.iter().all(|p| p.is_power_of_two()));
    let center = Vec3::splat(64.);
    let mut children = vec![];
    for i in 0..8 {
        let level = &models[(i ^ (i >> 2)) & 1][0];
        let sign = |k: usize| if i & (1usize << k) == 0 { -1. } else { 1. };
        let at = center + Vec3::new(16. * sign(0), 22. * sign(1), 9. * sign(2));
        let mut linear = Mat4::from_scale(Vec3::new(1. + 0.08 * sign(1), 0.96, 1.1));
        linear.y_axis.x = 0.08 * sign(0);
        let transform = Mat4::from_translation(at)
            * Mat4::from_rotation_y(i as f32 * 0.81)
            * linear
            * Mat4::from_translation(-0.5 * level.grid().upper());
        children.push(Child { level, transform });
    }
    let scene = Scene::new(&children)?;
    let mut views = vec![];
    for (label, d) in [
        ("camera", -Vec3::Z),
        ("light", Vec3::new(-0.3, -0.7, -0.8)),
        ("grazing", Vec3::new(-4., 0., -1.)),
    ] {
        let plane = Plane::new(center, d);
        let reference = plane.sample(&scene, None)?;
        views.push((label, plane, reference));
    }
    let mut out = File::create(a.out.join("irregular.csv"))?;
    writeln!(
        out,
        "fit,edge,view,px,bake_ms,file_bytes,bias_pp,mae_pp,worst_pp,depth_px,rgb,reference_coverage"
    )?;
    for n in [2, 4, 8] {
        let grid = Grid {
            lower: Vec3::ZERO,
            edge: n as f32,
            dims: UVec3::splat(128 / n),
        };
        for fit in [Fit::Scalar, Fit::Directional] {
            let start = Instant::now();
            let l = scene.bake(grid, fit, n)?;
            let elapsed = start.elapsed().as_secs_f64() * 1000.;
            let model = asset(l)?;
            let mut bytes = Vec::new();
            model.write(&mut bytes)?;
            ensure!(Voxels::decode(&bytes)? == model);
            std::fs::write(a.out.join(format!("{fit:?}-{n}.voxlets")), &bytes)?;
            let parent = Scene::new(&[Child {
                level: &model.levels()[0],
                transform: Mat4::IDENTITY,
            }])?;
            for (label, plane, ref_img) in &views {
                let img = plane.sample(&parent, None)?;
                for &px in &a.pixels {
                    let values = plane.compare(ref_img, &img, px);
                    ensure!(values.iter().all(|v| v.is_finite()));
                    write!(out, "{fit:?},{n},{label},{px},{elapsed:.3},{}", bytes.len())?;
                    for x in values {
                        write!(out, ",{x:.6}")?;
                    }
                    writeln!(out)?;
                }
            }
        }
    }
    Ok(())
}

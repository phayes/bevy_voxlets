//! Extract one vertex per mixed dual cell. Only the support mask is binary.
//! No thresholded colour or density reaches the material bake.
use super::trace::Work;
use super::*;
use glam::IVec3;

fn linear(p: UVec3, size: UVec3) -> usize {
    (p.x + size.x * (p.y + size.y * p.z)) as usize
}

pub(super) fn extract(sources: &Sources<'_, '_>, size: UVec2, n: Nets) -> Result<Geometry> {
    let extent = extent(sources.projection, sources.tile);
    let layers = (extent.z / (n.stride as f32 * sources.projection.edge)).ceil() as u32;
    ensure!(
        layers > 0
            && layers <= 16384
            && u64::from(size.element_product()) * u64::from(layers) <= 1 << 22,
        "support grid too large"
    );
    let dims = size.extend(layers);
    let pitch = extent / dims.as_vec3();
    let cell = |i: usize| {
        let i = i as u32;
        UVec3::new(i % dims.x, (i / dims.x) % dims.y, i / (dims.x * dims.y))
    };
    let mask = (0..dims.element_product() as usize)
        .into_par_iter()
        .map_init(Work::default, |work, i| {
            let lo = cell(i).as_vec3() * pitch;
            let mut mass = 0.;
            for k in 0..3 {
                let d = Vec3::AXES[k];
                for y in 0..n.strata {
                    for x in 0..n.strata {
                        let uv = (Vec3::AXES[(k + 1) % 3] * (x as f32 + 0.5)
                            + Vec3::AXES[(k + 2) % 3] * (y as f32 + 0.5))
                            / n.strata as f32;
                        let ray = Ray {
                            o: lo + pitch * uv,
                            d,
                            end: pitch[k],
                        };
                        mass += sources.observe(work, ray, |_, _, _, _| {}).opacity;
                    }
                }
            }
            mass > n.threshold * (3 * n.strata * n.strata) as f32
        })
        .collect::<Vec<_>>();

    // Each sign change owns one quad. Average its crossing into the four
    // incident dual cells. Outside the clipped tile is empty, which seals
    // each tile independently. Keep boundary vertices on the shared lattice.
    let mut mesh = Geometry::default();
    let mut ids = vec![u32::MAX; (dims + UVec3::ONE).element_product() as usize];
    let mut counts = Vec::new();
    for (i, &solid) in mask.iter().enumerate() {
        if !solid {
            continue;
        }
        let p = cell(i);
        for k in 0..3 {
            let axis = UVec3::AXES[k];
            let u = UVec3::AXES[(k + 1) % 3];
            let v = UVec3::AXES[(k + 2) % 3];
            for positive in [false, true] {
                let other = p.as_ivec3() + IVec3::AXES[k] * if positive { 1 } else { -1 };
                if other.as_uvec3().cmplt(dims).all() && mask[linear(other.as_uvec3(), dims)] {
                    continue;
                }
                let base = if positive { p + axis } else { p };
                let crossing = base.as_vec3() + (u + v).as_vec3() * 0.5;
                let [a, b, c, d] = [base, base + u, base + u + v, base + v].map(|corner| {
                    let id = &mut ids[linear(corner, dims + UVec3::ONE)];
                    if *id == u32::MAX {
                        *id = mesh.points.len() as u32;
                        mesh.points.push(Vec3::ZERO);
                        counts.push(0u32);
                    }
                    let pinned = corner.cmpeq(UVec3::ZERO).any() || corner.cmpeq(dims).any();
                    mesh.points[*id as usize] += if pinned { corner.as_vec3() } else { crossing };
                    counts[*id as usize] += 1;
                    *id
                });
                if positive {
                    mesh.faces.extend([[a, b, c], [a, c, d]]);
                } else {
                    mesh.faces.extend([[a, c, b], [a, d, c]]);
                }
            }
        }
    }
    for (p, num) in mesh.points.iter_mut().zip(counts) {
        *p = (*p / num as f32 / dims.as_vec3()) * extent;
    }
    Ok(mesh)
}

impl Sources<'_, '_> {
    pub(super) fn fit(&self, geometry: Geometry, side: u32, oblique: bool) -> Result<Proxy> {
        let len = chart_len(side) as usize;
        ensure!(
            geometry.faces.len() <= voxlets_core::MAX_CELLS as usize / len,
            "material atlas too large"
        );
        let index = geometry.index();
        let end = extent(self.projection, self.tile).length() * 1.01;
        let mut data = vec![[0u32; 2]; geometry.faces.len() * len];
        data.par_chunks_mut(len)
            .enumerate()
            .for_each_init(Work::default, |work, (face, chart)| {
                let [a, b, c] = geometry.triangle(face);
                let (u, v) = (b - a, c - a);
                let inward = v.cross(u).normalize_or_zero();
                if inward == Vec3::ZERO {
                    return;
                }
                let (s, t) = inward.any_orthonormal_pair();
                let mut pixels = chart.iter_mut();
                for j in 0..side {
                    for i in 0..side - j {
                        // The last cell of a row is a half-square.
                        let offset = if i + j == side - 1 { 1. / 3. } else { 0.5 };
                        let o =
                            a + (u * (i as f32 + offset) + v * (j as f32 + offset)) / side as f32;
                        let mut color = Vec3::ZERO;
                        let mut moment = Mat3::ZERO;
                        let mut mass = 0.;
                        let mut samples = 0.;
                        for w in
                            [Vec3::ZERO, s, -s, t, -t]
                                .into_iter()
                                .take(if oblique { 5 } else { 1 })
                        {
                            let d = (inward + w * 0.75).normalize();
                            let mut ray = Ray { o, d, end };
                            if let Some(exit) = index.exit(&geometry, face, ray) {
                                ray.end = exit;
                                let obs = self.observe(work, ray, |_, _, _, _| {});
                                mass += obs.opacity;
                                color += obs.color;
                                moment += obs.moment;
                                samples += 1.;
                            }
                        }
                        let dst = pixels.next().unwrap();
                        if mass > 0. {
                            let rgb = (color * (255. / mass))
                                .round()
                                .clamp(Vec3::ZERO, Vec3::splat(255.))
                                .as_uvec3();
                            let alpha = (mass / samples * 255.).round().clamp(0., 255.) as u32;
                            *dst = [
                                rgb.x | (rgb.y << 8) | (rgb.z << 16) | (alpha << 24),
                                encode_axis(moment * (1. / mass)) << 16,
                            ];
                        }
                    }
                }
            });
        Ok(Proxy {
            geometry,
            data,
            projection: self.projection,
            tile: self.tile,
            chart_side: side,
            oblique,
        })
    }
}

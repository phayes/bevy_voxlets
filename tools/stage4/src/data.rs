//! Input shared by rasterization, the reference tracer and the three reconstructions.
use crate::Options;
use anyhow::{Context, Result, ensure};
use glam::{Mat4, UVec3, Vec2, Vec3, Vec4};
use half::f16;
use image::RgbaImage;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, sync::Arc, time::Instant};
use voxlets_reference::{
    film::Layer,
    scene::{Hit, Mesh, Scene},
    tree,
    voxel::{
        bake::{Observations, Spec},
        field::{Field, probability},
        grid::Lattice,
        mask::Packed,
    },
};

#[derive(Deserialize)]
struct Export {
    p: Vec<[f32; 3]>,
    n: Vec<[f32; 3]>,
    t: Vec<[f32; 4]>,
    uv: Vec<[f32; 2]>,
    i: Vec<u32>,
}

struct Cards {
    geometry: Export,
    color: RgbaImage,
    normal: RgbaImage,
}

impl Cards {
    fn open(root: &Path, name: &str, mip: u32) -> Result<Arc<Self>> {
        let species = if name == "branch" { "fir" } else { "maple" };
        let map = |kind: &str| {
            image::open(root.join(format!("{species}-{kind}-bc7-{mip}.png")))
                .map(|p| p.into_rgba8())
        };
        let geometry: Export =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json")))?)?;
        let color = map("color")?;
        let normal = map("normal")?;
        ensure!(normal.dimensions() == color.dimensions());
        Ok(Arc::new(Self {
            geometry,
            color,
            normal,
        }))
    }
    fn triangle(&self, hit: Hit) -> [usize; 3] {
        self.geometry.i.as_chunks::<3>().0[hit.face].map(|i| i as usize)
    }
    fn texel(&self, hit: Hit) -> (u32, u32) {
        let uv = self
            .triangle(hit)
            .into_iter()
            .zip(hit.intersection.barycentric.as_vec3().to_array())
            .map(|(i, b)| Vec2::from(self.geometry.uv[i]) * b)
            .sum::<Vec2>()
            .clamp(Vec2::ZERO, Vec2::splat(0.99999994));
        (
            (uv.x * self.color.width() as f32) as u32,
            (uv.y * self.color.height() as f32) as u32,
        )
    }
    fn scene(self: &Arc<Self>) -> Scene {
        let g = &self.geometry;
        let mesh = Mesh {
            layer: Layer::Foliage,
            vertices: g.p.iter().map(|&v| Vec3::from(v).as_dvec3()).collect(),
            faces: g.i.as_chunks::<3>().0.to_vec(),
        };
        let maps = self.clone();
        Scene::untransformed(vec![mesh]).with_coverage(move |h| {
            let (x, y) = maps.texel(h);
            maps.color.get_pixel(x, y)[3] >= 128
        })
    }
    fn shading(&self, hit: Hit) -> (Vec3, Vec3) {
        let mut n = Vec3::ZERO;
        let mut t = Vec4::ZERO;
        for (i, b) in self
            .triangle(hit)
            .into_iter()
            .zip(hit.intersection.barycentric.as_vec3().to_array())
        {
            n += b * Vec3::from(self.geometry.n[i]);
            t += b * Vec4::from(self.geometry.t[i]);
        }
        n = n.normalize();
        let a = (t.truncate() - n * n.dot(t.truncate())).normalize();
        let (x, y) = self.texel(hit);
        let sample = |img: &RgbaImage| {
            Vec4::from_array(img.get_pixel(x, y).0.map(|u| u as f32 / 255.)).truncate()
        };
        let m = 2. * sample(&self.normal) - Vec3::ONE;
        let color = sample(&self.color).to_array().map(|s| {
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        });
        (
            Vec3::from(color),
            (a * m.x + n.cross(a) * t.w.signum() * m.y + n * m.z).normalize(),
        )
    }
}

#[derive(Default, Clone, Copy)]
struct Fit {
    weight: f32,
    color: Vec3,
    diagonal: Vec3,
    lower: Vec3,
    k: f32,
    rates: Vec3,
}
impl Fit {
    fn add(&mut self, w: f32, color: Vec3, n: Vec3) {
        self.weight += w;
        self.color += w * color;
        self.diagonal += w * n * n;
        self.lower += w * Vec3::new(n.x * n.y, n.x * n.z, n.y * n.z);
    }
    fn combine(&mut self, b: Fit) {
        // Algebraic union of rates. Blend the shading moments by rate, not tree order.
        let w = b.k / b.weight;
        self.weight += b.k;
        self.color += b.color * w;
        self.diagonal += b.diagonal * w;
        self.lower += b.lower * w;
        self.k += b.k;
        self.rates += b.rates;
    }
    fn encode(self) -> [u32; 4] {
        // Trace-normalized second moment with a small isotropic regularizer.
        let d = self.diagonal / self.weight + Vec3::splat(0.005);
        let [xy, xz, yz] = (self.lower / self.weight).to_array();
        let a = d.x.sqrt();
        let b = xy / a;
        let c = xz / a;
        let e = (d.y - b * b).max(0.00001).sqrt();
        let f = (yz - b * c) / e;
        let g = (d.z - c * c - f * f).max(0.00001).sqrt();
        let pair = |x, y| {
            u32::from(f16::from_f32(x).to_bits()) | (u32::from(f16::from_f32(y).to_bits()) << 16)
        };
        let color = (self.color / self.weight * 255.).round().as_uvec3();
        [
            color.x | (color.y << 8) | (color.z << 16),
            pair(a, b),
            pair(c, e),
            pair(f, g),
        ]
    }
}

pub struct Draw {
    pub vertices: Vec<[f32; 12]>,
    pub indices: Vec<u32>,
    pub instances: Vec<[f32; 16]>,
}
pub struct Stand {
    pub grid: Lattice,
    pub probabilistic: Vec<u32>,
    pub frozen: Vec<u32>,
    pub draws: Vec<Draw>,
    pub color: RgbaImage,
    pub normal: RgbaImage,
    pub span: f32,
    pub bake: f64,
    pub fit: f64,
    pub cards: bool,
}
impl Stand {
    pub fn load(o: &Options, count: u32, mip: u32) -> Result<Self> {
        Self::prepare(o, count, mip, None)
    }
    fn prepare(o: &Options, count: u32, mip: u32, fixture: Option<Arc<Cards>>) -> Result<Self> {
        let is_tree = matches!(o.specimen.as_str(), "TICO5" | "PISY5");
        ensure!(
            is_tree || matches!(o.specimen.as_str(), "single" | "cross" | "branch"),
            "unknown specimen"
        );
        let name = &o.specimen;
        let t = Instant::now();
        let mut maps = None;
        let (scene, obs, events, bake) = if is_tree {
            let glb = fs::read(o.root.join(format!("assets/local/rami/{name}.glb")))?;
            let scene = tree::load(&glb, false)?;
            let edge = o.edge.unwrap_or(if name == "TICO5" { 0.1 } else { 0.05 });
            let dir = o
                .root
                .join(format!("bakes/experiments/{name}/h{edge}-offset0-n8-seed1"));
            let (obs, manifest) =
                Observations::load(&dir).with_context(|| format!("load {}", dir.display()))?;
            ensure!(
                manifest["asset_sha256"] == format!("{:x}", Sha256::digest(&glb))
                    && obs.spec.grid.edge == edge,
                "stale bake"
            );
            let log = fs::read(dir.join("hits.u32le"))?;
            (
                scene,
                obs,
                log,
                manifest["seconds"].as_f64().unwrap_or_default(),
            )
        } else {
            let cards = match fixture {
                Some(cards) => cards,
                None => Cards::open(&o.root.join("assets/local/cards"), name, mip)?,
            };
            let scene = cards.scene();
            maps = Some(cards);
            let bounds = scene.bounds().unwrap();
            let edge = o
                .edge
                .unwrap_or((bounds.max - bounds.min).max_element() / 48.);
            let spec = Spec {
                grid: Lattice::covering(bounds, edge, 0.)?,
                samples: 8,
                seed: 1,
            };
            let mut log = vec![];
            let (obs, _) = spec.collect(&scene, &mut log)?;
            (scene, obs, log, t.elapsed().as_secs_f64())
        };
        let start = Instant::now();
        let spec = obs.spec;
        let base = spec.grid;
        let mut cells = vec![Fit::default(); base.cell_count()];
        let field = Field::<f32>::new(&obs);
        let directional = (o.suite == "directional").then(|| Field::<[f32; 3]>::new(&obs));
        let mut hits = vec![];
        let mut totals = vec![UVec3::ZERO; cells.len()];
        ensure!(events.len() % 32 == 0);
        for bytes in events.as_chunks::<32>().0 {
            let [idx, id, axis, _, dist, x, y, z] =
                std::array::from_fn(|i| u32::from_le_bytes(bytes.as_chunks::<4>().0[i]));
            let i = idx as usize;
            ensure!(i < cells.len() && axis < 3, "bad event");
            totals[i][axis as usize] += 1;
            let geom = Vec3::from_array([x, y, z].map(f32::from_bits));
            ensure!(geom.is_normalized() && f32::from_bits(dist) >= 0.);
            let (color, n) = if let Some(c) = &maps {
                let axis = axis as usize;
                let t = (base.dims[axis] - 1 - base.coords(i)[axis]) as f64 * base.edge
                    + f32::from_bits(dist) as f64;
                scene.hits(spec.probe(axis, id), &mut hits);
                let hit = hits
                    .iter()
                    .min_by(|a, b| {
                        (a.intersection.distance - t)
                            .abs()
                            .total_cmp(&(b.intersection.distance - t).abs())
                    })
                    .context("mask replay mismatch")?;
                ensure!((hit.intersection.distance - t).abs() < 1e-6);
                c.shading(*hit)
            } else {
                (Vec3::new(0.105, 0.32, 0.045), geom)
            };
            cells[i].add(1. / geom.abs().element_sum(), color, n);
        }
        for (i, c) in cells.iter_mut().enumerate() {
            ensure!(
                totals[i] == obs.cells[i].count,
                "hit log disagrees with cell counts"
            );
            c.k = field.cell(i).0;
            if let Some(f) = &directional {
                c.rates = Vec3::from(f.cell(i).0);
            }
        }
        let bounds = scene.bounds().unwrap();
        let extent = bounds.max - bounds.min;
        let center = (bounds.min + bounds.max) * 0.5;
        let side = count.isqrt();
        ensure!(matches!(side, 1..=3) && side * side == count);
        let spacing = if side == 2 { 0.95 } else { 0.48 };
        let step = ((extent.x.max(extent.z) * spacing / base.edge / 4.).round() as u32).max(1) * 4;
        let pad = UVec3::new(1, 0, 1) * step * (side - 1);
        let grid = Lattice {
            dims: base.dims + pad,
            min: base.min - center - 0.5 * pad.as_dvec3() * base.edge,
            edge: base.edge,
        };
        grid.validate()?;
        let offsets: Vec<_> = (0..count)
            .map(|j| UVec3::new(j % side, 0, j / side) * step)
            .collect();
        let mut merged = vec![Fit::default(); grid.cell_count()];
        let mut bits = vec![false; grid.cell_count()];
        for (i, c) in cells.into_iter().enumerate().filter(|(_, c)| c.k > 0.) {
            for (j, off) in offsets.iter().enumerate() {
                let dest = grid.index(base.coords(i) + *off);
                merged[dest].combine(c);
                let key = ((17 + j as u64) << 32) | i as u64;
                bits[dest] |=
                    voxlets_reference::voxel::grid::random(key) < probability(obs.cells[i], spec);
            }
        }
        let packed = Packed::build(grid, |i| (merged[i].k > 0.).then_some(merged[i]))?;
        let probabilistic = if directional.is_some() {
            packed.words(|c| {
                let [r, a, b, d] = c.encode();
                let [x, y, z] = c
                    .rates
                    .to_array()
                    .map(|v| u32::from(f16::from_f32(v).to_bits()));
                [r, a, b, d, x | (y << 16), z]
            })
        } else {
            packed.words(|c| {
                let [r, a, b, d] = c.encode();
                [r, a, b, d, c.k.to_bits()]
            })
        };
        let frozen = Packed::build(grid, |i| bits[i].then_some(merged[i]))?.words(Fit::encode);
        let fit = start.elapsed().as_secs_f64();
        let mut draws = vec![];
        for (index, mesh) in scene.meshes.iter().enumerate() {
            let mut instances = vec![];
            for &offset in &offsets {
                let tr = (offset.as_dvec3() - 0.5 * pad.as_dvec3()) * base.edge - center;
                for instance in scene.instances.iter().filter(|inst| inst.mesh == index) {
                    let mut m = instance.local_to_world;
                    m.translation += tr;
                    instances.push(Mat4::from(m.as_affine3a()).to_cols_array());
                }
            }
            if instances.is_empty() {
                continue;
            }
            let vertices = mesh
                .vertices
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let mut v = [0.; 12];
                    v[0..3].copy_from_slice(&p.as_vec3().to_array());
                    if let Some(c) = &maps {
                        v[3..5].copy_from_slice(&c.geometry.uv[i]);
                        v[5..8].copy_from_slice(&c.geometry.n[i]);
                        v[8..12].copy_from_slice(&c.geometry.t[i]);
                    }
                    v
                })
                .collect();
            draws.push(Draw {
                vertices,
                indices: mesh.faces.as_flattened().to_vec(),
                instances,
            });
        }
        let span = (extent + pad.as_dvec3() * base.edge).max_element() as f32;
        let texture = |normal: bool| {
            maps.as_ref()
                .map(|m| {
                    if normal {
                        m.normal.clone()
                    } else {
                        m.color.clone()
                    }
                })
                .unwrap_or_else(|| RgbaImage::new(1, 1))
        };
        Ok(Self {
            grid,
            draws,
            span,
            probabilistic,
            frozen,
            color: texture(false),
            normal: texture(true),
            bake,
            fit,
            cards: !is_tree,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use glam::{DAffine3, DVec3};
    use voxlets_reference::{ray::Ray, scene::Instance};
    #[test]
    fn moment_factor_is_finite_for_planar_and_needle_limits() {
        for v in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE.normalize()] {
            let mut fit = Fit::default();
            fit.add(1., Vec3::ONE, v);
            fit.add(2., Vec3::ONE, -v);
            let [color, a, b, c] = fit.encode();
            assert_eq!(color, 0x00ffffff);
            let [xx, yx, zx, yy, zy, zz] =
                [a, a >> 16, b, b >> 16, c, c >> 16].map(|x| f16::from_bits(x as u16).to_f32());
            let l =
                glam::Mat3::from_cols(Vec3::new(xx, yx, zx), Vec3::new(0., yy, zy), Vec3::Z * zz);
            assert!(l.determinant() > 0.);
            let expected =
                glam::Mat3::from_cols(v * v.x, v * v.y, v * v.z) + glam::Mat3::IDENTITY * 0.005;
            assert!((l * l.transpose()).abs_diff_eq(expected, 0.001));
        }
    }

    #[test]
    #[ignore = "uses local Procgena fixtures generated by prepare_cards.py"]
    fn real_cutouts_pass_both_ray_directions_and_ignore_transparent_ink() -> Result<()> {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/local/cards");
        for mip in [0, 3, 6] {
            let cards = Cards::open(&base, "single", mip)?;
            let pos = |opaque: bool| {
                let (x, y, _) = cards
                    .color
                    .enumerate_pixels()
                    .find(|(x, y, c)| x != y && if opaque { c[3] > 250 } else { c[3] < 5 })
                    .unwrap();
                let dim = cards.color.width() as f64;
                DVec3::new((x as f64 + 0.5) / dim - 0.5, (y as f64 + 0.5) / dim, 0.)
            };
            let (hole, leaf) = (pos(false), pos(true));
            for side in [-1., 1.] {
                // Translate a second copy until its ink lies directly behind
                // an actual hole in a double-sided maple card.
                let offset = hole - leaf - side * DVec3::Z * 0.25;
                let front = Instance {
                    mesh: 0,
                    local_to_world: DAffine3::IDENTITY,
                };
                let rear = Instance {
                    mesh: 0,
                    local_to_world: DAffine3::from_translation(offset),
                };
                let c = cards.clone();
                let stack =
                    Scene::new(cards.scene().meshes, vec![front, rear]).with_coverage(move |h| {
                        let (x, y) = c.texel(h);
                        c.color.get_pixel(x, y)[3] >= 128
                    });
                let ray = Ray {
                    origin: hole + side * DVec3::Z,
                    direction: -side * DVec3::Z,
                    far: 2.,
                };
                let camera = stack.first_hit(ray, |_, _| true).unwrap();
                assert_eq!(camera.instance, 1);
                assert!((camera.intersection.distance - 1.25).abs() < 1e-10);
                let mut light = vec![];
                stack.hits(ray, &mut light);
                assert_eq!(light.len(), 1);
                assert_eq!(light[0].instance, 1);
            }
            for name in ["single", "cross", "branch"] {
                let mut alt = Cards::open(&base, name, mip)?;
                let options = Options::parse_from(["test", "--specimen", name]);
                let clean = Stand::prepare(&options, 1, mip, Some(alt.clone()))?;
                let map = Arc::get_mut(&mut alt).unwrap();
                for px in map.color.pixels_mut().filter(|px| px[3] < 128) {
                    px.0 = [255, 0, 255, px[3]];
                }
                let poisoned = Stand::prepare(&options, 1, mip, Some(alt))?;
                assert!(clean.probabilistic == poisoned.probabilistic);
                assert!(clean.frozen == poisoned.frozen);
            }
        }
        Ok(())
    }
}

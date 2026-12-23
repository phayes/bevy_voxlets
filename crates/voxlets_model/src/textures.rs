//! Converts images to the form the voxel baker reads.
use crate::{Image, Material, Model};
use anyhow::{Context, Result, ensure};
use glam::{IVec2, UVec2, Vec2, Vec3, Vec4};
use voxlets_bake::{Texel, Wrap};

/// Pixels as linear values, from the top row down.
struct Pixels {
    size: UVec2,
    values: Vec<Vec4>,
}

fn linear(value: u8) -> f32 {
    let x = f32::from(value) / 255.;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

impl Pixels {
    fn new(image: &Image, convert: impl Fn([u8; 4]) -> Vec4) -> Result<Self> {
        let size = UVec2::new(image.width, image.height);
        ensure!(
            size.min_element() > 0
                && u64::from(size.x) * u64::from(size.y) * 4 == image.rgba.len() as u64,
            "an image has the wrong number of pixels"
        );
        let values = image.rgba.as_chunks::<4>().0;
        Ok(Self {
            size,
            values: values.iter().map(|&p| convert(p)).collect(),
        })
    }

    fn load(&self, at: IVec2, wrap: [Wrap; 2]) -> Vec4 {
        let size = self.size.as_ivec2();
        let x = wrap[0].index(at.x, size.x);
        let y = wrap[1].index(at.y, size.y);
        self.values[(y * size.x + x) as usize]
    }

    /// Halves the size. With `holes`, colours are averaged by opacity, so holes don't
    /// darken the edges around them.
    fn halve(self, holes: bool) -> Self {
        let size = (self.size / 2).max(UVec2::ONE);
        let values = (0..size.y)
            .flat_map(|y| (0..size.x).map(move |x| (x, y)))
            .map(|(x, y)| {
                let across = shares(x, self.size.x);
                let down = shares(y, self.size.y);
                let load = |dx, dy| {
                    let at = 2 * UVec2::new(x, y) + UVec2::new(dx, dy);
                    self.load(at.as_ivec2(), [Wrap::Clamp; 2])
                };
                let average = |value: &dyn Fn(Vec4) -> Vec4| {
                    let row = |dy| across.average([0, 1, 2].map(|dx| value(load(dx, dy))));
                    down.average([0, 1, 2].map(row))
                };
                let plain = average(&|c| c);
                if holes && plain.w > 0. {
                    let weighted = average(&|c| (c.truncate() * c.w).extend(c.w));
                    (weighted.truncate() / plain.w).extend(plain.w)
                } else {
                    plain
                }
            })
            .collect();
        Self { size, values }
    }

    fn shrink(mut self, limit: u32, holes: bool) -> Self {
        while self.size.max_element() > limit {
            self = self.halve(holes);
        }
        self
    }

    /// Reads the pixel at the same place in a picture of a different size, blending
    /// neighbouring pixels if `smooth`.
    fn resample(&self, at: UVec2, size: UVec2, wrap: [Wrap; 2], smooth: bool) -> Vec4 {
        if size == self.size {
            return self.values[(at.y * size.x + at.x) as usize];
        }
        let p = (at.as_vec2() + 0.5) / size.as_vec2() * self.size.as_vec2();
        if !smooth {
            return self.load(p.as_ivec2(), wrap);
        }
        let p = p - 0.5;
        let base = p.floor();
        let t: Vec2 = p - base;
        let row = |dy| {
            let a = base.as_ivec2() + IVec2::new(0, dy);
            self.load(a, wrap).lerp(self.load(a + IVec2::X, wrap), t.x)
        };
        row(0).lerp(row(1), t.y)
    }
}

/// How much each of three neighbouring pixels counts, in whole numbers, and their total.
struct Shares([u32; 3], u32);

/// Returns the shares for pixel `at` when a side of `size` pixels is halved. An odd side
/// has one pixel too many, so its pixels are shared out evenly.
fn shares(at: u32, size: u32) -> Shares {
    let half = size / 2;
    match size {
        1 => Shares([1, 0, 0], 1),
        _ if size.is_multiple_of(2) => Shares([1, 1, 0], 2),
        _ => Shares([half - at, half, at + 1], size),
    }
}

impl Shares {
    /// Averages three values. Whole shares keep an even picture exactly even, which
    /// matters where opacity meets a cutoff of one.
    fn average(&self, values: [Vec4; 3]) -> Vec4 {
        let parts = self.0.iter().zip(values);
        parts.map(|(&n, v)| n as f32 * v).sum::<Vec4>() / self.1 as f32
    }
}

impl Model {
    /// Converts a material for the voxel baker. Textures wider or taller than `limit`
    /// are halved until they fit. If the colour and normal maps have different sizes,
    /// the smaller one is stretched to match.
    pub fn bake_material(&self, material: usize, limit: u32) -> Result<voxlets_bake::Material> {
        let Material {
            name,
            color,
            color_texture,
            normal_texture,
            normal_scale,
            cutoff,
            double_sided,
            smooth,
            wrap,
            ..
        } = self
            .scene
            .materials
            .get(material)
            .context("missing material")?;
        ensure!(limit > 0, "the texture size limit must be positive");
        ensure!(
            (Vec4::ZERO.cmple(*color) & color.cmple(Vec4::ONE)).all(),
            "material {} has a colour outside 0 to 1",
            name.as_deref().unwrap_or("without a name")
        );

        // Decode both maps, keeping zero for a missing normal map.
        let image = |id: &Option<usize>| -> Result<Option<&Image>> {
            id.map(|i| self.images.get(i).context("missing image"))
                .transpose()
        };
        let colors = image(color_texture)?
            .map(|i| {
                Pixels::new(i, |[r, g, b, a]| {
                    Vec4::new(linear(r), linear(g), linear(b), f32::from(a) / 255.)
                })
            })
            .transpose()?
            .map(|p| p.shrink(limit, cutoff.is_some()));
        let normals = image(normal_texture)?
            .map(|i| {
                Pixels::new(i, |[x, y, z, _]| {
                    let n = Vec3::new(f32::from(x), f32::from(y), f32::from(z)) / 127.5 - 1.;
                    (n * Vec3::new(*normal_scale, *normal_scale, 1.)).extend(0.)
                })
            })
            .transpose()?
            .map(|p| p.shrink(limit, false));

        // Combine them at the larger size.
        let size = [&colors, &normals]
            .into_iter()
            .flatten()
            .fold(UVec2::ONE, |size, p| size.max(p.size));
        let texels = (0..size.y)
            .flat_map(|y| (0..size.x).map(move |x| UVec2::new(x, y)))
            .map(|at| {
                let rgba = colors
                    .as_ref()
                    .map_or(Vec4::ONE, |p| p.resample(at, size, *wrap, *smooth));
                let normal = normals
                    .as_ref()
                    .map_or(Vec4::ZERO, |p| p.resample(at, size, *wrap, *smooth));
                // Averaging can round white to slightly more than one.
                Texel::new(rgba.min(Vec4::ONE) * *color, normal.truncate())
            })
            .collect();
        Ok(voxlets_bake::Material {
            width: size.x,
            height: size.y,
            texels,
            cutoff: cutoff.unwrap_or(0.),
            bilinear: *smooth,
            double_sided: *double_sided,
            wrap: *wrap,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(width: u32, pixels: &[[u8; 4]]) -> Image {
        Image {
            width,
            height: pixels.len() as u32 / width,
            rgba: pixels.as_flattened().to_vec(),
            srgb: true,
        }
    }

    /// Converts a material that uses the first image for colour and the second for bumps.
    fn convert(images: Vec<Image>, material: Material, limit: u32) -> voxlets_bake::Material {
        let mut model = Model {
            images,
            ..Default::default()
        };
        model.scene.materials.push(Material {
            color_texture: Some(0),
            normal_texture: (model.images.len() > 1).then_some(1),
            ..material
        });
        model.bake_material(0, limit).unwrap()
    }

    #[test]
    fn colours_become_linear_and_keep_their_opacity() {
        let images = vec![image(2, &[[255, 0, 188, 128], [0, 255, 0, 255]])];
        let material = Material {
            color: Vec4::new(0.5, 1., 1., 0.5),
            cutoff: Some(0.25),
            ..Default::default()
        };
        let m = convert(images, material, 64);
        assert_eq!((m.width, m.height, m.cutoff), (2, 1, 0.25));
        // sRGB 188 is just above half brightness.
        let expected = Vec4::new(0.5, 0., 0.5029, 0.251);
        assert!((m.texels[0].rgba - expected).abs().max_element() < 1e-4);
        assert_eq!(m.texels[0].normal, Vec3::ZERO);
    }

    #[test]
    fn shrinking_ignores_the_colour_of_holes() {
        let red = [255, 0, 0, 255];
        let hole = [0, 255, 0, 0];
        let images = vec![image(2, &[red, hole, hole, red])];
        let masked = Material {
            cutoff: Some(0.5),
            ..Default::default()
        };
        let m = convert(images, masked, 1);
        assert_eq!((m.width, m.height), (1, 1));
        assert_eq!(m.texels[0].rgba, Vec4::new(1., 0., 0., 0.5));
    }

    #[test]
    fn shrinking_counts_every_pixel_of_an_odd_side() {
        let [r, g, b] = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        // One row of three, then five rows of one, where the middle row is shared.
        let row = convert(vec![image(3, &[r, g, b])], Material::default(), 1);
        let third = Vec4::new(1., 1., 1., 3.) / 3.;
        assert!((row.texels[0].rgba - third).abs().max_element() < 1e-6);

        let column = convert(vec![image(1, &[r, r, g, b, b])], Material::default(), 2);
        assert_eq!((column.width, column.height), (1, 2));
        for (texel, expected) in column.texels.iter().zip([[0.8, 0.2, 0.], [0., 0.2, 0.8]]) {
            let color = texel.rgba.truncate();
            assert!((color - Vec3::from(expected)).abs().max_element() < 1e-6);
        }
    }

    #[test]
    fn white_stays_white_at_every_size() {
        for (side, holes) in (1..40).flat_map(|side| [(side, false), (side, true)]) {
            let white = vec![[255; 4]; (side * side) as usize];
            let material = Material {
                cutoff: holes.then_some(0.5),
                ..Default::default()
            };
            let m = convert(vec![image(side, &white)], material, side / 2 + 1);
            for texel in m.texels {
                assert_eq!(texel.rgba, Vec4::ONE, "{side}");
            }
        }
    }

    #[test]
    fn square_pixels_stay_square_when_stretched() {
        let images = vec![
            image(2, &[[255; 4], [0; 4]]),
            image(4, &[[128, 128, 255, 255]; 4]),
        ];
        let material = Material {
            smooth: false,
            cutoff: Some(0.5),
            ..Default::default()
        };
        let m = convert(images, material, 64);
        let opacity: Vec<_> = m.texels.iter().map(|t| t.rgba.w).collect();
        assert_eq!(opacity, [1., 1., 0., 0.]);
    }

    #[test]
    fn maps_of_different_sizes_line_up() {
        let images = vec![
            image(1, &[[255; 4]]),
            image(2, &[[255, 128, 255, 255], [0, 128, 255, 255]]),
        ];
        let material = Material {
            normal_scale: 0.5,
            ..Default::default()
        };
        let m = convert(images, material, 64);
        assert_eq!((m.width, m.height), (2, 1));
        assert_eq!(m.texels[1].rgba, Vec4::ONE);
        assert_eq!([0, 1].map(|i| m.texels[i].normal.x), [0.5, -0.5]);
        assert_eq!(m.texels[0].normal.z, 1.);
    }
}

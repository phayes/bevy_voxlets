//! Combines a material's colour and normal maps for voxel baking.
use crate::voxels::bake::{Texel, Wrap};
use crate::{Image, Material, SourceModel};
use anyhow::{Context, Result, ensure};
use glam::{IVec2, UVec2, Vec2, Vec3, Vec4};

/// Linear pixel values in rows from top to bottom.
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

    /// Halves each dimension down to a minimum of one pixel. Set `holes` to weight colours
    /// by opacity so transparent pixels don't darken cut-out edges.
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

    /// Samples the centre of output pixel `at` in an image of `size` pixels.
    /// With `smooth`, blend the four nearest source pixels.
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

/// Integer weights for three neighbouring pixels and the sum of those weights.
struct Shares([u32; 3], u32);

/// Weights for output pixel `at` after halving a row or column of `size` pixels.
/// For odd lengths, adjacent outputs share source pixels so neither end gets cropped.
fn shares(at: u32, size: u32) -> Shares {
    let half = size / 2;
    match size {
        1 => Shares([1, 0, 0], 1),
        _ if size.is_multiple_of(2) => Shares([1, 1, 0], 2),
        _ => Shares([half - at, half, at + 1], size),
    }
}

impl Shares {
    /// Divide after summing so fully opaque pixels still pass an opacity cutoff of one.
    fn average(&self, values: [Vec4; 3]) -> Vec4 {
        let parts = self.0.iter().zip(values);
        parts.map(|(&n, v)| n as f32 * v).sum::<Vec4>() / self.1 as f32
    }
}

impl SourceModel {
    /// Converts the material at index `material` for voxel baking. Pass a positive limit
    /// in pixels per side. Each map is halved until it fits, then both maps are stretched
    /// as needed to match the greater width and height.
    ///
    /// Returns an error for a zero limit or a missing or invalid material or image.
    pub fn bake_material(
        &self,
        material: usize,
        limit: u32,
    ) -> Result<crate::voxels::bake::Material> {
        let materials = &self.scene.materials;
        let material = materials.get(material).context("missing material")?;
        let Material {
            color,
            color_texture,
            normal_texture,
            normal_scale,
            cutoff,
            double_sided,
            smooth,
            wrap,
            ..
        } = material;
        ensure!(limit > 0, "the texture size limit must be positive");
        material.check()?;

        // Decode colour in linear space and normals as signed vectors.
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

        // A material without maps needs just one texel.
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
                // Clamp white to one in case averaging rounded it up.
                Texel::new(rgba.min(Vec4::ONE) * *color, normal.truncate())
            })
            .collect();
        Ok(crate::voxels::bake::Material {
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

    /// Uses the first image for colour and the second, if present, for normals.
    fn convert(
        images: Vec<Image>,
        material: Material,
        limit: u32,
    ) -> crate::voxels::bake::Material {
        let mut model = SourceModel {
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
        // An sRGB value of 188 converts to just over 0.5 in linear space.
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
        // Shrink a 3×1 row, then a 1×5 column whose middle pixel contributes to both outputs.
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

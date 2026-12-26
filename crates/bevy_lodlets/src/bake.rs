//! Converts Bevy's meshes and images for the voxel baker. Their data
//! must still be in main memory. Images must be uncompressed RGBA.
use anyhow::{Context, Result, bail, ensure};
use bevy::{
    mesh::{Mesh as BevyMesh, PrimitiveTopology, VertexAttributeValues as Attr},
    prelude::{Image, Vec2, Vec3, Vec4},
};
use lodlets::bake::{Material, Mesh, Texel, Vertex, Wrap};
use wgpu::{TextureDimension, TextureFormat};

/// Copy one triangle primitive before Bevy discards its main-world mesh data.
/// Pass the material's index in `Source::materials`. The conversion keeps vertex RGB
/// values and ignores vertex opacity.
pub fn mesh(input: &BevyMesh, material: usize) -> Result<Mesh> {
    ensure!(
        input.primitive_topology() == PrimitiveTopology::TriangleList,
        "expected triangle list"
    );
    let Attr::Float32x3(p) = input.try_attribute(BevyMesh::ATTRIBUTE_POSITION)? else {
        bail!("expected float3 positions")
    };
    let uv = match input.try_attribute_option(BevyMesh::ATTRIBUTE_UV_0)? {
        Some(Attr::Float32x2(v)) if v.len() == p.len() => Some(v),
        None => None,
        _ => bail!("invalid UV0"),
    };
    let normal = match input.try_attribute_option(BevyMesh::ATTRIBUTE_NORMAL)? {
        Some(Attr::Float32x3(v)) if v.len() == p.len() => Some(v),
        None => None,
        _ => bail!("invalid normals"),
    };
    let tangent = match input.try_attribute_option(BevyMesh::ATTRIBUTE_TANGENT)? {
        Some(Attr::Float32x4(v)) if v.len() == p.len() => Some(v),
        None => None,
        _ => bail!("invalid tangents"),
    };
    let colors = match input.try_attribute_option(BevyMesh::ATTRIBUTE_COLOR)? {
        Some(Attr::Float32x4(v)) if v.len() == p.len() => &v[..],
        None => &[],
        _ => bail!("invalid vertex colours"),
    };
    let vertices = p
        .iter()
        .enumerate()
        .map(|(i, &position)| Vertex {
            position: position.into(),
            uv: uv.map_or(Vec2::ZERO, |v| v[i].into()),
            normal: normal.map_or(Vec3::ZERO, |v| v[i].into()),
            tangent: tangent.map_or(Vec4::ZERO, |v| v[i].into()),
        })
        .collect();
    let indices: Vec<u32> = match input.try_indices_option()? {
        Some(ids) => ids.iter().map(|id| id as u32).collect(),
        None => (0..u32::try_from(p.len())?).collect(),
    };
    ensure!(
        !indices.is_empty()
            && indices.len().is_multiple_of(3)
            && indices.iter().all(|&i| (i as usize) < p.len()),
        "invalid triangles"
    );
    Ok(Mesh {
        material,
        vertices,
        colors: colors
            .iter()
            .map(|&[r, g, b, _]| [r, g, b].into())
            .collect(),
        faces: indices.as_chunks::<3>().0.to_vec(),
    })
}

/// Decode an explicit mip level for an alpha-tested primitive.
/// A cutoff of zero also works for opaque textured surfaces. Image data must be tightly packed RGBA8.
/// Supply a linear tangent-space normal map and a linear or sRGB base map.
pub fn card(
    base: &Image,
    normal: Option<&Image>,
    mip: u32,
    cutoff: f32,
    bilinear: bool,
    double_sided: bool,
) -> Result<Material> {
    fn pixels(img: &Image, mip: u32) -> Result<(u32, u32, &[[u8; 4]])> {
        let d = &img.texture_descriptor;
        ensure!(
            d.dimension == TextureDimension::D2
                && d.size.depth_or_array_layers == 1
                && matches!(
                    d.format,
                    TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb
                )
                && mip < d.mip_level_count
                && mip < 32,
            "expected a 2D RGBA8 mip"
        );
        let mut data = img.data.as_deref().context("image requires CPU pixels")?;
        let mut w = d.size.width;
        let mut h = d.size.height;
        for _ in 0..mip {
            let bytes = usize::try_from(u64::from(w) * u64::from(h))?
                .checked_mul(4)
                .context("mip too large")?;
            data = data.get(bytes..).context("missing mip pixels")?;
            w = (w / 2).max(1);
            h = (h / 2).max(1);
        }
        let values = data
            .as_chunks::<4>()
            .0
            .get(..usize::try_from(u64::from(w) * u64::from(h))?)
            .context("truncated image")?;
        Ok((w, h, values))
    }
    let (width, height, rgba) = pixels(base, mip)?;
    let normals = normal
        .map(|img| -> Result<_> {
            ensure!(
                img.texture_descriptor.format == TextureFormat::Rgba8Unorm,
                "normal map must be linear"
            );
            let (w, h, data) = pixels(img, mip)?;
            ensure!((w, h) == (width, height), "normal map dimensions differ");
            Ok(data)
        })
        .transpose()?;
    let srgb = base.texture_descriptor.format == TextureFormat::Rgba8UnormSrgb;
    let linear = |v: u8| {
        let x = v as f32 / 255.;
        if !srgb {
            x
        } else if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    };
    let texels = rgba
        .iter()
        .enumerate()
        .map(|(i, &[r, g, b, a])| {
            let n = normals.map_or(Vec3::ZERO, |values| {
                let [x, y, z, _] = values[i];
                Vec3::new(x as f32, y as f32, z as f32) / 127.5 - 1.
            });
            Texel::new(
                Vec4::new(linear(r), linear(g), linear(b), a as f32 / 255.),
                n,
            )
        })
        .collect();
    ensure!((0.0..=1.).contains(&cutoff), "invalid alpha cutoff");
    Ok(Material {
        width,
        height,
        texels,
        cutoff,
        bilinear,
        double_sided,
        wrap: [Wrap::Clamp; 2],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imports_bevy_mesh_and_linear_alpha() {
        let plane = BevyMesh::from(bevy::prelude::Rectangle::new(1., 1.));
        let m = mesh(&plane, 3).unwrap();
        assert_eq!(m.material, 3);
        assert_eq!(m.faces.len(), 2);
        assert!(m.vertices.iter().any(|v| v.uv == Vec2::ONE));
        let mut img = Image::default();
        img.texture_descriptor.format = TextureFormat::Rgba8UnormSrgb;
        img.data = Some(vec![128, 0, 0, 120]);
        let material = card(&img, None, 0, 0.43, false, true).unwrap();
        assert!((material.texels[0].rgba.x - 0.21586).abs() < 0.0001);
        assert_eq!(material.texels[0].rgba.w, 120. / 255.);
        assert!(card(&img, None, 1, 0.5, false, true).is_err());
    }
}

//! Two self-contained sources shared by the handoff demo and the GPU regression.
use anyhow::Result;
use bevy::{mesh::VertexAttributeValues, prelude::*};
use bevy_lodlets::{Fit, Voxlet, VoxletAsset, VoxletFadeMaterial, VoxletHandoff, bake};

#[derive(Clone, Copy, Debug)]
pub enum Object {
    Rock,
    Leaves,
}

fn rock() -> (Mesh, StandardMaterial, bake::Material, Fit) {
    let mut mesh = Sphere::new(0.44).mesh().ico(2).unwrap();
    let VertexAttributeValues::Float32x3(points) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION).unwrap()
    else {
        unreachable!()
    };
    for [x, y, z] in points {
        *y = (*y * 0.77 + *x * 0.13 + (13. * *z + 8. * *x).sin() * 0.035).clamp(-0.26, 0.31);
        *x += 0.06 * (*z * 9.).sin();
    }
    mesh.duplicate_vertices();
    mesh.compute_normals();
    let color = Vec3::new(0.36, 0.24, 0.17);
    let base = StandardMaterial {
        base_color: Color::linear_rgb(color.x, color.y, color.z),
        perceptual_roughness: 0.82,
        ..default()
    };
    (mesh, base, bake::Material::opaque(color), Fit::Scalar)
}

fn leaves(images: &mut Assets<Image>) -> Result<(Mesh, StandardMaterial, bake::Material, Fit)> {
    const CUTOFF: f32 = 0.75;
    // A sprig on a card. The background is above 0.5 so substituting the
    // extension's pipeline cutoff for the base cutoff fills every gap.
    let mut pixels = Vec::new();
    for y in 0..64 {
        for x in 0..64 {
            let u = (x as f32 - 31.5).abs();
            let v = y as f32 + 0.5;
            let leaf = [17., 34., 51.]
                .iter()
                .any(|&row| ((u - 13.) / 12.).powi(2) + ((v - row + 0.54 * u) / 6.5).powi(2) < 1.);
            let covered = leaf || (u < 1.5 && v > 15.);
            pixels.extend([97, 163, 53, if covered { 255 } else { 144 }]);
        }
    }
    let image = Image::new(
        wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        wgpu::TextureDimension::D2,
        pixels,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        default(),
    );
    let material = bake::card(&image, None, 0, CUTOFF, true, true)?;
    let base = StandardMaterial {
        base_color_texture: Some(images.add(image)),
        alpha_mode: AlphaMode::Mask(CUTOFF),
        double_sided: true,
        cull_mode: None,
        perceptual_roughness: 0.82,
        ..default()
    };
    Ok((
        Rectangle::new(1., 1.).into(),
        base,
        material,
        Fit::Directional,
    ))
}

/// Bake the tiny source once and put both representations under one transform.
pub fn spawn(
    world: &mut World,
    object: Object,
    camera: Entity,
    pose: Transform,
) -> Result<(Entity, Entity)> {
    let (mesh, base, surface, fit) = match object {
        Object::Rock => rock(),
        Object::Leaves => leaves(&mut world.resource_mut())?,
    };
    let geometry = bake::mesh(&mesh, 0)?;
    let source = bake::Source::single(geometry.vertices, geometry.faces, surface);
    let field = source
        .prepare()?
        .bake(&[1. / 32., 1. / 16.], bake::Settings { fit, ..default() })?;
    let asset = world
        .resource_mut::<Assets<VoxletAsset>>()
        .add(VoxletAsset::from(field));
    let shape = world.resource_mut::<Assets<Mesh>>().add(mesh);
    let material = world
        .resource_mut::<Assets<VoxletFadeMaterial>>()
        .add(VoxletFadeMaterial { base, ..default() });
    let parent = world.spawn((pose, Visibility::Inherited)).id();
    let near = world
        .spawn((Mesh3d(shape), MeshMaterial3d(material), ChildOf(parent)))
        .id();
    let far = world
        .spawn((
            Voxlet::new(asset),
            VoxletHandoff::for_camera(camera, near).with_fade(0.5),
            ChildOf(parent),
        ))
        .id();
    Ok((parent, far))
}

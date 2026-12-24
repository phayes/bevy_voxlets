//! Geometry shared by the single-tree viewer and the forest replay.
use anyhow::{Context, Result, ensure};
use bevy::{
    asset::RenderAssetUsages,
    mesh::Indices,
    prelude::{Assets, Handle, Mesh, StandardMaterial, World, default},
};
use bevy_lodlets::VoxletFadeMaterial;

pub struct Primitive {
    pub mesh: Handle<Mesh>,
    pub wood: bool,
    pub triangles: usize,
}

pub fn leaves(w: &mut World, material: StandardMaterial) -> Handle<VoxletFadeMaterial> {
    w.resource_mut::<Assets<VoxletFadeMaterial>>()
        .add(VoxletFadeMaterial {
            base: StandardMaterial {
                double_sided: true,
                cull_mode: None,
                perceptual_roughness: 0.82,
                reflectance: 0.3,
                ..material
            },
            ..default()
        })
}

type CardAttributes = (Vec<[f32; 2]>, Vec<[f32; 4]>);

pub fn triangles(
    w: &mut World,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    card: Option<CardAttributes>,
) -> Result<Handle<Mesh>> {
    ensure!(
        !positions.is_empty()
            && positions.len() == normals.len()
            && !indices.is_empty()
            && indices.len().is_multiple_of(3)
            && indices.iter().all(|i| (*i as usize) < positions.len()),
        "bad triangle data"
    );
    let mut mesh = Mesh::new(
        wgpu::PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    if let Some((uv, t)) = card {
        ensure!(
            uv.len() == positions.len() && t.len() == positions.len(),
            "bad vertex attributes"
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, t);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_indices(Indices::U32(indices));
    Ok(w.resource_mut::<Assets<Mesh>>().add(mesh))
}

/// Keep mesh indices stable even when a whole fixture part is omitted.
pub fn primitives(
    w: &mut World,
    file: &gltf::Gltf,
    include: impl Fn(&str) -> bool,
) -> Result<Vec<Vec<Primitive>>> {
    let bytes = file.blob.as_deref().context("Expected GLB")?;
    let mut parts = vec![];
    for mesh in file.meshes() {
        let mut row = vec![];
        if !include(mesh.name().unwrap_or_default()) {
            parts.push(row);
            continue;
        }
        for p in mesh.primitives() {
            ensure!(
                p.mode() == gltf::mesh::Mode::Triangles,
                "expected RAMI triangles"
            );
            let wood = match p.material().name() {
                Some("Wood") => true,
                Some("Foliage") => false,
                _ => anyhow::bail!("Unrecognised RAMI material"),
            };
            let r = p.reader(|b| matches!(b.source(), gltf::buffer::Source::Bin).then_some(bytes));
            let pos = r.read_positions().context("positions")?.collect();
            let normal = r.read_normals().context("normals")?.collect();
            let idx: Vec<_> = r.read_indices().context("indices")?.into_u32().collect();
            let count = idx.len() / 3;
            row.push(Primitive {
                mesh: triangles(w, pos, normal, idx, None)?,
                wood,
                triangles: count,
            });
        }
        parts.push(row);
    }
    Ok(parts)
}

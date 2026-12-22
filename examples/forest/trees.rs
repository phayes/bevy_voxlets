use super::{Args, rami, stand::layout, sway};
use anyhow::{Context, Result, ensure};
use bevy::prelude::{
    Assets, ChildOf, Color, Entity, Handle, Mat4, Mesh, Mesh3d, MeshMaterial3d, Quat,
    StandardMaterial, Transform, Vec3, Vec4, World, default,
};
use bevy_voxlets::*;
use std::fs;

struct Species {
    field: Handle<VoxletAsset>,
    wood: Vec<Handle<Mesh>>,
    leaves: Option<Handle<Mesh>>,
    local: Transform,
    lo: Vec3,
    hi: Vec3,
}
fn species(w: &mut World, a: &Args, pine: bool) -> Result<Species> {
    let (name, key) = if pine {
        ("pine", "PISY5")
    } else {
        ("linden", "TICO5")
    };
    let path = a.bakes.join(format!("{name}.voxlets"));
    let data = Voxels::decode(&fs::read(&path).with_context(|| {
        format!(
            "Prepare {} with tools/quality/forest.sh bake",
            path.display()
        )
    })?)?;
    let grid = data.levels()[0].grid();
    ensure!(
        (grid.edge - 0.05).abs() < 0.0001,
        "Expected a 5 cm {name} bake"
    );
    let field = w
        .resource_mut::<Assets<VoxletAsset>>()
        .add(VoxletAsset::from(data));
    let file = gltf::Gltf::open(a.root.join(format!("assets/local/rami/{key}.glb")))?;
    // The fixture stores one axis conversion at the root. Use the original
    // bark, omitting leaf stalks and the individual pine shoot twigs.
    let root = file
        .scenes()
        .next()
        .context("missing RAMI scene")?
        .nodes()
        .next()
        .context("missing root")?;
    let (t, q, s) = root.transform().decomposed();
    let local = Transform {
        translation: t.into(),
        rotation: Quat::from_array(q).normalize(),
        scale: s.into(),
    };
    let mut wood = vec![];
    let mut leaves = None;
    let parts = rami::primitives(w, &file, |n| {
        matches!(n, "Wood" | "Leaves" | "Stem" | "Branches")
    })?;
    for node in root.children() {
        let Some(mesh) = node.mesh() else { continue };
        ensure!(Mat4::from_cols_array_2d(&node.transform().matrix()) == Mat4::IDENTITY);
        for p in &parts[mesh.index()] {
            if p.wood {
                wood.push(p.mesh.clone());
            } else {
                leaves = Some(p.mesh.clone());
            }
        }
    }
    ensure!(
        !wood.is_empty() && leaves.is_some() != pine,
        "unrecognised RAMI fixture"
    );
    Ok(Species {
        field,
        wood,
        leaves,
        local,
        lo: grid.lower,
        hi: grid.upper(),
    })
}

pub struct Tree {
    pub joint: Entity,
    pub vox: Entity,
    lo: Vec3,
    hi: Vec3,
}
impl Tree {
    // Count camera candidates, independently of occlusion and shadow eligibility.
    pub fn in_frustum(&self, clip: Mat4) -> bool {
        let mut outside = 63u8;
        for x in [self.lo.x, self.hi.x] {
            for y in [self.lo.y, self.hi.y] {
                for z in [self.lo.z, self.hi.z] {
                    let p = clip * Vec4::new(x, y, z, 1.);
                    outside &= u8::from(p.x < -p.w)
                        | (u8::from(p.x > p.w) << 1)
                        | (u8::from(p.y < -p.w) << 2)
                        | (u8::from(p.y > p.w) << 3)
                        | (u8::from(p.z < 0.) << 4)
                        | (u8::from(p.z > p.w) << 5);
                }
            }
        }
        outside == 0
    }
}
pub fn spawn(w: &mut World, a: &Args, camera: Entity) -> Result<Vec<Tree>> {
    let linden = species(w, a, false)?;
    let pine = species(w, a, true)?;
    let leaves = rami::leaves(
        w,
        StandardMaterial {
            base_color: Color::linear_rgb(0.105, 0.32, 0.045),
            ..default()
        },
    );
    let bark = w
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(0.39, 0.29, 0.205),
            perceptual_roughness: 0.93,
            cull_mode: None,
            double_sided: true,
            ..default()
        });
    let mut trees = vec![];
    let mut pines = 0;
    for (i, point) in layout().into_iter().enumerate() {
        let specimen = if point.pine {
            pines += 1;
            &pine
        } else {
            &linden
        };
        let placement = point.transform();
        let (joint, tip) = sway::spawn(w, placement);
        let mut vox = Voxlet::new(specimen.field.clone());
        vox.seed = Some(101 + i as u32);
        let id = w.spawn((vox, ChildOf(tip))).id();
        if let Some(mesh) = &specimen.leaves {
            let near = w
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(leaves.clone()),
                    specimen.local,
                    ChildOf(tip),
                ))
                .id();
            w.entity_mut(id)
                .insert(VoxletHandoff::for_camera(camera, near).with_fade(0.5));
        }
        for mesh in &specimen.wood {
            w.spawn((
                Mesh3d(mesh.clone()),
                MeshMaterial3d(bark.clone()),
                specimen.local,
                ChildOf(tip),
            ));
        }
        trees.push(Tree {
            joint,
            vox: id,
            lo: specimen.lo,
            hi: specimen.hi,
        });
    }
    println!(
        "{} lindens, {pines} distant Scots pines",
        trees.len() - pines
    );
    Ok(trees)
}

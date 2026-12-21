use super::{
    Args, rami, sway,
    terrain::{Sequence, height, trail},
};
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
        .add(a.experiment.asset(&path, data)?);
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
struct Placement {
    x: f32,
    s: f32,
    scale: f32,
    pine: bool,
    yaw: f32,
}

fn layout() -> Vec<Placement> {
    let mut trees = vec![];
    let mut rng = Sequence::new(231877);
    // Jittered cross-slope transects leave an open strip for the trail.
    for (row, n) in [3, 5, 6, 6, 6, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17]
        .into_iter()
        .enumerate()
    {
        let depth = 5. + row as f32 * 8.4;
        for i in 0..n {
            let s = depth + 5.6 * (rng.next() - 0.5);
            let mut x = (i as f32 - 0.5 * (n - 1) as f32 + 0.74 * (rng.next() - 0.5)) * 7.35;
            if s < 40. && (x - trail(s)).abs() < 3.7 {
                x = trail(s) + if row % 2 == 0 { 4.1 } else { -4.1 };
            }
            let pine = s > 82. && rng.next() < 0.68;
            let scale = if pine {
                0.88 + 0.26 * rng.next()
            } else {
                0.69 + 0.36 * rng.next()
            };
            trees.push(Placement {
                x,
                s,
                scale,
                pine,
                yaw: rng.next() * std::f32::consts::TAU,
            });
        }
    }
    trees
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
        let Placement {
            x,
            s,
            scale,
            pine: is_pine,
            yaw,
        } = point;
        let specimen = if is_pine {
            pines += 1;
            &pine
        } else {
            &linden
        };
        // Vary crown width through the same affine transform as the wood.
        let spread = 1.21 + 0.19 * (yaw * 5.).cos();
        let placement = Transform::from_xyz(x, height(x, s) - 0.32, -s)
            .with_rotation(Quat::from_rotation_y(yaw))
            .with_scale(Vec3::new(spread, 1., spread) * scale);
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
                .insert(NearFoliage::for_camera(camera, near).with_fade(0.5));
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pine_line_stays_distant() {
        let stand = layout();
        assert!(stand.iter().any(|p| p.pine));
        assert!(stand.iter().any(|p| !p.pine && p.s < 12.));
        assert!(stand.iter().filter(|p| p.pine).all(|p| p.s > 82.));
    }
}

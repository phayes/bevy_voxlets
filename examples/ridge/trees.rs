//! Store each RAMI mesh once. The GLB's two transforms per pine shoot
//! stay separate in Bevy and compose to the same affine map in the bake.
use super::*;
use bevy_voxlets::bake;
use std::{fs, path::Path};

struct Branch {
    local: Transform,
    mesh: Option<usize>,
    children: Vec<Branch>,
}
impl Branch {
    fn load(node: gltf::Node) -> Self {
        let (t, q, s) = node.transform().decomposed();
        Self {
            local: Transform {
                translation: t.into(),
                rotation: Quat::from_array(q).normalize(),
                scale: s.into(),
            },
            mesh: node.mesh().map(|m| m.index()),
            children: node.children().map(Self::load).collect(),
        }
    }
    fn collect(&self, parent: Mat4, parts: &[Vec<usize>], out: &mut Vec<bake::Placement>) {
        let transform = parent * self.local.to_matrix();
        if let Some(i) = self.mesh {
            out.extend(
                parts[i]
                    .iter()
                    .map(|&mesh| bake::Placement { mesh, transform }),
            );
        }
        for child in &self.children {
            child.collect(transform, parts, out);
        }
    }
    fn attach(&self, w: &mut World, parent: Entity, model: &Model) {
        let id = w
            .spawn((self.local, Visibility::Inherited, ChildOf(parent)))
            .id();
        if let Some(i) = self.mesh {
            for part in &model.parts[i] {
                let material = if part.wood { &model.wood } else { &model.green };
                w.spawn((
                    Mesh3d(part.mesh.clone()),
                    MeshMaterial3d(material.clone()),
                    ChildOf(id),
                ));
            }
        }
        for child in &self.children {
            child.attach(w, id, model);
        }
    }
}

#[derive(Resource)]
struct Model {
    parts: Vec<Vec<rami::Primitive>>,
    root: Branch,
    wood: Handle<VoxletFadeMaterial>,
    green: Handle<VoxletFadeMaterial>,
    field: Handle<VoxletAsset>,
}
fn model(w: &mut World, root: &Path, fields: &mut fields::Fields, pine: bool) -> Result<Model> {
    let (name, file) = if pine {
        ("pine", "PISY5.glb")
    } else {
        ("linden", "TICO5.glb")
    };
    let path = root.join("assets/local/rami").join(file);
    let bytes = fs::read(&path).map_err(|e| {
        anyhow::anyhow!("Prepare {} using docs/test-assets.md ({e})", path.display())
    })?;
    let file = gltf::Gltf::from_slice(&bytes)?;
    let scene = file
        .default_scene()
        .or_else(|| file.scenes().next())
        .ok_or_else(|| anyhow::anyhow!("no scene"))?;
    let root = Branch {
        local: Transform::IDENTITY,
        mesh: None,
        children: scene.nodes().map(Branch::load).collect(),
    };
    ensure!(!root.children.is_empty(), "empty RAMI scene");
    let parts = rami::primitives(w, &file, |_| true)?;
    let brown = Color::srgb(0.39, 0.29, 0.205);
    let leaf = if pine {
        Vec3::new(0.062, 0.21, 0.062)
    } else {
        Vec3::new(0.105, 0.32, 0.045)
    };
    let data = fields.get(name, &bytes, 0.05, || {
        let meshes = w.resource::<Assets<Mesh>>();
        let mut source = bake::Source {
            meshes: vec![],
            placements: vec![],
            materials: vec![
                bake::Material::opaque(leaf),
                bake::Material::opaque(brown.to_linear().to_vec3()),
            ],
        };
        let mut ids = Vec::new();
        for row in &parts {
            let mut sub = Vec::new();
            for p in row {
                sub.push(source.meshes.len());
                source.meshes.push(bake::mesh(
                    meshes
                        .get(&p.mesh)
                        .ok_or_else(|| anyhow::anyhow!("mesh unavailable"))?,
                    usize::from(p.wood),
                )?);
            }
            ids.push(sub);
        }
        root.collect(Mat4::IDENTITY, &ids, &mut source.placements);
        Ok(source)
    })?;
    let data = fields::shell(data, Some(brown))?;
    Ok(Model {
        parts,
        root,
        field: w.resource_mut::<Assets<VoxletAsset>>().add(data),
        wood: fields::material(w, brown),
        green: fields::material(w, Color::linear_rgb(leaf.x, leaf.y, leaf.z)),
    })
}

#[derive(Component)]
struct Pine {
    resident: bool,
}

// The ridge walk never reaches the pine stand. Free flight can, so only
// instantiate its 2,499 shoot hierarchies around the visitor.
pub fn nearby(w: &mut World, eye: Vec3, only_voxels: bool) {
    let mut changes = vec![];
    for (id, p, base, pair) in w
        .query::<(Entity, &Pine, &TreeBase, &VoxletHandoff)>()
        .iter(w)
    {
        let offset = eye - base.0;
        let distance = offset.xz().length();
        let nearby = distance < if p.resident { 10. } else { 8. };
        let required = nearby && (-8. ..35.).contains(&offset.y);
        if required != p.resident && (!required || !only_voxels) {
            changes.push((id, pair.near, required));
        }
    }
    for (id, near, required) in changes {
        if required {
            w.resource_scope(|w, model: Mut<Model>| model.root.attach(w, near, &model));
        } else {
            w.entity_mut(near).despawn_related::<Children>();
        }
        w.get_mut::<Pine>(id).unwrap().resident = required;
    }
}

pub fn spawn(
    w: &mut World,
    camera: Entity,
    root: &Path,
    fields: &mut fields::Fields,
    layout: Vec<stand::Placement>,
) -> Result<Vec<Entity>> {
    let linden = model(w, root, fields, false)?;
    let pine = model(w, root, fields, true)?;
    let mut joints = Vec::new();
    for (index, point) in layout.into_iter().enumerate() {
        let (model, kind) = if point.pine {
            (&pine, Kind::Pine)
        } else {
            (&linden, Kind::Linden)
        };
        let placement = point.transform();
        let (joint, tip) = sway::spawn(w, placement);
        joints.push(joint);
        let near = w
            .spawn((Transform::IDENTITY, Visibility::Inherited, ChildOf(tip)))
            .id();
        let id = fields::pair(w, camera, kind, near, model.field.clone());
        w.entity_mut(id).insert((
            ChildOf(tip),
            TreeBase(placement.translation),
            super::PlacedTree { index, placement },
        ));
        if point.pine {
            w.entity_mut(id).insert(Pine { resident: false });
            w.get_mut::<VoxletHandoff>(id).unwrap().mode = VoxletHandoffMode::Voxels;
        } else {
            model.root.attach(w, near, model);
        }
    }
    w.insert_resource(pine);
    Ok(joints)
}

#[derive(Component)]
struct TreeBase(Vec3);

// A point behind the camera has no finite projected diameter. Leave
// distant off-camera casters on their shared field instead of drawing
// millions of triangles into the light views.
pub fn distant(w: &mut World, pose: Transform) {
    for (base, pine, mut pair) in w
        .query::<(&TreeBase, Option<&Pine>, &mut VoxletHandoff)>()
        .iter_mut(w)
    {
        let offset = base.0 - pose.translation;
        let depth = offset.dot(*pose.forward());
        if let Some(pine) = pine {
            // At grazing angles projected sizes grow rapidly. Let the
            // transition finish before releasing the heavy shoot hierarchy.
            let distance = offset.xz().length();
            if !pine.resident || distance >= 8. || (depth < -1. && distance > 4.) {
                pair.mode = VoxletHandoffMode::Voxels;
            } else if distance > 5. {
                let t = (distance - 5.) / 3.;
                pair.switch_pixels /= 1. - t * t;
                pair.fade_pixels = pair.switch_pixels * 0.42;
            }
        } else if depth < -4. && offset.length() > 10. {
            pair.mode = VoxletHandoffMode::Voxels;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shoot_preserves_both_materials_and_its_full_affine_transform() {
        let parent = Transform::from_scale(Vec3::new(1.2, 0.86, 1.4));
        let tip = Transform::from_rotation(Quat::from_rotation_y(0.38));
        let root = Branch {
            local: parent,
            mesh: None,
            children: vec![Branch {
                local: tip,
                mesh: Some(0),
                children: vec![],
            }],
        };
        let mut baked = vec![];
        root.collect(Mat4::IDENTITY, &[vec![0, 1]], &mut baked);
        assert_eq!(baked.len(), 2);
        for (id, part) in baked.iter().enumerate() {
            assert_eq!(part.mesh, id);
            assert_eq!(part.transform, parent.to_matrix() * tip.to_matrix());
        }

        let mut app = App::new();
        app.add_plugins(TransformPlugin);
        let w = app.world_mut();
        let near = w.spawn(Transform::IDENTITY).id();
        let camera = w.spawn_empty().id();
        w.spawn((
            TreeBase(Vec3::ZERO),
            Pine { resident: false },
            VoxletHandoff::for_camera(camera, near),
        ));
        let parts = [true, false].map(|wood| rami::Primitive {
            wood,
            mesh: default(),
            triangles: 1,
        });
        w.insert_resource(Model {
            parts: vec![parts.into()],
            root,
            wood: default(),
            green: default(),
            field: default(),
        });
        nearby(w, Vec3::ZERO, true);
        assert!(w.get::<Children>(near).is_none());
        nearby(w, Vec3::ZERO, false);
        app.update();
        let w = app.world_mut();
        let draws: Vec<_> = w
            .query_filtered::<&GlobalTransform, With<Mesh3d>>()
            .iter(w)
            .collect();
        assert_eq!(draws.len(), 2);
        for draw in draws {
            assert!(draw.to_matrix().abs_diff_eq(baked[0].transform, 1e-6));
        }
        nearby(w, Vec3::X * 20., false);
        assert_eq!(w.query::<&Mesh3d>().iter(w).count(), 0);
    }
}

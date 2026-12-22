//! Exercise the real mesh, bake and material extension with no downloaded fixtures.
use super::*;
use bevy::mesh::MeshTag;
use objects::Object;

pub(super) fn verify(app: &mut App, camera: Entity, probe: &Probe) -> Result<()> {
    let d = app.world().resource::<RenderDevice>().clone();
    let read = || probe.raw(d.wgpu_device());
    for object in [Object::Rock, Object::Leaves] {
        let (parent, far) = objects::spawn(app.world_mut(), object, camera, Transform::IDENTITY)?;
        let near = app.world().get::<VoxletHandoff>(far).unwrap().near;
        app.world_mut().get_mut::<Voxlet>(far).unwrap().seed = Some(73);
        app.world_mut().get_mut::<VoxletHandoff>(far).unwrap().mode = VoxletHandoffMode::Mesh;
        for _ in 0..8 {
            app.update();
        }
        let mesh = read()?;
        let covered = mesh.iter().filter(|p| p[0] != 0).count();
        ensure!(
            (2000..12000).contains(&covered),
            "{object:?} missing or filled silhouette ({covered})"
        );
        ensure!(mesh.iter().any(|p| p[4] != 0), "{object:?} no mesh shadow");
        app.world_mut().get_mut::<VoxletHandoff>(far).unwrap().mode = VoxletHandoffMode::Voxels;
        app.update();
        let voxels = read()?;
        ensure!(
            voxels.iter().any(|p| p[0] != 0) && voxels.iter().any(|p| p[4] != 0),
            "{object:?} empty voxel endpoint"
        );
        let midpoint = app
            .world()
            .get::<VoxletHandoff>(far)
            .unwrap()
            .projected_voxel_pixels()
            .unwrap();
        for offset in [-0.125, 0., 0.125, 0.] {
            {
                let mut pair = app.world_mut().get_mut::<VoxletHandoff>(far).unwrap();
                pair.mode = VoxletHandoffMode::Auto;
                pair.switch_pixels = midpoint + offset;
            }
            app.update();
            let tag = app.world().get::<MeshTag>(near).unwrap().value;
            ensure!((1..65535).contains(&(tag >> 16)), "missing transition");
            let mut samples = [[0; 2]; 2];
            for (i, p) in read()?.iter().enumerate() {
                let side = usize::from(owns(i as u32, tag, 0));
                let expected = [mesh[i], voxels[i]][side];
                ensure!(
                    *p == expected,
                    "{object:?} incorrect camera or cascade sample at {i}: {p:?} vs {expected:?}"
                );
                samples[0][side] += usize::from(mesh[i][0] != voxels[i][0]);
                samples[1][side] += usize::from(mesh[i][4] != voxels[i][4]);
            }
            ensure!(
                samples.iter().flatten().all(|&n| n > 0),
                "{object:?} untested endpoint {samples:?}"
            );
        }
        // Retain the handle and pause with no CPU field during the fade.
        let id = app.world().get::<Voxlet>(far).unwrap().asset.id();
        let field = app
            .world_mut()
            .resource_mut::<Assets<VoxletAsset>>()
            .remove(id)
            .unwrap();
        for _ in 0..3 {
            app.update();
            ensure!(
                read()? == mesh
                    && app.world().get::<MeshTag>(near).is_none()
                    && app
                        .sub_app(RenderApp)
                        .world()
                        .resource::<VoxletStats>()
                        .unloaded_instances
                        == 0,
                "{object:?} did not recover full mesh coverage while waiting"
            );
        }
        app.world_mut()
            .resource_mut::<Assets<VoxletAsset>>()
            .insert(id, field)?;
        app.update();
        let tag = app.world().get::<MeshTag>(near).unwrap().value;
        for (i, p) in read()?.iter().enumerate() {
            ensure!(
                *p == [mesh[i], voxels[i]][usize::from(owns(i as u32, tag, 0))],
                "{object:?} reload broke complementary samples at {i}"
            );
        }
        // Replace the material in mid-fade. A plain StandardMaterial must
        // both force a hard switch and reproduce the unfaded depth masks.
        let handle = app
            .world()
            .get::<MeshMaterial3d<VoxletFadeMaterial>>(near)
            .unwrap()
            .0
            .clone();
        let base = app
            .world()
            .resource::<Assets<VoxletFadeMaterial>>()
            .get(&handle)
            .unwrap()
            .base
            .clone();
        let plain = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(base);
        app.world_mut()
            .entity_mut(near)
            .remove::<MeshMaterial3d<VoxletFadeMaterial>>()
            .insert(MeshMaterial3d(plain));
        for _ in 0..4 {
            app.update();
        }
        ensure!(
            app.world().get::<VoxletHandoff>(far).unwrap().voxel_share() == 0.,
            "plain mesh failed to take ownership"
        );
        for (i, p) in read()?.iter().enumerate() {
            ensure!(
                p[0] == mesh[i][0] && p[4] == mesh[i][4],
                "{object:?} extension changed standard coverage at {i}"
            );
        }
        // Restoring the extension at the all-mesh endpoint must not revive
        // the old partial fade tag, even before the next transition.
        app.world_mut().get_mut::<VoxletHandoff>(far).unwrap().mode = VoxletHandoffMode::Mesh;
        app.world_mut()
            .entity_mut(near)
            .remove::<MeshMaterial3d<StandardMaterial>>()
            .insert(MeshMaterial3d(handle));
        for _ in 0..4 {
            app.update();
        }
        ensure!(
            read()? == mesh,
            "{object:?} restored extension retained a stale mask"
        );
        app.world_mut().despawn(parent);
        app.update();
        println!(
            "{object:?} matches StandardMaterial and both endpoints in camera and cascade through reversal."
        );
    }
    Ok(())
}

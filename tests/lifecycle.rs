//! Drive the real plugin and asset server without a window or render device.
use bevy::{
    camera::RenderTargetInfo,
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    mesh::MeshTag,
    prelude::*,
};
use bevy_voxlets::*;
use std::{
    fs,
    path::PathBuf,
    time::{Duration, Instant},
};

fn field(edge: f32) -> VoxletAsset {
    let g = Grid {
        dims: UVec3::splat(4),
        edge,
        lower: Vec3::ZERO,
    };
    let cell = [0xff00, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0];
    let l = Level::pack(g, Fit::Scalar, [(0, cell)]).unwrap();
    Voxels::exact([0; 16], vec![l]).unwrap().into()
}

fn scene(asset_plugin: AssetPlugin) -> (App, Entity, Entity, Entity) {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, asset_plugin, VoxletsPlugin));
    app.finish();
    app.cleanup();
    let world = app.world_mut();
    let mut cam = Camera::default();
    cam.computed.target_info = Some(RenderTargetInfo {
        physical_size: UVec2::splat(64),
        ..default()
    });
    cam.computed.clip_from_view = Mat4::IDENTITY;
    let camera = world
        .spawn((
            Camera3d::default(),
            cam,
            Msaa::Off,
            DepthPrepass,
            NormalPrepass,
            MotionVectorPrepass,
            DeferredPrepass,
        ))
        .id();
    let near = world.spawn(Visibility::Visible).id();
    let leaf = world
        .spawn((
            Mesh3d::default(),
            MeshMaterial3d::<VoxletFadeMaterial>::default(),
            ChildOf(near),
        ))
        .id();
    let asset = world
        .resource_mut::<Assets<VoxletAsset>>()
        .add(field(1. / 32.));
    let far = world
        .spawn((
            Voxlet::new(asset),
            VoxletHandoff::for_camera(camera, near).with_fade(0.5),
        ))
        .id();
    (app, far, near, leaf)
}

fn fading(app: &App, far: Entity, leaf: Entity) {
    let share = app.world().get::<VoxletHandoff>(far).unwrap().voxel_share();
    assert!((share - 0.5).abs() < 1e-4);
    assert_eq!(app.world().get::<MeshTag>(leaf).unwrap().value >> 16, 32768);
}

#[test]
fn release_on_remove_or_despawn_at_both_endpoints_and_mid_fade() {
    for mode in [
        VoxletHandoffMode::Mesh,
        VoxletHandoffMode::Auto,
        VoxletHandoffMode::Voxels,
    ] {
        for op in 0..3 {
            let (mut app, far, near, leaf) = scene(default());
            app.world_mut().get_mut::<VoxletHandoff>(far).unwrap().mode = mode;
            app.update();
            if mode == VoxletHandoffMode::Auto {
                fading(&app, far, leaf);
            }
            assert_eq!(
                *app.world().get::<Visibility>(near).unwrap(),
                if mode == VoxletHandoffMode::Voxels {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                }
            );
            let mut owner = app.world_mut().entity_mut(far);
            match op {
                0 => {
                    owner.remove::<VoxletHandoff>();
                }
                1 => {
                    owner.remove::<Voxlet>();
                }
                _ => owner.despawn(),
            }
            app.update();
            assert_eq!(
                *app.world().get::<Visibility>(near).unwrap(),
                Visibility::Visible
            );
            assert!(app.world().get::<MeshTag>(leaf).is_none());
        }
    }
}

#[test]
fn moved_mesh_changed_root_and_replacement_owner_restore_original_state() {
    let (mut app, far, near, leaf) = scene(default());
    let other = app.world_mut().spawn(Visibility::Hidden).id();
    let original = MeshTag::new(0);
    app.world_mut().entity_mut(leaf).insert(original.clone());
    app.update();
    fading(&app, far, leaf);
    app.world_mut().entity_mut(leaf).insert(ChildOf(other));
    app.update();
    assert_eq!(app.world().get::<MeshTag>(leaf), Some(&original));
    app.world_mut().get_mut::<VoxletHandoff>(far).unwrap().near = other;
    app.update();
    fading(&app, far, leaf);
    assert_eq!(
        *app.world().get::<Visibility>(near).unwrap(),
        Visibility::Visible
    );
    let world = app.world_mut();
    let pair = world.entity_mut(far).take::<VoxletHandoff>().unwrap();
    let item = world.entity_mut(far).take::<Voxlet>().unwrap();
    let replacement = world.spawn((item, pair)).id();
    app.update();
    fading(&app, replacement, leaf);
    app.world_mut().despawn(replacement);
    app.update();
    assert_eq!(
        *app.world().get::<Visibility>(other).unwrap(),
        Visibility::Hidden
    );
    assert_eq!(app.world().get::<MeshTag>(leaf), Some(&original));
}

struct Files(PathBuf);
impl Drop for Files {
    fn drop(&mut self) {
        for name in ["model.voxlets", "model.voxstream"] {
            let _ = fs::remove_file(self.0.join(name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}

fn wait(app: &mut App, ready: impl Fn(&World) -> bool) {
    let end = Instant::now() + Duration::from_secs(15);
    loop {
        app.update();
        if ready(app.world()) {
            break;
        }
        assert!(Instant::now() < end, "asset reload timed out");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn file_reload_rejects_corruption_and_recovers_on_the_same_handle() {
    reload("model.voxlets");
}

#[test]
fn streamed_file_reload_matches_the_ordinary_loader() {
    reload("model.voxstream");
}

fn reload(name: &'static str) {
    let path = std::env::temp_dir().join(format!(
        "voxlets-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&path).unwrap();
    let dir = Files(path);
    let (mut app, far, near, leaf) = scene(AssetPlugin {
        file_path: dir.0.to_str().unwrap().to_owned(),
        watch_for_changes_override: Some(false),
        ..default()
    });
    let path = name;
    let file = dir.0.join(path);
    let write = |edge| {
        let asset = field(edge);
        let out = fs::File::create(&file).unwrap();
        if path.ends_with("voxstream") {
            use voxlets_core::stream;
            stream::write(asset.data(), default(), |_| Ok(None), out).unwrap();
        } else {
            asset.data().write(out).unwrap()
        }
    };
    let server = app.world().resource::<AssetServer>().clone();
    write(1. / 32.);
    let asset: Handle<VoxletAsset> = server.load(path);
    let id = asset.id();
    app.world_mut().get_mut::<Voxlet>(far).unwrap().asset = asset;
    let edge = |w: &World| {
        w.get::<VoxletHandoff>(far)
            .unwrap()
            .projected_voxel_pixels()
    };
    wait(&mut app, |w| edge(w) == Some(1.));
    fading(&app, far, leaf);
    let assets = app.world().resource::<Assets<VoxletAsset>>();
    assert_eq!(
        assets.get(id).unwrap().decoded().is_none(),
        path.ends_with("voxstream")
    );
    // Bevy retains the last successful value when decoding a reload fails.
    fs::write(&file, b"VOXLETS\x03").unwrap();
    server.reload(path);
    wait(&mut app, |_| server.load_state(id).is_failed());
    fading(&app, far, leaf);
    app.world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .remove(id);
    for _ in 0..3 {
        app.update();
        assert_eq!(edge(app.world()), None);
        assert!(app.world().get::<MeshTag>(leaf).is_none());
        assert_eq!(
            *app.world().get::<Visibility>(near).unwrap(),
            Visibility::Inherited
        );
    }
    write(1. / 64.);
    server.reload(path);
    wait(&mut app, |w| edge(w) == Some(0.5));
    assert_eq!(
        *app.world().get::<Visibility>(near).unwrap(),
        Visibility::Hidden
    );
    write(1. / 32.);
    server.reload(path);
    wait(&mut app, |w| edge(w) == Some(1.));
    fading(&app, far, leaf);
    assert_eq!(app.world().get::<Voxlet>(far).unwrap().asset.id(), id);
}

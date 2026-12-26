//! Checks how global and per-camera quality settings affect models and far meshes.
use super::{
    far::{Look, cell_size, far_group, settle, view},
    *,
};
use bevy_lodlets::{CameraQuality, FarQuality, LodFarGroup, LodFarMember, LodQuality, ViewQuality};

const EDGES: &str = "voxlets: { edges: [0.025, 0.05, 0.1] }";
/// Far mesh cell width in world units.
const PITCH: f32 = 0.05;

/// Three rocks exercise the switch to voxels, the fade of a triangle-only model
/// and the switch to a far mesh.
struct Rocks {
    both: Entity,
    solid: Entity,
    far: Entity,
    group: Entity,
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = *check.app.world().resource::<LodDrawSettings>();
    let mut own = check.app.world_mut().resource_mut::<LodDrawSettings>();
    own.sampling = LodSampling::Instance;
    own.shadow_cache = ShadowCache::Auto;
    // Use the high preset as the reference image for each comparison.
    let quality = *check.app.world().resource::<LodQuality>();
    check.app.insert_resource(LodQuality::HIGH);

    let shot = shots().remove(1);
    check.look(&shot);
    let mut bake = |settings: &str| -> Result<_> {
        let settings = format!("{EDGES}\ndefaults: {{ {settings} }}");
        Ok(check.add(rock(12, false).bake_with(baker, &settings)?))
    };
    let assets = [
        bake("lod: [meshlets, voxlets], switch: 1")?,
        bake("lod: [meshlets], fade_out: 8")?,
        bake("lod: [voxlets]")?,
    ];
    let sooner = [
        // Partway through the change.
        bake("lod: [meshlets, voxlets], switch: 1.4")?,
        bake("lod: [meshlets], fade_out: 32")?,
    ];
    let rocks = spawn(check, &assets);
    counterparts(check, &shot, &rocks, &assets, &sooner)?;
    cameras(check, &shot)?;
    remade(check, &shot, &rocks)?;

    let world = check.app.world_mut();
    for entity in [rocks.both, rocks.solid, rocks.far, rocks.group] {
        world.despawn(entity);
    }
    world.insert_resource(settings);
    world.insert_resource(quality);
    check.app.update();
    Ok(())
}

fn spawn(check: &mut Check, assets: &[Handle<LodModelAsset>; 3]) -> Rocks {
    let world = check.app.world_mut();
    let group = world.spawn(far_group(PITCH, f32::INFINITY)).id();
    let places = [(-0.3, 0.45), (0., 0.3), (0.3, 0.45)];
    let mut rocks = assets.iter().zip(places).map(|(asset, (x, scale))| {
        let mut model = LodModel::new(asset.clone());
        model.seed = Some(0x5a17_93c1);
        let pose = Transform::from_xyz(x, 0., 0.).with_scale(Vec3::splat(scale));
        world.spawn((model, pose)).id()
    });
    let [both, solid, far] = std::array::from_fn(|_| rocks.next().unwrap());
    drop(rocks);
    world.entity_mut(far).insert(LodFarMember(group));
    Rocks {
        both,
        solid,
        far,
        group,
    }
}

/// Estimates the rock's lower and upper corners in world space.
fn bounds(check: &Check, rock: Entity) -> (Vec3, Vec3) {
    let place = check.app.world().get::<Transform>(rock).unwrap();
    let reach = 0.5 * place.scale;
    (place.translation - reach, place.translation + reach)
}

fn image(check: &mut Check, shot: &Shot) -> Result<Pixels> {
    settle(check)?;
    view(check, shot)
}

fn set(check: &mut Check, view: ViewQuality) {
    check.app.world_mut().resource_mut::<LodQuality>().view = view;
}

/// Checks that a global setting, a camera override and the equivalent `change` produce identical
/// images. Reversing each change must restore the original image.
fn same(
    check: &mut Check,
    shot: &Shot,
    name: &str,
    own: ViewQuality,
    change: impl FnOnce(&mut World),
    undo: impl FnOnce(&mut World),
) -> Result<()> {
    let camera = check.camera;
    let before = image(check, shot)?;
    set(check, own);
    let all = image(check, shot)?;
    set(check, ViewQuality::HIGH);
    ensure!(image(check, shot)? == before, "{name}: the change stayed");

    let mut entity = check.app.world_mut().entity_mut(camera);
    entity.insert(CameraQuality(own));
    let one = image(check, shot)?;
    check
        .app
        .world_mut()
        .entity_mut(camera)
        .remove::<CameraQuality>();
    ensure!(image(check, shot)? == before, "{name}: the camera kept it");

    change(check.app.world_mut());
    let other = image(check, shot)?;
    undo(check.app.world_mut());
    ensure!(
        image(check, shot)? == before,
        "{name}: the reference stayed"
    );

    let apart = |a: &Pixels, b: &Pixels| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let changed = apart(&all, &before);
    println!("  {name}: {changed} pixels changed");
    ensure!(changed > 100, "{name}: only {changed} pixels changed");
    ensure!(one == all, "{name}: {} for one camera", apart(&one, &all));
    ensure!(other == all, "{name}: {} differ", apart(&other, &all));
    Ok(())
}

/// The limits for shadows must do the same whatever the limits of the camera are, and leave its
/// view alone.
fn shadows(check: &mut Check, shot: &Shot) -> Result<()> {
    const HIGH: ViewQuality = ViewQuality::HIGH;
    const SCALE: f32 = 8.;
    let camera = check.camera;
    let before = image(check, shot)?;
    let own = ViewQuality {
        shadow_triangle_error: SCALE * HIGH.shadow_triangle_error,
        shadow_voxel_size: SCALE * HIGH.shadow_voxel_size,
        ..HIGH
    };
    set(check, own);
    let all = image(check, shot)?;
    let coarse = ViewQuality {
        triangle_error: SCALE * HIGH.triangle_error,
        voxel_size: SCALE * HIGH.voxel_size,
        ..own
    };
    set(check, coarse);
    let coarse = image(check, shot)?;
    set(check, HIGH);
    ensure!(image(check, shot)? == before, "shadows: the change stayed");

    let world = check.app.world_mut();
    world.entity_mut(camera).insert(CameraQuality(own));
    let one = image(check, shot)?;
    let world = check.app.world_mut();
    world.entity_mut(camera).remove::<CameraQuality>();
    ensure!(image(check, shot)? == before, "shadows: the camera kept it");

    let changed = all.iter().zip(&before).filter(|(a, b)| a[4] != b[4]);
    let changed = changed.count();
    println!("  shadows: {changed} pixels changed");
    ensure!(changed > 100, "shadows: only {changed} pixels changed");
    ensure!(one == all, "shadows: one camera looks different");
    for (i, pixel) in all.iter().enumerate() {
        let mut expected = before[i];
        expected[4] = coarse[i][4];
        ensure!(*pixel == expected, "shadows: pixel {i} is wrong");
    }
    Ok(())
}

/// Compares camera settings with equivalent changes to models, groups or bake settings.
fn counterparts(
    check: &mut Check,
    shot: &Shot,
    rocks: &Rocks,
    assets: &[Handle<LodModelAsset>; 3],
    sooner: &[Handle<LodModelAsset>; 2],
) -> Result<()> {
    const HIGH: ViewQuality = ViewQuality::HIGH;
    fn asset(world: &mut World, entity: Entity, asset: &Handle<LodModelAsset>) {
        world.get_mut::<LodModel>(entity).unwrap().asset = asset.clone();
    }
    let voxels = |world: &mut World, mode| {
        world.get_mut::<LodModel>(rocks.both).unwrap().mode = mode;
    };

    let own = ViewQuality {
        voxel_switch: 1.4,
        ..HIGH
    };
    let change = |world: &mut World| asset(world, rocks.both, &sooner[0]);
    let undo = |world: &mut World| asset(world, rocks.both, &assets[0]);
    same(check, shot, "voxel switch", own, change, undo)?;

    let own = ViewQuality {
        fade_out: 4.,
        ..HIGH
    };
    let change = |world: &mut World| {
        asset(world, rocks.solid, &sooner[1]);
        world
            .get_mut::<LodFarGroup>(rocks.group)
            .unwrap()
            .fade_scale = 4.;
    };
    let undo = |world: &mut World| {
        asset(world, rocks.solid, &assets[1]);
        world
            .get_mut::<LodFarGroup>(rocks.group)
            .unwrap()
            .fade_scale = 1.;
    };
    same(check, shot, "fade out", own, change, undo)?;

    let own = ViewQuality {
        triangle_error: 6.,
        shadow_triangle_error: 6.,
        ..HIGH
    };
    let scale = |world: &mut World, scale: f32| {
        for entity in [rocks.both, rocks.solid] {
            world.get_mut::<LodModel>(entity).unwrap().error_scale = scale;
        }
        let mut group = world.get_mut::<LodFarGroup>(rocks.group).unwrap();
        group.error_scale = 0.5 * scale;
    };
    let change = |world: &mut World| scale(world, 6.);
    let undo = |world: &mut World| scale(world, 1.);
    same(check, shot, "triangle error", own, change, undo)?;

    // Force voxels while comparing voxel size and shadow detail.
    voxels(check.app.world_mut(), HandoffMode::Voxels);
    let own = ViewQuality {
        voxel_size: 6.,
        shadow_voxel_size: 6.,
        shadow_switch: 4.,
        ..HIGH
    };
    let scale = |world: &mut World, scale| {
        world.get_mut::<LodModel>(rocks.both).unwrap().voxel_scale = scale;
        world.get_mut::<LodModel>(rocks.far).unwrap().voxel_scale = scale;
    };
    let change = |world: &mut World| scale(world, 4.);
    let undo = |world: &mut World| scale(world, 1.);
    same(check, shot, "voxel size", own, change, undo)?;

    shadows(check, shot)?;
    voxels(check.app.world_mut(), HandoffMode::Auto);

    // Doubling the threshold should move the far mesh from invisible to halfway visible.
    let start = cell_size(shot, bounds(check, rocks.far)) / HIGH.far_switch / 2.;
    let scale = |world: &mut World, scale: f32| {
        let mut group = world.get_mut::<LodFarGroup>(rocks.group).unwrap();
        group.switch_scale = scale;
    };
    scale(check.app.world_mut(), start);
    let own = ViewQuality {
        far_switch: 2. * HIGH.far_switch,
        ..HIGH
    };
    let change = |world: &mut World| scale(world, 2. * start);
    let undo = |world: &mut World| scale(world, start);
    same(check, shot, "far switch", own, change, undo)?;
    scale(check.app.world_mut(), f32::INFINITY);

    println!("Quality for a camera does the same as the settings of models, groups and bakes.");
    Ok(())
}

/// Changing one camera's quality must leave the other camera's image unchanged.
fn cameras(check: &mut Check, shot: &Shot) -> Result<()> {
    let high = image(check, shot)?;
    set(check, ViewQuality::LOW);
    let low = image(check, shot)?;
    set(check, ViewQuality::HIGH);

    // Capture the camera that draws last. Keep the second camera still so its motion
    // vectors distinguish the two images.
    let world = check.app.world_mut();
    let second = world.entity_mut(check.camera).clone_and_spawn();
    let surface = |image: &Pixels| -> Vec<_> {
        let words = image.iter().map(|p| (p[0], p[8], p[11]));
        words.collect()
    };
    ensure!(
        surface(&high) != surface(&low),
        "both presets have the same surface"
    );
    for (own, other, first, last) in [
        (None, Some(ViewQuality::LOW), &high, &low),
        (Some(ViewQuality::LOW), None, &low, &high),
    ] {
        let world = check.app.world_mut();
        for (camera, quality) in [(check.camera, own), (second, other)] {
            match quality {
                Some(quality) => world.entity_mut(camera).insert(CameraQuality(quality)),
                None => world.entity_mut(camera).remove::<CameraQuality>(),
            };
        }
        for (order, expected) in [(-1, first), (1, last)] {
            let world = check.app.world_mut();
            world.get_mut::<Camera>(second).unwrap().order = order;
            let shown = image(check, shot)?;
            ensure!(
                surface(&shown) == surface(expected),
                "{own:?} beside {other:?}: the wrong quality for the camera at {order}"
            );
        }
    }

    let world = check.app.world_mut();
    world.despawn(second);
    world.entity_mut(check.camera).remove::<CameraQuality>();
    check.app.update();
    println!("Two cameras can have different quality.");
    Ok(())
}

/// Checks when a quality change rebuilds the far mesh and whether the old mesh
/// stays visible while its replacement is baking.
fn remade(check: &mut Check, shot: &Shot, rocks: &Rocks) -> Result<()> {
    let far = |check: &mut Check, pitch_scale| {
        let mut quality = check.app.world_mut().resource_mut::<LodQuality>();
        quality.far = FarQuality { pitch_scale };
    };
    for rock in [rocks.both, rocks.solid] {
        check
            .app
            .world_mut()
            .entity_mut(rock)
            .insert(Visibility::Hidden);
    }
    let fine = image(check, shot)?;
    ensure!(check.stats().far_draws == 1, "{:?}", check.stats());
    for view in [ViewQuality::LOW, ViewQuality::MEDIUM, ViewQuality::HIGH] {
        set(check, view);
        for _ in 0..10 {
            check.app.update();
            let stats = check.stats();
            ensure!(
                stats.far_waiting == 0 && stats.far_ready == 1 && stats.far_draws == 1,
                "{view:?}: {stats:?}"
            );
        }
    }
    ensure!(view(check, shot)? == fine, "the mesh was made again");

    // Restoring the original cell width should cancel the pending replacement.
    far(check, 1.7);
    check.app.update();
    check.app.update();
    let stats = check.stats();
    ensure!(stats.far_waiting == 1 && stats.far_draws == 1, "{stats:?}");
    far(check, 1.);
    check.app.update();
    ensure!(check.stats().far_waiting == 0, "{:?}", check.stats());
    ensure!(view(check, shot)? == fine, "the old mesh changed");

    // The old mesh is drawn as it is in every frame until there is a new one.
    let surface =
        |image: &Pixels| -> Vec<_> { image.iter().map(|p| (p[0], p[8], p[11])).collect() };
    let until_ready = |check: &mut Check, same: Option<&Pixels>| -> Result<usize> {
        let (start, mut frames) = (Instant::now(), 0);
        loop {
            check.app.update();
            let (image, stats) = (check.read()?, check.stats());
            ensure!(
                stats.far_ready == 1 && stats.far_draws == 1 && stats.camera_voxels == 0,
                "the mesh went away after {frames} frames {stats:?}"
            );
            if stats.far_waiting == 0 {
                return Ok(frames);
            }
            let same = same.is_none_or(|same| surface(&image) == surface(same));
            ensure!(same, "frame {frames} differs");
            frames += 1;
            ensure!(start.elapsed() < Duration::from_secs(20), "{stats:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    far(check, 2.);
    let frames = until_ready(check, Some(&fine))?;
    let coarse = image(check, shot)?;
    let [a, b] = [&fine, &coarse].map(Look::new);
    ensure!(
        frames > 3 && surface(&coarse) != surface(&fine),
        "the new mesh is like the old one after {frames} frames"
    );
    ensure!(
        (b.pixels / a.pixels - 1.).abs() < 0.3 && a.center.distance(b.center) < 1.5,
        "{a:?} {b:?}"
    );

    // Presets also change the switch distance. Keep the group far enough away
    // for every preset to draw only the far mesh.
    let size = cell_size(shot, bounds(check, rocks.far));
    let scale = |check: &mut Check, scale| {
        let world = check.app.world_mut();
        let mut group = world.get_mut::<LodFarGroup>(rocks.group).unwrap();
        group.switch_scale = scale;
    };
    scale(check, size / ViewQuality::HIGH.far_switch / 0.7);
    let (high, medium, low) = (LodQuality::HIGH, LodQuality::MEDIUM, LodQuality::LOW);
    for preset in [high, low, high, medium, high] {
        check.app.insert_resource(preset);
        let frames = until_ready(check, None)?;
        ensure!(frames > 3, "{preset:?}: no new mesh");
        settle(check)?;
    }
    scale(check, f32::INFINITY);
    settle(check)?;
    far(check, 2.);
    settle(check)?;

    // An old mesh doesn't stay if a member moves.
    far(check, 1.);
    let world = check.app.world_mut();
    world.get_mut::<Transform>(rocks.far).unwrap().translation.y += 0.1;
    check.app.update();
    let stats = check.stats();
    ensure!(stats.far_ready == 0 && stats.far_draws == 0, "{stats:?}");

    // Invalid or impractically small cells should restore individual voxel draws.
    settle(check)?;
    for pitch_scale in [0., f32::NAN, 0.01] {
        far(check, 1.);
        let stats = settle(check)?;
        ensure!(stats.far_ready == 1, "{pitch_scale}: {stats:?}");
        far(check, pitch_scale);
        let stats = settle(check)?;
        ensure!(
            stats.far_ready == 0 && stats.far_failed == 1 && stats.camera_voxels > 0,
            "{pitch_scale}: {stats:?}"
        );
    }
    far(check, 1.);
    settle(check)?;
    println!("Far meshes stay until others with a new cell size are ready.");
    Ok(())
}

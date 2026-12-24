//! Check how a group of models switches from individual voxels to a shared far mesh.
use super::*;
use bevy_voxlets::{ShowRepresentations, ViewQuality, VoxletFarGroup, VoxletFarMember};

const EDGES: &str = "voxlets: { edges: [0.025, 0.05, 0.1] }";
/// Far mesh cell width in world units.
const PITCH: f32 = 0.05;
const SEEDS: [u32; 3] = [0x5a17_93c1, 0x0bad_cafe, 0x7777_1234];

/// Spawn one model per paired transform and sample seed, optionally in a far group.
fn spawn(
    check: &mut Check,
    asset: &Handle<VoxletModelAsset>,
    poses: &[Transform],
    seeds: &[u32],
    group: Option<Entity>,
) -> Vec<Entity> {
    let world = check.app.world_mut();
    let models = poses.iter().zip(seeds).map(|(&pose, &seed)| {
        let mut model = VoxletModel::new(asset.clone());
        model.seed = Some(seed);
        let mut entity = world.spawn((model, pose));
        if let Some(group) = group {
            entity.insert(VoxletFarMember(group));
        }
        entity.id()
    });
    models.collect()
}

fn despawn(check: &mut Check, entities: Vec<Entity>) {
    for entity in entities {
        check.app.world_mut().despawn(entity);
    }
    check.app.update();
}

fn group(check: &mut Check, group: Entity, change: impl FnOnce(&mut VoxletFarGroup)) {
    let mut own = check.app.world_mut().get_mut(group).unwrap();
    change(&mut own);
}

/// Move only the camera slightly before capturing the shot to check motion vectors.
pub(super) fn view(check: &mut Check, shot: &Shot) -> Result<Pixels> {
    let mut before = shot.clone();
    before.camera.translation += Vec3::new(0.01, 0.02, -0.01);
    check.look(&before);
    check.app.update();
    check.app.update();
    check.look(shot);
    check.app.update();
    check.read()
}

/// Wait for 12 consecutive updates without a pending far mesh. Time out after 60 seconds.
pub(super) fn settle(check: &mut Check) -> Result<VoxletModelStats> {
    check.wait()?;
    let start = Instant::now();
    let mut calm = 0;
    while calm < 12 {
        check.app.update();
        check.read()?;
        let stats = check.stats();
        calm = if stats.far_waiting == 0 { calm + 1 } else { 0 };
        ensure!(
            start.elapsed() < Duration::from_secs(60),
            "a far mesh never appeared {stats:?}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(check.stats())
}

/// Enclose all transformed boxes in one world-space box.
fn around(boxes: impl IntoIterator<Item = (Mat4, (Vec3, Vec3))>) -> (Vec3, Vec3) {
    let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    boxes.into_iter().fold(start, |all, (world, (low, high))| {
        (0..8).fold(all, |(a, b), i| {
            let pick = Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32);
            let corner = world.transform_point3(low + pick * (high - low));
            (a.min(corner), b.max(corner))
        })
    })
}

/// Projected cell width in pixels at the point of the box nearest the camera.
pub(super) fn cell_size(shot: &Shot, (low, high): (Vec3, Vec3)) -> f32 {
    let eye = shot.camera.translation;
    let half = SIDE as f32 / 2.;
    PITCH
        * match &shot.projection {
            Projection::Perspective(p) => {
                half / (0.5 * p.fov).tan() / eye.distance(eye.clamp(low, high))
            }
            // The orthographic shot spans one world unit.
            _ => 2. * half,
        }
}

/// Choose a switch scale that puts the midpoint at this cell width in pixels on high quality.
fn switch(pixels: f32) -> f32 {
    pixels / ViewQuality::HIGH.far_switch
}

/// Far mesh share from 0 to 65,535. Divide the cell's pixel width by its midpoint width
/// to get `size`.
fn share(size: f32) -> f64 {
    let t = ((1.21 - f64::from(size)) / 0.42).clamp(0., 1.);
    65535. * t * t * (3. - 2. * t)
}

/// Derive the group's sample pattern from its entity ID.
fn salt(group: Entity) -> u32 {
    let bits = group.to_bits();
    let seed = (bits ^ (bits >> 32)) as u32;
    (seed.wrapping_mul(31337).wrapping_add(1) & 32767) << 1
}

/// Adjust an ungrouped model's seed to reproduce the group's sample pattern.
fn grouped(seed: u32, salt: u32) -> u32 {
    let high = seed.wrapping_mul(0x9e37_79b9) >> 16;
    high << 16 | (high ^ salt >> 1)
}

fn poses() -> [Transform; 3] {
    [
        Transform::from_xyz(-0.22, 0.12, 0.).with_scale(Vec3::splat(0.55)),
        Transform::from_xyz(0.2, -0.05, 0.1)
            .with_rotation(Quat::from_rotation_z(0.6))
            .with_scale(Vec3::new(0.4, 0.8, 0.5)),
        Transform::from_xyz(-0.05, -0.28, -0.2)
            .with_rotation(Quat::from_rotation_x(1.1))
            .with_scale(Vec3::splat(-0.4)),
    ]
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = *check.app.world().resource::<VoxletSettings>();
    let set = |check: &mut Check, sampling| {
        let mut own = check.app.world_mut().resource_mut::<VoxletSettings>();
        (own.sampling, own.temporal_sampling) = (sampling, true);
    };
    set(check, VoxletSampling::Instance);
    fades(check, baker)?;
    changes(check, baker)?;
    kept(check, baker)?;
    waits(check, baker)?;
    several(check, baker)?;
    budget(check, baker)?;
    replaced(check, baker)?;
    reload(check, baker)?;
    parallel(check, baker)?;
    simpler(check, baker)?;
    crowd(check, baker)?;
    shown(check, baker)?;
    set(check, VoxletSampling::Temporal);
    temporal(check, baker)?;
    check.app.insert_resource(settings);
    Ok(())
}

/// Covered pixel count and mean position, depth, colour and normal.
#[derive(Debug, Default)]
pub(super) struct Look {
    pub pixels: f32,
    pub center: Vec2,
    depth: f32,
    color: Vec3,
    normal: Vec3,
}

impl Look {
    pub fn new(image: &Pixels) -> Self {
        let mut out = Self::default();
        for (i, p) in image.iter().enumerate().filter(|(_, p)| p[0] != 0) {
            out.pixels += 1.;
            out.center += UVec2::new(i as u32 % SIDE, i as u32 / SIDE).as_vec2();
            out.depth += f32::from_bits(p[0]);
            let [r, g, b, _] = p[8].to_le_bytes().map(f32::from);
            out.color += Vec3::new(r, g, b);
            out.normal += unpack(p[11]);
        }
        out.normal /= out.pixels;
        out.center /= out.pixels;
        out.depth /= out.pixels;
        out.color /= out.pixels;
        out
    }
}

/// Returns how far the average normals of the voxels and their far mesh are apart. Uses many
/// sample patterns, because the result for a single one varies by about 0.01.
fn normals_apart(
    check: &mut Check,
    asset: &Handle<VoxletModelAsset>,
    poses: &[Transform],
    shot: &Shot,
) -> Result<f32> {
    const PATTERNS: usize = 12;
    let ids = [(); PATTERNS].map(|_| check.app.world_mut().spawn_empty().id());
    check.look(shot);
    let mut total = 0.;
    for id in ids {
        let seeds = SEEDS.map(|seed| grouped(seed, salt(id)));
        let models = spawn(check, asset, poses, &seeds, None);
        check.wait()?;
        let voxels = Look::new(&view(check, shot)?);
        despawn(check, models);

        check.app.world_mut().entity_mut(id).insert(VoxletFarGroup {
            switch_scale: f32::INFINITY,
            ..VoxletFarGroup::new(PITCH)
        });
        let models = spawn(check, asset, poses, &SEEDS, Some(id));
        let stats = settle(check)?;
        ensure!(stats.far_draws == 1, "{}: {stats:?}", shot.name);
        let mesh = Look::new(&view(check, shot)?);
        despawn(check, models);
        check.app.world_mut().despawn(id);
        total += voxels.normal.distance(mesh.normal);
    }
    Ok(total / PATTERNS as f32)
}

/// Check that the far mesh resembles the voxels and each pixel has one owner during the switch.
fn fades(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets }}");
    let model = rock(12, false).bake_with(baker, &settings)?;
    let bounds = model.voxels[0].as_ref().unwrap();
    let bounds = bounds.profile.occupied_bounds(2).unwrap();
    let asset = check.add(model);
    let poses = poses();
    let place = around(poses.iter().map(|p| (p.to_matrix(), bounds)));

    let id = check.app.world_mut().spawn_empty().id();
    let salt = salt(id);
    let alike = SEEDS.map(|seed| grouped(seed, salt));
    let mut seen = [0; 2];
    for shot in &shots()[..3] {
        // Capture ungrouped voxels with both the original and group-adjusted seeds.
        let mut alone = |seeds: &[u32]| {
            let models = spawn(check, &asset, &poses, seeds, None);
            check.look(shot);
            check.wait()?;
            let image = view(check, shot);
            despawn(check, models);
            image
        };
        let (plain, voxels) = (alone(&SEEDS)?, alone(&alike)?);

        // Capture the far mesh alone for comparison.
        let settings = VoxletFarGroup {
            switch_scale: f32::INFINITY,
            ..VoxletFarGroup::new(PITCH)
        };
        check.app.world_mut().entity_mut(id).insert(settings);
        let models = spawn(check, &asset, &poses, &SEEDS, Some(id));
        check.look(shot);
        let stats = settle(check)?;
        ensure!(
            stats.far_ready == 1 && stats.far_draws == 1 && stats.far_bytes > 0,
            "{}: {stats:?}",
            shot.name
        );
        let mesh = view(check, shot)?;
        ensure!(check.stats().camera_voxels == 0, "voxels were drawn too");
        let [a, b] = [&voxels, &mesh].map(Look::new);
        println!("  {}: voxels {a:?}, mesh {b:?}", shot.name);
        let name = shot.name;
        ensure!(
            a.pixels > 1000. && (b.pixels / a.pixels - 1.).abs() < 0.2,
            "{name}: the mesh covers {} pixels instead of {}",
            b.pixels,
            a.pixels
        );
        ensure!(
            a.center.distance(b.center) < 1.5 && a.color.distance(b.color) < 6.,
            "{name}: the mesh looks different, {a:?} {b:?}"
        );
        // Allow the mesh to sit closer by one coarse voxel (0.08 world units at this scale)
        // plus one far mesh cell.
        let far = |depth: f32| match &shot.projection {
            Projection::Perspective(p) => p.near / depth,
            _ => 12. - 11.99 * depth,
        };
        let closer = far(a.depth) - far(b.depth);
        ensure!(
            (0. ..0.08 + PITCH).contains(&closer),
            "{name}: the mesh is {closer} closer than the voxels"
        );

        // Sample the whole transition and both sides of its endpoints.
        for step in 0..=14 {
            let ratio = 0.72 + 0.04 * step as f32;
            let title = format!("{name}, step {step}");
            group(check, id, |g| {
                g.switch_scale = switch(cell_size(shot, place) / ratio);
            });
            let mixed = view(check, shot)?;
            let share = share(ratio);
            ensure!(
                check.stats().far_draws == usize::from(share > 0.),
                "{title}"
            );
            let owner = |i: usize, change: f64| {
                let own = 65535 - (share + change).clamp(0., 65535.) as u32;
                own == 65535 || owns(i as u32, own << 16 | salt, 0)
            };
            for (i, pixel) in mixed.iter().enumerate() {
                // Shadows always come from the voxels, sampled as usual.
                ensure!(pixel[4] == plain[i][4], "{title}: another shadow at {i}");
                // Skip pixels whose owner could change after rounding the share.
                if owner(i, -40.) != owner(i, 40.) {
                    continue;
                }
                let own = owner(i, 0.);
                let expected = match (share == 0., own) {
                    (true, _) => &plain,
                    (_, true) => &voxels,
                    _ => &mesh,
                }[i];
                ensure!(
                    pixel[..4] == expected[..4] && pixel[8..] == expected[8..],
                    "{title}: pixel {i} should come from the {} {pixel:x?} {expected:x?}",
                    if own { "voxels" } else { "mesh" }
                );
                seen[usize::from(own)] += usize::from(expected[0] != 0);
            }
        }
        despawn(check, models);
        let stats = check.stats();
        ensure!(stats.far_ready == 0 && stats.far_bytes == 0, "{stats:?}");

        let apart = normals_apart(check, &asset, &poses, shot)?;
        println!("  {name}: the normals are {apart} apart");
        ensure!(apart < 0.1, "{name}: the normals are {apart} apart");
    }
    ensure!(seen.iter().all(|&n| n > 5000), "{seen:?}");
    check.app.world_mut().despawn(id);
    println!("Far meshes and voxels share every pixel exactly, and shadows stay the same.");
    Ok(())
}

/// Compare the current image with the same models drawn outside the group.
fn ungrouped(check: &mut Check, id: Entity, shot: &Shot, name: &str) -> Result<()> {
    let own = view(check, shot)?;
    let stats = check.stats();
    let settings = check.app.world_mut().entity_mut(id).take();
    let settings: VoxletFarGroup = settings.unwrap();
    let plain = view(check, shot)?;
    check.app.world_mut().entity_mut(id).insert(settings);
    let apart = own.iter().zip(&plain).filter(|(a, b)| a != b).count();
    ensure!(
        stats.far_draws == 0 && apart == 0,
        "{name}: {apart} pixels differ from the models themselves {stats:?}"
    );
    ensure!(own.iter().any(|p| p[0] != 0), "{name}: nothing was drawn");
    Ok(())
}

/// Check that a stale far mesh never shows a model in its previous state.
fn changes(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: both, switch: 1000 }}");
    let asset = check.add(rock(12, false).bake_with(baker, &settings)?);
    let shot = shots().remove(1);
    check.look(&shot);
    let settings = VoxletFarGroup {
        switch_scale: f32::INFINITY,
        ..VoxletFarGroup::new(PITCH)
    };
    let id = check.app.world_mut().spawn(settings).id();
    let mut models = spawn(check, &asset, &poses(), &SEEDS, Some(id));
    let extra = models.pop().unwrap();
    check.app.world_mut().despawn(extra);

    // Inspect the first frame after each change, before a replacement mesh is ready.
    type Change = fn(&mut World, Entity, Entity);
    let cases: [(&str, Change); 9] = [
        ("moved", |world, model, _| {
            world.get_mut::<Transform>(model).unwrap().translation.x += 0.1;
        }),
        ("hidden", |world, model, _| {
            world.entity_mut(model).insert(Visibility::Hidden);
        }),
        ("shown", |world, model, _| {
            world.entity_mut(model).insert(Visibility::Inherited);
        }),
        ("meshlets", |world, model, _| {
            world.get_mut::<VoxletModel>(model).unwrap().mode = VoxletHandoffMode::Mesh;
        }),
        ("automatic", |world, model, _| {
            world.get_mut::<VoxletModel>(model).unwrap().mode = VoxletHandoffMode::Auto;
        }),
        ("another seed", |world, model, _| {
            world.get_mut::<VoxletModel>(model).unwrap().seed = Some(99);
        }),
        ("left the group", |world, model, _| {
            world.entity_mut(model).remove::<VoxletFarMember>();
        }),
        ("joined the group", |world, model, group| {
            world.entity_mut(model).insert(VoxletFarMember(group));
        }),
        ("another pitch", |world, _, group| {
            world.get_mut::<VoxletFarGroup>(group).unwrap().pitch = 0.04;
        }),
    ];
    for (name, change) in cases {
        let stats = settle(check)?;
        ensure!(
            stats.far_ready == 1 && stats.far_draws == 1,
            "{name}: no mesh before {stats:?}"
        );
        change(check.app.world_mut(), models[0], id);
        check.app.update();
        let (own, stats) = (check.read()?, check.stats());
        let stays = ["shown", "automatic", "joined the group", "another pitch"].contains(&name);
        if stays {
            // The old mesh still represents unchanged members or the same group at another pitch.
            ensure!(stats.far_draws == 1, "{name}: the mesh is gone {stats:?}");
        } else {
            ensure!(stats.far_draws == 0, "{name}: an old mesh {stats:?}");
        }
        // Compare with individual draws to catch missing or duplicated models.
        let taken = check.app.world_mut().entity_mut(id).take();
        let settings: VoxletFarGroup = taken.unwrap();
        check.app.update();
        let plain = check.read()?;
        check.app.world_mut().entity_mut(id).insert(settings);
        if stays {
            let [a, b] = [&own, &plain].map(Look::new);
            ensure!(
                (a.pixels / b.pixels - 1.).abs() < 0.15 && a.center.distance(b.center) < 1.5,
                "{name}: {a:?} {b:?}"
            );
        } else {
            // Ignore motion vectors because the move appears only in the first frame.
            let same = |(a, b): (&[u32; 16], &[u32; 16])| {
                a[0] == b[0] && a[4] == b[4] && (a[8], a[11]) == (b[8], b[11])
            };
            let apart = own.iter().zip(&plain).filter(|&p| !same(p)).count();
            ensure!(apart == 0, "{name}: {apart} pixels are out of date");
        }
    }

    // Invalid or overly fine cell widths must report failure and allow a later retry.
    // Only the GPU knows whether the face count exceeds the limit.
    for (pitch, name) in [
        (-1., "a negative pitch"),
        (0.001, "too many cells"),
        (0.0055, "too much memory"),
        (0.0074, "too many faces"),
    ] {
        group(check, id, |g| g.pitch = pitch);
        let stats = settle(check)?;
        ensure!(
            stats.far_failed == 1 && stats.far_ready == 0,
            "{name}: it worked {stats:?}"
        );
        ungrouped(check, id, &shot, name)?;
    }
    group(check, id, |g| g.pitch = PITCH);
    let stats = settle(check)?;
    ensure!(
        stats.far_failed == 0 && stats.far_draws == 1,
        "the group didn't recover {stats:?}"
    );

    // Removing the group must restore individual draws.
    check.app.world_mut().despawn(id);
    check.app.update();
    let stats = check.stats();
    ensure!(
        stats.far_ready == 0 && stats.far_draws == 0 && stats.camera_voxels == 0,
        "{stats:?}"
    );
    let image = view(check, &shot)?;
    ensure!(Look::new(&image).pixels > 500., "nothing was drawn");
    despawn(check, models);
    println!("Far meshes never show something that moved, changed or went away.");
    Ok(())
}

/// Parts excluded from the far mesh must keep drawing individually.
fn kept(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let shot = shots().remove(1);
    check.look(&shot);
    let subject = rock(12, false);
    let settings = VoxletFarGroup {
        switch_scale: f32::INFINITY,
        ..VoxletFarGroup::new(PITCH)
    };
    let id = check.app.world_mut().spawn(settings).id();
    let mut bake = |settings: &str| -> Result<_> {
        let settings = format!("{EDGES}\ndefaults: {{ {settings} }}");
        Ok(check.add(subject.bake_with(baker, &settings)?))
    };
    let solid = bake("use: meshlets")?;
    let left_out = bake("use: voxlets, far: false")?;
    let included = bake("use: voxlets")?;
    let poses = poses();

    // A group with no eligible parts should never build a mesh.
    let mut models = spawn(check, &solid, &poses[..1], &SEEDS[..1], Some(id));
    models.extend(spawn(
        check,
        &left_out,
        &poses[1..2],
        &SEEDS[1..2],
        Some(id),
    ));
    let stats = settle(check)?;
    ensure!(stats.far_ready == 0 && stats.far_failed == 0, "{stats:?}");
    ungrouped(check, id, &shot, "nothing to replace")?;

    // Adding an eligible model must leave the excluded parts visible.
    let before = view(check, &shot)?;
    models.extend(spawn(check, &included, &poses[2..], &SEEDS[2..], Some(id)));
    let stats = settle(check)?;
    ensure!(stats.far_ready == 1 && stats.far_draws == 1, "{stats:?}");
    let after = view(check, &shot)?;
    let (mut same, mut covered) = (0, 0);
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        // The new model can add pixels or hide existing ones. Closer pixels have larger depth.
        let [old, new] = [a[0], b[0]].map(f32::from_bits);
        ensure!(new >= old, "pixel {i} lost a model outside the mesh");
        same += usize::from(a[0] != 0 && a[..4] == b[..4] && a[8..] == b[8..]);
        covered += usize::from(new > old);
    }
    ensure!(same > 500 && covered > 100, "{same} {covered}");
    despawn(check, models);
    check.app.world_mut().despawn(id);
    println!("Parts that far meshes leave out keep drawing themselves.");
    Ok(())
}

/// Each camera waits for every eligible part to finish switching to voxels before drawing
/// the far mesh.
fn waits(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: both, switch: 2 }}");
    let model = rock(12, false).bake_with(baker, &settings)?;
    let bounds = model.voxels[0].as_ref().unwrap();
    let bounds = bounds.profile.occupied_bounds(2).unwrap();
    let asset = check.add(model);
    // The largest copy is the last to become voxels.
    let poses = [
        Transform::from_xyz(-0.2, 0., 0.).with_scale(Vec3::splat(0.4)),
        Transform::from_xyz(0.2, 0., 0.).with_scale(Vec3::splat(0.8)),
    ];
    let place = around(poses.iter().map(|p| (p.to_matrix(), bounds)));
    let id = check.app.world_mut().spawn(VoxletFarGroup {
        switch_scale: f32::INFINITY,
        ..VoxletFarGroup::new(PITCH)
    });
    let id = id.id();
    let away = |distance: f32| {
        let mut shot = shots().remove(1);
        shot.camera.translation = distance * shot.camera.translation.normalize();
        shot
    };
    let models = spawn(check, &asset, &poses, &SEEDS, Some(id));

    // The largest copy finishes switching when its finest voxel falls below 1.58 pixels.
    let starts = |shot: &Shot| {
        let size = cell_size(shot, place) / PITCH * 0.025 * 0.8;
        size < 2. * 0.79
    };
    let mut drawn = [0; 2];
    let mut images = vec![];
    for step in 0..16 {
        let shot = away(1.2 * 1.12f32.powi(step));
        check.look(&shot);
        settle(check)?;
        let image = view(check, &shot)?;
        let stats = check.stats();
        let expected = starts(&shot);
        ensure!(
            stats.far_draws == usize::from(expected),
            "step {step}: {expected} {stats:?}"
        );
        drawn[usize::from(expected)] += 1;
        if !expected {
            ungrouped(check, id, &shot, &format!("step {step}"))?;
            settle(check)?;
        }
        images.push((shot, image));
    }
    ensure!(drawn.iter().all(|&n| n > 3), "{drawn:?}");

    // Retrace the camera path with a second camera at two different distances.
    for other in [1.2, 5.] {
        let world = check.app.world_mut();
        let second = world.entity_mut(check.camera).clone_and_spawn();
        world.get_mut::<Camera>(second).unwrap().order = -1;
        *world.get_mut::<Transform>(second).unwrap() = away(other).camera;
        for (step, (shot, expected)) in images.iter().enumerate().rev() {
            check.look(shot);
            settle(check)?;
            let image = view(check, shot)?;
            // The margin for keeping the previous voxel level can change a few pixels.
            let apart = image.iter().zip(expected).filter(|(a, b)| a != b).count();
            ensure!(
                apart < 200,
                "step {step}: {apart} pixels differ with a camera at {other}"
            );
        }
        check.app.world_mut().despawn(second);
        check.app.update();
    }
    despawn(check, models);
    check.app.world_mut().despawn(id);
    println!("Far meshes wait for the slowest part, and each camera decides for itself.");
    Ok(())
}

/// Check that groups draw independently and moving groups cannot delay stationary ones.
fn several(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets }}");
    let model = rock(12, false).bake_with(baker, &settings)?;
    let bounds = model.voxels[0].as_ref().unwrap();
    let bounds = bounds.profile.occupied_bounds(2).unwrap();
    let asset = check.add(model);
    let shot = shots().remove(0);
    check.look(&shot);

    // One group is on the left of the image and the other on the right.
    let poses = [-0.25, 0.25]
        .map(|x| [0.2, -0.2].map(|y| Transform::from_xyz(x, y, 0.).with_scale(Vec3::splat(0.45))));
    let mut models = vec![];
    let ids = poses.map(|poses| {
        let id = check.app.world_mut().spawn(VoxletFarGroup::new(PITCH)).id();
        models.push(spawn(check, &asset, &poses, &SEEDS[..2], Some(id)));
        id
    });
    let sizes =
        poses.map(|poses| cell_size(&shot, around(poses.iter().map(|p| (p.to_matrix(), bounds)))));
    // Changing a member's seed invalidates the group's mesh.
    let renew = |check: &mut Check, models: &[Entity], seed| {
        let mut model = check.app.world_mut().get_mut::<VoxletModel>(models[0]);
        model.as_mut().unwrap().seed = Some(seed);
    };
    let take = |check: &mut Check, id: Entity| -> VoxletFarGroup {
        check.app.world_mut().entity_mut(id).take().unwrap()
    };
    for (a, b) in [(0.7, 1.05), (1.05, 0.9), (0.95, 0.7), (0.9, 1.3)] {
        let shares = [a, b];
        for i in 0..2 {
            group(check, ids[i], |g| {
                g.switch_scale = switch(sizes[i] / shares[i]);
            });
        }
        let stats = settle(check)?;
        ensure!(stats.far_ready == 2, "{a}, {b}: {stats:?}");
        let shown = shares.iter().filter(|&&s| s < 1.21).count();
        for (i, &id) in ids.iter().enumerate() {
            // Removing one group must leave the other side unchanged. Capture a fresh
            // reference each time because rebuilt meshes can differ slightly.
            let both = view(check, &shot)?;
            ensure!(check.stats().far_draws == shown, "{a}, {b}");
            let other = take(check, ids[1 - i]);
            let alone = view(check, &shot)?;
            let own = take(check, id);
            let plain = view(check, &shot)?;
            let mut changed = 0;
            for (p, pixel) in both.iter().enumerate() {
                ensure!(pixel[4] == plain[p][4], "{a}, {b}: another shadow at {p}");
                let x = p % SIDE as usize;
                if (x < 60 && i == 0) || (x > 68 && i == 1) {
                    ensure!(*pixel == alone[p], "{a}, {b}: pixel {p} changed");
                    changed += usize::from(*pixel != plain[p]);
                }
            }
            ensure!((changed > 300) == (shares[i] < 1.21), "{a}, {b}: {changed}");
            for (id, settings) in [(ids[1 - i], other), (id, own)] {
                check.app.world_mut().entity_mut(id).insert(settings);
            }
            settle(check)?;
        }
    }

    // Give the first group higher priority while moving one member every frame.
    for (i, ratio) in [0.5, 0.9].into_iter().enumerate() {
        group(check, ids[i], |g| {
            (g.switch_scale, g.pitch) = (switch(0.04 / PITCH * sizes[i] / ratio), 0.04);
        });
    }
    // Invalidate the stationary group's mesh so we can time its replacement.
    renew(check, &models[1], 77);
    let start = Instant::now();
    loop {
        let moving = models[0][0];
        let mut place = check.app.world_mut().get_mut::<Transform>(moving).unwrap();
        place.translation.z += 0.0001;
        check.app.update();
        check.read()?;
        let stats = check.stats();
        if stats.far_ready == 1 && stats.far_draws == 1 {
            ensure!(stats.far_waiting == 1, "{stats:?}");
            break;
        }
        ensure!(
            stats.far_ready < 2 && start.elapsed() < Duration::from_secs(20),
            "a moving group holds up another one {stats:?}"
        );
    }

    // Alternate movement between two groups so one always appears to have just stopped.
    let third = check
        .app
        .world_mut()
        .spawn(VoxletFarGroup {
            switch_scale: 1000.,
            ..VoxletFarGroup::new(0.04)
        })
        .id();
    models.push(spawn(check, &asset, &poses[0], &SEEDS[..2], Some(third)));
    group(check, ids[0], |g| g.switch_scale = 1000.);
    group(check, ids[1], |g| g.pitch = 0.041);
    renew(check, &models[1], 78);
    check.app.update();
    let start = Instant::now();
    for frame in 0.. {
        let moving = models[2 * (frame % 2)][0];
        let mut place = check.app.world_mut().get_mut::<Transform>(moving).unwrap();
        place.translation.z += 0.0001;
        check.app.update();
        check.read()?;
        let stats = check.stats();
        if stats.far_ready == 1 {
            ensure!(stats.far_waiting == 2, "{stats:?}");
            break;
        }
        ensure!(
            stats.far_ready == 0 && start.elapsed() < Duration::from_secs(20),
            "groups that take turns to move hold up another one {stats:?}"
        );
    }
    check.app.world_mut().despawn(third);
    for models in models {
        despawn(check, models);
    }
    for id in ids {
        check.app.world_mut().despawn(id);
    }
    println!("Far groups don't affect each other.");
    Ok(())
}

/// Check which far meshes stay loaded when the memory budget shrinks.
fn budget(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets }}");
    let asset = check.add(rock(12, false).bake_with(baker, &settings)?);
    // Only one of them is ever in view.
    let places = [-20., 0., 20.];
    let mut models = vec![];
    let ids = places.map(|x| {
        let settings = VoxletFarGroup {
            switch_scale: 1000.,
            ..VoxletFarGroup::new(PITCH)
        };
        let id = check.app.world_mut().spawn(settings).id();
        let pose = [Transform::from_xyz(x, 0., 0.)];
        models.extend(spawn(check, &asset, &pose, &SEEDS[..1], Some(id)));
        id
    });
    let limit = |check: &mut Check, far_bytes| {
        check.app.insert_resource(VoxletModelSettings {
            far_bytes,
            ..default()
        });
    };
    let look = |check: &mut Check, x: f32| {
        let mut shot = shots().remove(0);
        shot.camera.translation.x += x;
        check.look(&shot);
        for _ in 0..40 {
            check.app.update();
            check.read()?;
        }
        Ok::<_, anyhow::Error>(check.stats())
    };
    limit(check, 0);
    let stats = look(check, 0.)?;
    ensure!(
        stats.far_ready == 0 && stats.far_waiting == 3 && stats.far_bytes == 0,
        "{stats:?}"
    );
    // A one-byte budget still allows one mesh. It should follow the camera's view.
    limit(check, 1);
    for x in [0., 20., -20., 0.] {
        let start = Instant::now();
        loop {
            let stats = look(check, x)?;
            ensure!(stats.far_ready <= 1, "{x}: {stats:?}");
            if stats.far_draws == 1 {
                break;
            }
            ensure!(
                start.elapsed() < Duration::from_secs(20),
                "{x}: no room for the group in view {stats:?}"
            );
        }
    }
    limit(check, VoxletModelSettings::default().far_bytes);
    let stats = settle(check)?;
    ensure!(stats.far_ready == 3 && stats.far_draws == 1, "{stats:?}");

    // Lowering the budget must also evict loaded meshes outside the view.
    limit(check, 1);
    check.app.update();
    check.app.update();
    let stats = look(check, 0.)?;
    ensure!(
        stats.far_ready == 1 && stats.far_draws == 1 && stats.far_waiting == 2,
        "{stats:?}"
    );

    // A higher-priority visible group must wait for space while the first group replaces
    // its own mesh.
    let settings = VoxletFarGroup {
        switch_scale: 2000.,
        ..VoxletFarGroup::new(PITCH)
    };
    let greedy = check.app.world_mut().spawn(settings).id();
    let pose = [Transform::IDENTITY];
    models.extend(spawn(check, &asset, &pose, &SEEDS[1..2], Some(greedy)));
    let stats = look(check, 0.)?;
    ensure!(
        stats.far_ready == 1 && stats.far_draws == 1 && stats.far_waiting == 3,
        "{stats:?}"
    );
    models.extend(spawn(check, &asset, &pose, &SEEDS[2..], Some(ids[1])));
    check.app.update();
    check.app.update();
    ensure!(check.stats().far_waiting == 4, "{:?}", check.stats());
    let start = Instant::now();
    while look(check, 0.)?.far_waiting != 3 {
        ensure!(
            start.elapsed() < Duration::from_secs(20),
            "a group can't replace its own mesh {:?}",
            check.stats()
        );
    }
    limit(check, VoxletModelSettings::default().far_bytes);
    despawn(check, models);
    for id in ids.into_iter().chain([greedy]) {
        check.app.world_mut().despawn(id);
    }
    println!("Far meshes stay within their memory budget.");
    Ok(())
}

/// A group can replace its mesh even when a larger mesh consumes the remaining budget.
fn replaced(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets }}");
    let asset = check.add(rock(12, false).bake_with(baker, &settings)?);
    check.look(&shots()[0]);
    let mut models = vec![];
    let ids = [(-0.1, 0.8), (0.4, 0.3)].map(|(x, scale)| {
        let settings = VoxletFarGroup {
            switch_scale: 1000.,
            ..VoxletFarGroup::new(PITCH)
        };
        let id = check.app.world_mut().spawn(settings).id();
        let pose = Transform::from_xyz(x, 0., 0.).with_scale(Vec3::splat(scale));
        models.extend(spawn(check, &asset, &[pose], &SEEDS[..1], Some(id)));
        id
    });
    let limit = |check: &mut Check, far_bytes| {
        let mut settings = check.app.world_mut().resource_mut::<VoxletModelSettings>();
        settings.far_bytes = far_bytes;
        check.app.update();
        check.app.update();
        check.stats().far_ready
    };
    let usual = VoxletModelSettings::default().far_bytes;

    // Halve the budget until only one mesh fits. The larger mesh may exceed the limit.
    ensure!(settle(check)?.far_ready == 2, "{:?}", check.stats());
    let mut least = usual;
    while limit(check, least / 2) == 2 {
        least /= 2;
    }
    limit(check, usual);
    settle(check)?;
    ensure!(limit(check, least) == 2, "{least}: {:?}", check.stats());

    // Larger cells make the meshes smaller, so all of these fit.
    for (id, pitch) in [(ids[1], 0.055), (ids[0], 0.055), (ids[1], 0.06)] {
        group(check, id, |g| g.pitch = pitch);
        let stats = settle(check)?;
        ensure!(stats.far_ready == 2, "{pitch}: {stats:?}");
    }

    // Finer cells make even the smaller replacement too large. That group must keep its
    // old mesh because only the larger group may exceed the budget.
    for id in ids {
        group(check, id, |g| g.pitch = 0.5 * PITCH);
    }
    let start = Instant::now();
    let mut since = None;
    while since.is_none_or(|since: Instant| since.elapsed() < Duration::from_secs(2)) {
        check.app.update();
        check.read()?;
        let stats = check.stats();
        ensure!(stats.far_ready == 2, "a mesh was pushed out: {stats:?}");
        ensure!(start.elapsed() < Duration::from_secs(60), "{stats:?}");
        if stats.far_waiting == 1 {
            since.get_or_insert_with(Instant::now);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    ensure!(check.stats().far_waiting == 1, "{:?}", check.stats());
    limit(check, usual);
    ensure!(settle(check)?.far_ready == 2, "{:?}", check.stats());
    despawn(check, models);
    for id in ids {
        check.app.world_mut().despawn(id);
    }
    println!("With little memory, far groups can still replace their meshes.");
    Ok(())
}

/// Replacing a model must free its memory for the next model.
fn reload(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets }}");
    let file = rock(12, false).bake_with(baker, &settings)?;
    let file = baker.read(&file, [7; 16])?;
    let before = check.stats().voxel_bytes;
    let asset = check.add(file.clone());
    check.look(&shots()[0]);
    let settings = VoxletFarGroup {
        switch_scale: f32::INFINITY,
        ..VoxletFarGroup::new(PITCH)
    };
    let id = check.app.world_mut().spawn(settings).id();
    let pose = [Transform::IDENTITY];
    let models = spawn(check, &asset, &pose, &SEEDS[..1], Some(id));
    settle(check)?;
    let used = check.stats().voxel_bytes - before;
    check.app.insert_resource(VoxletModelSettings {
        voxel_bytes: before + used,
        ..default()
    });
    for _ in 0..4 {
        let world = check.app.world_mut();
        let mut assets = world.resource_mut::<Assets<VoxletModelAsset>>();
        assets.insert(asset.id(), file.clone().into())?;
        check.app.update();
        let stats = settle(check)?;
        ensure!(
            stats.voxel_bytes == before + used && stats.missing_parts == 0,
            "the new model has fewer voxels {stats:?}"
        );
        ensure!(stats.far_ready == 1 && stats.far_draws == 1, "{stats:?}");
    }
    check.app.insert_resource(VoxletModelSettings::default());
    despawn(check, models);
    check.app.world_mut().despawn(id);
    println!("A model that is replaced makes room for the next one.");
    Ok(())
}

/// In an orthographic view, moving the camera back changes nothing but the depth.
fn parallel(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subject = card(&mut images);
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets, fit: directional }}");
    let asset = check.add(subject.bake_with(baker, &settings)?);
    let settings = VoxletFarGroup {
        switch_scale: f32::INFINITY,
        ..VoxletFarGroup::new(PITCH)
    };
    let id = check.app.world_mut().spawn(settings).id();
    let pose = [Transform::from_rotation(Quat::from_rotation_y(1.2))];
    let models = spawn(check, &asset, &pose, &SEEDS[..1], Some(id));
    let mut image = |distance: f32| {
        let mut shot = shots().remove(0);
        shot.camera.translation *= distance;
        check.look(&shot);
        let stats = settle(check)?;
        ensure!(stats.far_draws == 1, "{stats:?}");
        view(check, &shot)
    };
    let [near, far] = [image(1.)?, image(5.)?];
    let surface = |p: &[u32; 16]| (p[0] != 0, p[8], p[11]);
    let covered = near.iter().filter(|p| p[0] != 0).count();
    let pairs = near.iter().zip(&far);
    let apart = pairs.filter(|(a, b)| surface(a) != surface(b)).count();
    ensure!(
        covered > 1000 && apart <= covered / 100,
        "{apart} of {covered} pixels depend on the distance"
    );
    despawn(check, models);
    check.app.world_mut().despawn(id);
    println!("Far meshes look the same from any distance in an orthographic view.");
    Ok(())
}

/// Capture a far mesh view and return the drawn and hidden meshlet counts, in that order.
fn far_view(check: &mut Check, shot: &Shot) -> Result<(Pixels, [u64; 2])> {
    check.look(shot);
    settle(check)?;
    let image = view(check, shot)?;
    // Allow an extra frame for the GPU counts to arrive.
    check.app.update();
    check.read()?;
    let stats = check.stats();
    ensure!(stats.camera_voxels == 0, "voxels were drawn too {stats:?}");
    Ok((image, [stats.camera_meshlets, stats.hidden_meshlets]))
}

/// Check that simplification preserves coverage until the far mesh starts fading out.
fn simpler(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets }}");
    let model = rock(12, false).bake_with(baker, &settings)?;
    let bounds = model.voxels[0].as_ref().unwrap();
    let bounds = bounds.profile.occupied_bounds(2).unwrap();
    let place = around([(Mat4::IDENTITY, bounds)]);
    let asset = check.add(model);
    let id = check.app.world_mut().spawn(VoxletFarGroup {
        switch_scale: f32::INFINITY,
        fade_scale: 0.,
        ..VoxletFarGroup::new(0.02)
    });
    let id = id.id();
    let usual = VoxletFarGroup::new(0.02).error_scale;
    let models = spawn(check, &asset, &[Transform::IDENTITY], &SEEDS, Some(id));
    let covered = |image: &Pixels| image.iter().filter(|p| p[0] != 0).count();

    let mut drawn = vec![];
    for distance in [1., 2., 4., 8.] {
        // Count pixels across many directions to average out random coverage samples.
        let mut look = |error: f32| {
            group(check, id, |g| g.error_scale = error);
            let (mut pixels, mut meshlets) = (0, 0);
            for step in 0..24 {
                let mut shot = shots().remove(1);
                shot.camera.translation *= distance;
                let turn = Quat::from_rotation_y((15. * step as f32).to_radians());
                shot.camera.rotate_around(Vec3::ZERO, turn);
                let (image, [drawn, _]) = far_view(check, &shot)?;
                pixels += covered(&image);
                meshlets = meshlets.max(drawn);
            }
            anyhow::Ok((pixels, meshlets))
        };
        let ((a, all), (b, some)) = (look(0.)?, look(usual)?);
        let chance = (2. * a as f32).sqrt() as usize;
        ensure!(
            a.abs_diff(b) <= chance + a / 15,
            "at {distance}: {b} pixels instead of {a}, with {some} of {all} meshlets"
        );
        drawn.push((all, some));
    }
    println!("  meshlets at different distances, in full detail and simpler: {drawn:?}");
    ensure!(
        drawn.windows(2).all(|d| d[1].1 <= d[0].1),
        "more meshlets further away: {drawn:?}"
    );
    let ((_, first), (all, last)) = (drawn[0], drawn[3]);
    ensure!(4 * last < first && 4 * last < all, "{drawn:?}");

    // The stepped surface makes the estimated width larger than this equal-area square.
    let mut shot = shots().remove(1);
    shot.camera.translation *= 1.5;
    let (whole, _) = far_view(check, &shot)?;
    let width = (covered(&whole) as f32).sqrt();
    let mut lefts = vec![];
    for step in 0..14 {
        let size = 0.8 * 1.1f32.powi(step);
        group(check, id, |g| g.fade_scale = size * width);
        let (own, _) = far_view(check, &shot)?;
        let left = covered(&own) as f32 / covered(&whole) as f32;
        lefts.push(left);
        // Fading may reveal a deeper surface. All other pixels must stay unchanged.
        let pairs = own.iter().zip(&whole);
        let right = pairs.filter(|(a, b)| a == b || f32::from_bits(a[0]) < f32::from_bits(b[0]));
        ensure!(right.count() == own.len(), "{size}: other pixels changed");
        let draws = check.stats().far_draws;
        // Random sampling can discard every pixel before the last draw.
        ensure!(
            draws == 1 || (draws == 0 && left == 0.),
            "{size}: {draws} draws for {left}"
        );
        ensure!(step < 13 || draws == 0, "it is still drawn at the end");
    }
    // Coverage must decrease gradually from full to zero.
    let partly = lefts.iter().filter(|l| (0.01..0.99).contains(*l)).count();
    ensure!(
        lefts[0] == 1. && lefts[13] == 0. && lefts.is_sorted_by(|a, b| a >= b) && partly >= 3,
        "{lefts:?}"
    );
    // Disabling simplification must also disable fading.
    let gone = 4. * width;
    group(check, id, |g| {
        (g.error_scale, g.fade_scale) = (0., gone);
    });
    let (own, _) = far_view(check, &shot)?;
    ensure!(covered(&own) > 0, "a mesh without simpler ones faded out");

    // At the switch midpoint, voxels keep half the samples even if the mesh has faded out.
    let half = cell_size(&shot, place) * 0.02 / PITCH;
    group(check, id, |g| {
        (g.error_scale, g.switch_scale) = (usual, switch(half));
    });
    settle(check)?;
    let own = view(check, &shot)?;
    let stats = check.stats();
    ensure!(stats.far_draws == 0 && stats.camera_voxels > 0, "{stats:?}");
    for (p, pixel) in own.iter().enumerate() {
        let voxels = owns(p as u32, 32767 << 16 | salt(id), 0);
        ensure!(voxels || pixel[0] == 0, "a faded mesh shows at {p}");
    }
    let left = covered(&own) as f32 / covered(&whole) as f32;
    ensure!((0.35..0.6).contains(&left), "{left} of the pixels are left");

    // A half-faded mesh should retain about half of its assigned samples.
    let nearest = (0..lefts.len()).min_by(|&a, &b| {
        let off = |i: usize| (lefts[i] - 0.5).abs();
        off(a).total_cmp(&off(b))
    });
    let nearest = nearest.unwrap();
    let size = 0.8 * 1.1f32.powi(nearest as i32);
    group(check, id, |g| g.fade_scale = size * width);
    settle(check)?;
    let own = view(check, &shot)?;
    let mut kept = [0, 0];
    for (p, (own, whole)) in own.iter().zip(&whole).enumerate() {
        if whole[0] != 0 && !owns(p as u32, 32767 << 16 | salt(id), 0) {
            kept[usize::from(own[0] != 0)] += 1;
        }
    }
    let kept = kept[1] as f32 / (kept[0] + kept[1]) as f32;
    ensure!(
        (kept - lefts[nearest]).abs() < 0.1,
        "the mesh keeps {kept} of its half instead of {}",
        lefts[nearest]
    );

    despawn(check, models);
    check.app.world_mut().despawn(id);
    println!("Far meshes get simpler with distance, then fade out.");
    Ok(())
}

/// Adding or replacing meshes in shared buffers must leave neighbouring meshes unchanged.
fn crowd(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets }}");
    let asset = check.add(rock(12, false).bake_with(baker, &settings)?);
    let shot = shots().remove(0);
    let add = |check: &mut Check, place: Vec3, scale: f32, pitch: f32| {
        let settings = VoxletFarGroup {
            switch_scale: f32::INFINITY,
            ..VoxletFarGroup::new(pitch)
        };
        let id = check.app.world_mut().spawn(settings).id();
        let pose = Transform::from_translation(place).with_scale(Vec3::splat(scale));
        let models = spawn(check, &asset, &[pose], &SEEDS[..1], Some(id));
        (id, models[0])
    };
    let remove = |check: &mut Check, (id, model): (Entity, Entity)| {
        check.app.world_mut().despawn(id);
        check.app.world_mut().despawn(model);
    };

    // Fill a 4×4 grid with meshes of different sizes.
    let place = |i: usize| Vec3::new(i as f32 % 4. - 1.5, (i / 4) as f32 - 1.5, 0.) * 0.25;
    let tile = |p: usize| {
        let (x, y) = (p % SIDE as usize, p / SIDE as usize);
        let side = SIDE as usize / 4;
        x / side + 4 * (3 - y / side)
    };
    let mut meshes: Vec<Option<(Entity, Entity)>> = vec![None; 16];
    let mut last: Option<Pixels> = None;
    let mut bytes = vec![];
    let mut covered = 0;
    // After filling the grid, replace each mesh twice in a different order.
    for step in 0..48 {
        let i = if step < 16 { step } else { 5 * step % 16 };
        if let Some(old) = meshes[i].take() {
            remove(check, old);
        }
        let pitch = [0.02, 0.012, 0.03][i % 3];
        meshes[i] = Some(add(check, place(i), 0.15, pitch));
        let (image, _) = far_view(check, &shot)?;
        let stats = check.stats();
        let count = meshes.iter().flatten().count();
        ensure!(
            stats.far_ready == count && stats.far_draws == count,
            "{step}: {stats:?}"
        );
        let mut own = 0;
        for (p, pixel) in image.iter().enumerate() {
            if tile(p) == i {
                own += usize::from(pixel[0] != 0);
            } else if let Some(last) = &last {
                // Ignore shadow depth because the light can see the new model in any tile.
                let mut before = last[p];
                before[4] = pixel[4];
                ensure!(*pixel == before, "{step}: pixel {p} of another changed");
            }
        }
        // The rock fills about half of each cell. A random pattern that depends on the group's
        // ID keeps as many of its pixels, 129 ± 8.
        ensure!(own > 90, "{step}: the new mesh covers {own} pixels");
        covered += own;
        last = Some(image);
        bytes.push(stats.far_bytes);
    }
    let mean = covered as f32 / 48.;
    ensure!(
        (120. ..140.).contains(&mean),
        "the meshes cover {mean} pixels on average"
    );
    ensure!(bytes[15] > bytes[0], "the buffers never grew: {bytes:?}");
    // Without reuse, three rounds of allocation would triple the storage.
    ensure!(
        2 * bytes[47] < 3 * bytes[15],
        "free space wasn't used: {bytes:?}"
    );

    // Skipping meshlets hidden by the foreground rock must preserve the image.
    let door = Transform::from_xyz(0., 0., 0.6).with_scale(Vec3::new(1.2, 1.2, 0.1));
    let solid = check.add(rock(12, false).bake_with(baker, "defaults: { use: meshlets }")?);
    let mut model = VoxletModel::new(solid);
    model.error_scale = 0.;
    let door = check.app.world_mut().spawn((model, door)).id();
    let camera = check.camera;
    let film = |check: &mut Check| {
        check.wait()?;
        far_view(check, &shot)
    };
    let (skipping, [drawn, hidden]) = film(check)?;
    check
        .app
        .world_mut()
        .entity_mut(camera)
        .remove::<SkipHiddenMeshlets>();
    let (whole, [all, none]) = film(check)?;
    check
        .app
        .world_mut()
        .entity_mut(camera)
        .insert(SkipHiddenMeshlets);
    ensure!(skipping == whole, "leaving out hidden meshlets shows");
    ensure!(
        none == 0 && drawn + hidden == all && hidden >= 8,
        "{drawn} + {hidden} of {all} meshlets, {none}"
    );

    for mesh in meshes.into_iter().flatten() {
        remove(check, mesh);
    }
    despawn(check, vec![door]);
    check.app.update();
    let stats = check.stats();
    ensure!(stats.far_bytes == 0, "{stats:?}");
    println!("Far meshes share their memory without disturbing each other.");
    Ok(())
}

/// Verify that highlighting meshlets, voxels and far meshes changes only their colours.
fn shown(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: both }}");
    let asset = check.add(rock(12, false).bake_with(baker, &settings)?);
    let shot = shots().remove(2);
    check.look(&shot);
    let id = check.app.world_mut().spawn(VoxletFarGroup {
        switch_scale: f32::INFINITY,
        ..VoxletFarGroup::new(PITCH)
    });
    let id = id.id();

    // Expected RGB values normalized by the brightest channel.
    let cases = [
        ("meshlets", VoxletHandoffMode::Mesh, None, [1., 0.61, 0.18]),
        ("voxels", VoxletHandoffMode::Voxels, None, [0.22, 0.57, 1.]),
        (
            "far mesh",
            VoxletHandoffMode::Voxels,
            Some(id),
            [1., 0.41, 0.79],
        ),
    ];
    // Try several voxel sample patterns to catch occasional missing pixels.
    let voxels = (0..32).map(|seed| (cases[1], seed));
    let all = cases.iter().map(|&case| (case, SEEDS[0])).chain(voxels);
    for ((name, mode, group, color), seed) in all {
        let models = spawn(check, &asset, &[Transform::IDENTITY], &[seed], group);
        let mut model = check.app.world_mut().get_mut::<VoxletModel>(models[0]);
        model.as_mut().unwrap().mode = mode;
        settle(check)?;
        let plain = view(check, &shot)?;
        let (world, camera) = (check.app.world_mut(), check.camera);
        world.entity_mut(camera).insert(ShowRepresentations);
        let painted = view(check, &shot)?;
        let world = check.app.world_mut();
        world.entity_mut(camera).remove::<ShowRepresentations>();
        let after = view(check, &shot)?;
        ensure!(after == plain, "{name}: the colours stayed");

        // Highlighting uses the built-in shader, so compare with an ordinary view from the
        // same shader.
        let world = check.app.world_mut();
        world.entity_mut(camera).insert(MatteMeshlets);
        let matte = view(check, &shot)?;
        let world = check.app.world_mut();
        world.entity_mut(camera).remove::<MatteMeshlets>();

        let mut covered = 0;
        for (i, (a, b)) in matte.iter().zip(&painted).enumerate() {
            // Only colour in words 6 to 8 may change. Preserve roughness in word 8's high byte.
            ensure!(
                a[..6] == b[..6] && a[9..] == b[9..] && a[8] >> 24 == b[8] >> 24,
                "{name}: more than the colour of pixel {i} changed, {a:x?} {b:x?}"
            );
            if b[0] == 0 {
                continue;
            }
            covered += 1;
            let [r, g, b, _] = b[8].to_le_bytes().map(f32::from);
            let own = Vec3::new(r, g, b) / r.max(g).max(b);
            ensure!(
                own.distance(Vec3::from_array(color)) < 0.03,
                "{name}: pixel {i} has the wrong colour {own}"
            );
        }
        ensure!(covered > 1000, "{name}: only {covered} pixels");
        despawn(check, models);
    }
    check.app.world_mut().despawn(id);
    println!("Meshlets, voxels and far meshes can be told apart by colour.");
    Ok(())
}

/// Check that the far mesh and voxels use the same sampling phase as it changes each frame.
fn temporal(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ use: voxlets }}");
    let model = rock(12, false).bake_with(baker, &settings)?;
    let bounds = model.voxels[0].as_ref().unwrap();
    let bounds = bounds.profile.occupied_bounds(2).unwrap();
    let asset = check.add(model);
    let pose = [Transform::IDENTITY];
    let place = around([(Mat4::IDENTITY, bounds)]);
    let shot = shots().remove(2);
    check.look(&shot);
    let id = check.app.world_mut().spawn(VoxletFarGroup {
        switch_scale: f32::INFINITY,
        ..VoxletFarGroup::new(PITCH)
    });
    let id = id.id();
    let models = spawn(check, &asset, &pose, &SEEDS, Some(id));
    settle(check)?;
    let mesh = view(check, &shot)?;
    group(check, id, |g| {
        g.switch_scale = switch(cell_size(&shot, place));
    });
    let mut last = None;
    for _ in 0..4 {
        let image = view(check, &shot)?;
        let frames = check.app.world();
        let frames = frames.resource::<bevy::diagnostic::FrameCount>().0;
        let matches = |phase: u32| {
            let mut counts = [[0; 2]; 2];
            for (i, (a, b)) in image.iter().zip(&mesh).enumerate() {
                if b[0] != 0 {
                    let own = owns(i as u32, 32767 << 16 | salt(id), phase);
                    // Compare depth and motion because edge coverage and normals vary by frame.
                    let same = a[..4] == b[..4];
                    counts[usize::from(own)][usize::from(same)] += 1;
                }
            }
            counts
        };
        // Many mesh samples should match the mesh-only reference. Few voxel samples should.
        let right = |[[_, b], [c, d]]: [[usize; 2]; 2]| b > 300 && c > 300 && d <= c / 100;
        let phases: Vec<_> = (frames - 4..=frames)
            .filter(|&p| right(matches(p)))
            .collect();
        let all = (frames - 4..=frames).map(matches).collect::<Vec<_>>();
        ensure!(phases.len() == 1, "{phases:?} of {all:?}");
        ensure!(last != Some(phases[0]), "the pattern stood still");
        last = Some(phases[0]);
    }
    despawn(check, models);
    check.app.world_mut().despawn(id);
    println!("Temporal sampling moves the pattern of far meshes too.");
    Ok(())
}

//! Compare frames with and without skipping hidden meshlets as the camera and objects move.
use super::*;
use bevy::camera::Viewport;

/// Frames per sequence.
const FRAMES: usize = 14;

/// A frame and its latest meshlet counts. The counts can lag behind the image.
struct Shown {
    image: Pixels,
    drawn: u64,
    skipped: u64,
    /// Meshlets included in `drawn` after an earlier check marked them as hidden.
    late: u64,
    rounds: usize,
}

/// Records moving models as `front` briefly moves out of the way. The camera moves too.
/// If supplied, the viewport shifts and grows twice during the sequence.
fn film(
    check: &mut Check,
    shot: &Shot,
    (behind, poses): (&Handle<VoxletModelAsset>, &[Transform]),
    (front, mode): (&Handle<VoxletModelAsset>, VoxletHandoffMode),
    mut viewport: Option<Viewport>,
) -> Result<Vec<Shown>> {
    let camera = check.camera;
    let world = check.app.world_mut();
    world.get_mut::<Camera>(camera).unwrap().viewport = viewport.clone();
    // Disable shadows for small draw lists so only the camera needs multiple rounds.
    let settings = world.resource::<VoxletModelSettings>();
    let cast_shadows = settings.list_bytes == VoxletModelSettings::default().list_bytes;
    let mut spawn = |asset: &Handle<_>, pose, mode, seed| {
        let mut model = VoxletModel::new(asset.clone());
        (model.seed, model.mode) = (Some(seed), mode);
        model.error_scale = 0.3;
        model.cast_shadows = cast_shadows;
        world.spawn((model, pose)).id()
    };
    let auto = VoxletHandoffMode::Auto;
    let entities = poses.iter().map(|&p| spawn(behind, p, auto, 5));
    let entities: Vec<_> = entities.collect();
    // Face the camera halfway between it and the origin.
    let place = Transform {
        translation: 0.5 * shot.camera.translation,
        rotation: shot.camera.rotation,
        scale: Vec3::new(2., 2., 0.5),
    };
    // Layer different voxel sample patterns to fill gaps. Separate the layers in depth
    // so ties cannot change which one appears in front.
    let count = if mode == VoxletHandoffMode::Voxels {
        30
    } else {
        1
    };
    let places = (0..count).map(|i| {
        let back = 0.0037 * i as f32 * shot.camera.back();
        Transform {
            translation: place.translation - back,
            ..place
        }
    });
    let places: Vec<_> = places.collect();
    let doors = (0..).zip(&places);
    let doors: Vec<_> = doors.map(|(i, &p)| spawn(front, p, mode, i)).collect();
    check.look(shot);
    check.wait()?;

    let mut film = vec![];
    for frame in 0..FRAMES {
        let mut shot = shot.clone();
        // Interrupt the slow orbit with a sudden jump to the other side.
        let turn = 0.02 * frame as f32 + if (9..12).contains(&frame) { 2.5 } else { 0. };
        shot.camera
            .rotate_around(Vec3::ZERO, Quat::from_rotation_y(turn));
        shot.jitter = Vec2::new(0.3, -0.2) * [1., -1., 0.5][frame % 3];
        check.look(&shot);
        let world = check.app.world_mut();
        for (i, &entity) in entities.iter().enumerate() {
            let mut own = world.get_mut::<Transform>(entity).unwrap();
            own.translation.y += 0.01 * (i % 3) as f32;
        }
        let gone = (4..7).contains(&frame);
        for (&door, place) in doors.iter().zip(&places) {
            world.get_mut::<Transform>(door).unwrap().translation =
                place.translation + if gone { Vec3::splat(300.) } else { Vec3::ZERO };
        }
        if let Some(part) = &mut viewport
            && [1, 7].contains(&frame)
        {
            part.physical_position -= UVec2::new(29, 33);
            part.physical_size += UVec2::new(30, 34);
            world.get_mut::<Camera>(camera).unwrap().viewport = Some(part.clone());
        }
        check.app.update();
        let image = check.read()?;
        let stats = check.stats();
        ensure!(stats.missed == 0, "{stats:?}");
        film.push(Shown {
            image,
            drawn: stats.camera_meshlets,
            skipped: stats.hidden_meshlets,
            late: stats.late_meshlets,
            rounds: stats.rounds,
        });
    }
    for entity in entities.into_iter().chain(doors) {
        check.app.world_mut().despawn(entity);
    }
    check.app.update();
    Ok(film)
}

/// Require identical camera and shadow depths. At most four pixels may differ in other
/// channels because crossing triangles at equal depth can have different motion and shading.
fn same(a: &Pixels, b: &Pixels) -> bool {
    let pairs = a.iter().zip(b);
    // Compare both depth channels before counting other differences.
    pairs.clone().all(|(a, b)| (a[0], a[4]) == (b[0], b[4]))
        && pairs.filter(|(a, b)| a != b).count() <= 4
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = "voxlets: { edges: [0.025, 0.05, 0.1] }\ndefaults: { use: both, switch: 1.5 }";
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let (trunk, card) = (trunk(&mut images)?, card(&mut images));
    let trunk = check.add(trunk.bake_with(baker, settings)?);
    let card = check.add(card.bake_with(baker, settings)?);
    let rock = check.add(rock(16, false).bake_with(baker, settings)?);
    let mut state = 21;
    let mut vector = |low: f32, high: f32| {
        Vec3::from_array(std::array::from_fn(|_| {
            low + (high - low) * random(&mut state)
        }))
    };
    let mut poses = vec![];
    for _ in 0..24 {
        poses.push(Transform {
            translation: vector(-0.5, 0.5),
            rotation: Quat::from_scaled_axis(vector(-3., 3.)),
            scale: vector(0.3, 0.8) * vector(-1., 1.).signum(),
        });
    }

    let camera = check.camera;
    let part = Viewport {
        physical_position: UVec2::new(81, 75),
        physical_size: UVec2::new(30, 33),
        ..default()
    };
    let normal = VoxletModelSettings::default().list_bytes;
    let (mesh, voxels) = (VoxletHandoffMode::Mesh, VoxletHandoffMode::Voxels);
    let mut most = [0; 2];
    for shot in &shots()[..2] {
        for (name, front, mode, viewport, list_bytes) in [
            ("a rock", &rock, mesh, None, normal),
            ("voxels", &rock, voxels, None, normal),
            ("a card with a hole", &card, mesh, None, normal),
            (
                "in part of the image",
                &rock,
                mesh,
                Some(part.clone()),
                normal,
            ),
            // The viewport offset must also apply to geometry visible through the hole.
            (
                "a hole in part of the image",
                &card,
                mesh,
                Some(part.clone()),
                normal,
            ),
            ("a rock with tiny lists", &rock, mesh, None, 1 << 14),
        ] {
            let name = format!("behind {name}, {}", shot.name);
            check.app.insert_resource(VoxletModelSettings {
                list_bytes,
                ..default()
            });
            let behind = (&trunk, &poses[..]);
            let skipping = film(check, shot, behind, (front, mode), viewport.clone())?;
            let world = check.app.world_mut();
            world.entity_mut(camera).remove::<SkipHiddenMeshlets>();
            let whole = film(check, shot, behind, (front, mode), viewport)?;
            let world = check.app.world_mut();
            world.entity_mut(camera).insert(SkipHiddenMeshlets);

            for (frame, (own, whole)) in skipping.iter().zip(&whole).enumerate() {
                let apart = own.image.iter().zip(&whole.image);
                let apart: Vec<_> = apart.filter(|(a, b)| a != b).collect();
                ensure!(
                    same(&own.image, &whole.image),
                    "{name}, frame {frame}: {} pixels changed, {:x?}",
                    apart.len(),
                    apart[0]
                );
                ensure!((own.rounds > 1) == (list_bytes < normal), "{}", own.rounds);
                // The first two frames can still report counts from the previous sequence.
                let sum = own.drawn + own.skipped;
                ensure!(
                    frame < 2 || whole.skipped == 0 && sum == whole.drawn,
                    "{name}, frame {frame}: {} + {} of {} meshlets",
                    own.drawn,
                    own.skipped,
                    whole.drawn
                );
            }
            let skipped = skipping.iter().map(|s| s.skipped).max().unwrap();
            let all = whole.iter().map(|s| s.drawn).max().unwrap();
            // Expect fewer skipped meshlets through the card's hole or when small lists
            // cause some meshlets to draw before the rock.
            let least = match name.as_str() {
                n if n.contains("tiny") || n.contains("hole") => 0,
                _ => all / 2,
            };
            ensure!(skipped > least, "{name}: skipped {skipped} of {all}");
            // Moving the front object away should reveal at least half the hidden meshlets
            // at once. Check several frames because GPU counts can arrive a frame late.
            let hid = skipping[4].skipped;
            let late = skipping[4..7].iter().map(|s| s.late).max().unwrap();
            ensure!(2 * late >= hid, "{name}: {late} of {hid} were drawn late");
            ensure!(whole.iter().skip(2).all(|s| s.late == 0), "{name}");
            most = [most[0].max(skipped), most[1].max(all)];
        }
    }
    let world = check.app.world_mut();
    world.get_mut::<Camera>(camera).unwrap().viewport = None;
    check.app.insert_resource(VoxletModelSettings::default());
    println!(
        "Skipping up to {} of {} meshlets doesn't change the image.",
        most[0], most[1]
    );
    Ok(())
}

//! Checks the switch from meshlets to voxels in camera images and shadow maps.
use super::*;
use bevy::camera::Viewport;
use bevy_lodlets::{LodQuality, ViewQuality};
use std::ops::Range;

const EDGES: &str = "voxlets: { edges: [0.025, 0.05, 0.1] }";
/// Width of the finest voxel in pixels when voxels take half the samples in these views.
const SWITCH: f32 = 2.;
const SEED: u32 = 0x5a17_93c1;

/// Sets `lod` and `switch` for all parts. Supply the `lod` names in order, separated by commas.
pub(super) fn settings(lod: &str) -> String {
    format!("{EDGES}\ndefaults: {{ lod: [{lod}], switch: {SWITCH} }}")
}

pub(super) fn film(
    check: &mut Check,
    asset: &Handle<LodModelAsset>,
    poses: &[Transform],
    mode: HandoffMode,
) -> Result<Pixels> {
    film_with(check, asset, poses, mode, &default())
}

/// Like [`film`], with replacements for some of the model's materials.
fn film_with(
    check: &mut Check,
    asset: &Handle<LodModelAsset>,
    poses: &[Transform],
    mode: HandoffMode,
    materials: &LodModelMaterials,
) -> Result<Pixels> {
    check.film(|world, parent| {
        for &pose in poses {
            let mut model = LodModel::new(asset.clone());
            (model.seed, model.mode) = (Some(SEED), mode);
            world.spawn((model, materials.clone(), pose, ChildOf(parent)));
        }
    })
}

/// Moves the camera along its current radial line to `distance` world units from the origin.
pub(super) fn away(mut shot: Shot, distance: f32) -> Shot {
    let direction = shot.camera.translation.normalize();
    shot.camera.translation = direction * distance;
    shot
}

/// Predicts the voxel share on a scale from 0 to 65,535. Pass the occupied bounds and
/// finest voxel width in model units and a uniformly scaled pose.
pub(super) fn share(shot: &Shot, pose: Transform, (low, high): (Vec3, Vec3), edge: f32) -> f64 {
    let world = (step().to_matrix() * pose.to_matrix()).as_dmat4();
    let eye = world
        .inverse()
        .transform_point3(shot.camera.translation.as_dvec3());
    let nearest = eye.clamp(low.as_dvec3(), high.as_dvec3());
    let half = f64::from(SIDE) / 2.;
    let pixels = match &shot.projection {
        Projection::Perspective(p) => {
            let apart = world.transform_vector3(eye - nearest).length();
            half / (f64::from(p.fov) / 2.).tan() / apart
        }
        // The orthographic view spans one world unit.
        _ => 2. * half,
    };
    let size = f64::from(edge) * f64::from(pose.scale.x) * pixels;
    // As the camera recedes, the switch runs from 121% to 79% of the midpoint width.
    let [start, end] = [1.21, 0.79].map(|k| k * f64::from(SWITCH));
    let t = ((start - size) / (start - end)).clamp(0., 1.);
    65535. * t * t * (3. - 2. * t)
}

/// Compare the selected pixel words against the meshlet and voxel reference images.
/// Return the covered pixel counts in that order, excluding ambiguous pixels.
pub(super) fn owners(
    [mesh, voxels, image]: [&Pixels; 3],
    share: f64,
    phase: u32,
    words: Range<usize>,
    name: &str,
) -> Result<[usize; 2]> {
    let salt = ((SEED ^ (SEED >> 16)) << 1) & 65534;
    // Ignore pixels whose owner could change if the share rounded differently.
    let owner = |i: usize, change: f64| {
        let share = (share + change).clamp(0., 65535.) as u32;
        owns(i as u32, share << 16 | salt, phase) || share == 65535
    };
    let mut counts = [0; 2];
    for (i, pixel) in image.iter().enumerate() {
        let own = owner(i, 0.);
        if owner(i, -8.) != owner(i, 8.) {
            continue;
        }
        let expected = [mesh, voxels][usize::from(own)][i];
        ensure!(
            pixel[words.clone()] == expected[words.clone()],
            "{name}: pixel {i} should come from {} {pixel:x?} {expected:x?}",
            if own { "voxels" } else { "meshlets" }
        );
        counts[usize::from(own)] += usize::from(expected[words.start] != 0);
    }
    Ok(counts)
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = *check.app.world().resource::<LodDrawSettings>();
    let set = |check: &mut Check, sampling| {
        let mut own = check.app.world_mut().resource_mut::<LodDrawSettings>();
        own.sampling = sampling;
    };
    set(check, LodSampling::Instance);
    fades(check, baker)?;
    resolution(check, baker)?;
    single(check, baker)?;
    cameras(check, baker)?;
    parts(check, baker)?;
    many_parts(check, baker)?;
    stored_shadows(check, baker)?;
    moving_shadows(check, baker)?;
    set(check, LodSampling::Temporal);
    temporal(check, baker)?;
    check.app.insert_resource(settings);
    Ok(())
}

/// Each camera or shadow sample must come from exactly one representation during the switch.
fn fades(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [("rock", rock(12, false)), ("card", card(&mut images))];
    for (name, subject) in &subjects {
        fade(check, baker, name, subject, &default())?;
    }
    println!("Meshlets and voxels share every pixel exactly, in the camera and in shadows.");
    Ok(())
}

/// Moves the camera away from a subject until voxels replace it, and checks which of the
/// two every pixel comes from. The model's triangles use `materials`.
pub(super) fn fade(
    check: &mut Check,
    baker: &ModelBaker,
    name: &str,
    subject: &Subject,
    materials: &LodModelMaterials,
) -> Result<()> {
    let light = Vec3::new(0.5, 0.5, 1.).normalize();
    let model = subject.bake_with(baker, &settings("meshlets, voxlets"))?;
    let field = model.voxels[0].as_ref().unwrap();
    let bounds = field.profile.occupied_bounds(0).unwrap();
    let edge = field.levels[0].grid.edge;
    let asset = check.add(model);
    let turned = Transform::from_rotation(Quat::from_rotation_y(0.7)).with_scale(Vec3::splat(0.8));
    let mut seen = [[0; 2]; 2];
    let (mut partial, mut hidden) = (0, 0);
    for shot in &shots()[..3] {
        // Move from all meshlets to all voxels.
        for step_ in 0..24 {
            let shot = away(shot.clone(), 1.2 * 1.086f32.powi(step_));
            check.look(&shot);
            // The last pose lies outside the camera view but must still cast a shadow
            // from in front of the light's near plane.
            let end = Mat4::from_translation(light * 9.);
            let outside = Transform::from_matrix(step().to_matrix().inverse() * end);
            for pose in [Transform::IDENTITY, turned, outside] {
                let title = format!("{name}, {}, step {step_}", shot.name);
                let mut image = |mode| film_with(check, &asset, &[pose], mode, materials);
                let mesh = image(HandoffMode::Mesh)?;
                let voxels = image(HandoffMode::Voxels)?;
                let mixed = image(HandoffMode::Auto)?;
                let all = [&mesh, &voxels, &mixed];
                if pose == outside {
                    let shadows = |p: &&Pixels| p.iter().filter(|p| p[4] != 0).count();
                    let shadows = all.each_ref().map(shadows);
                    ensure!(
                        shadows.iter().all(|&n| n >= shadows[0] / 5),
                        "{title}: casters in front of the light are missing, {shadows:?}"
                    );
                    hidden += shadows[0];
                }
                let share = share(&shot, pose, bounds, edge);
                partial += usize::from(share > 0. && share < 65535.);
                // Compare depth and motion, then surface data, then shadow depth.
                for (words, shadow) in [(0..4, false), (8..16, false), (4..5, true)] {
                    let counts = owners(all, share, 0, words, &title)?;
                    let seen = &mut seen[usize::from(shadow)];
                    *seen = [seen[0] + counts[0], seen[1] + counts[1]];
                }
            }
        }
    }
    ensure!(
        partial > 10 && seen.iter().flatten().all(|&n| n > 5000),
        "{name}: too little changed over, {partial} {seen:?}"
    );
    ensure!(hidden > 1000, "{name}: only {hidden} shadow pixels");
    Ok(())
}

/// An upscaler's internal resolution should give the same detail as a viewport of that size.
fn resolution(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    const SMALL: UVec2 = UVec2::new(88, 88);
    let subject = rock(12, false);
    let model = subject.bake_with(baker, &settings("meshlets, voxlets"))?;
    let asset = check.add(model);
    let shot = away(shots().remove(2), 1.6);
    check.look(&shot);
    let pose = [Transform::IDENTITY];

    let images = |check: &mut Check| -> Result<Vec<Pixels>> {
        let modes = [HandoffMode::Mesh, HandoffMode::Auto, HandoffMode::Voxels];
        let mut images = vec![];
        for mode in modes {
            images.push(film(check, &asset, &pose, mode)?);
        }
        Ok(images)
    };
    let viewport = |check: &mut Check, viewport| {
        let mut camera = check
            .app
            .world_mut()
            .get_mut::<Camera>(check.camera)
            .unwrap();
        camera.viewport = viewport;
    };
    viewport(
        check,
        Some(bevy::camera::Viewport {
            physical_size: SMALL,
            ..default()
        }),
    );
    let expected = images(check)?;
    viewport(check, None);
    let full = images(check)?;

    // Apply the resolution override in the render world, as an upscaler would.
    let render = check.app.sub_app_mut(RenderApp).world_mut();
    let mut cameras =
        render.query_filtered::<Entity, With<bevy::render::camera::ExtractedCamera>>();
    let camera = cameras.single(render)?;
    let small = bevy::camera::MainPassResolutionOverride(SMALL);
    render.entity_mut(camera).insert(small);
    let actual = images(check);
    check
        .app
        .sub_app_mut(RenderApp)
        .world_mut()
        .entity_mut(camera)
        .remove::<bevy::camera::MainPassResolutionOverride>();
    for (i, ((a, b), full)) in actual?.iter().zip(&expected).zip(&full).enumerate() {
        let covered = b.iter().filter(|p| p[0] != 0).count();
        ensure!(covered > 1000 && a != full, "image {i}: nothing to compare");
        let inside = |i: usize| i % (SIDE as usize) < 88 && i / (SIDE as usize) < 88;
        let apart = (0..a.len()).filter(|&i| inside(i) && a[i] != b[i]).count();
        ensure!(apart == 0, "image {i}: {apart} pixels differ");
    }
    println!("Meshlets and voxels follow an upscaler's resolution.");
    Ok(())
}

/// Forcing a drawing mode must leave parts with only one representation unchanged.
fn single(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(8, false);
    let mut add = |uses| -> Result<_> {
        let model = subject.bake_with(baker, &settings(uses))?;
        let bytes = baker.read(&model, [7; 16])?.to_bytes()?;
        Ok(check.add(ModelFile::from_bytes(&bytes)?))
    };
    let [both, meshlets, voxlets] = [add("meshlets, voxlets")?, add("meshlets")?, add("voxlets")?];
    check.streams = true;
    for distance in [1.3, 3., 8.] {
        check.look(&away(shots().remove(1), distance));
        let pose = [Transform::IDENTITY];
        for (asset, mode) in [
            (&meshlets, HandoffMode::Mesh),
            (&voxlets, HandoffMode::Voxels),
        ] {
            let expected = film(check, &both, &pose, mode)?;
            // The farthest camera position puts the model beyond shadow range.
            let shadowed = expected.iter().any(|p| p[4] != 0);
            ensure!(expected.iter().any(|p| p[0] != 0) && (shadowed || distance > 3.));
            for mode in [HandoffMode::Auto, HandoffMode::Mesh, HandoffMode::Voxels] {
                let image = film(check, asset, &pose, mode)?;
                ensure!(
                    image == expected,
                    "{mode:?} at {distance} changed the image"
                );
            }
        }
    }
    check.streams = false;
    println!("Parts with only meshlets or only voxels never change.");
    Ok(())
}

pub(super) fn remove(check: &mut Check, asset: &Handle<LodModelAsset>) {
    let world = check.app.world_mut();
    let mut assets = world.resource_mut::<Assets<LodModelAsset>>();
    assets.remove(asset.id());
    check.app.update();
    check.app.update();
}

/// One camera's choice of detail must leave the other camera and its shadows unchanged.
fn cameras(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let asset = check.add(subject.bake_with(baker, &settings("meshlets, voxlets"))?);
    for distance in [1.3, 2.95, 8.] {
        let shot = away(shots().remove(1), distance);
        check.look(&shot);
        let pose = [Transform::IDENTITY];
        let auto = HandoffMode::Auto;
        let alone = film(check, &asset, &pose, auto)?;
        // Render the second camera first at a different distance.
        for other in [1.2, 2.2, 9.] {
            let second = {
                let world = check.app.world_mut();
                let mut camera = world.entity_mut(check.camera);
                let second = camera.clone_and_spawn();
                world.get_mut::<Camera>(second).unwrap().order = -1;
                let place = away(shot.clone(), other).camera;
                *world.get_mut::<Transform>(second).unwrap() = place;
                second
            };
            let image = film(check, &asset, &pose, auto)?;
            check.app.world_mut().despawn(second);
            ensure!(
                image == alone,
                "a camera at {other} changed one at {distance}"
            );
        }
    }
    println!("Cameras at different distances don't affect each other.");
    Ok(())
}

/// Nearby and distant parts can switch independently beside a solid part of the same object.
fn parts(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    // Split the placements so each card along the pole can switch independently.
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let mut cards = card(&mut images);
    cards.placements = (0..12)
        .map(|i| {
            let place = Vec3::new(0.25 * ((i % 3) as f32 - 1.), 0., -0.45 * i as f32);
            Mat4::from_scale_rotation_translation(
                Vec3::splat(0.5),
                Quat::from_rotation_y(0.4),
                place,
            )
        })
        .collect();
    let mut model = cards.model()?;
    let pole = Subject::plain(Cuboid::new(0.05, 0.05, 6.).into(), false);
    model.meshes.push(bake::mesh(&pole.mesh, 1)?);
    let pole = pole.model()?;
    model.scene.materials.push(models::Material {
        name: Some("Pole".into()),
        ..pole.scene.materials[0].clone()
    });
    model.scene.surfaces.push(Surface {
        material: 1,
        ..pole.scene.surfaces[0].clone()
    });
    model.scene.placements.push(Placement {
        surface: 1,
        transform: Mat4::from_translation(Vec3::new(0., -0.3, -2.5)),
        ..pole.scene.placements[0].clone()
    });
    // Keep cards separate so we can tell which ones use voxels.
    let config = format!(
        "{EDGES}\n\
         defaults: {{ lod: [meshlets, voxlets], split: 1, merge: false, switch: 1.5, \
         fit: directional }}\n\
         tags: {{ Pole: {{ lod: [meshlets] }} }}"
    );
    let config = ModelConfig::from_yaml(&config)?;
    let source = baker.importer().upload(&model)?.finish()?;
    let plan = ModelPlan::new(&source.scene, &config)?;
    ensure!(plan.parts.len() == 13, "{} parts", plan.parts.len());
    let asset = check.add(baker.bake(&source, &plan, &config)?);

    let mut shot = shots().remove(1);
    shot.camera = Transform::from_xyz(0.7, 0.5, 1.2).looking_at(Vec3::new(0., 0., -2.), Vec3::Y);
    check.look(&shot);
    let pose = [Transform::IDENTITY];
    let mut image = |mode| -> Result<_> {
        let image = film(check, &asset, &pose, mode)?;
        // Allow several frames for the GPU counts to arrive.
        let stats = check.stats();
        Ok((image, stats))
    };
    let (mesh, stats) = image(HandoffMode::Mesh)?;
    ensure!(
        stats.camera_voxels == 0 && stats.camera_meshlets > 12,
        "{stats:?}"
    );
    let (voxels, stats) = image(HandoffMode::Voxels)?;
    let pole = stats.camera_meshlets;
    ensure!(stats.camera_voxels == 12 && pole > 0, "{stats:?}");
    let (mixed, stats) = image(HandoffMode::Auto)?;
    ensure!(
        stats.camera_voxels > 0 && stats.camera_voxels < 12 && stats.camera_meshlets > pole,
        "{stats:?}"
    );
    // Expect meshlets on the nearest card and only voxels on the farthest.
    let matches = |a: &Pixels| {
        mixed
            .iter()
            .zip(a)
            .filter(|(a, b)| a == b && a[0] != 0)
            .count()
    };
    let [near, far] = [matches(&mesh), matches(&voxels)];
    ensure!(near > 300 && far > 100, "{near} and {far} pixels");
    println!(
        "In one object, {} of 12 cards are voxels while its nearest cards and its pole are meshlets.",
        stats.camera_voxels
    );
    Ok(())
}

/// Check that every part in a large grid draws both meshlet and voxel pixels at mid-switch.
fn many_parts(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    const ACROSS: usize = 10;
    let mut subject = rock(4, false);
    let place = |i: usize| {
        let at = |k: usize| (k as f32 + 0.5) / ACROSS as f32 - 0.5;
        let place = Vec3::new(at(i % ACROSS), at(i / ACROSS), 0.);
        // Keep each rock inside its own grid square.
        Mat4::from_scale_rotation_translation(Vec3::splat(0.06), Quat::IDENTITY, place)
    };
    subject.placements = (0..ACROSS * ACROSS).map(place).collect();
    // At the transition midpoint, a voxel spans 2.5% of a one-unit view's width. Keep rocks
    // separate for pixel-by-pixel comparisons.
    let config = format!(
        "{EDGES}\ndefaults: {{ lod: [meshlets, voxlets], split: 1, merge: false, switch: {} }}",
        0.025 * SIDE as f32
    );
    let model = subject.bake_with(baker, &config)?;
    ensure!(model.voxels.len() == ACROSS * ACROSS);
    let asset = check.add(model);

    // Look straight at the grid.
    let mut shot = shots().remove(0);
    shot.camera = Transform::from_xyz(0., 0., 3.).looking_at(Vec3::ZERO, Vec3::Y);
    check.look(&shot);
    let pose = [Transform::from_matrix(step().to_matrix().inverse())];
    let mut image = |mode| film(check, &asset, &pose, mode);
    let mesh = image(HandoffMode::Mesh)?;
    let voxels = image(HandoffMode::Voxels)?;
    let mixed = image(HandoffMode::Auto)?;
    let mut counts = vec![[0; 2]; ACROSS * ACROSS];
    let side = SIDE as usize;
    // Ignore shadow depth because the light sees different parts at these pixel coordinates.
    let camera = |pixel: &[u32; 16]| {
        let mut pixel = *pixel;
        pixel[4] = 0;
        pixel
    };
    let [mesh, voxels, mixed] = [mesh, voxels, mixed].map(|p| p.into_iter().map(|p| camera(&p)));
    for (i, ((a, b), own)) in mesh.zip(voxels).zip(mixed).enumerate() {
        ensure!(own == a || own == b, "pixel {i} comes from neither");
        if a != b {
            let cell = (i / side) * ACROSS / side * ACROSS + (i % side) * ACROSS / side;
            counts[cell][usize::from(own == b)] += 1;
        }
    }
    let few = counts.iter().flatten().filter(|&&n| n < 5).count();
    ensure!(few == 0, "some parts don't share: {counts:?}");
    println!(
        "All {} parts of one object share their pixels.",
        counts.len()
    );
    Ok(())
}

/// Cached shadows must match freshly drawn shadows after each scene or quality change.
fn stored_shadows(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    type Change = (
        &'static str,
        // True if the change should alter a visible shadow.
        bool,
        fn(&mut World, [Entity; 4]),
    );
    fn model(world: &mut World, entity: Entity) -> Mut<'_, LodModel> {
        world.get_mut(entity).unwrap()
    }
    fn quality(world: &mut World) -> &mut ViewQuality {
        &mut world.resource_mut::<LodQuality>().into_inner().view
    }
    let changes: [Change; 18] = [
        ("moved", true, |world, [a, ..]| {
            world.get_mut::<Transform>(a).unwrap().translation.x += 0.05;
        }),
        ("coarser triangles", true, |world, [a, ..]| {
            model(world, a).error_scale = 9.;
        }),
        ("pattern", true, |world, [_, b, ..]| {
            model(world, b).seed = Some(77);
        }),
        ("only meshlets", true, |world, [a, b, ..]| {
            model(world, a).mode = HandoffMode::Mesh;
            model(world, b).mode = HandoffMode::Mesh;
        }),
        ("only voxels", true, |world, [a, b, ..]| {
            model(world, a).mode = HandoffMode::Voxels;
            model(world, b).mode = HandoffMode::Voxels;
        }),
        ("lower quality shadows", true, |world, _| {
            quality(world).shadow_triangle_error = 16.;
            quality(world).shadow_voxel_size = 24.;
        }),
        ("higher quality shadows", true, |world, _| {
            quality(world).shadow_triangle_error = 1.;
            quality(world).shadow_voxel_size = 1.5;
        }),
        ("coarser voxels", true, |world, [a, ..]| {
            model(world, a).voxel_scale = 6.;
        }),
        ("far away", false, |world, [.., c, _]| {
            world.get_mut::<Transform>(c).unwrap().translation.x += 1.;
        }),
        ("back to automatic", true, |world, [a, b, ..]| {
            model(world, a).mode = HandoffMode::Auto;
            model(world, b).mode = HandoffMode::Auto;
        }),
        ("sooner voxels", true, |world, _| {
            quality(world).voxel_switch = 1.1;
        }),
        ("later voxels", true, |world, _| {
            quality(world).voxel_switch = 1.;
        }),
        // A smaller viewport switches the rocks to voxels sooner even with the light fixed.
        ("smaller image", true, |world, [.., camera]| {
            let size = UVec2::splat(120);
            world.get_mut::<Camera>(camera).unwrap().viewport = Some(Viewport {
                physical_size: size,
                ..default()
            });
        }),
        ("whole image", true, |world, [.., camera]| {
            world.get_mut::<Camera>(camera).unwrap().viewport = None;
        }),
        ("nearer camera", true, |world, [.., camera]| {
            // Smaller steps can keep the shadows.
            world.get_mut::<Transform>(camera).unwrap().translation *= 0.9;
        }),
        ("no shadow", true, |world, [a, ..]| {
            model(world, a).cast_shadows = false;
        }),
        ("shadow again", true, |world, [a, ..]| {
            model(world, a).cast_shadows = true;
        }),
        ("removed", true, |world, [_, b, ..]| {
            world.despawn(b);
        }),
    ];

    let subject = rock(12, false);
    let asset = check.add(subject.bake_with(baker, &settings("meshlets, voxlets"))?);
    let other = check.add(rock(6, false).bake_with(baker, &settings("meshlets, voxlets"))?);
    // Halving a rock's size halves its switch distance.
    let shot = away(shots().remove(1), 1.5);
    check.look(&shot);
    let cache = |check: &mut Check, cache| {
        let mut settings = check.app.world_mut().resource_mut::<LodDrawSettings>();
        settings.shadow_cache = cache;
    };
    let before = check.app.world().resource::<LodDrawSettings>().shadow_cache;
    cache(check, ShadowCache::Auto);

    // Two rocks are switching, a third is out of view and a Bevy mesh covers some shadows.
    let world = check.app.world_mut();
    let mut rock = |x: f32, scale: f32| {
        let mut own = LodModel::new(asset.clone());
        own.seed = Some(SEED);
        let place = Transform::from_xyz(x, 0., 0.).with_scale(Vec3::splat(scale));
        world.spawn((own, place)).id()
    };
    let [a, b, c] = [rock(-0.25, 0.5), rock(0.3, 0.45), rock(500., 1.)];
    let cube = world
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::from_length(0.3));
    let paint = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    let cube = (Mesh3d(cube), MeshMaterial3d(paint), Transform::default());
    let cube = world.spawn(cube).id();
    let entities = [a, b, c, check.camera];
    check.wait()?;

    let views = |check: &Check| check.stats().cached_shadow_views;
    let settle = |check: &mut Check| -> Result<Pixels> {
        for _ in 0..3 {
            check.app.update();
        }
        ensure!(views(check) == 1, "nothing was stored {:?}", check.stats());
        ensure!(check.stats().shadow_cache_bytes == u64::from(4 * SIDE * SIDE));
        check.read()
    };
    // Ignore motion because only the first frame records the movement.
    let same = |a: &Pixels, b: &Pixels| {
        let mut pairs = a.iter().zip(b);
        pairs.all(|(a, b)| a[0] == b[0] && a[3..] == b[3..])
    };
    let same_shadow = |a: &Pixels, b: &Pixels| a.iter().zip(b).all(|(a, b)| a[4] == b[4]);
    let mut last = settle(check)?;
    let shadow = last.iter().filter(|p| p[4] != 0).count();
    ensure!(shadow > 300, "the shadows cover {shadow} pixels");
    // Expect `redraws` frames before the renderer can reuse the shadow map.
    // `visible` tells us whether any shadow pixels should differ from the previous image.
    let mut try_change = |check: &mut Check, name, redraws: usize, visible: bool| -> Result<()> {
        let mut images = vec![];
        for frame in 0..3 {
            check.app.update();
            let stored = usize::from(frame >= redraws);
            ensure!(views(check) == stored, "{name}, frame {frame}: {stored}");
            images.push(check.read()?);
        }
        cache(check, ShadowCache::Off);
        check.app.update();
        let fresh = check.read()?;
        ensure!(views(check) == 0 && check.stats().shadow_cache_bytes == 0);
        for (frame, image) in images.iter().enumerate() {
            ensure!(same(image, &fresh), "{name}: frame {frame} is out of date");
        }
        ensure!(same_shadow(&fresh, &last) != visible, "{name}: {visible}");
        cache(check, ShadowCache::Auto);
        last = settle(check)?;
        Ok(())
    };
    for (name, visible, change) in changes {
        change(check.app.world_mut(), entities);
        // A visible change should take one frame to update the cached shadow map.
        try_change(check, name, usize::from(visible), visible)?;
    }
    // Redraw shadows when the previous voxel size is unknown. This happens for new objects and for
    // all objects when the scene outgrows the space reserved for their history.
    let world = check.app.world_mut();
    let parts = (
        world.get::<LodModel>(a).unwrap().clone(),
        *world.get::<Transform>(a).unwrap(),
    );
    world.despawn(a);
    let a = world.spawn(parts).id();
    try_change(check, "same again", 1, false)?;
    let far = (
        LodModel::new(asset.clone()),
        Transform::from_xyz(500., 0., 0.),
    );
    let world = check.app.world_mut();
    let crowd: Vec<_> = world.spawn_batch(vec![far; 300]).collect();
    // Adding this many objects clears the cache. Expect two frames before reuse.
    try_change(check, "many more", 2, false)?;
    for entity in crowd {
        check.app.world_mut().despawn(entity);
    }
    // Replace the model while keeping its asset handle.
    let world = check.app.world_mut();
    let mut assets = world.resource_mut::<Assets<LodModelAsset>>();
    let other = assets.remove(other.id()).unwrap();
    assets.insert(asset.id(), other)?;
    check.wait()?;
    // The renderer already updated the shadows while we waited for the replacement model.
    try_change(check, "replaced", 0, true)?;

    // Move the rock so that only the first light needs a new shadow map.
    let world = check.app.world_mut();
    let light = DirectionalLight {
        shadow_maps_enabled: true,
        ..default()
    };
    let cascades = world.query::<&CascadeShadowConfig>().single(world)?.clone();
    let place = Transform::from_xyz(1., -1., 0.).looking_at(Vec3::ZERO, Vec3::Y);
    // Bevy sorts volumetric lights last. Keep the first light's map first for capture.
    let second = world.spawn((light, cascades, place, VolumetricLight)).id();
    let bytes = |check: &Check| check.stats().shadow_cache_bytes;
    for stored in [1, 1, 2] {
        check.app.update();
        ensure!(views(check) == stored, "a second light: {stored}");
    }
    ensure!(bytes(check) == u64::from(8 * SIDE * SIDE));
    let old = check.read()?;
    let towards = 9. * Vec3::new(0.5, 0.5, 1.).normalize();
    let mut place = check.app.world_mut().get_mut::<Transform>(c).unwrap();
    place.translation = towards;
    // Reuse one light's map immediately and the other after one frame.
    for stored in [1, 2, 2] {
        check.app.update();
        ensure!(views(check) == stored, "seen by one light: {stored}");
    }
    let stored = check.read()?;
    cache(check, ShadowCache::Off);
    check.app.update();
    let fresh = check.read()?;
    ensure!(same(&stored, &fresh), "a second light: out of date");
    let texels = |image: &Pixels| image.iter().filter(|p| p[4] != 0).count();
    let texels = [&old, &stored, &fresh].map(texels);
    ensure!(!same_shadow(&stored, &old), "no new shadow: {texels:?}");
    cache(check, ShadowCache::Auto);
    for _ in 0..3 {
        check.app.update();
    }
    ensure!(bytes(check) == u64::from(8 * SIDE * SIDE));

    // Removing the remaining casters should free the shadow cache.

    for entity in [a, c, cube, second] {
        check.app.world_mut().despawn(entity);
    }
    cache(check, before);
    check.app.update();
    check.app.update();
    ensure!(check.stats().shadow_cache_bytes == 0);
    println!("Stored shadows are only used while they are up to date.");
    Ok(())
}

/// Checks that Bevy reuses most shadow maps as the camera moves and turns. Compare each
/// distance range (cascade) with shadows drawn from scratch.
fn moving_shadows(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    const FRAMES: usize = 40;
    const CASCADES: usize = 3;
    /// Count a pixel as different only if its depth changes by more than this amount.
    const NEAR: f32 = 1e-3;

    let cascades = CascadeShadowConfigBuilder {
        num_cascades: CASCADES,
        minimum_distance: 0.01,
        first_cascade_far_bound: 2.,
        maximum_distance: 8.,
        ..default()
    };
    let world = check.app.world_mut();
    let mut config = world
        .query::<&mut CascadeShadowConfig>()
        .single_mut(world)?;
    let old_config = std::mem::replace(&mut *config, cascades.build());
    let old_cache = world.resource::<LodDrawSettings>().shadow_cache;

    // Place rocks at several distances so every cascade contains shadows.
    let asset = check.add(rock(12, false).bake_with(baker, &settings("meshlets, voxlets"))?);
    let shot = shots().remove(1);
    let ahead = Vec3::from(shot.camera.forward());
    let world = check.app.world_mut();
    let rocks = [1.2f32, 2.2, 3.6, 5., 7.].map(|distance| {
        let place = shot.camera.translation + distance * ahead;
        let place = Transform::from_translation(place).with_scale(Vec3::splat(0.25 * distance));
        world.spawn((LodModel::new(asset.clone()), place)).id()
    });
    check.look(&shot);
    check.wait()?;

    for mode in [HandoffMode::Mesh, HandoffMode::Voxels] {
        for rock in rocks {
            let world = check.app.world_mut();
            world.get_mut::<LodModel>(rock).unwrap().mode = mode;
        }
        for cascade in 0..CASCADES {
            let render = check.app.sub_app_mut(RenderApp);
            render.insert_resource(ReadShadow(cascade));

            // Replay the same camera path with caching disabled and enabled.
            let mut kept = 0;
            let mut walk = |cache| -> Result<Vec<Vec<f32>>> {
                hooks::set_cache(check, cache);
                let mut maps = vec![];
                for i in 0..FRAMES {
                    let mut shot = shot.clone();
                    shot.camera.translation += 0.004 * i as f32 * Vec3::new(1., 0.2, -0.5);
                    shot.camera.rotate_y(0.002 * i as f32);
                    check.look(&shot);
                    check.app.update();
                    let map = check.read()?;
                    maps.push(map.iter().map(|p| f32::from_bits(p[4])).collect());
                    kept += check.stats().cached_shadow_views;
                }
                Ok(maps)
            };
            let fresh = walk(ShadowCache::Off)?;
            let stored = walk(ShadowCache::Auto)?;

            // Compare the worst error with the effect of shifting a fresh map by one pixel.
            let apart = |a: &[f32], b: &[f32]| {
                let pairs = a.iter().zip(b);
                pairs.filter(|(a, b)| (*a - *b).abs() > NEAR).count()
            };
            let pairs = fresh.iter().zip(&stored);
            let worst = pairs.map(|(a, b)| apart(a, b)).max().unwrap();
            let shifted = fresh.iter().map(|own| apart(&own[1..], own)).min().unwrap();
            let name = format!("{mode:?}, cascade {cascade}");
            println!("  {name}: {worst} pixels differ, or {shifted} if off by one; kept {kept}");
            ensure!(shifted > 100, "{name}: too few shadows");
            ensure!(10 * worst < shifted, "{name}: {worst} pixels differ");
            let all = FRAMES * CASCADES;
            ensure!(kept > all * 3 / 4, "{name}: kept only {kept} of {all}");
        }
    }

    for rock in rocks {
        check.app.world_mut().despawn(rock);
    }
    let render = check.app.sub_app_mut(RenderApp);
    render.insert_resource(ReadShadow(0));
    hooks::set_cache(check, old_cache);
    let world = check.app.world_mut();
    *world
        .query::<&mut CascadeShadowConfig>()
        .single_mut(world)? = old_config;
    check.app.update();
    println!("Shadows are reused while the camera moves.");
    Ok(())
}

/// Meshlets and voxels must use complementary pixel patterns as sampling changes each frame.
fn temporal(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let model = subject.bake_with(baker, &settings("meshlets, voxlets"))?;
    let field = model.voxels[0].as_ref().unwrap();
    let bounds = field.profile.occupied_bounds(0).unwrap();
    let edge = field.levels[0].grid.edge;
    let asset = check.add(model);
    let shot = away(shots().remove(2), 2.95);
    check.look(&shot);
    let pose = Transform::IDENTITY;
    let share = share(&shot, pose, bounds, edge);
    ensure!(share > 10_000. && share < 55_000., "{share}");
    let mesh = film(check, &asset, &[pose], HandoffMode::Mesh)?;
    let salt = ((SEED ^ (SEED >> 16)) << 1) & 65534;
    let mut last = None;
    for _ in 0..4 {
        let image = film(check, &asset, &[pose], HandoffMode::Auto)?;
        // The frame count includes the update that removed the objects after capture.
        let frames = check
            .app
            .world()
            .resource::<bevy::diagnostic::FrameCount>()
            .0;
        let matches = |phase: u32| {
            let mut counts = [[0; 2]; 2];
            for (i, (a, b)) in image.iter().zip(&mesh).enumerate() {
                if b[0] != 0 {
                    let own = owns(i as u32, (share as u32) << 16 | salt, phase);
                    // Skip the shadow data because shadows use a separate pattern.
                    let same = a[..4] == b[..4] && a[8..] == b[8..];
                    counts[usize::from(own)][usize::from(same)] += 1;
                }
            }
            counts
        };
        // Almost all meshlet pixels should match the reference and few voxel pixels should.
        let right = |[[a, b], [c, d]]: [[usize; 2]; 2]| a <= 2 && b > 300 && c > 300 && d <= c / 50;
        let phases: Vec<_> = (frames - 4..=frames)
            .filter(|&p| right(matches(p)))
            .collect();
        let all = (frames - 4..=frames).map(matches).collect::<Vec<_>>();
        ensure!(phases.len() == 1, "{phases:?} of {all:?}");
        ensure!(last != Some(phases[0]), "the pattern stood still");
        last = Some(phases[0]);
    }
    println!("Temporal sampling moves the pattern of meshlets and voxels together.");
    Ok(())
}

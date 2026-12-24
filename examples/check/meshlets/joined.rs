//! Checks the switch from meshlets to voxels in camera images and shadow maps.
use super::*;
use bevy::camera::Viewport;
use bevy_voxlets::{LodQuality, ViewQuality};
use std::ops::Range;

const EDGES: &str = "voxlets: { edges: [0.025, 0.05, 0.1] }";
/// Width of the finest voxel in pixels when voxels take half the samples in these views.
const SWITCH: f32 = 2.;
const SEED: u32 = 0x5a17_93c1;

/// Applies the same `use` and `switch` settings to every part.
fn settings(uses: &str) -> String {
    format!("{EDGES}\ndefaults: {{ use: {uses}, switch: {SWITCH} }}")
}

fn film(
    check: &mut Check,
    asset: &Handle<VoxletModelAsset>,
    poses: &[Transform],
    mode: VoxletHandoffMode,
) -> Result<Pixels> {
    film_with(check, asset, poses, mode, &default())
}

/// Like [`film`], with replacements for some of the model's materials.
fn film_with(
    check: &mut Check,
    asset: &Handle<VoxletModelAsset>,
    poses: &[Transform],
    mode: VoxletHandoffMode,
    materials: &VoxletModelMaterials,
) -> Result<Pixels> {
    check.film(|world, parent| {
        for &pose in poses {
            let mut model = VoxletModel::new(asset.clone());
            (model.seed, model.mode) = (Some(SEED), mode);
            world.spawn((model, materials.clone(), pose, ChildOf(parent)));
        }
    })
}

/// Moves the camera along its current radial line to `distance` world units from the origin.
fn away(mut shot: Shot, distance: f32) -> Shot {
    let direction = shot.camera.translation.normalize();
    shot.camera.translation = direction * distance;
    shot
}

/// Predicts the voxel share on a scale from 0 to 65,535. Pass the occupied bounds and
/// finest voxel width in model units and a uniformly scaled pose.
fn share(shot: &Shot, pose: Transform, (low, high): (Vec3, Vec3), edge: f32) -> f64 {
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
fn owners(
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
    let settings = *check.app.world().resource::<VoxletSettings>();
    let set = |check: &mut Check, sampling| {
        let mut own = check.app.world_mut().resource_mut::<VoxletSettings>();
        (own.sampling, own.temporal_sampling) = (sampling, true);
    };
    set(check, VoxletSampling::Instance);
    fades(check, baker)?;
    same_as_voxlets(check, baker)?;
    resolution(check, baker)?;
    single(check, baker)?;
    budget(check, baker)?;
    cameras(check, baker)?;
    parts(check, baker)?;
    many_parts(check, baker)?;
    stored_shadows(check, baker)?;
    set(check, VoxletSampling::Temporal);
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
    materials: &VoxletModelMaterials,
) -> Result<()> {
    let light = Vec3::new(0.5, 0.5, 1.).normalize();
    let model = subject.bake_with(baker, &settings("both"))?;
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
                let mesh = image(VoxletHandoffMode::Mesh)?;
                let voxels = image(VoxletHandoffMode::Voxels)?;
                let mixed = image(VoxletHandoffMode::Auto)?;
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

/// Compare a combined model's voxels with a standalone `Voxlet` across changes of level.
fn same_as_voxlets(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = trunk(&mut check.app.world_mut().resource_mut::<Assets<Image>>())?;
    let model = subject.bake_with(baker, &settings("both"))?;
    let file = baker.read(&model, [7; 16])?;
    let field = VoxletAsset::from(file.voxels()[0].clone().unwrap());
    let field = check
        .app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(field);
    let asset = check.add(model);

    let mut state = 9;
    let mut vector = |low: f32, high: f32| {
        Vec3::from_array(std::array::from_fn(|_| {
            low + (high - low) * random(&mut state)
        }))
    };
    let mut poses = vec![Transform::IDENTITY];
    poses.extend((0..8).map(|_| Transform {
        translation: vector(-0.6, 0.6),
        rotation: Quat::from_scaled_axis(vector(-3., 3.)),
        scale: vector(0.3, 0.9),
    }));

    // Keep objects alive on both passes so level selection retains its history.
    let steps = (0..14).chain((0..14).rev());
    let path: Vec<_> = steps.map(|s| 0.9 * 1.16f32.powi(s)).collect();
    let mut levels = 0;
    for shot in &shots()[..3] {
        let mut sequence = |older: bool| -> Result<Vec<Pixels>> {
            let world = check.app.world_mut();
            let entities: Vec<_> = poses
                .iter()
                .zip(0u32..)
                .map(|(&pose, i)| {
                    let mut own = world.spawn(pose);
                    let seed = Some(SEED.wrapping_mul(i + 1));
                    if older {
                        let mut voxlet = Voxlet::new(field.clone());
                        voxlet.seed = seed;
                        own.insert(voxlet);
                    } else {
                        let mut model = VoxletModel::new(asset.clone());
                        (model.seed, model.mode) = (seed, VoxletHandoffMode::Voxels);
                        own.insert(model);
                    }
                    own.id()
                })
                .collect();
            check.look(&away(shot.clone(), path[0]));
            check.wait()?;
            for _ in 0..4 {
                check.app.update();
            }
            let mut images = vec![];
            for &distance in &path {
                check.look(&away(shot.clone(), distance));
                check.app.update();
                images.push(check.read()?);
            }
            for entity in entities {
                check.app.world_mut().despawn(entity);
            }
            check.app.update();
            Ok(images)
        };
        let [older, newer] = [sequence(true)?, sequence(false)?];
        for (i, (a, b)) in older.iter().zip(&newer).enumerate() {
            let apart = a.iter().zip(b).filter(|(a, b)| a != b).count();
            let covered = b.iter().filter(|p| p[0] != 0).count();
            let example = a.iter().zip(b).find(|(a, b)| a != b);
            ensure!(
                covered > 100 && apart <= covered / 500,
                "{}, step {i}: {apart} of {covered} pixels differ from a Voxlet, {example:x?}",
                shot.name
            );
        }
        // Near a threshold, keeping the previous level can change the image on the return trip.
        let pairs = newer.iter().zip(newer.iter().rev());
        levels += pairs.filter(|(a, b)| a != b).count();
    }
    ensure!(levels > 0, "no level depended on the last frame");
    println!("Model voxels match ordinary voxlets, including their changes of level.");
    Ok(())
}

/// An upscaler's internal resolution should give the same detail as a viewport of that size.
fn resolution(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    const SMALL: UVec2 = UVec2::new(88, 88);
    let subject = rock(12, false);
    let model = subject.bake_with(baker, &settings("both"))?;
    let file = baker.read(&model, [7; 16])?;
    let field = VoxletAsset::from(file.voxels()[0].clone().unwrap());
    let world = check.app.world_mut();
    let field = world.resource_mut::<Assets<VoxletAsset>>().add(field);
    let asset = check.add(model);
    let shot = away(shots().remove(2), 1.6);
    check.look(&shot);
    let pose = [Transform::IDENTITY];

    let images = |check: &mut Check| -> Result<Vec<Pixels>> {
        let modes = [
            VoxletHandoffMode::Mesh,
            VoxletHandoffMode::Auto,
            VoxletHandoffMode::Voxels,
        ];
        let mut images = vec![];
        for mode in modes {
            images.push(film(check, &asset, &pose, mode)?);
        }
        for traversal in [VoxletTraversal::PerInstance, VoxletTraversal::TileLists] {
            let mut own = check.app.world_mut().resource_mut::<VoxletSettings>();
            own.traversal = traversal;
            images.push(check.film(|world, parent| {
                let mut voxlet = Voxlet::new(field.clone());
                voxlet.seed = Some(SEED);
                world.spawn((voxlet, ChildOf(parent)));
            })?);
        }
        Ok(images)
    };
    let traversal = check.app.world().resource::<VoxletSettings>().traversal;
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
    check
        .app
        .world_mut()
        .resource_mut::<VoxletSettings>()
        .traversal = traversal;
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
    let [both, meshlets, voxlets] = [add("both")?, add("meshlets")?, add("voxlets")?];
    for distance in [1.3, 3., 8.] {
        check.look(&away(shots().remove(1), distance));
        let pose = [Transform::IDENTITY];
        for (asset, mode) in [
            (&meshlets, VoxletHandoffMode::Mesh),
            (&voxlets, VoxletHandoffMode::Voxels),
        ] {
            let expected = film(check, &both, &pose, mode)?;
            // The farthest camera position puts the model beyond shadow range.
            let shadowed = expected.iter().any(|p| p[4] != 0);
            ensure!(expected.iter().any(|p| p[0] != 0) && (shadowed || distance > 3.));
            for mode in [
                VoxletHandoffMode::Auto,
                VoxletHandoffMode::Mesh,
                VoxletHandoffMode::Voxels,
            ] {
                let image = film(check, asset, &pose, mode)?;
                ensure!(
                    image == expected,
                    "{mode:?} at {distance} changed the image"
                );
            }
        }
    }
    println!("Parts with only meshlets or only voxels never change.");
    Ok(())
}

/// Check which levels survive a tight memory budget and when meshlets take over.
fn budget(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(8, false);
    let model = subject.bake_with(baker, &settings("both"))?;
    let sizes: Vec<_> = {
        let levels = &model.voxels[0].as_ref().unwrap().levels;
        levels.iter().map(|l| l.buffer.size()).collect()
    };
    let both = baker.read(&model, [7; 16])?;
    let only = subject.bake_with(baker, &settings("voxlets"))?;
    let only = baker.read(&only, [7; 16])?;
    drop(model);
    let limit = |check: &mut Check, voxel_bytes| {
        check.app.insert_resource(VoxletModelSettings {
            voxel_bytes,
            ..default()
        });
        check.app.update();
    };
    // Subtract the error values for the discarded level from the required bytes.
    let (_, errors) = both.voxels()[0].as_ref().unwrap().cluster(0).unwrap();
    let coarse = sizes[1] + sizes[2] - 4 * errors.len() as u64;

    // Compare with a model baked using only the two remaining voxel sizes.
    let pose = [Transform::IDENTITY];
    let auto = VoxletHandoffMode::Auto;
    let coarser =
        format!("voxlets: {{ edges: [0.05, 0.1] }}\ndefaults: {{ use: both, switch: {SWITCH} }}");
    let coarser = check.add(subject.bake_with(baker, &coarser)?);
    for distance in [1.3, 4., 5.5, 12.] {
        check.look(&away(shots().remove(1), distance));
        limit(check, u64::MAX);
        let expected = film(check, &coarser, &pose, auto)?;
        let start = check.stats().voxel_bytes;
        limit(check, start + coarse);
        let asset = check.add(both.clone());
        let image = film(check, &asset, &pose, auto)?;
        let used = check.stats().voxel_bytes - start;
        ensure!(used == coarse, "{used} bytes instead of {coarse}");
        let covers = |p: &Pixels| p.iter().filter(|p| p[0] != 0).count();
        let [a, b] = [covers(&expected), covers(&image)];
        ensure!(
            a > 20 && a.abs_diff(b) <= 2 + a / 20,
            "{distance}: {a}, {b}"
        );
        if distance < 2. {
            ensure!(image == expected, "the meshlets changed");
        }
        remove(check, &asset);
        ensure!(
            check.stats().voxel_bytes == start,
            "the memory wasn't freed"
        );
    }

    // With no voxel memory, meshlets remain visible and voxel-only parts disappear.
    check.look(&away(shots().remove(1), 9.));
    limit(check, u64::MAX);
    let asset = check.add(both.clone());
    let expected = film(check, &asset, &pose, VoxletHandoffMode::Mesh)?;
    let voxels = film(check, &asset, &pose, auto)?;
    ensure!(voxels != expected, "nothing changed over");
    limit(check, 0);
    let assets = [check.add(both), check.add(only)];
    let image = film(check, &assets[0], &pose, auto)?;
    ensure!(image == expected, "the meshlets didn't take over");
    let empty = film(check, &assets[1], &pose, auto)?;
    ensure!(empty.iter().all(|p| p[0] == 0 && p[4] == 0));
    ensure!(check.stats().missing_parts == 1, "{:?}", check.stats());
    limit(check, VoxletModelSettings::default().voxel_bytes);
    for asset in assets.iter().chain([&asset, &coarser]) {
        remove(check, asset);
    }
    ensure!(check.stats().voxel_bytes == 0, "{:?}", check.stats());
    println!("Voxels stay within their memory budget, and meshlets take over the rest.");
    Ok(())
}

fn remove(check: &mut Check, asset: &Handle<VoxletModelAsset>) {
    let world = check.app.world_mut();
    let mut assets = world.resource_mut::<Assets<VoxletModelAsset>>();
    assets.remove(asset.id());
    check.app.update();
    check.app.update();
}

/// One camera's choice of detail must leave the other camera and its shadows unchanged.
fn cameras(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let asset = check.add(subject.bake_with(baker, &settings("both"))?);
    for distance in [1.3, 2.95, 8.] {
        let shot = away(shots().remove(1), distance);
        check.look(&shot);
        let pose = [Transform::IDENTITY];
        let auto = VoxletHandoffMode::Auto;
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
    let config = format!(
        "{EDGES}\ndefaults: {{ use: both, split: 1, switch: 1.5, fit: directional }}\n\
         tags: {{ Pole: {{ use: meshlets }} }}"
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
    let (mesh, stats) = image(VoxletHandoffMode::Mesh)?;
    ensure!(
        stats.camera_voxels == 0 && stats.camera_meshlets > 12,
        "{stats:?}"
    );
    let (voxels, stats) = image(VoxletHandoffMode::Voxels)?;
    let pole = stats.camera_meshlets;
    ensure!(stats.camera_voxels == 12 && pole > 0, "{stats:?}");
    let (mixed, stats) = image(VoxletHandoffMode::Auto)?;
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
    // In a one-unit view, a voxel spans 0.025 times the image width at this midpoint.
    let config = format!(
        "{EDGES}\ndefaults: {{ use: both, split: 1, switch: {} }}",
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
    let mesh = image(VoxletHandoffMode::Mesh)?;
    let voxels = image(VoxletHandoffMode::Voxels)?;
    let mixed = image(VoxletHandoffMode::Auto)?;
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
    fn model(world: &mut World, entity: Entity) -> Mut<'_, VoxletModel> {
        world.get_mut(entity).unwrap()
    }
    fn bias(world: &mut World, bias: f32) {
        world.resource_mut::<VoxletSettings>().shadow_lod_bias = bias;
    }
    fn quality(world: &mut World) -> &mut ViewQuality {
        &mut world.resource_mut::<LodQuality>().into_inner().view
    }
    let changes: [Change; 20] = [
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
            model(world, a).mode = VoxletHandoffMode::Mesh;
            model(world, b).mode = VoxletHandoffMode::Mesh;
        }),
        ("only voxels", true, |world, [a, b, ..]| {
            model(world, a).mode = VoxletHandoffMode::Voxels;
            model(world, b).mode = VoxletHandoffMode::Voxels;
        }),
        ("coarser shadows", true, |world, _| bias(world, 4.)),
        ("finer shadows", true, |world, _| bias(world, 0.)),
        ("lower quality shadows", true, |world, _| {
            quality(world).shadow_scale = 16.;
        }),
        ("higher quality shadows", true, |world, _| {
            quality(world).shadow_scale = 1.;
        }),
        ("coarser voxels", true, |world, [a, ..]| {
            model(world, a).voxel_scale = 6.;
        }),
        ("far away", false, |world, [.., c, _]| {
            world.get_mut::<Transform>(c).unwrap().translation.x += 1.;
        }),
        ("back to automatic", true, |world, [a, b, ..]| {
            model(world, a).mode = VoxletHandoffMode::Auto;
            model(world, b).mode = VoxletHandoffMode::Auto;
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
            world.get_mut::<Transform>(camera).unwrap().translation *= 0.97;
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
    let asset = check.add(subject.bake_with(baker, &settings("both"))?);
    let other = check.add(rock(6, false).bake_with(baker, &settings("both"))?);
    // Halving a rock's size halves its switch distance.
    let shot = away(shots().remove(1), 1.5);
    check.look(&shot);
    let cache = |check: &mut Check, cache| {
        let mut settings = check.app.world_mut().resource_mut::<VoxletSettings>();
        settings.shadow_cache = cache;
    };
    let before = check.app.world().resource::<VoxletSettings>().shadow_cache;
    cache(check, ShadowCache::Auto);

    // Two rocks are switching, a third is out of view and a Bevy mesh covers some shadows.
    let world = check.app.world_mut();
    let mut rock = |x: f32, scale: f32| {
        let mut own = VoxletModel::new(asset.clone());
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
    // `again` expects a redraw, `visible` expects changed shadow pixels and `drawn` counts
    // frames already rendered since the change.
    let mut try_change =
        |check: &mut Check, name, again: bool, visible: bool, drawn| -> Result<()> {
            // Draw on the first frame, store on the second and reuse on the third.
            let mut images = vec![];
            for frame in 0..3 {
                check.app.update();
                let stored = usize::from(!again || drawn + frame >= 2);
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
        try_change(check, name, visible, visible, 0)?;
    }
    // New objects lack a previous voxel size. Exceeding the history capacity resets all
    // objects. In either case, redraw shadows to avoid reusing the previous size.
    let world = check.app.world_mut();
    let parts = (
        world.get::<VoxletModel>(a).unwrap().clone(),
        *world.get::<Transform>(a).unwrap(),
    );
    world.despawn(a);
    let a = world.spawn(parts).id();
    try_change(check, "same again", true, false, 0)?;
    let far = (
        VoxletModel::new(asset.clone()),
        Transform::from_xyz(500., 0., 0.),
    );
    let world = check.app.world_mut();
    let crowd: Vec<_> = world.spawn_batch(vec![far; 300]).collect();
    try_change(check, "many more", true, false, 0)?;
    for entity in crowd {
        check.app.world_mut().despawn(entity);
    }
    // Replace the model while keeping its asset handle.
    let world = check.app.world_mut();
    let mut assets = world.resource_mut::<Assets<VoxletModelAsset>>();
    let other = assets.remove(other.id()).unwrap();
    assets.insert(asset.id(), other)?;
    check.wait()?;
    try_change(check, "replaced", true, true, 1)?;

    // Move a rock towards the first light so only its shadow map needs a redraw.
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
    for stored in [1, 1, 2] {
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

/// Meshlets and voxels must use complementary pixel patterns as sampling changes each frame.
fn temporal(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let model = subject.bake_with(baker, &settings("both"))?;
    let field = model.voxels[0].as_ref().unwrap();
    let bounds = field.profile.occupied_bounds(0).unwrap();
    let edge = field.levels[0].grid.edge;
    let asset = check.add(model);
    let shot = away(shots().remove(2), 2.95);
    check.look(&shot);
    let pose = Transform::IDENTITY;
    let share = share(&shot, pose, bounds, edge);
    ensure!(share > 10_000. && share < 55_000., "{share}");
    let mesh = film(check, &asset, &[pose], VoxletHandoffMode::Mesh)?;
    let salt = ((SEED ^ (SEED >> 16)) << 1) & 65534;
    let mut last = None;
    for _ in 0..4 {
        let image = film(check, &asset, &[pose], VoxletHandoffMode::Auto)?;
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

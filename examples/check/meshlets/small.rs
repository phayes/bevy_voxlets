//! Checks how things that are too small to matter fade out.
use super::*;
use bevy_voxlets::LodQuality;

/// How wide something looks in pixels when half of it is gone.
const HALFWAY: f32 = 32.;
const SEED: u32 = 0x31c5_08ef;

fn film(
    check: &mut Check,
    asset: Option<&Handle<VoxletModelAsset>>,
    pose: Transform,
    error_scale: f32,
) -> Result<Pixels> {
    check.film(|world, parent| {
        if let Some(asset) = asset {
            let mut model = VoxletModel::new(asset.clone());
            (model.seed, model.error_scale) = (Some(SEED), error_scale);
            world.spawn((model, pose, ChildOf(parent)));
        }
    })
}

/// Works out how much of a rock is gone, from 0 to 65,535, without the shader's help. `width`
/// is the side of a square that covers as much as the rock does.
fn lost(shot: &Shot, pose: Transform, center: Vec3, width: f64) -> f64 {
    let world = step().to_matrix() * pose.to_matrix();
    let apart = world
        .transform_point3(center)
        .distance(shot.camera.translation);
    let half = f64::from(SIDE) / 2.;
    let pixels = match &shot.projection {
        Projection::Perspective(p) => half / (f64::from(p.fov) / 2.).tan() / f64::from(apart),
        // The view is one unit wide.
        _ => 2. * half,
    };
    let size = width * f64::from(pose.scale.x) * pixels;
    // It starts 21% above that size and ends 21% below it.
    let [start, end] = [1.21, 0.79].map(|k| k * f64::from(HALFWAY));
    let t = ((start - size) / (start - end)).clamp(0., 1.);
    65535. * t * t * (3. - 2. * t)
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    // The second copy is far out of sight. It gives the first another number in some of the
    // models, and with that another pattern.
    let mut subject = rock(12, false);
    let source = bake::mesh(&subject.mesh, 0)?;
    let area: f64 = source
        .faces
        .iter()
        .map(|face| {
            let [a, b, c] = face.map(|v| source.vertices[v as usize].position);
            0.5 * f64::from((b - a).cross(c - a).length())
        })
        .sum();
    let width = (area / 4.).sqrt();
    let mut bake = |others: &[f32], settings: &str| -> Result<_> {
        let others = others.iter();
        let others = others.map(|&x| Mat4::from_translation(Vec3::new(x, 0., 0.)));
        subject.placements = std::iter::once(Mat4::IDENTITY).chain(others).collect();
        let model = subject.bake_with(baker, &format!("defaults: {{ {settings} }}"))?;
        let center = model.tables[0].limits.sphere.truncate();
        Ok((check.add(model), center))
    };
    let whole = bake(&[], "fade_out: 0")?.0;
    // In the last one, every copy is a part of its own.
    let fades = format!("fade_out: {HALFWAY}");
    let models = [
        bake(&[], &fades)?,
        bake(&[-1000.], &fades)?,
        bake(&[-1000.], &format!("{fades}, split: 1"))?,
    ];

    let mut shots = shots();
    shots.truncate(3);
    let (mut partial, mut gone, mut seen) = (0, 0, [[0; 2]; 2]);
    for shot in &shots {
        for step_ in 0..24 {
            // Move away, or shrink where the distance makes no difference.
            let change = 1.086f32.powi(step_);
            let mut shot = shot.clone();
            let mut pose = Transform::from_rotation(Quat::from_rotation_y(0.7));
            if let Projection::Perspective(_) = shot.projection {
                shot.camera.translation = 2.2 * change * shot.camera.translation.normalize();
            } else {
                pose.scale = Vec3::splat(0.6 / change);
            }
            check.look(&shot);
            let full = film(check, Some(&whole), pose, 1.)?;
            let empty = film(check, None, pose, 1.)?;
            for (number, (asset, center)) in (0u32..).zip(&models) {
                let title = format!("small rock {number}, {}, step {step_}", shot.name);
                let image = film(check, Some(asset), pose, 1.)?;
                let lost = lost(&shot, pose, *center, width);
                partial += usize::from(lost > 0. && lost < 65535.);
                gone += usize::from(lost == 65535.);
                // A chunk is left out once all of it must be too small. The second model's
                // chunk reaches from the far copy past the camera, so it stays.
                if number == 0 && step_ == 23 {
                    ensure!(check.rounds == 0, "{title}: something was still drawn");
                }

                // The part and the copy each change the pattern in their own way.
                let (part, copy) = [(0, 0), (0, 1), (1, 1)][number as usize];
                let seed = SEED ^ (0x9e37_79b9 * part) ^ (0x85eb_ca6b * copy);
                let salt = ((seed ^ (seed >> 16)) << 1) & 65534;
                // Rounding may change the share by a few steps.
                let leaves = |i: usize, change: f64| {
                    let share = (lost + change).clamp(0., 65535.) as u32;
                    owns(i as u32, share << 16 | salt, 0) || share == 65535
                };
                for (i, pixel) in image.iter().enumerate() {
                    let out = leaves(i, 0.);
                    if leaves(i, -8.) != leaves(i, 8.) {
                        continue;
                    }
                    let expected = [&full, &empty][usize::from(out)][i];
                    // Depth and motion, then the surface, then the shadow map.
                    for (k, words) in [(0, 0..4), (0, 8..16), (1, 4..5)] {
                        ensure!(
                            pixel[words.clone()] == expected[words.clone()],
                            "{title}: pixel {i}, {lost} {pixel:x?} {expected:x?}"
                        );
                        let covered = full[i][words.start] != 0;
                        seen[k][usize::from(out)] += usize::from(covered);
                    }
                }
            }
            // Nothing fades when every detail is asked for.
            let kept = film(check, Some(&models[0].0), pose, 0.)?;
            let detailed = film(check, Some(&whole), pose, 0.)?;
            ensure!(kept == detailed, "{}, step {step_}: detail lost", shot.name);
        }
    }
    ensure!(
        partial > 20 && gone > 5 && seen.iter().flatten().all(|&n| n > 1000),
        "too little faded out, {partial} {gone} {seen:?}"
    );
    stored(check, &models[0].0, &shots[1])?;
    println!("Small things fade out by the camera's measure, together with their shadows.");
    Ok(())
}

/// Stored shadows follow what the camera is too far away to see.
fn stored(check: &mut Check, asset: &Handle<VoxletModelAsset>, shot: &Shot) -> Result<()> {
    let cache = |check: &mut Check, cache| {
        let mut settings = check.app.world_mut().resource_mut::<VoxletSettings>();
        std::mem::replace(&mut settings.shadow_cache, cache)
    };
    let before = cache(check, ShadowCache::Auto);
    // The shadow map must reach the rock from every distance.
    let cascades = |check: &mut Check, new: CascadeShadowConfig| -> Result<_> {
        let world = check.app.world_mut();
        let mut lights = world.query::<&mut CascadeShadowConfig>();
        Ok(std::mem::replace(&mut *lights.single_mut(world)?, new))
    };
    let far = CascadeShadowConfigBuilder {
        num_cascades: 1,
        maximum_distance: 10.,
        minimum_distance: 0.01,
        ..default()
    };
    let near = cascades(check, far.build())?;
    let mut model = VoxletModel::new(asset.clone());
    model.seed = Some(SEED);
    let model = check.app.world_mut().spawn(model).id();
    let look = |check: &mut Check, distance: f32| {
        let mut shot = shot.clone();
        let place = distance * Vec3::new(1., -1., 0.).normalize();
        shot.camera = Transform::from_translation(place).looking_at(Vec3::ZERO, Vec3::Y);
        check.look(&shot);
    };
    let covered = |image: &Pixels| image.iter().filter(|p| p[4] != 0).count();

    // Whole, partly gone, a little more so, then gone, and back again. The camera moves at right
    // angles to the light, whose view follows in steps of a texel. For some of the small moves
    // it stays the same, and only the fade tells that the shadow is out of date. In between, only
    // the quality changes.
    let mut last = usize::MAX;
    for (distance, fade_out, change) in [
        (2.2, 1., -1),
        (3.7, 1., -1),
        (3.7, 1.04, -1),
        (3.7, 1., 1),
        (3.72, 1., -1),
        (3.74, 1., -1),
        (3.76, 1., -1),
        (9., 1., -1),
        (3.76, 1., 1),
        (3.74, 1., 1),
        (3.72, 1., 1),
        (3.7, 1., 1),
        (2.2, 1., 1),
    ] {
        look(check, distance);
        let mut quality = check.app.world_mut().resource_mut::<LodQuality>();
        quality.view.fade_out = fade_out;
        check.app.update();
        let image = check.read()?;
        ensure!(check.stats().cached_shadow_views == 0, "{distance}: old");
        for _ in 0..3 {
            check.app.update();
        }
        let stored = check.read()?;
        let own = covered(&image);
        let views = check.stats().cached_shadow_views;
        ensure!(views == 1, "{distance}: nothing was stored");
        let shadow = |p: &Pixels| p.iter().map(|p| p[4]).collect::<Vec<_>>();
        ensure!(shadow(&stored) == shadow(&image), "{distance}: differs");
        let right = if change < 0 { own < last } else { own > last };
        ensure!(right, "{distance}: {last} to {own} shadow pixels");
        ensure!((own == 0) == (distance == 9.), "{distance}: {own}");
        last = own;
    }
    check.app.world_mut().despawn(model);
    cascades(check, near)?;
    cache(check, before);
    check.app.update();
    Ok(())
}

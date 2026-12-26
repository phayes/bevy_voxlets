//! Checks an app's own functions for moving triangles and for changing the colours of voxels.
use super::*;
use bevy::time::TimeUpdateStrategy;
use bevy_lodlets::{LodColorPlugin, LodColorValues, LodMovement, ShowRepresentations};

const EDGES: &str = "voxlets: { edges: [0.025, 0.05, 0.1] }";

/// Moves whole objects, so that moving the entity by the same amount must look the same. Angles
/// stay small, because the sine of large ones differs between the CPU and the GPU.
const GUST: &str = "
    fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
        let t = fract(time);
        return vec3f(0.08 * sin(9. * t), 0.05 * cos(7. * t + 3. * root.x), 0.06 * sin(8. * t));
    }
";
/// The furthest that `GUST` moves anything.
const REACH: f32 = 0.112;

/// Does the same as [`GUST`].
fn gust(root: Vec3, time: f32) -> Vec3 {
    let t = time.fract();
    Vec3::new(
        0.08 * (9. * t).sin(),
        0.05 * (7. * t + 3. * root.x).cos(),
        0.06 * (8. * t).sin(),
    )
}

/// One of the values selects what to do. Zero changes nothing.
const RECOLOR: &str = "
    fn recolor(
        color: vec3f, world: vec3f, normal: vec3f, custom: vec2u, values: array<vec4f, 4>,
    ) -> vec3f {
        let own = values[3];
        if own.w == 4. { return vec3f(vec2f(custom), 0.) / 100. + own.xyz; }
        if own.w == 1. { return color.zxy * own.xyz; }
        if own.w == 2. { return world + own.xyz; }
        if own.w == 3. { return 0.5 * normal + own.xyz; }
        return color;
    }
";

/// Adds the colour function. Call this before the app finishes setting up its plugins.
pub(crate) fn install(app: &mut App) {
    app.add_plugins(LodColorPlugin::new(RECOLOR));
}

fn wind(check: &mut Check, source: &str) -> Handle<Shader> {
    let mut shaders = check.app.world_mut().resource_mut::<Assets<Shader>>();
    shaders.add(LodMovement::shader_from_wgsl(source))
}

pub(super) fn set_cache(check: &mut Check, cache: ShadowCache) {
    let mut settings = check.app.world_mut().resource_mut::<LodDrawSettings>();
    settings.shadow_cache = cache;
}

pub(super) fn moves(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = *check.app.world().resource::<LodDrawSettings>();
    let step = TimeUpdateStrategy::ManualDuration(Duration::from_millis(40));
    check.app.insert_resource(step);
    like_moving_the_entity(check, baker)?;
    starts_and_stops(check, baker)?;
    stops_before_voxels(check, baker)?;
    broken(check, baker)?;
    check.app.insert_resource(TimeUpdateStrategy::Automatic);
    check.app.insert_resource(settings);
    Ok(())
}

/// Captures a moving entity next to one that stands still. With a `wind`, the shader moves the
/// first one further. Without it, the entity itself moves as far as `offsets` say, in the last
/// frame and in this one.
///
/// Returns the image, the time in both frames and the number of stored shadow maps in use.
fn blow(
    check: &mut Check,
    [asset, other]: [&Handle<LodModelAsset>; 2],
    pose: Transform,
    wind: Option<LodMovement>,
    offsets: [Vec3; 2],
) -> Result<(Pixels, [f32; 2], usize)> {
    let mut model = LodModel::new(asset.clone());
    model.error_scale = 0.;
    let id = check.app.world_mut().spawn((model, pose)).id();
    if let Some(wind) = wind {
        check.app.world_mut().entity_mut(id).insert(wind);
    }
    let mut still = LodModel::new(other.clone());
    still.error_scale = 0.;
    let place = Transform::from_xyz(-0.25, -0.2, 0.1).with_scale(Vec3::splat(0.4));
    let still = check.app.world_mut().spawn((still, place)).id();
    check.wait()?;
    for _ in 0..3 {
        check.app.update();
    }

    let mut frame = |own: Mat4| {
        let mut entity = check.app.world_mut().entity_mut(id);
        *entity.get_mut::<Transform>().unwrap() = Transform::from_matrix(own);
        check.app.update();
        check.app.world().resource::<Time>().elapsed_secs_wrapped()
    };
    let last = frame(Mat4::from_translation(offsets[0]) * pose.to_matrix());
    let now = Mat4::from_translation(offsets[1]) * step().to_matrix() * pose.to_matrix();
    let now = frame(now);
    let (image, stored) = (check.read()?, check.stats().cached_shadow_views);
    for id in [id, still] {
        check.app.world_mut().despawn(id);
    }
    check.app.update();
    Ok((image, [last, now], stored))
}

/// The camera image, motion vectors and shadows must be the same as for an entity that moves.
fn like_moving_the_entity(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [("rock", rock(12, false)), ("card", card(&mut images))];
    let shader = wind(check, GUST);
    let other = check.add(rock(6, false).bake(baker)?);
    let turned = Transform::from_xyz(0.1, 0.05, 0.)
        .with_rotation(Quat::from_rotation_y(0.7))
        .with_scale(Vec3::new(-0.6, 0.8, 0.7));
    for (name, subject) in &subjects {
        let asset = check.add(subject.bake(baker)?);
        let assets = [&asset, &other];
        let (mut moved, mut total) = ([0; 3], [0; 3]);
        for (shot, cache) in shots()
            .iter()
            .zip([ShadowCache::Auto, ShadowCache::Off].iter().cycle())
        {
            check.look(shot);
            set_cache(check, *cache);
            let title = format!("{name}, {}, {cache:?}", shot.name);
            let wind = LodMovement::new(shader.clone(), REACH);
            let (image, times, stored) = blow(check, assets, turned, Some(wind), [Vec3::ZERO; 2])?;
            // Only the shadow of the model that stands still can be stored.
            ensure!(
                stored == usize::from(*cache == ShadowCache::Auto),
                "{title}: {stored} stored shadow maps"
            );

            let roots = [
                turned.translation,
                step().transform_point(turned.translation),
            ];
            let offsets = [0, 1].map(|i| gust(roots[i], times[i]));
            let (expected, ..) = blow(check, assets, turned, None, offsets)?;
            let difference = Difference::new(&expected, &image);
            println!("  {title}: {difference:?}");
            difference.check(&title)?;

            // The comparison must notice a model that stands still, and wrong motion vectors.
            let (calm, ..) = blow(check, assets, turned, None, [Vec3::ZERO; 2])?;
            let (jump, ..) = blow(check, assets, turned, None, [Vec3::ZERO, offsets[1]])?;
            let missing = Difference::new(&expected, &calm);
            let wrong = Difference::new(&expected, &jump);
            let shadows = missing.shadow_depth + missing.shadow_coverage;
            let own = [missing.depth + missing.coverage, shadows, wrong.motion];
            let all = [difference.both, difference.shadowed, difference.both];
            for i in 0..3 {
                moved[i] += own[i];
                total[i] += all[i];
            }
        }
        ensure!(
            (0..3).all(|i| 4 * moved[i] > total[i]),
            "{name}: too little moves, {moved:?} of {total:?}"
        );
    }
    println!("Moving triangles in the shader looks like moving the entity.");
    Ok(())
}

/// Stored shadows must follow when the wind starts, changes and stops.
fn starts_and_stops(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    // The offset doesn't depend on the time, so that captures can be compared.
    let source = "
        fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f { return vec3f(0.08, 0.05, 0.06); }
    ";
    let shader = wind(check, source);
    let asset = check.add(rock(12, false).bake(baker)?);
    check.look(&shots().remove(1));
    // Each strength lasts for four frames, long enough to store shadows.
    let strengths = [0., 1., 0.5, 0., 1.];
    let mut images = |cache| {
        set_cache(check, cache);
        let movement = LodMovement {
            strength: 0.,
            ..LodMovement::new(shader.clone(), REACH)
        };
        let mut model = LodModel::new(asset.clone());
        model.error_scale = 0.;
        let id = check.app.world_mut().spawn((model, movement)).id();
        check.wait()?;
        let mut images = vec![];
        for strength in strengths {
            let mut entity = check.app.world_mut().entity_mut(id);
            entity.get_mut::<LodMovement>().unwrap().strength = strength;
            for frame in 0..4 {
                check.app.update();
                let stored = check.stats().cached_shadow_views;
                let expected = usize::from(strength == 0. && cache == ShadowCache::Auto);
                ensure!(
                    frame < 3 || stored == expected,
                    "strength {strength}, {cache:?}: {stored} stored shadow maps"
                );
                images.push(check.read()?);
            }
        }
        check.app.world_mut().despawn(id);
        check.app.update();
        anyhow::Ok(images)
    };
    let (stored, fresh) = (images(ShadowCache::Auto)?, images(ShadowCache::Off)?);
    for i in 0..fresh.len() {
        let title = format!("strength {}, frame {}", strengths[i / 4], i % 4);
        Difference::new(&fresh[i], &stored[i]).check(&title)?;
        // Each change must be large enough to notice shadows that don't follow.
        if i % 4 == 0 && i > 0 {
            let change = Difference::new(&fresh[i - 1], &fresh[i]);
            println!("  {title}: {} shadow depths changed", change.shadow_depth);
            ensure!(change.shadow_depth > 200, "{title}: nothing changed");
        }
    }
    println!("Stored shadows follow when movement starts and stops.");
    Ok(())
}

/// Movement must stop where voxels appear,at strength zero, and in debug colours.
fn stops_before_voxels(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let shader = wind(check, GUST);
    let settings = format!("{EDGES}\ndefaults: {{ lod: [meshlets, voxlets], switch: 2 }}");
    let asset = check.add(rock(12, false).bake_with(baker, &settings)?);
    let mut shot = shots().remove(1);
    let toward = shot.camera.translation.normalize();
    // Where half of the pixels show voxels. See `joined.rs`.
    let halfway = 0.4 + 0.025 * SIDE as f32 / 2. / 0.35f32.tan() / 2.;
    let cases = [
        ("near", 1.6, HandoffMode::Auto, 1., false, true),
        ("without strength", 1.6, HandoffMode::Auto, 0., false, false),
        ("debug colours", 1.6, HandoffMode::Auto, 1., true, false),
        ("halfway", halfway, HandoffMode::Auto, 1., false, false),
        ("voxels", 1.6, HandoffMode::Voxels, 1., false, false),
    ];
    for (name, distance, mode, strength, painted, moves) in cases {
        shot.camera.translation = distance * toward;
        check.look(&shot);
        let camera = check.camera;
        if painted {
            let mut camera = check.app.world_mut().entity_mut(camera);
            camera.insert(ShowRepresentations);
        }
        let mut image = |movement: Option<LodMovement>| {
            let mut model = LodModel::new(asset.clone());
            (model.mode, model.seed) = (mode, Some(0x5a17_93c1));
            let id = check.app.world_mut().spawn(model).id();
            if let Some(movement) = movement {
                check.app.world_mut().entity_mut(id).insert(movement);
            }
            check.wait()?;
            for _ in 0..3 {
                check.app.update();
            }
            // Reading waits for the GPU, and the next frame then takes its report.
            let image = check.read()?;
            check.app.update();
            let result = (image, check.stats());
            check.app.world_mut().despawn(id);
            check.app.update();
            anyhow::Ok(result)
        };
        let wind = LodMovement {
            strength,
            ..LodMovement::new(shader.clone(), REACH)
        };
        let ((windy, stats), (calm, _)) = (image(Some(wind))?, image(None)?);
        let differs = windy.iter().zip(&calm).filter(|(a, b)| a != b).count();
        println!("  {name}: {differs} pixels moved");
        ensure!(
            if moves { differs > 500 } else { differs == 0 },
            "{name}: {differs} pixels differ from a model without movement"
        );
        // Both representations must really be there halfway.
        if name == "halfway" {
            ensure!(
                stats.camera_voxels > 0 && stats.camera_meshlets > 0,
                "{name}: {stats:?}"
            );
        }
        let mut camera = check.app.world_mut().entity_mut(camera);
        camera.remove::<ShowRepresentations>();
    }
    println!("Triangles stop moving before voxels replace them.");
    Ok(())
}

/// A shader that doesn't compile must be reported, and must not affect other models.
fn broken(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let asset = check.add(rock(6, false).bake(baker)?);
    let shader = wind(check, "fn displaced() {}");
    Errors::take();
    let wrong = LodMovement::new(shader, 1.);
    let wrong = check
        .app
        .world_mut()
        .spawn((LodModel::new(asset.clone()), wrong))
        .id();
    let good = check.app.world_mut().spawn(LodModel::new(asset)).id();
    let start = Instant::now();
    let stats = loop {
        check.app.update();
        let stats = check.stats();
        if stats.failed > 0 && stats.waiting == 1 {
            break stats;
        }
        ensure!(
            start.elapsed() < Duration::from_secs(30),
            "nothing happened {stats:?}"
        );
    };
    let errors = Errors::take();
    ensure!(
        errors.iter().any(|e| e.contains("a pipeline failed")) && stats.draws > 0,
        "{stats:?} {errors:?}"
    );
    for id in [wrong, good] {
        check.app.world_mut().despawn(id);
    }
    check.app.update();
    check.app.update();
    println!("A movement shader that doesn't compile is reported.");
    Ok(())
}

/// Voxels and far meshes must show what the function returns, and nothing else may change.
pub(super) fn colors(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = format!("{EDGES}\ndefaults: {{ lod: [meshlets, voxlets] }}");
    let asset = check.add(rock(12, false).bake_with(baker, &settings)?);
    let shot = shots().remove(1);
    let group = far::far_group(0.05, f32::INFINITY);
    let group = check.app.world_mut().spawn(group).id();
    let cases = [
        ("meshlets", HandoffMode::Mesh, None),
        ("voxels", HandoffMode::Voxels, None),
        ("far mesh", HandoffMode::Voxels, Some(group)),
    ];
    for (name, mode, group) in cases {
        let models = far::spawn(check, &asset, &[Transform::IDENTITY], &[73], group);
        let mut model = check.app.world_mut().get_mut::<LodModel>(models[0]);
        let model = model.as_mut().unwrap();
        (model.mode, model.custom) = (mode, [60, 35]);
        // Expect zeros for a far mesh because it combines several models.
        let custom = if group.is_none() {
            Vec3::new(0.6, 0.35, 0.)
        } else {
            Vec3::ZERO
        };
        far::settle(check)?;
        let mut image = |values: Vec4| {
            let mut own = check.app.world_mut().resource_mut::<LodColorValues>();
            own.0[3] = values;
            far::view(check, &shot)
        };
        let plain = image(Vec4::ZERO)?;
        let camera = shot.camera.to_matrix();
        let Projection::Perspective(lens) = &shot.projection else {
            unreachable!()
        };
        let tan = (0.5 * lens.fov).tan();
        for values in [
            Vec4::new(0.9, 1.3, 0.4, 1.),
            Vec4::new(0.45, 0.5, 0.55, 2.),
            Vec4::new(0.5, 0.45, 0.4, 3.),
            Vec4::new(0.2, 0.25, 0.3, 4.),
        ] {
            let changed = image(values)?;
            let mut covered = 0;
            for (i, (a, b)) in plain.iter().zip(&changed).enumerate() {
                // Words 6 to 8 hold the colour. The high byte of word 8 is roughness.
                ensure!(
                    a[..6] == b[..6] && a[9..] == b[9..] && a[8] >> 24 == b[8] >> 24,
                    "{name}: more than the colour of pixel {i} changed, {a:x?} {b:x?}"
                );
                if a[0] == 0 {
                    continue;
                }
                covered += 1;
                if group.is_none() && mode == HandoffMode::Mesh {
                    ensure!(a == b, "{name}: pixel {i} changed");
                    continue;
                }
                let bytes = |p: &[u32; 16]| {
                    let [r, g, b, _] = p[8].to_le_bytes().map(|v| f32::from(v) / 255.);
                    Vec3::new(r, g, b)
                };
                let color = bytes(a).powf(2.2);
                let at = UVec2::new(i as u32 % SIDE, i as u32 / SIDE).as_vec2() + 0.5;
                let at = (at / SIDE as f32 * 2. - 1.) * Vec2::new(1., -1.);
                let away = lens.near / f32::from_bits(a[0]);
                let world = camera.transform_point3((at * tan * away).extend(-away));
                let own = values.truncate();
                let expected = match values.w {
                    1. => color.zxy() * own,
                    2. => world + own,
                    4. => custom + own,
                    _ => 0.5 * unpack(a[11]) + own,
                };
                let expected = expected.clamp(Vec3::ZERO, Vec3::ONE).powf(1. / 2.2);
                // Dark colours change quickly on this scale, so allow for more rounding there.
                let most = expected.map(|v| if v < 0.2 { 0.05 } else { 0.012 });
                let apart = (bytes(b) - expected).abs();
                ensure!(
                    apart.cmple(most).all(),
                    "{name}: pixel {i} has the colour {} instead of {expected} for {values}",
                    bytes(b)
                );
            }
            ensure!(covered > 1000, "{name}: only {covered} pixels");
        }

        // Debug colours must stay readable.
        let (camera, values) = (check.camera, Vec4::new(0.9, 1.3, 0.4, 1.));
        let mut painted = |values| {
            let mut own = check.app.world_mut().resource_mut::<LodColorValues>();
            own.0[3] = values;
            let mut camera = check.app.world_mut().entity_mut(camera);
            camera.insert(ShowRepresentations);
            far::view(check, &shot)
        };
        ensure!(
            painted(values)? == painted(Vec4::ZERO)?,
            "{name}: the debug colours changed"
        );
        let mut camera = check.app.world_mut().entity_mut(camera);
        camera.remove::<ShowRepresentations>();
        far::despawn(check, models);
    }
    check.app.world_mut().despawn(group);
    check.app.update();
    println!("An app can change the colours of voxels and far meshes.");
    Ok(())
}

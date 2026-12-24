//! Checks the materials that models bring along, and what happens when an app changes them.
use super::*;

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = *check.app.world().resource::<VoxletSettings>();
    finishes(check, baker)?;
    built_in(check, baker)?;
    turned_around(check, baker)?;
    edited(check, baker)?;
    holes(check, baker)?;
    check.app.insert_resource(settings);
    Ok(())
}

/// Uses `material` for a [`Subject`]'s surface.
pub(super) fn wear<M: Material>(check: &mut Check, material: M) -> VoxletModelMaterials {
    let mut materials = check.app.world_mut().resource_mut::<Assets<M>>();
    VoxletModelMaterials::default().with(NAME, materials.add(material))
}

/// Compares roughness, reflectance, metal, occlusion and glow.
fn same_finish(a: &[u32; 16], b: &[u32; 16]) -> bool {
    let close = |a: u32, b: u32| {
        let pairs = a.to_le_bytes().into_iter().zip(b.to_le_bytes());
        pairs.into_iter().all(|(a, b)| a.abs_diff(b) <= 2)
    };
    // Glow has three nine-bit colours with a shared exponent.
    let glow = |word: u32| {
        let scale = 2f32.powi((word >> 27) as i32 - 24);
        Vec3::from_array([0, 9, 18].map(|shift| (word >> shift & 511) as f32 * scale))
    };
    let [bright, other] = [a, b].map(|p| glow(p[9]));
    let apart = (bright - other).abs().max_element();
    close(a[8], b[8]) && close(a[10], b[10]) && apart <= 0.01 + 0.02 * bright.max_element()
}

/// Models with every kind of finish that a file can describe, and the same for Bevy.
fn finished(images: &mut Assets<Image>) -> Result<Vec<(&'static str, Subject)>> {
    let glossy = {
        let mut own = rock(12, false);
        (own.material.roughness, own.material.reflectance) = (0.15, 0.8);
        (own.base.perceptual_roughness, own.base.reflectance) = (0.15, 0.8);
        own
    };
    let metal = {
        let mut own = rock(12, false);
        (own.material.metallic, own.material.roughness) = (1., 0.35);
        (own.base.metallic, own.base.perceptual_roughness) = (1., 0.35);
        own
    };
    let glowing = {
        let mut own = rock(12, false);
        own.material.emissive = Vec3::new(3., 0.8, 0.1);
        own.base.emissive = LinearRgba::rgb(3., 0.8, 0.1);
        own
    };

    // The green channel holds roughness, the blue one metal and the red one occlusion.
    let values = painted(8, false, |x, y| {
        [90 + 20 * y as u8, 60 + 24 * x as u8, 30 * y as u8, 255]
    });
    let glow = painted(8, true, |x, y| {
        let on = if (x / 2 + y / 2) % 2 == 0 { 230 } else { 40 };
        [on, 120, 12 * x as u8, 255]
    });
    let only_values = {
        let mut own = trunk(images)?;
        let map = Some(images.add(picture(&values)));
        own.base = StandardMaterial {
            base_color_texture: None,
            normal_map_texture: None,
            metallic: 1.,
            perceptual_roughness: 0.9,
            metallic_roughness_texture: map,
            ..own.base
        };
        own.material = models::Material {
            color_texture: None,
            normal_texture: None,
            metallic: 1.,
            roughness: 0.9,
            metallic_roughness_texture: Some(0),
            ..own.material
        };
        own.images = vec![values.clone()];
        own
    };
    let everything = {
        let mut own = trunk(images)?;
        let map = Some(images.add(picture(&values)));
        own.base = StandardMaterial {
            metallic: 0.8,
            perceptual_roughness: 0.7,
            metallic_roughness_texture: map.clone(),
            occlusion_texture: map,
            emissive: LinearRgba::rgb(2., 1., 0.5),
            emissive_texture: Some(images.add(picture(&glow))),
            ..own.base
        };
        own.material = models::Material {
            metallic: 0.8,
            roughness: 0.7,
            metallic_roughness_texture: Some(2),
            occlusion_texture: Some(2),
            emissive: Vec3::new(2., 1., 0.5),
            emissive_texture: Some(3),
            ..own.material
        };
        own.images.extend([values, glow]);
        own
    };
    Ok(vec![
        ("glossy", glossy),
        ("metal", metal),
        ("glowing", glowing),
        ("only a roughness map", only_values),
        ("every map", everything),
    ])
}

/// A model must look like a Bevy mesh with the same roughness, metal, occlusion and glow.
fn finishes(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    for (name, subject) in finished(&mut images)? {
        // Include the file format, which stores these settings and textures.
        let model = subject.bake(baker)?;
        let bytes = baker.read(&model, [7; 16])?.to_bytes()?;
        let asset = check.add(ModelFile::from_bytes(&bytes)?);
        let matte = Subject {
            base: Subject::plain(subject.mesh.clone(), false).base,
            ..subject.clone()
        };
        for shot in shots() {
            check.look(&shot);
            let pose = [Transform::IDENTITY];
            let expected = check.reference(&subject, &pose)?;
            let image = check.models(&asset, &pose, 0.)?;
            let title = format!("{name}, {}", shot.name);

            let count = |expected: &Pixels| {
                let both = expected.iter().zip(&image);
                let both = both.filter(|(a, b)| a[0] != 0 && b[0] != 0);
                both.filter(|(a, b)| !same_finish(a, b)).count()
            };
            let difference = Difference {
                material: count(&expected),
                ..Difference::new(&expected, &image)
            };
            println!("  {title}: {difference:?}");
            difference.check(&title)?;

            // The comparison must notice a model that ignores these settings.
            let ignored = count(&check.reference(&matte, &pose)?);
            ensure!(
                ignored > difference.both / 2,
                "{title}: only {ignored} pixels show the finish"
            );
        }
    }
    println!("Glossy, metal, glowing and textured models match Bevy's meshes.");
    Ok(())
}

/// Every meshlet normally uses a Bevy material. Only debug colours use the built-in shader.
fn built_in(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    check.look(&shots()[1]);
    let asset = check.add(rock(12, false).bake(baker)?);
    let model = check.app.world_mut().spawn(VoxletModel::new(asset)).id();
    check.wait()?;
    check.app.update();
    let stats = check.stats();
    ensure!(
        stats.material_draws > 0 && stats.material_draws == stats.draws,
        "{stats:?}"
    );
    let (world, camera) = (check.app.world_mut(), check.camera);
    world.entity_mut(camera).insert(ShowRepresentations);
    check.app.update();
    let shown = check.stats();
    ensure!(
        shown.material_draws == 0 && shown.draws == stats.draws,
        "{shown:?}"
    );
    let world = check.app.world_mut();
    world.entity_mut(camera).remove::<ShowRepresentations>();
    world.despawn(model);
    check.app.update();
    println!("Meshlets use Bevy's materials.");
    Ok(())
}

/// Editing a material to show back faces must also stop the GPU from skipping them.
fn turned_around(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [("rock", rock(24, false)), ("card", card(&mut images))];
    let behind = Transform::from_rotation(Quat::from_rotation_y(2.8));
    check.look(&shots()[1]);
    for (name, subject) in subjects {
        let sided = |two_sided: bool| StandardMaterial {
            double_sided: two_sided,
            cull_mode: (!two_sided).then_some(w::Face::Back),
            ..subject.base.clone()
        };
        let asset = check.add(subject.bake(baker)?);
        let material = check
            .app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(sided(false));
        let own = VoxletModelMaterials::default().with(NAME, material.clone());
        let mut model = VoxletModel::new(asset);
        model.error_scale = 0.;
        let world = check.app.world_mut();
        let model = world.spawn((model, own, behind)).id();
        check.wait()?;

        let mut seen = vec![];
        for two_sided in [false, true, false] {
            let mut materials = check
                .app
                .world_mut()
                .resource_mut::<Assets<StandardMaterial>>();
            *materials.get_mut(&material).unwrap() = sided(two_sided);
            // The GPU's counts arrive a few frames late.
            for _ in 0..4 {
                check.app.update();
                check.read()?;
            }
            let stats = check.stats();
            let image = check.read()?;
            let reference = Subject {
                base: sided(two_sided),
                ..subject.clone()
            };
            seen.push((
                stats.camera_meshlets + stats.hidden_meshlets,
                image.iter().filter(|p| p[0] != 0).count(),
                image,
            ));
            let title = format!("{name}, two-sided {two_sided}");
            compare_still(check, &title, &reference, behind, &seen[seen.len() - 1].2)?;
        }
        let [first, second, third] = &seen[..] else {
            unreachable!()
        };
        ensure!(
            second.0 > first.0 && (name == "rock" || first.1 == 0 && second.1 > 1000),
            "{name}: back faces stayed hidden, {first:?} {second:?}",
            first = (first.0, first.1),
            second = (second.0, second.1)
        );
        ensure!(
            third.0 == first.0 && third.2 == first.2,
            "{name}: the edit can't be undone"
        );
        check.app.world_mut().despawn(model);
        check.app.update();
    }
    println!("Editing a material changes which meshlets are drawn.");
    Ok(())
}

/// Compares an image of a resting model with the same mesh drawn by Bevy.
fn compare_still(
    check: &mut Check,
    title: &str,
    subject: &Subject,
    pose: Transform,
    image: &Pixels,
) -> Result<()> {
    let covered = |image: &Pixels| image.iter().filter(|p| p[0] != 0).count();
    let world = check.app.world_mut();
    let mesh = world
        .resource_mut::<Assets<Mesh>>()
        .add(subject.moved(pose.to_matrix()));
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(subject.base.clone());
    // Hide the model meanwhile. It would cover the mesh.
    let mut models = world.query_filtered::<&mut Visibility, With<VoxletModel>>();
    models
        .iter_mut(world)
        .for_each(|mut v| *v = Visibility::Hidden);
    let parts = (Mesh3d(mesh), MeshMaterial3d(material), NoFrustumCulling);
    let reference = world.spawn(parts).id();
    for _ in 0..3 {
        check.app.update();
    }
    let expected = check.read()?;
    let world = check.app.world_mut();
    world.despawn(reference);
    let mut models = world.query_filtered::<&mut Visibility, With<VoxletModel>>();
    models
        .iter_mut(world)
        .for_each(|mut v| *v = Visibility::Inherited);
    check.app.update();

    if covered(&expected) == 0 {
        ensure!(covered(image) == 0, "{title}: Bevy draws nothing here");
        return Ok(());
    }
    Difference::new(&expected, image).check(title)
}

/// After an edit, a model must keep its old look while a new texture loads. It must also come
/// back once a material that can't be drawn is repaired.
fn edited(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut subject = rock(12, false);
    subject.material.keep_uvs = true;
    check.look(&shots()[0]);
    let asset = check.add(subject.bake(baker)?);
    let world = check.app.world_mut();
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(subject.base.clone());
    let own = VoxletModelMaterials::default().with(NAME, material.clone());
    let model = world.spawn((VoxletModel::new(asset), own)).id();
    let edit = |check: &mut Check, new: StandardMaterial| {
        let world = check.app.world_mut();
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        *materials.get_mut(&material).unwrap() = new;
    };
    check.wait()?;
    check.app.update();
    let before = check.read()?;

    // No image exists for this handle yet.
    let late = check
        .app
        .world()
        .resource::<Assets<Image>>()
        .reserve_handle();
    let textured = StandardMaterial {
        base_color_texture: Some(late.clone()),
        ..subject.base.clone()
    };
    edit(check, textured);
    for frame in 0..10 {
        check.app.update();
        ensure!(
            check.read()? == before,
            "frame {frame}: the model changed before its texture arrived"
        );
    }
    let paint = painted(8, true, |x, _| [20 * x as u8, 200, 40, 255]);
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    images.insert(late.id(), picture(&paint))?;
    for _ in 0..4 {
        check.app.update();
    }
    let difference = Difference::new(&before, &check.read()?);
    ensure!(
        difference.coverage == 0 && difference.material > difference.both * 9 / 10,
        "the new texture doesn't show {difference:?}"
    );

    let blended = StandardMaterial {
        alpha_mode: AlphaMode::Blend,
        ..subject.base.clone()
    };
    edit(check, blended);
    check.app.update();
    check.app.update();
    let stats = check.stats();
    ensure!(stats.failed == 1 && stats.draws == 0, "{stats:?}");
    edit(check, subject.base.clone());
    check.app.update();
    check.wait()?;
    check.app.update();
    ensure!(
        check.read()? == before,
        "the repaired material looks different"
    );

    check.app.world_mut().despawn(model);
    check.app.update();
    println!("Edited materials wait for their textures, and can be repaired.");
    Ok(())
}

/// Editing or replacing a material with holes must also update stored shadows.
fn holes(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subject = card(&mut images);
    let cut = |cutoff| StandardMaterial {
        alpha_mode: AlphaMode::Mask(cutoff),
        ..subject.base.clone()
    };
    check.look(&shots()[0]);
    let asset = check.add(subject.bake(baker)?);
    let model = check.app.world_mut().spawn(VoxletModel::new(asset)).id();
    let shadow = |image: &Pixels| -> Vec<u32> { image.iter().map(|p| p[4]).collect() };

    // Draws the shadow in this frame, after two frames for the change to arrive.
    let fresh = |check: &mut Check| -> Result<Vec<u32>> {
        let mut settings = check.app.world_mut().resource_mut::<VoxletSettings>();
        settings.shadow_cache = ShadowCache::Off;
        check.wait()?;
        check.app.update();
        let image = check.read()?;
        let mut settings = check.app.world_mut().resource_mut::<VoxletSettings>();
        settings.shadow_cache = ShadowCache::Auto;
        for _ in 0..6 {
            check.app.update();
        }
        ensure!(check.stats().cached_shadow_views > 0, "nothing was stored");
        ensure!(
            shadow(&check.read()?) == shadow(&image),
            "the stored shadow differs from a new one"
        );
        Ok(shadow(&image))
    };
    let own = fresh(check)?;

    // Start with a stored shadow each time, then change the material and look again.
    let filled = check
        .app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(cut(0.2));
    type Change<'a> = Box<dyn Fn(&mut World) + 'a>;
    let edit = |cutoff: f32| {
        let (filled, material) = (filled.clone(), cut(cutoff));
        move |world: &mut World| {
            let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
            *materials.get_mut(&filled).unwrap() = material.clone();
        }
    };
    let worn = VoxletModelMaterials::default().with(NAME, filled.clone());
    let changes: [(&str, bool, Change); 4] = [
        (
            "replaced",
            true,
            Box::new(|world| {
                world.entity_mut(model).insert(worn.clone());
            }),
        ),
        ("edited to have holes", false, Box::new(edit(0.75))),
        ("edited to be solid", true, Box::new(edit(0.2))),
        (
            "returned to its own",
            false,
            Box::new(|world| {
                let mut own = world.get_mut::<VoxletModelMaterials>(model).unwrap();
                own.remove(NAME);
            }),
        ),
    ];
    let covered = |shadow: &[u32]| shadow.iter().filter(|&&d| d != 0).count();
    for (name, solid, change) in changes {
        change(check.app.world_mut());
        check.wait()?;
        check.app.update();
        let image = shadow(&check.read()?);
        ensure!(
            image == fresh(check)?,
            "{name}: the stored shadow is out of date"
        );
        let more = covered(&image) > covered(&own) + 200;
        ensure!(
            if solid { more } else { image == own },
            "{name}: {} shadow pixels, originally {}",
            covered(&image),
            covered(&own)
        );
    }
    check.app.world_mut().despawn(model);
    check.app.update();
    println!("Stored shadows follow changes to a material.");
    Ok(())
}

//! Checks the colours of vertices and placements in triangles, voxels and saved files.
use super::*;
use bevy_lodlets::LodMovement;

/// Assign colours by position. Channels reach 3 to exercise the final colour limit.
fn paint(subject: &mut Subject) {
    let points = subject.mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap();
    let color = |&[x, y, z]: &[f32; 3]| {
        let wave = |v: f32| 1.6 + 1.4 * (5. * v).sin();
        [wave(x + 0.3 * z), wave(y), wave(z - x), 1.]
    };
    let colors: Vec<_> = points.as_float3().unwrap().iter().map(color).collect();
    subject.mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
}

/// Place two copies side by side with different tints.
fn pair(mut subject: Subject) -> Subject {
    let place =
        |x| Mat4::from_translation(Vec3::new(x, 0., 0.)) * Mat4::from_scale(Vec3::splat(0.5));
    subject.placements = vec![place(-0.25), place(0.25)];
    subject.tints = vec![Vec3::new(1.5, 0.6, 0.4), Vec3::new(0.3, 0.8, 1.9)];
    subject
}

/// Six copies in two rows, each with a colour of its own.
fn crowd(mut subject: Subject) -> Subject {
    let place = |i: u32| {
        let at = Vec3::new(0.3 * (i % 3) as f32 - 0.3, 0.4 * (i / 3) as f32 - 0.2, 0.);
        Mat4::from_translation(at) * Mat4::from_scale(Vec3::splat(0.35))
    };
    subject.placements = (0..6).map(place).collect();
    let tint = |i: u32| Vec3::new(0.3 * i as f32, 1.5 - 0.25 * i as f32, 0.4 + (i % 2) as f32);
    subject.tints = (0..6).map(tint).collect();
    subject
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    like_bevy(check, baker)?;
    limited_last(check, baker)?;
    voxels_match(check, baker)
}

/// Compare against Bevy meshes with the placement tint multiplied into each vertex colour.
fn like_bevy(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let mut subjects = vec![];
    for (name, subject) in [
        ("rock", pair(rock(12, false))),
        ("card", pair(card(&mut images))),
        ("trunk", trunk(&mut images)?),
    ] {
        let mut both = subject.clone();
        paint(&mut both);
        // Leave the last trunk untinted.
        both.tints = vec![Vec3::new(1.5, 0.6, 0.4), Vec3::new(0.3, 0.8, 1.9)];
        let vertices = Subject {
            tints: vec![],
            ..both.clone()
        };
        let placements = Subject {
            tints: both.tints.clone(),
            ..subject
        };
        subjects.extend([
            (format!("{name}, vertices"), vertices),
            (format!("{name}, placements"), placements),
            (format!("{name}, both"), both),
        ]);
    }

    subjects.push(("six rocks".into(), crowd(rock(6, false))));

    // Exercise the moving model shader without changing any vertex positions.
    let still = "fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f { return vec3f(0.); }";
    let mut shaders = check.app.world_mut().resource_mut::<Assets<Shader>>();
    let still = LodMovement::new(shaders.add(LodMovement::shader_from_wgsl(still)), 0.01);

    for (name, subject) in &subjects {
        let model = subject.bake(baker)?;
        ensure!(
            model.lods.len() == 1,
            "{name}: copies don't share their meshlets"
        );
        let bytes = baker.read(&model, [7; 16])?.to_bytes()?;
        let direct = check.add(model);
        let loaded = check.add(ModelFile::from_bytes(&bytes)?);
        let mut plain = subject.clone();
        plain.mesh.remove_attribute(Mesh::ATTRIBUTE_COLOR);
        plain.tints.clear();
        for shot in shots() {
            check.look(&shot);
            let pose = [Transform::from_scale(Vec3::new(1., -0.8, 0.9))];
            let title = format!("{name}, {}", shot.name);
            let image = check.compare(&title, subject, &direct, &pose)?;
            ensure!(
                alike(&image, &check.models(&loaded, &pose, 0.)?),
                "{title}: the file looks different"
            );
            let moving = check.film(|world, parent| {
                let mut model = LodModel::new(direct.clone());
                model.error_scale = 0.;
                world.spawn((model, still.clone(), pose[0], ChildOf(parent)));
            })?;
            let difference = Difference::new(&image, &moving);
            difference.check(&format!("{title}, moving"))?;

            // The comparison must notice missing colours.
            let missing = Difference::new(&check.reference(&plain, &pose)?, &image);
            ensure!(
                missing.material > missing.both / 2,
                "{title}: the colours don't show {missing:?}"
            );
        }
    }
    println!("Colours of vertices and placements match Bevy, also in saved and moving models.");
    Ok(())
}

/// Cap each channel at 1 only after multiplying all three factors.
fn limited_last(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    check.look(&shots()[0]);
    let film = |check: &mut Check, base: f32, vertex: f32, tint: f32| -> Result<[Pixels; 2]> {
        let mut own = rock(12, false);
        own.material.color = Vec3::splat(base).extend(1.);
        let count = own.mesh.count_vertices();
        let colors = vec![[vertex, vertex, vertex, 1.]; count];
        own.mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
        own.tints = vec![Vec3::splat(tint)];
        let model = own.bake_with(baker, &joined::settings("meshlets, voxlets"))?;
        let asset = check.add(model);
        let mut image = |mode| joined::film(check, &asset, &[Transform::IDENTITY], mode);
        Ok([image(HandoffMode::Mesh)?, image(HandoffMode::Voxels)?])
    };
    // The products are 0.5, 0.5 and 8. Only the last should be capped at 1.
    for (factors, last) in [
        ([0.1, 4., 1.25], 0.5),
        ([0.05, 2.5, 4.], 0.5),
        ([0.5, 4., 4.], 1.),
    ] {
        let [base, vertex, tint] = factors;
        let expected = (255. * f32::powf(last, 1. / 2.2)).round() as u8;
        for (image, name) in film(check, base, vertex, tint)?
            .iter()
            .zip(["mesh", "voxels"])
        {
            let mut covered = 0;
            for pixel in image.iter().filter(|p| p[0] != 0) {
                let color = &pixel[8].to_le_bytes()[..3];
                ensure!(
                    color.iter().all(|c| c.abs_diff(expected) <= 2),
                    "{name}, {factors:?}: {color:?} instead of {expected}"
                );
                covered += 1;
            }
            ensure!(covered > 1000, "{name}: only {covered} pixels");
        }
    }
    println!("Only the product of all colours is limited to 1.");
    Ok(())
}

/// Compare average triangle and voxel colours separately for each placement.
fn voxels_match(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut subject = pair(rock(24, false));
    paint(&mut subject);
    let [left, right] = same_average(
        check,
        subject.bake_with(baker, &joined::settings("meshlets, voxlets"))?,
    )?;
    ensure!(
        left.x > 2. * right.x && right.z > 2. * left.z,
        "both copies look alike: {left} {right}"
    );

    // Keep the tinted rock on the left and add an uncoloured mesh on the right.
    let mut other = pair(rock(12, false));
    other.placements.remove(0);
    other.tints.clear();
    let mut model = subject.model()?;
    model.scene.placements.truncate(1);
    let mut plain = other.model()?;
    plain.scene.placements[0].surface = 1;
    model.scene.surfaces.append(&mut plain.scene.surfaces);
    model.scene.placements.append(&mut plain.scene.placements);
    model.meshes.append(&mut plain.meshes);
    let config = ModelConfig::from_yaml(&joined::settings("meshlets, voxlets"))?;
    let source = baker.importer().upload(&model)?.finish()?;
    let plan = ModelPlan::new(&source.scene, &config)?;
    let [first, second] = same_average(check, baker.bake(&source, &plan, &config)?)?;
    // Both rocks have this material colour.
    let base = Vec3::new(0.36, 0.24, 0.17);
    ensure!(
        (first - left).abs().max_element() < 0.02 && (second - base).abs().max_element() < 0.01,
        "colours leak between meshes: {first} {second}"
    );
    println!("Voxels keep the colours of the triangles.");
    Ok(())
}

/// Compare average triangle and voxel colours in each half of the image.
/// Return the triangle averages for the left and right halves.
fn same_average(check: &mut Check, model: GpuModel) -> Result<[Vec3; 2]> {
    let asset = check.add(model);
    check.look(&shots()[0]);
    let mut image = |mode| joined::film(check, &asset, &[Transform::IDENTITY], mode);
    let triangles = image(HandoffMode::Mesh)?;
    let voxels = image(HandoffMode::Voxels)?;

    // Skip pixels where the depths differ by more than a voxel. Near thin edges, one
    // representation can show the front of the rock while the other shows the back.
    let color = |p: &[u32; 16]| {
        let [r, g, b, _] = p[8].to_le_bytes().map(|v| f32::from(v) / 255.);
        Vec3::new(r, g, b).powf(2.2)
    };
    let mut copies = [(0, Vec3::ZERO, Vec3::ZERO); 2];
    for (i, (a, b)) in triangles.iter().zip(&voxels).enumerate() {
        // The view is 11.99 units deep.
        let apart = 11.99 * (f32::from_bits(a[0]) - f32::from_bits(b[0])).abs();
        if a[0] != 0 && b[0] != 0 && apart < 0.025 {
            let own = &mut copies[usize::from(i as u32 % SIDE >= SIDE / 2)];
            *own = (own.0 + 1, own.1 + color(a), own.2 + color(b));
        }
    }
    let averages = copies.map(|(count, a, b)| (count, a / count as f32, b / count as f32));
    println!("  pixels and average colours: {averages:?}");
    for (count, a, b) in averages {
        ensure!(
            count > 400 && (a - b).abs().cmple(0.03 * a + 0.004).all(),
            "voxels have the average colour {b} instead of {a} in {count} pixels"
        );
    }
    Ok(averages.map(|(_, triangles, _)| triangles))
}

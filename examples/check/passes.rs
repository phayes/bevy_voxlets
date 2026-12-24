//! Bitwise regression checks for optional tile list passes.
use super::*;

// All comparisons use fixed optical seeds, unmodified assets and the same
// list policy. Validate the raw deferred payload and normals as well as
// camera and shadow depth, routing and motion. Never accept a fallback.
pub(super) fn check_passes(
    app: &mut App,
    probe: &Probe,
    clip: bool,
    variants: &[u8],
) -> Result<()> {
    let d = app.world().resource::<RenderDevice>().clone();
    let original = *app.world().resource::<VoxletSettings>();
    let previous = app.world_mut().remove_resource::<VoxletPassExperiment>();
    app.insert_resource(VoxletPassExperiment::default());
    select(app, VoxletTraversal::TileLists, clip);
    app.update();
    app.update();
    // Treat both signs of zero as identical motion when comparing passes bit for bit.
    let read = || -> Result<Vec<[u32; 16]>> {
        let mut pixels = probe.raw(d.wgpu_device())?;
        for motion in pixels.iter_mut().flat_map(|p| &mut p[1..3]) {
            *motion = (f32::from_bits(*motion) + 0.).to_bits();
        }
        Ok(pixels)
    };
    let expected = read()?;
    ensure!(expected.iter().any(|p| p[0] != 0), "empty reference");
    for &bits in variants {
        let trial = VoxletPassExperiment {
            split_visibility: bits & 1 != 0,
            camera_masks: bits & 2 != 0,
            shadow_masks: bits & 4 != 0,
        };
        app.insert_resource(trial);
        app.update();
        let s = app.sub_app(RenderApp).world().resource::<VoxletStats>();
        ensure!(
            s.indexed_views == 2
                && s.index_fallback_views == 0
                && s.pass_fallback_views == 0
                && s.visibility_bytes
                    == usize::from(trial.split_visibility) * 8 * (SIDE * SIDE) as usize
                && (s.camera_mask_bytes > 0) == trial.camera_masks
                && (s.shadow_mask_bytes > 0) == trial.shadow_masks,
            "inactive trial {trial:?}: {s:?}"
        );
        let actual = read()?;
        if let Some((i, (a, b))) = actual
            .iter()
            .zip(&expected)
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            anyhow::bail!("{trial:?} clip={clip} changed pixel {i}: {a:?} vs {b:?}");
        }
    }
    app.insert_resource(original);
    app.world_mut().remove_resource::<VoxletPassExperiment>();
    if let Some(previous) = previous {
        app.insert_resource(previous);
    }
    Ok(())
}

// Two large slabs are already present. Cross the automatic list threshold
// with small overlapping camera-only proxies, then drop back below it.
pub(super) fn check_automatic_split(app: &mut App, probe: &Probe) -> Result<()> {
    let device = app.world().resource::<RenderDevice>().clone();
    let asset = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(slab());
    let mut extra = Vec::new();
    for i in 0..1022 {
        let mut item = Voxlet::new(asset.clone());
        item.seed = Some(8000 + i);
        item.cast_shadows = false;
        let pose = Transform::from_xyz(
            (i % 32) as f32 / 32. - 0.5,
            (i / 32) as f32 / 32. - 0.5,
            1. + (i % 29) as f32 * 0.03,
        )
        .with_scale(Vec3::splat(0.03));
        extra.push(app.world_mut().spawn((item, pose)).id());
    }
    select(app, VoxletTraversal::Auto, true);
    let stats = |app: &App| *app.sub_app(RenderApp).world().resource::<VoxletStats>();
    for masks in [false, true] {
        if masks {
            // Same proxy extent, enough grid depth for automatic masks.
            let grid = Grid {
                lower: Vec3::splat(-0.5),
                edge: 0.25,
                dims: UVec3::splat(16),
            };
            let packed = [0x66aa88, 0x3c00, 0x3c000000, 0x3c000000, 8f32.to_bits(), 0];
            let field = Level::pack(grid, Fit::Scalar, (0..256).map(|i| (i, packed)))?;
            let volume = VoxletAsset::from(Voxels::exact([8; 16], vec![field])?);
            app.world_mut()
                .resource_mut::<Assets<VoxletAsset>>()
                .insert(asset.id(), volume)
                .unwrap();
        }
        app.insert_resource(VoxletPassExperiment::default());
        app.update();
        app.update();
        let baseline = stats(app);
        ensure!(
            baseline.indexed_views == 1
                && baseline.visibility_bytes == 0
                && baseline.camera_mask_bytes == 0,
            "{baseline:?}"
        );
        let expected = probe.raw(device.wgpu_device())?;
        app.world_mut().remove_resource::<VoxletPassExperiment>();
        app.update();
        let split = stats(app);
        ensure!(
            split.indexed_views == 1
                && split.visibility_bytes == 8 * (SIDE * SIDE) as usize
                && split.camera_mask_bytes == usize::from(masks) * 1024 * 32
                && split.shadow_mask_bytes == 0
                && split.index_fallback_views == 0
                && split.pass_fallback_views == 0,
            "automatic pass mismatch: {split:?}"
        );
        ensure!(
            probe.raw(device.wgpu_device())? == expected,
            "automatic passes changed attachments"
        );
    }
    app.world_mut().despawn(extra.pop().unwrap());
    app.update();
    let direct = stats(app);
    ensure!(
        direct.indexed_views == 0 && direct.visibility_bytes == 0,
        "{direct:?}"
    );
    for id in extra {
        app.world_mut().despawn(id);
    }
    println!(
        "Automatic visibility and masks matched single-pass lists and switched off below 1024 placements."
    );
    Ok(())
}

pub(super) fn check_projection(
    app: &mut App,
    probe: &Probe,
    camera: Entity,
    c: Entity,
    opaque: [u32; 6],
) -> Result<()> {
    let device = app.world().resource::<RenderDevice>().clone();
    // A mask that always returns true would also match the images above.
    // The sparse fixture has a full-screen proxy with known empty regions.
    let work = VoxletWorkProbe::new(device.wgpu_device());
    let counts = work.readback().clone();
    app.sub_app_mut(RenderApp).insert_resource(work);
    check_passes(app, probe, true, &[7])?;
    let rays = read_words(device.wgpu_device(), &counts)?[0][0];
    ensure!(
        rays > 0 && rays < SIDE * SIDE,
        "sparse mask did not reject empty regions"
    );
    app.sub_app_mut(RenderApp)
        .world_mut()
        .remove_resource::<VoxletWorkProbe>();
    println!("Sparse brick traversal passed in both directions.");
    // Perspective and an offset, partial-tile viewport exercise absolute
    // positions in the visibility target and local positions in the mask.
    let ortho = app.world().get::<Projection>(camera).unwrap().clone();
    app.world_mut().get_mut::<Camera>(camera).unwrap().viewport = Some(bevy::camera::Viewport {
        physical_position: UVec2::new(9, 13),
        physical_size: UVec2::new(109, 99),
        ..default()
    });
    app.world_mut()
        .entity_mut(camera)
        .insert(Projection::Perspective(PerspectiveProjection {
            fov: 0.25,
            near: 0.01,
            far: 12.,
            ..default()
        }));
    let original = *app.world().resource::<VoxletSettings>();
    // Large empty regions force the grouped directory when enabled.
    let hollow = Grid {
        lower: Vec3::splat(-0.5),
        edge: 1. / 32.,
        dims: UVec3::splat(32),
    };
    let cells = (0..hollow.cells())
        .filter(|&i| {
            let p = hollow.coords(i);
            (p.z == 8 && (p.x.is_multiple_of(5) || p.y % 7 == 2))
                || (p.z == 16 && p.x == 16 && p.y == 16)
        })
        .map(|i| (i, opaque));
    let field = Level::pack(hollow, Fit::Scalar, cells)?;
    let sample = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(VoxletAsset::from(Voxels::exact([3; 16], vec![field])?));
    app.world_mut().get_mut::<Voxlet>(c).unwrap().asset = sample;
    let saved_pose = *app.world().get::<Transform>(c).unwrap();
    app.world_mut().get_mut::<Transform>(c).unwrap().rotation = Quat::from_rotation_y(0.43);
    for (encoding, sparse) in [
        (VoxletEncoding::Original, false),
        (VoxletEncoding::Lossless, false),
        (VoxletEncoding::Lossless, true),
        (VoxletEncoding::Compact, true),
    ] {
        let mut s = app.world_mut().resource_mut::<VoxletSettings>();
        s.encoding = encoding;
        s.sparse_directory = sparse;
        check_passes(app, probe, true, &[1, 2, 4, 7])?;
    }
    // One occupied cell straddles the eye. Its mask must conservatively
    // retain all pixels, including rays through the rest of the grid.
    *app.world_mut().get_mut::<Transform>(c).unwrap() = Transform::from_xyz(0., 0., 4.99);
    check_passes(app, probe, true, &[6, 7])?;
    // Optional local bakes cover directional extinction, SGGX materials
    // and multiple field offsets without an asset dependency in CI.
    let mut models = Vec::new();
    for (i, file) in std::env::args_os().skip(1).enumerate() {
        let data = Voxels::decode(&std::fs::read(&file)?)?;
        let g = data.levels()[0].grid();
        let mid = (g.lower + g.upper()) * 0.5;
        let scale = 0.92 / (g.upper() - g.lower).max_element();
        let rotation = Quat::from_rotation_y(i as f32 * 0.37);
        let pose = Transform {
            translation: Vec3::new(0.09 * (i as f32).sin(), 0., -0.15 * i as f32)
                - rotation * (mid * scale),
            scale: Vec3::splat(scale),
            rotation,
        };
        let asset = app
            .world_mut()
            .resource_mut::<Assets<VoxletAsset>>()
            .add(VoxletAsset::from(data));
        let mut model = Voxlet::new(asset);
        model.seed = Some(400 + i as u32);
        model.blend_levels = true;
        models.push(app.world_mut().spawn((model, pose)).id());
    }
    if !models.is_empty() {
        app.world_mut().entity_mut(c).insert(Visibility::Hidden);
        for encoding in [VoxletEncoding::Original, VoxletEncoding::Compact] {
            let mut s = app.world_mut().resource_mut::<VoxletSettings>();
            s.encoding = encoding;
            s.sparse_directory = encoding == VoxletEncoding::Compact;
            s.upload_bytes_per_frame = s.resident_bytes;
            check_passes(app, probe, true, &[1, 2, 4, 6, 7])?;
        }
        println!(
            "{} local bakes matched in original and compact layouts.",
            models.len()
        );
        for entity in models {
            app.world_mut().despawn(entity);
        }
        app.world_mut().entity_mut(c).insert(Visibility::Inherited);
    }
    *app.world_mut().get_mut::<Transform>(c).unwrap() = saved_pose;
    app.insert_resource(original);
    app.world_mut().get_mut::<Camera>(camera).unwrap().viewport = None;
    app.world_mut().entity_mut(camera).insert(ortho);
    // Restore the previous projection before recording static velocities.
    app.update();
    println!("Visibility resolve and projected camera and shadow masks match unmodified lists.");
    Ok(())
}

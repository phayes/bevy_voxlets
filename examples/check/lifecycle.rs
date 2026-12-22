//! Shared-handle reload and eviction through real camera and cascade passes.
use super::*;

fn replacement() -> Result<VoxletAsset> {
    let grid = Grid {
        lower: Vec3::splat(-0.5),
        edge: 0.25,
        dims: UVec3::splat(4),
    };
    let red = [0x0000ff, 0x3c00, 0x3c000000, 0x3c000000, 12f32.to_bits(), 0];
    let level = Level::pack(grid, Fit::Scalar, [(0, red), (5, red), (58, red)])?;
    // Deliberately match the old source hash. Identity alone cannot detect a change.
    Ok(Voxels::exact([0; 32], vec![level])?.into())
}

fn stats(app: &App) -> VoxletStats {
    *app.sub_app(RenderApp).world().resource::<VoxletStats>()
}

pub(super) fn verify(app: &mut App, probe: &Probe) -> Result<()> {
    let saved = *app.world().resource::<VoxletSettings>();
    let device = app.world().resource::<RenderDevice>().clone();
    let read = || probe.raw(device.wgpu_device());
    let asset = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(slab());
    let mut source = Voxlet::new(asset.clone());
    source.seed = Some(73);
    let first = app.world_mut().spawn(source.clone()).id();
    let other = app
        .world_mut()
        .spawn((source, Transform::from_xyz(0., 0., -1.4)))
        .id();
    select(app, VoxletTraversal::TileLists, true);
    app.world_mut()
        .resource_mut::<VoxletSettings>()
        .shadow_cache = ShadowCache::Auto;
    for _ in 0..8 {
        app.update();
    }
    let original = read()?;
    let state = stats(app);
    ensure!(
        state.cached_shadow_views == 1
            && state.indexed_views > 0
            && state.resident_levels == 2
            && state.instances == 2
            && state.assets == 1,
        "expected shared resident data and a cached cascade {state:?}"
    );
    let small = replacement()?;
    let size = small.data().levels()[0].byte_len();
    app.world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .insert(asset.id(), small)?;
    app.update();
    let changed = read()?;
    let state = stats(app);
    ensure!(
        state.indexed_views == 2
            && state.cached_shadow_views == 0
            && state.shadow_cache_bytes == 0
            && state.resident_levels == 1
            && state.resident_bytes == size
            && state.uploaded_bytes == size,
        "stale replacement state {state:?}"
    );
    for channel in [0, 4] {
        ensure!(
            changed.iter().any(|p| p[channel] != 0)
                && changed
                    .iter()
                    .zip(&original)
                    .any(|(p, q)| p[channel] != q[channel]),
            "reload failed to change attachment {channel}"
        );
    }
    // Check every sample against a fresh direct draw of the new data.
    select(app, VoxletTraversal::PerInstance, true);
    app.update();
    ensure!(
        read()? == changed,
        "indexed reload disagrees with direct draw"
    );
    select(app, VoxletTraversal::TileLists, true);
    app.world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .insert(asset.id(), slab())?;
    app.update();
    ensure!(
        read()? == original && stats(app).cached_shadow_views == 0,
        "reverse reload changed coverage or kept stale shadows"
    );
    // Missing CPU data on a standalone placement is distinct from a
    // failed GPU admission. It is counted once per instance, not per view.
    let old = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .remove(asset.id())
        .unwrap();
    app.update();
    let state = stats(app);
    ensure!(
        state.unloaded_instances == 2
            && state.missing_instances == 0
            && state.resident_levels == 0
            && state.index_bytes == 0
            && state.shadow_cache_bytes == 0,
        "stale standalone fields {state:?}"
    );
    ensure!(read()?.iter().all(|p| p[0] == 0 && p[4] == 0));
    app.world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .insert(asset.id(), old)?;
    app.update();
    ensure!(stats(app).unloaded_instances == 0 && read()? == original);
    let mut fallback = None;
    for _ in 0..3 {
        {
            let mut s = app.world_mut().resource_mut::<VoxletSettings>();
            s.upload_bytes_per_frame = 0;
            s.resident_bytes = 0;
        }
        app.update();
        let state = stats(app);
        ensure!(
            state.resident_levels == 1
                && state.resident_bytes == 32
                && state.pinned_excess_bytes == 32
                && state.uploaded_bytes == 0
                && state.fallback_instances > 0
                && state.missing_instances == 0,
            "pinned mip lost under pressure {state:?}"
        );
        let low = read()?;
        ensure!(low != original && low.iter().any(|p| p[0] != 0) && low.iter().any(|p| p[4] != 0));
        ensure!(
            *fallback.get_or_insert_with(|| low.clone()) == low,
            "unstable shared fallback"
        );
        app.world_mut()
            .resource_mut::<VoxletSettings>()
            .resident_bytes = 4096;
        app.update();
        ensure!(read()? == low && stats(app).uploaded_bytes == 0);
        app.world_mut()
            .resource_mut::<VoxletSettings>()
            .upload_bytes_per_frame = 32;
        app.update();
        let state = stats(app);
        ensure!(
            state.resident_levels == 2
                && state.uploaded_bytes == 32
                && state.missing_instances == 0
                && read()? == original,
            "refinement was not shared {state:?}"
        );
    }
    app.world_mut().despawn(first);
    app.update();
    ensure!(
        stats(app).instances == 1
            && stats(app).uploaded_bytes == 0
            && stats(app).resident_levels == 2
    );
    app.world_mut().despawn(other);
    for _ in 0..2 {
        app.update();
    }
    let state = stats(app);
    ensure!(
        state.instances == 0
            && state.assets == 0
            && state.resident_levels == 0
            && state.resident_bytes == 0
            && state.field_bytes == 0
            && state.index_bytes == 0
            && state.shadow_cache_bytes == 0
            && state.shared_bytes == 0,
        "idle allocations remain {state:?}"
    );
    ensure!(
        read()?.iter().all(|p| p[0] == 0 && p[4] == 0),
        "stale view after despawn"
    );
    *app.world_mut().resource_mut::<VoxletSettings>() = saved;
    println!(
        "Shared fields, same-handle reload, indexed shadows, eviction and final release passed."
    );
    Ok(())
}

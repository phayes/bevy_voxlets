//! Streamed refinement against the ordinary loader, with reads that stall,
//! fail, return damaged bytes or arrive after their asset was replaced.
use super::*;
use std::{
    future::poll_fn,
    ops::Range,
    sync::{Arc, Mutex},
    task::{Poll, Waker},
    time::Duration,
};
use voxlets_core::{
    Error,
    encoding::Profile,
    stream::{self, Layout, Options},
};

#[derive(Default)]
struct Control {
    closed: bool,
    damage: bool,
    fail: bool,
    finer_reads: usize,
    wakers: Vec<Waker>,
}

/// Memory-backed file whose finer mips can be held back.
struct Gate {
    bytes: MemoryRanges,
    head: u64,
    control: Mutex<Control>,
}
impl Gate {
    fn new(bytes: &[u8]) -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            head: stream::Directory::decode(bytes)?.head_len(),
            bytes: MemoryRanges(bytes.into()),
            control: default(),
        }))
    }
    fn set(&self, change: impl FnOnce(&mut Control)) {
        let mut c = self.control.lock().unwrap();
        change(&mut c);
        if !c.closed {
            c.wakers.drain(..).for_each(Waker::wake);
        }
    }
    fn finer_reads(&self) -> usize {
        self.control.lock().unwrap().finer_reads
    }
    fn asset(self: &Arc<Self>) -> Result<VoxletAsset> {
        Ok(bevy::tasks::block_on(VoxletAsset::open(self.clone()))?)
    }
}
impl RangeSource for Gate {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            let finer = range.end > self.head;
            if finer {
                poll_fn(|cx| {
                    let mut c = self.control.lock().unwrap();
                    if c.closed {
                        c.wakers.push(cx.waker().clone());
                        return Poll::Pending;
                    }
                    Poll::Ready(())
                })
                .await;
            }
            let mut bytes = self.bytes.read(range).await?;
            if finer {
                let mut c = self.control.lock().unwrap();
                c.finer_reads += 1;
                if c.fail {
                    return Err(std::io::Error::other("simulated read failure"));
                }
                if c.damage {
                    let middle = bytes.len() / 2;
                    bytes[middle] ^= 1;
                }
            }
            Ok(bytes)
        })
    }
}

#[cfg(feature = "zstd")]
fn compress(raw: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    stream::frames::Encoder::new(3)?.compress(raw)
}
#[cfg(not(feature = "zstd"))]
fn compress(_: &[u8]) -> Result<Option<Vec<u8>>, Error> {
    Ok(None)
}

fn stats(app: &App) -> (VoxletStats, VoxletStreamStats) {
    let world = app.sub_app(RenderApp).world();
    (*world.resource(), *world.resource())
}

fn settings(app: &mut App, change: impl FnOnce(&mut VoxletSettings)) {
    change(&mut app.world_mut().resource_mut::<VoxletSettings>());
}

/// Update until `done`, while the budgets must hold in every frame.
fn settle(
    app: &mut App,
    label: &str,
    done: impl Fn(&VoxletStats, &VoxletStreamStats) -> bool,
) -> Result<()> {
    for _ in 0..5000 {
        app.update();
        let limits = *app.world().resource::<VoxletStreaming>();
        let (s, t) = stats(app);
        ensure!(
            t.staging_bytes <= limits.staging_bytes
                && t.compressed_bytes <= limits.compressed_bytes
                && t.active_jobs <= limits.jobs.max(1),
            "{label}: budget exceeded {t:?}"
        );
        ensure!(s.missing_instances == 0, "{label}: nothing to draw {s:?}");
        if done(&s, &t) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    anyhow::bail!("{label} timed out: {:?}", stats(app))
}
fn refined(s: &VoxletStats, _: &VoxletStreamStats) -> bool {
    s.fallback_instances == 0 && s.missing_cut_parents == 0 && s.deferred_cut_tables == 0
}

/// Compare the bytes in GPU memory with the ordinary encoder's output.
fn check_bytes(
    app: &App,
    id: AssetId<VoxletAsset>,
    data: &Voxels,
    layout: Layout,
) -> Result<usize> {
    let world = app.sub_app(RenderApp).world();
    let d = world.resource::<RenderDevice>().wgpu_device();
    let q = world.resource::<bevy::render::renderer::RenderQueue>();
    let fields = world.resource::<VoxletFields>();
    let profile = Profile::new(data);
    let expected = |k: usize| -> Vec<u8> {
        let l = &data.levels()[k];
        let words = profile.plan(l, k, layout.encoding, layout.sparse).encode(l);
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    };
    let fetch = |source: &w::Buffer, offset, size| -> Result<Vec<u8>> {
        let read = d.create_buffer(&w::BufferDescriptor {
            label: Some("resident field"),
            size,
            usage: U::MAP_READ | U::COPY_DST,
            mapped_at_creation: false,
        });
        let mut e = d.create_command_encoder(&default());
        e.copy_buffer_to_buffer(source, offset, &read, 0, size);
        q.submit([e.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(w::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        d.poll(w::PollType::wait_indefinitely())?;
        rx.recv()??;
        Ok(read.slice(..).get_mapped_range()?.to_vec())
    };
    let mut checked = 0;
    for k in 0..data.levels().len() {
        if let Some(f) = fields.get(id, k) {
            ensure!(
                fetch(&f.buffer, f.offset, f.size)? == expected(k),
                "uploaded bytes differ in mip {k}"
            );
            checked += 1;
        }
    }
    // The input a far mesh baker takes, without a trip through the CPU.
    let mut e = d.create_command_encoder(&default());
    let far = fields
        .gather(d, &mut e, &[id])
        .ok_or_else(|| anyhow::anyhow!("no far mesh input"))?;
    q.submit([e.finish()]);
    let last = data.levels().len() - 1;
    ensure!(
        far.offsets == [0]
            && far.packed == (layout.encoding != VoxletEncoding::Original || layout.sparse)
            && fetch(&far.buffer, 0, far.buffer.size())? == expected(last),
        "gathered fallback differs"
    );
    ensure!(
        far.fields.iter().all(|f| f.buffer == far.buffer)
            && far.fields[0].offset == 0
            && far.fields[0].size == far.buffer.size(),
        "gathered metadata refers to the renderer's own buffer"
    );
    Ok(checked)
}

/// Both finer mips have a packed size of 4 modulo 8, like about half of the
/// real bakes. The second one in a batch then starts at an odd word.
fn odd_words(seed: u32) -> Result<Voxels> {
    let fine = Grid {
        lower: Vec3::splat(-0.5),
        edge: 1. / 36.,
        dims: UVec3::new(36, 36, 4),
    };
    let mid = voxlets_core::cluster_grid(fine);
    let grids = [fine, mid, voxlets_core::cluster_grid(mid)];
    for skip in 0..2 {
        let levels = grids
            .iter()
            .map(|&g| {
                let cells = (0..g.cells())
                    .filter(|&i| g.coords(i).z == 1)
                    .skip(skip)
                    .map(|i| {
                        let color = (i + seed).wrapping_mul(2654435761) & 0xffffff;
                        let rate = (4. / g.edge).to_bits();
                        (i, [color, 0x3c00, 0x3c000000, 0x3c000000, rate, 0])
                    });
                Level::pack(g, Fit::Scalar, cells)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let data = Voxels::exact([seed as u8; 32], levels)?;
        let profile = Profile::new(&data);
        let odd = |k: usize| {
            let plan = profile.plan(&data.levels()[k], k, VoxletEncoding::Compact, false);
            plan.byte_len() % 8 == 4
        };
        if odd(0) && odd(1) {
            return Ok(data);
        }
    }
    anyhow::bail!("no odd field sizes")
}

/// Batch unaligned fields into one upload buffer, then use limits that are
/// too small and limits that fit one field exactly.
fn check_limits(app: &mut App) -> Result<()> {
    let layout = Layout {
        encoding: VoxletEncoding::Compact,
        sparse: false,
    };
    let options = Options {
        layout,
        ..default()
    };
    let data = [odd_words(1)?, odd_words(2)?];
    let files = data
        .iter()
        .map(|data| {
            let mut file = vec![];
            stream::write(data, options, compress, &mut file)?;
            Ok(file)
        })
        .collect::<Result<Vec<_>>>()?;
    let largest = data
        .iter()
        .map(|data| {
            let plan = Profile::new(data).plan(&data.levels()[0], 0, layout.encoding, false);
            plan.byte_len() as u64
        })
        .max()
        .unwrap();
    let too_small = VoxletStreaming {
        staging_bytes: largest / 2,
        ..default()
    };
    // Not a multiple of the mapping alignment, and room for one field only.
    let exact = VoxletStreaming {
        staging_bytes: largest,
        batch_bytes: 0,
        ..default()
    };
    for (label, limits, jobs) in [
        ("one batch", default(), Some(1)),
        ("exact staging", exact, Some(2)),
        ("staging too small", too_small, None),
    ] {
        app.insert_resource(limits);
        let gates = [Gate::new(&files[0])?, Gate::new(&files[1])?];
        let mut placed = vec![];
        for (i, gate) in gates.iter().enumerate() {
            let asset = gate.asset()?;
            let world = app.world_mut();
            let handle = world.resource_mut::<Assets<VoxletAsset>>().add(asset);
            let id = handle.id();
            let mut item = Voxlet::new(handle);
            item.seed = Some(73);
            item.pixel_error = 0.01;
            let pose = Transform::from_xyz(0., 0., -1.4 * i as f32);
            placed.push((id, world.spawn((item, pose)).id()));
        }
        let before = stats(app).1;
        if let Some(jobs) = jobs {
            settle(app, label, |s, _| s.instances == 2 && refined(s, &before))?;
            let t = stats(app).1;
            ensure!(
                t.jobs - before.jobs == jobs && t.failed_levels == before.failed_levels,
                "{label}: expected {jobs} jobs, {t:?}"
            );
            for ((id, _), data) in placed.iter().zip(&data) {
                ensure!(check_bytes(app, *id, data, layout)? == 2, "{label}");
            }
        } else {
            for _ in 0..40 {
                settle(app, label, |_, _| true)?;
            }
            let (s, t) = stats(app);
            ensure!(
                t.over_budget_levels == 2
                    && t.loading_levels == 0
                    && t.jobs == before.jobs
                    && s.fallback_instances > 0
                    && gates.iter().all(|g| g.finer_reads() == 0),
                "{label}: impossible work was started {s:?} {t:?}"
            );
            // The same requests continue once the limit is raised.
            app.insert_resource(exact);
            settle(app, label, refined)?;
            ensure!(stats(app).1.over_budget_levels == 0);
        }
        for (_, entity) in placed {
            app.world_mut().despawn(entity);
        }
        settle(app, label, |s, t| {
            s.resident_levels == 0 && t.staging_bytes == 0 && t.loading_levels == 0
        })?;
    }
    println!("Unaligned batches and hard staging limits passed.");
    Ok(())
}

/// Stall the finest mip for longer than unused mips are kept. The middle one
/// is drawn in its place and has to stay.
fn check_stand_in(
    app: &mut App,
    id: AssetId<VoxletAsset>,
    placed: [Entity; 2],
    data: &Voxels,
) -> Result<()> {
    let mut file = vec![];
    stream::write(data, default(), compress, &mut file)?;
    app.insert_resource(VoxletStreaming::default());
    let detail = |app: &mut App, error: f32| {
        for entity in placed {
            app.world_mut()
                .get_mut::<Voxlet>(entity)
                .unwrap()
                .pixel_error = error;
        }
    };
    let resident = |app: &App, level| {
        let world = app.sub_app(RenderApp).world();
        world.resource::<VoxletFields>().get(id, level).is_some()
    };

    // Coarsen until the views ask for the middle mip and not the finest.
    let mut error = 0.01;
    let gate = loop {
        ensure!(error < 1e4, "stand-in: no view selects the middle mip");
        detail(app, error);
        let gate = Gate::new(&file)?;
        app.world_mut()
            .resource_mut::<Assets<VoxletAsset>>()
            .insert(id, gate.asset()?)?;
        settle(app, "stand-in", refined)?;
        if resident(app, 1) && !resident(app, 0) {
            break gate;
        }
        error *= 1.5;
    };

    gate.set(|c| c.closed = true);
    detail(app, 0.01);
    for _ in 0..200 {
        app.update();
    }
    let s = stats(app).0;
    ensure!(
        s.fallback_instances > 0 && resident(app, 1) && !resident(app, 0),
        "stand-in: a drawn mip was evicted {s:?}"
    );
    gate.set(|c| c.closed = false);
    settle(app, "stand-in", refined)?;
    ensure!(resident(app, 0), "stand-in: no refinement after the stall");
    println!("A drawn stand-in outlasts a long stall.");
    Ok(())
}

pub(super) fn verify(app: &mut App, probe: &Probe) -> Result<()> {
    let saved = *app.world().resource::<VoxletSettings>();
    let device = app.world().resource::<RenderDevice>().clone();
    let read = || probe.raw(device.wgpu_device());
    app.sub_app_mut(RenderApp)
        .insert_resource(VoxletFields::default());
    let decoded = stacked()?;
    let replace = |app: &mut App, id: AssetId<VoxletAsset>, asset: VoxletAsset| -> Result<()> {
        app.world_mut()
            .resource_mut::<Assets<VoxletAsset>>()
            .insert(id, asset)?;
        Ok(())
    };
    let handle = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(decoded.clone());
    let id = handle.id();
    let mut source = Voxlet::new(handle);
    source.seed = Some(73);
    source.pixel_error = 0.01;
    let first = app.world_mut().spawn(source.clone()).id();
    let other = app
        .world_mut()
        .spawn((source, Transform::from_xyz(0.1, 0., -1.4)))
        .id();
    let mut methods = vec![
        (VoxletTraversal::PerInstance, 0.),
        (VoxletTraversal::TileLists, 0.),
        (VoxletTraversal::Cuts, 0.05),
    ];
    if device
        .wgpu_device()
        .features()
        .contains(w::Features::EXPERIMENTAL_RAY_QUERY)
    {
        methods.push((VoxletTraversal::RayQuery, 0.));
    }
    let choose = |app: &mut App, (method, tolerance)| {
        select(app, method, true);
        settings(app, |s| s.cut_tolerance = tolerance);
    };
    let small = VoxletStreaming {
        batch_bytes: 64 << 10,
        staging_bytes: 192 << 10,
        compressed_bytes: 96 << 10,
        ..default()
    };
    for (encoding, sparse, chunk_bytes, limits) in [
        (VoxletEncoding::Original, false, Some(16 << 10), small),
        (VoxletEncoding::Compact, false, None, default()),
        (VoxletEncoding::Compact, true, Some(16 << 10), small),
    ] {
        let layout = Layout { encoding, sparse };
        let label = format!("{layout:?} {chunk_bytes:?}");
        app.insert_resource(limits);
        // References from the ordinary loader in the same record format.
        replace(app, id, decoded.clone())?;
        settings(app, |s| {
            s.encoding = encoding;
            s.sparse_directory = sparse;
            s.resident_bytes = 0;
        });
        choose(app, methods[0]);
        app.update();
        app.update();
        let low = read()?;
        ensure!(low.iter().any(|p| p[0] != 0) && low.iter().any(|p| p[4] != 0));
        settings(app, |s| s.resident_bytes = saved.resident_bytes);
        let mut full = vec![];
        for &method in &methods {
            choose(app, method);
            settle(app, &label, refined)?;
            full.push(read()?);
        }
        ensure!(full[0] != low, "{label}: refinement is invisible");

        // The camera, the light and a far mesh all work with every finer
        // read stalled. A streamed file ignores the encoding settings.
        let mut file = vec![];
        let options = Options {
            layout,
            chunk_bytes,
            ..default()
        };
        stream::write(decoded.data(), options, compress, &mut file)?;
        let gate = Gate::new(&file)?;
        gate.set(|c| c.closed = true);
        settings(app, |s| {
            s.encoding = VoxletEncoding::Original;
            s.sparse_directory = false;
        });
        choose(app, methods[0]);
        let before = stats(app).1;
        replace(app, id, gate.asset()?)?;
        app.update();
        ensure!(read()? == low, "{label}: first streamed frame");
        for _ in 0..8 {
            app.update();
        }
        let (s, t) = stats(app);
        ensure!(
            read()? == low
                && s.assets == 1
                && s.instances == 2
                && t.loading_levels > 0
                && t.bytes_read == before.bytes_read
                && gate.finer_reads() == 0,
            "{label}: stalled {s:?} {t:?}"
        );
        ensure!(check_bytes(app, id, decoded.data(), layout)? == 1);

        gate.set(|c| c.closed = false);
        for (&method, expected) in methods.iter().zip(&full) {
            choose(app, method);
            settle(app, &label, refined)?;
            ensure!(read()? == *expected, "{label}: {method:?} changed a sample");
        }
        ensure!(check_bytes(app, id, decoded.data(), layout)? >= 2);
        // Another traversal reuses the resident mips without any new read.
        let reads = gate.finer_reads();
        for (&method, expected) in methods.iter().zip(&full) {
            choose(app, method);
            settle(app, &label, refined)?;
            ensure!(read()? == *expected && gate.finer_reads() == reads);
        }
        choose(app, methods[0]);

        // Evict, reload, then evict again while the reload is still pending.
        settings(app, |s| s.resident_bytes = 0);
        app.update();
        ensure!(read()? == low, "{label}: eviction");
        settings(app, |s| s.resident_bytes = saved.resident_bytes);
        settle(app, &label, refined)?;
        ensure!(read()? == full[0] && gate.finer_reads() > reads);
        settings(app, |s| s.resident_bytes = 0);
        app.update();
        gate.set(|c| c.closed = true);
        settings(app, |s| s.resident_bytes = saved.resident_bytes);
        settle(app, &label, |_, t| t.active_jobs > 0)?;
        let before = stats(app).1;
        settings(app, |s| s.resident_bytes = 0);
        app.update();
        ensure!(stats(app).1.cancelled_levels > before.cancelled_levels);
        gate.set(|c| c.closed = false);
        settle(app, &label, |_, t| t.active_jobs == 0)?;
        let t = stats(app).1;
        ensure!(
            read()? == low
                && t.published_levels == before.published_levels
                && t.stale_pieces > before.stale_pieces,
            "{label}: cancelled work was published {t:?}"
        );
        settings(app, |s| s.resident_bytes = saved.resident_bytes);
        settle(app, &label, refined)?;
        ensure!(read()? == full[0], "{label}: reload after cancellation");

        // Damaged bytes never reach a draw, and are not requested again.
        let bad = Gate::new(&file)?;
        bad.set(|c| c.damage = true);
        let before = stats(app).1;
        replace(app, id, bad.asset()?)?;
        settle(app, &label, |_, t| {
            t.failed_levels > before.failed_levels && t.active_jobs == 0 && t.loading_levels == 0
        })?;
        let reads = bad.finer_reads();
        for _ in 0..40 {
            app.update();
        }
        ensure!(
            read()? == low
                && bad.finer_reads() == reads
                && stats(app).1.published_levels == before.published_levels,
            "{label}: damaged data was drawn or retried"
        );
        // A failed read is retried and then recovers.
        let flaky = Gate::new(&file)?;
        flaky.set(|c| c.fail = true);
        let before = stats(app).1;
        replace(app, id, flaky.asset()?)?;
        settle(app, &label, |_, t| t.failed_levels > before.failed_levels)?;
        ensure!(read()? == low, "{label}: failed read");
        flaky.set(|c| c.fail = false);
        settle(app, &label, refined)?;
        ensure!(read()? == full[0], "{label}: recovery");

        // A read that never returns gives up its place once its asset has been
        // replaced, even when only one job may run.
        let stuck = Gate::new(&file)?;
        stuck.set(|c| c.closed = true);
        app.insert_resource(VoxletStreaming { jobs: 1, ..limits });
        replace(app, id, stuck.asset()?)?;
        settle(app, &label, |_, t| t.active_jobs > 0)?;
        replace(app, id, Gate::new(&file)?.asset()?)?;
        settle(app, &label, refined)?;
        ensure!(
            read()? == full[0] && stuck.finer_reads() == 0,
            "{label}: refinement behind a stuck read"
        );
        app.insert_resource(limits);

        // Replace the asset while its decoded bytes wait for the upload budget.
        let old = Gate::new(&file)?;
        old.set(|c| c.closed = true);
        replace(app, id, old.asset()?)?;
        settle(app, &label, |_, t| t.active_jobs > 0)?;
        settings(app, |s| s.upload_bytes_per_frame = 0);
        let before = stats(app).1;
        old.set(|c| c.closed = false);
        settle(app, &label, |_, t| {
            t.active_jobs == 0 && t.bytes_decoded > before.bytes_decoded
        })?;
        let next = Gate::new(&file)?;
        next.set(|c| c.closed = true);
        replace(app, id, next.asset()?)?;
        settings(app, |s| {
            s.upload_bytes_per_frame = saved.upload_bytes_per_frame
        });
        for _ in 0..20 {
            app.update();
            std::thread::sleep(Duration::from_millis(1));
        }
        let t = stats(app).1;
        ensure!(
            read()? == low
                && t.loading_levels > 0
                && t.bytes_copied == before.bytes_copied
                && t.published_levels == before.published_levels
                && t.stale_pieces > before.stale_pieces,
            "{label}: an old file filled a new asset {t:?}"
        );
        next.set(|c| c.closed = false);
        settle(app, &label, refined)?;
        ensure!(read()? == full[0], "{label}: replacement");
        println!("Streamed {label}: stalls, refinement, traversal, eviction and faults passed.");
    }

    check_stand_in(app, id, [first, other], decoded.data())?;

    // One indexed view cannot read both record formats. It must fall back to
    // ordinary draws rather than misinterpret either field.
    app.world_mut().get_mut::<Voxlet>(other).unwrap().asset = app
        .world_mut()
        .resource_mut::<Assets<VoxletAsset>>()
        .add(slab());
    choose(app, methods[0]);
    settle(app, "mixed formats", refined)?;
    let expected = read()?;
    choose(app, methods[1]);
    settle(app, "mixed formats", refined)?;
    ensure!(
        read()? == expected && stats(app).0.index_fallback_views == 2,
        "mixed record formats {:?}",
        stats(app).0
    );

    app.world_mut().despawn(first);
    app.world_mut().despawn(other);
    settle(app, "release", |s, t| {
        s.resident_levels == 0 && t.staging_bytes == 0 && t.loading_levels == 0
    })?;
    choose(app, methods[0]);
    check_limits(app)?;
    app.insert_resource(VoxletStreaming::default());
    app.sub_app_mut(RenderApp)
        .world_mut()
        .remove_resource::<VoxletFields>();
    settings(app, |s| *s = saved);
    println!("Mixed record formats and staging release passed.");
    Ok(())
}

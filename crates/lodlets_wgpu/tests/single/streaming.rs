//! Loads voxels while drawing, with files that are slow, broken or damaged.
//! These tests require a GPU. Run them with `--ignored`.
use super::{
    Camera, Settings,
    bush::{App, EDGES, bush},
    file::{File, Mode},
    native::{open, read},
};
use crate::draw::ViewId;
use glam::{
    DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};
use lodlets::{ModelFile, StoredVoxels};

use crate::voxels::{
    Level, Voxels as Baked,
    bake::{GpuBaker, Material, Source},
    cluster_grid,
    draw::{ModelVoxels, VoxelSource, Voxels, Want},
    streamer::{Settings as Limits, Stats, StreamedVoxels, Streamer, Wants},
};
use std::{
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};
use wgpu as w;

const SIZE: UVec2 = UVec2::new(1024, 576);
/// Distances at which the camera wants the finest voxels, and much coarser ones.
const NEAR: f64 = 5.;
const FAR: f64 = 45.;
/// Enough frames to forget a view that is gone, and then to drop the voxels that only it wanted.
const LONG: usize = 160;

/// The voxels of the example's bush.
fn baked(device: &w::Device, queue: &w::Queue) -> &'static Baked {
    static BAKED: OnceLock<Baked> = OnceLock::new();
    BAKED.get_or_init(|| {
        let (vertices, faces) = bush();
        let leaves = Material::opaque(Vec3::new(0.16, 0.42, 0.08));
        let source = Source::single(vertices, faces, leaves).prepare().unwrap();
        let baker = GpuBaker::new(device, queue).unwrap();
        let scene = baker.upload(&source).unwrap();
        let job = baker.start(&scene, &EDGES, Default::default()).unwrap();
        job.finish().unwrap().read(&baker, [1; 16]).unwrap()
    })
}

struct Bed {
    device: w::Device,
    queue: w::Queue,
    app: App,
    streamer: Streamer,
    limits: Limits,
    distance: f64,
}

impl Bed {
    fn new() -> Self {
        let (device, queue) = open();
        Self {
            app: App::new(&device, &queue, SIZE).unwrap(),
            device,
            queue,
            streamer: Streamer::new(None),
            limits: Limits::default(),
            distance: NEAR,
        }
    }

    fn file(&self, compact: bool) -> Arc<File> {
        let mut bytes = vec![];
        let stored = StoredVoxels::new(baked(&self.device, &self.queue), compact);
        ModelFile::from_voxels(stored)
            .unwrap()
            .write(&mut bytes)
            .unwrap();
        File::new(bytes)
    }

    fn add(&self, file: &Arc<File>) -> Arc<StreamedVoxels> {
        let model = pollster::block_on(ModelFile::open(file.clone())).unwrap();
        self.add_stored(model.voxels()[0].as_ref().unwrap())
    }

    fn add_stored(&self, stored: &StoredVoxels) -> Arc<StreamedVoxels> {
        let part = VoxelSource {
            voxels: Some(Voxels::Stored(stored)),
            switch: 1.,
            grouped: false,
            merges: 0,
            gradual: false,
            solid: false,
        };
        let model = self
            .streamer
            .add(&self.device, &self.app.pipelines.voxels, [part]);
        model.unwrap()
    }

    fn update(&mut self) -> Stats {
        let wants = &mut self.app.renderer.wants;
        self.streamer.update(
            &self.device,
            &self.app.pipelines.voxels,
            wants,
            &self.limits,
        )
    }

    /// Draws the model, which must show something.
    fn draw(&mut self, model: &Arc<ModelVoxels>) {
        let eye = self.distance * DVec3::new(0.3, 0.5, 0.8).normalize();
        let view = look_at_mat4(eye, DVec3::ZERO, DVec3::Y);
        let shape = SIZE.x as f32 / SIZE.y as f32;
        let lens = perspective_infinite_reverse(0.8, shape, 0.1);
        let camera = Camera::new(view, lens, SIZE);
        self.app.models = vec![model.clone()];
        let places = [Mat4::IDENTITY];
        let drawn = self.app.draw(camera, &places, &Settings::default());
        assert_eq!(drawn.unwrap(), 1, "the model is missing");
    }

    fn frame(&mut self, model: &StreamedVoxels) -> Stats {
        let stats = self.update();
        self.draw(&model.current());
        stats
    }

    /// Draws until everything that is wanted has been loaded.
    fn settle(&mut self, model: &StreamedVoxels) -> Stats {
        // The first two frames make sure that the wishes belong to the current distance.
        self.frame(model);
        self.frame(model);
        self.until(model, |stats| stats.jobs == 0 && stats.coarse_parts == 0)
    }

    fn until(&mut self, model: &StreamedVoxels, done: impl Fn(&Stats) -> bool) -> Stats {
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            let stats = self.frame(model);
            if done(&stats) {
                return stats;
            }
            assert!(Instant::now() < end, "timed out: {stats:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn image(&self) -> Vec<[u8; 4]> {
        read(&self.device, &self.queue, &self.app.screen.color)
    }

    /// The picture with only the voxels from `level` to the coarsest one.
    fn expected(&mut self, level: usize) -> Vec<[u8; 4]> {
        let voxels = baked(&self.device, &self.queue);
        let levels = voxels.levels()[level..].to_vec();
        let voxels = Baked::new([1; 16], levels).unwrap();
        let streamer = std::mem::replace(&mut self.streamer, Streamer::new(None));
        let model = self.add_stored(&StoredVoxels::new(&voxels, false));
        self.settle(&model);
        self.streamer = streamer;
        self.image()
    }
}

/// Bytes of each level on the GPU, finest first.
fn sizes(file: &File) -> Vec<u64> {
    let model = ModelFile::from_bytes(&file.bytes).unwrap();
    let stored = model.voxels()[0].as_ref().unwrap();
    let levels = stored.levels().iter();
    levels.map(|l| u64::from(l.entry.field_bytes)).collect()
}

/// How many pixels differ, and the largest difference.
fn compare(a: &[[u8; 4]], b: &[[u8; 4]]) -> (usize, u8) {
    let apart = |(a, b): (&[u8; 4], &[u8; 4])| {
        let channels = a.iter().zip(b).map(|(a, b)| a.abs_diff(*b));
        channels.max().unwrap()
    };
    let apart: Vec<_> = a.iter().zip(b).map(apart).collect();
    let count = apart.iter().filter(|&&n| n > 0).count();
    (count, apart.into_iter().max().unwrap())
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn coarse_voxels_stand_in_until_the_finest_arrive() {
    let mut bed = Bed::new();
    let [all, coarsest] = [0, EDGES.len() - 1].map(|level| bed.expected(level));
    assert!(compare(&all, &coarsest).0 > 10_000);

    let file = bed.file(false);
    let model = bed.add(&file);
    // Opening the file took one read each for the front, the table and the coarsest voxels.
    assert_eq!(file.reads(), [3, 0]);
    file.set(Mode::Hold);
    for _ in 0..200 {
        bed.frame(&model);
    }
    assert!(bed.image() == coarsest);
    assert_eq!(file.reads(), [4, 1]);

    file.set(Mode::Open);
    let stats = bed.settle(&model);
    assert!(bed.image() == all);
    assert_eq!((stats.loaded, stats.failed), (EDGES.len() as u64 - 1, 0));
    assert_eq!(file.reads(), [3 + EDGES.len() - 1, 0]);
    assert_eq!(bed.streamer.bytes(), sizes(&file).iter().sum::<u64>());
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn compact_voxels_look_almost_the_same() {
    let mut bed = Bed::new();
    let expected = bed.expected(0);
    let files = [false, true].map(|compact| bed.file(compact));
    let [plain, small] = files.each_ref().map(|file| sizes(file).iter().sum::<u64>());
    assert!(small * 3 < plain * 2, "{small} bytes instead of {plain}");
    assert!(files[1].bytes.len() < files[0].bytes.len());

    let model = bed.add(&files[1]);
    bed.settle(&model);
    let image = bed.image();
    let (differ, most) = compare(&image, &expected);
    assert!(differ > 0, "the compact format isn't used");

    // Rounding may move single pixels, but not the color of a larger area.
    let squares = [&image, &expected].map(|image| squares(image));
    let apart = squares[0].iter().zip(&squares[1]);
    let apart = apart.map(|(a, b)| (*a - *b).abs().max_element());
    let worst = apart.fold(0., f32::max);
    eprintln!(
        "{small} of {plain} bytes, {differ} pixels differ by up to {most}, squares by {worst}"
    );
    assert!(worst < 2., "a square differs by {worst}");
}

/// The mean color of each square of 32 × 32 pixels.
fn squares(image: &[[u8; 4]]) -> Vec<Vec3> {
    const WIDTH: usize = 32;
    let across = SIZE.x as usize / WIDTH;
    let mut means = vec![Vec3::ZERO; across * (SIZE.y as usize / WIDTH)];
    for (i, p) in image.iter().enumerate() {
        let (x, y) = (i % SIZE.x as usize, i / SIZE.x as usize);
        let color = Vec3::new(p[0].into(), p[1].into(), p[2].into());
        means[y / WIDTH * across + x / WIDTH] += color / (WIDTH * WIDTH) as f32;
    }
    means
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn unwanted_voxels_make_room() {
    let mut bed = Bed::new();
    let file = bed.file(false);
    let sizes = sizes(&file);
    let model = bed.add(&file);
    bed.settle(&model);
    let all = bed.image();
    let full = bed.streamer.bytes();

    // Voxels stay for a while after the camera has moved away.
    bed.distance = FAR;
    bed.settle(&model);
    assert_eq!(bed.streamer.bytes(), full);
    let far = bed.image();
    for _ in 0..LONG {
        bed.frame(&model);
    }
    // Even the second finest voxels alone would need more than this.
    let kept = bed.streamer.bytes();
    assert!(
        kept < sizes[1],
        "{kept} bytes of {sizes:?} are still loaded"
    );
    assert!(bed.image() == far);

    // They come back when the camera does.
    bed.distance = NEAR;
    bed.settle(&model);
    assert!(bed.image() == all);

    // Without a camera, only the coarsest voxels stay.
    let last = *sizes.last().unwrap();
    bed.app.renderer.wants = Wants::default();
    bed.app.models.clear();
    for _ in 0..LONG {
        bed.update();
    }
    assert_eq!(bed.streamer.bytes(), last);
    drop(model);
    bed.update();
    assert_eq!(bed.streamer.bytes(), 0);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn frames_still_being_drawn_keep_their_voxels() {
    let mut bed = Bed::new();
    let file = bed.file(false);
    let sizes = sizes(&file);
    let model = bed.add(&file);
    bed.settle(&model);
    let (all, full) = (bed.image(), bed.streamer.bytes());

    // Hold on to the voxels like a frame that isn't finished, then drop all that can be.
    let old = model.current();
    let dropped = sizes.len() as u64 - 1;
    bed.limits.memory_bytes = 0;
    bed.until(&model, |stats| stats.dropped == dropped);
    assert!(bed.image() != all);

    // The old frame still draws the same, and its memory still counts.
    assert_eq!(bed.streamer.bytes(), full);
    bed.draw(&old);
    assert!(bed.image() == all);

    // New voxels wait until there is room.
    bed.limits.memory_bytes = full;
    for _ in 0..20 {
        let stats = bed.frame(&model);
        assert_eq!((stats.jobs, stats.loaded), (0, dropped));
    }
    drop(old);
    bed.settle(&model);
    assert!(bed.image() == all);
    assert_eq!(bed.streamer.bytes(), full);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_size_without_any_voxels_never_stands_in() {
    let mut bed = Bed::new();
    let [all, coarsest] = [0, EDGES.len() - 1].map(|level| bed.expected(level));

    // Thin things can disappear completely at the coarsest size.
    let mut levels = baked(&bed.device, &bed.queue).levels().to_vec();
    let last = levels.last().unwrap();
    let grid = cluster_grid(last.grid());
    levels.push(Level::pack(grid, last.fit(), []).unwrap());
    let stored = StoredVoxels::new(&Baked::new([1; 16], levels).unwrap(), false);
    let mut bytes = vec![];
    ModelFile::from_voxels(stored)
        .unwrap()
        .write(&mut bytes)
        .unwrap();
    let file = File::new(bytes);

    let model = bed.add(&file);
    file.set(Mode::Hold);
    for _ in 0..20 {
        bed.frame(&model);
    }
    assert!(bed.image() == coarsest);
    file.set(Mode::Open);
    bed.settle(&model);
    assert!(bed.image() == all);
}

/// Load finer voxels even when the only visible part of a bush is a branch missing from the
/// coarsest level.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn voxels_load_where_the_coarser_ones_have_none() {
    let mut bed = Bed::new();
    // Simulate a missing branch by keeping only the left end at the coarsest level.
    let mut levels = baked(&bed.device, &bed.queue).levels().to_vec();
    let last = levels.pop().unwrap();
    let grid = last.grid();
    let mut cells: Vec<_> = last.occupied_cells();
    cells.retain(|cell| grid.lower.x + (cell.x + 1) as f32 * grid.edge < -0.5);
    assert!(!cells.is_empty());
    cells.sort_by_key(|&cell| grid.index(cell));
    let records = cells.into_iter().map(|cell| {
        let mut record = [0; 6];
        let own = last.record(cell).unwrap();
        record[..own.len()].copy_from_slice(own);
        (grid.index(cell), record)
    });
    levels.push(Level::pack(grid, last.fit(), records).unwrap());
    let stored = StoredVoxels::new(&Baked::new([1; 16], levels).unwrap(), false);
    let mut bytes = vec![];
    ModelFile::from_voxels(stored)
        .unwrap()
        .write(&mut bytes)
        .unwrap();
    let model = bed.add(&File::new(bytes));

    // Aim at the missing end so only the finer levels have visible voxels.
    let eye = DVec3::new(0.8, 0., 4.);
    let view = look_at_mat4(eye, eye - DVec3::Z, DVec3::Y);
    let camera = Camera::new(view, perspective_infinite_reverse(0.1, 1., 0.1), SIZE);
    let end = Instant::now() + Duration::from_secs(20);
    loop {
        bed.update();
        bed.app.models = vec![model.current()];
        let settings = Settings::default();
        let drawn = bed.app.draw(camera, &[Mat4::IDENTITY], &settings);
        drawn.unwrap();
        let image = bed.image();
        if image.iter().any(|&pixel| pixel != image[0]) {
            return;
        }
        assert!(Instant::now() < end, "the right end never loads");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_small_budget_gives_coarser_voxels() {
    let mut bed = Bed::new();
    let file = bed.file(false);
    let sizes = sizes(&file);
    // Not quite enough for the finest voxels.
    let all: u64 = sizes.iter().sum();
    bed.limits.memory_bytes = all - 1;
    let expected = bed.expected(1);
    let model = bed.add(&file);
    let full = |stats: &Stats| stats.jobs == 0 && stats.loaded == sizes.len() as u64 - 2;
    let stats = bed.until(&model, full);
    assert_eq!(stats.coarse_parts, 1);
    for _ in 0..LONG {
        // Nothing is loaded and dropped over and over.
        let stats = bed.frame(&model);
        assert_eq!((stats.jobs, stats.dropped), (0, 0));
    }
    assert!(bed.image() == expected);

    // The coarsest voxels stay even if there is no room at all. The others go at once.
    bed.limits.memory_bytes = 0;
    assert_eq!(bed.frame(&model).dropped, sizes.len() as u64 - 2);
    assert_eq!(bed.streamer.bytes(), *sizes.last().unwrap());
    let coarsest = bed.image();
    assert!(coarsest == bed.expected(sizes.len() - 1));

    bed.limits.memory_bytes = all;
    bed.settle(&model);
    let image = bed.image();
    assert!(image == bed.expected(0));
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn loads_stop_when_the_camera_leaves() {
    let mut bed = Bed::new();
    let file = bed.file(false);
    let model = bed.add(&file);
    // Load what the distant camera needs, then hold up the next load.
    bed.distance = FAR;
    let before = bed.settle(&model);
    file.set(Mode::Hold);
    bed.distance = NEAR;
    bed.until(&model, |stats| stats.jobs == 1);
    while file.reads()[1] == 0 {
        std::thread::yield_now();
    }
    bed.distance = FAR;
    let stats = bed.until(&model, |stats| stats.jobs == 0);
    assert_eq!(stats.cancelled, before.cancelled + 1);
    assert_eq!((stats.staging_bytes, stats.compressed_bytes), (0, 0));

    // The read itself stopped too.
    let end = Instant::now() + Duration::from_secs(5);
    while file.reads()[1] > 0 {
        assert!(Instant::now() < end, "the read is still running");
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(bed.frame(&model).loaded, before.loaded);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn failed_reads_are_tried_again_but_damaged_data_is_not() {
    let mut bed = Bed::new();
    let file = bed.file(false);
    let model = bed.add(&file);
    file.set(Mode::Fail);
    let stats = bed.until(&model, |stats| stats.failed == 2);
    assert_eq!((stats.loaded, stats.damaged), (0, 0));
    file.set(Mode::Open);
    // Stop before the finest voxels, and damage those.
    bed.limits.memory_bytes = sizes(&file)[1..].iter().sum();
    bed.until(&model, |stats| stats.loaded == EDGES.len() as u64 - 2);
    file.set(Mode::Damage);
    bed.limits.memory_bytes = Limits::default().memory_bytes;
    bed.until(&model, |stats| stats.damaged == 1);

    // The next coarser voxels are drawn instead, and nothing is read again.
    file.set(Mode::Open);
    let reads = file.reads();
    for _ in 0..LONG {
        bed.frame(&model);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(file.reads(), reads);
    let image = bed.image();
    assert!(image == bed.expected(1));
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn a_stuck_read_does_not_hold_up_other_models() {
    let mut bed = Bed::new();
    bed.limits.jobs = 1;
    let stuck = bed.file(false);
    let model = bed.add(&stuck);
    stuck.set(Mode::Block);
    bed.until(&model, |stats| stats.jobs == 1);

    // The file is replaced while its read is stuck.
    drop(model);
    let file = bed.file(false);
    let model = bed.add(&file);
    let stats = bed.settle(&model);
    assert_eq!(stats.loaded, EDGES.len() as u64 - 1);

    // What the old read returns in the end belongs to nobody.
    stuck.set(Mode::Open);
    while stuck.reads()[1] > 0 {
        std::thread::sleep(Duration::from_millis(1));
    }
    for _ in 0..10 {
        assert_eq!(bed.frame(&model).loaded, stats.loaded);
    }
    let image = bed.image();
    assert!(image == bed.expected(0));
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn uploads_and_loads_respect_their_limits() {
    let mut bed = Bed::new();
    let file = bed.file(false);
    let sizes = sizes(&file);
    let model = bed.add(&file);

    // Without uploads, one level waits and the coarsest voxels are drawn.
    bed.limits.upload_bytes = 0;
    bed.until(&model, |stats| {
        stats.jobs == 1 && stats.compressed_bytes == 0
    });
    for _ in 0..20 {
        assert_eq!(bed.frame(&model).loaded, 0);
    }
    // The model can go away while its voxels wait.
    let version = model.current().version();
    assert_eq!(version, 0);
    drop(model);
    bed.app.models.clear();
    let stats = bed.update();
    assert_eq!((stats.jobs, bed.streamer.bytes()), (0, 0));

    // A single byte per frame still lets each level through on its own.
    bed.limits.upload_bytes = 1;
    let model = bed.add(&file);
    bed.settle(&model);
    drop(model);

    // Voxels that are larger than the limit are never read.
    bed.limits = Limits::default();
    for (staging, left_out) in [(sizes[0], 0), (sizes[0] - 1, 1), (sizes[1] - 1, 2)] {
        bed.limits.staging_bytes = staging;
        let before = bed.update().loaded;
        let model = bed.add(&file);
        let expected = before + (sizes.len() - 1 - left_out) as u64;
        bed.until(&model, |stats| stats.jobs == 0 && stats.loaded == expected);
        for _ in 0..20 {
            let stats = bed.frame(&model);
            assert_eq!((stats.jobs, stats.loaded), (0, expected));
            assert_eq!(stats.coarse_parts, usize::from(left_out > 0));
        }
    }

    // No new loads start during a pause.
    bed.limits = Limits {
        paused: true,
        ..Limits::default()
    };
    let model = bed.add(&file);
    for _ in 0..20 {
        assert_eq!(bed.frame(&model).jobs, 0);
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn the_closest_view_decides() {
    let mut bed = Bed::new();
    let file = bed.file(false);
    let model = bed.add(&file);
    bed.settle(&model);
    let id = model.current().id();

    // Another view wants the coarsest voxels. The camera still gets its own.
    let part = 0;
    let level = EDGES.len() - 1;
    let want = |level| {
        vec![Want {
            model: id,
            part,
            level,
        }]
    };
    let [near, far] = [7, 8].map(|n| ViewId([n, 0, 0]));
    let mut wants = Wants::default();
    let limits = Limits::default();
    let mut run = |bed: &Bed, near_level: Option<usize>| {
        for _ in 0..LONG {
            wants.replace(far, want(level));
            match near_level {
                Some(level) => wants.replace(near, want(level)),
                None => wants.retain(|view| view == far),
            }
            bed.streamer
                .update(&bed.device, &bed.app.pipelines.voxels, &mut wants, &limits);
        }
        model.current().loaded_level(part)
    };
    assert_eq!(run(&bed, Some(0)), 0);
    assert_eq!(run(&bed, Some(2)), 2);
    assert_eq!(run(&bed, None), level);
}

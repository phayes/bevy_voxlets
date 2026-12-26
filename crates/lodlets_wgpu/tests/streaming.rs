//! Draws the example's tree while its voxels are still loading.
//! These tests require a GPU. Run them with `--ignored`.
#[allow(dead_code)]
#[path = "../examples/lodlets_renderer/app.rs"]
mod app;
#[allow(dead_code)]
#[path = "native/file.rs"]
mod file;
#[path = "native/mod.rs"]
mod native;
#[path = "../examples/lodlets_renderer/screen.rs"]
mod screen;
#[allow(dead_code)]
#[path = "../examples/lodlets_renderer/tree.rs"]
mod tree;

use app::{App, Scene, programs, settings};
use file::{File, Mode};
use glam::{
    DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};
use lodlets::{ModelFile, ViewQuality};
use lodlets_wgpu::{
    ModelBaker,
    draw::{Camera, FrameSettings, HandoffMode, Source, StreamStats, Totals, VoxelProgram},
};
use native::{open, read};
use std::{
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};
use wgpu as w;

const SIZE: UVec2 = UVec2::new(1024, 576);
/// Distances at which the leaves are triangles, partly voxels, and voxels.
const NEAR: f64 = 4.;
const BETWEEN: f64 = 16.;
const FAR: f64 = 24.;
/// Frames after which voxels that nobody wants are certainly gone.
const FORGOTTEN: usize = 150;

/// Draws no voxels.
const NOTHING: &str = "
struct Output { @location(0) color: vec4f, @location(1) normal: vec4f, @location(2) motion: vec2f }
@vertex fn vertex() -> @builtin(position) vec4f { return vec4f(0., 0., 0., 1.); }
@fragment fn camera() -> Output { return Output(vec4f(), vec4f(), vec2f()); }
@fragment fn shadow() {}
";

/// The tree in a `.lodlets` file.
fn saved(device: &w::Device, queue: &w::Queue) -> Vec<u8> {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    let bytes = BYTES.get_or_init(|| save(device, queue, None));
    bytes.clone()
}

/// Bakes the tree with up to `twigs` twigs in each part.
fn save(device: &w::Device, queue: &w::Queue, twigs: Option<u32>) -> Vec<u8> {
    let Source::Gpu(model) = tree::bake_split((device, queue), twigs).unwrap() else {
        panic!("the bake should stay on the GPU");
    };
    let baker = ModelBaker::new(device, queue).unwrap();
    baker.read(&model, [9; 16]).unwrap().to_bytes().unwrap()
}

struct Bed {
    device: w::Device,
    queue: w::Queue,
    app: App,
    distance: f64,
    mode: HandoffMode,
    trees: Vec<Mat4>,
    shadow_reach: f32,
    store_shadows: bool,
}

impl Bed {
    /// Opens the tree and doesn't draw it yet. `voxels` is false to leave out the voxels
    /// without changing anything else.
    fn new(voxels: bool) -> (Self, Arc<File>) {
        let (device, queue) = open();
        let bytes = saved(&device, &queue);
        Self::with((device, queue), bytes, voxels)
    }

    fn with(
        (device, queue): (w::Device, w::Queue),
        bytes: Vec<u8>,
        voxels: bool,
    ) -> (Self, Arc<File>) {
        let file = File::new(bytes);
        let source = ModelFile::open(file.clone());
        let source = Source::File(pollster::block_on(source).unwrap());
        let mut shaders = programs(&device).unwrap();
        if !voxels {
            shaders.programs.voxels = VoxelProgram {
                source: NOTHING.into(),
                vertex: "vertex",
                early_depth: None,
                clipped: "camera",
                camera: "camera",
                shadow: "shadow",
                resources: None,
            };
        }
        let own = Self {
            app: App::new((&device, &queue), shaders, &source, SIZE).unwrap(),
            device,
            queue,
            distance: NEAR,
            mode: HandoffMode::Auto,
            trees: vec![Mat4::IDENTITY],
            shadow_reach: 5.5,
            store_shadows: false,
        };
        (own, file)
    }

    fn frame(&mut self) -> Totals {
        let target = DVec3::new(0., 2.6, 0.);
        let eye = target + self.distance * DVec3::new(0.3, 0.2, 0.9).normalize();
        let shape = SIZE.x as f32 / SIZE.y as f32;
        let lens = perspective_infinite_reverse(0.8, shape, 0.1);
        let scene = Scene {
            camera: Camera::new(look_at_mat4(eye, target, DVec3::Y), lens, SIZE),
            sun: Vec3::new(0.5, 0.7, 0.35).normalize(),
            shadow_reach: self.shadow_reach,
            shadow_center: DVec3::ZERO,
            trees: &self.trees,
            sway: 0.,
            wind: 0.,
            time: 0.,
            mode: self.mode,
            settings: FrameSettings {
                store_shadows: self.store_shadows,
                ..settings(ViewQuality::HIGH)
            },
            far: None,
        };
        self.app.draw(&scene).unwrap().0.expect("a report")
    }

    /// Draws until everything that is wanted has been loaded.
    fn settle(&mut self) -> StreamStats {
        // The first two frames make sure that the wishes belong to the current distance.
        self.frame();
        self.frame();
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            self.frame();
            let stats = self.app.streamed;
            if stats.jobs == 0 && stats.coarse_parts == 0 {
                return stats;
            }
            assert!(Instant::now() < end, "timed out: {stats:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The colours and normals of the frame. The normals say which pixels show a leaf.
    fn image(&self) -> [Vec<[u8; 4]>; 2] {
        [0, 1].map(|i| read(&self.device, &self.queue, &self.app.screen.colors[i]))
    }
}

/// How many pixels show a leaf. Only leaves let light through.
fn leaves(image: &[Vec<[u8; 4]>; 2]) -> usize {
    image[1].iter().filter(|p| p[3] > 0).count()
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn loading_does_not_move_the_switch_to_voxels() {
    let (mut bed, file) = Bed::new(false);
    file.set(Mode::Hold);
    // Only the triangles' share is visible, so it must not depend on which voxels are loaded.
    let distances = [12., BETWEEN, 20.];
    let shoot = |bed: &mut Bed| {
        distances.map(|distance| {
            bed.distance = distance;
            bed.frame();
            bed.image()
        })
    };
    let held = shoot(&mut bed);
    assert_eq!(bed.app.streamed.loaded, 0);
    file.set(Mode::Open);
    bed.settle();
    assert!(bed.app.streamed.loaded > 0);
    assert!(shoot(&mut bed) == held);

    // The triangles really do lose pixels here.
    let shown = held.each_ref().map(leaves);
    bed.mode = HandoffMode::Mesh;
    let all = shoot(&mut bed).each_ref().map(leaves);
    eprintln!("{shown:?} of {all:?} pixels");
    assert!(0 < shown[1] && 4 * shown[1] < 3 * all[1]);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn there_are_no_holes_while_voxels_load() {
    let distances = || (0..=30).map(|i| NEAR + f64::from(i) * (FAR - NEAR) / 30.);
    let (mut bed, _) = Bed::new(true);
    let covers = |bed: &mut Bed, settle: bool| {
        let covers = distances().map(|distance| {
            bed.distance = distance;
            if settle {
                bed.settle();
            }
            bed.frame();
            leaves(&bed.image())
        });
        covers.collect::<Vec<_>>()
    };
    let loaded = covers(&mut bed, true);
    let last = bed.image();

    // Move away while no voxels arrive, and back once they do.
    let (mut bed, file) = Bed::new(true);
    file.set(Mode::Hold);
    let held = covers(&mut bed, false);
    let least = held.iter().zip(&loaded).map(|(a, b)| *a as f64 / *b as f64);
    let least = least.fold(f64::INFINITY, f64::min);
    eprintln!("coarse voxels cover at least {least} of the pixels");
    assert!(least > 0.9);
    assert_eq!(bed.app.streamed.loaded, 0);
    assert!(bed.image() != last);
    file.set(Mode::Open);
    bed.settle();
    assert!(bed.image() == last);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn voxels_are_ready_before_they_are_needed() {
    let (mut bed, file) = Bed::new(true);
    let reads = file.reads();
    // Close up, none are needed for a while.
    assert_eq!(bed.settle().loaded, 0);
    assert_eq!(file.reads(), reads);

    // Move away until the tree wants some.
    let step = |bed: &mut Bed| {
        bed.distance *= 1.02;
        assert_eq!(bed.frame().voxels[0], 0, "voxels are drawn too early");
    };
    while bed.app.streamed.jobs == 0 {
        step(&mut bed);
    }
    let first = bed.distance;
    let stats = bed.settle();
    assert!(stats.loaded > 0);

    // They stay the right ones until the leaves start to turn into them.
    while bed.frame().voxels[0] == 0 {
        assert!(bed.distance < BETWEEN);
        bed.distance *= 1.02;
    }
    eprintln!("wanted from {first}, drawn from {}", bed.distance);
    assert!(bed.distance > 1.3 * first);
    for _ in 0..3 {
        bed.frame();
        assert_eq!(bed.app.streamed.coarse_parts, 0);
    }
}

/// The requested detail should be ready before either switch between merged and separate voxels.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn merged_voxels_are_ready_before_they_are_needed() {
    let (device, queue) = open();
    let bytes = save(&device, &queue, Some(16));
    let (mut bed, file) = Bed::with((device, queue), bytes, true);
    let mut changes = [0; 2];
    // Move away until the entire tree uses voxels, then return.
    for (direction, (from, to)) in [(14f64, 24f64), (24., 14.)].into_iter().enumerate() {
        bed.distance = from;
        bed.settle();
        let mut last = bed.frame().voxels[0];
        for i in 1..=40 {
            bed.settle();
            file.set(Mode::Hold);
            bed.distance = from * (to / from).powf(f64::from(i) / 40.);
            bed.frame();
            let drawn = bed.frame().voxels[0];
            if (last == 1) != (drawn == 1) {
                changes[direction] += 1;
                for _ in 0..3 {
                    bed.frame();
                    let coarse = bed.app.streamed.coarse_parts;
                    assert_eq!(coarse, 0, "at a distance of {}", bed.distance);
                }
            }
            last = drawn;
            file.set(Mode::Open);
        }
    }
    assert_eq!(changes, [1, 1]);
}

/// A camera jump shouldn't replace detailed pieces with blurry merged voxels.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn merged_voxels_wait_until_they_are_fine_enough() {
    let (device, queue) = open();
    let bytes = save(&device, &queue, Some(16));
    let (mut bed, file) = Bed::with((device, queue), bytes, true);
    // Load fine voxels for the individual pieces first.
    bed.distance = 11.;
    assert!(bed.settle().loaded > 0);

    for crowd in [false, true] {
        if crowd {
            bed.trees = vec![Mat4::IDENTITY; 9];
        }
        let trees = bed.trees.len() as u64;
        // Pause loading. The renderer should keep drawing the individual pieces.
        file.set(Mode::Hold);
        bed.distance = FAR;
        for _ in 0..5 {
            bed.frame();
            assert!(bed.frame().voxels[0] > trees);
        }
        assert_eq!(bed.app.counts.crowds > 0, crowd);
        // At this distance even the coarsest merged voxels are fine enough.
        bed.distance = 2000.;
        bed.frame();
        assert_eq!(bed.frame().voxels[0], trees);
        bed.distance = FAR;
        bed.frame();
        assert!(bed.frame().voxels[0] > trees);
        if !crowd {
            continue;
        }

        // Resume loading so the merged part can take over.
        file.set(Mode::Open);
        bed.settle();
        assert_eq!(bed.frame().voxels[0], trees);
    }
}

/// Nothing draws the voxels of a stored shadow map. They must count as wanted anyway, or they are
/// dropped, and then the shadows change and have to be drawn again.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn stored_shadows_keep_their_voxels() {
    let (mut bed, file) = Bed::new(true);
    // From here, only the shadows need finer voxels.
    const WIDE: f32 = 2000.;
    bed.distance = 300.;
    bed.mode = HandoffMode::Voxels;
    bed.shadow_reach = WIDE;
    let camera_only = bed.settle().loaded;
    bed.trees = (0..100)
        .map(|i| {
            let place = Vec3::new((i % 10) as f32 - 4.5, 0., (i / 10) as f32 - 4.5);
            Mat4::from_translation(6. * place)
        })
        .collect();
    (bed.shadow_reach, bed.store_shadows) = (40., true);
    let stats = bed.settle();
    assert!(stats.loaded > camera_only);
    for _ in 0..3 {
        bed.frame();
    }
    assert!(bed.app.stored && bed.app.counts.crowds > 0);

    // Voxels that nobody wants stay for a while, so wait for longer than that.
    let reads = file.reads();
    for i in 0..FORGOTTEN {
        bed.frame();
        assert!(bed.app.stored, "the shadows are drawn again in frame {i}");
        assert_eq!(bed.app.streamed, stats, "frame {i}");
    }
    assert_eq!(file.reads(), reads);

    // Once the shadow map is coarse again, the same voxels do get dropped.
    bed.shadow_reach = WIDE;
    for _ in 0..FORGOTTEN {
        bed.frame();
    }
    assert!(bed.app.streamed.dropped > stats.dropped);
}

/// Loading finer voxels for the camera should redraw only shadow maps that need the extra detail.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn stored_shadows_ignore_voxels_that_they_dont_need() {
    for (reach, redrawn) in [(2000., false), (40., true)] {
        let (mut bed, file) = Bed::new(true);
        // Start far enough away for the camera to use the coarsest voxels.
        (bed.distance, bed.mode) = (300., HandoffMode::Voxels);
        (bed.shadow_reach, bed.store_shadows) = (reach, true);
        file.set(Mode::Hold);
        for _ in 0..5 {
            bed.frame();
        }
        assert!(bed.app.stored && bed.app.streamed.loaded == 0);

        // Count shadow redraws while finer voxels load.
        bed.distance = FAR;
        file.set(Mode::Open);
        let end = Instant::now() + Duration::from_secs(20);
        let (mut count, mut still) = (0, 0);
        while still < 10 {
            bed.frame();
            count += u32::from(!bed.app.stored);
            let stats = bed.app.streamed;
            let done = stats.jobs == 0 && stats.coarse_parts == 0;
            still = if done { still + 1 } else { 0 };
            assert!(Instant::now() < end, "timed out: {stats:?}");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(bed.app.streamed.loaded > 0);
        assert_eq!(count > 0, redrawn, "{count} times for {reach}");
    }
}

/// The camera draws the tree as triangles and the coarse map uses merged voxels. Neither view needs
/// to load voxels for individual pieces.
#[test]
#[ignore = "uses a native wgpu adapter"]
fn coarse_shadow_maps_load_no_pieces() {
    let (device, queue) = open();
    let bytes = save(&device, &queue, Some(16));
    let (mut bed, _) = Bed::with((device, queue), bytes, true);
    bed.shadow_reach = 100.;
    for (trees, crowds) in [(1, 0), (9, 1)] {
        bed.trees = vec![Mat4::IDENTITY; trees];
        let stats = bed.settle();
        let totals = bed.frame();
        assert_eq!(bed.app.counts.crowds, crowds);
        assert_eq!(totals.voxels, [0, trees as u64]);
        assert!(totals.meshlets.drawn[0] > totals.meshlets.drawn[1]);
        // Of the tree's five detail levels, the coarsest always stays loaded.
        assert!((1..=4).contains(&stats.loaded), "{stats:?}");
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn plain_voxels_can_be_drawn_alone() {
    let (device, queue) = open();
    let file = ModelFile::from_bytes(&saved(&device, &queue)).unwrap();
    let voxels = file.voxels().iter().flatten().next().unwrap();
    let model = ModelFile::from_voxels(voxels.clone()).unwrap();
    let bytes = model.to_bytes().unwrap();
    let start = Instant::now();
    let (mut bed, _) = Bed::with((device, queue), bytes, true);
    let startup = start.elapsed();
    let stats = bed.settle();
    assert_eq!(stats.loaded, voxels.levels().len() as u64 - 1);
    let totals = bed.frame();
    assert_eq!((totals.voxels[0], totals.meshlets.drawn), (1, [0, 0]));
    report_costs(&bed, startup, &totals);
    assert!(leaves(&bed.image()) > 10_000);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn plain_meshlets_can_be_drawn_alone() {
    let (device, queue) = open();
    let Source::Gpu(model) = tree::bake_with(
        (&device, &queue),
        &tree::CONFIG.replace("[meshlets, voxlets]", "[meshlets]"),
    )
    .unwrap() else {
        unreachable!()
    };
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let bytes = baker.read(&model, [0; 16]).unwrap().to_bytes().unwrap();
    let start = Instant::now();
    let (mut bed, _) = Bed::with((device, queue), bytes, true);
    let startup = start.elapsed();
    let totals = bed.frame();
    assert!(totals.meshlets.drawn[0] > 0);
    assert_eq!(totals.voxels, [0, 0]);
    assert_eq!(bed.app.counts.passes, 0);
    report_costs(&bed, startup, &totals);
    assert!(leaves(&bed.image()) > 10_000);
}

/// Report measured costs with --nocapture. Exclude baking the fixture and opening the adapter.
fn report_costs(bed: &Bed, startup: Duration, totals: &Totals) {
    let app = &bed.app;
    assert_eq!(totals.meshlets.missed, 0);
    println!(
        "setup {startup:?}, {} list bytes, {} voxel bytes, {} bytes uploaded in the final frame",
        app.renderer.list_bytes(),
        app.loader.voxel_bytes(),
        app.counts.uploaded,
    );
}

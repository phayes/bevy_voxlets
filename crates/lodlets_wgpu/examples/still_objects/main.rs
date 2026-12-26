//! Times a landscape of trees that never move, without a window.
//!
//! ```sh
//! cargo run --release -p lodlets_wgpu --example still_objects
//! cargo run --release -p lodlets_wgpu --example still_objects -- --counts 100000 --view overlook
//! ```
//!
//! For each tree count, the benchmark reports median CPU and GPU times and bytes uploaded per
//! frame. By default it runs twice, once with a stationary camera and once with a camera moving
//! sideways. Four shadow maps follow the camera in whole pixels.
//!
//! Use `--motion still,moving,turning` to run all three motions or list just the ones you want.
//! Turning in place keeps the shadow maps fixed. Use `--lights 0` to disable shadows or
//! `--lights 2` to draw only the two maps covering the smallest areas. With `--shadow-size 1024`,
//! each map is 1024 pixels wide and tall.
//!
//! Use `--lists 8` to budget 8 MiB per meshlet list. Smaller lists can require more rounds.
//!
//! GPU pass times exclude overlap with earlier passes and can include preparation between passes.
//!
//! Far meshes are off by default. Use `--far 0.5` to combine distant trees into meshes with cells
//! 0.5 world units wide. Each mesh covers a square 32 units on a side. Use `--group 128` for
//! squares 128 units on a side. Building the visible meshes can take minutes and gigabytes of
//! memory. Timing waits for them for up to 400 seconds.
//!
//! By default, the switch to a far mesh is halfway complete when a cell spans about 1.75 pixels.
//! Use `--far-switch 1000` to show meshes as close as possible, even if they look coarse.
//!
//! Use `--crowds off` to have the CPU process trees one at a time.
//! Use `--passes 1` to time a single pass that draws voxels from near to far.
//! Use `--split 16` to divide the leaves of each tree into parts of up to 16 twigs.
//! Use `--shared 0.16` to draw each distant tree's trunk and leaves together as voxels. The number
//! is the smallest shared voxel width. Choose a size from `tree.rs` or add larger sizes with
//! `--coarser 3` (0.64, 1.28 and 2.56 units).
//! Leaf voxels and shared tree voxels are opaque by default. Use `--solid off` to allow
//! partial transparency. This can preserve finer detail up close but takes longer to draw.
//! Use `--quality medium` or `--quality low` to compare faster presets with the default `high`.
//!
//! Use `--shadows stay` to keep the shadow maps over the same ground as the camera moves.
//! Most frames can then reuse stored shadows. Use `--store off` to redraw them every frame.
//! Use `--reaches 1500` for one shadow map covering a square 3000 world units wide. For multiple
//! maps, list up to four half-widths.
//!
//! Use `--draw voxels` or `--draw meshes` to keep every tree in the chosen format at all distances.
//!
//! For an overhead view of 100,000 trees scattered across hills, run the example with 12
//! separately loaded copies of the same model.
//!
//! ```sh
//! cargo run --release -p lodlets_wgpu --example still_objects -- \
//!     --counts 100000 --models 12 --width 2900 --view above
//! ```
#[allow(dead_code)]
#[path = "../lodlets_renderer/app.rs"]
mod app;
#[allow(dead_code)]
#[path = "../lodlets_renderer/screen.rs"]
mod screen;
#[allow(dead_code)]
#[path = "../lodlets_renderer/tree.rs"]
mod tree;

use anyhow::{Context, Result, bail, ensure};
use app::{programs, settings};
use glam::{
    DQuat, DVec3, Mat4, UVec2, Vec3,
    camera::rh::proj::directx::{orthographic, perspective_infinite_reverse},
    dcamera::rh::view::look_at_mat4,
};
use lodlets::ViewQuality;
use lodlets_wgpu::draw::{
    Bindings, Camera, Canvas, DrawModel, FarGroup, FarTotals, Formats, FrameSettings, FrameView,
    GroupId, HandoffMode, Loader, Look, Material, Member, Object, ObjectId, PreviousUniform,
    Renderer, Scene, Shader, Streaming, Targets, Update, ViewId, ViewUniform,
};
use screen::{COLORS, DEPTH, Screen};
use std::{
    cell::RefCell,
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};
use wgpu as w;

const SIZE: UVec2 = UVec2::new(1920, 1080);
/// Bytes from one [`ViewUniform`] to the next.
const VIEW: u32 = 512;
/// Half the width of the area that each shadow map covers, in world units.
const CASCADES: [f32; 4] = [12., 40., 130., 420.];
/// Half-width of each overhead shadow map as a fraction of the landscape width.
const WIDE_CASCADES: [f32; 4] = [0.05, 0.12, 0.3, 0.7];
/// Distance between neighbouring trees.
const SPACING: f32 = 4.5;
/// Memory budget for far meshes, large enough to keep them all on a large machine.
const FAR_BYTES: u64 = 24 << 30;
/// Time limit for waiting for far meshes before timing begins.
const PATIENCE: Duration = Duration::from_secs(400);
/// Frames before timing starts.
const WARMUP: usize = 12;
const MOST_MARKS: u32 = 64;
/// Maximum number of GPU passes timed per frame.
const MOST_PASSES: u32 = 256;
/// Timing individual steps requires both features. Devices with only `TIMESTAMP_QUERY`
/// can still time whole passes.
const TIMESTAMPS: w::Features =
    w::Features::TIMESTAMP_QUERY.union(w::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

struct Args {
    counts: Vec<u32>,
    frames: usize,
    /// Number of separate copies of the same tree model to load. Must be at least one.
    models: usize,
    /// Side length of the hilly square in world units. Use a positive, finite value to scatter
    /// trees or omit `--width` to plant them in rows.
    width: Option<f32>,
    view: Place,
    /// See [`FrameSettings::crowds`].
    crowds: bool,
    /// Maximum number of passes to draw the camera's voxels. Defaults to 4.
    /// See [`FrameSettings::voxel_passes`] for how this affects performance.
    passes: usize,
    /// The most twigs in each part of the leaves. All of them share one part if this is `None`.
    split: Option<u32>,
    /// Smallest voxel width for a whole tree. `None` keeps the trunk and leaves separate.
    shared: Option<f32>,
    /// Number of extra voxel sizes. Each doubles the previous width.
    coarser: u32,
    /// True for `--shadows follow` (the default). With `stay`, the maps cover their starting area.
    shadows_follow: bool,
    /// Number of shadow maps to draw, starting with the smallest area.
    lights: usize,
    /// Half-width of each shadow map in world units. Omit to use [`CASCADES`] or [`WIDE_CASCADES`].
    reaches: Option<Vec<f32>>,
    /// See [`FrameSettings::store_shadows`].
    store: bool,
    /// See [`Object::mode`].
    mode: HandoffMode,
    /// Side length of each square shadow map in pixels.
    shadow_size: u32,
    /// Memory budget per meshlet list in MiB. See [`FrameSettings::list_bytes`].
    lists: u64,
    motions: Vec<Motion>,
    /// Far mesh cell width in world units. `None` keeps distant trees separate.
    far: Option<f32>,
    /// Side length in world units of the ground square covered by one far mesh.
    group: f32,
    /// Far mesh cell width in screen pixels halfway through the transition from voxels. `None` uses
    /// [`ViewQuality::far_switch`] from the selected preset.
    far_switch: Option<f32>,
    /// Make leaf voxels and shared tree voxels opaque. Defaults to `true`.
    solid: bool,
    /// Detail preset for the camera and its shadows. Defaults to high.
    quality: ViewQuality,
}

/// Camera movement selected by `--motion`.
#[derive(Clone, Copy, PartialEq)]
enum Motion {
    Still,
    /// Move sideways by 0.05 world units per frame (3 units per second at 60 fps).
    Moving,
    /// Rotate in place by 0.01 radians per frame.
    Turning,
}

/// Camera positions available through `--view`.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    /// Start among the trees near the center.
    Inside,
    /// Look across the trees from the edge of the landscape.
    Overlook,
    /// Look down toward the center from high above the landscape.
    Above,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut own = Self {
            counts: vec![7_000, 25_000, 100_000, 250_000],
            frames: 40,
            models: 1,
            width: None,
            view: Place::Inside,
            crowds: true,
            passes: settings(ViewQuality::HIGH).voxel_passes,
            split: None,
            shared: None,
            coarser: 0,
            shadows_follow: true,
            lights: CASCADES.len(),
            reaches: None,
            store: true,
            mode: HandoffMode::Auto,
            shadow_size: 2048,
            lists: settings(ViewQuality::HIGH).list_bytes >> 20,
            motions: vec![Motion::Still, Motion::Moving],
            far: None,
            group: 32.,
            far_switch: None,
            solid: true,
            quality: ViewQuality::HIGH,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let value = args
                .next()
                .with_context(|| format!("{arg} needs a value"))?;
            match arg.as_str() {
                "--counts" => {
                    let counts = value.split(',').map(str::parse);
                    own.counts = counts.collect::<Result<_, _>>()?;
                }
                "--frames" => own.frames = value.parse()?,
                "--models" => own.models = value.parse()?,
                "--passes" => own.passes = value.parse()?,
                "--split" => own.split = Some(value.parse()?),
                "--shared" => own.shared = Some(value.parse()?),
                "--coarser" => own.coarser = value.parse()?,
                "--lights" => own.lights = value.parse()?,
                "--reaches" => {
                    let reaches = value.split(',').map(str::parse);
                    let reaches = reaches.collect::<Result<Vec<_>, _>>()?;
                    own.lights = reaches.len();
                    own.reaches = Some(reaches);
                }
                "--store" => {
                    own.store = match value.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => bail!("--store must be on or off"),
                    }
                }
                "--draw" => {
                    own.mode = match value.as_str() {
                        "auto" => HandoffMode::Auto,
                        "meshes" => HandoffMode::Mesh,
                        "voxels" => HandoffMode::Voxels,
                        _ => bail!("--draw must be auto, meshes or voxels"),
                    }
                }
                "--far" => own.far = Some(value.parse()?),
                "--group" => own.group = value.parse()?,
                "--far-switch" => own.far_switch = Some(value.parse()?),
                "--solid" => {
                    own.solid = match value.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => bail!("--solid must be on or off"),
                    }
                }
                "--quality" => {
                    own.quality = match value.as_str() {
                        "high" => ViewQuality::HIGH,
                        "medium" => ViewQuality::MEDIUM,
                        "low" => ViewQuality::LOW,
                        _ => bail!("--quality must be high, medium or low"),
                    }
                }
                "--shadow-size" => own.shadow_size = value.parse()?,
                "--lists" => own.lists = value.parse()?,
                "--motion" => {
                    let motions = value.split(',').map(|name| match name {
                        "still" => Ok(Motion::Still),
                        "moving" => Ok(Motion::Moving),
                        "turning" => Ok(Motion::Turning),
                        _ => bail!("--motion must list still, moving or turning"),
                    });
                    own.motions = motions.collect::<Result<_>>()?;
                }
                "--width" => own.width = Some(value.parse()?),
                "--view" => {
                    own.view = match value.as_str() {
                        "inside" => Place::Inside,
                        "overlook" => Place::Overlook,
                        "above" => Place::Above,
                        _ => bail!("--view must be inside, overlook or above"),
                    }
                }
                "--crowds" => {
                    own.crowds = match value.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => bail!("--crowds must be on or off"),
                    }
                }
                "--shadows" => {
                    own.shadows_follow = match value.as_str() {
                        "follow" => true,
                        "stay" => false,
                        _ => bail!("--shadows must be follow or stay"),
                    }
                }
                _ => bail!("unknown option {arg}"),
            }
        }
        ensure!(own.frames > 0, "--frames must be at least 1");
        ensure!(own.models > 0, "--models must be at least 1");
        ensure!(own.lights <= CASCADES.len(), "--lights must be 0 to 4");
        let reaches = own.reaches.as_ref().map_or(CASCADES.len(), Vec::len);
        ensure!(
            own.lights <= reaches,
            "--reaches has fewer values than --lights"
        );
        ensure!(
            (1..=8192).contains(&own.shadow_size),
            "--shadow-size must be 1 to 8192"
        );
        ensure!((1..=1024).contains(&own.lists), "--lists must be 1 to 1024");
        for (name, size) in [("--far", own.far.unwrap_or(1.)), ("--group", own.group)] {
            ensure!(
                size.is_finite() && size > 0.,
                "{name} must be more than zero"
            );
        }
        let width = own.width.unwrap_or(1.);
        ensure!(
            width.is_finite() && width > 0.,
            "--width must be more than zero"
        );
        Ok(own)
    }
}

/// Named values, one list per name, in the order in which they first appeared. Most are times in
/// milliseconds.
#[derive(Default)]
struct Times(Vec<(String, Vec<f64>)>);

impl Times {
    fn add(&mut self, name: &str, value: f64) {
        match self.0.iter_mut().find(|(own, _)| own == name) {
            Some((_, values)) => values.push(value),
            None => self.0.push((name.to_owned(), vec![value])),
        }
    }

    fn print(&mut self, title: &str) {
        println!("  {title}");
        for (name, times) in &mut self.0 {
            times.sort_by(f64::total_cmp);
            let at = |t: f64| times[((times.len() - 1) as f64 * t).round() as usize];
            let mean = times.iter().sum::<f64>() / times.len() as f64;
            println!(
                "    {name:<40}{:>9.3}  (95%: {:.3}, mean: {mean:.3})",
                at(0.5),
                at(0.95)
            );
        }
    }
}

/// Render targets and GPU timing data for a frame.
struct Stage {
    screen: Screen,
    shadows: Vec<w::TextureView>,
    /// Slots for up to [`MOST_MARKS`] step timestamps, then two timestamps per pass.
    /// Absent when the device lacks timestamp queries.
    queries: Option<w::QuerySet>,
    /// Whether the GPU can record timestamps between passes.
    steps: bool,
    marks: RefCell<Vec<&'static str>>,
    /// View index for each pass, paired with the step name when the step finishes.
    passes: RefCell<Vec<(usize, &'static str)>>,
}

impl Stage {
    fn new(device: &w::Device, shadow_size: u32) -> Self {
        let shadow = |_| {
            let texture = device.create_texture(&w::TextureDescriptor {
                label: None,
                size: w::Extent3d {
                    width: shadow_size,
                    height: shadow_size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format: DEPTH,
                usage: w::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            texture.create_view(&Default::default())
        };
        let features = device.features();
        let queries = features.contains(w::Features::TIMESTAMP_QUERY).then(|| {
            device.create_query_set(&w::QuerySetDescriptor {
                label: None,
                ty: w::QueryType::Timestamp,
                count: MOST_MARKS + 2 * MOST_PASSES,
            })
        });
        Self {
            screen: Screen::new(device, SIZE),
            shadows: (0..CASCADES.len()).map(shadow).collect(),
            queries,
            steps: features.contains(TIMESTAMPS),
            marks: Default::default(),
            passes: Default::default(),
        }
    }

    /// Reserves start and end timestamps for this pass if supported and slots remain.
    fn time(&self, view: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        let mut passes = self.passes.borrow_mut();
        let row = passes.len() as u32;
        let query_set = self.queries.as_ref().filter(|_| row < MOST_PASSES)?;
        passes.push((view, ""));
        let first = MOST_MARKS + 2 * row;
        Some(w::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(first),
            end_of_pass_write_index: Some(first + 1),
        })
    }

    fn shadow<'e>(
        &self,
        encoder: &'e mut w::CommandEncoder,
        light: usize,
        load: w::LoadOp<f32>,
        times: Option<w::RenderPassTimestampWrites>,
    ) -> w::RenderPass<'e> {
        encoder.begin_render_pass(&w::RenderPassDescriptor {
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &self.shadows[light],
                depth_ops: Some(w::Operations {
                    load,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: times,
            ..Default::default()
        })
    }
}

impl Canvas for Stage {
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, view: usize) -> w::RenderPass<'e> {
        let times = self.time(view);
        match view.checked_sub(1) {
            None => self.screen.pass(encoder, view, false, times),
            Some(light) => self.shadow(encoder, light, w::LoadOp::Load, times),
        }
    }

    fn copy_depth(&self, encoder: &mut w::CommandEncoder) {
        self.screen.copy_depth(encoder);
    }

    fn mark(&self, encoder: &mut w::CommandEncoder, done: &'static str) {
        let mut passes = self.passes.borrow_mut();
        for (_, name) in passes.iter_mut().filter(|(_, name)| name.is_empty()) {
            *name = done;
        }
        let Some(queries) = self.queries.as_ref().filter(|_| self.steps) else {
            return;
        };
        let mut marks = self.marks.borrow_mut();
        let row = marks.len() as u32;
        if row < MOST_MARKS {
            encoder.write_timestamp(queries, row);
            marks.push(done);
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse()?;
    let (device, queue) = pollster::block_on(open())?;
    let gpu = (&device, &queue);
    let mut config = tree::CONFIG.to_owned();
    if let Some(twigs) = args.split {
        config = config.replace("keep_area", &format!("split: {twigs}, keep_area"));
    }
    let more = (1..=args.coarser).map(|i| format!(", {}", 0.32 * f64::from(i).exp2()));
    config = config.replace("0.32", &format!("0.32{}", more.collect::<String>()));
    let solid = args.solid;
    config = config.replace("keep_area", &format!("solid: {solid}, keep_area"));
    if let Some(finest) = args.shared {
        config = config.replace("lets]", "lets, tree]");
        config += &format!("shared: {{ tree: {{ finest: {finest}, solid: {solid} }} }}\n");
    }
    let source = tree::bake_with(gpu, &config)?;
    let parts = source.layout().parts.iter();
    let (own, merged): (Vec<_>, Vec<_>) = parts.partition(|part| part.merges == 0);
    let (own, merged) = (own.len(), merged.len());
    println!("{own} parts in each tree, and {merged} that merge some of them");
    for &count in &args.counts {
        for &motion in &args.motions {
            // Start again each time, so that no case profits from the one before.
            run(gpu, &source, &args, count, motion)?;
        }
    }
    Ok(())
}

fn run(
    (device, queue): (&w::Device, &w::Queue),
    source: &lodlets_wgpu::draw::Source,
    args: &Args,
    count: u32,
    motion: Motion,
) -> Result<()> {
    let shaders = programs(device)?;
    let leaf = Arc::new(Shader::new(device, shaders.leaf));
    let formats = Formats {
        colors: COLORS.to_vec(),
        depth: DEPTH,
        words: [0; 2],
    };
    let loader = Loader::new(formats, shaders.programs, None);
    let models = (0..args.models).map(|_| load(&loader, source, (device, queue)));
    let models = models.collect::<Result<Vec<_>>>()?;
    let leaves = models[0].materials.iter().map(|&material| {
        let tag = &source.layout().scene.materials[material].tag;
        tag.as_deref() == Some("Leaf")
    });
    let leaves: Vec<_> = leaves.collect();

    let stage = Stage::new(device, args.shadow_size);
    let buffer = |size: u64, usage| {
        device.create_buffer(&w::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let uniform = w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST;
    let view_rows = buffer(u64::from(VIEW) * (1 + CASCADES.len() as u64), uniform);
    let previous = buffer(size_of::<PreviousUniform>() as u64, uniform);
    let bytes = 8 * u64::from(MOST_MARKS + 2 * MOST_PASSES);
    let usage = w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC;
    let resolved = buffer(bytes, usage);
    let usage = w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST;
    let read = buffer(bytes, usage);

    let side = f64::from(count).sqrt().ceil() as u32;
    let mut scene = Scene::default();
    for id in 0..count {
        let world = match args.width {
            Some(width) => scatter(id, width),
            None => place(id, side),
        };
        scene.insert(Object {
            mode: args.mode,
            ..object(id, id as usize % args.models, world)
        });
    }

    // Group trees by the square of ground they occupy so each square gets one far mesh.
    let members = scene.iter().map(|(_, entry)| {
        let object = &entry.object;
        let look = object.look.expect("every tree has a model");
        let at = (object.world.w_axis / args.group).floor().as_ivec4();
        let at = at.as_uvec4();
        let group = GroupId(u64::from(at.x) << 32 | u64::from(at.z));
        let own = Member {
            key: (object.id, models[look].id),
            world: object.world,
            seed: object.seed,
            mode: object.mode,
        };
        (group, own, look)
    });
    let members: Vec<_> = members.collect();
    let groups = members.iter().zip(args.far.iter().cycle());
    let groups: HashMap<_, _> = groups
        .map(|((group, ..), &pitch)| (*group, FarGroup::new(pitch)))
        .collect();

    let width = args.width.unwrap_or(side as f32 * SPACING);
    let half = 0.5 * f64::from(width);
    let ground = args.width.map_or(0., |_| f64::from(height(0., 0.)));
    let frame_settings = FrameSettings {
        store_shadows: args.store,
        crowds: args.crowds,
        voxel_passes: args.passes,
        list_bytes: args.lists << 20,
        ..settings(ViewQuality {
            far_switch: args.far_switch.unwrap_or(args.quality.far_switch),
            ..args.quality
        })
    };

    let mut renderer = Renderer::default();
    let (mut cpu, mut gpu) = (Times::default(), Times::default());
    let mut last = None;
    let (mut uploaded, mut drawn, mut stored) = (Times::default(), None, 0);
    let (mut handled, mut most_rounds) = ([0; 3], 0);
    let (mut next, mut settled) = (0, 0);
    let (started, mut far) = (Instant::now(), FarTotals::default());
    while next < WARMUP + args.frames {
        // Repeat the last warmup frame while waiting for visible far meshes or the timeout.
        let number = next;
        let waits = args.far.is_some() && number + 1 == WARMUP;
        let (step, turn) = match motion {
            Motion::Still => (0., 0.),
            Motion::Moving => (0.05 * number as f64, 0.),
            Motion::Turning => (0., 0.01 * number as f64),
        };
        let (eye, ahead) = match args.view {
            Place::Inside => (DVec3::new(step, ground + 9., 0.), DVec3::new(0., -7., -22.)),
            Place::Overlook => (DVec3::new(step, 40., half), DVec3::new(0., -30., -300.)),
            Place::Above => {
                let eye = DVec3::new(step, 2.2 * half, 1.4 * half);
                (eye, DVec3::new(step, 0., 0.) - eye)
            }
        };
        let view = look_at_mat4(eye, eye + DQuat::from_rotation_y(turn) * ahead, DVec3::Y);
        let lens = perspective_infinite_reverse(0.8, SIZE.x as f32 / SIZE.y as f32, 0.1);
        let camera = Camera::new(view, lens, SIZE);
        let mut cameras = vec![camera];
        // Center shadows on the camera for ground views and on its target for the overhead view.
        let (cascades, middle) = match args.view {
            Place::Above => (WIDE_CASCADES.map(|part| part * width), eye + ahead),
            _ => (CASCADES, eye),
        };
        let cascades = args.reaches.as_deref().unwrap_or(&cascades);
        let walked = if args.shadows_follow { 0. } else { step };
        let middle = middle - walked * DVec3::X;
        let depth = 600f32.max(width);
        cameras.extend(cascades[..args.lights].iter().map(|&reach| {
            let sun = DVec3::new(0.5, 0.7, 0.35).normalize();
            // Align the map to its pixel grid so sideways movement takes whole pixel steps.
            let pixel = 2. * f64::from(reach) / f64::from(args.shadow_size);
            let across = DVec3::Y.cross(sun).normalize();
            let snap = |axis: DVec3| {
                let at = middle.dot(axis);
                axis * ((at / pixel).round() * pixel - at)
            };
            let middle = middle + snap(across) + snap(sun.cross(across));
            let view = look_at_mat4(middle + f64::from(depth) * sun, middle, DVec3::Y);
            let lens = orthographic(-reach, reach, -reach, reach, 2. * depth, 0.);
            Camera::shadow(view, lens, UVec2::splat(args.shadow_size))
        }));
        for (i, camera) in (0..).zip(&cameras) {
            let row = ViewUniform::new(camera);
            queue.write_buffer(&view_rows, i * u64::from(VIEW), bytemuck::bytes_of(&row));
        }
        let before = PreviousUniform::new(&last.replace(camera).unwrap_or(camera));
        queue.write_buffer(&previous, 0, bytemuck::bytes_of(&before));
        let views = (0..).zip(cameras);
        let views = views.map(|(i, camera)| FrameView::new(ViewId([i, 0, 0]), camera));
        let views: Vec<_> = views.collect();
        loader.update(device, &mut renderer.wants, &Streaming::default());

        // Everything from here on is what an app does in every frame.
        let start = Instant::now();
        let mut steps = vec![];
        let mut clock = start;
        let mut lap = |name| {
            let now = Instant::now();
            steps.push((name, now - clock));
            clock = now;
        };
        scene.advance();
        lap("app: update the scene");

        let pipelines = loader.pipelines().context("no model is loaded")?;
        if args.far.is_some() {
            let members = members.iter().map(|(group, own, look)| {
                let own = own.clone();
                (*group, own, &models[*look])
            });
            let update = Update {
                settings: groups.clone(),
                pitch_scale: 1.,
                members: members.collect(),
                loading: Default::default(),
                most_bytes: FAR_BYTES,
            };
            far = renderer.groups.update((device, queue), pipelines, update);
            lap("app: update the far meshes");
        }
        let materials = leaves.iter().map(|&own| match own {
            true => Material::Shader(leaf.clone()),
            false => Material::Shader(pipelines.meshlets.matte.clone()),
        });
        let looks = models.iter().map(|model| {
            Some(Look {
                model: model.clone(),
                materials: materials.clone().collect(),
                version: 0,
            })
        });
        let depth = stage.screen.depth_copy.create_view(&Default::default());
        let mut frame = renderer.prepare(
            (device, queue),
            pipelines,
            &views,
            &frame_settings,
            (looks.collect(), &scene),
            Targets {
                view: &view_rows,
                previous: &previous,
                depth: &depth,
            },
        )?;
        lap("prepare");

        let mut encoder = device.create_command_encoder(&Default::default());
        drop(stage.screen.clear(&mut encoder));
        for light in 0..CASCADES.len() {
            drop(stage.shadow(&mut encoder, light, w::LoadOp::Clear(0.), None));
        }
        stage.screen.copy_depth(&mut encoder);
        stage.marks.take();
        stage.passes.take();
        stage.mark(&mut encoder, "start");
        let lights = [VIEW, 2 * VIEW, 3 * VIEW, 4 * VIEW];
        let bindings = Bindings {
            offsets: [0, 0],
            lights: &lights[..args.lights],
            materials: None,
        };
        renderer.record(
            (device, pipelines),
            &mut encoder,
            &mut frame,
            (bindings, true),
            &stage,
        );
        lap("record");
        let (marks, passes) = (stage.marks.take(), stage.passes.take());
        let ranges = [(0, marks.len()), (MOST_MARKS, 2 * passes.len())];
        for (first, used) in ranges.into_iter().filter(|(_, used)| *used > 0) {
            let queries = stage.queries.as_ref().expect("something was timed");
            let rows = first..first + used as u32;
            encoder.resolve_query_set(queries, rows, &resolved, 8 * u64::from(first));
        }
        encoder.copy_buffer_to_buffer(&resolved, 0, &read, 0, bytes);
        queue.submit([encoder.finish()]);
        lap("submit");
        let total = start.elapsed();

        read.map_async(w::MapMode::Read, .., |result| result.expect("read times"));
        device.poll(w::PollType::wait_indefinitely())?;
        let finished = start.elapsed() - total;
        let stamps: Vec<u64> = bytemuck::pod_collect_to_vec(&read.get_mapped_range(..)?);
        read.unmap();
        drawn = renderer.collect(|_| true).pop().or(drawn);
        // Allow several frames for the last mesh to fade in.
        settled = if far.waiting == 0 { settled + 1 } else { 0 };
        if !waits || settled > 20 || started.elapsed() > PATIENCE {
            next += 1;
        }
        if number < WARMUP {
            continue;
        }

        for (name, time) in steps {
            cpu.add(name, 1e3 * time.as_secs_f64());
            if name == "prepare" {
                for &(name, time) in frame.stages() {
                    cpu.add(name, 1e3 * time.as_secs_f64());
                }
            }
        }
        cpu.add("TOTAL", 1e3 * total.as_secs_f64());
        let period = 1e-6 * f64::from(queue.get_timestamp_period());
        // Several shadow maps can have a step of the same name. Add those up.
        let mut own: Vec<(&'static str, u64)> = vec![];
        for (pair, &name) in stamps.windows(2).zip(marks.iter().skip(1)) {
            let ticks = pair[1].saturating_sub(pair[0]);
            match own.iter_mut().find(|(other, _)| *other == name) {
                Some((_, sum)) => *sum += ticks,
                None => own.push((name, ticks)),
            }
        }
        for (name, ticks) in own {
            gpu.add(name, ticks as f64 * period);
        }
        if let Some(last) = marks.len().checked_sub(1) {
            let all = stamps[last].saturating_sub(stamps[0]);
            gpu.add("TOTAL", all as f64 * period);
        }

        // Count only time beyond the latest previous end to avoid counting overlap twice.
        let ends = &stamps[MOST_MARKS as usize..][..2 * passes.len()];
        let mut done = ends.first().copied().unwrap_or(0);
        let mut own: Vec<(String, f64)> = vec![];
        for (pair, (view, step)) in ends.chunks(2).zip(passes) {
            let name = match view {
                0 => format!("camera pass: {step}"),
                _ => format!("shadow map {view}: {step}"),
            };
            let time = pair[1].saturating_sub(done) as f64 * period;
            done = done.max(pair[1]);
            match own.iter_mut().find(|(other, _)| *other == name) {
                Some((_, sum)) => *sum += time,
                None => own.push((name, time)),
            }
        }
        for (name, time) in own {
            gpu.add(&name, time);
        }
        // This also counts time in which the GPU waits for work.
        gpu.add("waiting for the GPU", 1e3 * finished.as_secs_f64());
        uploaded.add("uploaded", 1e-6 * frame.counts().uploaded as f64);
        stored += frame.layers().filter(|(_, layer)| layer.ready).count();
        let counts = frame.counts();
        handled = [counts.objects, counts.crowds, counts.draws];
        most_rounds = most_rounds.max(counts.rounds);
    }

    let place = match args.view {
        Place::Inside => "inside",
        Place::Overlook => "overlook",
        Place::Above => "above",
    };
    let motion = match motion {
        Motion::Still => "still",
        Motion::Moving => "moving",
        Motion::Turning => "turning",
    };
    println!("{count} trees, {place}, {motion} camera");
    cpu.print("CPU, ms");
    gpu.print("GPU, ms");
    uploaded.print("Uploads per frame, MB");
    let maps = args.frames * args.lights;
    println!("  shadow maps kept: {stored} of {maps} in all frames");
    let [objects, crowds, draws] = handled;
    println!("  the CPU handled {objects} trees one by one and {crowds} crowds");
    println!("  draw calls: {draws}, in up to {most_rounds} rounds of choosing meshlets");
    println!("  lists: {:.1} MB", renderer.list_bytes() as f64 / 1e6);
    if args.far.is_some() {
        let time = started.elapsed().as_secs_f64();
        println!(
            "  far meshes: {far:?} of {}, {time:.0} s in all",
            groups.len()
        );
    }
    println!("  drawn: {:?}", drawn.context("the GPU reported nothing")?);
    Ok(())
}

fn load(
    loader: &Loader,
    source: &lodlets_wgpu::draw::Source,
    gpu: (&w::Device, &w::Queue),
) -> Result<Arc<DrawModel>> {
    let mut loading = loader.start(source, gpu)?;
    loop {
        if let Some(model) = loading.advance()? {
            return Ok(model);
        }
        gpu.0.poll(w::PollType::wait_indefinitely())?;
    }
}

fn object(id: u32, look: usize, world: Mat4) -> Object {
    Object {
        id: ObjectId(id.into()),
        look: Some(look),
        world,
        mode: HandoffMode::Auto,
        seed: lodlets_wgpu::draw::seed(id.into()),
        shadows: true,
        error_scale: 1.,
        voxel_scale: 1.,
        reach: 0.,
        strength: 0.,
        custom: [id, 0],
    }
}

/// Spreads trees over a square around the origin, each one turned differently.
fn place(i: u32, side: u32) -> Mat4 {
    let turn = 2.399963 * i as f32;
    let middle = 0.5 * (side - 1) as f32;
    let (x, z) = ((i % side) as f32 - middle, (i / side) as f32 - middle);
    let shift = 0.8 * Vec3::new(turn.sin(), 0., turn.cos());
    Mat4::from_translation(SPACING * Vec3::new(x, 0., z) + shift) * Mat4::from_rotation_y(turn)
}

/// Places tree `i` on the hills with a repeatable random position, rotation and scale.
fn scatter(i: u32, width: f32) -> Mat4 {
    // Mix the tree index and sample number so consecutive trees look different.
    let random = |k: u32| {
        let mut x = (4 * i + k).wrapping_mul(0x9e37_79b9);
        x = (x ^ (x >> 16)).wrapping_mul(0x85eb_ca6b);
        x = (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35);
        ((x ^ (x >> 16)) >> 8) as f32 / (1 << 24) as f32
    };
    let (x, z) = (width * (random(0) - 0.5), width * (random(1) - 0.5));
    let place = Mat4::from_translation(Vec3::new(x, height(x, z), z));
    let turn = Mat4::from_rotation_y(std::f32::consts::TAU * random(2));
    place * turn * Mat4::from_scale(Vec3::splat(1.5 + 2. * random(3)))
}

/// Ground elevation in world units at the horizontal coordinates `x` and `z`.
fn height(x: f32, z: f32) -> f32 {
    60. * (x / 210.).sin() * (z / 170.).cos() + 15. * (x / 47. + z / 61.).sin()
}

async fn open() -> Result<(w::Device, w::Queue)> {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None).await?;
    let info = adapter.get_info();
    println!("{} | {:?} | {}", info.name, info.backend, info.driver_info);
    let most = adapter.limits();
    let wanted = TIMESTAMPS | w::Features::DEPTH_CLIP_CONTROL;
    let options = w::DeviceDescriptor {
        required_features: adapter.features() & wanted,
        required_limits: w::Limits {
            max_buffer_size: most.max_buffer_size,
            max_storage_buffer_binding_size: most.max_storage_buffer_binding_size,
            ..Default::default()
        },
        ..Default::default()
    };
    Ok(adapter.request_device(&options).await?)
}

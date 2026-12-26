//! Splits a bake into steps that can run between frames.
use super::*;
use crate::readback::PAUSE;
use crate::voxels::encoding::Profile;
use field::{GpuLevel, GpuVoxels, REPORT};
use scene::Preparation;
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicUsize, Ordering},
};

/// Matches `Params` in `bake.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Params {
    lower: Vec3,
    edge: f32,
    dims: glam::UVec3,
    root: u32,
    count: u32,
    samples: u32,
    seed: u32,
    directional: u32,
    start: u32,
    batch: u32,
    colors: u32,
    tinted: u32,
    keep_filled: [f32; 2],
    pad: [u32; 2],
}

/// Limit each submission to avoid long pauses in drawing. The compute shader search gets a lower
/// limit because crowded cells take it several times longer than the device's own ray tracing.
const MOST_RAYS: u32 = 4_194_304;
const MOST_COMPUTE_RAYS: u32 = 1_048_576;
const MOST_MARKED: u32 = 65_535;
/// Maximum number of outstanding submissions per bake.
const MOST_RUNNING: usize = 2;
/// Maximum number of retries per bake after the initial tracing pass.
const MOST_REPEATS: u32 = 8;

/// Words per cell for its index, nearby triangle count and a placement index and triangle
/// index for each nearby triangle.
const LIST_WORDS: u32 = 2 + 2 * CAP;

/// One submission's worth of work.
enum Task {
    /// Marks potentially occupied cells in a range of blocks on one level.
    Mark(usize, Range<u32>),
    /// Counts the marked cells on every level.
    Count,
    /// Lists the marked cells on every level.
    List,
    /// Traces rays through a range of a level's listed cells.
    Trace(usize, Range<u32>),
    /// Discards empty cells, and some of the thin ones if the voxels are solid. Then counts the
    /// remaining cells separately for each level.
    Keep,
    /// Packs the occupied cells into the final buffers.
    Pack,
}

/// Which stage of the bake produced the next GPU report.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Marking,
    Tracing,
    Packing,
}

enum Step {
    /// Sent one batch of work to the GPU.
    Submitted,
    /// Used a report to plan the next tasks.
    Planned,
    /// Waiting for a submission, a report or another bake preparing the scene.
    Waiting,
    Done,
}

/// Buffers for one level while it bakes.
struct Working {
    grid: Grid,
    /// Block headers marking potentially occupied cells.
    marked: w::Buffer,
    /// Block headers marking cells still occupied after tracing.
    kept: w::Buffer,
    /// Cells marked for tracing at this level. The count starts at zero.
    count: u32,
    /// Marked cell indices and their tracing results, allocated after counting.
    cells: Option<[w::Buffer; 2]>,
}

/// A bake in progress. Dropping it cancels the bake.
pub struct GpuBake {
    baker: GpuBaker,
    scene: GpuScene,
    settings: Settings,
    levels: Vec<Working>,
    done: Vec<GpuLevel>,
    profile: Option<Profile>,
    /// Lists of nearby triangles for the cells in one submission.
    nearby: w::Buffer,
    /// Maximum number of cells to trace per submission.
    batch: u32,
    report: w::Buffer,
    reading: Option<Readback>,
    stage: Stage,
    /// Number of retries scheduled so far for this bake.
    repeats: u32,
    tasks: VecDeque<Task>,
    /// Outstanding submissions, oldest first.
    running: VecDeque<w::SubmissionIndex>,
    submitted: usize,
    ended: Arc<AtomicUsize>,
    /// Whether `advance` has returned the voxels or an error.
    over: bool,
}

impl GpuBaker {
    /// Pass aligned grids, finest first, and a scene on this baker's device.
    pub(super) fn start_on(
        &self,
        scene: &GpuScene,
        grids: Vec<Grid>,
        settings: Settings,
    ) -> Result<GpuBake> {
        let shared = &self.0;
        ensure!(
            scene.0.device == shared.device,
            "this model was prepared by a baker on another device"
        );
        for &grid in &grids {
            settings.validate(grid)?;
        }
        let levels = grids
            .iter()
            .map(|&grid| {
                let header =
                    || shared.empty("voxels", u64::from(grid.cells() / 64) * 12, U::STORAGE);
                Ok(Working {
                    grid,
                    marked: header()?,
                    kept: header()?,
                    count: 0,
                    cells: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // Limit each batch by rays, workgroups, grid size and space for triangle lists.
        let list = LIST_WORDS * 4;
        let most = grids.iter().map(|g| g.cells()).max().unwrap_or(0);
        let rays = match scene.0.rays {
            Some(_) => MOST_RAYS,
            None => MOST_COMPUTE_RAYS,
        };
        let batch = (rays / (3 * settings.samples * settings.samples))
            .min(MOST_GROUPS)
            .min(most)
            .min(u32::try_from(shared.largest() / u64::from(list)).unwrap_or(u32::MAX))
            .max(1);
        let nearby = u64::from(batch) * u64::from(list);
        let report = vec![field::blank_report(); levels.len()];
        let mut tasks = VecDeque::new();
        for (level, grid) in grids.iter().enumerate() {
            let blocks = ranges(grid.cells() / 64, MOST_MARKED);
            tasks.extend(blocks.map(|range| Task::Mark(level, range)));
        }
        tasks.push_back(Task::Count);
        Ok(GpuBake {
            baker: self.clone(),
            scene: scene.clone(),
            settings,
            levels,
            done: vec![],
            profile: None,
            nearby: shared.empty("voxels", nearby, U::STORAGE)?,
            batch,
            report: shared.filled("report", &report, U::STORAGE | U::COPY_SRC)?,
            reading: None,
            stage: Stage::Marking,
            repeats: 0,
            tasks,
            running: VecDeque::new(),
            submitted: 0,
            ended: Arc::default(),
            over: false,
        })
    }
}

impl GpuBake {
    /// Submits at most one batch without waiting for the GPU. Call again after `Ok(None)`.
    /// Preparing a large [`GpuScene`] can still delay drawing.
    ///
    /// Once you get `Ok(Some(voxels))`, you can use the voxels immediately in commands
    /// submitted to the same queue, even if the GPU is still writing them.
    ///
    /// The bake fails if a buffer exceeds the device limit or if any cells remain
    /// untraced after eight retries. Once you get voxels or an error, every further
    /// call returns an error.
    pub fn advance(&mut self) -> Result<Option<GpuVoxels>> {
        ensure!(!self.over, "this bake has already finished or failed");
        let result = self.advance_once();
        self.over = !matches!(result, Ok(None));
        result
    }

    fn advance_once(&mut self) -> Result<Option<GpuVoxels>> {
        self.baker.0.device.poll(w::PollType::Poll)?;
        loop {
            match self.step()? {
                Step::Planned => {}
                Step::Submitted | Step::Waiting => return Ok(None),
                Step::Done => return Ok(Some(self.result())),
            }
        }
    }

    /// Blocks until all work is submitted or the bake fails. Use a background thread if
    /// the app is drawing. Never call this in a GPU callback. As with [`GpuBake::advance`],
    /// you can use the voxels in subsequent submissions to the same queue.
    pub fn finish(mut self) -> Result<GpuVoxels> {
        ensure!(!self.over, "this bake has already finished or failed");
        loop {
            match self.step()? {
                Step::Submitted | Step::Planned => {}
                Step::Waiting => match self.running.front() {
                    Some(submission) => wait_for(&self.baker.0.device, submission)?,
                    // Give another thread time to deliver a report or prepare the shared scene.
                    None => std::thread::sleep(PAUSE),
                },
                Step::Done => return Ok(self.result()),
            }
        }
    }

    fn result(&mut self) -> GpuVoxels {
        GpuVoxels {
            fit: self.settings.fit,
            levels: std::mem::take(&mut self.done),
            profile: self.profile.take().expect("the voxels were counted"),
        }
    }

    fn step(&mut self) -> Result<Step> {
        // Forget submissions that have ended.
        let ended = self.ended.load(Ordering::Acquire);
        while self.submitted - self.running.len() < ended {
            self.running.pop_front();
        }

        if !self.tasks.is_empty() {
            if self.running.len() >= MOST_RUNNING {
                return Ok(Step::Waiting);
            }
            match self.scene.0.prepare(&self.baker.0, self.on_end())? {
                Preparation::Done => {}
                Preparation::Busy => return Ok(Step::Waiting),
                Preparation::Submitted(submission) => {
                    self.running.push_back(submission);
                    self.submitted += 1;
                    return Ok(Step::Submitted);
                }
            }
            let task = self.tasks.pop_front().unwrap();
            self.submit(task)?;
            return Ok(Step::Submitted);
        }
        let Some(reading) = &mut self.reading else {
            return Ok(Step::Done);
        };
        let Some(words) = reading.take::<u32>()? else {
            return Ok(Step::Waiting);
        };
        self.reading = None;
        self.plan(&words)?;
        Ok(Step::Planned)
    }

    /// Sizes the next buffers and queues tasks using the counts in the GPU report.
    fn plan(&mut self, words: &[u32]) -> Result<()> {
        let shared = &self.baker.0;
        let reports = words.as_chunks::<REPORT>().0;
        match self.stage {
            Stage::Marking => {
                // Make room for the marked cells, then trace them.
                self.tasks.push_back(Task::List);
                for (level, report) in self.levels.iter_mut().zip(reports) {
                    level.count = report[0];
                    let count = u64::from(level.count);
                    level.cells = Some([
                        shared.empty("voxels", count * 4, U::STORAGE)?,
                        shared.empty("voxels", (count * 24).max(24), U::STORAGE)?,
                    ]);
                }
                self.trace(|_| true);
                self.stage = Stage::Tracing;
            }
            Stage::Tracing if !reports.iter().all(field::is_traced) => {
                // Reset all reports, then retry only the levels with missing results.
                ensure!(
                    self.repeats < MOST_REPEATS,
                    "the GPU kept stopping before it had traced all voxels"
                );
                self.repeats += 1;
                let blank = vec![field::blank_report(); reports.len()];
                let blank = bytemuck::cast_slice(&blank);
                shared.queue.write_buffer(&self.report, 0, blank);
                self.trace(|id| !field::is_traced(&reports[id]));
            }
            Stage::Tracing => {
                // Allocate the final buffers.
                self.tasks.push_back(Task::Pack);
                let grids = self.levels.iter().map(|l| l.grid);
                self.profile = Some(field::profile(reports, grids)?);
                for (level, report) in self.levels.iter().zip(reports) {
                    let cells = report[0];
                    let grid = level.grid;
                    let blocks = u64::from(grid.cells() / 64);
                    let words = 3 * blocks + u64::from(cells) * self.settings.fit.stride() as u64;
                    let usage = U::STORAGE | U::COPY_SRC;
                    self.done.push(GpuLevel {
                        grid,
                        buffer: shared.empty("voxels", words * 4, usage)?,
                        words: words as u32,
                        cells,
                    });
                }
                self.stage = Stage::Packing;
            }
            Stage::Packing => unreachable!("nothing asks for a report while packing"),
        }
        Ok(())
    }

    /// Queues tracing for the selected levels, then counts the cells to keep at every level.
    /// The shader skips cells it has already traced.
    fn trace(&mut self, wanted: impl Fn(usize) -> bool) {
        for (id, level) in self.levels.iter().enumerate().filter(|(id, _)| wanted(*id)) {
            let cells = ranges(level.count, self.batch);
            self.tasks.extend(cells.map(|range| Task::Trace(id, range)));
        }
        self.tasks.push_back(Task::Keep);
    }

    /// Returns a callback that counts one completed submission.
    fn on_end(&self) -> impl FnOnce() + Send + 'static {
        let ended = self.ended.clone();
        move || {
            ended.fetch_add(1, Ordering::Release);
        }
    }

    fn submit(&mut self, task: Task) -> Result<()> {
        let device = &self.baker.0.device;
        let mut encoder = device.create_command_encoder(&Default::default());
        self.encode(&task, &mut encoder);
        if matches!(task, Task::Count | Task::Keep) {
            self.reading = Some(Readback::record(device, &mut encoder, &self.report));
        }
        encoder.on_submitted_work_done(self.on_end());
        self.running.push_back(self.baker.0.submit(encoder)?);
        self.submitted += 1;
        if matches!(task, Task::Pack) {
            // Free the working buffers.
            self.levels.clear();
        }
        Ok(())
    }

    fn encode(&self, task: &Task, encoder: &mut w::CommandEncoder) {
        let shared = &self.baker.0;
        let tracing = match &shared.rays {
            Some(rays) if self.scene.0.rays.is_some() => rays,
            _ => shared.compute(),
        };
        match task {
            Task::Mark(level, blocks) => {
                let level = &self.levels[*level];
                let params = self.params(level.grid, blocks);
                let mut entries = self.scene_entries(1..3);
                entries.push((13, level.marked.as_entire_binding()));
                let groups = params.batch.div_ceil(64);
                shared.run(encoder, &tracing.mark_blocks, &params, &entries, groups);
                shared.run(encoder, &tracing.mark, &params, &entries, params.batch);
            }
            Task::Count => {
                for (id, level) in self.levels.iter().enumerate() {
                    self.rank(encoder, id, &level.marked);
                }
            }
            Task::List => self.pack(encoder, &shared.packing.list, |id| {
                let [cells, _] = self.levels[id].cells();
                vec![
                    (3, self.levels[id].marked.as_entire_binding()),
                    (4, cells.as_entire_binding()),
                ]
            }),
            Task::Trace(level, range) => {
                let level = &self.levels[*level];
                let [cells, records] = level.cells();
                let params = self.params(level.grid, range);
                let mut entries = self.scene_entries(1..3);
                entries.push((7, cells.as_entire_binding()));
                entries.push((9, self.nearby.as_entire_binding()));
                let groups = params.batch.div_ceil(64);
                shared.run(encoder, &tracing.prepare_cells, &params, &entries, groups);

                let mut entries = self.scene_entries(1..7);
                entries.push((7, self.nearby.as_entire_binding()));
                entries.push((8, records.as_entire_binding()));
                entries.extend(self.rays_entry());
                shared.run(encoder, &tracing.bake, &params, &entries, params.batch);
            }
            Task::Keep => {
                self.pack(encoder, &shared.packing.keep, |id| {
                    let level = &self.levels[id];
                    let [_, records] = level.cells();
                    vec![
                        (1, level.kept.as_entire_binding()),
                        (2, self.report.as_entire_binding()),
                        (3, level.marked.as_entire_binding()),
                        (5, records.as_entire_binding()),
                    ]
                });
                for (id, level) in self.levels.iter().enumerate() {
                    self.rank(encoder, id, &level.kept);
                }
            }
            Task::Pack => {
                self.pack(encoder, &shared.packing.pack, |id| {
                    let level = &self.levels[id];
                    let [_, records] = level.cells();
                    vec![
                        (3, level.marked.as_entire_binding()),
                        (5, records.as_entire_binding()),
                        (6, level.kept.as_entire_binding()),
                        (7, self.done[id].buffer.as_entire_binding()),
                    ]
                });
                let kept = |id: usize| (1, self.levels[id].kept.as_entire_binding());
                let both =
                    |id: usize| vec![kept(id), (7, self.done[id].buffer.as_entire_binding())];
                let [x, y, z] = &shared.packing.jumps;
                self.pack(encoder, x, both);
                self.pack(encoder, y, |id| vec![kept(id)]);
                self.pack(encoder, z, both);
            }
        }
    }

    /// Settings for a shader that works on part of a grid.
    fn params(&self, grid: Grid, range: &Range<u32>) -> Params {
        Params {
            lower: grid.lower,
            edge: grid.edge,
            dims: grid.dims,
            root: self.scene.0.root,
            count: self.scene.0.placements,
            samples: self.settings.samples,
            seed: self.settings.seed,
            directional: self.settings.fit as u32,
            start: range.start,
            batch: range.len() as u32,
            colors: self.scene.0.colors,
            tinted: self.scene.0.tinted.into(),
            keep_filled: self.settings.keep_filled.limits(),
            pad: [0; 2],
        }
    }

    /// Returns the scene's buffers for a range of the bake shader's bindings.
    fn scene_entries(&self, bindings: Range<u32>) -> Vec<Entry<'_>> {
        bindings
            .map(|i| (i, self.scene.0.buffers[i as usize - 1].as_entire_binding()))
            .collect()
    }

    fn rays_entry(&self) -> Option<Entry<'_>> {
        self.scene.0.rays.as_ref().map(|r| (12, r.as_binding()))
    }

    /// Runs the packing shader over all blocks. Supply each level's bindings by index.
    fn pack<'a>(
        &self,
        encoder: &mut w::CommandEncoder,
        pipeline: &w::ComputePipeline,
        entries: impl Fn(usize) -> Vec<Entry<'a>>,
    ) {
        for (id, level) in self.levels.iter().enumerate() {
            for blocks in ranges(level.grid.cells() / 64, MOST_GROUPS) {
                let mut params = self.packing(id);
                params.start = blocks.start;
                let groups = blocks.len() as u32;
                self.baker
                    .0
                    .run(encoder, pipeline, &params, &entries(id), groups);
            }
        }
    }

    /// Records a pass that converts block counts into offsets in the cell list.
    fn rank(&self, encoder: &mut w::CommandEncoder, id: usize, header: &w::Buffer) {
        let shared = &self.baker.0;
        let entries = [
            (1, header.as_entire_binding()),
            (2, self.report.as_entire_binding()),
        ];
        shared.run(
            encoder,
            &shared.packing.rank,
            &self.packing(id),
            &entries,
            1,
        );
    }

    fn packing(&self, id: usize) -> field::Params {
        let grid = self.levels[id].grid;
        field::Params {
            blocks: grid.dims / 4,
            stride: self.settings.fit.stride() as u32,
            start: 0,
            slot: (id * REPORT) as u32,
            edge: grid.edge,
            seed: self.settings.solid_seed(grid),
            solid: self.settings.solid.into(),
            pad: [0; 3],
        }
    }
}

impl Working {
    /// Returns the cell indices and tracing buffer. Panics before the count is processed.
    fn cells(&self) -> &[w::Buffer; 2] {
        self.cells.as_ref().expect("the cells were counted")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open() -> GpuBaker {
        let instance =
            w::Instance::new(w::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None);
        let adapter = pollster::block_on(adapter).unwrap();
        let options = GpuBaker::device_options(&adapter, false);
        let (device, queue) = pollster::block_on(adapter.request_device(&options)).unwrap();
        GpuBaker::new(&device, &queue).unwrap()
    }

    /// A sloped sheet leaves many marked cells empty even after successful tracing.
    fn sheet() -> Source {
        let corners = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)];
        let vertices = corners.map(|(x, y)| Vertex::at(Vec3::new(x, y, 0.3 * x + 0.2 * y)));
        let faces = vec![[0, 1, 2], [0, 2, 3]];
        Source::single(vertices.into(), faces, Material::opaque(Vec3::ONE))
    }

    /// Lets the test edit each new batch of planned tasks before submission.
    /// Returns the baked voxels and the number of retries.
    fn bake(
        baker: &GpuBaker,
        settings: Settings,
        mut change: impl FnMut(&mut VecDeque<Task>),
    ) -> Result<(Voxels, u32)> {
        let scene = baker.upload(&sheet().prepare()?)?;
        let mut job = baker.start(&scene, &[0.02, 0.04], settings)?;
        loop {
            match job.step()? {
                Step::Submitted => {}
                Step::Planned => change(&mut job.tasks),
                Step::Waiting => match job.running.front() {
                    Some(submission) => wait_for(&baker.0.device, submission)?,
                    None => std::thread::sleep(PAUSE),
                },
                Step::Done => return Ok((job.result().read(baker, [1; 16])?, job.repeats)),
            }
        }
    }

    /// Simulate an early stop by skipping the last third of each range, rounded up.
    fn cut(tasks: &mut VecDeque<Task>) {
        for task in tasks {
            if let Task::Trace(_, range) = task {
                range.end -= range.len().div_ceil(3) as u32;
            }
        }
    }

    #[test]
    #[ignore = "uses a native wgpu adapter"]
    fn cells_that_the_gpu_left_out_are_traced_again() {
        let baker = open();
        for fit in [Fit::Scalar, Fit::Directional] {
            for solid in [false, true] {
                let settings = Settings {
                    fit,
                    solid,
                    ..Default::default()
                };
                let (whole, repeats) = bake(&baker, settings, |_| {}).unwrap();
                assert_eq!(repeats, 0);
                assert!(whole.levels()[0].occupied() > 500);

                // Leave the same cells untraced twice so the third pass must fill them in.
                let mut cuts = 2;
                let (repaired, repeats) = bake(&baker, settings, |tasks| {
                    if cuts > 0 {
                        cut(tasks);
                        cuts -= 1;
                    }
                })
                .unwrap();
                assert_eq!(repeats, 2);
                assert_eq!(whole.levels(), repaired.levels());
            }
        }
    }

    #[test]
    #[ignore = "uses a native wgpu adapter"]
    fn bakes_that_never_finish_tracing_are_errors() {
        let error = bake(&open(), Settings::default(), |tasks| {
            tasks.retain(|task| !matches!(task, Task::Trace(1, _)));
        });
        let error = error.err().unwrap().to_string();
        assert!(error.contains("traced"), "{error}");
    }
}

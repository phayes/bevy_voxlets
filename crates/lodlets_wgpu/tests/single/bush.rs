//! Voxel-only fixture, including views with shadow maps and streaming.
use super::*;
use crate::draw::{Bindings, FrameView, PreviousUniform, Renderer, Targets, ViewId, ViewUniform};
use crate::voxels::{
    bake::{GpuBaker, Material, Source, Vertex},
    draw::{VoxelSource, Voxels},
};
use anyhow::Context;
use glam::Vec3;
/// Widths of the voxels to bake, compared with a bush that is 2 units wide.
pub const EDGES: [f32; 5] = [0.01, 0.02, 0.04, 0.08, 0.16];
pub struct App {
    device: w::Device,
    queue: w::Queue,
    pub screen: Screen,
    /// Everything that objects can show. There is only the bush here.
    pub models: Vec<Arc<ModelVoxels>>,
    pub pipelines: Pipelines,
    pub renderer: Renderer,
    meshes: Arc<Meshes>,
    objects: Scene,
    /// Number of passes used to draw the bushes in the last frame. The renderer may use several
    /// passes when many bushes overlap.
    pub passes: usize,
    /// The camera in this frame and in the last one, as shaders read them.
    view: w::Buffer,
    previous: w::Buffer,
    last: Option<Camera>,
}

impl App {
    pub fn look(&self) -> Look {
        look(self.meshes.clone(), self.models[0].clone(), Use::Voxlets)
    }
    pub fn new(device: &w::Device, queue: &w::Queue, size: UVec2) -> Result<Self> {
        let pipelines = pipelines(device, program()?)?;
        let meshes = Meshes::new(
            (device, queue),
            &pipelines.meshlets,
            &[],
            vec![crate::meshlets::meshes::PartSource {
                placements: vec![],
                fade_out: 0.,
                taker: None,
            }],
        )?;
        // Turn the triangles into voxels. An app would do this ahead of time and save them.
        let (vertices, faces) = bush();
        let leaves = Material::opaque(Vec3::new(0.16, 0.42, 0.08));
        let source = Source::single(vertices, faces, leaves).prepare()?;
        let baker = GpuBaker::new(device, queue)?;
        let scene = baker.upload(&source)?;
        let voxels = baker.start(&scene, &EDGES, Default::default())?.finish()?;
        let part = VoxelSource {
            voxels: Some(Voxels::Loaded(&voxels)),
            switch: 1.,
            grouped: false,
            merges: 0,
            gradual: false,
            solid: false,
        };
        let voxels = ModelVoxels::new(device, &pipelines.voxels, [part])?;

        let uniform = |size| {
            device.create_buffer(&w::BufferDescriptor {
                label: None,
                size,
                usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            screen: Screen::new(device, size),
            models: vec![voxels.into()],
            pipelines,
            renderer: Renderer::default(),
            meshes: meshes.into(),
            objects: Scene::default(),
            passes: 0,
            view: uniform(size_of::<ViewUniform>() as u64),
            previous: uniform(size_of::<PreviousUniform>() as u64),
            last: None,
            device: device.clone(),
            queue: queue.clone(),
        })
    }

    /// Draws one bush at each place. Returns how many it drew, because it leaves out those
    /// that the camera can't see.
    pub fn draw(&mut self, camera: Camera, places: &[Mat4], settings: &Settings) -> Result<u64> {
        let commands = self.record(camera, places, settings)?;
        self.queue.submit([commands]);

        // This example waits for the current count. For smoother rendering, use earlier reports.
        self.device.poll(w::PollType::wait_indefinitely())?;
        let totals = self.renderer.collect(|_| true).pop().context("no report")?;
        assert_eq!(totals.meshlets.drawn, [0, 0]);
        Ok(totals.voxels[0])
    }

    /// Records one bush per placement. Submit the commands before recording the next frame.
    pub fn record(
        &mut self,
        camera: Camera,
        places: &[Mat4],
        settings: &Settings,
    ) -> Result<w::CommandBuffer> {
        let (device, queue) = (&self.device, &self.queue);
        let last = self.last.replace(camera).unwrap_or(camera);
        let (view, previous) = (ViewUniform::new(&camera), PreviousUniform::new(&last));
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
        queue.write_buffer(&self.previous, 0, bytemuck::bytes_of(&previous));

        for id in places.len()..self.objects.len() {
            self.objects.remove(ObjectId(id as u64));
        }
        for object in copies(places) {
            self.objects.insert(object);
        }
        self.objects.advance();
        let look = self.look();
        let depth = self.screen.depth_copy.create_view(&Default::default());
        let mut frame = self.renderer.prepare(
            (device, queue),
            &self.pipelines,
            &[FrameView::new(ViewId([0; 3]), camera)],
            &settings.frame(),
            (vec![Some(look)], &self.objects),
            Targets {
                view: &self.view,
                previous: &self.previous,
                depth: &depth,
            },
        )?;
        assert_eq!(frame.counts().rounds, 0);
        self.passes = frame.counts().passes;

        // An app would draw its other objects after clearing the screen. Rays stop at the
        // copied depth, so they don't search for voxels behind those objects.
        let mut encoder = device.create_command_encoder(&Default::default());
        self.screen.clear(&mut encoder);
        self.screen.copy_depth(&mut encoder);
        let bindings = Bindings {
            offsets: [0, 0],
            lights: &[],
            materials: None,
        };
        let own = (device, &self.pipelines);
        self.renderer.record(
            own,
            &mut encoder,
            &mut frame,
            (bindings, true),
            &self.screen,
        );
        Ok(encoder.finish())
    }
}

pub fn bush() -> (Vec<Vertex>, Vec<[u32; 3]>) {
    // A simple random number generator, so that the bush is the same every time.
    let mut state = 1u32;
    let mut random = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.
    };
    let mut direction = move || loop {
        let v = Vec3::new(random(), random(), random());
        if (0.01..1.).contains(&v.length()) {
            return v;
        }
    };

    let (mut vertices, mut faces) = (vec![], vec![]);
    for _ in 0..3000 {
        // Keep most leaves near the outside, and lay them flat against it.
        let place = direction();
        let place = place.normalize() * place.length().sqrt();
        let normal = (place.normalize() + 0.5 * direction()).normalize();
        let across = 0.05 * normal.any_orthonormal_vector();
        let along = 1.6 * normal.cross(across);
        let first = vertices.len() as u32;
        for corner in [-along, across, along, -across] {
            vertices.push(Vertex {
                normal,
                ..Vertex::at(0.93 * place + corner)
            });
        }
        faces.extend([[0, 1, 2], [0, 2, 3]].map(|face| face.map(|i| first + i)));
    }
    (vertices, faces)
}

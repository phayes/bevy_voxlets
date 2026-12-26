//! A small renderer that draws many copies of one model as voxels.
use anyhow::{Context, Result};
use glam::{Mat4, UVec2, Vec3};
use std::sync::Arc;
use voxlets::{
    bake::{GpuBaker, Material, Source, Vertex},
    draw::{ModelVoxels, Pipelines, Program, VoxelSource, Voxels},
    renderer::{
        Bindings, Camera, Canvas, Formats, FrameView, Object, ObjectId, PreviousUniform, Renderer,
        Settings, Targets, ViewId, ViewUniform,
    },
    streamer::Wants,
};
use wesl::{Compiler, resolver::StandardResolver};
use wgpu as w;

pub const COLOR: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;
pub const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;
/// Widths of the voxels to bake, compared with a bush that is 2 units wide.
pub const EDGES: [f32; 5] = [0.01, 0.02, 0.04, 0.08, 0.16];
const SHADERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/voxlets_only");

/// What the renderer draws to.
pub struct Screen {
    pub size: UVec2,
    pub color: w::Texture,
    pub depth: w::Texture,
    /// Shaders read this copy, because they can't read the depth that they draw to.
    depth_copy: w::Texture,
}

pub struct App {
    device: w::Device,
    queue: w::Queue,
    pub screen: Screen,
    /// Everything that objects can show. There is only the bush here.
    pub models: Vec<Arc<ModelVoxels>>,
    pub pipelines: Pipelines,
    pub renderer: Renderer,
    /// The voxels that the camera wants. An app that loads its models from files would pass
    /// this to a `Streamer`. Here, everything is on the GPU already.
    pub wants: Wants,
    /// Number of passes used to draw the bushes in the last frame. The renderer may use several
    /// passes when many bushes overlap.
    pub passes: usize,
    /// The camera in this frame and in the last one, as shaders read them.
    view: w::Buffer,
    previous: w::Buffer,
    last: Option<Camera>,
}

impl App {
    pub fn new(device: &w::Device, queue: &w::Queue, size: UVec2) -> Result<Self> {
        // Compile the shader together with the modules that it imports.
        let mut resolver = StandardResolver::new(SHADERS);
        for package in voxlets::shader_packages() {
            resolver.add_package(package);
        }
        let compiler = Compiler::new(Default::default()).with_resolver(resolver);
        let source = compiler.compile_module(&"package::draw".parse()?)?;
        let program = Program {
            source: source.to_string().into(),
            vertex: "vertex",
            camera: ["clipped", "camera"],
            shadow: "shadow",
            resources: None,
        };
        let formats = Formats {
            colors: vec![COLOR],
            depth: DEPTH,
            words: [0; 2],
        };
        let pipelines = Pipelines::new(device, &formats, program);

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
        let voxels = ModelVoxels::new(device, &pipelines, [part])?;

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
            wants: Wants::default(),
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
        let reports = self.renderer.collect(&mut self.wants);
        let [bushes, _] = *reports.last().context("no report")?;
        Ok(bushes)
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

        // Nothing moves here, so every object was in the same place in the last frame.
        let objects = places.iter().zip(0..).map(|(&world, id)| Object {
            id: ObjectId(id),
            model: 0,
            world,
            previous: world,
            seed: id as u32,
            shadows: false,
            custom: [0; 2],
        });
        let depth = self.screen.depth_copy.create_view(&Default::default());
        let mut frame = self.renderer.prepare(
            (device, queue),
            &self.pipelines,
            &[FrameView::new(ViewId([0; 3]), camera)],
            settings,
            (&self.models, &objects.collect::<Vec<_>>()),
            Targets {
                view: &self.view,
                previous: &self.previous,
                depth: &depth,
            },
        )?;
        self.passes = frame.passes(true);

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

impl Screen {
    fn new(device: &w::Device, size: UVec2) -> Self {
        let texture = |format, usage| {
            device.create_texture(&w::TextureDescriptor {
                label: None,
                size: extent(size),
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let drawn = w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC;
        let read = w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST;
        Self {
            size,
            color: texture(COLOR, drawn),
            depth: texture(DEPTH, drawn),
            depth_copy: texture(DEPTH, read),
        }
    }

    pub fn clear(&self, encoder: &mut w::CommandEncoder) {
        let sky = w::Color {
            r: 0.3,
            g: 0.5,
            b: 0.8,
            a: 1.,
        };
        // Depth is reversed, so 0 is the farthest.
        drop(self.pass(encoder, w::LoadOp::Clear(sky), w::LoadOp::Clear(0.)));
    }

    pub fn pass<'e>(
        &self,
        encoder: &'e mut w::CommandEncoder,
        color: w::LoadOp<w::Color>,
        depth: w::LoadOp<f32>,
    ) -> w::RenderPass<'e> {
        encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &self.color.create_view(&Default::default()),
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: color,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &self.depth.create_view(&Default::default()),
                depth_ops: Some(w::Operations {
                    load: depth,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }
}

impl Canvas for Screen {
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, _view: usize) -> w::RenderPass<'e> {
        // There is only the camera. A new pass covers the whole screen, as the camera does.
        self.pass(encoder, w::LoadOp::Load, w::LoadOp::Load)
    }

    fn copy_depth(&self, encoder: &mut w::CommandEncoder) {
        encoder.copy_texture_to_texture(
            self.depth.as_image_copy(),
            self.depth_copy.as_image_copy(),
            extent(self.size),
        );
    }
}

pub fn extent(size: UVec2) -> w::Extent3d {
    w::Extent3d {
        width: size.x,
        height: size.y,
        depth_or_array_layers: 1,
    }
}

/// Fills a ball that is 2 units wide with loose leaves.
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

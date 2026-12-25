//! A small renderer that draws many copies of one mesh as meshlets.
use anyhow::{Context, Result};
use glam::{Mat4, UVec2, Vec3, Vec4};
use meshlets::{
    MeshletTables, Vertex,
    draw::{Kind, Pipelines, Program, Totals},
    meshes::{MeshSource, Meshes, PartSource, PlacementSource, Surface},
    pecania::workgroup::gpu::{MeshletInput, Runtime},
    renderer::{
        Bindings, Camera, Canvas, Formats, FrameView, Look, Object, PreviousUniform, Renderer,
        Settings, Targets, ViewId, ViewUniform,
    },
};
use std::sync::Arc;
use wesl::{Compiler, resolver::StandardResolver};
use wgpu::{self as w, util::DeviceExt};

pub const COLOR: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;
pub const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;
const SHADERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/meshlets_only");

/// The mesh in GPU buffers.
pub struct Mesh {
    pub vertices: w::Buffer,
    pub indices: w::Buffer,
    pub triangles: u32,
}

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
    pub mesh: Mesh,
    pub screen: Screen,
    meshes: Arc<Meshes>,
    pipelines: Pipelines,
    renderer: Renderer,
    /// The camera in this frame and in the last one, as shaders read them.
    view: w::Buffer,
    previous: w::Buffer,
    last: Option<Camera>,
}

/// Compiles the example's own shader.
pub fn program() -> Result<Program> {
    compile(SHADERS, "package::draw")
}

/// Compiles a shader in this folder together with the modules that it imports. It needs the
/// same entry points as `draw.wesl`.
pub fn compile(folder: &str, module: &str) -> Result<Program> {
    let mut resolver = StandardResolver::new(folder);
    for package in meshlets::shader_packages() {
        resolver.add_package(package);
    }
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    let source = compiler.compile_module(&module.parse()?)?;
    Ok(Program {
        source: source.to_string().into(),
        camera: ["vertex", "solid", "tested"],
        shadow: None,
        always_fades: false,
        resources: None,
    })
}

/// One copy of the mesh for each place. They stay where they are from frame to frame.
pub fn copies(places: &[Mat4]) -> Vec<Object> {
    let copy = |(&world, seed)| Object {
        look: 0,
        world,
        previous: world,
        seed,
        shadows: false,
        reach: 0.,
        custom: [0; 2],
    };
    places.iter().zip(0..).map(copy).collect()
}

impl App {
    /// Prepares the mesh and draws it with this shader from [`program`] or [`compile`].
    pub fn new(gpu: (&w::Device, &w::Queue), program: Program, size: UVec2) -> Result<Self> {
        Self::with_mesh(gpu, program, size, knot())
    }

    /// The same for a mesh of your own. Pass its vertices and triangles.
    pub fn with_mesh(
        (device, queue): (&w::Device, &w::Queue),
        program: Program,
        size: UVec2,
        (vertices, faces): (Vec<Vertex>, Vec<[u32; 3]>),
    ) -> Result<Self> {
        let formats = Formats {
            colors: vec![COLOR],
            depth: DEPTH,
            words: [0; 2],
        };
        let pipelines = Pipelines::new(device, formats, program);
        // Compile everything now. Otherwise the first frame that needs a pipeline waits for it.
        for kind in Kind::all() {
            pipelines.warm(device, &pipelines.matte, kind);
        }

        // Divide the mesh into meshlets, with simpler ones for greater distances. An app would
        // do this ahead of time.
        let positions: Vec<_> = vertices.iter().map(|v| v.position.extend(0.)).collect();
        let buffer = |contents, usage| {
            device.create_buffer_init(&w::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: usage | w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC,
            })
        };
        let positions = buffer(bytemuck::cast_slice(&positions), w::BufferUsages::empty());
        let mesh = Mesh {
            vertices: buffer(bytemuck::cast_slice(&vertices), w::BufferUsages::VERTEX),
            indices: buffer(bytemuck::cast_slice(&faces), w::BufferUsages::INDEX),
            triangles: faces.len() as u32,
        };
        let input = MeshletInput {
            positions: &positions,
            indices: &mesh.indices,
        };
        let lod = Runtime::new(device).build_meshlet_lod(
            queue,
            input.into(),
            mesh.triangles,
            Default::default(),
        )?;

        // Describe how the mesh looks, and place it once in the object.
        let tables = MeshletTables::new(&lod.hierarchy, 0.)?.upload(device, queue)?;
        let surface = Surface {
            color: Vec4::new(0.8, 0.35, 0.12, 1.),
            cutoff: None,
            normal_scale: 1.,
            roughness: 0.8,
            metallic: 0.,
            reflectance: 0.5,
            glow: Vec3::ZERO,
            double_sided: false,
            color_map: None,
            normal_map: None,
            sampler: device.create_sampler(&Default::default()),
        };
        let source = MeshSource::new(&lod, &tables, &mesh.vertices, surface)?;
        let part = PartSource {
            placements: vec![PlacementSource {
                mesh: 0,
                transform: Mat4::IDENTITY,
                color: None,
            }],
            fade_out: 1.,
            joins: false,
        };
        let meshes = Meshes::new((device, queue), &pipelines, &[source], vec![part])?;

        let uniform = |size| {
            device.create_buffer(&w::BufferDescriptor {
                label: None,
                size,
                usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            mesh,
            screen: Screen::new(device, size),
            meshes: meshes.into(),
            pipelines,
            renderer: Renderer::default(),
            view: uniform(size_of::<ViewUniform>() as u64),
            previous: uniform(size_of::<PreviousUniform>() as u64),
            last: None,
            device: device.clone(),
            queue: queue.clone(),
        })
    }

    /// Draws objects such as those from [`copies`]. Returns how much the frame drew.
    pub fn draw(
        &mut self,
        camera: Camera,
        objects: &[Object],
        settings: &Settings,
    ) -> Result<Totals> {
        let (device, queue) = (&self.device, &self.queue);
        let last = self.last.replace(camera).unwrap_or(camera);
        let (view, previous) = (ViewUniform::new(&camera), PreviousUniform::new(&last));
        queue.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
        queue.write_buffer(&self.previous, 0, bytemuck::bytes_of(&previous));

        let look = Look {
            meshes: self.meshes.clone(),
            materials: vec![],
        };
        let depth = self.screen.depth_copy.create_view(&Default::default());
        let frame = self.renderer.prepare(
            (device, queue),
            &self.pipelines,
            &[FrameView::new(ViewId([0; 3]), camera)],
            settings,
            (vec![look], objects),
            Targets {
                view: &self.view,
                previous: &self.previous,
                depth: &depth,
            },
        )?;

        // An app would draw its other objects after clearing the screen.
        let mut encoder = device.create_command_encoder(&Default::default());
        self.screen.clear(&mut encoder);
        let bindings = Bindings {
            offsets: [0, 0],
            lights: &[],
            materials: None,
        };
        let own = (device, &self.pipelines);
        self.renderer
            .record(own, &mut encoder, &frame, bindings, &self.screen);
        queue.submit([encoder.finish()]);

        // Waiting for every frame is slow. An app would use what earlier frames report.
        device.poll(w::PollType::wait_indefinitely())?;
        self.renderer.collect().pop().context("no report")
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

/// Makes a tube that is tied into a knot, about 2 units wide.
pub fn knot() -> (Vec<Vertex>, Vec<[u32; 3]>) {
    const AROUND: u32 = 48;
    const ALONG: u32 = 768;
    let turn = |k: u32, count: u32| std::f32::consts::TAU * k as f32 / count as f32;
    let path = |t: f32| {
        let (sin, cos) = (3. * t).sin_cos();
        let radius = 0.6 + 0.25 * cos;
        Vec3::new(radius * (2. * t).cos(), 0.3 * sin, radius * (2. * t).sin())
    };

    let mut vertices = vec![];
    for i in 0..ALONG {
        let t = turn(i, ALONG);
        let ahead = (path(t + 1e-3) - path(t - 1e-3)).normalize();
        let side = ahead.cross(Vec3::Y).normalize();
        let up = side.cross(ahead);
        for k in 0..AROUND {
            let (sin, cos) = turn(k, AROUND).sin_cos();
            let normal = cos * side + sin * up;
            vertices.push(Vertex {
                normal,
                ..Vertex::at(path(t) + 0.13 * normal)
            });
        }
    }

    let at = |i: u32, k: u32| i % ALONG * AROUND + k % AROUND;
    let squares = (0..ALONG).flat_map(|i| (0..AROUND).map(move |k| (i, k)));
    let faces = squares.flat_map(|(i, k)| {
        let [a, b, c, d] = [at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)];
        // The corners go anticlockwise when seen from outside.
        [[a, c, b], [a, d, c]]
    });
    (vertices, faces.collect())
}

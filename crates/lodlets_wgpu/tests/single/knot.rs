//! Triangle-only fixture with an unclustered reference mesh.
use super::*;
use crate::draw::{Bindings, FrameView, PreviousUniform, Renderer, Targets, ViewId, ViewUniform};
use crate::meshlets::{
    GpuTables, MeshletTables, Vertex,
    draw::{Kind, Totals},
    meshes::{MeshSource, PartSource, PlacementSource, Surface},
    pecania::workgroup::gpu::{MeshletInput, Runtime},
};
use crate::voxels::draw::VoxelSource;
use anyhow::Context;
use glam::{Vec3, Vec4};
use wgpu::util::DeviceExt;
/// The mesh in GPU buffers.
pub struct Mesh {
    pub vertices: w::Buffer,
    pub indices: w::Buffer,
    pub triangles: u32,
}

pub struct App {
    device: w::Device,
    queue: w::Queue,
    pub mesh: Mesh,
    pub screen: Screen,
    model: Arc<DrawModel>,
    pipelines: Pipelines,
    renderer: Renderer,
    /// The camera in this frame and in the last one, as shaders read them.
    view: w::Buffer,
    previous: w::Buffer,
    last: Option<Camera>,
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
        let pipelines = pipelines(device, program)?;
        for kind in Kind::all() {
            pipelines
                .meshlets
                .warm(device, &pipelines.meshlets.matte, kind);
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
        let tables = MeshletTables::new(&lod.hierarchy, 0.)?;
        let tables = GpuTables::upload(&tables, device, queue)?;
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
            taker: None,
        };
        let meshes = Meshes::new((device, queue), &pipelines.meshlets, &[source], vec![part])?;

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
            model: look(
                meshes.into(),
                ModelVoxels::new(
                    device,
                    &pipelines.voxels,
                    [VoxelSource {
                        voxels: None,
                        switch: 1.,
                        grouped: false,
                        merges: 0,
                        gradual: false,
                        solid: false,
                    }],
                )?
                .into(),
                Use::Meshlets,
            )
            .model,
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
            model: self.model.clone(),
            version: 0,
            materials: vec![],
        };
        let depth = self.screen.depth_copy.create_view(&Default::default());
        let mut frame = self.renderer.prepare(
            (device, queue),
            &self.pipelines,
            &[FrameView::new(ViewId([0; 3]), camera)],
            &settings.frame(),
            (vec![Some(look)], &scene(objects)),
            Targets {
                view: &self.view,
                previous: &self.previous,
                depth: &depth,
            },
        )?;

        // An app would draw its other objects after clearing the screen.
        assert_eq!(frame.counts().passes, 0);
        let mut encoder = device.create_command_encoder(&Default::default());
        self.screen.clear(&mut encoder);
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
        queue.submit([encoder.finish()]);

        // Waiting for every frame is slow. An app would use what earlier frames report.
        device.poll(w::PollType::wait_indefinitely())?;
        let totals = self.renderer.collect(|_| true).pop().context("no report")?;
        assert_eq!(totals.voxels, [0, 0]);
        Ok(totals.meshlets)
    }
}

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

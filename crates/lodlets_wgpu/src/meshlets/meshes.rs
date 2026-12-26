//! Prepare mesh placements, bounds and GPU bindings for drawing a set of meshes.
use crate::buffer::binding_limit;
use crate::meshlets::{
    GpuTables, MeshletLimits,
    draw::{ENTRIES, Kind, Pipelines, Shader},
    plan::{Section, chunks},
    tables::{self, Own, Tables},
};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use pecania::workgroup::gpu::MeshletLod;
use std::sync::Arc;
use wgpu::{self as w, util::DeviceExt};

/// Keep meshlets that face away from the view.
pub const TWO_SIDED: u32 = 1;
const COLOR_MAP: u32 = 2;
const NORMAL_MAP: u32 = 4;
/// Defer potentially hidden meshlets until the second visibility check.
pub const SKIP_HIDDEN: u32 = 8;
/// The depth buffer already includes draws from this frame.
pub const NEW_DEPTH: u32 = 16;
/// Draw in debug colours.
pub const PAINTED: u32 = 32;
/// Fill the table of placements that a [`PipelineMaterial`](crate::meshlets::draw::PipelineMaterial)
/// reads.
pub const MATERIAL: u32 = 64;
/// Never draw these meshlets with an index buffer.
pub const UNINDEXED: u32 = 128;

/// Must match `Batch` in `drawing.wesl`. Keep the padding for 256-byte uniform alignment.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub struct Batch {
    pub color: Vec4,
    pub sphere: Vec4,
    pub low: Vec3,
    pub first_placed: u32,
    pub high: Vec3,
    pub most_placed: u32,
    pub tests: u32,
    pub first_visible: u32,
    pub most_visible: u32,
    pub mesh_groups: u32,
    pub mesh_meshlets: u32,
    pub width: f32,
    pub cutoff: f32,
    pub normal_scale: f32,
    pub flags: u32,
    pub corners: u32,
    pub words: [u32; 2],
    pub sharpness: f32,
    pub phase: u32,
    /// `slot` and `mesh_flags` of a [`PipelineMaterial`](crate::meshlets::draw::PipelineMaterial).
    pub material: u32,
    pub mesh_flags: u32,
    pub clip_from_view: Mat4,
    pub image: Vec2,
    pub near: f32,
    pub shadow: u32,
    pub glow: Vec3,
    pub roughness: f32,
    pub metallic: f32,
    pub reflectance: f32,
    pub mesh_triangles: u32,
    pub first_left_out: u32,
    /// Offset of the first vertex colour in `f32` values, or zero if the mesh has none.
    pub first_vertex_color: u32,
    /// Offset of the placement tints in units of one transform matrix. Zero if this mesh
    /// has no tinted placements.
    pub first_placement_color: u32,
    pub pad: [u32; 2],
}
const _: () = assert!(size_of::<Batch>() == 256);

/// What the shaders read for one mesh.
pub struct MeshBuffers<'a> {
    pub groups: &'a w::Buffer,
    pub order: &'a w::Buffer,
    pub meshlets: &'a w::Buffer,
    pub bounds: &'a w::Buffer,
    /// Vertex indices grouped by meshlet.
    pub lists: &'a w::Buffer,
    pub triangles: &'a w::Buffer,
    /// Tightly packed [`Vertex`](crate::meshlets::Vertex) values followed by optional colours
    /// in vertex order. See [`MeshSource::first_color`].
    pub vertices: &'a w::Buffer,
}

/// What a mesh is made of. Shaders read this with `surface` from `lodlets::draw::meshlets`.
pub struct Surface<'a> {
    /// Multiplies the colour map, if there is one.
    pub color: Vec4,
    /// Leave out pixels with a lower alpha. `None` draws every pixel.
    pub cutoff: Option<f32>,
    pub normal_scale: f32,
    /// From 0 for a mirror to 1 for a completely matte surface.
    pub roughness: f32,
    /// From 0 for materials such as wood and stone to 1 for bare metal.
    pub metallic: f32,
    /// How much a surface that isn't metal reflects when seen head-on. 0.5 reflects 4%.
    pub reflectance: f32,
    /// Linear colour of the light that the surface gives off.
    pub glow: Vec3,
    pub double_sided: bool,
    pub color_map: Option<&'a w::TextureView>,
    pub normal_map: Option<&'a w::TextureView>,
    /// Used for both maps.
    pub sampler: w::Sampler,
}

/// One mesh to prepare for drawing.
pub struct MeshSource<'a> {
    pub buffers: MeshBuffers<'a>,
    pub limits: Arc<MeshletLimits>,
    /// Opposite corners of a box around the triangles at every level of detail.
    pub bounds: (Vec3, Vec3),
    /// Numbers of meshlets and of groups.
    pub counts: [usize; 2],
    /// Largest number of triangles in one meshlet.
    pub triangles: u32,
    pub surface: Surface<'a>,
    /// Offset of the first colour in [`MeshBuffers::vertices`], counted in `f32` values.
    /// Use `None` for an uncoloured mesh. Otherwise, append three consecutive `f32` values
    /// per vertex after the last vertex, in linear RGB order. Each channel multiplies the
    /// surface colour and can exceed 1 to brighten it.
    pub first_color: Option<u32>,
}

pub(crate) fn meshlet_bounds(lod: &MeshletLod) -> (Vec3, Vec3) {
    let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    lod.hierarchy.bounds.iter().fold(start, |(low, high), own| {
        (
            low.min(own.low.into()),
            high.max(Vec3::from_slice(&own.high)),
        )
    })
}

impl<'a> MeshSource<'a> {
    /// Describes a mesh that Pecania has divided into meshlets. Make the tables from
    /// `lod.hierarchy` with [`MeshletTables`](crate::meshlets::MeshletTables). `vertices` holds one
    /// [`Vertex`](crate::meshlets::Vertex) for each position that Pecania got, then one for each row of
    /// `lod.grown`. If colours follow the vertices, set [`Self::first_color`] after construction.
    ///
    /// Returns an error if there are no meshlets.
    pub fn new(
        lod: &'a MeshletLod,
        tables: &'a GpuTables,
        vertices: &'a w::Buffer,
        surface: Surface<'a>,
    ) -> Result<Self> {
        let hierarchy = &lod.hierarchy;
        let bounds = meshlet_bounds(lod);
        let triangles = hierarchy.meshlets.iter().map(|m| m.triangle_count).max();
        Ok(Self {
            buffers: MeshBuffers {
                groups: &tables.groups,
                order: &tables.order,
                meshlets: &lod.meshlets,
                bounds: &lod.bounds,
                lists: &lod.vertices,
                triangles: &lod.triangles,
                vertices,
            },
            limits: tables.limits.clone(),
            bounds,
            counts: [hierarchy.meshlets.len(), hierarchy.groups.len()],
            triangles: triangles.context("a mesh has no meshlets")?,
            surface,
            first_color: None,
        })
    }
}

/// One copy of a mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacementSource {
    /// Zero-based index of the mesh to draw.
    pub mesh: usize,
    /// Transforms positions from mesh coordinates to object coordinates.
    pub transform: Mat4,
    /// Optional linear RGB tint for this copy. It multiplies the surface and vertex colours.
    /// Use 1 to leave a channel unchanged or a value above 1 to brighten it.
    pub color: Option<Vec3>,
}

/// Placements that belong together, such as all the leaves of a tree.
pub struct PartSource {
    pub placements: Vec<PlacementSource>,
    /// Placement width in pixels at the midpoint of the fade, or zero to never fade.
    pub fade_out: f32,
    /// Index of the part whose voxel share tells these triangles which samples to skip. Usually
    /// this is the same part. Use `None` if triangles never switch to voxels. Otherwise set
    /// `fade_out` to zero.
    pub taker: Option<usize>,
}

/// One mesh and its bindings.
pub struct DrawMesh {
    /// Starting values shared by all batches of this mesh.
    pub(crate) batch: Batch,
    pub kind: Kind,
    /// Draws the mesh when no material does.
    pub(crate) shader: Arc<Shader>,
    /// True when the mesh may hand off to voxels and its shader must support fading.
    pub joins: bool,
    /// Index in [`Meshes::tables`].
    pub(crate) tables: usize,
    pub(crate) draw: w::BindGroup,
    /// Bind group 1 of a [`PipelineMaterial`](crate::meshlets::draw::PipelineMaterial).
    pub(crate) shape: w::BindGroup,
}

/// Placed meshes that are ready to draw.
pub struct Meshes {
    pub sections: Vec<Section>,
    pub list: Vec<DrawMesh>,
    /// Bindings for each stage of [`Pipelines::pick`]. Meshes that share them are selected
    /// together.
    pub(crate) tables: Vec<[w::BindGroup; 5]>,
    /// Per-mesh bounds on the number of groups and meshlets a view may select.
    pub limits: Vec<Arc<MeshletLimits>>,
    /// Centre of the sphere enclosing all placements in object coordinates.
    pub center: Vec3,
    pub radius: f32,
}

impl Meshes {
    /// Binds buffers that hold many meshes, to draw with a shader of your own that tests every
    /// pixel. The shader sees `extra` at binding 0 instead of the placements. Pass the largest
    /// number of triangles in a meshlet.
    ///
    /// The result has no sections, limits or bounds. Every object that draws one of the meshes
    /// must supply its own when planning the frame.
    pub fn shared(
        device: &w::Device,
        (pipelines, shader): (&Pipelines, &Arc<Shader>),
        buffers: &MeshBuffers,
        (placements, extra): (&w::Buffer, &w::Buffer),
        triangles: u32,
    ) -> Self {
        // The planner checks each mesh separately. Avoid clipping the shared batch.
        const EVERYWHERE: f32 = 1e15;
        let batch = Batch {
            color: Vec4::ONE,
            sphere: Vec3::ZERO.extend(EVERYWHERE),
            low: Vec3::splat(-EVERYWHERE),
            high: Vec3::splat(EVERYWHERE),
            // New meshes can arrive at any time, and nothing checks them for missing normals.
            flags: UNINDEXED,
            corners: 3 * triangles,
            words: pipelines.formats.words,
            ..Zeroable::zeroed()
        };
        let textures = [&pipelines.blank; 2];
        let sampler = device.create_sampler(&Default::default());
        let textures = (textures, &sampler);
        let own = [buffers.meshlets, buffers.triangles].map(w::Buffer::as_entire_binding);
        let bound = DrawMesh::bind(device, pipelines, (buffers, own), extra, textures);
        let mesh = DrawMesh {
            batch,
            kind: Kind::TESTED,
            shader: shader.clone(),
            joins: true,
            tables: 0,
            draw: bound.0,
            shape: bound.1,
        };
        let tables = [
            buffers.groups,
            buffers.order,
            buffers.meshlets,
            buffers.bounds,
            buffers.triangles,
        ];
        Self {
            sections: vec![],
            limits: vec![],
            list: vec![mesh],
            tables: vec![tables::bind(device, pipelines, tables, placements)],
            center: Vec3::ZERO,
            radius: 0.,
        }
    }

    /// Copies every buffer of every mesh except `lists` and `vertices`, so you can drop the
    /// others. They need `COPY_SRC` usage.
    ///
    /// Submit anything that writes to a mesh's buffers before you call this, including `lists` and
    /// `vertices`. Don't add or remove normals afterwards, or surfaces can get the wrong shading.
    ///
    /// Returns an error if placement or meshlet lists exceed device limits. Panics if a
    /// placement refers to a missing mesh.
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        meshes: &[MeshSource],
        parts: Vec<PartSource>,
    ) -> Result<Self> {
        // Group each part's placements by mesh, then sort each group by position.
        let mut rows = vec![];
        let mut colors = vec![];
        let mut colored = vec![false; meshes.len()];
        let mut sections = vec![];
        // Whether each mesh fades at all, and whether something else takes over its pixels.
        let mut fades = vec![[false; 2]; meshes.len()];
        for (p, mut part) in parts.into_iter().enumerate() {
            part.placements.sort_by_key(|own| own.mesh);
            for own in part.placements.chunk_by_mut(|a, b| a.mesh == b.mesh) {
                sort(own);
                let mesh = own[0].mesh;
                let first = u32::try_from(rows.len())?;
                rows.extend(own.iter().map(|own| own.transform));
                colors.extend(own.iter().map(|own| own.color.unwrap_or(Vec3::ONE)));
                colored[mesh] |= own.iter().any(|own| own.color.is_some());
                let sphere = meshes[mesh].limits.sphere;
                let chunks = chunks(&rows[first as usize..], first, sphere);
                fades[mesh][0] |= part.taker.is_some() || part.fade_out > 0.;
                fades[mesh][1] |= part.taker.is_some();
                sections.push(Section {
                    mesh,
                    part: part.taker.unwrap_or(p),
                    fade_out: part.fade_out,
                    chunks,
                });
            }
        }

        // Sharing one buffer for transforms and tints saves a shader binding.
        let count = rows.len();
        if colored.contains(&true) {
            rows.extend(colors.chunks(4).map(|four| {
                let color = |i: usize| four.get(i).map_or(Vec4::ZERO, |color| color.extend(0.));
                Mat4::from_cols(color(0), color(1), color(2), color(3))
            }));
        }
        let first_color = u32::try_from(count)?;
        let bytes: &[u8] = bytemuck::cast_slice(&rows);
        ensure!(
            bytes.len() as u64 <= binding_limit(device),
            "the model has {count} placements, which is more than this device can use"
        );
        let placements = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("LODlets placements"),
            contents: if rows.is_empty() {
                bytemuck::bytes_of(&Mat4::ZERO)
            } else {
                bytes
            },
            usage: w::BufferUsages::STORAGE,
        });

        let sources = meshes.iter().map(|mesh| (&mesh.buffers, mesh.counts));
        let sources: Vec<_> = sources.collect();
        let tables = Tables::new((device, queue), pipelines, &sources, &placements)?;
        let list = meshes.iter().zip(fades).zip(&tables.own).zip(colored);
        let list = list
            .map(|(((mesh, fades), own), colored)| {
                let mut new = DrawMesh::new(device, pipelines, (mesh, own), fades, &placements)?;
                new.batch.first_placement_color = if colored { first_color } else { 0 };
                Ok(new)
            })
            .collect::<Result<_>>()?;
        let all = || sections.iter().flat_map(|s: &Section| &s.chunks);
        let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let (low, high) = all().fold(start, |(low, high), c| {
            (low.min(c.center - c.radius), high.max(c.center + c.radius))
        });
        let center = if rows.is_empty() {
            Vec3::ZERO
        } else {
            0.5 * (low + high)
        };
        let reach = all().map(|c| c.center.distance(center) + c.radius);
        let radius = 1.0001 * reach.fold(0., f32::max);
        Ok(Self {
            sections,
            list,
            tables: tables.sets,
            limits: meshes.iter().map(|m| m.limits.clone()).collect(),
            center,
            radius,
        })
    }
}

impl DrawMesh {
    /// Whether the mesh has vertex colours or any of its placements has a tint.
    pub fn colored(&self) -> bool {
        self.batch.first_vertex_color != 0 || self.batch.first_placement_color != 0
    }

    fn new(
        device: &w::Device,
        pipelines: &Pipelines,
        (mesh, own): (&MeshSource, &Own),
        [fades, joins]: [bool; 2],
        placements: &w::Buffer,
    ) -> Result<Self> {
        // The GPU lists must accommodate at least one complete placement.
        let longest = mesh.counts[0].max(mesh.counts[1]) as u64;
        ensure!(
            longest * ENTRIES[2] <= device.limits().max_storage_buffer_binding_size,
            "a mesh has {longest} meshlets, which is more than this device can use"
        );

        let (surface, limits) = (&mesh.surface, &mesh.limits);
        let set = |on: bool, flag: u32| if on { flag } else { 0 };
        let batch = Batch {
            color: surface.color,
            sphere: limits.sphere,
            low: mesh.bounds.0,
            high: mesh.bounds.1,
            mesh_groups: own.groups,
            mesh_meshlets: own.meshlets,
            mesh_triangles: own.triangles,
            cutoff: surface.cutoff.unwrap_or(0.),
            normal_scale: surface.normal_scale,
            flags: set(surface.double_sided, TWO_SIDED)
                | set(surface.color_map.is_some(), COLOR_MAP)
                | set(surface.normal_map.is_some(), NORMAL_MAP),
            width: limits.width,
            corners: 3 * mesh.triangles,
            words: pipelines.formats.words,
            roughness: surface.roughness,
            glow: surface.glow,
            metallic: surface.metallic,
            reflectance: surface.reflectance,
            first_vertex_color: mesh.first_color.unwrap_or(0),
            ..Zeroable::zeroed()
        };
        let textures = [surface.color_map, surface.normal_map];
        let textures = textures.map(|map| map.unwrap_or(&pipelines.blank));
        let textures = (textures, &surface.sampler);
        let buffers = (&mesh.buffers, own.bindings());
        let (draw, shape) = Self::bind(device, pipelines, buffers, placements, textures);
        Ok(DrawMesh {
            batch,
            kind: Kind::new(surface.cutoff.is_some(), surface.double_sided, fades),
            shader: pipelines.matte.clone(),
            joins,
            tables: own.set,
            draw,
            shape,
        })
    }

    /// Returns [`Self::draw`] and [`Self::shape`]. Pass the mesh's own meshlets and triangles, the
    /// buffer for drawing's binding 0, and the colour map before the normal map.
    fn bind(
        device: &w::Device,
        pipelines: &Pipelines,
        (buffers, [meshlets, triangles]): (&MeshBuffers, [w::BindingResource; 2]),
        first: &w::Buffer,
        ([colors, normals], sampler): ([&w::TextureView; 2], &w::Sampler),
    ) -> (w::BindGroup, w::BindGroup) {
        let entry = |(binding, resource)| w::BindGroupEntry { binding, resource };
        let bind = |layout: &w::BindGroupLayout, entries: &[w::BindGroupEntry]| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("LODlets mesh"),
                layout,
                entries,
            })
        };
        let shape = [
            (1, meshlets),
            (2, buffers.lists.as_entire_binding()),
            (3, triangles),
            (4, buffers.vertices.as_entire_binding()),
        ]
        .map(entry);

        let others = [
            (0, first.as_entire_binding()),
            (5, w::BindingResource::TextureView(colors)),
            (6, w::BindingResource::TextureView(normals)),
            (7, w::BindingResource::Sampler(sampler)),
        ];
        let all: Vec<_> = shape.iter().cloned().chain(others.map(entry)).collect();
        (bind(&pipelines.mesh, &all), bind(&pipelines.shape, &shape))
    }
}

/// Sorts placements by position so chunks tend to contain nearby copies.
fn sort(placements: &mut [PlacementSource]) {
    let point = |own: &PlacementSource| own.transform.w_axis.truncate();
    let points = placements.iter().map(point);
    let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let (low, high) = points.fold(start, |(low, high), p| (low.min(p), high.max(p)));
    let scale = 1023. / (high - low).max_element().max(1e-30);
    placements.sort_by_cached_key(|own| {
        // Interleave ten bits per axis to form a Morton key.
        let cell = ((point(own) - low) * scale).as_uvec3();
        (0..10).fold(0u32, |key, bit| {
            let [x, y, z] = cell.to_array().map(|c| (c >> bit) & 1);
            key | (x | y << 1 | z << 2) << (3 * bit)
        })
    });
}

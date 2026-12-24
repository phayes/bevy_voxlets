//! Prepare mesh placements, bounds and GPU bindings for drawing a model.
use super::{
    draw::{ENTRIES, Kind, Pipelines},
    gpu::{binding_limit, whole},
    plan::{Section, chunks},
    voxels::{ModelVoxels, Reserved},
};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use voxlets_bake::Wrap;
use voxlets_model::{GpuModel, MeshletLimits};
use wgpu::{self as w, util::DeviceExt};

/// Keep meshlets that face away from the view.
pub(super) const TWO_SIDED: u32 = 1;
const COLOR_MAP: u32 = 2;
const NORMAL_MAP: u32 = 4;
/// Defer potentially hidden meshlets until the second visibility check.
pub(super) const SKIP_HIDDEN: u32 = 8;
/// The depth buffer already includes draws from this frame.
pub(super) const NEW_DEPTH: u32 = 16;
/// Use debug colours to distinguish meshlets, voxels and far meshes.
pub(super) const PAINTED: u32 = 32;
/// Fill Bevy's table of drawn objects while selecting meshlets.
pub(super) const MATERIAL: u32 = 64;
/// Bevy G-buffer words for the matte shader of far meshes and debug colours. The first
/// disables glow. The second packs reflectance, metallic strength, occlusion and coat.
pub(super) const SURFACE: [u32; 2] = [0, 0x00ff004d];

/// Must match `Batch` in `drawing.wesl`. Keep the padding for 256-byte uniform alignment.
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Batch {
    pub color: Vec4,
    pub sphere: Vec4,
    pub low: Vec3,
    pub first_item: u32,
    pub high: Vec3,
    pub first_placed: u32,
    pub most_placed: u32,
    pub tests: u32,
    pub first_found: u32,
    pub most_found: u32,
    pub first_visible: u32,
    pub most_visible: u32,
    pub row: u32,
    pub together: u32,
    pub cutoff: f32,
    pub normal_scale: f32,
    pub flags: u32,
    pub corners: u32,
    pub surface: [u32; 2],
    pub sharpness: f32,
    pub phase: u32,
    pub clip_from_view: Mat4,
    pub image: Vec2,
    pub near: f32,
    pub shadow: u32,
    pub width: f32,
    /// Slot of the Bevy material in its bind group, and Bevy's flags for the object.
    pub material: u32,
    pub mesh_flags: u32,
    pub pad: [u32; 9],
}
const _: () = assert!(size_of::<Batch>() == 256);

/// One mesh of a model.
pub(super) struct DrawMesh {
    /// Starting values shared by all batches of this mesh.
    pub batch: Batch,
    pub kind: Kind,
    /// Index of the model's material. Far meshes have none and use zero.
    pub material: usize,
    /// Whether this mesh shares its pixels with voxels. Its shader must then support fading.
    pub joins: bool,
    /// Bindings in selection order for placements, groups, meshlets and hidden meshlets.
    pub pick: [w::BindGroup; 4],
    pub draw: w::BindGroup,
    /// Bindings for drawing with a Bevy material.
    pub shape: w::BindGroup,
}

/// A model that is ready to draw.
pub(super) struct DrawModel {
    /// Unique model ID that survives changes to the frame's model list.
    pub id: u64,
    pub sections: Vec<Section>,
    pub meshes: Vec<DrawMesh>,
    /// Per-mesh bounds on the number of groups and meshlets a view may select.
    pub limits: Vec<Arc<MeshletLimits>>,
    /// Centre of the sphere enclosing all meshlet placements in model coordinates.
    pub center: Vec3,
    pub radius: f32,
    pub voxels: ModelVoxels,
    /// In the order of the model's images. Images that only voxels use are missing.
    pub textures: Vec<Option<w::TextureView>>,
    /// Holds the voxel memory reservation until the model is dropped.
    _memory: Option<Reserved>,
}

/// What the shaders read for one mesh.
pub(super) struct MeshBuffers<'a> {
    pub placements: &'a w::Buffer,
    pub groups: &'a w::Buffer,
    pub order: &'a w::Buffer,
    pub meshlets: &'a w::Buffer,
    pub bounds: &'a w::Buffer,
    /// Vertex indices grouped by meshlet.
    pub lists: &'a w::Buffer,
    pub triangles: &'a w::Buffer,
    pub vertices: &'a w::Buffer,
    /// For far meshes, the ratio of represented surface area to meshlet area.
    pub areas: Option<&'a w::Buffer>,
}

impl DrawModel {
    /// Binds shared far mesh buffers. Pass the maximum triangle count per meshlet.
    /// Each far mesh supplies its own sections and limits when planning the frame.
    pub fn far(
        device: &w::Device,
        pipelines: &Pipelines,
        buffers: MeshBuffers,
        triangles: u32,
    ) -> Self {
        // The planner checks each far mesh separately. Avoid clipping the shared batch.
        const EVERYWHERE: f32 = 1e15;
        let batch = Batch {
            color: Vec4::ONE,
            sphere: Vec3::ZERO.extend(EVERYWHERE),
            low: Vec3::splat(-EVERYWHERE),
            high: Vec3::splat(EVERYWHERE),
            corners: 3 * triangles,
            surface: SURFACE,
            ..Zeroable::zeroed()
        };
        let textures = [&pipelines.blank; 2];
        let sampler = device.create_sampler(&Default::default());
        let textures = (textures, &sampler);
        let mesh = DrawMesh::bind(device, pipelines, buffers, textures, batch, Kind::far());
        Self {
            id: next_id(),
            sections: vec![],
            limits: vec![],
            meshes: vec![mesh],
            center: Vec3::ZERO,
            radius: 0.,
            voxels: ModelVoxels::default(),
            textures: vec![],
            _memory: None,
        }
    }

    /// Pass the model's voxel memory reservation. Returns an error if placement or
    /// meshlet lists exceed device limits, a mesh is empty or a required texture is missing.
    pub fn new(
        device: &w::Device,
        pipelines: &Pipelines,
        model: &GpuModel,
        memory: Reserved,
    ) -> Result<Self> {
        let layout = &model.layout;
        let voxels = ModelVoxels::new(device, &pipelines.voxels, model);

        // Group each part's placements by mesh, then sort each group by position.
        let mut rows = vec![];
        let mut sections = vec![];
        // Whether each mesh fades at all, and whether voxels take over its pixels.
        let mut fades = vec![[false; 2]; layout.meshes.len()];
        for (p, (part, meshes)) in layout.parts.iter().zip(&layout.part_meshes).enumerate() {
            // Disable size-based fading for parts that switch to voxels.
            let fade_out = if voxels.fades(p) {
                0.
            } else {
                part.policy.fade_out
            };
            let mut uses: Vec<_> = meshes.iter().zip(&part.placements).collect();
            uses.sort_unstable();
            for own in uses.chunk_by(|a, b| a.0 == b.0) {
                let mesh = *own[0].0;
                let first = rows.len();
                rows.extend(own.iter().map(|u| layout.scene.placements[*u.1].transform));
                let sphere = model.tables[mesh].limits.sphere;
                sort(&mut rows[first..]);
                let first = u32::try_from(first)?;
                let chunks = chunks(&rows[first as usize..], first, sphere);
                fades[mesh][0] |= voxels.fades(p) || fade_out > 0.;
                fades[mesh][1] |= voxels.fades(p);
                sections.push(Section {
                    mesh,
                    part: p,
                    fade_out,
                    chunks,
                });
            }
        }
        let bytes: &[u8] = bytemuck::cast_slice(&rows);
        ensure!(
            bytes.len() as u64 <= binding_limit(device),
            "the model has {} placements, which is more than this device can use",
            rows.len()
        );
        let placements = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("Voxlets placements"),
            contents: if rows.is_empty() {
                bytemuck::bytes_of(&Mat4::ZERO)
            } else {
                bytes
            },
            usage: w::BufferUsages::STORAGE,
        });

        let meshes = fades.into_iter().enumerate();
        let meshes = meshes
            .map(|(mesh, fades)| {
                DrawMesh::new(device, pipelines, model, (mesh, fades), &placements)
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
            id: next_id(),
            sections,
            meshes,
            limits: model.tables.iter().map(|t| t.limits.clone()).collect(),
            center,
            radius,
            voxels,
            textures: model.textures.clone(),
            _memory: Some(memory),
        })
    }
}

/// Assigns a fresh [`DrawModel::id`] even when models load concurrently.
fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl DrawMesh {
    fn new(
        device: &w::Device,
        pipelines: &Pipelines,
        model: &GpuModel,
        (mesh, [fades, joins]): (usize, [bool; 2]),
        placements: &w::Buffer,
    ) -> Result<Self> {
        let layout = &model.layout;
        let lod = &model.lods[layout.meshes[mesh].lod];
        let surface = &layout.scene.surfaces[layout.lods[layout.meshes[mesh].lod].surface];
        let material = &layout.scene.materials[surface.material];
        let (tables, buffers) = (&model.tables[mesh], &lod.meshlets);
        let hierarchy = &buffers.hierarchy;
        let triangles = hierarchy.meshlets.iter().map(|m| m.triangle_count).max();

        // The GPU lists must accommodate at least one complete placement.
        let longest = hierarchy.meshlets.len().max(hierarchy.groups.len()) as u64;
        ensure!(
            longest * ENTRIES[2] <= device.limits().max_storage_buffer_binding_size,
            "a mesh has {longest} meshlets, which is more than this device can use"
        );

        let set = |on: bool, flag: u32| if on { flag } else { 0 };
        let batch = Batch {
            color: material.color,
            sphere: tables.limits.sphere,
            low: surface.bounds.0,
            high: surface.bounds.1,
            cutoff: material.cutoff.unwrap_or(0.),
            normal_scale: material.normal_scale,
            flags: set(material.double_sided, TWO_SIDED)
                | set(material.color_texture.is_some(), COLOR_MAP)
                | set(material.normal_texture.is_some(), NORMAL_MAP),
            width: tables.limits.width,
            corners: 3 * triangles.context("a mesh has no meshlets")?,
            surface: SURFACE,
            ..Zeroable::zeroed()
        };
        let texture = |id: Option<usize>| match id {
            Some(id) => model.textures[id].as_ref().context("a texture is missing"),
            None => Ok(&pipelines.blank),
        };
        let buffers = MeshBuffers {
            placements,
            groups: &tables.groups,
            order: &tables.order,
            meshlets: &buffers.meshlets,
            bounds: &buffers.bounds,
            lists: &buffers.vertices,
            triangles: &buffers.triangles,
            vertices: &lod.vertices,
            areas: None,
        };
        let textures = [
            texture(material.color_texture)?,
            texture(material.normal_texture)?,
        ];
        let sampler = sampler(device, (material.wrap, material.smooth));
        let textures = (textures, &sampler);
        let kind = Kind::new(material, fades);
        Ok(Self {
            material: surface.material,
            joins,
            ..Self::bind(device, pipelines, buffers, textures, batch, kind)
        })
    }

    /// Binds the mesh buffers and sampler. Pass the colour map first and the normal map second.
    fn bind(
        device: &w::Device,
        pipelines: &Pipelines,
        buffers: MeshBuffers,
        ([colors, normals], sampler): ([&w::TextureView; 2], &w::Sampler),
        batch: Batch,
        kind: Kind,
    ) -> Self {
        let bind = |layout: &w::BindGroupLayout, buffers: &[(u32, &w::Buffer)]| {
            let entries: Vec<_> = buffers.iter().map(whole).collect();
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets mesh"),
                layout,
                entries: &entries,
            })
        };
        let groups = (3, buffers.groups);
        let pick = [
            bind(&pipelines.pick[0].mesh, &[(2, buffers.placements)]),
            bind(&pipelines.pick[1].mesh, &[groups, (4, buffers.order)]),
            bind(
                &pipelines.pick[2].mesh,
                &[groups, (5, buffers.meshlets), (6, buffers.bounds)],
            ),
            bind(&pipelines.pick[3].mesh, &[(6, buffers.bounds)]),
        ];

        // Far meshes use binding zero for area ratios in place of placement transforms.
        let first = (0, buffers.areas.unwrap_or(buffers.placements));
        let shape = [
            (1, buffers.meshlets),
            (2, buffers.lists),
            (3, buffers.triangles),
            (4, buffers.vertices),
        ];
        let textures = [(5, colors), (6, normals)];
        let textures = textures.map(|(k, view)| (k, w::BindingResource::TextureView(view)));
        let entries: Vec<_> = [first]
            .into_iter()
            .chain(shape)
            .map(|(k, buffer)| (k, buffer.as_entire_binding()))
            .chain(textures)
            .chain([(7, w::BindingResource::Sampler(sampler))])
            .map(|(binding, resource)| w::BindGroupEntry { binding, resource })
            .collect();
        let draw = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets mesh"),
            layout: &pipelines.mesh,
            entries: &entries,
        });
        Self {
            batch,
            kind,
            material: 0,
            joins: true,
            pick,
            draw,
            shape: bind(&pipelines.shape, &shape),
        }
    }
}

/// Sorts placements by position so chunks tend to contain nearby copies.
fn sort(placements: &mut [Mat4]) {
    let points = placements.iter().map(|m| m.w_axis.truncate());
    let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    let (low, high) = points.fold(start, |(low, high), p| (low.min(p), high.max(p)));
    let scale = 1023. / (high - low).max_element().max(1e-30);
    placements.sort_by_cached_key(|m| {
        // Interleave ten bits per axis to form a Morton key.
        let cell = ((m.w_axis.truncate() - low) * scale).as_uvec3();
        (0..10).fold(0u32, |key, bit| {
            let [x, y, z] = cell.to_array().map(|c| (c >> bit) & 1);
            key | (x | y << 1 | z << 2) << (3 * bit)
        })
    });
}

/// Pass a material's horizontal and vertical wrap modes and whether to smooth enlarged pixels.
pub(super) fn sampler(device: &w::Device, (wrap, smooth): ([Wrap; 2], bool)) -> w::Sampler {
    let [across, down] = wrap.map(|wrap| match wrap {
        Wrap::Repeat => w::AddressMode::Repeat,
        Wrap::Mirror => w::AddressMode::MirrorRepeat,
        Wrap::Clamp => w::AddressMode::ClampToEdge,
    });
    device.create_sampler(&w::SamplerDescriptor {
        label: Some("Voxlets mesh"),
        address_mode_u: across,
        address_mode_v: down,
        mag_filter: if smooth {
            w::FilterMode::Linear
        } else {
            w::FilterMode::Nearest
        },
        min_filter: w::FilterMode::Linear,
        mipmap_filter: w::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

//! Draws meshlets with Bevy's materials in its deferred and shadow passes.
//!
//! This relies on details of Bevy's renderer: its pipelines for the prepass, the order of its
//! bind groups and the layout of its table of drawn objects. Recheck them after each update.
use super::{FADING, FadingMaterials, MaterialSet, Own, Picture, VERTEX, title};
use crate::meshlets::{Models, Scene, State};
use anyhow::{Result, anyhow, ensure};
use bevy::{
    asset::{RenderAssetUsages, UntypedAssetId},
    material::{
        MaterialProperties, OpaqueRendererMethod,
        key::{ErasedMaterialPipelineKey, ErasedMeshPipelineKey},
    },
    mesh::{Mesh, MeshVertexBufferLayoutRef, MeshVertexBufferLayouts, PrimitiveTopology},
    pbr::{
        DeferredFragmentShader, DeferredVertexShader, MeshPipelineKey, PreparedMaterial,
        PrepassFragmentShader, PrepassPipeline, PrepassPipelineSpecializer, PrepassVertexShader,
        alpha_mode_pipeline_key,
    },
    prelude::*,
    render::{
        Extract,
        erased_render_asset::ErasedRenderAssets,
        material_bind_groups::{
            MaterialBindGroupAllocators, MaterialBindingId, RenderMaterialBindings,
        },
        render_asset::RenderAssets,
        render_resource::{
            BindGroupLayoutDescriptor, CachedPipelineState, CachedRenderPipelineId, PipelineCache,
            RenderPipelineDescriptor, SpecializedMeshPipeline, VertexState,
        },
        renderer::RenderDevice,
        texture::GpuImage,
    },
    shader::{ShaderCacheError, ShaderDefVal, ShaderRef},
};
use lodlets::draw::{DrawModel, Material as MeshMaterial, Pass, PipelineMaterial, sampler};
use meshlets::{draw::Pipelines, meshes::DrawMesh};
use std::{
    any::TypeId,
    collections::{HashMap, HashSet},
    sync::Arc,
};
use wgpu as w;

/// Flags that Bevy's shaders read for every drawn object: it receives shadows, and its front
/// faces need no correction because the vertex shader already handles mirrored placements.
/// The low half says that Bevy doesn't choose its level of detail.
const MESH_FLAGS: u32 = 1 << 29 | 1 << 31 | 0xffff;

/// Bevy's settings for cameras and for directional shadow maps. Models only appear in cameras
/// with all four kinds of prepass and without MSAA, so one kind of pipeline is enough.
const CAMERA: MeshPipelineKey = MeshPipelineKey::DEPTH_PREPASS
    .union(MeshPipelineKey::NORMAL_PREPASS)
    .union(MeshPipelineKey::MOTION_VECTOR_PREPASS)
    .union(MeshPipelineKey::DEFERRED_PREPASS);
const SHADOW: MeshPipelineKey = MeshPipelineKey::DEPTH_PREPASS
    .union(MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC)
    .union(MeshPipelineKey::UNCLIPPED_DEPTH_ORTHO);

/// Everything needed to draw one mesh with its Bevy material.
#[derive(Clone)]
struct Look {
    binding: MaterialBindingId,
    kind: TypeId,
    properties: Arc<MaterialProperties>,
    camera: Pass,
    /// `None` if the material casts no shadows.
    shadow: Option<Pass>,
}

/// Everything needed to draw a model with one set of materials.
pub(crate) struct Looks {
    /// In the order of the model's meshes.
    meshes: Vec<Look>,
    /// Changes whenever the model's shadows might.
    pub version: u64,
}

/// Whether a model can be drawn with one set of materials.
#[derive(Clone)]
pub(crate) enum Status {
    /// Something is still loading or compiling.
    Waiting,
    Ready(Arc<Looks>),
    Failed,
}

impl Look {
    /// Whether both cast the same shadows.
    fn same_shadow(&self, other: &Self) -> bool {
        let same = |a: &Pass, b: &Pass| a.pipelines == b.pipelines;
        let shadows = match (&self.shadow, &other.shadow) {
            (Some(a), Some(b)) => same(a, b),
            (a, b) => a.is_none() && b.is_none(),
        };
        // Bevy prepares a material anew after every edit.
        shadows && Arc::ptr_eq(&self.properties, &other.properties)
    }
}

impl Looks {
    /// What to draw each mesh with. Returns `None` if Bevy hasn't bound a material yet.
    pub fn materials(&self, groups: &MaterialBindGroupAllocators) -> Option<Vec<MeshMaterial>> {
        let meshes = self.meshes.iter().map(|look| {
            let group = groups.get(&look.kind)?.get(look.binding.group)?;
            Some(MeshMaterial::Pipelines(PipelineMaterial {
                slot: *look.binding.slot,
                mesh_flags: MESH_FLAGS,
                group: (**group.bind_group()?).clone(),
                camera: look.camera.clone(),
                shadow: look.shadow.clone(),
            }))
        });
        meshes.collect()
    }
}

/// Render world state of model materials.
#[derive(Resource)]
struct Materials {
    fading: FadingMaterials,
    /// Textures handed to Bevy, by the address of their owner.
    shared: HashMap<usize, Arc<Own>>,
    /// The last result for each set of materials in use.
    last: HashMap<MaterialSet, Arc<Looks>>,
    /// Failures already in the log.
    logged: HashMap<MaterialSet, String>,
    versions: u64,
    pipelines: HashMap<Key, Entry>,
    /// The last working version of each pipeline. Bevy drops its own while it compiles a
    /// shader again, such as after a late import or an edit.
    compiled: HashMap<CachedRenderPipelineId, w::RenderPipeline>,
    /// Describe our vertices to Bevy, without texture coordinates, with them, and with
    /// tangents too. The first row omits colours and the second includes them. Bevy uses
    /// these layouts to select shaders without allocating vertex buffers.
    vertices: [[MeshVertexBufferLayoutRef; 3]; 2],
    /// Bevy's own deferred and shadow shaders for [`StandardMaterial`].
    standard: Option<[Handle<Shader>; 2]>,
}

/// The material and view, the geometry, and whether the pipeline fades.
type Key = (ErasedMaterialPipelineKey, Geometry, bool);

/// What a pipeline's vertices have and do.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Geometry {
    /// Selects the same vertex attributes in either row of [`Materials::vertices`].
    vertices: usize,
    /// Whether the shader needs a colour from the vertex, its placement or both.
    colored: bool,
    /// The vertex shader if the model moves.
    movement: Option<Handle<Shader>>,
}

#[derive(Clone, Copy)]
struct Entry {
    pipeline: CachedRenderPipelineId,
    two_sided: bool,
}

impl Default for Materials {
    fn default() -> Self {
        let layout = |colored: bool, attributes: usize| {
            let mut mesh = Mesh::new(
                PrimitiveTopology::TriangleList,
                RenderAssetUsages::RENDER_WORLD,
            );
            mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<[f32; 3]>::new());
            mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, Vec::<[f32; 3]>::new());
            if attributes > 0 {
                mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, Vec::<[f32; 2]>::new());
            }
            if attributes > 1 {
                mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, Vec::<[f32; 4]>::new());
            }
            if colored {
                mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, Vec::<[f32; 4]>::new());
            }
            mesh.get_mesh_vertex_buffer_layout(&mut MeshVertexBufferLayouts::default())
        };
        Self {
            fading: default(),
            shared: default(),
            last: default(),
            logged: default(),
            versions: 0,
            pipelines: default(),
            compiled: default(),
            vertices: [false, true].map(|colored| [0, 1, 2].map(|n| layout(colored, n))),
            standard: None,
        }
    }
}

pub(crate) fn install_render(app: &mut bevy::app::SubApp) {
    use bevy::render::{ExtractSchedule, Render, RenderSystems};
    app.init_resource::<Materials>()
        .add_systems(ExtractSchedule, extract)
        .add_systems(Render, prepare.in_set(RenderSystems::Queue));
}

fn extract(mut materials: ResMut<Materials>, fading: Extract<Res<FadingMaterials>>) {
    if fading.is_changed() {
        materials.fading = fading.clone();
    }
}

/// Finds the pipelines and bindings for each set of materials in the scene.
#[expect(
    clippy::mutable_key_type,
    reason = "sets are compared by address and handles, which never change"
)]
fn prepare(
    (mut materials, mut models, mut scene): (ResMut<Materials>, ResMut<Models>, ResMut<Scene>),
    mut images: ResMut<RenderAssets<GpuImage>>,
    (prepared, bindings): (
        Res<ErasedRenderAssets<PreparedMaterial>>,
        Res<RenderMaterialBindings>,
    ),
    (cache, prepass): (Res<PipelineCache>, Option<Res<PrepassPipeline>>),
    (device, server): (Res<RenderDevice>, Res<AssetServer>),
) {
    let (materials, models, scene) = (&mut *materials, &mut *models, &mut *scene);
    models.looks = vec![Status::Waiting; scene.sets.len()];
    materials.share(models, scene, &mut images, device.wgpu_device());
    let shared = models.shared.clone();
    let (Some(pipelines), Some(prepass)) = (shared.loader.pipelines(), prepass) else {
        return;
    };
    materials.standard.get_or_insert_with(|| {
        let shaders = [
            StandardMaterial::deferred_fragment_shader(),
            StandardMaterial::prepass_fragment_shader(),
        ];
        shaders.map(|shader| match shader {
            ShaderRef::Path(path) => server.load(path),
            ShaderRef::Handle(handle) => handle,
            ShaderRef::Default => prepass.default_prepass_shader.clone(),
        })
    });

    let world = World {
        prepared: &prepared,
        bindings: &bindings,
        cache: &cache,
        prepass: &prepass,
        pipelines: &pipelines.meshlets,
    };
    for (i, set) in scene.sets.iter().enumerate() {
        models.looks[i] = materials.status(&world, models, set, scene.lacks[i].as_deref());
    }

    // After a change of model or materials, keep the old ones until the new ones are ready.
    for object in &mut scene.objects {
        let Some(new) = object.set else {
            continue;
        };
        let set = &scene.sets[new];
        if object.worn.as_ref() == Some(set) {
            continue;
        }
        match models.looks[new] {
            Status::Ready(_) => {
                object.worn = Some(set.clone());
                if let Some((_, worn)) = scene.last.get_mut(&(object.entity, object.id)) {
                    *worn = object.worn.clone();
                }
            }
            Status::Waiting => {
                let Some(old) = &object.worn else {
                    continue;
                };
                let place = scene.sets.iter().position(|set| set == old);
                let place = place.unwrap_or_else(|| {
                    models
                        .looks
                        .push(materials.status(&world, models, old, None));
                    scene.sets.push(old.clone());
                    scene.sets.len() - 1
                });
                if let Status::Ready(_) = models.looks[place] {
                    object.set = Some(place);
                }
            }
            Status::Failed => {}
        }
    }

    let used: HashSet<_> = scene.sets.iter().collect();
    materials.last.retain(|set, _| used.contains(set));
    materials.logged.retain(|set, _| used.contains(set));
}

impl Picture {
    fn image(&self, device: &w::Device, model: &DrawModel) -> Option<GpuImage> {
        let view = model.textures[self.texture].as_ref()?;
        let texture = view.texture();
        Some(GpuImage {
            texture_descriptor: w::TextureDescriptor {
                label: None,
                size: texture.size(),
                mip_level_count: texture.mip_level_count(),
                sample_count: 1,
                dimension: texture.dimension(),
                format: texture.format(),
                usage: texture.usage(),
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            texture: texture.clone().into(),
            texture_view: view.clone().into(),
            sampler: sampler(device, self.sampler).into(),
            texture_view_descriptor: None,
            had_data: true,
        })
    }
}

/// The parts of Bevy's render world that material pipelines depend on.
struct World<'a> {
    prepared: &'a ErasedRenderAssets<PreparedMaterial>,
    /// Where Bevy keeps each material's values and textures.
    bindings: &'a RenderMaterialBindings,
    cache: &'a PipelineCache,
    prepass: &'a PrepassPipeline,
    pipelines: &'a Pipelines,
}

impl Materials {
    /// Hands the textures of loaded models to Bevy, and takes back those of removed models.
    fn share(
        &mut self,
        models: &Models,
        scene: &Scene,
        images: &mut RenderAssets<GpuImage>,
        device: &w::Device,
    ) {
        self.shared.retain(|_, own| {
            let used = models.ready_model(own).is_some();
            if !used {
                for picture in &own.pictures {
                    images.remove(picture.handle.id());
                }
            }
            used
        });
        for set in &scene.sets {
            let place = Arc::as_ptr(&set.own).addr();
            if self.shared.contains_key(&place) {
                continue;
            }
            let Some(model) = models.model(set) else {
                continue;
            };
            for picture in &set.own.pictures {
                if let Some(image) = picture.image(device, model) {
                    images.insert(picture.handle.id(), image);
                }
            }
            self.shared.insert(place, set.own.clone());
        }
    }

    /// Logs a failure once. Pass what the model `lacks` for these materials, if anything.
    fn status(
        &mut self,
        world: &World,
        models: &Models,
        set: &MaterialSet,
        lacks: Option<&str>,
    ) -> Status {
        let Some(model) = models.model(set) else {
            return Status::Waiting;
        };
        let looks = match lacks {
            Some(lacks) => Err(anyhow!("{lacks}")),
            None => self.looks(world, model, set),
        };
        match looks {
            Ok(None) => Status::Waiting,
            Ok(Some(looks)) => {
                self.logged.remove(set);
                self.last.insert(set.clone(), looks.clone());
                Status::Ready(looks)
            }
            Err(error) => {
                let error = format!("{error:#}");
                if self.logged.get(set) != Some(&error) {
                    tracing::error!("a LODlets model can't be drawn: {error}");
                    self.logged.insert(set.clone(), error);
                }
                Status::Failed
            }
        }
    }

    /// Returns `None` while something is still loading or compiling. Fails if a material
    /// can't be drawn this way.
    fn looks(
        &mut self,
        world: &World,
        model: &DrawModel,
        set: &MaterialSet,
    ) -> Result<Option<Arc<Looks>>> {
        let last = self.last.get(set).cloned();
        // Request everything before giving up so that pipelines compile together.
        let meshes = model.meshes.list.iter().zip(&model.materials).enumerate();
        let meshes = meshes.map(|(i, (mesh, &material))| {
            let old = last.as_ref().map(|last| &last.meshes[i]);
            let look = self.look(world, (mesh, material), set, old);
            look.map_err(|e| e.context(title(set.surfaces(), material)))
        });
        let meshes = meshes.collect::<Result<Vec<_>>>()?;
        let Some(meshes) = meshes.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };

        let same = |last: &Looks| {
            let mut pairs = last.meshes.iter().zip(&meshes);
            pairs.all(|(a, b)| a.same_shadow(b))
        };
        let version = match last.filter(|last| same(last)) {
            Some(last) => last.version,
            None => {
                self.versions += 1;
                self.versions
            }
        };
        Ok(Some(Arc::new(Looks { meshes, version })))
    }

    /// Keeps using `old` while an edited material loads, and its passes while new ones compile.
    /// `surface` is the index of the mesh's material in the model.
    fn look(
        &mut self,
        world: &World,
        (mesh, surface): (&DrawMesh, usize),
        set: &MaterialSet,
        old: Option<&Look>,
    ) -> Result<Option<Look>> {
        let handle = set.handle(surface);
        let id = handle.ok_or_else(|| anyhow!("no material was made for it"))?;
        let id = id.id();
        let Some(material) = world.prepared.get(id) else {
            // An edited material can still be waiting for a texture. Bevy keeps its old
            // values until then, but gives up their place if the material is removed.
            let kept = old.filter(|old| {
                let place = world.bindings.get(&id);
                place.is_some_and(|place| {
                    *place.group == *old.binding.group && *place.slot == *old.binding.slot
                })
            });
            return Ok(kept.cloned());
        };
        let own = &material.properties;
        check(own, mesh.joins)?;

        // Parts without voxels can do without a fade. They then vanish when it would end.
        let shaders = [
            own.get_shader(DeferredFragmentShader),
            own.get_shader(PrepassFragmentShader),
        ];
        let standard = self.standard.as_ref();
        let able = self.fading.0.contains(&id.type_id())
            || standard.is_some_and(|s| {
                shaders.each_ref().map(Option::as_ref) == [Some(&s[0]), Some(&s[1])]
            });
        ensure!(
            able || !mesh.joins,
            "this part turns into voxels, but the material isn't known to share its pixels. \
             Call fade in its shaders and add a FadingMaterialPlugin"
        );
        let surface = &set.surfaces()[surface];
        let geometry = |colored| Geometry {
            vertices: usize::from(surface.has_uvs()) + usize::from(surface.has_tangents()),
            colored,
            movement: set.movement.clone(),
        };
        let fades = [false, mesh.kind.fades() && able];

        // Request both pipelines before waiting. Only the camera pass needs colours.
        let colored = geometry(mesh.colored());
        let camera = self.pass(world, id, own, (CAMERA, &colored, fades))?;
        let casts = own.shadows_enabled;
        let shadow = if casts {
            self.pass(world, id, own, (SHADOW, &geometry(false), fades))?
        } else {
            None
        };
        let Some(camera) = camera.or_else(|| Some(old?.camera.clone())) else {
            return Ok(None);
        };
        let shadow = shadow.or_else(|| old?.shadow.clone());
        if casts && shadow.is_none() {
            return Ok(None);
        }
        Ok(Some(Look {
            binding: material.binding,
            kind: id.type_id(),
            properties: own.clone(),
            camera,
            shadow,
        }))
    }

    /// Returns `None` until both pipelines are compiled for the first time.
    fn pass(
        &mut self,
        world: &World,
        id: UntypedAssetId,
        own: &Arc<MaterialProperties>,
        (view, geometry, fades): (MeshPipelineKey, &Geometry, [bool; 2]),
    ) -> Result<Option<Pass>> {
        let both = fades.map(|fades| self.pipeline(world, id, own, (view, geometry, fades)));
        let [plain, fading] = both;
        Ok(plain?.zip(fading?).map(|(plain, fading)| Pass {
            two_sided: plain.1 || fading.1,
            pipelines: [plain.0, fading.0],
        }))
    }

    /// Returns `None` until the pipeline is compiled for the first time. Also returns
    /// whether it draws triangles that face away.
    fn pipeline(
        &mut self,
        world: &World,
        id: UntypedAssetId,
        own: &Arc<MaterialProperties>,
        (view, geometry, fades): (MeshPipelineKey, &Geometry, bool),
    ) -> Result<Option<(w::RenderPipeline, bool)>> {
        let camera = view.contains(MeshPipelineKey::DEFERRED_PREPASS);
        let mut key =
            view | MeshPipelineKey::from_primitive_topology_and_strip_index(
                PrimitiveTopology::TriangleList,
                None,
            ) | alpha_mode_pipeline_key(own.alpha_mode, &Msaa::Off);
        if fades {
            // Bevy leaves out the fragment stage for shadows of solid materials otherwise.
            key |= MeshPipelineKey::MAY_DISCARD;
        }
        // Bevy does the same for any material with a prepass shader of its own.
        if own.get_shader(PrepassVertexShader).is_some()
            || own.get_shader(PrepassFragmentShader).is_some()
        {
            key |= MeshPipelineKey::PREPASS_READS_MATERIAL;
        }
        let key = ErasedMaterialPipelineKey {
            mesh_key: ErasedMeshPipelineKey::new(key),
            material_key: own.material_key.clone(),
            type_id: id.type_id(),
        };

        let key = (key, geometry.clone(), fades);
        let entry = match self.pipelines.get(&key) {
            Some(&entry) => entry,
            None => {
                let pipeline = self.describe(world, own, &key, camera)?;
                let entry = Entry {
                    two_sided: pipeline.primitive.cull_mode != Some(w::Face::Back),
                    pipeline: world.cache.queue_render_pipeline(pipeline),
                };
                self.pipelines.insert(key, entry);
                entry
            }
        };
        let pipeline = entry.pipeline;
        if let Some(new) = world.cache.get_render_pipeline(pipeline) {
            self.compiled.insert(pipeline, (**new).clone());
        }
        let compiled = self.compiled.get(&pipeline).cloned();
        if let CachedPipelineState::Err(error) = world.cache.get_render_pipeline_state(pipeline) {
            // Shaders can still be loading. After a bad edit, keep drawing with the old one.
            let waits = matches!(
                error,
                ShaderCacheError::ShaderNotLoaded(_)
                    | ShaderCacheError::ShaderImportNotYetAvailable
            );
            ensure!(
                waits || compiled.is_some(),
                "a pipeline failed to compile: {error}"
            );
        }
        Ok(compiled.map(|compiled| (compiled, entry.two_sided)))
    }

    /// Specializes the material like Bevy does, then replaces the geometry.
    fn describe(
        &self,
        world: &World,
        own: &Arc<MaterialProperties>,
        (key, geometry, fades): &Key,
        camera: bool,
    ) -> Result<RenderPipelineDescriptor> {
        let specializer = PrepassPipelineSpecializer {
            pipeline: world.prepass.clone(),
            properties: own.clone(),
        };
        let vertices = &self.vertices[usize::from(geometry.colored)][geometry.vertices];
        let mut pipeline = specializer.specialize(key.clone(), vertices)?;

        // Bevy fills in for a missing deferred shader with plain magenta.
        let missing = &world.prepass.default_prepass_shader;
        let fragment = pipeline.fragment.as_ref();
        ensure!(
            !camera || fragment.is_some_and(|f| f.shader != *missing),
            "the material has no shader for deferred rendering"
        );
        let mut defines = fragment.iter().flat_map(|f| &f.shader_defs);
        ensure!(
            !defines.any(|define| matches!(
                define,
                ShaderDefVal::Bool(name, true) if name.ends_with("_UV_B")
            )),
            "the material uses a second set of texture coordinates, which models don't have"
        );
        if *fades {
            self.fade(&mut pipeline, key.type_id, missing)?;
        }
        let entry = match (camera, world.pipelines.unclipped) {
            (true, _) if geometry.colored => "colored_corner",
            (true, _) => "material_corner",
            (false, true) => "material_shadow",
            (false, false) => "material_shadow_clamped",
        };
        let vertex = VertexState {
            shader: geometry.movement.clone().unwrap_or(VERTEX),
            entry_point: Some(entry.into()),
            ..default()
        };
        adapt(world.pipelines, &mut pipeline, vertex)?;
        Ok(pipeline)
    }

    /// Makes a pipeline with Bevy's own shader give up the pixels that voxels own. Materials
    /// with other shaders must do this themselves. Fails if `kind` never said that it does, or
    /// has no shader for this pass and Bevy uses `missing` instead.
    fn fade(
        &self,
        pipeline: &mut RenderPipelineDescriptor,
        kind: TypeId,
        missing: &Handle<Shader>,
    ) -> Result<()> {
        let fragment = pipeline.fragment.as_mut();
        let fragment = fragment.ok_or_else(|| anyhow!("a fading part has no fragment shader"))?;
        let mut standard = self.standard.iter().flatten();
        if standard.any(|s| *s == fragment.shader) {
            fragment.shader = FADING;
            return Ok(());
        }
        ensure!(
            self.fading.0.contains(&kind) && fragment.shader != *missing,
            "the material's shaders can't fade"
        );
        Ok(())
    }
}

/// Fails if a material needs something other than deferred rendering of plain triangles. Set
/// `joins` for a part that turns into voxels.
fn check(own: &MaterialProperties, joins: bool) -> Result<()> {
    ensure!(
        matches!(own.alpha_mode, AlphaMode::Opaque | AlphaMode::Mask(_)),
        "only opaque and masked materials are supported"
    );
    ensure!(
        own.render_method == OpaqueRendererMethod::Deferred && own.prepass_enabled,
        "only materials with deferred rendering are supported. Set the material's render \
         method, or insert DefaultOpaqueRendererMethod::deferred()"
    );
    ensure!(
        !own.reads_view_transmission_texture,
        "materials that let light through aren't supported"
    );
    ensure!(
        own.get_shader(DeferredVertexShader).is_none()
            && own.get_shader(PrepassVertexShader).is_none(),
        "materials with their own vertex shader aren't supported"
    );
    ensure!(
        own.shadows_enabled || !joins,
        "this part turns into voxels, which cast shadows, but the material doesn't"
    );
    Ok(())
}

/// Replaces the vertex stage and geometry of one of Bevy's prepass pipelines with ours.
fn adapt(
    own: &Pipelines,
    pipeline: &mut RenderPipelineDescriptor,
    vertex: VertexState,
) -> Result<()> {
    // Bevy's own vertex shader reads one buffer and has no other special needs.
    ensure!(
        pipeline.layout.len() == 4 && pipeline.immediate_size == 0,
        "the material changes how its objects are bound"
    );
    ensure!(
        pipeline.primitive.topology == PrimitiveTopology::TriangleList
            && pipeline.primitive.front_face == w::FrontFace::Ccw,
        "the material changes how its triangles are read"
    );

    pipeline.vertex = vertex;
    let group =
        |entries: &[_]| BindGroupLayoutDescriptor::new("LODlets material meshlets", entries);
    pipeline.layout[1] = group(&own.shape_entries);
    pipeline.layout[2] = group(&own.table_entries);
    if pipeline.fragment.is_none() {
        pipeline.layout.truncate(3);
    }
    Ok(())
}

impl Models {
    /// The model to draw with these materials, once it's loaded.
    pub(crate) fn model(&self, set: &MaterialSet) -> Option<&Arc<DrawModel>> {
        self.ready_model(&set.own)
    }

    fn ready_model(&self, own: &Own) -> Option<&Arc<DrawModel>> {
        if let Some((asset, State::Ready(model))) = self.states.get(&own.id)
            && asset.is(&own.asset)
        {
            return Some(model);
        }
        let mut replaced = self.replaced.iter();
        let (_, model) = replaced.find(|(asset, _)| asset.is(&own.asset))?;
        Some(model)
    }
}

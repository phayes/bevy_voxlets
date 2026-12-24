//! Draws meshlets with Bevy's materials in its deferred and shadow passes.
//!
//! This relies on details of Bevy's renderer: its pipelines for the prepass, the order of its
//! bind groups and the layout of its table of drawn objects. Recheck them after each update.
use super::{
    Models, State, VoxletModel, VoxletModelAsset,
    draw::Pipelines,
    model::{DrawMesh, DrawModel, sampler},
};
use anyhow::{Result, anyhow, ensure};
use bevy::{
    asset::{RenderAssetUsages, UntypedAssetId, UntypedHandle, uuid_handle},
    core_pipeline::prepass::DeferredPrepass,
    material::{
        OpaqueRendererMethod,
        key::{ErasedMaterialPipelineKey, ErasedMeshPipelineKey},
    },
    mesh::{Mesh, MeshVertexBufferLayoutRef, MeshVertexBufferLayouts, PrimitiveTopology},
    pbr::{
        DeferredFragmentShader, MeshPipelineKey, PreparedMaterial, PrepassFragmentShader,
        PrepassPipeline, PrepassPipelineSpecializer, PrepassVertexShader, ViewKeyPrepassCache,
        alpha_mode_pipeline_key,
    },
    prelude::*,
    render::{
        Extract, RenderApp,
        erased_render_asset::ErasedRenderAssets,
        material_bind_groups::MaterialBindingId,
        render_asset::RenderAssets,
        render_resource::{
            BindGroupLayoutDescriptor, CachedPipelineState, CachedRenderPipelineId, PipelineCache,
            RenderPipelineDescriptor, SpecializedMeshPipeline, VertexState,
        },
        renderer::RenderDevice,
        texture::GpuImage,
        view::ExtractedView,
    },
    shader::{ShaderCacheError, ShaderRef},
};
use std::{
    any::TypeId,
    collections::{HashMap, HashSet},
    sync::Arc,
};
use wgpu as w;

type Id = AssetId<VoxletModelAsset>;

/// Flags that Bevy's shaders read for every drawn object: it receives shadows, and its front
/// faces need no correction because the vertex shader already handles mirrored placements.
/// The low half says that Bevy doesn't choose its level of detail.
pub(super) const MESH_FLAGS: u32 = 1 << 29 | 1 << 31 | 0xffff;

const VERTEX: Handle<Shader> = uuid_handle!("6f0b1c52-6a53-4c0e-9d0f-0c6a3a5d7e11");
const FADE: Handle<Shader> = uuid_handle!("a3f5e2d8-7f0c-4b8e-8f3a-51c2d9b0e422");
const FADING: Handle<Shader> = uuid_handle!("d81c7b96-2e4d-4f6a-b7c1-93e08a6f2b33");

/// Switches [`VoxletModel`] meshlets to Bevy materials. This is an experiment.
#[derive(Resource, Clone, Default)]
pub struct MaterialTrial {
    pub on: bool,
    /// Materials to use in place of a model's own, by model and material index.
    pub replace: HashMap<(Id, usize), UntypedHandle>,
    /// Material types whose shaders call `bevy_voxlets::fade::fade`.
    pub fades: HashSet<TypeId>,
}

/// The Bevy materials of one model.
struct Own {
    asset: VoxletModelAsset,
    /// In the order of the model's materials.
    materials: Vec<UntypedHandle>,
    pictures: Vec<Picture>,
}

/// A model texture that a Bevy material refers to. No [`Image`] asset exists for it.
struct Picture {
    handle: Handle<Image>,
    texture: usize,
    sampler: Sampling,
}

/// The parts of a material that select a sampler: wrapping and smoothing.
type Sampling = ([voxlets_bake::Wrap; 2], bool);

#[derive(Resource, Clone, Default)]
struct Made(HashMap<Id, Arc<Own>>);

/// Everything needed to draw one mesh with its Bevy material.
pub(super) struct Look {
    pub binding: MaterialBindingId,
    pub kind: TypeId,
    /// Pipelines for each kind of camera, without and with fading.
    camera: Vec<(MeshPipelineKey, [w::RenderPipeline; 2])>,
    shadow: [w::RenderPipeline; 2],
}

impl Look {
    /// Returns `None` until this kind of camera's pipelines are compiled.
    pub fn camera(&self, key: MeshPipelineKey) -> Option<&[w::RenderPipeline; 2]> {
        let own = self.camera.iter().find(|(k, _)| *k == key);
        own.map(|(_, pipelines)| pipelines)
    }

    pub fn shadow(&self) -> &[w::RenderPipeline; 2] {
        &self.shadow
    }
}

/// Render world state of model materials.
#[derive(Resource)]
struct Materials {
    trial: MaterialTrial,
    made: Made,
    /// Textures handed to Bevy, by model.
    shared: HashMap<Id, Arc<Own>>,
    pipelines: HashMap<(ErasedMaterialPipelineKey, bool), CachedRenderPipelineId>,
    /// The last working version of each pipeline. Bevy drops its own while it compiles a
    /// shader again, such as after a late import or an edit.
    compiled: HashMap<CachedRenderPipelineId, w::RenderPipeline>,
    /// Describes our vertices to Bevy. No buffer with this layout exists.
    vertices: MeshVertexBufferLayoutRef,
    /// Bevy's own deferred and shadow shaders for [`StandardMaterial`].
    standard: Option<[Handle<Shader>; 2]>,
}

impl Default for Materials {
    fn default() -> Self {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, Vec::<[f32; 3]>::new());
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, Vec::<[f32; 2]>::new());
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, Vec::<[f32; 3]>::new());
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, Vec::<[f32; 4]>::new());
        Self {
            trial: default(),
            made: default(),
            shared: default(),
            pipelines: default(),
            compiled: default(),
            vertices: mesh.get_mesh_vertex_buffer_layout(&mut MeshVertexBufferLayouts::default()),
            standard: None,
        }
    }
}

/// Does nothing but add the settings in apps without a renderer.
pub(super) fn install(app: &mut App) {
    app.init_resource::<MaterialTrial>();
    if app.get_sub_app(RenderApp).is_none() {
        return;
    }
    let fade = format!(
        "{}\n{}",
        include_str!("materials/fade.wesl"),
        voxlets_shaders::FADE
    );
    let fading = include_str!("materials/fading.wesl");
    let shaders = [
        (
            VERTEX,
            Shader::from_wgsl(voxlets_shaders::MATERIALS, "bevy_voxlets/materials.wgsl"),
        ),
        (
            FADE,
            Shader::from_wesl(fade, "embedded://bevy_voxlets/fade.wesl"),
        ),
        (
            FADING,
            Shader::from_wesl(fading, "embedded://bevy_voxlets/fading.wesl"),
        ),
    ];
    let mut assets = app.world_mut().resource_mut::<Assets<Shader>>();
    for (handle, shader) in shaders {
        assets.insert(handle.id(), shader).unwrap();
    }
    app.init_resource::<Made>().add_systems(PostUpdate, make);
}

pub(super) fn install_render(app: &mut bevy::app::SubApp) {
    use bevy::render::{ExtractSchedule, Render, RenderSystems};
    app.init_resource::<Materials>()
        .add_systems(ExtractSchedule, extract)
        .add_systems(Render, prepare.in_set(RenderSystems::Queue));
}

/// Creates Bevy materials for newly loaded models and drops those of removed models.
fn make(
    trial: Res<MaterialTrial>,
    mut made: ResMut<Made>,
    models: Query<&VoxletModel>,
    assets: Res<Assets<VoxletModelAsset>>,
    images: Res<Assets<Image>>,
    materials: Option<ResMut<Assets<StandardMaterial>>>,
) {
    let current = |id: &Id, own: &Own| {
        let new = assets.get(*id);
        trial.on && new.is_some_and(|new| Arc::ptr_eq(&new.0, &own.asset.0))
    };
    made.0.retain(|id, own| current(id, own));
    let Some(mut materials) = materials.filter(|_| trial.on) else {
        return;
    };
    for model in &models {
        let id = model.asset.id();
        let Some(asset) = assets.get(id).filter(|_| !made.0.contains_key(&id)) else {
            continue;
        };
        let own = Own::new(id, asset, &trial, &images, &mut materials);
        made.0.insert(id, Arc::new(own));
    }
}

impl Own {
    fn new(
        id: Id,
        asset: &VoxletModelAsset,
        trial: &MaterialTrial,
        images: &Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) -> Self {
        let mut pictures: Vec<Picture> = vec![];
        let own = asset.layout().scene.materials.iter().enumerate();
        let own = own.map(|(i, material)| {
            if let Some(handle) = trial.replace.get(&(id, i)) {
                return handle.clone();
            }
            // Materials that sample a texture in the same way share its handle.
            let sampling = (material.wrap, material.smooth);
            let mut picture = |texture: usize| {
                let same = |p: &&Picture| p.texture == texture && p.sampler == sampling;
                if let Some(picture) = pictures.iter().find(same) {
                    return picture.handle.clone();
                }
                let handle = images.reserve_handle();
                pictures.push(Picture {
                    handle: handle.clone(),
                    texture,
                    sampler: sampling,
                });
                handle
            };
            let [r, g, b, a] = material.color.to_array();
            let material = StandardMaterial {
                base_color: Color::linear_rgba(r, g, b, a),
                base_color_texture: material.color_texture.map(&mut picture),
                normal_map_texture: material.normal_texture.map(&mut picture),
                normal_map_scale: material.normal_scale,
                // Models don't store these yet. Voxels use the same values.
                perceptual_roughness: 0.82,
                reflectance: 0.3,
                clearcoat_perceptual_roughness: 0.,
                double_sided: material.double_sided,
                cull_mode: (!material.double_sided).then_some(w::Face::Back),
                alpha_mode: material.cutoff.map_or(AlphaMode::Opaque, AlphaMode::Mask),
                opaque_render_method: OpaqueRendererMethod::Deferred,
                ..default()
            };
            materials.add(material).untyped()
        });
        let materials = own.collect();
        Self {
            asset: asset.clone(),
            materials,
            pictures,
        }
    }
}

fn extract(
    mut materials: ResMut<Materials>,
    trial: Extract<Res<MaterialTrial>>,
    made: Extract<Res<Made>>,
) {
    materials.trial = trial.clone();
    materials.made = made.clone();
}

/// Finds the pipelines and bindings of every loaded model's materials. Models without all of
/// them have no entry in [`Models::looks`].
fn prepare(
    (mut materials, mut models): (ResMut<Materials>, ResMut<Models>),
    mut images: ResMut<RenderAssets<GpuImage>>,
    prepared: Res<ErasedRenderAssets<PreparedMaterial>>,
    (cache, prepass): (Res<PipelineCache>, Option<Res<PrepassPipeline>>),
    keys: Res<ViewKeyPrepassCache>,
    views: Query<&ExtractedView, With<DeferredPrepass>>,
    (device, server): (Res<RenderDevice>, Res<AssetServer>),
) {
    let (materials, models) = (&mut *materials, &mut *models);
    // Until everything is found, models wait. They must not appear with the wrong shader.
    models.looks = materials.trial.on.then(HashMap::new);
    let Materials { made, shared, .. } = materials;
    shared.retain(|id, own| {
        let current = made.0.get(id).is_some_and(|new| Arc::ptr_eq(new, own));
        if !current {
            for picture in &own.pictures {
                images.remove(picture.handle.id());
            }
        }
        current
    });
    let pipelines = models.shared.clone();
    let (Some(pipelines), Some(prepass)) = (pipelines.pipelines.get(), prepass) else {
        return;
    };
    if !materials.trial.on {
        return;
    }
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
    let mut cameras: Vec<_> = views
        .iter()
        .filter_map(|v| keys.get(&v.retained_view_entity).copied())
        .collect();
    cameras.sort_unstable_by_key(|key| key.bits());
    cameras.dedup();

    let mut looks = HashMap::new();
    let world = World {
        prepared: &prepared,
        cache: &cache,
        prepass: &prepass,
        pipelines,
        cameras: &cameras,
    };
    for (id, (asset, state)) in &mut models.states {
        let State::Ready(model) = &*state else {
            continue;
        };
        let own = materials.made.0.get(id);
        let Some(own) = own.filter(|own| Arc::ptr_eq(&own.asset.0, &asset.0)) else {
            continue;
        };
        let own = own.clone();
        if !materials.shared.contains_key(id) {
            for picture in &own.pictures {
                if let Some(image) = picture.image(device.wgpu_device(), model) {
                    images.insert(picture.handle.id(), image);
                }
            }
            materials.shared.insert(*id, own.clone());
        }
        match materials.looks(&world, model, &own) {
            Ok(Some(found)) => {
                looks.insert(*id, Arc::new(found));
            }
            Ok(None) => {}
            Err(error) => {
                tracing::error!("a Voxlets model can't be drawn: {error:#}");
                *state = State::Failed;
            }
        }
    }
    models.looks = Some(looks);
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
    cache: &'a PipelineCache,
    prepass: &'a PrepassPipeline,
    pipelines: &'a Pipelines,
    cameras: &'a [MeshPipelineKey],
}

impl Materials {
    /// Returns one entry per mesh, or `None` while something is still loading or compiling.
    /// Fails if a material can't be drawn this way.
    fn looks(&mut self, world: &World, model: &DrawModel, own: &Own) -> Result<Option<Vec<Look>>> {
        // Request everything before giving up so that pipelines compile together.
        let looks = model.meshes.iter().map(|mesh| {
            let id = own.materials[mesh.material].id();
            let Some(material) = world.prepared.get(id) else {
                return Ok(None);
            };
            let look = self.look(world, mesh, id, material);
            look.map_err(|e| e.context(format!("material {} of the model", mesh.material)))
        });
        let looks = looks.collect::<Result<Vec<_>>>()?;
        Ok(looks.into_iter().collect())
    }

    fn look(
        &mut self,
        world: &World,
        mesh: &DrawMesh,
        id: UntypedAssetId,
        material: &PreparedMaterial,
    ) -> Result<Option<Look>> {
        let own = &material.properties;
        ensure!(
            matches!(own.alpha_mode, AlphaMode::Opaque | AlphaMode::Mask(_)),
            "blended materials aren't supported"
        );
        ensure!(
            own.render_method == OpaqueRendererMethod::Deferred
                && !own.reads_view_transmission_texture,
            "only materials with deferred rendering are supported"
        );

        // Parts without voxels can do without a fade. They then vanish when it would end.
        let able = [
            (own.get_shader(DeferredFragmentShader), 0),
            (own.get_shader(PrepassFragmentShader), 1),
        ];
        let able = self.trial.fades.contains(&id.type_id())
            || self.standard.as_ref().is_some_and(|standard| {
                able.iter()
                    .all(|(shader, k)| shader.as_ref() == Some(&standard[*k]))
            });
        ensure!(
            able || !mesh.joins,
            "this part turns into voxels, but the material's shaders can't fade"
        );
        let fades = [false, mesh.kind.fades() && able];
        let mut both = |world: &World, key: MeshPipelineKey| -> Result<_> {
            let [plain, fading] = fades.map(|fades| self.pipeline(world, id, material, key, fades));
            Ok(plain?.zip(fading?).map(|(plain, fading)| [plain, fading]))
        };
        let shadow = both(
            world,
            MeshPipelineKey::DEPTH_PREPASS
                | MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC
                | MeshPipelineKey::UNCLIPPED_DEPTH_ORTHO,
        )?;
        let camera = world.cameras.iter().map(|&key| {
            let pipelines = both(world, key | MeshPipelineKey::DEFERRED_PREPASS)?;
            Ok(pipelines.map(|pipelines| (key, pipelines)))
        });
        let camera = camera.collect::<Result<Vec<_>>>()?;
        let camera: Option<Vec<_>> = camera.into_iter().collect();
        Ok(camera.zip(shadow).map(|(camera, shadow)| Look {
            binding: material.binding,
            kind: id.type_id(),
            camera,
            shadow,
        }))
    }

    /// Returns `None` until the pipeline is compiled for the first time.
    fn pipeline(
        &mut self,
        world: &World,
        id: UntypedAssetId,
        material: &PreparedMaterial,
        view: MeshPipelineKey,
        fades: bool,
    ) -> Result<Option<w::RenderPipeline>> {
        let own = &material.properties;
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

        let key = (key, fades);
        let pipeline = match self.pipelines.get(&key) {
            Some(&pipeline) => pipeline,
            None => {
                let specializer = PrepassPipelineSpecializer {
                    pipeline: world.prepass.clone(),
                    properties: own.clone(),
                };
                let mut pipeline = specializer.specialize(key.0.clone(), &self.vertices)?;
                // Bevy fills in for a missing deferred shader with plain magenta.
                let missing = &world.prepass.default_prepass_shader;
                let shader = pipeline.fragment.as_ref().map(|f| &f.shader);
                ensure!(
                    !camera || shader.is_some_and(|s| s != missing),
                    "the material has no shader for deferred rendering"
                );
                if fades {
                    self.fade(&mut pipeline, id.type_id(), missing)?;
                }
                world.pipelines.adapt(&mut pipeline, camera)?;
                let pipeline = world.cache.queue_render_pipeline(pipeline);
                self.pipelines.insert(key, pipeline);
                pipeline
            }
        };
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
        Ok(compiled)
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
            self.trial.fades.contains(&kind) && fragment.shader != *missing,
            "the material's shaders can't fade"
        );
        Ok(())
    }
}

impl Pipelines {
    /// Replaces the vertex stage and geometry of one of Bevy's prepass pipelines with ours.
    fn adapt(&self, pipeline: &mut RenderPipelineDescriptor, camera: bool) -> Result<()> {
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

        let entry = match (camera, self.unclipped) {
            (true, _) => "material_corner",
            (false, true) => "material_shadow",
            (false, false) => "material_shadow_clamped",
        };
        pipeline.vertex = VertexState {
            shader: VERTEX,
            entry_point: Some(entry.into()),
            ..default()
        };
        let group =
            |entries: &[_]| BindGroupLayoutDescriptor::new("Voxlets material meshlets", entries);
        pipeline.layout[1] = group(&self.shape_entries);
        pipeline.layout[2] = group(&self.table_entries);
        if pipeline.fragment.is_none() {
            pipeline.layout.truncate(3);
        }
        Ok(())
    }
}

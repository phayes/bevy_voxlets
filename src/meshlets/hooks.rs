//! Lets apps move triangles and change the colours of voxels with WGSL functions of their own.
use super::{Models, Shared};
use bevy::{
    prelude::*,
    render::{Extract, ExtractSchedule, RenderApp, renderer::RenderDevice, renderer::RenderQueue},
};
use lodlets::draw::Resources;
use std::{borrow::Cow, sync::Arc};
use wgpu as w;

/// Moves the triangles of a [`LodModel`](crate::LodModel), for example in the wind. Add it to
/// the model's entity.
///
/// Write a WGSL function named `displace` that says how far each point moves:
///
/// ```wgsl
/// // `world` is where the point is without movement, and `root` is the entity's position.
/// // `time` is in seconds and starts again from zero every hour.
/// fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
///     let height = max(world.y - root.y, 0.);
///     return vec3f(0.02 * height * sin(2. * time + root.x), 0., 0.);
/// }
/// ```
///
/// Then turn it into a shader and use it for as many models as you like:
///
/// ```
/// use bevy::prelude::*;
/// use bevy_lodlets::{LodModel, LodMovement};
///
/// const WIND: &str = "
///     fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
///         let height = max(world.y - root.y, 0.);
///         return vec3f(0.02 * height * sin(2. * time + root.x), 0., 0.);
///     }
/// ";
///
/// fn plant(mut commands: Commands, mut shaders: ResMut<Assets<Shader>>, server: Res<AssetServer>) {
///     let wind = shaders.add(LodMovement::shader_from_wgsl(WIND));
///     // The tree is 10 units tall, so its top moves by at most 0.2.
///     commands.spawn((
///         LodModel::new(server.load("oak.lodlets")),
///         LodMovement::new(wind, 0.2),
///     ));
/// }
/// # bevy::ecs::system::assert_is_system(plant);
/// ```
///
/// Triangles with any material move, also in shadows and motion vectors. Normals stay as they
/// are.
///
/// # What to expect
///
/// - **Use only the function's own inputs.** Neighbouring triangles don't always share
///   vertices, so anything that differs between them can open cracks. For motion vectors, the
///   function runs a second time with the last frame's inputs.
/// - **Voxels don't move.** The movement gets weaker with distance, and stops before any part
///   of the model starts to turn into voxels.
/// - **Shadows of moving triangles cost more,** because they are drawn again in every frame.
///   See [`ShadowCache`](crate::ShadowCache).
/// - Models with the same shader are drawn together, which is faster.
/// - Models stand still in cameras with [`ShowRepresentations`](crate::ShowRepresentations).
///
/// If the shader doesn't compile, the model isn't drawn and the log says so.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct LodMovement {
    /// Made with [`Self::shader_from_wgsl`].
    pub shader: Handle<Shader>,
    /// The furthest that any point moves at full strength, in world units. The model stands
    /// still unless this is a finite number above zero.
    ///
    /// Points never move further than this. Larger values also draw triangles outside the view,
    /// so keep it close to what the function needs.
    pub reach: f32,
    /// Multiplies the movement, from 0 to 1. Change it at any time, for example when the wind
    /// dies down. At zero, shadows are stored again.
    pub strength: f32,
}

impl LodMovement {
    /// Movement at full strength. See [`Self::reach`].
    pub fn new(shader: Handle<Shader>, reach: f32) -> Self {
        Self {
            shader,
            reach,
            strength: 1.,
        }
    }

    /// Makes a shader from WGSL that defines
    /// `fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f`. It can also define
    /// constants and other functions. Start their names with something of your own, such as
    /// `wind_`, because the rest of the shader already uses many short names.
    ///
    /// Add the shader to `Assets<Shader>` once and share the handle.
    pub fn shader_from_wgsl(displace: &str) -> Shader {
        let source = format!("{}\n{displace}", crate::shaders::MOVING_MATERIALS);
        Shader::from_wgsl(source, "bevy_lodlets/moving_materials.wgsl")
    }

    pub(super) fn moves(&self) -> bool {
        self.reach.is_finite() && self.reach > 0.
    }
}

/// Changes the colours of all voxels and far meshes, for example for autumn leaves or snow.
///
/// Voxels and far meshes have baked colours. Without this plugin, they keep those even when the
/// material of their triangles changes. Write a WGSL function named `recolor` that makes the
/// same change:
///
/// ```wgsl
/// // `color` is the baked colour, without light. `world` is a position, and `normal` has a
/// // length of one. Each model supplies `custom` through `LodModel::custom`. All models
/// // share `values` from the `LodColorValues` resource.
/// fn recolor(
///     color: vec3f, world: vec3f, normal: vec3f, custom: vec2u, values: array<vec4f, 4>,
/// ) -> vec3f {
///     let snow = values[0].x * smoothstep(0.4, 0.8, normal.y);
///     return mix(color, vec3f(0.9), snow);
/// }
/// ```
///
/// Add this plugin once, after `DefaultPlugins` and next to
/// [`LodletsPlugin`](crate::LodletsPlugin):
///
/// ```no_run
/// use bevy::prelude::*;
/// use bevy_lodlets::{LodColorPlugin, LodColorValues, LodletsPlugin};
///
/// const SNOW: &str = "
///     fn recolor(
///         color: vec3f, world: vec3f, normal: vec3f, custom: vec2u, values: array<vec4f, 4>,
///     ) -> vec3f {
///         return mix(color, vec3f(0.9), values[0].x * smoothstep(0.4, 0.8, normal.y));
///     }
/// ";
///
/// fn snow(time: Res<Time>, mut values: ResMut<LodColorValues>) {
///     // Covers everything within a minute.
///     values.0[0].x = (time.elapsed_secs() / 60.).min(1.);
/// }
///
/// App::new()
///     .add_plugins((DefaultPlugins, LodletsPlugin, LodColorPlugin::new(SNOW)))
///     .add_systems(Update, snow)
///     .run();
/// ```
///
/// Use linear RGB values. Convert sRGB colours to linear RGB before using them here.
/// The function receives no material ID. For green leaves on a brown trunk, for example,
/// you can use the green channel to select the leaves.
///
/// Use [`LodModel::custom`](crate::LodModel::custom) to highlight one model's voxels.
/// Far meshes combine multiple models and always receive zeros for `custom`, so the highlight
/// disappears at that distance. [Bake the tint](crate::models::Placement::color) for
/// colour differences that should remain visible at every distance.
///
/// Triangles need the same change in their own material. See
/// [`LodModelMaterials`](crate::LodModelMaterials).
///
/// Cameras with [`ShowRepresentations`](crate::ShowRepresentations) ignore the function. If it doesn't compile, wgpu reports an error when the first model loads.
pub struct LodColorPlugin {
    recolor: Cow<'static, str>,
}

impl LodColorPlugin {
    /// Supply WGSL that defines `recolor` with the [signature shown above](Self). You can
    /// also define constants and helper functions. Give them a distinctive prefix such as
    /// `snow_` to avoid name clashes with the built-in shaders.
    pub fn new(recolor: impl Into<Cow<'static, str>>) -> Self {
        Self {
            recolor: recolor.into(),
        }
    }
}

/// The `values` that the function in [`LodColorPlugin`] gets, for example the time of year.
/// They start as zero. Change them at any time.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct LodColorValues(pub [Vec4; 4]);

/// The values on the GPU.
#[derive(Resource)]
struct Values(w::Buffer);

/// An app's `recolor` and the values it gets.
pub(super) struct Recolor<'a> {
    pub source: &'a str,
    pub resources: Resources,
}

impl Plugin for LodColorPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<LodColorValues>();
    }

    fn finish(&self, app: &mut App) {
        let Some(app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        let Some(device) = app.world().get_resource::<RenderDevice>() else {
            tracing::warn!("LodColorPlugin found no GPU device. Add it after DefaultPlugins");
            return;
        };
        let device = device.wgpu_device();
        let label = Some("LODlets colours");
        let size = size_of::<LodColorValues>() as u64;
        let values = device.create_buffer(&w::BufferDescriptor {
            label,
            size,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label,
            entries: &[w::BindGroupLayoutEntry {
                binding: 0,
                visibility: w::ShaderStages::FRAGMENT,
                ty: w::BindingType::Buffer {
                    ty: w::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: w::BufferSize::new(size),
                },
                count: None,
            }],
        });
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label,
            layout: &layout,
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: values.as_entire_binding(),
            }],
        });

        // Nothing has loaded yet, so the loader can still be replaced.
        let recolor = Recolor {
            source: &self.recolor,
            resources: Resources { layout, group },
        };
        let mut models = app
            .world_mut()
            .get_resource_mut::<Models>()
            .expect("LodColorPlugin needs LodletsPlugin");
        models.shared = Arc::new(Shared::new(Some(recolor)));
        app.insert_resource(Values(values))
            .add_systems(ExtractSchedule, upload);
    }
}

fn upload(values: Extract<Res<LodColorValues>>, buffer: Res<Values>, queue: Res<RenderQueue>) {
    if values.is_changed() {
        queue.write_buffer(&buffer.0, 0, bytemuck::bytes_of(&values.0));
    }
}

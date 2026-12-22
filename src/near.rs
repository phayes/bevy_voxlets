//! Opt-in complementary visibility for ordinary Bevy meshes and masked cards.
use bevy::{
    asset::uuid_handle,
    mesh::MeshTag,
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};

/// Standard opaque or masked material that yields camera and shadow samples
/// to an associated voxel draw. The plugin owns `MeshTag` on these meshes.
/// Set `base.alpha_mode` to [`AlphaMode::Opaque`] for solid surfaces or
/// [`AlphaMode::Mask`] for cutouts. Match the cutoff used in the bake.
pub type VoxletFadeMaterial = ExtendedMaterial<StandardMaterial, VoxletFade>;

/// Material extension used by [`VoxletFadeMaterial`] in deferred and shadow passes.
#[derive(Asset, AsBindGroup, Reflect, Clone, Default, Debug)]
pub struct VoxletFade {}

const NEAR: Handle<Shader> = uuid_handle!("2c72f7af-4e71-4e79-b520-2000fe56209a");

impl MaterialExtension for VoxletFade {
    fn alpha_mode() -> Option<AlphaMode> {
        // Force a fragment stage even in depth-only shadow passes. The base
        // StandardMaterial still supplies its own mask flag and actual cutoff.
        Some(AlphaMode::Mask(0.5))
    }

    fn deferred_fragment_shader() -> ShaderRef {
        NEAR.into()
    }

    fn prepass_fragment_shader() -> ShaderRef {
        NEAR.into()
    }
}

// A material can be replaced halfway through a fade. If it returns
// while the mesh is fully visible the handoff skips subtree updates,
// so a stale tag would still discard samples in both passes.
fn release_fade(on: On<Remove<MeshMaterial3d<VoxletFadeMaterial>>>, mut tags: Query<&mut MeshTag>) {
    if let Ok(mut tag) = tags.get_mut(on.entity)
        && tag.value != 0
    {
        tag.value = 0;
    }
}

pub(crate) fn install(app: &mut App) {
    let source = format!("{}\n{}", include_str!("near.wesl"), voxlets_shaders::FADE);
    app.world_mut()
        .resource_mut::<Assets<Shader>>()
        .insert(
            NEAR.id(),
            Shader::from_wesl(source, "embedded://bevy_voxlets/near.wesl"),
        )
        .unwrap();
    app.add_plugins(MaterialPlugin::<VoxletFadeMaterial>::default())
        .add_observer(release_fade);
}

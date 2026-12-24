//! Draws meshlets with an app's own material and compares them with ordinary Bevy meshes.
use super::*;
use bevy::{
    asset::uuid_handle,
    mesh::MeshVertexBufferLayoutRef,
    pbr::{
        ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
        MaterialPlugin,
    },
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError,
    },
    shader::ShaderRef,
};
use bevy_voxlets::MaterialTrial;
use std::any::TypeId;

const SHADER: Handle<Shader> = uuid_handle!("5b6c51d0-1f57-4a35-8c3e-7a0f5c3b9d44");

/// Multiplies the base colour. Can leave out the call to `fade` in one of its shaders.
#[derive(Asset, AsBindGroup, Reflect, Clone, Debug)]
#[bind_group_data(Forgets)]
struct Tint {
    #[uniform(100)]
    tint: Vec4,
    forgets: Forgets,
}

#[derive(Reflect, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum Forgets {
    #[default]
    Nothing,
    Camera,
    Shadows,
}

impl From<&Tint> for Forgets {
    fn from(tint: &Tint) -> Self {
        tint.forgets
    }
}

type Tinted = ExtendedMaterial<StandardMaterial, Tint>;

impl MaterialExtension for Tint {
    fn deferred_fragment_shader() -> ShaderRef {
        SHADER.into()
    }

    fn prepass_fragment_shader() -> ShaderRef {
        SHADER.into()
    }

    fn specialize(
        _: &MaterialExtensionPipeline,
        pipeline: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        let define = match key.bind_group_data {
            Forgets::Nothing => return Ok(()),
            Forgets::Camera => "FORGETS_CAMERA",
            Forgets::Shadows => "FORGETS_SHADOWS",
        };
        if let Some(fragment) = &mut pipeline.fragment {
            fragment.shader_defs.push(define.into());
        }
        Ok(())
    }
}

/// Adds the custom material. Call this before the app finishes setting up its plugins.
pub(crate) fn install(app: &mut App) {
    let shader = Shader::from_wesl(include_str!("tint.wesl"), "embedded://check/tint.wesl");
    let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
    shaders.insert(SHADER.id(), shader).unwrap();
    app.add_plugins(MaterialPlugin::<Tinted>::default());
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let world = check.app.world_mut();
    let trial = world.resource::<MaterialTrial>().clone();
    world.resource_mut::<MaterialTrial>().on = true;
    let settings = *world.resource::<VoxletSettings>();
    colours(check, baker)?;
    fades(check, baker)?;
    refused(check, baker)?;
    reloaded(check, baker)?;
    check.app.insert_resource(settings);
    check.app.insert_resource(trial);
    Ok(())
}

fn tinted(subject: &Subject, tint: Vec4, forgets: Forgets) -> Tinted {
    ExtendedMaterial {
        base: subject.base.clone(),
        extension: Tint { tint, forgets },
    }
}

/// Draws a model's first material with another.
fn replace(world: &mut World, asset: &Handle<VoxletModelAsset>, material: Tinted) {
    let material = world.resource_mut::<Assets<Tinted>>().add(material);
    let mut trial = world.resource_mut::<MaterialTrial>();
    trial
        .replace
        .insert((asset.id(), 0), material.clone().untyped());
}

/// Two models with different settings of one material must each keep their own.
fn colours(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [
        ("rock", rock(12, false)),
        ("card", card(&mut images)),
        ("trunk", trunk(&mut images)?),
    ];
    let tints = [Vec4::new(1., 0.3, 0.2, 1.), Vec4::new(0.2, 0.5, 1., 1.)];
    let poses = [-0.25, 0.25].map(|x| {
        Transform::from_xyz(x, 0., 0.)
            .with_rotation(Quat::from_rotation_y(0.4))
            .with_scale(Vec3::splat(0.45))
    });
    for (name, subject) in &subjects {
        let mut spawned = vec![];
        for (tint, pose) in tints.into_iter().zip(poses) {
            let asset = check.add(subject.bake(baker)?);
            let material = tinted(subject, tint, Forgets::Nothing);
            replace(check.app.world_mut(), &asset, material);
            spawned.push((asset, pose, tint));
        }
        for shot in shots() {
            check.look(&shot);
            // Draw the models first, before any ordinary mesh uses the same kind of material.
            let image = check.film(|world, parent| {
                for (asset, pose, _) in &spawned {
                    let mut model = VoxletModel::new(asset.clone());
                    model.error_scale = 0.;
                    world.spawn((model, *pose, ChildOf(parent)));
                }
            })?;
            let mut reference = |tinted_: bool| {
                check.film(|world, parent| {
                    for &(_, pose, tint) in &spawned {
                        let tint = if tinted_ { tint } else { Vec4::ONE };
                        let material = tinted(subject, tint, Forgets::Nothing);
                        let material = world.resource_mut::<Assets<Tinted>>().add(material);
                        for &placement in &subject.placements {
                            let mesh = subject.moved(pose.to_matrix() * placement);
                            let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
                            let material = MeshMaterial3d(material.clone());
                            world.spawn((
                                Mesh3d(mesh),
                                material,
                                NoFrustumCulling,
                                ChildOf(parent),
                            ));
                        }
                    }
                })
            };
            let title = format!("custom {name}, {}", shot.name);
            let difference = Difference::new(&reference(true)?, &image);
            println!("  {title}: {difference:?}");
            difference.check(&title)?;
            let plain = Difference::new(&reference(false)?, &image);
            ensure!(
                plain.material > plain.both * 9 / 10,
                "{title}: the colours don't show {plain:?}"
            );
        }
    }
    println!("Custom materials match Bevy's meshes and keep their own settings.");
    Ok(())
}

/// A custom material that calls `fade` shares its pixels with voxels. The check must notice
/// one that doesn't.
fn fades(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut own = check.app.world_mut().resource_mut::<VoxletSettings>();
    (own.sampling, own.temporal_sampling) = (VoxletSampling::Instance, true);
    let mut trial = check.app.world_mut().resource_mut::<MaterialTrial>();
    trial.fades.insert(TypeId::of::<Tinted>());
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [("rock", rock(12, false)), ("card", card(&mut images))];
    for (name, subject) in &subjects {
        for forgets in [Forgets::Nothing, Forgets::Camera, Forgets::Shadows] {
            let title = format!("custom {name}, forgets {forgets:?}");
            let result = joined::fade(check, baker, &title, subject, |world, asset| {
                replace(world, asset, tinted(subject, Vec4::ONE, forgets));
            });
            if forgets == Forgets::Nothing {
                result?;
                continue;
            }
            let error = result.err().map(|e| e.to_string()).unwrap_or_default();
            ensure!(
                error.contains("should come from voxels"),
                "{title}: the check missed it, {error:?}"
            );
        }
    }
    println!("Custom materials share pixels with voxels, and forgetting to is noticed.");
    Ok(())
}

/// While Bevy compiles a changed shader, the model must keep its old look and never vanish.
fn reloaded(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let asset = check.add(subject.bake(baker)?);
    let material = tinted(&subject, Vec4::new(1., 0.3, 0.1, 1.), Forgets::Nothing);
    replace(check.app.world_mut(), &asset, material);
    let shot = shots().remove(0);
    check.look(&shot);
    let model = check.app.world_mut().spawn(VoxletModel::new(asset)).id();
    check.wait()?;
    check.app.update();
    let before = check.read()?;

    // Swap red and blue in the shader and watch every frame until the change shows.
    let swapped = include_str!("tint.wesl").replace("base_color * tint", "base_color * tint.zyxw");
    let shader = Shader::from_wesl(swapped, "embedded://check/tint.wesl");
    let mut shaders = check.app.world_mut().resource_mut::<Assets<Shader>>();
    shaders.insert(SHADER.id(), shader).unwrap();
    let covered = |image: &Pixels| image.iter().filter(|p| p[0] != 0).count();
    let color = |image: &Pixels| -> Vec<u32> { image.iter().map(|p| p[8] & 0xffffff).collect() };
    let mut changed = None;
    for frame in 0..60 {
        check.app.update();
        let image = check.read()?;
        ensure!(
            covered(&image) == covered(&before),
            "frame {frame}: {} pixels instead of {}",
            covered(&image),
            covered(&before)
        );
        if color(&image) != color(&before) {
            changed.get_or_insert(frame);
        }
    }
    ensure!(changed.is_some(), "the new shader was never used");

    check.app.world_mut().despawn(model);
    check.app.update();
    println!("Models stay visible while a shader is compiled again.");
    Ok(())
}

/// Parts that turn into voxels can't use a material that never said it can fade, or one
/// that Bevy draws in a forward pass.
fn refused(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let mut trial = check.app.world_mut().resource_mut::<MaterialTrial>();
    trial.fades.clear();
    let fading = "voxlets: { edges: [0.025, 0.05, 0.1] }\ndefaults: { use: both }";
    let plain = tinted(&subject, Vec4::ONE, Forgets::Nothing);
    let mut blended = plain.clone();
    blended.base.alpha_mode = AlphaMode::Blend;
    let mut forward = plain.clone();
    forward.base.opaque_render_method = bevy::material::OpaqueRendererMethod::Forward;
    for (name, settings, material, fails) in [
        ("unregistered", fading, plain.clone(), true),
        ("without voxels", "", plain, false),
        ("blended", "", blended, true),
        ("forward", "", forward, true),
    ] {
        let asset = check.add(subject.bake_with(baker, settings)?);
        replace(check.app.world_mut(), &asset, material);
        let model = check.app.world_mut().spawn(VoxletModel::new(asset)).id();
        let start = Instant::now();
        let stats = loop {
            check.app.update();
            let stats = check.stats();
            if stats.loading == 0 && stats.ready + stats.failed > 0 {
                break stats;
            }
            ensure!(
                start.elapsed() < Duration::from_secs(30),
                "{name}: nothing happened {stats:?}"
            );
        };
        ensure!(stats.failed == usize::from(fails), "{name}: {stats:?}");
        check.app.world_mut().despawn(model);
        check.app.update();
        check.app.update();
    }
    println!("Materials that can't be drawn this way are refused.");
    Ok(())
}

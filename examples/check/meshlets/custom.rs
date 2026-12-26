//! Draws meshlets with an app's own material and compares them with ordinary Bevy meshes.
use super::{looks::wear, *};
use bevy::{
    asset::uuid_handle,
    image::ImageSamplerDescriptor,
    mesh::{MeshVertexBufferLayoutRef, UvChannel},
    pbr::{
        ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
        MaterialPlugin,
    },
    render::render_resource::{
        AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError,
    },
    shader::ShaderRef,
};

const SHADER: Handle<Shader> = uuid_handle!("5b6c51d0-1f57-4a35-8c3e-7a0f5c3b9d44");
/// Has no shader until [`late`] adds one.
const LATE: Handle<Shader> = uuid_handle!("0c9e7f3a-52d4-4b6b-9a41-e2d85c17f6b0");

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

/// Defines a material like [`Tint`] that never says it can fade.
macro_rules! variant {
    ($(#[$doc:meta])* $name:ident, $shader:expr, { $($more:item)* }) => {
        $(#[$doc])*
        #[derive(Asset, AsBindGroup, Reflect, Clone, Debug)]
        struct $name {
            #[uniform(100)]
            tint: Vec4,
        }

        impl $name {
            fn on(subject: &Subject, tint: Vec4) -> ExtendedMaterial<StandardMaterial, Self> {
                ExtendedMaterial {
                    base: subject.base.clone(),
                    extension: Self { tint },
                }
            }
        }

        impl MaterialExtension for $name {
            fn deferred_fragment_shader() -> ShaderRef {
                $shader.into()
            }

            fn prepass_fragment_shader() -> ShaderRef {
                $shader.into()
            }

            $($more)*
        }
    };
}

variant!(
    /// Doesn't need anything special.
    Stranger,
    SHADER,
    {}
);
variant!(
    /// Its shader arrives late.
    Late,
    LATE,
    {}
);
variant!(
    /// Casts no shadows.
    Ghost,
    SHADER,
    {
        fn enable_shadows() -> bool {
            false
        }
    }
);
variant!(
    /// Moves its vertices.
    Wave,
    SHADER,
    {
        fn deferred_vertex_shader() -> ShaderRef {
            SHADER.into()
        }
    }
);
variant!(
    /// Needs a colour for each vertex.
    Rainbow,
    SHADER,
    {
        fn specialize(
            _: &MaterialExtensionPipeline,
            _: &mut RenderPipelineDescriptor,
            layout: &MeshVertexBufferLayoutRef,
            _: MaterialExtensionKey<Self>,
        ) -> Result<(), SpecializedMeshPipelineError> {
            let colors = Mesh::ATTRIBUTE_COLOR.at_shader_location(7);
            layout.0.get_layout(&[colors])?;
            Ok(())
        }
    }
);

/// Adds the custom materials. Call this before the app finishes setting up its plugins.
pub(crate) fn install(app: &mut App) {
    let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
    shaders.insert(SHADER.id(), shader(false)).unwrap();
    app.add_plugins((
        MaterialPlugin::<Tinted>::default(),
        MaterialPlugin::<ExtendedMaterial<StandardMaterial, Stranger>>::default(),
        MaterialPlugin::<ExtendedMaterial<StandardMaterial, Late>>::default(),
        MaterialPlugin::<ExtendedMaterial<StandardMaterial, Ghost>>::default(),
        MaterialPlugin::<ExtendedMaterial<StandardMaterial, Wave>>::default(),
        MaterialPlugin::<ExtendedMaterial<StandardMaterial, Rainbow>>::default(),
        FadingMaterialPlugin::<Tinted>::default(),
    ));
}

/// The shader of all these materials. Set `swapped` to exchange red and blue in the tint.
fn shader(swapped: bool) -> Shader {
    let source = include_str!("tint.wesl");
    let (path, source) = if swapped {
        let swapped = source.replace("base_color * tint", "base_color * tint.zyxw");
        ("embedded://check/swapped.wesl", swapped)
    } else {
        ("embedded://check/tint.wesl", source.into())
    };
    Shader::from_wesl(source, path)
}

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = *check.app.world().resource::<LodDrawSettings>();
    colours(check, baker)?;
    fades(check, baker)?;
    ghosts(check, baker)?;
    refused(check, baker)?;
    reloaded(check, baker)?;
    late(check, baker)?;
    check.app.insert_resource(settings);
    Ok(())
}

fn tinted(subject: &Subject, tint: Vec4, forgets: Forgets) -> Tinted {
    ExtendedMaterial {
        base: subject.base.clone(),
        extension: Tint { tint, forgets },
    }
}

/// Copies of one model with different materials must each keep their own.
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
        let asset = check.add(subject.bake(baker)?);
        let materials = tints.map(|tint| wear(check, tinted(subject, tint, Forgets::Nothing)));
        for shot in shots() {
            check.look(&shot);
            // Draw the models first, before any ordinary mesh uses the same kind of material.
            let image = check.film(|world, parent| {
                for (materials, pose) in materials.iter().zip(poses) {
                    let mut model = LodModel::new(asset.clone());
                    model.error_scale = 0.;
                    world.spawn((model, materials.clone(), pose, ChildOf(parent)));
                }
            })?;
            let mut reference = |colorful: bool| {
                check.film(|world, parent| {
                    for (tint, pose) in tints.into_iter().zip(poses) {
                        let tint = if colorful { tint } else { Vec4::ONE };
                        let material = tinted(subject, tint, Forgets::Nothing);
                        let material = world.resource_mut::<Assets<Tinted>>().add(material);
                        for (i, &placement) in subject.placements.iter().enumerate() {
                            let own = subject.tints.get(i).copied();
                            let mesh = subject.moved(pose.to_matrix() * placement, own);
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
    let mut own = check.app.world_mut().resource_mut::<LodDrawSettings>();
    own.sampling = LodSampling::Instance;
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [("rock", rock(12, false)), ("card", card(&mut images))];
    for (name, subject) in &subjects {
        for forgets in [Forgets::Nothing, Forgets::Camera, Forgets::Shadows] {
            let title = format!("custom {name}, forgets {forgets:?}");
            let materials = wear(check, tinted(subject, Vec4::ONE, forgets));
            let result = joined::fade(check, baker, &title, subject, &materials);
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

/// A material without shadows must look the same to the camera and leave shadow maps empty.
fn ghosts(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let asset = check.add(subject.bake(baker)?);
    let solid = wear(check, Stranger::on(&subject, Vec4::ONE));
    let ghost = wear(check, Ghost::on(&subject, Vec4::ONE));
    check.look(&shots()[1]);
    let mut images = vec![];
    for materials in [solid, ghost] {
        let model = LodModel::new(asset.clone());
        let model = check.app.world_mut().spawn((model, materials)).id();
        check.wait()?;
        // The GPU's counts arrive a few frames late.
        for _ in 0..4 {
            check.app.update();
            check.read()?;
        }
        images.push((check.read()?, check.stats()));
        check.app.world_mut().despawn(model);
        check.app.update();
    }
    let [(solid, casts), (ghost, none)] = &images[..] else {
        unreachable!()
    };
    ensure!(
        solid.iter().any(|p| p[4] != 0) && ghost.iter().all(|p| p[4] == 0),
        "the shadows are wrong"
    );
    // There is one shadow map, so exactly one mesh must be gone. It takes two draw calls, with and
    // without the index buffer.
    ensure!(
        casts.shadow_meshlets > 0 && none.shadow_meshlets == 0 && none.draws + 2 == casts.draws,
        "{casts:?} {none:?}"
    );
    // Word 4 holds the shadow map's depth.
    let camera = |image: &Pixels| -> Vec<_> {
        let words = image.iter().map(|p| (p[..4].to_vec(), p[5..].to_vec()));
        words.collect()
    };
    ensure!(camera(solid) == camera(ghost), "the camera's image changed");
    println!("Materials can turn off their shadows.");
    Ok(())
}

/// While Bevy compiles a changed shader, the model must keep its old look and never vanish.
fn reloaded(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let asset = check.add(subject.bake(baker)?);
    let tint = Vec4::new(1., 0.3, 0.1, 1.);
    let materials = wear(check, tinted(&subject, tint, Forgets::Nothing));
    check.look(&shots()[0]);
    let model = (LodModel::new(asset), materials);
    let model = check.app.world_mut().spawn(model).id();
    check.wait()?;
    check.app.update();
    let before = check.read()?;

    // Swap red and blue in the shader and watch every frame until the change shows.
    add_shader(check, &SHADER, true);
    let changed = watch(check, &before, 60)?;
    ensure!(changed.is_some(), "the new shader was never used");

    check.app.world_mut().despawn(model);
    add_shader(check, &SHADER, false);
    check.app.update();
    println!("Models stay visible while a shader is compiled again.");
    Ok(())
}

fn add_shader(check: &mut Check, handle: &Handle<Shader>, swapped: bool) {
    let mut shaders = check.app.world_mut().resource_mut::<Assets<Shader>>();
    shaders.insert(handle.id(), shader(swapped)).unwrap();
}

/// Returns the first frame whose colours differ from `before`. Fails if a frame covers other
/// pixels.
fn watch(check: &mut Check, before: &Pixels, frames: usize) -> Result<Option<usize>> {
    let covered = |image: &Pixels| image.iter().filter(|p| p[0] != 0).count();
    let color = |image: &Pixels| -> Vec<u32> { image.iter().map(|p| p[8] & 0xffffff).collect() };
    let mut changed = None;
    for frame in 0..frames {
        check.app.update();
        let image = check.read()?;
        ensure!(
            covered(&image) == covered(before),
            "frame {frame}: {} pixels instead of {}",
            covered(&image),
            covered(before)
        );
        if color(&image) != color(before) {
            changed.get_or_insert(frame);
        }
    }
    Ok(changed)
}

/// A new model waits for a shader that's still loading. One that was already visible keeps its
/// old material until then.
fn late(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let asset = check.add(subject.bake(baker)?);
    let materials = wear(check, Late::on(&subject, Vec4::new(1., 0.3, 0.1, 1.)));
    check.look(&shots()[0]);
    let model = check.app.world_mut().spawn(LodModel::new(asset.clone()));
    let model = model.id();
    check.wait()?;
    check.app.update();
    let before = check.read()?;

    let mut own = check.app.world_mut().entity_mut(model);
    own.insert(materials.clone());
    ensure!(
        watch(check, &before, 10)?.is_none(),
        "the old material was dropped too soon"
    );
    let stats = check.stats();
    ensure!(
        stats.loading == 1 && stats.waiting == 0 && stats.failed == 0,
        "{stats:?}"
    );

    // Draw nothing instead of the wrong material.
    let world = check.app.world_mut();
    world.despawn(model);
    let model = world.spawn((LodModel::new(asset), materials)).id();
    for _ in 0..10 {
        check.app.update();
        let (stats, image) = (check.stats(), check.read()?);
        ensure!(stats.waiting == 1 && stats.draws == 0, "{stats:?}");
        ensure!(image.iter().all(|p| p[0] == 0), "something was drawn");
    }

    add_shader(check, &LATE, false);
    check.wait()?;
    check.app.update();
    let after = check.read()?;
    let difference = Difference::new(&before, &after);
    ensure!(
        difference.coverage == 0 && difference.material > difference.both * 9 / 10,
        "the late shader isn't used {difference:?}"
    );
    check.app.world_mut().despawn(model);
    check.app.update();
    println!("Models wait for late shaders and keep their old look meanwhile.");
    Ok(())
}

/// Materials that can't be drawn must be refused, and the log must say which and why.
fn refused(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(12, false);
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let carded = card(&mut images);
    let blank = images.add(Image {
        sampler: ImageSampler::Descriptor(ImageSamplerDescriptor::linear()),
        ..default()
    });
    let fading = "voxlets: { edges: [0.025, 0.05, 0.1] }\ndefaults: { lod: [meshlets, voxlets] }";
    let mut kept = subject.clone();
    kept.material.keep_uvs = true;
    let with = |change: &dyn Fn(&mut StandardMaterial), subject: &Subject| {
        let mut own = subject.base.clone();
        change(&mut own);
        own
    };
    let textured = with(&|m| m.base_color_texture = Some(blank.clone()), &subject);
    let bumpy = with(&|m| m.normal_map_texture = Some(blank.clone()), &subject);
    let second = with(&|m| m.base_color_channel = UvChannel::Uv1, &carded);
    let blended = with(&|m| m.alpha_mode = AlphaMode::Blend, &subject);
    let clear = with(&|m| m.specular_transmission = 0.5, &subject);
    let forward = bevy::material::OpaqueRendererMethod::Forward;
    let forward = with(&|m| m.opaque_render_method = forward, &subject);

    // The last entry is part of the expected message, or `None` if the material works.
    let cases: Vec<(&str, &Subject, &str, LodModelMaterials, Option<&str>)> = vec![
        (
            "unregistered",
            &subject,
            fading,
            wear(check, Stranger::on(&subject, Vec4::ONE)),
            Some("FadingMaterialPlugin"),
        ),
        (
            "unregistered, without voxels",
            &subject,
            "",
            wear(check, Stranger::on(&subject, Vec4::ONE)),
            None,
        ),
        (
            "without shadows",
            &subject,
            fading,
            wear(check, Ghost::on(&subject, Vec4::ONE)),
            Some("cast shadows"),
        ),
        (
            "own vertex shader",
            &subject,
            "",
            wear(check, Wave::on(&subject, Vec4::ONE)),
            Some("vertex shader"),
        ),
        (
            "vertex colours",
            &subject,
            "",
            wear(check, Rainbow::on(&subject, Vec4::ONE)),
            Some("Vertex_Color"),
        ),
        (
            "second texture coordinates",
            &carded,
            "",
            wear(check, second),
            Some("second set of texture coordinates"),
        ),
        (
            "missing texture coordinates",
            &subject,
            "",
            wear(check, textured.clone()),
            Some("without texture coordinates"),
        ),
        (
            "kept texture coordinates",
            &kept,
            "",
            wear(check, textured),
            None,
        ),
        (
            "missing tangents",
            &carded,
            "",
            wear(check, bumpy.clone()),
            Some("without tangents"),
        ),
        ("kept tangents", &kept, "", wear(check, bumpy), None),
        (
            "blended",
            &subject,
            "",
            wear(check, blended),
            Some("opaque and masked"),
        ),
        ("clear", &subject, "", wear(check, clear), Some("supported")),
        (
            "forward",
            &subject,
            "",
            wear(check, forward),
            Some("DefaultOpaqueRendererMethod"),
        ),
    ];
    for (name, subject, settings, materials, reason) in cases {
        let asset = check.add(subject.bake_with(baker, settings)?);
        Errors::take();
        let model = (LodModel::new(asset), materials);
        let model = check.app.world_mut().spawn(model).id();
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
        // The same message must not appear in every frame.
        for _ in 0..3 {
            check.app.update();
        }
        let errors = Errors::take();
        ensure!(
            stats.failed == usize::from(reason.is_some()) && errors.len() == stats.failed,
            "{name}: {stats:?} {errors:?}"
        );
        if let Some(reason) = reason {
            ensure!(
                errors[0].contains(reason) && errors[0].contains("\"Surface\""),
                "{name}: the message doesn't help, {errors:?}"
            );
            println!("  {name}: {}", errors[0]);
        }
        check.app.world_mut().despawn(model);
        check.app.update();
        check.app.update();
    }
    println!("Materials that can't be drawn this way are refused.");
    Ok(())
}

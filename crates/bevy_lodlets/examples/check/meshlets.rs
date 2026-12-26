//! Compares camera images and shadow maps from meshlets and ordinary Bevy meshes.
use super::*;
use bevy::{
    asset::RenderAssetUsages,
    camera::{CameraProjection, SubCameraView, visibility::NoFrustumCulling},
    ecs::entity_disabling::Disabled,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    light::{CascadeShadowConfig, VolumetricLight},
    mesh::{Indices, PrimitiveTopology},
    render::{
        camera::{MipBias, TemporalJitter},
        renderer::RenderQueue,
    },
};
use bevy_lodlets::SkipHiddenMeshlets;
use lodlets::{self as models, ModelConfig, ModelFile, ModelPlan, ModelScene, Placement, Surface};
use lodlets_wgpu::{GpuModel, ModelBaker};
use std::time::{Duration, Instant};

pub(crate) mod custom;
mod far;
mod hidden;
pub(crate) mod hooks;
mod joined;
mod looks;
mod quality;
mod small;
mod streamed;
mod tints;
mod voxels;

type Pixels = Vec<[u32; 16]>;

/// The name of every [`Subject`]'s material.
const NAME: &str = "Surface";

/// Defaults `solid` to `false` unless the YAML specifies a default. Opaque voxels can
/// leave holes in closed shapes and skew comparisons with the original triangles.
fn see_through(settings: &str) -> Result<ModelConfig> {
    let mut config = ModelConfig::from_yaml(settings)?;
    config.defaults.solid.get_or_insert(false);
    Ok(config)
}

/// The same triangles for Bevy and for the baker.
#[derive(Clone)]
struct Subject {
    mesh: Mesh,
    base: StandardMaterial,
    material: models::Material,
    images: Vec<models::Image>,
    placements: Vec<Mat4>,
    /// Tints in placement order. Placements beyond this list keep their original colours.
    tints: Vec<Vec3>,
    /// For flat shading, omit normals in the bake and supply face normals to Bevy.
    flat: bool,
}

impl Subject {
    fn plain(mesh: Mesh, two_sided: bool) -> Self {
        let color = Vec3::new(0.36, 0.24, 0.17);
        Self {
            mesh,
            base: StandardMaterial {
                base_color: Color::linear_rgb(color.x, color.y, color.z),
                perceptual_roughness: models::VOXEL_ROUGHNESS,
                reflectance: models::VOXEL_REFLECTANCE,
                clearcoat_perceptual_roughness: 0.,
                double_sided: two_sided,
                cull_mode: (!two_sided).then_some(w::Face::Back),
                ..default()
            },
            material: models::Material {
                name: Some(NAME.into()),
                color: color.extend(1.),
                double_sided: two_sided,
                ..default()
            },
            images: vec![],
            placements: vec![Mat4::IDENTITY],
            tints: vec![],
            flat: false,
        }
    }

    fn model(&self) -> Result<models::SourceModel> {
        let mut mesh = bake::mesh(&self.mesh, 0)?;
        if self.flat {
            mesh.vertices.iter_mut().for_each(|v| v.normal = Vec3::ZERO);
        }
        let missing = mesh.vertices.iter().any(|v| v.normal == Vec3::ZERO);
        ensure!(missing == self.flat, "some normals are missing");
        let start = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let points = mesh.vertices.iter().map(|v| v.position);
        let surface = Surface {
            name: None,
            tag: None,
            mesh_tag: None,
            material: 0,
            vertex_colors: !mesh.colors.is_empty(),
            triangles: mesh.faces.len() as u32,
            bounds: points.fold(start, |(low, high), p| (low.min(p), high.max(p))),
        };
        let placements = self.placements.iter().enumerate();
        let placements = placements.map(|(i, &transform)| Placement {
            surface: 0,
            transform,
            color: self.tints.get(i).copied(),
            node: 0,
            node_name: None,
            node_tag: None,
        });
        Ok(models::SourceModel {
            scene: ModelScene {
                materials: vec![self.material.clone()],
                surfaces: vec![surface],
                placements: placements.collect(),
            },
            meshes: vec![mesh],
            images: self.images.clone(),
            warnings: vec![],
        })
    }

    fn bake(&self, baker: &ModelBaker) -> Result<GpuModel> {
        self.bake_with(baker, "")
    }

    /// Appends `settings` as YAML after the meshlet limits and bakes the model.
    fn bake_with(&self, baker: &ModelBaker, settings: &str) -> Result<GpuModel> {
        let meshlets = "meshlets: { max_vertices: 64, max_triangles: 32, group_size: 8 }";
        let config = see_through(&format!("{meshlets}\n{settings}"))?;
        let source = baker.importer().upload(&self.model()?)?.finish()?;
        let plan = ModelPlan::new(&source.scene, &config)?;
        baker.bake(&source, &plan, &config)
    }

    /// Applies the transform to the vertices. Reverses the vertex order of mirrored
    /// triangles so Bevy still shows the same side. Applies `tint` to each vertex, using
    /// white for missing vertex colours.
    fn moved(&self, m: Mat4, tint: Option<Vec3>) -> Mesh {
        let source = bake::mesh(&self.mesh, 0).unwrap();
        let mirror = m.determinant().signum();
        let turn = Mat3::from_mat4(m).inverse().transpose();
        let mut faces = source.faces.clone();
        if mirror < 0. {
            faces.iter_mut().for_each(|f| f.swap(1, 2));
        }
        let v = || source.vertices.iter();
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::all());
        let positions: Vec<_> = v().map(|v| m.transform_point3(v.position)).collect();
        let normals: Vec<_> = v().map(|v| (turn * v.normal).normalize()).collect();
        let uvs: Vec<_> = v().map(|v| v.uv.to_array()).collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
        if self.material.normal_texture.is_some() {
            let along = |t: Vec4| m.transform_vector3(t.truncate()).normalize();
            let tangents = v().map(|v| along(v.tangent).extend(v.tangent.w * mirror).to_array());
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents.collect::<Vec<_>>());
        }
        if tint.is_some() || !source.colors.is_empty() {
            let own = |i: usize| source.colors.get(i).copied().unwrap_or(Vec3::ONE);
            let tinted = |i| (tint.unwrap_or(Vec3::ONE) * own(i)).extend(1.).to_array();
            let colors: Vec<_> = (0..source.vertices.len()).map(tinted).collect();
            mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
        }
        mesh.insert_indices(Indices::U32(faces.into_flattened()));
        mesh
    }
}

/// Halves each side of a square texture. For sRGB colours, weight each pixel by
/// opacity so transparent pixels don't tint the edges of holes.
fn half(pixels: &[[u8; 4]], side: usize, srgb: bool) -> Vec<[u8; 4]> {
    let read = |c: u8| {
        let c = Srgba::gamma_function(f32::from(c) / 255.);
        if srgb {
            c
        } else {
            Srgba::gamma_function_inverse(c)
        }
    };
    let average = |i: usize| {
        let (x, y) = (2 * (i % (side / 2)), 2 * (i / (side / 2)));
        let four = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(u, v)| pixels[x + u + (y + v) * side]);
        let weight = |p: &[u8; 4]| if srgb { f32::from(p[3]) } else { 1. };
        let total: f32 = four.iter().map(weight).sum();
        let mut out = [0; 4];
        for (k, out) in out.iter_mut().enumerate().take(3) {
            let sum: f32 = four.iter().map(|p| weight(p) * read(p[k])).sum();
            let value = if srgb {
                Srgba::gamma_function_inverse(sum / total)
            } else {
                sum / total
            };
            *out = (255. * value).round() as u8;
        }
        out[3] = (four.iter().map(|p| f32::from(p[3])).sum::<f32>() / 4.).round() as u8;
        out
    };
    (0..side * side / 4).map(average).collect()
}

/// Builds a Bevy texture with smaller copies (mip levels) for distant views.
fn picture(image: &models::Image) -> Image {
    let mut data = image.rgba.clone();
    let mut pixels = image.rgba.as_chunks::<4>().0.to_vec();
    let mut side = image.width as usize;
    while side > 1 {
        pixels = half(&pixels, side, image.srgb);
        side /= 2;
        data.extend_from_slice(pixels.as_flattened());
    }
    let mut out = Image::new(
        w::Extent3d {
            width: image.width,
            height: image.height,
            depth_or_array_layers: 1,
        },
        w::TextureDimension::D2,
        image.rgba.clone(),
        if image.srgb {
            w::TextureFormat::Rgba8UnormSrgb
        } else {
            w::TextureFormat::Rgba8Unorm
        },
        default(),
    );
    out.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::linear()
    });
    out.texture_descriptor.mip_level_count = image.width.ilog2() + 1;
    out.data = Some(data);
    out
}

fn painted(side: u32, srgb: bool, pixel: impl Fn(u32, u32) -> [u8; 4]) -> models::Image {
    let pixels = (0..side * side).flat_map(|i| pixel(i % side, i / side));
    models::Image {
        width: side,
        height: side,
        rgba: pixels.collect(),
        srgb,
    }
}

/// A bumpy ball without holes.
fn rock(detail: u32, two_sided: bool) -> Subject {
    let mut mesh = Sphere::new(0.4).mesh().ico(detail).unwrap();
    let points = mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION).unwrap();
    let bevy::mesh::VertexAttributeValues::Float32x3(points) = points else {
        unreachable!()
    };
    for p in points {
        let [x, y, z] = *p;
        let bump = 1. + 0.05 * (9. * x).sin() * (11. * y).cos() + 0.04 * (13. * z).sin();
        *p = [x * bump, y * bump, z * bump];
    }
    // Enlarge a copy before computing normals. Bevy skips tiny triangles, leaving zero normals.
    let mut large = mesh.clone().scaled_by(Vec3::splat(100.));
    large.compute_smooth_normals();
    let normals = large.remove_attribute(Mesh::ATTRIBUTE_NORMAL).unwrap();
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    Subject::plain(mesh, two_sided)
}

/// A rock with visible facets.
fn facets() -> Subject {
    let mut mesh = rock(12, false).mesh;
    mesh.duplicate_vertices();
    mesh.compute_flat_normals();
    Subject {
        flat: true,
        ..Subject::plain(mesh, false)
    }
}

/// A card with a hole and a gradient, seen from both sides.
fn card(images: &mut Assets<Image>) -> Subject {
    let paint = painted(16, true, |x, y| {
        let (u, v) = (x as f32 - 7.5, y as f32 - 7.5);
        let solid = (7. ..45.).contains(&(u * u + v * v)) || x < 2;
        [
            60 + 8 * x as u8,
            90 + 8 * y as u8,
            53,
            if solid { 255 } else { 90 },
        ]
    });
    let mut card = Subject::plain(Rectangle::new(0.9, 0.9).into(), true);
    card.base = StandardMaterial {
        base_color_texture: Some(images.add(picture(&paint))),
        alpha_mode: AlphaMode::Mask(0.75),
        ..card.base
    };
    card.material.color_texture = Some(0);
    card.material.cutoff = Some(0.75);
    card.images = vec![paint];
    card
}

/// A bumpy column whose texture repeats, with stretched, sheared and mirrored copies.
fn trunk(images: &mut Assets<Image>) -> Result<Subject> {
    let paint = painted(8, true, |x, y| {
        let c = if (x / 2 + y / 2) % 2 == 0 { 200 } else { 120 };
        [c, c / 2 + 12 * x as u8, 80, 255]
    });
    let bumps = painted(8, false, |x, y| {
        let tilt = |a: u32| (127.5 + 60. * (a as f32 * 1.6).sin()) as u8;
        [tilt(x), tilt(y), 230, 255]
    });
    let mut mesh: Mesh = Cylinder::new(0.12, 0.8).mesh().resolution(48).into();
    let uvs = mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0).unwrap();
    let bevy::mesh::VertexAttributeValues::Float32x2(uvs) = uvs else {
        unreachable!()
    };
    uvs.iter_mut().flatten().for_each(|t| *t *= 3.);
    mesh.generate_tangents()?;
    let mut trunk = Subject::plain(mesh, false);
    trunk.base = StandardMaterial {
        base_color_texture: Some(images.add(picture(&paint))),
        normal_map_texture: Some(images.add(picture(&bumps))),
        ..trunk.base
    };
    trunk.material.color_texture = Some(0);
    trunk.material.normal_texture = Some(1);
    trunk.images = vec![paint, bumps];
    let mut sheared = Mat4::from_translation(Vec3::new(0.28, 0., 0.1));
    sheared.y_axis.x = 0.2;
    trunk.placements = vec![
        Mat4::from_translation(Vec3::new(-0.3, 0., 0.)),
        sheared,
        Mat4::from_scale_rotation_translation(
            Vec3::new(-1., 0.7, 1.6),
            Quat::from_rotation_z(0.4),
            Vec3::new(0., 0.1, -0.2),
        ),
    ];
    Ok(trunk)
}

/// Camera position, projection and sampling settings for one image.
#[derive(Clone, Debug)]
struct Shot {
    name: &'static str,
    projection: Projection,
    camera: Transform,
    jitter: Vec2,
    /// Offset in mip levels. Positive values select blurrier textures.
    bias: f32,
}

fn shots() -> Vec<Shot> {
    let perspective = |near| {
        Projection::Perspective(PerspectiveProjection {
            fov: 0.7,
            near,
            ..default()
        })
    };
    let shot = |name, projection, camera: Transform, jitter| Shot {
        name,
        projection,
        camera: camera.looking_at(Vec3::ZERO, Vec3::Y),
        jitter,
        bias: 0.,
    };
    let parallel = Projection::Orthographic(OrthographicProjection {
        scaling_mode: ScalingMode::Fixed {
            width: 1.,
            height: 1.,
        },
        near: 0.01,
        far: 12.,
        ..OrthographicProjection::default_3d()
    });
    let corner = Transform::from_xyz(0.9, 0.7, 1.1);
    vec![
        shot(
            "parallel",
            parallel,
            Transform::from_xyz(0., 0., 1.5),
            Vec2::ZERO,
        ),
        shot("perspective", perspective(0.1), corner, Vec2::ZERO),
        shot("jittered", perspective(0.1), corner, Vec2::new(0.3, -0.2)),
        shot(
            "cut by the near plane",
            perspective(1.3),
            corner,
            Vec2::ZERO,
        ),
        Shot {
            bias: -1.5,
            ..shot("sharpened", perspective(0.1), corner, Vec2::ZERO)
        },
    ]
}

/// Decodes the surface normal Bevy stores for lighting.
fn unpack(word: u32) -> Vec3 {
    let flat = UVec2::new(word & 4095, (word >> 12) & 4095).as_vec2() / 4095. * 2. - 1.;
    let mut n = flat.extend(1. - flat.x.abs() - flat.y.abs());
    if n.z < 0. {
        let folded = (1. - flat.yx().abs()) * flat.map(|v| if v < 0. { -1. } else { 1. });
        n = folded.extend(n.z);
    }
    n.normalize()
}

/// Differences between two images.
#[derive(Debug, Default)]
struct Difference {
    /// Pixels that both cover.
    both: usize,
    /// Pixels that only one covers.
    coverage: usize,
    /// Pixels covered in both images whose depths differ beyond the tolerance.
    depth: usize,
    motion: usize,
    material: usize,
    normal: usize,
    shadowed: usize,
    shadow_coverage: usize,
    shadow_depth: usize,
}

impl Difference {
    fn new(a: &[[u32; 16]], b: &[[u32; 16]]) -> Self {
        let mut out = Self::default();
        for (a, b) in a.iter().zip(b) {
            let far = |k: usize, most: f32| {
                let [a, b] = [a, b].map(|p| f32::from_bits(p[k]));
                let near = (a - b).abs() <= most;
                !near
            };
            match (a[4] != 0, b[4] != 0) {
                (true, true) => {
                    out.shadowed += 1;
                    out.shadow_depth += usize::from(far(4, 1e-4));
                }
                (false, false) => {}
                _ => out.shadow_coverage += 1,
            }
            match (a[0] != 0, b[0] != 0) {
                (true, true) => out.both += 1,
                (false, false) => continue,
                _ => {
                    out.coverage += 1;
                    continue;
                }
            }
            out.depth += usize::from(far(0, 2e-5));
            out.motion += usize::from(far(1, 1e-4) || far(2, 1e-4));
            let bytes = a[8].to_le_bytes().into_iter().zip(b[8].to_le_bytes());
            let same = bytes.into_iter().all(|(a, b)| a.abs_diff(b) <= 2);
            let same = same && a[3] == b[3] && a[9..11] == b[9..11] && a[11] >> 24 == b[11] >> 24;
            out.material += usize::from(!same);

            // Compare lighting normals directly. Accept either sign for the unmodified
            // normal because Bevy keeps its direction on back faces.
            let [m, n] = [a, b].map(|p| unpack(p[11]));
            let [plain, own] = [a, b].map(|p| {
                let stored = [12, 13, 14].map(|k| f32::from_bits(p[k]));
                (2. * Vec3::from_array(stored) - 1.).normalize()
            });
            let apart = plain.distance(own).min(plain.distance(-own));
            out.normal += usize::from(m.distance(n) > 0.03 || apart > 0.02);
        }
        out
    }

    /// Allows small discrepancies at pixel edges and on surfaces viewed almost edge-on,
    /// where rounding can change the texture blur.
    fn check(&self, name: &str) -> Result<()> {
        let few = |n: usize, of: usize| n <= 2 + of / 1000;
        let blurred = 6 + self.both / 100;
        ensure!(
            self.both > 500 && self.shadowed > 200,
            "{name}: too little to compare {self:?}"
        );
        let camera = [self.coverage, self.depth, self.motion];
        let shadows = [self.shadow_coverage, self.shadow_depth];
        ensure!(
            camera.iter().all(|&n| few(n, self.both))
                && shadows.iter().all(|&n| few(n, self.shadowed))
                && self.material.max(self.normal) <= blurred,
            "{name}: differs from Bevy {self:?}"
        );
        Ok(())
    }
}

struct Check<'a> {
    app: &'a mut App,
    camera: Entity,
    probe: &'a Probe,
    device: RenderDevice,
    /// Number of drawing rounds in the last frame.
    rounds: usize,
    /// Whether to load all voxels that are wanted before each image.
    streams: bool,
}

/// Shared transform applied before capture to check motion vectors.
fn step() -> Transform {
    Transform::from_xyz(0.03, -0.02, 0.05).with_rotation(Quat::from_rotation_y(0.1))
}

impl Check<'_> {
    fn stats(&self) -> LodModelStats {
        *self.app.sub_app(RenderApp).world().resource()
    }

    fn add(&mut self, model: impl Into<LodModelAsset>) -> Handle<LodModelAsset> {
        self.app
            .world_mut()
            .resource_mut::<Assets<LodModelAsset>>()
            .add(model.into())
    }

    fn read(&self) -> Result<Pixels> {
        self.probe.raw(self.device.wgpu_device())
    }

    /// Updates until all models are ready. Returns an error on failure or after 30 seconds.
    fn wait(&mut self) -> Result<()> {
        let start = Instant::now();
        loop {
            self.app.update();
            let stats = self.stats();
            if stats.waiting == 0 && stats.loading == 0 && stats.failed == 0 {
                return Ok(());
            }
            ensure!(
                start.elapsed() < Duration::from_secs(30) && stats.failed == 0,
                "a model never appeared {stats:?}"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Updates until the voxels that cameras want have been loaded.
    fn stream(&mut self) -> Result<()> {
        let start = Instant::now();
        let mut calm = 0;
        // Reports arrive a few frames late.
        while calm < 6 {
            self.app.update();
            self.read()?;
            let stats = self.stats();
            let done = stats.streaming.jobs == 0 && stats.streaming.coarse_parts == 0;
            calm = if done { calm + 1 } else { 0 };
            ensure!(
                start.elapsed() < Duration::from_secs(30),
                "some voxels never loaded {stats:?}"
            );
        }
        Ok(())
    }

    fn look(&mut self, shot: &Shot) {
        self.app.world_mut().entity_mut(self.camera).insert((
            shot.projection.clone(),
            shot.camera,
            TemporalJitter {
                offset: shot.jitter,
            },
            MipBias(shot.bias),
        ));
    }

    /// Spawn the subjects under the supplied parent. On success the group is removed
    /// after capturing a frame with the parent in motion.
    fn film(&mut self, spawn: impl FnOnce(&mut World, Entity)) -> Result<Pixels> {
        let world = self.app.world_mut();
        let parent = world
            .spawn((Transform::default(), Visibility::Inherited))
            .id();
        spawn(world, parent);
        self.wait()?;
        if self.streams {
            self.stream()?;
        }
        self.app.update();
        *self.app.world_mut().get_mut::<Transform>(parent).unwrap() = step();
        self.app.update();
        self.rounds = self.stats().rounds;
        let image = self.read()?;
        self.app.world_mut().despawn(parent);
        self.app.update();
        Ok(image)
    }

    fn models(
        &mut self,
        asset: &Handle<LodModelAsset>,
        poses: &[Transform],
        error_scale: f32,
    ) -> Result<Pixels> {
        self.film(|world, parent| {
            for &pose in poses {
                let mut model = LodModel::new(asset.clone());
                model.error_scale = error_scale;
                world.spawn((model, pose, ChildOf(parent)));
            }
        })
    }

    fn reference(&mut self, subject: &Subject, poses: &[Transform]) -> Result<Pixels> {
        self.film(|world, parent| {
            let material = world
                .resource_mut::<Assets<StandardMaterial>>()
                .add(subject.base.clone());
            for pose in poses {
                for (i, &placement) in subject.placements.iter().enumerate() {
                    let tint = subject.tints.get(i).copied();
                    let mesh = subject.moved(pose.to_matrix() * placement, tint);
                    let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
                    let material = MeshMaterial3d(material.clone());
                    world.spawn((Mesh3d(mesh), material, NoFrustumCulling, ChildOf(parent)));
                }
            }
        })
    }

    fn compare(
        &mut self,
        name: &str,
        subject: &Subject,
        asset: &Handle<LodModelAsset>,
        poses: &[Transform],
    ) -> Result<Pixels> {
        let expected = self.reference(subject, poses)?;
        let image = self.models(asset, poses, 0.)?;
        let difference = Difference::new(&expected, &image);
        println!("  {name}: {difference:?}");
        difference.check(name)?;
        Ok(image)
    }
}

/// A repeatable sequence of numbers from 0 to 1.
fn random(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    (*state >> 8) as f32 / (1 << 24) as f32
}

pub(super) fn verify(app: &mut App, camera: Entity, probe: &Probe) -> Result<()> {
    let world = app.world();
    let device = world.resource::<RenderDevice>().clone();
    let queue = app.sub_app(RenderApp).world().resource::<RenderQueue>();
    let baker = ModelBaker::new(device.wgpu_device(), queue)?;
    // Skipping hidden meshlets must not change anything below.
    let world = app.world_mut();
    world.entity_mut(camera).insert(SkipHiddenMeshlets);
    let mut check = Check {
        app,
        camera,
        probe,
        device,
        rounds: 0,
        streams: false,
    };

    type Part = fn(&mut Check, &ModelBaker) -> Result<()>;
    let parts: [(&str, Part); 14] = [
        ("surfaces", surfaces),
        ("voxels", voxels::verify),
        ("looks", looks::verify),
        ("custom", custom::verify),
        ("tints", tints::verify),
        ("joined", joined::verify),
        ("streamed", streamed::verify),
        ("small", small::verify),
        ("far", far::verify),
        ("quality", quality::verify),
        ("hidden", hidden::verify),
        ("moves", hooks::moves),
        ("colors", hooks::colors),
        ("reload", lifecycle),
    ];
    for (name, part) in parts {
        if wanted(name) {
            part(&mut check, &baker)?;
        }
    }

    let stats = check.stats();
    ensure!(stats.missed == 0, "meshlets went missing {stats:?}");
    Ok(())
}

/// Compare direct GPU bakes and saved models for each material and camera setup.
fn surfaces(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [
        ("rock", rock(12, false)),
        ("card", card(&mut images)),
        ("trunk", trunk(&mut images)?),
        ("facets", facets()),
    ];
    for (name, subject) in &subjects {
        let model = subject.bake(baker)?;
        let bytes = baker.read(&model, [7; 16])?.to_bytes()?;
        let direct = check.add(model);
        let loaded = check.add(ModelFile::from_bytes(&bytes)?);
        for shot in shots() {
            check.look(&shot);
            let mirrored = Transform::from_scale(Vec3::new(1., -0.8, 0.9));
            let behind = Transform::from_rotation(Quat::from_rotation_y(2.8));
            for (pose, turned) in [
                (Transform::IDENTITY, ""),
                (mirrored, ", mirrored"),
                (behind, ", from behind"),
            ] {
                let title = format!("{name}, {}{turned}", shot.name);
                let image = check.compare(&title, subject, &direct, &[pose])?;
                let again = check.models(&loaded, &[pose], 0.)?;
                let apart = image.iter().zip(&again).filter(|(a, b)| a != b);
                let apart: Vec<_> = apart.collect();
                ensure!(
                    alike(&image, &again),
                    "{title}: the file looks different at {} pixels, {:x?}",
                    apart.len(),
                    apart[0]
                );
            }
        }
    }
    println!("Meshlets match Bevy's meshes in the camera and in shadows.");

    counts(check, baker)?;
    turned(check, baker)?;
    zoom(check, baker)?;
    stretched(check, baker)?;
    crowd(check, baker)?;
    casters(check, baker)
}

/// The GPU's meshlet count must match a separate check of every meshlet.
fn counts(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    // Keep a two-sided rock in view so back faces also count.
    let model = rock(24, true).bake(baker)?;
    let hierarchy = model.lods[0].meshlets.hierarchy.clone();
    let asset = check.add(model);
    let entity = check.app.world_mut().spawn(LodModel::new(asset)).id();

    // Close enough for some groups' spheres to reach past the near plane.
    let (fov, near) = (1.2, 0.3);
    let close = Shot {
        name: "close",
        projection: Projection::Perspective(PerspectiveProjection {
            fov,
            near,
            ..default()
        }),
        camera: Transform::from_xyz(0., 0., 1.).looking_at(Vec3::ZERO, Vec3::Y),
        ..shots().remove(1)
    };
    let eye = close.camera.translation;
    for (shot, perspective) in [(shots().remove(0), false), (close, true)] {
        check.look(&shot);
        check.wait()?;
        let mut seen = vec![];
        for pixels in [0., 0.03, 0.1, 0.4, 1.5, 6., 1000., f32::INFINITY] {
            let world = check.app.world_mut();
            world.get_mut::<LodModel>(entity).unwrap().error_scale = pixels;
            for _ in 0..3 {
                check.app.update();
                check.read()?;
            }
            let fine = |g: u32| {
                let Some(group) = hierarchy.groups.get(g as usize) else {
                    return true;
                };
                // Pixels per unit at the nearest point of the group.
                let mut scale = SIDE as f32;
                if perspective {
                    let [x, y, z, radius] = group.sphere;
                    let apart = eye.distance(Vec3::new(x, y, z)) - radius;
                    scale *= 0.5 / (0.5 * fov).tan() / apart.max(near);
                }
                group.error < 1e30 && group.error * scale <= pixels
            };
            let meshlets = hierarchy.meshlets.iter();
            let expected = meshlets
                .filter(|m| fine(m.source) && !fine(m.group))
                .count() as u64;
            let stats = check.stats();
            // Include selected meshlets hidden by the front of the rock.
            ensure!(
                stats.camera_meshlets + stats.hidden_meshlets == expected && stats.missed == 0,
                "{}: picked the wrong meshlets at {pixels} pixels, expected {expected} {stats:?}",
                shot.name
            );
            seen.push(expected);
        }
        ensure!(
            seen.is_sorted_by(|a, b| a >= b) && seen[0] > 20 * seen[6],
            "{}: detail hardly changed {seen:?}",
            shot.name
        );
        println!(
            "The GPU picks the same meshlets as testing every one, {}: {seen:?}.",
            shot.name
        );
    }
    check.app.world_mut().despawn(entity);
    Ok(())
}

/// Checks for gaps and stray triangles, allowing edges to move by one pixel.
/// Skip the border because geometry can move into view from outside the image.
fn even(expected: &Pixels, image: &Pixels, name: &str) -> Result<()> {
    let covered = |image: &Pixels, x: u32, y: u32| image[(x + y * SIDE) as usize][0] != 0;
    for y in 2..SIDE - 2 {
        for x in 2..SIDE - 2 {
            let first = covered(expected, x, y);
            let mut near = (y - 2..=y + 2).flat_map(|v| (x - 2..=x + 2).map(move |u| (u, v)));
            ensure!(
                !near.all(|(u, v)| covered(expected, u, v) == first)
                    || covered(image, x, y) == first,
                "{name}: a gap or a stray triangle at {x}, {y}"
            );
        }
    }
    Ok(())
}

/// Checks for missing triangles when a rock is stretched unevenly and viewed from
/// different angles.
fn stretched(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut subject = rock(32, false);
    let mut state = 11;
    let mut vector = |most: f32| {
        Vec3::from_array(std::array::from_fn(|_| {
            most * (2. * random(&mut state) - 1.)
        }))
    };
    let shot = shots().remove(1);
    check.look(&shot);
    for ratio in [5., 6., 6.5, 7., 7.5, 7.9, 9.] {
        for size in [Vec3::new(ratio, 1., 1.), Vec3::new(ratio, ratio, 1.)] {
            // Isolate one copy so a gap between copies cannot look like a missing triangle.
            subject.placements = vec![Mat4::from_scale(size / ratio)];
            let asset = check.add(subject.bake(baker)?);
            for _ in 0..8 {
                let turn = Quat::from_scaled_axis(vector(3.));
                let pose = [Transform::from_rotation(turn)];
                let expected = check.reference(&subject, &pose)?;
                let image = check.models(&asset, &pose, 1.)?;
                even(&expected, &image, &format!("stretched {ratio} times"))?;
            }
        }
    }
    println!("Stretched copies keep every meshlet.");
    Ok(())
}

/// A perspective view whose image is then turned or mirrored.
#[derive(Clone, Debug)]
struct Turned(PerspectiveProjection, Mat4);

impl CameraProjection for Turned {
    fn get_clip_from_view(&self) -> Mat4 {
        self.1 * self.0.get_clip_from_view()
    }
    fn get_clip_from_view_for_sub(&self, view: &SubCameraView) -> Mat4 {
        self.1 * self.0.get_clip_from_view_for_sub(view)
    }
    fn update(&mut self, width: f32, height: f32) {
        self.0.update(width, height);
    }
    fn far(&self) -> f32 {
        self.0.far()
    }
    fn get_frustum_corners(&self, near: f32, far: f32) -> [Vec3A; 8] {
        self.0.get_frustum_corners(near, far)
    }
}

/// Rotating or mirroring the projection should preserve the image under the same transform.
fn turned(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let asset = check.add(rock(12, false).bake(baker)?);
    let mut shot = shots().remove(1);
    let Projection::Perspective(plain) = shot.projection.clone() else {
        unreachable!()
    };
    check.look(&shot);
    let poses = [Transform::IDENTITY];
    let expected = check.models(&asset, &poses, 0.5)?;
    let last = SIDE - 1;
    type Place = fn(u32, u32, u32) -> (u32, u32);
    let cases: [(&str, Mat4, Place); 2] = [
        (
            "mirrored",
            Mat4::from_scale(Vec3::new(-1., 1., 1.)),
            |x, y, last| (last - x, y),
        ),
        (
            "turned",
            Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2),
            // A quarter turn against the clock takes the right edge to the top.
            |x, y, last| (y, last - x),
        ),
    ];
    for (name, turn, place) in cases {
        shot.projection = Projection::custom(Turned(plain.clone(), turn));
        check.look(&shot);
        let image = check.models(&asset, &poses, 0.5)?;
        let (mut both, mut other) = (0, 0);
        for (i, a) in expected.iter().enumerate() {
            let (x, y) = place(i as u32 % SIDE, i as u32 / SIDE, last);
            let b = image[(x + y * SIDE) as usize];
            let [a, b] = [a[0], b[0]].map(f32::from_bits);
            both += usize::from(a != 0. && b != 0.);
            let near = (a - b).abs() < 1e-5;
            other += usize::from(!near);
        }
        ensure!(
            both > 1000 && other <= 2 + both / 1000,
            "a {name} view differs in {other} of {both} pixels"
        );
    }
    println!("Mirrored and turned views show the same surface.");
    Ok(())
}

/// Changing detail must never open a gap.
fn zoom(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let subject = rock(32, false);
    let asset = check.add(subject.bake(baker)?);
    let mut shot = shots().remove(1);
    let (mut most, mut least) = (0, u64::MAX);
    for step in 0..24 {
        shot.camera.translation = Vec3::new(0.5, 0.3, 0.9).normalize() * 1.09f32.powi(step);
        shot.camera.look_at(Vec3::ZERO, Vec3::Y);
        check.look(&shot);
        let expected = check.reference(&subject, &[Transform::IDENTITY])?;
        let image = check.models(&asset, &[Transform::IDENTITY], 1.)?;
        let stats = check.stats();
        most = most.max(stats.camera_meshlets);
        least = least.min(stats.camera_meshlets);
        even(&expected, &image, &format!("step {step}"))?;
    }
    ensure!(most > 4 * least, "detail hardly changed: {most} to {least}");
    println!("Zooming out goes from {most} to {least} meshlets without a gap.");
    Ok(())
}

/// Allows up to four differing pixels because either triangle can win a depth tie.
fn alike(a: &Pixels, b: &Pixels) -> bool {
    // Depth, motion and shadows must still match exactly.
    let pairs = a.iter().zip(b);
    pairs.clone().all(|(a, b)| a[..6] == b[..6]) && pairs.filter(|(a, b)| a != b).count() <= 4
}

/// Compares large and small draw lists for a crowd of rotated and stretched objects.
fn crowd(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subject = trunk(&mut images)?;
    let asset = check.add(subject.bake(baker)?);
    let mut state = 5;
    let mut vector = |low: f32, high: f32| {
        Vec3::from_array(std::array::from_fn(|_| {
            low + (high - low) * random(&mut state)
        }))
    };
    let poses: Vec<_> = (0..60)
        .map(|_| {
            let sign = vector(-1., 1.).signum();
            Transform {
                translation: vector(-1.2, 1.2),
                rotation: Quat::from_scaled_axis(vector(-3., 3.)),
                scale: vector(0.2, 0.9) * sign,
            }
        })
        .collect();
    for shot in shots() {
        check.look(&shot);
        let title = format!("crowd, {}", shot.name);
        let whole = check.compare(&title, &subject, &asset, &poses)?;
        let simple = check.models(&asset, &poses, 1.)?;
        ensure!(check.rounds == 1, "{title}: the lists are too short");
        for bytes in [1 << 14, 1] {
            let limit = LodModelSettings {
                list_bytes: bytes,
                ..default()
            };
            check.app.insert_resource(limit);
            for (pixels, whole) in [(0., &whole), (1., &simple)] {
                let image = check.models(&asset, &poses, pixels)?;
                ensure!(
                    alike(&image, whole) && check.rounds > 1,
                    "{title}: {} rounds changed the image",
                    check.rounds
                );
            }
            check.app.insert_resource(LodModelSettings::default());
        }
    }
    println!("Stretched and mirrored objects match, and tiny lists give the same images.");
    Ok(())
}

/// Off-camera objects must still cast visible shadows.
fn casters(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let light = Vec3::new(0.5, 0.5, 1.).normalize();
    let mut images = check.app.world_mut().resource_mut::<Assets<Image>>();
    let subjects = [("rock", rock(8, false)), ("card", card(&mut images))];
    for (name, subject) in &subjects {
        let asset = check.add(subject.bake(baker)?);
        for shot in &shots()[..2] {
            check.look(shot);
            for distance in [4., 9., 30., 200.] {
                // Place the caster between the light and the visible surface.
                let end = Mat4::from_translation(light * distance);
                let pose = [Transform::from_matrix(step().to_matrix().inverse() * end)];
                let expected = check.reference(subject, &pose)?;
                let image = check.models(&asset, &pose, 0.)?;
                let difference = Difference::new(&expected, &image);
                let few = 6 + difference.shadowed / 250;
                ensure!(
                    difference.shadowed > 100
                        && difference.shadow_coverage <= few
                        && difference.shadow_depth <= few,
                    "{name} at {distance}, {}: wrong shadow {difference:?}",
                    shot.name
                );
            }
        }
    }
    println!("Objects outside the view and in front of the light's near plane cast shadows.");
    Ok(())
}

/// Checks that replacing or removing an asset updates both the image and the shadows.
fn lifecycle(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    check.look(&shots()[0]);
    let small = rock(6, false).bake(baker)?;
    let large = rock(12, true).bake(baker)?;
    let entity = check.app.world_mut().spawn_empty().id();
    let mut first: Option<Pixels> = None;
    for _ in 0..4 {
        let asset = check.add(small.clone());
        let model = LodModel::new(asset.clone());
        check.app.world_mut().entity_mut(entity).insert(model);
        check.wait()?;
        check.app.update();
        let image = check.read()?;
        ensure!(image.iter().any(|p| p[0] != 0) && image.iter().any(|p| p[4] != 0));
        ensure!(*first.get_or_insert_with(|| image.clone()) == image);

        // Each of these takes the entity away and brings it back. None changes its model.
        for name in ["disabled", "hidden", "without a transform"] {
            let mut own = check.app.world_mut().entity_mut(entity);
            match name {
                "disabled" => own.insert(Disabled),
                "hidden" => own.insert(Visibility::Hidden),
                _ => own.remove::<GlobalTransform>(),
            };
            check.app.update();
            let empty = check.read()?.iter().all(|p| p[0] == 0 && p[4] == 0);
            ensure!(empty, "a model that is {name} was drawn");
            let mut own = check.app.world_mut().entity_mut(entity);
            match name {
                "disabled" => own.remove::<Disabled>(),
                "hidden" => own.insert(Visibility::Inherited),
                _ => own.insert(GlobalTransform::IDENTITY),
            };
            // New objects choose their voxels again.
            check.wait()?;
            check.app.update();
            ensure!(
                check.read()? == image,
                "a model that was {name} is different"
            );
        }
        // Losing the model and getting it back in the same frame changes nothing.
        let mut own = check.app.world_mut().entity_mut(entity);
        let model = own.take::<LodModel>().expect("the entity has a model");
        own.insert(model);
        check.app.update();
        ensure!(check.read()? == image);

        // Replace it under the same handle.
        let world = check.app.world_mut();
        world
            .resource_mut::<Assets<LodModelAsset>>()
            .insert(asset.id(), large.clone().into())?;
        check.wait()?;
        check.app.update();
        ensure!(check.read()? != image, "the old model stayed");

        // Keep the entity. It should wait for the missing asset without drawing.
        let world = check.app.world_mut();
        world
            .resource_mut::<Assets<LodModelAsset>>()
            .remove(asset.id());
        check.app.update();
        let stats = check.stats();
        ensure!(stats.waiting == 1 && stats.draws == 0, "{stats:?}");
        ensure!(check.read()?.iter().all(|p| p[0] == 0 && p[4] == 0));
    }
    check.app.world_mut().despawn(entity);
    check
        .app
        .world_mut()
        .run_system_cached(|mut assets: ResMut<Assets<LodModelAsset>>| {
            let ids: Vec<_> = assets.ids().collect();
            ids.into_iter().for_each(|id| {
                assets.remove(id);
            });
        })?;
    check.app.update();
    let stats = check.stats();
    ensure!(
        stats.ready == 0 && stats.loading == 0 && stats.waiting == 0,
        "models stayed after they were removed {stats:?}"
    );
    println!("Models load, change and disappear cleanly.");
    Ok(())
}

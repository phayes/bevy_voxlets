use super::*;

use bevy::core_pipeline::prepass::{
    DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass,
};

/// Spawn a 3D camera with the prepasses LODlets uses. Add a transform to position it.
/// The camera also draws ordinary Bevy meshes.
pub fn lodlets_camera() -> impl Bundle {
    (
        Camera3d::default(),
        Msaa::Off,
        DepthPrepass,
        NormalPrepass,
        MotionVectorPrepass,
        DeferredPrepass,
    )
}

pub(super) type CameraData = (
    &'static ExtractedView,
    Option<&'static TemporalJitter>,
    &'static ViewUniformOffset,
    &'static ViewDepthStencilTexture,
    Option<&'static ViewPrepassTextures>,
    Option<&'static PreviousViewUniformOffset>,
    Option<&'static ViewLightEntities>,
    &'static Msaa,
    Option<&'static MainPassResolutionOverride>,
    Option<&'static MipBias>,
    (
        Has<SkipHiddenMeshlets>,
        Has<ShowRepresentations>,
        Has<MatteMeshlets>,
        Option<&'static CameraQuality>,
    ),
);

/// Builds the view used to choose detail. Pass the viewport origin and size in pixels
/// and the frame number used for sampling.
pub(super) fn describe(
    view: &ExtractedView,
    viewport: UVec4,
    jitter: Option<&TemporalJitter>,
    shadow: bool,
    sampling: LodSampling,
    frame: u32,
) -> FrameView {
    let mut clip_from_view = view.clip_from_view;
    if let Some(jitter) = jitter {
        jitter.jitter_projection(&mut clip_from_view, viewport.zw().as_vec2());
    }
    let world_from_view = view.world_from_view.to_matrix().as_dmat4();
    let view_from_world = world_from_view.inverse();
    let steady = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * view_from_world.as_mat4());
    FrameView {
        id: view_id(&view.retained_view_entity),
        camera: draw::Camera {
            view_from_world,
            clip_from_view,
            clip_from_world: steady,
            viewport,
            shadow,
        },
        detail: 1.,
        pattern: match sampling.resolve(jitter.is_some()) {
            _ if shadow => Pattern::Object,
            LodSampling::Temporal => Pattern::Frame(frame),
            LodSampling::Screen => Pattern::Frame(0),
            LodSampling::Instance | LodSampling::Auto => Pattern::Object,
        },
    }
}

#[test]
fn camera_bundle_enables_the_required_prepasses() {
    let mut world = World::new();
    let camera = world.spawn(lodlets_camera());
    assert!(camera.contains::<Camera3d>());
    assert_eq!(camera.get::<Msaa>(), Some(&Msaa::Off));
    assert!(camera.contains::<DepthPrepass>());
    assert!(camera.contains::<NormalPrepass>());
    assert!(camera.contains::<MotionVectorPrepass>());
    assert!(camera.contains::<DeferredPrepass>());
}

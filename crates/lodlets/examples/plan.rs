//! Author, plan and bake a card without a GPU or an importer.
use glam::{
    DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};
use lodlets::{
    Camera, FrameView, HandoffMode, Material, Mesh, ModelConfig, ModelPlan, Placement, SourceModel,
    Surface, Use, Vertex, ViewId,
    bake::{Profile, Settings},
    handoff::{Eye, Finest, Handoff, Resident},
    rules::{ALL, UNDECIDED},
};

fn main() -> anyhow::Result<()> {
    let mut model = SourceModel::default();
    let mesh = Mesh {
        vertices: [Vec3::ZERO, Vec3::X, Vec3::Y].map(Vertex::at).to_vec(),
        faces: vec![[0, 1, 2]],
        colors: vec![],
        material: 0,
    };
    model.scene.materials.push(Material {
        double_sided: true,
        ..Default::default()
    });
    model.scene.surfaces.push(Surface {
        name: Some("card".into()),
        material: 0,
        triangles: 1,
        bounds: lodlets::model::bounds(&mesh),
        vertex_colors: false,
        tag: None,
        mesh_tag: None,
    });
    model.scene.placements.push(Placement {
        surface: 0,
        transform: Mat4::IDENTITY,
        color: None,
        node: 0,
        node_name: None,
        node_tag: None,
    });
    model.meshes.push(mesh);
    let mut config = ModelConfig::default();
    config.defaults.lod = Some(Use::Both.into());
    config.voxlets.edges = vec![0.125, 0.25];
    let plan = ModelPlan::new(&model.scene, &config)?;
    print!("{}", plan.describe(&model.scene));
    let part = &plan.parts[0];
    let source = part.source(&model, &config)?.prepare()?;
    let data = source.bake(
        config.edges(None),
        Settings {
            fit: part.policy.fit,
            ..Default::default()
        },
    )?;
    let (low, high) = Profile::new(&data)
        .occupied_bounds(0)
        .expect("card has occupied cells");
    let edge = data.levels()[0].grid().edge;
    println!(
        "{} levels, {} occupied cells at finest level",
        data.levels().len(),
        data.levels()[0].occupied()
    );
    let levels = Resident {
        id: 1,
        parts: vec![Some(Finest {
            edge,
            low,
            high,
            switch: part.policy.switch,
        })],
    };
    let handoff = Handoff::new(&plan.parts, &levels);
    let lens = perspective_infinite_reverse(std::f32::consts::FRAC_PI_2, 1., 0.1);
    let center = DVec3::new(0.5, 0.5, 0.);
    for (distance, expected) in [(16., 0), (32., UNDECIDED), (64., ALL)] {
        let view = look_at_mat4(center + DVec3::Z * distance, center, DVec3::Y);
        let camera = Camera::new(view, lens, UVec2::splat(512));
        let eye = Eye::new(&FrameView::new(ViewId([0; 3]), camera), (1., 1.), [0; 2]);
        let decision = handoff.decide(Mat4::IDENTITY, HandoffMode::Auto, &eye)[0];
        assert_eq!(decision, expected);
        let draws = match decision {
            0 => "triangles",
            ALL => "voxels",
            UNDECIDED => "transition",
            _ => unreachable!(),
        };
        println!("{distance:>4} units  {draws}");
    }
    Ok(())
}

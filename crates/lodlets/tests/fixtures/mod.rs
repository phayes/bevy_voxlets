use super::*;

pub fn quad(z: f32, mat: usize) -> Mesh {
    Mesh {
        vertices: [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]
            .map(|uv| Vertex {
                position: uv.extend(z),
                uv,
                normal: Vec3::Z,
                tangent: Vec4::new(1., 0., 0., 1.),
            })
            .to_vec(),
        colors: vec![],
        faces: vec![[0, 1, 2], [0, 2, 3]],
        material: mat,
    }
}

pub fn cards(behind: bool, filtered: bool) -> Source {
    let m = Material {
        width: 2,
        height: 1,
        texels: vec![
            Texel::new(Vec4::new(1., 0., 1., 0.45), Vec3::X),
            Texel::new(Vec4::new(0., 1., 0., 1.), Vec3::Z),
        ],
        cutoff: 0.5,
        bilinear: filtered,
        double_sided: true,
        wrap: [Wrap::Clamp; 2],
    };
    let mut placements = vec![Placement {
        mesh: 0,
        transform: Mat4::IDENTITY,
        color: None,
    }];
    if behind {
        placements.push(Placement {
            mesh: 1,
            transform: Mat4::IDENTITY,
            color: None,
        });
    }
    Source {
        meshes: vec![quad(0.25, 0), quad(0.75, 1)],
        placements,
        materials: vec![m, Material::opaque(Vec3::Y)],
    }
}

pub fn grid() -> Grid {
    Grid {
        lower: Vec3::ZERO,
        edge: 1.,
        dims: UVec3::splat(4),
    }
}

pub fn settings() -> Settings {
    Settings {
        fit: Fit::Directional,
        ..Default::default()
    }
}

/// Returns numbers from 0 to 1 that are the same in every run.
/// Maps a transparent, red, green and blue strip onto a card. The left edge starts at
/// `start` and the card spans `tiles` texture widths.
pub fn strip(wrap: Wrap, start: f32, tiles: f32) -> Source {
    let mut card = quad(0.5, 0);
    for v in &mut card.vertices {
        v.uv.x = start + tiles * v.uv.x;
    }
    let texels = [
        [0., 0., 0., 0.],
        [1., 0., 0., 1.],
        [0., 1., 0., 1.],
        [0., 0., 1., 1.],
    ]
    .map(|c| Texel::new(c.into(), Vec3::ZERO));
    Source::single(
        card.vertices,
        card.faces,
        Material {
            width: 4,
            height: 1,
            texels: texels.to_vec(),
            cutoff: 0.5,
            bilinear: false,
            double_sided: true,
            wrap: [wrap, Wrap::Clamp],
        },
    )
}

/// Reads eight colours from left to right, with `None` for holes.
pub fn colors(level: &Level) -> [Option<u32>; 8] {
    std::array::from_fn(|x| {
        let cell = UVec3::new(x as u32, 4, 3);
        level.record(cell).map(|r| r[0] & 0xffffff)
    })
}

/// Aligns one cell with each pixel when the strip repeats twice.
pub fn eighths() -> Grid {
    Grid {
        lower: Vec3::Z * 0.03,
        edge: 0.125,
        dims: UVec3::splat(12),
    }
}

/// A green card hides the red card from +Z. From below, red should only appear
/// when `transform` turns its front face down.
pub fn covered(transform: Mat4) -> Source {
    let mut red = Material::opaque(Vec3::X);
    red.double_sided = false;
    let card = |mesh, transform| Placement {
        mesh,
        transform,
        color: None,
    };
    Source {
        meshes: vec![quad(0., 0), quad(0.75, 1)],
        placements: vec![
            card(0, Mat4::from_translation(Vec3::Z * 0.5) * transform),
            card(1, Mat4::IDENTITY),
        ],
        materials: vec![red, Material::opaque(Vec3::Y)],
    }
}

/// Pairs each transform with whether the red face points down.
pub fn turned() -> [(Mat4, bool); 3] {
    let mirrored = Mat4::from_translation(Vec3::X) * Mat4::from_scale(Vec3::new(-1., 1., 1.));
    [
        (Mat4::IDENTITY, false),
        (mirrored, false),
        (Mat4::from_scale(Vec3::new(1., 1., -1.)), true),
    ]
}

pub fn check_sides(level: &Level, turned: bool) {
    let color = level.record(UVec3::ZERO).unwrap()[0] & 0xffffff;
    assert_eq!(color != 0xff00, turned, "{color:06x}");
}

pub fn recipe() -> (BakeOptions, BakeTags) {
    let options = BakeOptions {
        edges: vec![0.25, 0.5],
        defaults: TagOptions {
            include: Some(false),
            fit: Some(Fit::Scalar),
        },
        tags: [
            (
                "scrim".into(),
                TagOptions {
                    include: Some(true),
                    fit: Some(Fit::Directional),
                },
            ),
            (
                "post".into(),
                TagOptions {
                    include: Some(true),
                    fit: None,
                },
            ),
        ]
        .into(),
        ..BakeOptions::default()
    };
    let tags = BakeTags {
        materials: [(0, "scrim".into()), (1, "post".into())].into(),
        ..BakeTags::default()
    };
    (options, tags)
}

/// Places a small card first so the sheet's tree starts at a nonzero index.
/// Split the 80,000-triangle sheet across meshes to change the trees without changing its shape.
pub fn sheet(pieces: usize) -> Source {
    waves(200, pieces)
}

/// Builds a wavy sheet with `side` squares per edge. It needs at least 1,300 triangles
/// and a positive `pieces` count no larger than the triangle count.
pub fn waves(side: u32, pieces: usize) -> Source {
    let vertices: Vec<_> = (0..=side)
        .flat_map(|y| (0..=side).map(move |x| Vec2::new(x as f32, y as f32) / side as f32))
        .map(|p| Vertex::at(p.extend(0.3 + 0.1 * (9. * p.x).sin() * (7. * p.y).cos())))
        .collect();
    let mut faces: Vec<_> = (0..side * side)
        .flat_map(|i| {
            let a = i / side * (side + 1) + i % side;
            let b = a + side + 1;
            [[a, a + 1, b + 1], [a, b + 1, b]]
        })
        .collect();
    // Repeat a triangle across a sorting block boundary to test equal keys.
    faces[1000..1300].fill([0, side, side * (side + 1)]);
    let mut meshes = vec![quad(0.75, 0)];
    meshes.extend(faces.chunks(faces.len() / pieces).map(|part| Mesh {
        vertices: vertices.clone(),
        colors: vec![],
        faces: part.to_vec(),
        material: 0,
    }));
    Source {
        placements: (0..meshes.len())
            .map(|mesh| Placement {
                mesh,
                transform: Mat4::IDENTITY,
                color: None,
            })
            .collect(),
        meshes,
        materials: vec![Material::opaque(Vec3::Y)],
    }
}

pub const NONE: Option<u32> = None;

pub const RED: Option<u32> = Some(0xff);

pub const GREEN: Option<u32> = Some(0xff00);

pub const BLUE: Option<u32> = Some(0xff0000);

pub const WRAPPED: [(Wrap, f32, [Option<u32>; 8]); 5] = [
    (
        Wrap::Repeat,
        0.,
        [NONE, RED, GREEN, BLUE, NONE, RED, GREEN, BLUE],
    ),
    (
        Wrap::Repeat,
        -1.25,
        [BLUE, NONE, RED, GREEN, BLUE, NONE, RED, GREEN],
    ),
    (
        Wrap::Mirror,
        0.,
        [NONE, RED, GREEN, BLUE, BLUE, GREEN, RED, NONE],
    ),
    (
        Wrap::Mirror,
        -1.,
        [BLUE, GREEN, RED, NONE, NONE, RED, GREEN, BLUE],
    ),
    (
        Wrap::Clamp,
        0.25,
        [RED, GREEN, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE],
    ),
];

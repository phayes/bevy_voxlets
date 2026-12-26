mod fixtures;
use fixtures::*;
use glam::{Mat4, UVec3, Vec2, Vec3, Vec4};
use lodlets::bake::*;

#[test]
fn similar_parts_keep_different_solid_voxels() {
    // Bake the same leaves in two places.
    let mut source = leaves();
    let baked = [Vec3::ZERO, Vec3::X].map(|at| {
        source.placements[0].transform = Mat4::from_translation(at);
        let source = source.prepare().unwrap();
        let grid = source.grid(1. / 16.).unwrap();
        [false, true].map(|solid| {
            let settings = Settings {
                solid,
                ..settings()
            };
            source.cpu_level(grid, settings).unwrap()
        })
    });
    let [[near, solid_near], [far, solid_far]] = &baked;
    assert_eq!(near.grid().dims, far.grid().dims);

    // Without solid voxels, nearly every voxel appears in both.
    let differ = |a: &Level, b: &Level| {
        let [a, b] = [a, b].map(|level| level.occupied_cells());
        let a: std::collections::HashSet<_> = a.into_iter().collect();
        let b: std::collections::HashSet<_> = b.into_iter().collect();
        a.symmetric_difference(&b).count() as f32 / a.union(&b).count() as f32
    };
    let (before, after) = (differ(near, far), differ(solid_near, solid_far));
    eprintln!("{before} of the voxels differ, and {after} of the solid ones");
    assert!(before < 0.01);
    assert!(after > 0.2);
}

#[test]
fn solid_voxels_block_about_as_much_light() {
    let source = leaves().prepare().unwrap();
    let grid = source.grid(1. / 16.).unwrap();

    for fit in [Fit::Scalar, Fit::Directional] {
        let bake = |solid| {
            let settings = Settings {
                fit,
                solid,
                ..settings()
            };
            source.cpu_level(grid, settings).unwrap()
        };
        let [translucent, solid] = [false, true].map(bake);

        // The voxels that remain keep their colour and shape, and no light gets through them.
        for cell in solid.occupied_cells() {
            let [old, new] = [&translucent, &solid].map(|l| &l.record(cell).unwrap()[..4]);
            assert_eq!(old, new);
            assert!(solid.rate(cell, Vec3::X) * grid.edge > 500.);
        }
        assert!(solid.occupied() < translucent.occupied());

        // Follow random rays through the cube in short steps.
        let mut next = random();
        let mut blocked = [0.; 2];
        let count = 2000;
        for _ in 0..count {
            let mut point = || Vec3::from_array(std::array::from_fn(|_| next()));
            let (middle, along) = (point(), (point() - 0.5).normalize());
            let depths = [&translucent, &solid].map(|level| {
                let depth = |i: i32| {
                    let at = middle + along * (i as f32 * grid.edge / 8.);
                    let cell = ((at - grid.lower) / grid.edge).floor();
                    let inside = cell.cmpge(Vec3::ZERO).all();
                    match inside && cell.cmplt(grid.dims.as_vec3()).all() {
                        true => level.rate(cell.as_uvec3(), along) * grid.edge / 8.,
                        false => 0.,
                    }
                };
                (-240..240).map(depth).sum::<f32>()
            });
            for (sum, depth) in blocked.iter_mut().zip(depths) {
                *sum += (1. - (-depth).exp()) / count as f32;
            }
        }
        let [translucent, solid] = blocked;
        eprintln!("{fit:?}: translucent voxels block {translucent}, solid ones {solid}");
        assert!((0.2..0.8).contains(&translucent));
        assert!((0.75..1.).contains(&(solid / translucent)));
    }
}

/// Builds a closed sphere of radius 1 centered at the origin.
fn ball(double_sided: bool) -> Source {
    let (rows, columns) = (48, 96);
    let at = |row: u32, column: u32| {
        let up = std::f32::consts::PI * row as f32 / rows as f32;
        let around = std::f32::consts::TAU * column as f32 / columns as f32;
        Vec3::new(up.sin() * around.cos(), up.cos(), up.sin() * around.sin())
    };
    let points = (0..=rows).flat_map(|row| (0..columns).map(move |column| at(row, column)));
    let vertices = points.map(|p| Vertex {
        position: p,
        normal: p,
        uv: Vec2::ZERO,
        tangent: Vec4::ZERO,
    });
    let faces = (0..rows).flat_map(|row| {
        (0..columns).flat_map(move |column| {
            let next = (column + 1) % columns;
            let [a, b] = [row * columns + column, row * columns + next];
            [[a, b, a + columns], [b, b + columns, a + columns]]
        })
    });
    let material = Material {
        double_sided,
        ..Material::opaque(Vec3::ONE)
    };
    Source::single(vertices.collect(), faces.collect(), material)
}

#[test]
fn closed_shapes_keep_nearly_all_light_out() {
    // Lower the two-sided share from 0.9 to 0.5 to close gaps in the ball.
    // The higher default helps prevent foliage from looking too dense.
    let (usual, low) = (KeepFilled::default(), KeepFilled::from(0.5));
    for (double_sided, keep_filled, fit) in [
        (false, usual, Fit::Scalar),
        (false, usual, Fit::Directional),
        (true, low, Fit::Scalar),
        (true, low, Fit::Directional),
    ] {
        let source = ball(double_sided).prepare().unwrap();
        let grid = source.grid(1. / 12.).unwrap();
        let settings = Settings {
            fit,
            solid: true,
            keep_filled,
            ..settings()
        };
        let level = source.cpu_level(grid, settings).unwrap();

        // Count rays that cross the shell without hitting a voxel.
        let mut next = random();
        let count = 5000;
        let open = (0..count).filter(|_| {
            let along = (Vec3::from_array(std::array::from_fn(|_| next())) - 0.5).normalize();
            (0..160).all(|i| {
                let at = along * (0.8 + i as f32 * 0.0025);
                let cell = ((at - grid.lower) / grid.edge).floor();
                let inside = cell.cmpge(Vec3::ZERO).all() && cell.cmplt(grid.dims.as_vec3()).all();
                !inside || level.rate(cell.as_uvec3(), along) == 0.
            })
        });
        let open = open.count() as f32 / count as f32;
        eprintln!("double sided {double_sided}, {fit:?}: {open} of the light gets out");
        assert!(open < 0.01);
    }
}

#[test]
fn lower_shares_keep_more_voxels() {
    for double_sided in [false, true] {
        let source = ball(double_sided).prepare().unwrap();
        let grid = source.grid(1. / 12.).unwrap();
        let bake = |solid, keep_filled| {
            let settings = Settings {
                solid,
                keep_filled,
                ..settings()
            };
            source.cpu_level(grid, settings).unwrap()
        };
        let shares = [
            KeepFilled::Off,
            KeepFilled::from(0.9),
            KeepFilled::from(0.5),
            KeepFilled::from(0.),
        ];
        let levels = shares.map(|share| bake(true, share));
        for pair in levels.windows(2) {
            assert!(pair[0].occupied() < pair[1].occupied());
            let cells = pair[0].occupied_cells();
            assert!(cells.iter().all(|&cell| pair[1].record(cell).is_some()));
        }

        // With solid mode off, the baker keeps every voxel regardless of the shares.
        let clear = shares.map(|share| bake(false, share));
        assert!(clear.iter().all(|level| level == &clear[0]));
        assert_eq!(levels[3].occupied(), clear[0].occupied());
    }

    let source = ball(false).prepare().unwrap();
    for share in [-0.1, 1.1, f32::NAN] {
        let settings = Settings {
            keep_filled: share.into(),
            ..settings()
        };
        assert!(source.cpu_level(grid(), settings).is_err(), "{share}");
    }
}

#[test]
fn masked_holes_pass_through_to_a_second_surface() {
    let mut s = cards(false, false);
    let masked = s.prepare().unwrap().cpu_level(grid(), settings()).unwrap();
    assert_eq!(masked.occupied(), 1);
    assert!((masked.rate(UVec3::ZERO, Vec3::Z) - 2f32.ln()).abs() < 0.001);
    assert_eq!(masked.rate(UVec3::ZERO, Vec3::X), 0.);
    assert_eq!(masked.record(UVec3::ZERO).unwrap()[0], 0xff00);
    s.materials[0].cutoff = 0.43;
    let accepted = s.prepare().unwrap().cpu_level(grid(), settings()).unwrap();
    let behind = cards(true, false)
        .prepare()
        .unwrap()
        .cpu_level(grid(), settings())
        .unwrap();
    assert_eq!(
        accepted.rate(UVec3::ZERO, Vec3::Z),
        behind.rate(UVec3::ZERO, Vec3::Z)
    );
    assert!(behind.rate(UVec3::ZERO, Vec3::Z) > 4.);
    assert_eq!(behind.record(UVec3::ZERO).unwrap()[0], 0xff00);
    assert_ne!(accepted.record(UVec3::ZERO).unwrap()[0], 0xff00);
}

/// Bakes a card into one voxel and returns its colour, from 0 to 255 in each channel.
fn card_color(colors: Vec<Vec3>, own: Vec3, tint: Option<Vec3>) -> [u8; 3] {
    let card = quad(0.5, 0);
    let mut source = Source::single(card.vertices, card.faces, Material::opaque(own));
    source.meshes[0].colors = colors;
    source.placements[0].color = tint;
    let level = source.prepare().unwrap().cpu_level(grid(), settings());
    let [r, g, b, _] = level.unwrap().record(UVec3::ZERO).unwrap()[0].to_le_bytes();
    [r, g, b]
}

#[test]
fn colors_multiply_and_only_the_product_is_limited() {
    let own = Vec3::new(0.2, 0.4, 0.8);
    assert_eq!(card_color(vec![], own, None), [51, 102, 204]);

    // A bright multiplier can offset a dark one before the final colour is capped.
    let bright = vec![Vec3::new(4., 2., 2.); 4];
    let tint = Some(Vec3::new(0.25, 0.5, 1.));
    assert_eq!(card_color(bright.clone(), own, tint), [51, 102, 255]);
    assert_eq!(card_color(bright, own, None), [204, 204, 255]);
    assert_eq!(card_color(vec![], own, tint), [13, 51, 204]);
    assert_eq!(card_color(vec![], own, Some(Vec3::ZERO)), [0; 3]);

    // Red rises from 0 to 2. Cap it at 1 before averaging across the card.
    let across = [0., 2., 2., 0.].map(|r| Vec3::new(r, 1., 1.)).to_vec();
    let [red, _, _] = card_color(across, Vec3::ONE, None);
    assert!(red.abs_diff(191) <= 2, "{red}");
}

#[test]
fn colors_change_the_fingerprint_and_bad_ones_are_refused() {
    let hash = |colors: Vec<Vec3>, tint| {
        let mut source = cards(false, false);
        source.meshes[0].colors = colors;
        source.placements[0].color = tint;
        let baked = source.prepare()?.bake(&[1.], settings())?;
        anyhow::Ok(baked.source_hash())
    };
    let different = [
        hash(vec![], None).unwrap(),
        hash(vec![Vec3::ONE; 4], None).unwrap(),
        hash(vec![Vec3::X; 4], None).unwrap(),
        hash(vec![], Some(Vec3::ZERO)).unwrap(),
        hash(vec![], Some(Vec3::Y)).unwrap(),
    ];
    for (i, a) in different.iter().enumerate() {
        assert!(!different[..i].contains(a), "{i}");
    }

    for bad in [-0.1, f32::NAN, f32::INFINITY, 65409.] {
        let bad = Vec3::new(1., bad, 1.);
        assert!(hash(vec![Vec3::ONE, bad, Vec3::ONE, Vec3::ONE], None).is_err());
        assert!(hash(vec![], Some(bad)).is_err());
    }
    let error = hash(vec![Vec3::ONE; 3], None).unwrap_err().to_string();
    assert!(error.contains("wrong number"), "{error}");
}

/// Wrap mode, starting texture coordinate and expected colours across the card.

#[test]
fn textures_repeat_mirror_and_clamp() {
    for (wrap, start, expected) in WRAPPED {
        let source = strip(wrap, start, 2.).prepare().unwrap();
        let level = source.cpu_level(eighths(), Settings::default()).unwrap();
        assert_eq!(colors(&level), expected, "{wrap:?} from {start}");
    }
}

#[test]
fn mirrored_copies_show_the_same_side() {
    for (transform, turned) in turned() {
        let source = covered(transform).prepare().unwrap();
        check_sides(&source.cpu_level(grid(), settings()).unwrap(), turned);
    }
}

#[test]
fn unusable_voxel_widths_say_what_is_wrong() {
    let source = cards(false, false).prepare().unwrap();
    let error = |edge| source.grid(edge).unwrap_err().to_string();

    // A unit square needs 10,000 cells along each side before padding.
    let large = error(0.0001);
    assert!(large.contains("10004 × 10004 × 4"), "{large}");
    for edge in [0., -1., f32::NAN] {
        let invalid = error(edge);
        assert!(invalid.contains("positive width"), "{invalid}");
    }
    assert_eq!(source.grid(0.25).unwrap().dims, UVec3::new(8, 8, 4));
}
#[test]
fn a_cutoff_above_one_hides_everything() {
    let mut source = cards(false, false);
    source.materials[0].cutoff = 1.1;
    let level = source
        .prepare()
        .unwrap()
        .cpu_level(grid(), settings())
        .unwrap();
    assert_eq!(level.occupied(), 0);
}

#[test]
fn inclusion_filters_bounds_materials_and_cache_keys() {
    let (options, mut tags) = recipe();
    let mut src = cards(true, false);
    src.placements[1].transform = Mat4::from_translation(Vec3::X * 500.);
    tags.meshes.insert(1, "omit".into());
    let baked = options.prepare(&src, &tags).unwrap().bake().unwrap();
    // Unused geometry, even a bad texture, must never enter the GPU upload.
    src.materials[1].texels.clear();
    src.meshes[1].faces.clear();
    assert_eq!(options.prepare(&src, &tags).unwrap().bake().unwrap(), baked);
    src.materials.truncate(1);
    src.meshes.truncate(1);
    src.placements.truncate(1);
    let direct = src
        .prepare()
        .unwrap()
        .bake(&options.edges, settings())
        .unwrap();
    assert_eq!(direct, baked);
    let solid = Settings {
        solid: true,
        ..settings()
    };
    let solid = src.prepare().unwrap().bake(&options.edges, solid).unwrap();
    assert_ne!(solid.source_hash(), baked.source_hash());
    assert!(options.prepare(&src, &tags).is_err());
    assert!(options.prepare(&src, &BakeTags::default()).is_err());
}

#[test]
fn tagged_fits_follow_first_hits_and_primitive_precedence() {
    let (options, mut tags) = recipe();
    let mut src = cards(true, false);
    let union = options
        .prepare(&src, &tags)
        .unwrap()
        .cpu_level(grid())
        .unwrap();
    let direct = src
        .prepare()
        .unwrap()
        .cpu_level(grid(), settings())
        .unwrap();
    assert_eq!(union, direct);
    // Both tags use the same material but the second mesh overrides it.
    src.meshes[1].material = 0;
    tags.meshes.insert(1, "post".into());
    src.placements[1].transform = Mat4::from_translation(Vec3::X);
    let plan = options.prepare(&src, &tags).unwrap();
    let level = plan.cpu_level(grid()).unwrap();
    assert_eq!(level.fit(), Fit::Directional);
    assert_eq!(level.rate(UVec3::ZERO, Vec3::X), 0.);
    let k = level.rate(UVec3::X, Vec3::X);
    assert!(k > 0.);
    assert_eq!(k, level.rate(UVec3::X, Vec3::Z));
    assert!((k - level.rate(UVec3::X, Vec3::ONE.normalize())).abs() < 1e-6);
    let hash = plan.bake().unwrap().source_hash();
    tags.meshes.clear();
    assert_ne!(
        hash,
        options
            .prepare(&src, &tags)
            .unwrap()
            .bake()
            .unwrap()
            .source_hash()
    );
    // A fully rejected directional card cannot change the scalar fit behind it.
    let mut rejected = cards(true, false);
    for t in &mut rejected.materials[0].texels {
        t.rgba.w = 0.;
    }
    let only_post = options
        .prepare(&rejected, &tags)
        .unwrap()
        .cpu_level(grid())
        .unwrap();
    assert!((only_post.rate(UVec3::ZERO, Vec3::X) - 1.5f32.ln()).abs() < 0.001);
    assert_eq!(
        only_post.rate(UVec3::ZERO, Vec3::X),
        only_post.rate(UVec3::ZERO, Vec3::Z)
    );
}

#[test]
fn tagged_bakes_validate_the_recipe_and_custom_grid() {
    let (mut options, mut tags) = recipe();
    let src = cards(true, false);
    let plan = options.prepare(&src, &tags).unwrap();
    // The maximum directional rate fits, but a replicated scalar would overflow.
    let tiny = Grid {
        edge: 0.00008,
        ..grid()
    };
    assert!(plan.cpu_level(tiny).is_err());
    tags.meshes.insert(1, "scrim".into());
    assert!(
        options
            .prepare(&src, &tags)
            .unwrap()
            .cpu_level(tiny)
            .is_ok()
    );
    tags.meshes.insert(1, " ".into());
    assert!(options.prepare(&src, &tags).is_err());
    tags.meshes.clear();
    options.edges.reverse();
    assert!(options.prepare(&src, &tags).is_err());
    options.edges.reverse();
    options.samples_per_axis = 0;
    assert!(options.prepare(&src, &tags).is_err());
}

#[test]
fn aligned_mips_retrace_the_source() {
    let (mut recipe, bindings) = recipe();
    recipe.edges = vec![0.07, 0.15, 0.33];
    let src = cards(true, true);
    assert!(recipe.prepare(&src, &bindings).is_err());
    recipe.edges = vec![0.07, 0.14, 0.28];
    let plan = recipe.prepare(&src, &bindings).unwrap();
    let base = plan.bake().unwrap();
    assert_eq!(base.levels().len(), 3);
    for pair in base.levels().windows(2) {
        let [level, coarse] = [&pair[0], &pair[1]];
        assert!(coarse.grid().upper().cmpge(level.grid().upper()).all());
        assert_eq!(coarse.grid().edge, level.grid().edge * 2.);
        assert_eq!(coarse.grid().lower, level.grid().lower);
        assert_eq!(coarse, &plan.cpu_level(coarse.grid()).unwrap());
    }
    recipe.seed += 1;
    let other = recipe.prepare(&src, &bindings).unwrap();
    assert_ne!(other.bake().unwrap().source_hash(), base.source_hash());
}

#[test]
fn cpu_bakes_large_meshes() {
    let [whole, split] = [1, 2].map(|pieces| {
        let p = sheet(pieces).prepare().unwrap();
        p.bake(&[0.04, 0.08], settings()).unwrap()
    });
    assert!(whole.levels()[0].occupied() > 625);
    assert_eq!(whole.levels(), split.levels());
}

fn random() -> impl FnMut() -> f32 {
    let mut state = 7u32;
    move || {
        state = state.wrapping_mul(747796405).wrapping_add(2891336453);
        let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
        ((word >> 22) ^ word) as f32 / 4294967296.
    }
}

/// Fills a cube with small leaves that face every way.
fn leaves() -> Source {
    let mut next = random();
    let (mut vertices, mut faces) = (vec![], vec![]);
    for _ in 0..3000 {
        let mut point = || Vec3::from_array(std::array::from_fn(|_| next()));
        let center = point();
        let [side, up] = [point(), point()].map(|p| 0.03 * (p - 0.5).normalize());
        let first = vertices.len() as u32;
        vertices.extend(
            [center - side, center + side, center + up].map(|position| Vertex {
                position,
                normal: side.cross(up).normalize(),
                uv: Vec2::ZERO,
                tangent: Vec4::ZERO,
            }),
        );
        faces.push([first, first + 1, first + 2]);
    }
    Source::single(vertices, faces, Material::opaque(Vec3::ONE))
}

//! Read, write and stream combined models without a device.
use glam::{UVec3, Vec3};
use lodlets::voxels::{Fit, Grid, Level, Voxels, cluster_grid};
use lodlets::{
    ModelFile, StoredLevel, StoredVoxels,
    file::container::{Codec, Table},
    ranges::{MemoryRanges, RangeSource},
};
use std::sync::Arc;

// Baked with the GPU CLI before file I/O moved to this crate. One double-sided
// triangle (origin, X, Y), both representations, voxel edges 0.125 and 0.25.
const CARD: &[u8] = include_bytes!("fixtures/card.lodlets");

#[test]
fn a_combined_bake_round_trips_without_the_gpu_crate() -> anyhow::Result<()> {
    let model = ModelFile::from_bytes(CARD)?;
    assert_eq!(model.lods().len(), 1);
    let lod = &model.lods()[0];
    assert_eq!(lod.hierarchy.meshlets.len(), 1);
    assert_eq!(lod.lengths(), [3, 1]);
    assert_eq!(model.voxels()[0].as_ref().unwrap().levels().len(), 2);
    lodlets::selection::MeshletTables::new(&lod.hierarchy, 0.5)?;

    let path = std::env::temp_dir().join(format!("lodlets-card-{}.lodlets", std::process::id()));
    model.save(&path)?;
    let loaded = ModelFile::read(&path);
    std::fs::remove_file(path)?;
    assert_eq!(loaded?, model);

    let source = MemoryRanges(CARD.into());
    let lazy = pollster::block_on(ModelFile::open(Arc::new(source)))?;
    assert_eq!(lazy.lods(), model.lods());
    assert!(lazy.voxels()[0].as_ref().unwrap().levels()[0].unread() > 0);
    Ok(())
}

#[test]
fn assembling_a_model_checks_the_layout_and_compressed_table() {
    let file = ModelFile::from_bytes(CARD).unwrap();
    let assemble = |layout, lods| {
        ModelFile::new(
            file.fingerprint(),
            layout,
            file.vertices().clone(),
            file.colors().clone(),
            lods,
            file.voxels().to_vec(),
            file.images().to_vec(),
        )
    };
    let layout = file.layout().clone();
    let mut lods = file.lods().to_vec();
    assert_eq!(assemble(layout.clone(), lods.clone()).unwrap(), file);

    let mut wrong = layout.clone();
    wrong.lods[0].surface = usize::MAX;
    assert!(assemble(wrong, lods.clone()).is_err());
    let mut empty = lods.clone();
    empty[0].table[0].bytes = 0;
    empty[0].stream.clear();
    assert!(assemble(layout.clone(), empty).is_err());

    lods[0].table[0].first_word = 1;
    assert!(assemble(layout, lods).is_err());
}

const CELL: [u32; 6] = [0x123456, 0xb0003c00, 0x38003000, 0x3400b100, 0x3fa0_0000, 0];

/// Three sizes with different voxels. The coarsest one is empty if `faint` is set.
fn sample(faint: bool) -> Voxels {
    let fine = Grid {
        dims: UVec3::new(36, 20, 28),
        lower: Vec3::splat(-1.),
        edge: 0.125,
    };
    let middle = cluster_grid(fine);
    let coarse = cluster_grid(middle);
    let level = |grid: Grid, ids: &[u32]| {
        Level::pack(grid, Fit::Scalar, ids.iter().map(|&i| (i, CELL))).unwrap()
    };
    let n = fine.cells();
    let last: &[u32] = if faint { &[] } else { &[0, 1] };
    let levels = vec![
        level(fine, &[0, 31, 32, 63, 65, n - 17, n - 1]),
        level(middle, &[0, 9, middle.cells() - 1]),
        level(coarse, last),
    ];
    Voxels::new([7; 16], levels).unwrap()
}

fn saved(voxels: &StoredVoxels) -> Vec<u8> {
    ModelFile::from_voxels(voxels.clone())
        .unwrap()
        .to_bytes()
        .unwrap()
}

#[test]
fn a_voxel_model_has_finite_bounds_without_reading_finer_levels() {
    // Each level contributes a different extreme. Neither fills the whole grid.
    let fine = Grid {
        dims: UVec3::splat(8),
        lower: Vec3::splat(-1.),
        edge: 1.,
    };
    let coarse = cluster_grid(fine);
    let data = Voxels::new(
        [7; 16],
        vec![
            Level::pack(fine, Fit::Scalar, [(0, CELL)]).unwrap(),
            Level::pack(coarse, Fit::Scalar, [(42, CELL)]).unwrap(),
        ],
    )
    .unwrap();
    let stored = StoredVoxels::new(&data, true);
    let source = MemoryRanges(saved(&stored).into());
    let model = pollster::block_on(ModelFile::open(Arc::new(source))).unwrap();
    assert!(model.layout().scene.placements.is_empty());
    let (low, high) = model.bounds().unwrap();
    assert_eq!((low, high), (Vec3::splat(-1.), Vec3::splat(5.)));
    let levels = model.voxels()[0].as_ref().unwrap().levels();
    assert!(levels[0].words().is_none());
    for (a, b) in levels.iter().filter_map(|level| level.entry.bounds) {
        assert!(low.cmple(a).all() && high.cmpge(b).all());
    }
}

#[test]
fn reject_damaged_models() {
    let bytes = saved(&StoredVoxels::new(&sample(false), false));
    for size in 0..bytes.len() {
        assert!(
            ModelFile::from_bytes(&bytes[..size]).is_err(),
            "accepted {size} bytes"
        );
    }
    for index in [0, 8, 24, 40, 60, 72, 76, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[index] ^= 1;
        assert!(
            ModelFile::from_bytes(&bad).is_err(),
            "accepted corrupt byte {index}"
        );
    }
}

#[test]
fn files_give_back_the_same_voxels() {
    for faint in [false, true] {
        let voxels = sample(faint);
        for compact in [false, true] {
            let stored = StoredVoxels::new(&voxels, compact);
            let model = ModelFile::from_bytes(&saved(&stored)).unwrap();
            let back = model.voxels()[0].as_ref().unwrap();
            assert_eq!(back, &stored);
            let expected = (!compact).then(|| voxels.clone());
            assert_eq!(back.voxels(), expected);
        }
    }
}

#[test]
fn only_the_coarsest_voxels_keep_their_format() {
    for (faint, expected) in [(false, [true, true, false]), (true, [true, false, false])] {
        let stored = StoredVoxels::new(&sample(faint), true);
        let packed: Vec<_> = stored.levels().iter().map(StoredLevel::packed).collect();
        assert_eq!(packed, expected);
        assert_eq!(stored.coarsest(), if faint { 1 } else { 2 });
    }
}

#[test]
fn a_description_must_match_its_voxels() {
    let stored = StoredVoxels::new(&sample(false), false);
    let bytes = saved(&stored);
    let table = Table::decode(b"LODLETS1", &bytes).unwrap();
    let build = |description: &[u8]| {
        StoredVoxels::from_description([7; 16], description, None, |k| {
            let section = table.sections[table.sections.len() - 1 - k];
            let range = section.range();
            let data = &bytes[range.start as usize..range.end as usize];
            Some((section, Some(data)))
        })
    };
    let good = stored.describe();
    assert_eq!(build(&good).unwrap(), stored);
    for i in 0..good.len() {
        let mut bad = good.clone();
        bad[i] ^= 1;
        assert!(build(&bad).is_err(), "byte {i}");
    }
}

#[test]
fn opening_leaves_the_finer_voxels_in_the_file() {
    for (faint, compact) in [(false, false), (false, true), (true, false), (true, true)] {
        let stored = StoredVoxels::new(&sample(faint), compact);
        let source: Arc<dyn RangeSource> = Arc::new(MemoryRanges(saved(&stored).into()));
        let model = pollster::block_on(ModelFile::open(source)).unwrap();
        let opened = model.voxels()[0].as_ref().unwrap();
        for (k, (a, b)) in opened.levels().iter().zip(stored.levels()).enumerate() {
            assert_eq!((a.entry, a.encoding), (b.entry, b.encoding));
            let ready = k >= stored.coarsest();
            assert_eq!(a.words(), b.words().filter(|_| ready));
            assert_eq!(a.unread() == 0, ready);
            let mut decoded = vec![];
            pollster::block_on(a.read())
                .unwrap()
                .decode(|part| decoded.extend_from_slice(part))
                .unwrap();
            assert_eq!(decoded, bytemuck::cast_slice::<_, u8>(b.words().unwrap()));
        }
        assert!(opened.voxels().is_none());
        assert!(model.to_bytes().is_err());
    }
}

#[test]
fn a_deferred_zstd_level_decodes_to_the_original_words() -> anyhow::Result<()> {
    // Repeated cells make the field large enough to compress and span multiple decode chunks.
    let grid = Grid {
        dims: UVec3::splat(16),
        lower: Vec3::ZERO,
        edge: 1.,
    };
    let fine = Level::pack(grid, Fit::Scalar, (0..grid.cells()).map(|i| (i, CELL)))?;
    let coarse = Level::pack(cluster_grid(grid), Fit::Scalar, [(0, CELL)])?;
    let voxels = Voxels::new([7; 16], vec![fine, coarse])?;
    let stored = StoredVoxels::new(&voxels, false);
    let bytes = saved(&stored);
    let table = Table::decode(b"LODLETS1", &bytes)?;
    let section = table.sections.last().unwrap();
    assert_eq!(section.codec, Codec::Zstd);

    let model = pollster::block_on(ModelFile::open(Arc::new(MemoryRanges(bytes.into()))))?;
    let level = &model.voxels()[0].as_ref().unwrap().levels()[0];
    assert!(level.words().is_none());
    assert_eq!(level.unread(), section.stored);
    let mut decoded = Vec::new();
    pollster::block_on(level.read())?.decode(|chunk| decoded.extend_from_slice(chunk))?;
    let original = stored.levels()[0].words().unwrap();
    assert_eq!(decoded, bytemuck::cast_slice::<_, u8>(original));
    Ok(())
}

#[test]
fn streaming_requires_a_complete_coarse_level_but_defers_finer_damage() {
    use lodlets::file::container::{self, Content};

    let open =
        |bytes: Vec<u8>| pollster::block_on(ModelFile::open(Arc::new(MemoryRanges(bytes.into()))));
    let bytes = saved(&StoredVoxels::new(&sample(false), false));
    let table = Table::decode(b"LODLETS1", &bytes).unwrap();
    let end = table.head as usize;
    assert!(open(bytes[..end - 1].to_vec()).is_err());
    let mut damaged = bytes.clone();
    damaged[end - 1] ^= 1;
    assert!(open(damaged).is_err());

    // The first byte of a finer level is never needed to open the file.
    let mut damaged = bytes.clone();
    damaged[end] ^= 1;
    let model = open(damaged.clone()).unwrap();
    assert!(
        model.voxels()[0].as_ref().unwrap().levels()[1]
            .words()
            .is_none()
    );
    let level = &model.voxels()[0].as_ref().unwrap().levels()[1];
    assert!(
        pollster::block_on(level.read())
            .unwrap()
            .decode(|_| {})
            .is_err()
    );
    assert!(ModelFile::from_bytes(&damaged).is_err());

    // A valid section directory alone does not guarantee a drawable model.
    let contents = table.sections.iter().map(|s| Content {
        kind: s.kind,
        index: s.index,
        bytes: s.decode(s.within(&bytes).unwrap()).unwrap().to_vec().into(),
    });
    let mut short = vec![];
    container::write((b"LODLETS1", table.fingerprint), contents, 2, &mut short).unwrap();
    assert!(ModelFile::from_bytes(&short).is_err());
    assert!(open(short).is_err());
}

//! Read and write combined models as `.lodlets` files.
pub mod container;
mod entry;
mod frames;
pub mod ranges;
mod stored;

pub use entry::LevelEntry;
pub use pecania::meshlets;
pub use stored::{LevelBytes, StoredLevel, StoredVoxels};

use crate::selection::validate_hierarchy;
use crate::voxels::{MAX_LEVELS, bake::valid_color};
use crate::{Image, ModelConfig, ModelLayout, ModelScene, Part, Use, Vertex};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use container::{Content, Section, Table};
use glam::Vec3;
use image::ImageDecoder;
use meshlets::{EncodedMeshlet, MeshletHierarchy};
use ranges::RangeSource;
use serde::{Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    io::{Cursor, Write},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// File signature ending in the format version.
const MAGIC: &[u8; 8] = b"LODLETS1";
/// Maximum width or height in pixels, checked before decoding.
const LARGEST_IMAGE: u32 = 16384;
/// Maximum total bytes of decoded RGBA pixels per model.
const MOST_PIXELS: u64 = 4 << 30;
const TOO_MANY_PIXELS: &str = "the images need more than 4 GiB of memory";

/// Pass width and height in pixels. Rejects oversized images or a total over 4 GiB.
pub fn check_images(sizes: impl Iterator<Item = [u32; 2]>) -> Result<()> {
    let mut total = 0;
    for [width, height] in sizes {
        ensure!(
            width.max(height) <= LARGEST_IMAGE,
            "an image is wider or taller than {LARGEST_IMAGE} pixels"
        );
        total += 4 * u64::from(width) * u64::from(height);
    }
    ensure!(total <= MOST_PIXELS, TOO_MANY_PIXELS);
    Ok(())
}

/// Numeric section identifiers stored in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Kind {
    Description = 1,
    Vertices,
    Meshlets,
    Bounds,
    Groups,
    Nodes,
    EncodedTable,
    EncodedStream,
    /// Everything about one part's voxels except their contents.
    VoxelDescription,
    /// One voxel level of one part. See [`level_index`].
    Voxels,
    Image,
    /// Only for meshlets with [`ModelLod::grow`](crate::ModelLod::grow) above zero.
    Grown,
    /// Only for surfaces with [`Surface::vertex_colors`](crate::Surface::vertex_colors).
    Colors,
}

/// A vertex that was added to make a leaf larger.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GrownVertex {
    pub position: [f32; 3],
    /// Index of the vertex that supplies the normal, texture coordinates, tangent and colour.
    pub vertex: u32,
}

/// Meshlets and compressed triangle data for one surface.
#[derive(Clone, Debug, PartialEq)]
pub struct FileLod {
    pub hierarchy: MeshletHierarchy,
    /// Location and size of each meshlet's lists in `stream`.
    pub table: Vec<EncodedMeshlet>,
    pub stream: Vec<u32>,
    /// Meshlets number these after the surface's own vertices.
    pub grown: Vec<GrownVertex>,
}

impl FileLod {
    /// Total vertex references and triangles, in that order, across all meshlets.
    pub fn lengths(&self) -> [u64; 2] {
        let meshlets = self.hierarchy.meshlets.iter();
        meshlets.fold([0; 2], |[v, t], m| {
            [
                v + u64::from(m.vertex_count),
                t + u64::from(m.triangle_count),
            ]
        })
    }

    /// Checks the hierarchy and table against the original surface triangle count.
    fn check(&self, triangles: u32) -> Result<()> {
        validate_hierarchy(&self.hierarchy)?;
        let meshlets = &self.hierarchy.meshlets;

        // Only the finest meshlets have no source group. Count their triangles once.
        let original = meshlets.iter().filter(|m| m.source == u32::MAX);
        let total: u64 = original.map(|m| u64::from(m.triangle_count)).sum();
        ensure!(
            total == u64::from(triangles),
            "the most detailed meshlets have {total} triangles instead of {triangles}"
        );

        // Each list must start at the next word after the previous list.
        ensure!(
            self.table.len() == meshlets.len(),
            "there is compressed data for the wrong number of meshlets"
        );
        let mut next = 0;
        for (row, m) in self.table.iter().zip(meshlets) {
            // Pecania's meshlets::internal::stream pads the controls and codes
            // to at least 16 bytes, even if every index can be predicted.
            let tail = m.vertex_count.div_ceil(4) + m.triangle_count.div_ceil(2);
            ensure!(
                row.vertex_count == m.vertex_count
                    && row.triangle_count == m.triangle_count
                    && row.bytes >= tail.max(16)
                    && u64::from(row.first_word) == next,
                "a meshlet's compressed data has the wrong size"
            );
            next += u64::from(row.bytes).div_ceil(4);
        }
        ensure!(
            self.stream.len() as u64 == next,
            "the compressed meshlets have the wrong length"
        );
        Ok(())
    }
}

/// The scene and its parts, which determine what else the file must contain.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Description {
    scene: ModelScene,
    parts: Vec<Part>,
}

/// A combined model in CPU memory, ready to save as a `.lodlets` file.
///
/// Use [`Self::read`] or [`Self::from_bytes`] to load all data, including compressed
/// meshlet lists. You can inspect, validate and save the model without a device.
/// Drawing or unpacking meshlet lists is handled separately by `lodlets_wgpu`.
///
/// [`ModelFile::open`] leaves the finer voxels in the file until they are needed.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelFile {
    fingerprint: [u8; 16],
    layout: ModelLayout,
    vertices: BTreeMap<usize, Vec<Vertex>>,
    colors: BTreeMap<usize, Vec<Vec3>>,
    lods: Vec<FileLod>,
    voxels: Vec<Option<StoredVoxels>>,
    images: Vec<Option<Image>>,
}

impl ModelFile {
    /// Assembles a model from baked data. Key the original vertices and optional
    /// colours by surface index. Supply meshlet tables in [`ModelLayout::lods`] order,
    /// one optional voxel set per part, and one optional image per texture.
    /// The tables retain their compressed lists. This checks the metadata and list
    /// sizes, leaving the contents of the compressed lists to the meshlet decoder.
    pub fn new(
        fingerprint: [u8; 16],
        layout: ModelLayout,
        vertices: BTreeMap<usize, Vec<Vertex>>,
        colors: BTreeMap<usize, Vec<Vec3>>,
        lods: Vec<FileLod>,
        voxels: Vec<Option<StoredVoxels>>,
        images: Vec<Option<Image>>,
    ) -> Result<Self> {
        let checked = ModelLayout::new(layout.scene, layout.parts)?;
        ensure!(
            checked.lods == layout.lods
                && checked.meshes == layout.meshes
                && checked.part_meshes == layout.part_meshes,
            "the derived model layout disagrees with its scene and parts"
        );
        Self::from_layout(fingerprint, checked, vertices, colors, lods, voxels, images)
    }

    // The reader has already checked the layout when it decoded the description.
    fn from_layout(
        fingerprint: [u8; 16],
        layout: ModelLayout,
        vertices: BTreeMap<usize, Vec<Vertex>>,
        colors: BTreeMap<usize, Vec<Vec3>>,
        lods: Vec<FileLod>,
        voxels: Vec<Option<StoredVoxels>>,
        images: Vec<Option<Image>>,
    ) -> Result<Self> {
        ensure!(
            lods.len() == layout.lods.len()
                && voxels.len() == layout.parts.len()
                && images.len() == layout.used_textures().len(),
            "the model has the wrong number of meshlets, voxels or images"
        );
        let used: std::collections::BTreeSet<_> =
            layout.lods.iter().map(|lod| lod.surface).collect();
        ensure!(
            vertices
                .keys()
                .chain(colors.keys())
                .all(|i| used.contains(i)),
            "a surface without meshlets has vertex data"
        );
        for (lod, info) in lods.iter().zip(&layout.lods) {
            lod.check(layout.scene.surfaces[info.surface].triangles)?;
            let vertices = vertices.get(&info.surface);
            ensure!(
                vertices.is_some_and(|v| !v.is_empty()),
                "some meshlets have no vertices"
            );
            let count = vertices.map_or(0, Vec::len);
            let colored = layout.scene.surfaces[info.surface].vertex_colors;
            ensure!(
                colors.get(&info.surface).map(Vec::len) == colored.then_some(count),
                "a surface has the wrong number of vertex colours"
            );
            let valid = |own: &GrownVertex| {
                (own.vertex as usize) < count && own.position.iter().all(|x| x.is_finite())
            };
            ensure!(
                lod.grown.iter().all(valid) && (info.grow > 0. || lod.grown.is_empty()),
                "a leaf that was made larger has a bad vertex"
            );
        }
        for vertices in vertices.values() {
            let values: &[f32] = bytemuck::cast_slice(vertices);
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "a vertex has a value that isn't a finite number"
            );
        }
        ensure!(
            colors.values().flatten().all(|&color| valid_color(color)),
            "a vertex colour is negative, too large or not a number"
        );
        for (part, voxels) in layout.parts.iter().zip(&voxels) {
            let policy = &part.policy;
            ensure!(
                voxels.is_some() == policy.lod.own.voxlets(),
                "a part's voxels don't match its settings"
            );
            let Some(voxels) = voxels else { continue };
            ensure!(
                voxels.source_hash() == fingerprint,
                "a part's voxels belong to another bake"
            );
            let suits = |level: &StoredLevel| {
                level.entry.fit == policy.fit && (policy.compact || !level.packed())
            };
            ensure!(
                voxels.levels().iter().all(suits),
                "a part's voxels don't match its settings"
            );
        }
        check_images(images.iter().flatten().map(|i| [i.width, i.height]))?;
        for (index, (image, used)) in images.iter().zip(layout.used_textures()).enumerate() {
            ensure!(image.is_some() == used, "an image is missing or unused");
            if let Some(image) = image {
                ensure!(
                    image.width != 0
                        && image.height != 0
                        && u64::from(image.width) * u64::from(image.height) * 4
                            == image.rgba.len() as u64
                        && image.srgb == layout.is_color(index),
                    "a texture's pixels or colour space do not match its description"
                );
            }
        }
        Ok(Self {
            fingerprint,
            layout,
            vertices,
            colors,
            lods,
            voxels,
            images,
        })
    }

    /// Makes a one-part voxel model with no source triangles or placements.
    pub fn from_voxels(voxels: StoredVoxels) -> Result<Self> {
        let levels = voxels.levels();
        let mut policy = ModelConfig::default().policy(None);
        policy.lod = Use::Voxlets.into();
        policy.fit = levels[0].entry.fit;
        policy.compact = levels.iter().any(StoredLevel::packed);
        let part = Part {
            tag: None,
            policy,
            placements: vec![],
            merges: 0,
            set: None,
        };
        let layout = ModelLayout::new(ModelScene::default(), vec![part])?;
        Self::from_layout(
            voxels.source_hash(),
            layout,
            BTreeMap::new(),
            BTreeMap::new(),
            vec![],
            vec![Some(voxels)],
            vec![],
        )
    }

    /// Compare this with a fresh fingerprint of the source and settings to detect changes.
    pub fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }

    /// The scene, its parts and their placements.
    pub fn layout(&self) -> &ModelLayout {
        &self.layout
    }

    /// Bounds for framing the model without loading its finer levels. Parts baked directly
    /// from voxels have no source placements, so use their occupied cell bounds instead.
    /// Returns `None` when the file contains no geometry or occupied cells.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let parts = self.layout.parts.iter().enumerate();
        parts
            .filter_map(|(i, part)| {
                if !part.placements.is_empty() {
                    return Some(self.layout.part_bounds(i));
                }
                self.voxels[i]
                    .as_ref()?
                    .levels()
                    .iter()
                    .filter_map(|level| level.entry.bounds)
                    .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
            })
            .reduce(|(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
    }

    /// One entry per [`ModelLayout::parts`] item, with `None` for triangle-only parts.
    pub fn voxels(&self) -> &[Option<StoredVoxels>] {
        &self.voxels
    }

    /// Images by material texture index. Unused slots contain `None`.
    pub fn images(&self) -> &[Option<Image>] {
        &self.images
    }

    /// Vertices for each surface with meshlets, keyed by its position in the scene.
    pub fn vertices(&self) -> &BTreeMap<usize, Vec<Vertex>> {
        &self.vertices
    }

    /// Maps surface indices to colours in vertex order. Omits surfaces without vertex colours.
    pub fn colors(&self) -> &BTreeMap<usize, Vec<Vec3>> {
        &self.colors
    }

    /// One set of meshlet tables per [`ModelLayout::lods`] entry, in the same order.
    pub fn lods(&self) -> &[FileLod] {
        &self.lods
    }

    /// Section kinds and indices in file order, up to the voxels themselves.
    fn sections(layout: &ModelLayout) -> Vec<(Kind, u32)> {
        let mut surfaces: Vec<_> = layout.lods.iter().map(|l| l.surface as u32).collect();
        surfaces.sort_unstable();
        surfaces.dedup();
        let mut sections = vec![(Kind::Description, 0)];
        let parts = (0..).zip(&layout.parts);
        let parts = parts.filter(|(_, part)| part.policy.lod.own.voxlets());
        sections.extend(parts.map(|(p, _)| (Kind::VoxelDescription, p)));
        for s in surfaces {
            let colored = layout.scene.surfaces[s as usize].vertex_colors;
            sections.push((Kind::Vertices, s));
            sections.extend(colored.then_some((Kind::Colors, s)));
        }
        for (i, lod) in (0..).zip(&layout.lods) {
            use Kind::*;
            let kinds = [Meshlets, Bounds, Groups, Nodes, EncodedTable, EncodedStream];
            sections.extend(kinds.map(|kind| (kind, i)));
            sections.extend((lod.grow > 0.).then_some((Grown, i)));
        }
        let used = (0..).zip(layout.used_textures());
        sections.extend(used.filter(|u| u.1).map(|(i, _)| (Kind::Image, i)));
        sections
    }

    /// Encodes a complete `.lodlets` file in memory. Returns the same errors as
    /// [`Self::write`].
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![];
        self.write(&mut bytes)?;
        Ok(bytes)
    }

    /// Writes a complete `.lodlets` file. Returns an error if an image can't be encoded, or if
    /// some voxels are still in another file, as after [`Self::open`].
    pub fn write(&self, out: impl Write) -> Result<()> {
        let fixed = Self::sections(&self.layout).into_iter();
        let fixed = fixed.map(|(kind, index)| {
            Ok(Content {
                kind: kind as u32,
                index,
                bytes: self.section(kind, index as usize)?,
            })
        });
        let mut contents = fixed.collect::<Result<Vec<_>>>()?;

        // One read must be enough to show the whole model, so its coarsest voxels come first.
        let counts = level_counts(&self.voxels);
        let head = contents.len() + required_levels(&counts);
        for [part, level] in level_order(&counts) {
            let voxels = self.voxels[part].as_ref().context("a part has no voxels")?;
            let words = voxels.levels()[level].words();
            let words = words.context("some of the voxels haven't been loaded")?;
            contents.push(Content {
                kind: Kind::Voxels as u32,
                index: level_index(part, level).context("the model has too many parts")?,
                bytes: Cow::Borrowed(bytemuck::cast_slice(words)),
            });
        }
        container::write((MAGIC, self.fingerprint), contents, head, out)?;
        Ok(())
    }

    fn section(&self, kind: Kind, i: usize) -> Result<Cow<'_, [u8]>> {
        fn rows<T: Pod>(rows: &[T]) -> Cow<'_, [u8]> {
            bytemuck::cast_slice(rows).into()
        }
        Ok(match kind {
            Kind::Description => serde_json::to_vec(&Description {
                scene: self.layout.scene.clone(),
                parts: self.layout.parts.clone(),
            })?
            .into(),
            Kind::VoxelDescription => {
                let voxels = self.voxels[i].as_ref().context("a part has no voxels")?;
                voxels.describe().into()
            }
            Kind::Vertices => rows(&self.vertices[&i]),
            Kind::Colors => rows(&self.colors[&i]),
            Kind::Meshlets => rows(&self.lods[i].hierarchy.meshlets),
            Kind::Bounds => rows(&self.lods[i].hierarchy.bounds),
            Kind::Groups => rows(&self.lods[i].hierarchy.groups),
            Kind::Nodes => rows(&self.lods[i].hierarchy.nodes),
            Kind::EncodedTable => rows(&self.lods[i].table),
            Kind::EncodedStream => rows(&self.lods[i].stream),
            Kind::Grown => rows(&self.lods[i].grown),
            Kind::Voxels => unreachable!("written separately"),
            Kind::Image => {
                let image = self.images[i].as_ref().context("an image is missing")?;
                let mut bytes = Cursor::new(vec![]);
                image::write_buffer_with_format(
                    &mut bytes,
                    &image.rgba,
                    image.width,
                    image.height,
                    image::ExtendedColorType::Rgba8,
                    image::ImageFormat::Png,
                )?;
                bytes.into_inner().into()
            }
        })
    }

    /// Reads a complete `.lodlets` file from disk. For range reads, use [`Self::open`].
    pub fn read(path: impl AsRef<std::path::Path>) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Pass the complete contents of one `.lodlets` file.
    ///
    /// Rejects unsupported versions, checksum failures, missing or unexpected sections
    /// and trailing bytes. Unpacking the meshlets can reveal additional errors.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let table = Table::decode(MAGIC, bytes)?;
        ensure!(
            table.file_len() == bytes.len() as u64,
            "the file has the wrong length"
        );
        Self::assemble(&table, bytes, None)
    }

    /// Opens a `.lodlets` file and reads everything except its finer voxels.
    /// Read a finer level on demand using [`StoredLevel::read`].
    ///
    /// Checks the table and required sections up front. Deferred data is checked by
    /// [`LevelBytes::decode`]. A [`RangeSource`] need not report the file's total length,
    /// so use [`Self::from_bytes`] to detect trailing bytes.
    pub async fn open(source: Arc<dyn RangeSource>) -> Result<Self> {
        let (table, head) = container::open(MAGIC, &*source).await?;
        Self::assemble(&table, &head, Some(&source))
    }

    /// Pass the start of the file, or all of it. Without a `source`, it has to be complete.
    fn assemble(
        table: &Table,
        bytes: &[u8],
        source: Option<&Arc<dyn RangeSource>>,
    ) -> Result<Self> {
        let mut sections = table.sections.iter();
        let mut next = |kind: Kind, i: u32| -> Result<Cow<[u8]>> {
            let found = sections
                .next()
                .filter(|s| (s.kind, s.index) == (kind as u32, i));
            let found = found.with_context(|| format!("section {kind:?} {i} is missing"))?;
            let stored = found.within(bytes).context("the file is too short")?;
            Ok(found.decode(stored)?)
        };

        // Read the description first to determine the exact order of the remaining sections.
        let description = next(Kind::Description, 0)?;
        let Description { scene, parts } = serde_json::from_slice(&description)?;
        let layout = ModelLayout::new(scene, parts)?;
        let mut file = Self {
            fingerprint: table.fingerprint,
            vertices: BTreeMap::new(),
            colors: BTreeMap::new(),
            lods: vec![],
            voxels: vec![None; layout.parts.len()],
            images: vec![None; layout.used_textures().len()],
            layout,
        };
        let mut memory = MOST_PIXELS;
        let mut described = vec![];
        for (kind, i) in Self::sections(&file.layout).into_iter().skip(1) {
            let bytes = next(kind, i)?;
            let at = i as usize;
            if kind == Kind::Meshlets {
                file.lods.push(FileLod {
                    hierarchy: Default::default(),
                    table: vec![],
                    stream: vec![],
                    grown: vec![],
                });
            }
            match kind {
                Kind::Description | Kind::Voxels => unreachable!("read separately"),
                Kind::VoxelDescription => described.push((at, bytes)),
                Kind::Vertices => drop(file.vertices.insert(at, rows(&bytes)?)),
                Kind::Colors => drop(file.colors.insert(at, rows(&bytes)?)),
                Kind::Meshlets => file.lods[at].hierarchy.meshlets = rows(&bytes)?,
                Kind::Bounds => file.lods[at].hierarchy.bounds = rows(&bytes)?,
                Kind::Groups => file.lods[at].hierarchy.groups = rows(&bytes)?,
                Kind::Nodes => file.lods[at].hierarchy.nodes = rows(&bytes)?,
                Kind::EncodedTable => file.lods[at].table = rows(&bytes)?,
                Kind::EncodedStream => file.lods[at].stream = rows(&bytes)?,
                Kind::Grown => file.lods[at].grown = rows(&bytes)?,
                Kind::Image => {
                    let srgb = file.layout.is_color(at);
                    file.images[at] = Some(picture(&bytes, srgb, &mut memory)?);
                }
            }
        }

        // The rest are voxels. Find those of each part, then check that they are in order.
        let rest: Vec<&Section> = sections.collect();
        let own = rest.iter().filter(|s| s.kind == Kind::Voxels as u32);
        let own: HashMap<_, _> = own.map(|s| (s.index, **s)).collect();
        for (part, description) in described {
            let voxels =
                StoredVoxels::from_description(table.fingerprint, &description, source, |level| {
                    let section = *own.get(&level_index(part, level)?)?;
                    Some((section, section.within(bytes)))
                })?;
            file.voxels[part] = Some(voxels);
        }
        let counts = level_counts(&file.voxels);
        let order = level_order(&counts).into_iter();
        let order = order.map(|[part, level]| (Kind::Voxels as u32, level_index(part, level)));
        ensure!(
            rest.iter().map(|s| (s.kind, Some(s.index))).eq(order),
            "the file has extra sections, or its voxels are in the wrong order"
        );
        // Both readers require a streamable head. Sections are contiguous and
        // the description is always first, followed by the other fixed data.
        let fixed = table.sections.len() - rest.len();
        let required = fixed + required_levels(&counts);
        ensure!(
            table.sections[required - 1].range().end <= table.head,
            "the model header is missing a required section"
        );
        Self::from_layout(
            file.fingerprint,
            file.layout,
            file.vertices,
            file.colors,
            file.lods,
            file.voxels,
            file.images,
        )
    }

    /// Writes a `.lodlets` file in an existing directory. Replaces the destination
    /// only after writing the whole model. Returns the same errors as [`Self::write`], and those
    /// of the file system.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        // Distinguish concurrent saves by process ID and a counter within each process.
        static SAVES: AtomicU64 = AtomicU64::new(0);
        let save = SAVES.fetch_add(1, Ordering::Relaxed);
        let name = path.file_name().context("the output has no file name")?;
        let mut unfinished = name.to_owned();
        unfinished.push(format!(".{}.{save}.tmp", std::process::id()));
        let unfinished = path.with_file_name(unfinished);
        let bytes = self.to_bytes()?;
        let result = std::fs::File::create(&unfinished)
            .and_then(|mut file| file.write_all(&bytes))
            .and_then(|()| std::fs::rename(&unfinished, path));
        if result.is_err() {
            let _ = std::fs::remove_file(&unfinished);
        }
        result.with_context(|| format!("writing {}", path.display()))
    }
}

/// The number of a voxel section. Returns `None` for part numbers that are too large.
fn level_index(part: usize, level: usize) -> Option<u32> {
    let part = part.checked_mul(MAX_LEVELS)?;
    u32::try_from(part.checked_add(level)?).ok()
}

/// How many voxel levels each part has, and which is the coarsest one with any voxels.
fn level_counts(voxels: &[Option<StoredVoxels>]) -> Vec<[usize; 2]> {
    let counts = |v: &StoredVoxels| [v.levels().len(), v.coarsest()];
    let voxels = voxels.iter();
    voxels.map(|v| v.as_ref().map_or([0; 2], counts)).collect()
}

/// Levels needed to draw every part before fetching any more of the file.
fn required_levels(counts: &[[usize; 2]]) -> usize {
    counts.iter().map(|[count, first]| count - first).sum()
}

/// Lists the part and level of each voxel section in file order. Pass the result of
/// [`level_counts`]. Levels count from the finest.
///
/// First comes what every part needs to be drawn at all. Then the parts take turns, from coarse
/// to fine.
fn level_order(counts: &[[usize; 2]]) -> Vec<[usize; 2]> {
    let parts = || counts.iter().enumerate();
    let head = parts()
        .flat_map(|(part, &[count, first])| (first..count).rev().map(move |level| [part, level]));
    let most = counts.iter().map(|[_, first]| *first).max().unwrap_or(0);
    let steps = (1..=most).flat_map(|step| parts().map(move |(part, own)| (part, own[1], step)));
    let rest = steps.filter_map(|(part, first, step)| Some([part, first.checked_sub(step)?]));
    head.chain(rest).collect()
}

/// Copies complete rows into a typed vector. Rejects a partial final row.
fn rows<T: Pod>(bytes: &[u8]) -> Result<Vec<T>> {
    ensure!(
        bytes.len().is_multiple_of(size_of::<T>()),
        "a table ends partway through a row"
    );
    Ok(bytemuck::pod_collect_to_vec(bytes))
}

/// Decodes an RGBA8 PNG and deducts its uncompressed size from the remaining byte budget.
fn picture(bytes: &[u8], srgb: bool, memory: &mut u64) -> Result<Image> {
    // Check the final PNG chunk explicitly because the decoder accepts a truncated ending.
    const END: &[u8] = b"\0\0\0\0IEND\xae\x42\x60\x82";
    ensure!(bytes.ends_with(END), "an image is cut short");

    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::Png);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(LARGEST_IMAGE);
    limits.max_image_height = Some(LARGEST_IMAGE);
    // Allow four bytes per pixel for RGBA and another four for temporary storage.
    limits.max_alloc = Some(8 * u64::from(LARGEST_IMAGE).pow(2));
    reader.limits(limits);

    // Verify the format and remaining budget before allocating pixel storage.
    let decoder = reader.into_decoder()?;
    ensure!(
        decoder.color_type() == image::ColorType::Rgba8,
        "an image has the wrong format"
    );
    let left = memory.checked_sub(decoder.total_bytes());
    *memory = left.context(TOO_MANY_PIXELS)?;
    let picture = image::DynamicImage::from_decoder(decoder)?;
    Ok(Image {
        width: picture.width(),
        height: picture.height(),
        rgba: picture.into_bytes(),
        srgb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_part_gets_what_it_needs_to_be_drawn_first() {
        // The first part has no voxels, the third has fewer levels than the second, and the
        // coarsest level of the last is empty.
        let order = level_order(&[[0, 0], [3, 2], [1, 0], [3, 1]]);
        let head = [[1, 2], [2, 0], [3, 2], [3, 1]];
        let rest = [[1, 1], [3, 0], [1, 0]];
        assert_eq!(order, [&head[..], &rest[..]].concat());
        assert_eq!(level_order(&[[0, 0], [0, 0]]), [[0; 2]; 0]);
    }
}

//! Read and write combined models as `.voxmodel` files.
use super::{meshlets::validate, *};
use crate::{Image, ModelLayout, Part};
use image::ImageDecoder;
use pecania::workgroup::{EncodedMeshlet, MeshletHierarchy};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    io::{Cursor, Write},
    sync::atomic::{AtomicU64, Ordering},
};
use twox_hash::XxHash3_128;
use voxlets_bake::Voxels;

/// File signature ending in the format version.
const MAGIC: &[u8; 8] = b"VOXMODL1";
/// Header size in bytes, including the signature, fingerprint and section count.
const FRONT: usize = 8 + 16 + 4;
/// Bytes per table entry for the section kind, index, length and checksum.
const ENTRY: usize = 4 + 4 + 8 + 16;
/// Maximum width or height in pixels, checked before decoding.
const LARGEST_IMAGE: u32 = 16384;
/// Maximum total bytes of decoded RGBA pixels per model.
const MOST_PIXELS: u64 = 4 << 30;
const TOO_MANY_PIXELS: &str = "the images need more than 4 GiB of memory";

/// Pass width and height in pixels. Rejects oversized images or a total over 4 GiB.
pub(super) fn check_images(sizes: impl Iterator<Item = [u32; 2]>) -> Result<()> {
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
    Voxels,
    Image,
}

/// Meshlets and compressed triangle data for one surface.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FileLod {
    pub hierarchy: MeshletHierarchy,
    /// Location and size of each meshlet's lists in `stream`.
    pub table: Vec<EncodedMeshlet>,
    pub stream: Vec<u32>,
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
        validate(&self.hierarchy)?;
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
            ensure!(
                row.vertex_count == m.vertex_count
                    && row.triangle_count == m.triangle_count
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

/// Saved inputs for rebuilding the [`ModelLayout`] on load.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Description {
    scene: Scene,
    parts: Vec<Part>,
}

/// A combined model in CPU memory, ready to save as a `.voxmodel` file.
///
/// Read a bake from the GPU with [`ModelBaker::read`] or load file contents with
/// [`ModelFile::from_bytes`]. Use [`ModelBaker::upload`] to draw the model.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelFile {
    fingerprint: [u8; 16],
    layout: ModelLayout,
    vertices: BTreeMap<usize, Vec<Vertex>>,
    lods: Vec<FileLod>,
    voxels: Vec<Option<Voxels>>,
    images: Vec<Option<Image>>,
}

impl ModelFile {
    /// Rejects mismatched lists, invalid meshlet tables, missing or nonfinite vertices,
    /// oversized images and voxels from a different bake.
    pub(super) fn new(
        fingerprint: [u8; 16],
        layout: ModelLayout,
        vertices: BTreeMap<usize, Vec<Vertex>>,
        lods: Vec<FileLod>,
        voxels: Vec<Option<Voxels>>,
        images: Vec<Option<Image>>,
    ) -> Result<Self> {
        ensure!(
            lods.len() == layout.lods.len()
                && voxels.len() == layout.parts.len()
                && images.len() == layout.used_textures().len(),
            "the model has the wrong number of meshlets, voxels or images"
        );
        for (lod, info) in lods.iter().zip(&layout.lods) {
            lod.check(layout.scene.surfaces[info.surface].triangles)?;
            let vertices = vertices.get(&info.surface);
            ensure!(
                vertices.is_some_and(|v| !v.is_empty()),
                "some meshlets have no vertices"
            );
        }
        for vertices in vertices.values() {
            let values: &[f32] = bytemuck::cast_slice(vertices);
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "a vertex has a value that isn't a finite number"
            );
        }
        for (part, voxels) in layout.parts.iter().zip(&voxels) {
            ensure!(
                voxels.is_some() == part.policy.uses.voxlets(),
                "a part's voxels don't match its settings"
            );
            ensure!(
                voxels.iter().all(|v| v.source_hash() == fingerprint
                    && v.levels().iter().all(|l| l.fit() == part.policy.fit)),
                "a part's voxels belong to another bake"
            );
        }
        for (image, used) in images.iter().zip(layout.used_textures()) {
            ensure!(image.is_some() == used, "an image is missing or unused");
        }
        check_images(images.iter().flatten().map(|i| [i.width, i.height]))?;
        Ok(Self {
            fingerprint,
            layout,
            vertices,
            lods,
            voxels,
            images,
        })
    }

    /// Compare this with a fresh fingerprint of the source and settings to detect changes.
    pub fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }

    /// The scene, its parts and their placements.
    pub fn layout(&self) -> &ModelLayout {
        &self.layout
    }

    /// One entry per [`ModelLayout::parts`] item, with `None` for triangle-only parts.
    pub fn voxels(&self) -> &[Option<Voxels>] {
        &self.voxels
    }

    /// Images by material texture index. Unused slots contain `None`.
    pub fn images(&self) -> &[Option<Image>] {
        &self.images
    }

    /// Vertices for each surface with meshlets, keyed by its position in the scene.
    pub(super) fn vertices(&self) -> &BTreeMap<usize, Vec<Vertex>> {
        &self.vertices
    }

    pub(super) fn lods(&self) -> &[FileLod] {
        &self.lods
    }

    /// Required section kinds and indices in file order.
    fn sections(layout: &ModelLayout) -> Vec<(Kind, u32)> {
        let mut surfaces: Vec<_> = layout.lods.iter().map(|l| l.surface as u32).collect();
        surfaces.sort_unstable();
        surfaces.dedup();
        let mut sections = vec![(Kind::Description, 0)];
        sections.extend(surfaces.into_iter().map(|s| (Kind::Vertices, s)));
        for i in 0..layout.lods.len() as u32 {
            use Kind::*;
            let kinds = [Meshlets, Bounds, Groups, Nodes, EncodedTable, EncodedStream];
            sections.extend(kinds.map(|kind| (kind, i)));
        }
        let parts = (0..).zip(&layout.parts);
        let parts = parts.filter(|(_, p)| p.policy.uses.voxlets());
        sections.extend(parts.map(|(i, _)| (Kind::Voxels, i)));
        let used = (0..).zip(layout.used_textures());
        sections.extend(used.filter(|u| u.1).map(|(i, _)| (Kind::Image, i)));
        sections
    }

    /// Encodes a complete `.voxmodel` file in memory. Returns an error if a section
    /// can't be encoded.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let sections = Self::sections(&self.layout);
        let contents = sections
            .iter()
            .map(|&(kind, i)| self.section(kind, i as usize))
            .collect::<Result<Vec<_>>>()?;

        let size: usize = contents.iter().map(Vec::len).sum();
        let front = FRONT + ENTRY * sections.len() + 16;
        let mut bytes = Vec::with_capacity(front + size);
        bytes.extend(MAGIC);
        bytes.extend(self.fingerprint);
        bytes.extend((sections.len() as u32).to_le_bytes());
        for ((kind, i), content) in sections.into_iter().zip(&contents) {
            bytes.extend((kind as u32).to_le_bytes());
            bytes.extend(i.to_le_bytes());
            bytes.extend((content.len() as u64).to_le_bytes());
            bytes.extend(checksum(content));
        }
        bytes.extend(checksum(&bytes));
        for content in contents {
            bytes.extend(content);
        }
        Ok(bytes)
    }

    fn section(&self, kind: Kind, i: usize) -> Result<Vec<u8>> {
        let rows = |bytes: &[u8]| bytes.to_vec();
        Ok(match kind {
            Kind::Description => serde_json::to_vec(&Description {
                scene: self.layout.scene.clone(),
                parts: self.layout.parts.clone(),
            })?,
            Kind::Vertices => rows(bytemuck::cast_slice(&self.vertices[&i])),
            Kind::Meshlets => rows(bytemuck::cast_slice(&self.lods[i].hierarchy.meshlets)),
            Kind::Bounds => rows(bytemuck::cast_slice(&self.lods[i].hierarchy.bounds)),
            Kind::Groups => rows(bytemuck::cast_slice(&self.lods[i].hierarchy.groups)),
            Kind::Nodes => rows(bytemuck::cast_slice(&self.lods[i].hierarchy.nodes)),
            Kind::EncodedTable => rows(bytemuck::cast_slice(&self.lods[i].table)),
            Kind::EncodedStream => rows(bytemuck::cast_slice(&self.lods[i].stream)),
            Kind::Voxels => {
                let mut bytes = vec![];
                let voxels = self.voxels[i].as_ref();
                voxels.context("a part has no voxels")?.write(&mut bytes)?;
                bytes
            }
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
                bytes.into_inner()
            }
        })
    }

    /// Pass the complete contents of one `.voxmodel` file.
    ///
    /// Rejects unsupported versions, checksum failures, missing or unexpected sections
    /// and trailing bytes. Unpacking the meshlets can reveal additional errors.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let (fingerprint, sections) = split(bytes)?;
        let mut sections = sections.into_iter();
        let mut next = |kind: Kind, i: u32| -> Result<&[u8]> {
            let next = sections.next();
            let found = next.filter(|s| (s.kind, s.index) == (kind as u32, i));
            let found = found.with_context(|| format!("section {kind:?} {i} is missing"))?;
            Ok(found.bytes)
        };

        // Read the description first to determine the exact order of the remaining sections.
        let description = next(Kind::Description, 0)?;
        let Description { scene, parts } = serde_json::from_slice(description)?;
        let layout = ModelLayout::new(scene, parts)?;

        let mut file = Self {
            fingerprint,
            vertices: BTreeMap::new(),
            lods: vec![],
            voxels: vec![None; layout.parts.len()],
            images: vec![None; layout.used_textures().len()],
            layout,
        };
        let mut memory = MOST_PIXELS;
        for (kind, i) in Self::sections(&file.layout).into_iter().skip(1) {
            let bytes = next(kind, i)?;
            let at = i as usize;
            if kind == Kind::Meshlets {
                file.lods.push(FileLod {
                    hierarchy: Default::default(),
                    table: vec![],
                    stream: vec![],
                });
            }
            match kind {
                Kind::Description => unreachable!("skipped above"),
                Kind::Vertices => drop(file.vertices.insert(at, rows(bytes)?)),
                Kind::Meshlets => file.lods[at].hierarchy.meshlets = rows(bytes)?,
                Kind::Bounds => file.lods[at].hierarchy.bounds = rows(bytes)?,
                Kind::Groups => file.lods[at].hierarchy.groups = rows(bytes)?,
                Kind::Nodes => file.lods[at].hierarchy.nodes = rows(bytes)?,
                Kind::EncodedTable => file.lods[at].table = rows(bytes)?,
                Kind::EncodedStream => file.lods[at].stream = rows(bytes)?,
                Kind::Voxels => file.voxels[at] = Some(Voxels::decode(bytes)?),
                Kind::Image => {
                    let srgb = file.layout.is_color(at);
                    file.images[at] = Some(picture(bytes, srgb, &mut memory)?);
                }
            }
        }
        ensure!(sections.next().is_none(), "the file has extra sections");
        Self::new(
            file.fingerprint,
            file.layout,
            file.vertices,
            file.lods,
            file.voxels,
            file.images,
        )
    }

    /// Writes a `.voxmodel` file in an existing directory. Replaces the destination
    /// only after writing the whole model. Returns encoding and file system errors.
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

fn checksum(bytes: &[u8]) -> [u8; 16] {
    XxHash3_128::oneshot(bytes).to_le_bytes()
}

struct Section<'a> {
    kind: u32,
    index: u32,
    bytes: &'a [u8],
}

/// Verifies the header and section checksums before returning the fingerprint and sections.
fn split(bytes: &[u8]) -> Result<([u8; 16], Vec<Section<'_>>)> {
    ensure!(
        bytes.starts_with(MAGIC),
        "this isn't a .voxmodel file, or its version isn't supported"
    );
    let short = "the file is too short";
    let count = bytes.get(FRONT - 4..FRONT).context(short)?;
    let count = u32::from_le_bytes(count.try_into()?) as usize;
    let end = count.checked_mul(ENTRY).and_then(|n| n.checked_add(FRONT));
    let end = end.context(short)?;
    let stored = bytes.get(end..).and_then(|b| b.get(..16)).context(short)?;
    ensure!(
        checksum(&bytes[..end]) == *stored,
        "the start of the file is damaged"
    );

    let mut rest = &bytes[end + 16..];
    let mut sections = Vec::with_capacity(count);
    for entry in bytes[FRONT..end].as_chunks::<ENTRY>().0 {
        let word = |at: usize| u32::from_le_bytes(entry[at..at + 4].try_into().unwrap());
        let length = u64::from_le_bytes(entry[8..16].try_into()?);
        let length = usize::try_from(length)?;
        let (content, tail) = rest.split_at_checked(length).context(short)?;
        let [kind, index] = [word(0), word(4)];
        ensure!(
            checksum(content) == entry[16..],
            "section {kind} {index} is damaged"
        );
        sections.push(Section {
            kind,
            index,
            bytes: content,
        });
        rest = tail;
    }
    ensure!(rest.is_empty(), "the file has extra data at the end");
    Ok((bytes[8..24].try_into()?, sections))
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

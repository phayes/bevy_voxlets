//! Voxels as files hold them, with every size ready to copy to the GPU on its own.
use crate::{
    Error, Level, MAX_LEVELS, Result, Voxels,
    container::{self, Content, Section, Table},
    encoding::{Encoding, Profile},
    ranges::RangeSource,
    stream::{ENTRY_WORDS, Layout, LevelEntry, check_chain},
};
use std::{borrow::Cow, fmt, io::Write, sync::Arc};

/// Signature and version of `.voxlets` files.
const MAGIC: &[u8; 8] = b"VOXLETS\x01";

/// What the sections of a `.voxlets` file hold.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Kind {
    /// The result of [`StoredVoxels::describe`].
    Description = 1,
    /// The voxels of one size. The index counts from the finest.
    Level,
    /// The error of each region when it's replaced by coarser voxels, for all sizes.
    Errors,
}

/// One size of voxels, which may still be in its file.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredLevel {
    /// The grid, the bounds and the number of voxels, and the bytes they need on the GPU.
    pub entry: LevelEntry,
    pub layout: Layout,
    data: Data,
}

#[derive(Clone)]
pub(crate) enum Data {
    Memory(Arc<[u32]>),
    File {
        /// Only needed to load voxels to the GPU.
        #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
        source: Arc<dyn RangeSource>,
        section: Section,
    },
}

impl PartialEq for Data {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Memory(a), Self::Memory(b)) => a == b,
            (Self::File { section: a, .. }, Self::File { section: b, .. }) => a == b,
            _ => false,
        }
    }
}

impl fmt::Debug for Data {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::Memory(words) => write!(f, "Memory({} words)", words.len()),
            Self::File { section, .. } => section.fmt(f),
        }
    }
}

impl StoredLevel {
    /// Whether the voxels use a smaller format than [`Level::words`].
    pub fn packed(&self) -> bool {
        self.layout != Layout::default()
    }

    /// The voxels in the format of [`Self::layout`], or `None` if they are still in the file.
    pub fn words(&self) -> Option<&[u32]> {
        match &self.data {
            Data::Memory(words) => Some(words),
            Data::File { .. } => None,
        }
    }

    /// Bytes to read from the file before the voxels can be used. Zero if they are in memory.
    pub fn unread(&self) -> u64 {
        match &self.data {
            Data::Memory(_) => 0,
            Data::File { section, .. } => section.stored,
        }
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn data(&self) -> &Data {
        &self.data
    }
}

/// Voxels of every size, each in the format in which the GPU uses them.
///
/// The voxels can all be in memory, or still in a file that [`Self::open`] has opened. Load
/// those with a [`Streamer`](crate::streamer::Streamer) while drawing.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredVoxels {
    source: [u8; 16],
    /// Finest first.
    levels: Vec<StoredLevel>,
}

impl StoredVoxels {
    /// Prepares voxels for saving or drawing.
    ///
    /// Set `compact` to make them smaller in files and on the GPU, usually by a third to a half.
    /// This rounds their shading and density a little. The coarsest voxels keep their full
    /// precision, because meshes for very distant groups are made from them.
    pub fn new(voxels: &Voxels, compact: bool) -> Self {
        let profile = Profile::new(voxels);
        let count = voxels.levels().len();
        let last = pinned((0..count).map(|k| profile.occupied_bounds(k).is_none()));
        let levels = voxels.levels().iter().enumerate().map(|(k, level)| {
            let layout = if compact && k < last {
                Layout {
                    encoding: Encoding::Compact,
                    sparse: false,
                }
            } else {
                Layout::default()
            };
            let plan = profile.plan(level, k, layout.encoding, layout.sparse);
            let words = plan.encode(level);
            let shape = (level.grid(), level.fit());
            let bounds = profile.occupied_bounds(k);
            let [cells, bytes] = [level.occupied(), 4 * words.len()].map(|n| n as u32);
            StoredLevel {
                entry: LevelEntry::new(shape, bounds, cells, bytes),
                layout,
                data: Data::Memory(words.into()),
            }
        });
        Self {
            source: voxels.source_hash(),
            levels: levels.collect(),
        }
    }

    /// Finest first. There is always at least one.
    pub fn levels(&self) -> &[StoredLevel] {
        &self.levels
    }

    /// Identifies the model and settings that the voxels were baked from.
    pub fn source_hash(&self) -> [u8; 16] {
        self.source
    }

    /// Index of the coarsest size that has any voxels, or of the coarsest one if all are empty.
    pub fn coarsest(&self) -> usize {
        pinned(self.levels.iter().map(|l| l.entry.bounds.is_none()))
    }

    /// Returns `None` if some voxels are still in the file or in a compact format.
    pub fn voxels(&self) -> Option<Voxels> {
        let levels = self.levels.iter().map(|level| {
            let words = level.words().filter(|_| !level.packed())?.to_vec();
            Level::from_words(level.entry.grid, level.entry.fit, words).ok()
        });
        Voxels::exact(self.source, levels.collect::<Option<_>>()?).ok()
    }

    /// Everything about the voxels except their contents, for [`Self::from_description`].
    pub fn describe(&self) -> Vec<u8> {
        let words = self.levels.iter().flat_map(|level| {
            let own = level.entry.to_words().into_iter();
            own.chain([level.layout.tag()])
        });
        words.flat_map(u32::to_le_bytes).collect()
    }

    /// Combines a description with the data of each size, finest first. `level` gives the
    /// section with the voxels and, if they have been read, the section's bytes in the file.
    /// The others are read from `source` later.
    ///
    /// Returns an error if anything is damaged or doesn't match the description.
    pub fn from_description<'a>(
        source: [u8; 16],
        description: &[u8],
        file: Option<&Arc<dyn RangeSource>>,
        mut level: impl FnMut(usize) -> Option<(Section, Option<&'a [u8]>)>,
    ) -> Result<Self> {
        let mut levels = vec![];
        for (k, (entry, layout)) in read_description(description)?.into_iter().enumerate() {
            let (section, stored) = level(k).ok_or(Error::Invalid("some voxels are missing"))?;
            if section.decoded != u64::from(entry.field_bytes) {
                return Err(Error::Invalid("voxels don't match their description"));
            }
            let data = match (stored, file) {
                (Some(stored), _) => {
                    let bytes = section.decode(stored)?;
                    entry.check_field(layout, &bytes)?;
                    Data::Memory(bytemuck::pod_collect_to_vec(&bytes).into())
                }
                (None, Some(source)) => Data::File {
                    source: source.clone(),
                    section,
                },
                (None, None) => return Err(Error::Invalid("some voxels are missing")),
            };
            levels.push(StoredLevel {
                entry,
                layout,
                data,
            });
        }
        Ok(Self { source, levels })
    }

    /// Writes a `.voxlets` file. The voxels are compressed if the `zstd` feature is enabled.
    ///
    /// Returns an error if some voxels are still in another file.
    pub fn write(&self, out: impl Write) -> Result<()> {
        self.write_with(None, out)
    }

    fn write_with(&self, errors: Option<Vec<u8>>, out: impl Write) -> Result<()> {
        let mut contents = vec![Content {
            kind: Kind::Description as u32,
            index: 0,
            bytes: self.describe().into(),
        }];
        for (k, level) in self.levels.iter().enumerate().rev() {
            let words = level.words();
            let words = words.ok_or(Error::Invalid("the voxels haven't been loaded"))?;
            contents.push(Content {
                kind: Kind::Level as u32,
                index: k as u32,
                bytes: Cow::Borrowed(bytemuck::cast_slice(words)),
            });
        }
        contents.extend(errors.map(|errors| Content {
            kind: Kind::Errors as u32,
            index: 0,
            bytes: errors.into(),
        }));
        let head = 1 + self.levels.len() - self.coarsest();
        container::write((MAGIC, self.source), contents, head, out)
    }

    /// Reads a complete `.voxlets` file.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let table = Table::decode(MAGIC, bytes)?;
        if table.file_len() != bytes.len() as u64 {
            return Err(Error::Invalid("the file has the wrong length"));
        }
        Self::assemble(&table, bytes, None)
    }

    /// Opens a `.voxlets` file and reads its coarsest voxels. The others are read when a
    /// [`Streamer`](crate::streamer::Streamer) needs them.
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
        // The coarsest voxels follow the description. Region errors may come last.
        let mut sections = table.sections.iter();
        let is = |section: &&Section, kind, k: usize| {
            (section.kind, section.index as usize) == (kind as u32, k)
        };
        let first = sections.next().filter(|s| is(s, Kind::Description, 0));
        let first = first.ok_or(Error::Invalid("the voxels have no description"))?;
        let stored = first.within(bytes);
        let description = first.decode(stored.ok_or(Error::Invalid("the file is too short"))?)?;
        let levels: Vec<_> = sections.collect();
        let count = levels
            .iter()
            .filter(|s| s.kind == Kind::Level as u32)
            .count();
        let known = levels[count..].is_empty()
            || (levels.len() == count + 1 && is(&levels[count], Kind::Errors, 0));
        if !known || count * DESCRIBED != description.len() {
            return Err(Error::Invalid("the file has the wrong sections"));
        }
        Self::from_description(table.fingerprint, &description, source, |k| {
            let section = levels.get(count.checked_sub(k + 1)?)?;
            is(section, Kind::Level, k).then(|| (**section, section.within(bytes)))
        })
    }
}

/// Bytes that describe each size of voxels.
const DESCRIBED: usize = 4 * (ENTRY_WORDS + 1);

fn read_description(bytes: &[u8]) -> Result<Vec<(LevelEntry, Layout)>> {
    let (rows, rest) = bytes.as_chunks::<DESCRIBED>();
    if !rest.is_empty() || !(1..=MAX_LEVELS).contains(&rows.len()) {
        return Err(Error::Invalid("the voxels have an invalid description"));
    }
    let rows = rows.iter().map(|row| {
        let words: [u32; ENTRY_WORDS + 1] = bytemuck::pod_read_unaligned(row);
        let [own @ .., tag] = &words;
        let entry = LevelEntry::from_words(own)?;
        let bytes = u64::from(entry.field_bytes);
        if bytes == 0 || bytes % 4 != 0 || bytes > entry.most_bytes() {
            return Err(Error::Invalid("the voxels have an invalid size"));
        }
        // The shaders can't draw these.
        let layout = Layout::from_tag(*tag)?;
        if layout.sparse {
            return Err(Error::Invalid("the voxels have an unsupported format"));
        }
        Ok((entry, layout))
    });
    let rows = rows.collect::<Result<Vec<_>>>()?;
    let entries: Vec<_> = rows.iter().map(|row| row.0).collect();
    check_chain(&entries)?;
    Ok(rows)
}

/// Pass whether each size is empty, finest first. See [`StoredVoxels::coarsest`].
fn pinned(empty: impl DoubleEndedIterator<Item = bool> + ExactSizeIterator) -> usize {
    let last = empty.len() - 1;
    empty
        .enumerate()
        .rfind(|(_, e)| !e)
        .map_or(last, |(k, _)| k)
}

impl Voxels {
    /// Writes a `.voxlets` file. The voxels are compressed if the `zstd` feature is enabled.
    pub fn write(&self, out: impl Write) -> Result<()> {
        let errors = self.errors.iter().flatten().copied();
        let errors = errors.flat_map(f32::to_le_bytes).collect();
        StoredVoxels::new(self, false).write_with(Some(errors), out)
    }

    /// Reads a complete `.voxlets` file. Returns an error if its voxels are in a compact format.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let table = Table::decode(MAGIC, bytes)?;
        let voxels = StoredVoxels::from_bytes(bytes)?.voxels();
        let voxels = voxels.ok_or(Error::Invalid("the voxels are in a compact format"))?;
        let last = table.sections.last();
        let Some(section) = last.filter(|s| s.kind == Kind::Errors as u32) else {
            return Ok(voxels);
        };

        // One value for each block of every size except the finest.
        let range = section.range();
        let stored = &bytes[range.start as usize..range.end as usize];
        let errors: Vec<f32> = match section.decode(stored)? {
            bytes if bytes.len() % 4 == 0 => bytemuck::pod_collect_to_vec(&bytes),
            _ => return Err(Error::Invalid("region errors have the wrong length")),
        };
        let mut rest = &errors[..];
        let mut own = vec![];
        for parent in voxels.levels().iter().skip(1) {
            let blocks = parent.grid().cells() as usize / 64;
            let split = rest.split_at_checked(blocks);
            let split = split.ok_or(Error::Invalid("region errors have the wrong length"))?;
            own.push(split.0.to_vec());
            rest = split.1;
        }
        if !rest.is_empty() {
            return Err(Error::Invalid("region errors have the wrong length"));
        }
        Self::from_calibrated(voxels.source, voxels.levels, own)
    }
}

/// Checks voxels while they are unpacked piece by piece. See [`FieldCheck`].
#[cfg(feature = "gpu")]
impl StoredLevel {
    pub(crate) fn check(&self) -> crate::stream::FieldCheck {
        crate::stream::FieldCheck::new(self.entry, self.layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fit, Grid, cluster_grid};
    use glam::{UVec3, Vec3};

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
        Voxels::exact([7; 16], levels).unwrap()
    }

    fn saved(voxels: &StoredVoxels) -> Vec<u8> {
        let mut bytes = vec![];
        voxels.write(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn files_give_back_the_same_voxels() {
        for faint in [false, true] {
            let voxels = sample(faint);
            for compact in [false, true] {
                let stored = StoredVoxels::new(&voxels, compact);
                let back = StoredVoxels::from_bytes(&saved(&stored)).unwrap();
                assert_eq!(back, stored);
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
        let table = Table::decode(MAGIC, &bytes).unwrap();
        let build = |description: &[u8]| {
            StoredVoxels::from_description([7; 16], description, None, |k| {
                let section = table.sections[3 - k];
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
        for faint in [false, true] {
            let stored = StoredVoxels::new(&sample(faint), false);
            let source: Arc<dyn RangeSource> =
                Arc::new(crate::ranges::MemoryRanges(saved(&stored).into()));
            let opened = pollster::block_on(StoredVoxels::open(source)).unwrap();
            for (k, (a, b)) in opened.levels().iter().zip(stored.levels()).enumerate() {
                assert_eq!((a.entry, a.layout), (b.entry, b.layout));
                let ready = k >= stored.coarsest();
                assert_eq!(a.words(), b.words().filter(|_| ready));
                assert_eq!(a.unread() == 0, ready);
            }
            assert!(opened.voxels().is_none());
            assert!(opened.write(&mut vec![]).is_err());
        }
    }
}

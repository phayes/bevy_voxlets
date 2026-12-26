//! Voxels as files hold them, with every size ready to copy to the GPU on its own.
use super::{
    container::{Codec, Section},
    entry::{ENTRY_WORDS, FieldCheck, LevelEntry, check_chain},
    ranges::RangeSource,
};
use crate::voxels::{
    Error, Level, MAX_LEVELS, Result, Voxels,
    encoding::{Encoding, Profile},
};
use std::{fmt, sync::Arc};

/// One size of voxels, which may still be in its file.
#[derive(Clone, Debug, PartialEq)]
pub struct StoredLevel {
    /// The grid, the bounds and the number of voxels, and the bytes they need on the GPU.
    pub entry: LevelEntry,
    pub encoding: Encoding,
    data: Data,
}

#[derive(Clone)]
enum Data {
    Memory(Arc<[u32]>),
    File {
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
        self.encoding != Encoding::Original
    }

    /// The voxels in the format of [`Self::encoding`], or `None` if they are still in the file.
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

    /// Fetches this level without unpacking it. For a resident level this borrows
    /// the data without a copy. Use [`LevelBytes::decode`] to check and unpack it.
    pub async fn read(&self) -> Result<LevelBytes<'_>> {
        let stored = match &self.data {
            Data::Memory(_) => Vec::new(),
            Data::File { source, section } => source.read(section.range()).await?,
        };
        Ok(LevelBytes {
            level: self,
            stored,
        })
    }
}

/// Bytes fetched for one voxel level. Decode into an application buffer or an upload buffer.
pub struct LevelBytes<'a> {
    level: &'a StoredLevel,
    stored: Vec<u8>,
}

impl LevelBytes<'_> {
    /// Writes the field in order, a whole number of words at a time. The result
    /// still uses the level's [`StoredLevel::encoding`]. Discard output on error.
    pub fn decode(&self, mut write: impl FnMut(&[u8])) -> Result<()> {
        match &self.level.data {
            Data::Memory(words) => {
                write(bytemuck::cast_slice(words));
                Ok(())
            }
            Data::File { section, .. } => {
                if section.decoded != u64::from(self.level.entry.field_bytes) {
                    return Err(Error::Invalid("voxels don't match their description"));
                }
                let mut check = FieldCheck::new(self.level.entry, self.level.encoding);
                section.decode_parts(&self.stored, |bytes| {
                    check.feed(bytes)?;
                    write(bytes);
                    Ok(())
                })?;
                check.finish()
            }
        }
    }
}

/// Voxels of every size, each in the format in which the GPU uses them.
///
/// The voxels can all be in memory, or still in a model opened for streaming. Load
/// deferred levels with [`StoredLevel::read`].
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
            let encoding = if compact && k < last {
                Encoding::Compact
            } else {
                Encoding::Original
            };
            let words = profile.plan(level, encoding).encode(level);
            let entry = LevelEntry {
                grid: level.grid(),
                fit: level.fit(),
                bounds: profile.occupied_bounds(k),
                occupied: level.occupied() as u32,
                field_bytes: 4 * words.len() as u32,
            };
            StoredLevel {
                entry,
                encoding,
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
        Voxels::new(self.source, levels.collect::<Option<_>>()?).ok()
    }

    /// Everything about the voxels except their contents, for [`Self::from_description`].
    pub fn describe(&self) -> Vec<u8> {
        let words = self.levels.iter().flat_map(|level| {
            let own = level.entry.to_words().into_iter();
            own.chain([level.encoding as u32])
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
        for (k, (entry, encoding)) in read_description(description)?.into_iter().enumerate() {
            let (section, stored) = level(k).ok_or(Error::Invalid("some voxels are missing"))?;
            // Validate the size before a deferred read asks the source for a buffer.
            // The writer uses compression only when it reduces the field size.
            let fits = match section.codec {
                Codec::Raw => section.stored == section.decoded,
                Codec::Zstd => (1..=section.decoded).contains(&section.stored),
            };
            if !fits || section.decoded != u64::from(entry.field_bytes) {
                return Err(Error::Invalid("voxels don't match their description"));
            }
            let data = match (stored, file) {
                (Some(stored), _) => {
                    let bytes = section.decode(stored)?;
                    let mut check = FieldCheck::new(entry, encoding);
                    check.feed(&bytes)?;
                    check.finish()?;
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
                encoding,
                data,
            });
        }
        Ok(Self { source, levels })
    }
}

/// Bytes that describe each size of voxels.
const DESCRIBED: usize = 4 * (ENTRY_WORDS + 1);

fn read_description(bytes: &[u8]) -> Result<Vec<(LevelEntry, Encoding)>> {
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
        Ok((entry, Encoding::from_tag(*tag)?))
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

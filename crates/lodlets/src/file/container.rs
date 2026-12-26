//! The layout of a `.lodlets` file, with a table, then separate sections of data.
//!
//! Each section can be read, checked and unpacked without the others. The *head* of a file ends
//! with the last section that is needed to show anything at all, so one read is enough to start.
use super::ranges::RangeSource;
use crate::voxels::{Error, Result};
use std::{borrow::Cow, io::Write, ops::Range};
use twox_hash::XxHash3_128;

/// Bytes before the table: signature, fingerprint, number of sections and length of the head.
const FRONT: usize = 8 + 16 + 4 + 8;
/// Checked before a damaged file can ask for a huge table.
const MOST_SECTIONS: usize = 1 << 20;
/// Bytes per table entry: kind, index, codec, stored length, unpacked length and checksum.
const ENTRY: usize = 4 + 4 + 4 + 8 + 8 + 16;
/// Bytes of the checksum after the table.
const CHECK: usize = 16;
/// Most memory to set aside at once for a length that a file claims to have.
const STEP: usize = 64 << 20;
/// Sections shorter than this are never compressed.
const SMALL: usize = 4 << 10;
/// Zstandard level. Higher levels take much longer and save little.
const EFFORT: i32 = 9;

/// A section to write.
pub struct Content<'a> {
    pub kind: u32,
    pub index: u32,
    pub bytes: Cow<'a, [u8]>,
}

/// How a section is stored in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Codec {
    Raw = 0,
    /// Compressed as a single Zstandard frame.
    Zstd = 1,
}

/// Where a section is in its file, and how to check and unpack it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Section {
    pub kind: u32,
    pub index: u32,
    pub codec: Codec,
    pub offset: u64,
    /// Length in the file.
    pub stored: u64,
    /// Length after unpacking.
    pub decoded: u64,
    checksum: [u8; 16],
}

/// The table at the start of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    /// Identifies the source model and the settings it was baked with.
    pub fingerprint: [u8; 16],
    /// Length of the head, which starts with this table.
    pub head: u64,
    /// In file order.
    pub sections: Vec<Section>,
}

fn checksum(bytes: &[u8]) -> [u8; 16] {
    XxHash3_128::oneshot(bytes).to_le_bytes()
}

/// Compresses a section if that makes it clearly smaller.
fn pack(bytes: &[u8]) -> Result<Option<Vec<u8>>> {
    if bytes.len() < SMALL {
        return Ok(None);
    }
    let packed = super::frames::compress(bytes, EFFORT)?;
    Ok(Some(packed).filter(|packed| packed.len() <= bytes.len() - bytes.len() / 16))
}

/// Writes a file. `magic` identifies its type and version. The first `head` sections make up the
/// head.
///
/// Sections use Zstandard when it reduces their size enough.
///
/// Panics if there are fewer than `head` sections.
pub fn write<'a>(
    (magic, fingerprint): (&[u8; 8], [u8; 16]),
    contents: impl IntoIterator<Item = Content<'a>>,
    head: usize,
    mut out: impl Write,
) -> Result<()> {
    // Compress everything first, because the table comes before the data.
    let packed = contents.into_iter().map(|content| {
        let packed = pack(&content.bytes)?;
        Ok((content, packed))
    });
    let packed = packed.collect::<Result<Vec<_>>>()?;
    fn stored<'a>((content, packed): &'a (Content, Option<Vec<u8>>)) -> &'a [u8] {
        packed.as_deref().unwrap_or(&content.bytes)
    }
    if packed.len() > MOST_SECTIONS {
        return Err(Error::Invalid("too many sections"));
    }
    let count = packed.len() as u32;

    let table = FRONT + ENTRY * packed.len() + CHECK;
    let data: usize = packed[..head].iter().map(|p| stored(p).len()).sum();
    let mut front = Vec::with_capacity(table);
    front.extend(magic);
    front.extend(fingerprint);
    front.extend(count.to_le_bytes());
    front.extend(((table + data) as u64).to_le_bytes());
    for own in &packed {
        let (content, bytes) = (&own.0, stored(own));
        let codec = if own.1.is_some() {
            Codec::Zstd
        } else {
            Codec::Raw
        };
        front.extend(content.kind.to_le_bytes());
        front.extend(content.index.to_le_bytes());
        front.extend((codec as u32).to_le_bytes());
        front.extend((bytes.len() as u64).to_le_bytes());
        front.extend((content.bytes.len() as u64).to_le_bytes());
        front.extend(checksum(bytes));
    }
    front.extend(checksum(&front));

    out.write_all(&front)?;
    for own in &packed {
        out.write_all(stored(own))?;
    }
    Ok(())
}

/// Returns the length of the front and the table, including its checksum. Returns an error if
/// the file has another type or version, or an unreasonable number of sections.
fn table_len(magic: &[u8; 8], front: &[u8; FRONT]) -> Result<usize> {
    if front[..8] != *magic {
        return Err(Error::Invalid("unknown file type or version"));
    }
    let count = word(front, 24) as usize;
    if count > MOST_SECTIONS {
        return Err(Error::Invalid("too many sections"));
    }
    Ok(FRONT + ENTRY * count + CHECK)
}

fn number(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|i| bytes[at + i]))
}

/// Reads the head of a file, and nothing else. Returns the table and all bytes of the head.
pub async fn open(magic: &[u8; 8], source: &dyn RangeSource) -> Result<(Table, Vec<u8>)> {
    let mut head = source.read(0..FRONT as u64).await?;
    let front = head.first_chunk::<FRONT>();
    let front = front.ok_or(Error::Invalid("the file is too short"))?;
    let end = table_len(magic, front)? as u64;
    head.extend(source.read(FRONT as u64..end).await?);

    // Trust the length of the head only after checking the table. Even then, read in steps, so
    // that a made-up length fails at the end of the file instead of asking for that much memory.
    let table = Table::decode(magic, &head)?;
    while (head.len() as u64) < table.head {
        let start = head.len() as u64;
        let bytes = source
            .read(start..table.head.min(start + STEP as u64))
            .await?;
        if bytes.is_empty() {
            return Err(Error::Invalid("the file is too short"));
        }
        head.extend(bytes);
    }
    if head.len() as u64 != table.head {
        return Err(Error::Invalid("the start of the file has the wrong length"));
    }
    Ok((table, head))
}

impl Table {
    /// Reads the table from the start of a file. More of the file may follow.
    ///
    /// Returns an error if the table is damaged, or if the file has another type or version.
    pub fn decode(magic: &[u8; 8], bytes: &[u8]) -> Result<Self> {
        let short = Error::Invalid("the file is too short");
        let Some(front) = bytes.first_chunk::<FRONT>() else {
            return Err(short);
        };
        let head = number(front, FRONT - 8);
        let data = table_len(magic, front)?;
        let Some((table, check)) = bytes
            .get(..data)
            .and_then(|b| b.split_last_chunk::<CHECK>())
        else {
            return Err(short);
        };
        if checksum(table) != *check {
            return Err(Error::Invalid("the start of the file is damaged"));
        }

        // Sections follow each other without gaps.
        let mut next = data as u64;
        let mut reaches = next == head;
        let mut sections = Vec::new();
        for entry in table[FRONT..].as_chunks::<ENTRY>().0 {
            let section = Section {
                kind: word(entry, 0),
                index: word(entry, 4),
                codec: match word(entry, 8) {
                    0 => Codec::Raw,
                    1 => Codec::Zstd,
                    _ => return Err(Error::Invalid("unknown compression")),
                },
                offset: next,
                stored: number(entry, 12),
                decoded: number(entry, 20),
                checksum: std::array::from_fn(|i| entry[28 + i]),
            };
            let end = next.checked_add(section.stored);
            next = end.ok_or(Error::Invalid("section length"))?;
            reaches |= next == head;
            sections.push(section);
        }
        if !reaches {
            return Err(Error::Invalid("the start of the file has the wrong length"));
        }
        Ok(Self {
            fingerprint: std::array::from_fn(|i| front[8 + i]),
            head,
            sections,
        })
    }

    /// Length of the whole file.
    pub fn file_len(&self) -> u64 {
        let table = (FRONT + ENTRY * self.sections.len() + CHECK) as u64;
        self.sections.last().map_or(table, |s| s.range().end)
    }
}

impl Section {
    /// Where the section is in the file.
    pub fn range(&self) -> Range<u64> {
        self.offset..self.offset + self.stored
    }

    /// Finds the section in the bytes at the start of its file, such as those from [`open`].
    /// Returns `None` if they end too early.
    pub fn within<'a>(&self, start: &'a [u8]) -> Option<&'a [u8]> {
        let range = self.range();
        start.get(usize::try_from(range.start).ok()?..usize::try_from(range.end).ok()?)
    }

    /// Returns an error if these bytes from [`Self::range`] are damaged.
    pub fn verify(&self, stored: &[u8]) -> Result<()> {
        if stored.len() as u64 != self.stored
            || (self.codec == Codec::Raw && self.stored != self.decoded)
        {
            return Err(Error::Invalid("section length"));
        }
        if checksum(stored) != self.checksum {
            return Err(Error::Invalid("a section is damaged"));
        }
        Ok(())
    }

    /// Checks and unpacks the section. Pass the bytes at [`Self::range`].
    pub fn decode<'a>(&self, stored: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        self.verify(stored)?;
        if self.codec == Codec::Raw {
            return Ok(Cow::Borrowed(stored));
        }
        let length = usize::try_from(self.decoded).map_err(|_| Error::Invalid("section length"))?;
        // Grow with the data, because a made-up length could ask for any amount of memory.
        let mut out = Vec::with_capacity(length.min(STEP));
        unpack_parts(stored, length, |bytes| {
            out.extend(bytes);
            Ok(())
        })?;
        Ok(Cow::Owned(out))
    }

    /// Like [`Self::decode`], but hands the data over in several pieces. All of them are whole
    /// 32-bit words if the section is. This needs little memory, however large the section is.
    /// Discard the pieces after an error.
    pub fn decode_parts(
        &self,
        stored: &[u8],
        mut sink: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        self.verify(stored)?;
        if self.codec == Codec::Raw {
            return sink(stored);
        }
        let length = usize::try_from(self.decoded).map_err(|_| Error::Invalid("section length"))?;
        unpack_parts(stored, length, sink)
    }
}

fn unpack_parts(stored: &[u8], length: usize, sink: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    super::frames::decompress_parts(stored, length, &mut vec![0; 64 << 10], sink)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAGIC: &[u8; 8] = b"TESTING1";

    /// Three sections, of which the first two are in the head. The last one compresses well.
    fn file() -> (Vec<u8>, [Vec<u8>; 3]) {
        let noise = |n: u32| n.wrapping_mul(0x9e37_79b9).to_le_bytes();
        let contents = [
            b"start".to_vec(),
            (0..2000).flat_map(noise).collect(),
            vec![7; 100_000],
        ];
        let sections = (0..).zip(&contents).map(|(i, bytes)| Content {
            kind: 10 + i,
            index: i,
            bytes: bytes.into(),
        });
        let mut out = vec![];
        write((MAGIC, [3; 16]), sections, 2, &mut out).unwrap();
        (out, contents)
    }

    #[test]
    fn sections_come_back_as_written() {
        let (bytes, contents) = file();
        let table = Table::decode(MAGIC, &bytes).unwrap();
        assert_eq!(table.fingerprint, [3; 16]);
        assert_eq!(table.file_len(), bytes.len() as u64);
        for ((i, section), content) in (0..).zip(&table.sections).zip(&contents) {
            assert_eq!((section.kind, section.index), (10 + i, i));
            let range = section.range();
            let stored = &bytes[range.start as usize..range.end as usize];
            assert!(*section.decode(stored).unwrap() == content[..]);
            let mut parts: Vec<u8> = vec![];
            let collect = |bytes: &[u8]| {
                parts.extend(bytes);
                Ok(())
            };
            section.decode_parts(stored, collect).unwrap();
            assert!(parts == content[..]);
        }

        // Only the last section is worth compressing.
        let codecs: Vec<_> = table.sections.iter().map(|s| s.codec).collect();
        let last = if true { Codec::Zstd } else { Codec::Raw };
        assert_eq!(codecs, [Codec::Raw, Codec::Raw, last]);
    }

    /// A file that fails the test when anything after its head is read.
    struct Fenced(crate::ranges::MemoryRanges, u64);

    impl RangeSource for Fenced {
        fn read(&self, range: Range<u64>) -> crate::ranges::RangeFuture<'_> {
            assert!(range.end <= self.1, "read past the head");
            self.0.read(range)
        }
    }

    #[test]
    fn opening_reads_only_the_head() {
        let (bytes, _) = file();
        let whole = Table::decode(MAGIC, &bytes).unwrap();
        assert_eq!(whole.head, whole.sections[1].range().end);
        let end = whole.head as usize;
        let open = |bytes: &[u8]| {
            let source = Fenced(crate::ranges::MemoryRanges(bytes.into()), whole.head);
            pollster::block_on(super::open(MAGIC, &source))
        };
        assert_eq!(open(&bytes).unwrap(), (whole.clone(), bytes[..end].into()));
        assert!(open(&bytes[..end]).is_ok());
        assert!(open(&bytes[..end - 1]).is_err());
    }

    /// Changes a number in the table entry of section `i`, and repairs the checksum.
    fn forge(bytes: &mut [u8], i: usize, at: usize, value: u64) {
        let at = FRONT + ENTRY * i + at;
        bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        let end = FRONT + ENTRY * word(bytes, 24) as usize;
        let check = checksum(&bytes[..end]);
        bytes[end..end + CHECK].copy_from_slice(&check);
    }

    /// A file that fails the test when a read asks for too much memory at once.
    struct Careful(crate::ranges::MemoryRanges);

    impl RangeSource for Careful {
        fn read(&self, range: Range<u64>) -> crate::ranges::RangeFuture<'_> {
            assert!(range.end - range.start <= STEP as u64, "a huge read");
            self.0.read(range)
        }
    }

    #[test]
    fn opening_a_model_rejects_invalid_deferred_lengths_before_reading_the_level() {
        use crate::{ModelFile, ranges::MemoryRanges};
        use std::sync::Arc;

        let bytes = include_bytes!("../../tests/fixtures/card.lodlets");
        let table = Table::decode(crate::file::MAGIC, bytes).unwrap();
        let last = table.sections.len() - 1;
        let level = table.sections[last];
        assert_eq!(level.offset, table.head);
        let head = &bytes[..table.head as usize];
        let open = |data: &[u8]| {
            let file = Fenced(MemoryRanges(data.into()), table.head);
            pollster::block_on(ModelFile::open(Arc::new(file)))
        };
        assert!(open(head).is_ok());

        let size = level.decoded;
        for (codec, stored, decoded) in [
            (Codec::Raw, size - 1, size),
            (Codec::Raw, size + 1, size),
            (Codec::Raw, size + 4, size + 4),
            (Codec::Zstd, 0, size),
            (Codec::Zstd, size + 1, size),
        ] {
            let mut bad = head.to_vec();
            let at = FRONT + ENTRY * last + 8;
            bad[at..at + 4].copy_from_slice(&(codec as u32).to_le_bytes());
            forge(&mut bad, last, 12, stored);
            forge(&mut bad, last, 20, decoded);
            assert!(
                open(&bad).is_err(),
                "{codec:?}, {stored} stored, {decoded} decoded"
            );
        }
    }

    #[test]
    fn made_up_lengths_are_errors() {
        // More than any computer has. Setting this much memory aside would end the process.
        const HUGE: u64 = 1 << 50;
        let (bytes, _) = file();
        let table = Table::decode(MAGIC, &bytes).unwrap();

        // The head claims to be huge, and so does its last section.
        let mut long = bytes.clone();
        let head = table.head - table.sections[1].stored + HUGE;
        long[FRONT - 8..FRONT].copy_from_slice(&head.to_le_bytes());
        forge(&mut long, 1, 12, HUGE);
        assert_eq!(Table::decode(MAGIC, &long).unwrap().head, head);
        let source = Careful(crate::ranges::MemoryRanges(long.into()));
        assert!(pollster::block_on(open(MAGIC, &source)).is_err());

        // A section claims to be huge once it's unpacked.
        for i in 0..3 {
            let mut large = bytes.clone();
            forge(&mut large, i, 20, HUGE);
            let section = Table::decode(MAGIC, &large).unwrap().sections[i];
            assert_eq!(section.decoded, HUGE);
            let range = section.range();
            let stored = &large[range.start as usize..range.end as usize];
            assert!(section.decode(stored).is_err());
        }
    }

    #[test]
    fn damage_is_found() {
        let (bytes, _) = file();
        let table = Table::decode(MAGIC, &bytes).unwrap();
        let start = table.sections[0].offset as usize;
        for i in 0..start {
            let mut bad = bytes.clone();
            bad[i] ^= 1;
            assert!(Table::decode(MAGIC, &bad).is_err(), "byte {i}");
            assert!(Table::decode(MAGIC, &bytes[..i]).is_err(), "{i} bytes");
        }
        for section in &table.sections {
            let range = section.range();
            let stored = &bytes[range.start as usize..range.end as usize];
            for i in [0, stored.len() / 2, stored.len() - 1] {
                let mut bad = stored.to_vec();
                bad[i] ^= 1;
                assert!(section.decode(&bad).is_err());
                assert!(section.decode(&stored[..i]).is_err());
            }
        }
    }
}

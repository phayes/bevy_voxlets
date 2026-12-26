//! Reads parts of a file from disk, memory or anywhere else.
use std::{fs::File, future::Future, io, ops::Range, path::Path, pin::Pin, sync::Arc};

/// A read in progress. It gives exactly the requested bytes, or an error.
pub type RangeFuture<'a> = Pin<Box<dyn Future<Output = io::Result<Vec<u8>>> + Send + 'a>>;

/// Somewhere to read parts of one file from, such as a disk or a web server.
///
/// The file must not change while it's in use. Give a changed file a new source.
///
/// A read that is no longer needed is dropped. If yours blocks its thread instead of waiting,
/// it keeps that thread busy until it returns.
pub trait RangeSource: Send + Sync + 'static {
    /// Reads these bytes. Return an error if the file is too short.
    fn read(&self, range: Range<u64>) -> RangeFuture<'_>;
}

/// Reads parts of a file on disk. Reads block their thread, and only work on Unix and Windows.
pub struct FileRanges {
    file: File,
    len: u64,
}

impl FileRanges {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }

    #[cfg(unix)]
    fn fill(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(&self.file, out, offset)
    }

    #[cfg(windows)]
    fn fill(&self, mut offset: u64, mut out: &mut [u8]) -> io::Result<()> {
        while !out.is_empty() {
            let n = std::os::windows::fs::FileExt::seek_read(&self.file, out, offset)?;
            if n == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            offset += n as u64;
            out = &mut out[n..];
        }
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    fn fill(&self, _: u64, _: &mut [u8]) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
}

/// The number of bytes in a range. Returns an error if it ends before it starts.
fn length(range: &Range<u64>) -> io::Result<usize> {
    range
        .end
        .checked_sub(range.start)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| io::ErrorKind::InvalidInput.into())
}

impl RangeSource for FileRanges {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            let len = length(&range)?;
            if range.end > self.len {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            let mut out = Vec::new();
            out.try_reserve_exact(len)
                .map_err(|_| io::ErrorKind::OutOfMemory)?;
            out.resize(len, 0);
            self.fill(range.start, &mut out)?;
            Ok(out)
        })
    }
}

/// Reads parts of a file that is already in memory.
pub struct MemoryRanges(pub Arc<[u8]>);

impl RangeSource for MemoryRanges {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            let start = usize::try_from(range.start).unwrap_or(usize::MAX);
            let end = start.saturating_add(length(&range)?);
            let bytes = self.0.get(start..end);
            bytes
                .map(<[u8]>::to_vec)
                .ok_or_else(|| io::ErrorKind::UnexpectedEof.into())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_and_memory_give_the_same_bytes() {
        let bytes: Vec<u8> = (0..100).collect();
        let path = std::env::temp_dir().join(format!("voxlets-ranges-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let sources: [Box<dyn RangeSource>; 2] = [
            Box::new(FileRanges::open(&path).unwrap()),
            Box::new(MemoryRanges(bytes.clone().into())),
        ];
        for source in sources {
            let read = |range| pollster::block_on(source.read(range));
            assert_eq!(read(8..40).unwrap(), bytes[8..40]);
            assert!(read(100..100).unwrap().is_empty());
            assert!(read(8..101).is_err());
            assert!(read(101..101).is_err());
            assert!(read(0..u64::MAX).is_err());
            #[expect(clippy::reversed_empty_ranges)]
            let backwards = read(40..8);
            assert!(backwards.is_err());
        }
        std::fs::remove_file(path).unwrap();
    }
}

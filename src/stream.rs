//! Stream experimental `.voxstream` assets one level of detail (mip) at a time. The
//! CPU retains the directory and coarsest level as a fallback. Finer fields are read
//! on demand and decoded into temporary upload buffers. Ordinary `.voxlets` files
//! still load in full. The streaming format and defaults may change.
use super::*;
use bevy::asset::{AssetServerMode, AsyncReadExt, AsyncSeekExt};
use std::{
    fs::File,
    future::Future,
    io,
    ops::Range,
    path::Path,
    pin::Pin,
    sync::{
        Weak,
        atomic::{AtomicU64, Ordering},
    },
};
use voxlets_core::{
    Error,
    encoding::Profile,
    stream::{self, Directory},
};

/// Maximum bytes for the directory and stored fallback together. The decoded fallback
/// must also fit this limit on its own.
pub const HEAD_LIMIT: u64 = 64 << 20;

/// A pending range read that returns the requested bytes or an I/O error.
pub type RangeFuture<'a> = Pin<Box<dyn Future<Output = io::Result<Vec<u8>>> + Send + 'a>>;

/// Read byte ranges from one immutable `.voxstream` file. Return exactly the
/// requested bytes or an I/O error. Keep the contents stable across reads. Chunks
/// that fail checksum verification cannot be drawn.
///
/// Finer reads run on Bevy's I/O pool. When all requests for a range are cancelled,
/// the read future can be dropped. A blocking read still occupies its thread until it
/// returns.
pub trait RangeSource: Send + Sync + 'static {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_>;
}

/// Keep a local file open and read at explicit byte offsets. Reads block and return
/// `Unsupported` on platforms other than Unix and Windows.
pub struct FileRanges(File);
impl FileRanges {
    /// Open a file for range reads. Returns the underlying I/O error if opening
    /// fails.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        File::open(path).map(Self)
    }
    #[cfg(unix)]
    fn fill(&self, offset: u64, out: &mut [u8]) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(&self.0, out, offset)
    }
    #[cfg(windows)]
    fn fill(&self, mut offset: u64, mut out: &mut [u8]) -> io::Result<()> {
        while !out.is_empty() {
            let n = std::os::windows::fs::FileExt::seek_read(&self.0, out, offset)?;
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
fn range_len(range: &Range<u64>) -> io::Result<usize> {
    range
        .end
        .checked_sub(range.start)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| io::ErrorKind::InvalidInput.into())
}
impl RangeSource for FileRanges {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            let mut out = vec![0; range_len(&range)?];
            self.fill(range.start, &mut out)?;
            Ok(out)
        })
    }
}

/// Read ranges from a complete file held in memory. Each read copies the requested
/// bytes.
pub struct MemoryRanges(pub Arc<[u8]>);
impl RangeSource for MemoryRanges {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            let start = usize::try_from(range.start).unwrap_or(usize::MAX);
            let end = start.saturating_add(range_len(&range)?);
            self.0
                .get(start..end)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| io::ErrorKind::UnexpectedEof.into())
        })
    }
}

/// Reopen the asset through its Bevy source. A weak reference avoids keeping the
/// server alive through its queued assets.
struct AssetRanges {
    server: Weak<AssetServer>,
    path: bevy::asset::AssetPath<'static>,
}
impl RangeSource for AssetRanges {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            let len = range_len(&range)?;
            let server = self
                .server
                .upgrade()
                .ok_or_else(|| io::Error::other("the asset server was dropped"))?;
            let source = server
                .get_source(self.path.source())
                .map_err(io::Error::other)?;
            // Match the processed or unprocessed source used for the initial read.
            let reader = match server.mode() {
                AssetServerMode::Unprocessed => source.reader(),
                AssetServerMode::Processed => {
                    source.processed_reader().map_err(io::Error::other)?
                }
            };
            let mut reader = reader
                .read(self.path.path_cow())
                .await
                .map_err(io::Error::other)?;
            let reader = reader.seekable().map_err(io::Error::other)?;
            reader.seek(io::SeekFrom::Start(range.start)).await?;
            let mut out = vec![0; len];
            reader.read_exact(&mut out).await?;
            Ok(out)
        })
    }
}

/// Verify a chunk and decode it directly into the supplied buffer.
pub(crate) fn decode(
    decoder: &mut Decoder,
    chunk: &stream::Chunk,
    stored: &[u8],
    out: &mut [u8],
) -> Result<(), Error> {
    chunk.decode_into(stored, out, |frame, out| decoder.decompress(frame, out))
}

/// Verify the stored bytes, then deliver the decoded data in order. Keep
/// decompression history on the CPU so the upload buffer can be write-only.
pub(crate) fn decode_parts(
    decoder: &mut Decoder,
    chunk: &stream::Chunk,
    stored: &[u8],
    sink: impl FnMut(&[u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    chunk.verify(stored)?;
    match chunk.codec {
        stream::Codec::Raw => {
            let mut sink = sink;
            sink(stored)
        }
        stream::Codec::Zstd => decoder.decompress_parts(stored, chunk.decoded as usize, sink),
    }
}

/// Track current and peak CPU workspace bytes across all workers.
#[derive(Default)]
pub(crate) struct Gauge {
    now: AtomicU64,
    peak: AtomicU64,
}
impl Gauge {
    pub fn read(&self) -> (u64, u64) {
        let peak = self.peak.load(Ordering::Relaxed);
        (self.now.load(Ordering::Relaxed), peak)
    }
    /// Reset the peak to the current allocation, including work still in progress.
    pub fn restart(&self) {
        self.peak
            .store(self.now.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}
/// Count an allocation in a [`Gauge`] until this handle drops.
#[derive(Default)]
pub(crate) struct Hold {
    gauge: Arc<Gauge>,
    bytes: u64,
}
impl Hold {
    pub fn new(gauge: &Arc<Gauge>, bytes: usize) -> Self {
        let mut hold = Self {
            gauge: gauge.clone(),
            bytes: 0,
        };
        hold.set(bytes);
        hold
    }
    fn set(&mut self, bytes: usize) {
        let bytes = bytes as u64;
        let old = std::mem::replace(&mut self.bytes, bytes);
        if bytes > old {
            let added = bytes - old;
            let now = self.gauge.now.fetch_add(added, Ordering::Relaxed) + added;
            self.gauge.peak.fetch_max(now, Ordering::Relaxed);
        } else {
            self.gauge.now.fetch_sub(old - bytes, Ordering::Relaxed);
        }
    }
}
impl Drop for Hold {
    fn drop(&mut self) {
        self.set(0);
    }
}

/// Allocate the Zstandard workspace only when the first compressed chunk arrives.
#[derive(Default)]
pub(crate) struct Decoder {
    #[cfg(feature = "zstd")]
    frames: Option<stream::frames::Decoder>,
    #[cfg(feature = "zstd")]
    scratch: Vec<u8>,
    held: Hold,
}
impl Decoder {
    pub fn new(gauge: &Arc<Gauge>) -> Self {
        Self {
            #[cfg(feature = "zstd")]
            frames: None,
            #[cfg(feature = "zstd")]
            scratch: vec![],
            held: Hold::new(gauge, 0),
        }
    }
    /// Track an additional allocation against this worker's workspace total.
    pub fn hold(&self, bytes: usize) -> Hold {
        Hold::new(&self.held.gauge, bytes)
    }
}
#[cfg(feature = "zstd")]
impl Decoder {
    // Keep each scratch buffer aligned to the validator's 32-bit words.
    const SCRATCH: usize = 64 << 10;

    fn frames(&mut self) -> Result<&mut stream::frames::Decoder, Error> {
        Ok(match &mut self.frames {
            Some(d) => d,
            slot => slot.insert(stream::frames::Decoder::new()?),
        })
    }
    fn decompress(&mut self, frame: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        let heap = self.frames()?.heap_bytes();
        self.held.set(self.scratch.capacity() + heap);
        self.frames()?.decompress(frame, out)
    }
    fn decompress_parts(
        &mut self,
        frame: &[u8],
        len: usize,
        mut sink: impl FnMut(&[u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.scratch.resize(Self::SCRATCH, 0);
        self.frames()?;
        let Self {
            frames,
            scratch,
            held,
        } = self;
        let own = scratch.capacity();
        frames.as_mut().expect("created above").decompress_parts(
            frame,
            len,
            scratch,
            |bytes, heap| {
                held.set(own + heap);
                sink(bytes)
            },
        )
    }
}
#[cfg(not(feature = "zstd"))]
impl Decoder {
    const MISSING: Error = Error::Invalid("enable the zstd feature for this asset");
    fn decompress(&mut self, _: &[u8], _: &mut [u8]) -> Result<usize, Error> {
        Err(Self::MISSING)
    }
    fn decompress_parts(
        &mut self,
        _: &[u8],
        _: usize,
        _: impl FnMut(&[u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        Err(Self::MISSING)
    }
}

/// Retain the fallback and metadata needed to request finer detail.
pub(crate) struct Stream {
    pub source: Arc<dyn RangeSource>,
    pub directory: Directory,
    /// Keep the decoded fallback ready to upload again after eviction.
    pub fallback: Vec<u8>,
    /// Minimum upload and stored byte limits for each level.
    pub needs: Vec<(u64, u64)>,
}
const HEADER: usize = stream::HEADER_BYTES;
/// Check the initial read size against the limit before trusting the header.
fn head_size(header: &[u8]) -> Result<usize, Error> {
    let header = header
        .first_chunk::<HEADER>()
        .filter(|_| header.len() == HEADER)
        .ok_or(Error::Invalid("short stream header"))?;
    let len = stream::head_len(header)?;
    if len > HEAD_LIMIT {
        return Err(Error::Invalid("stream head exceeds the read limit"));
    }
    Ok(len as usize)
}
/// Find the largest decoded field chunk and the largest required read in bytes. The
/// final read includes the level's cut data.
fn needs(d: &Directory, level: usize) -> (u64, u64) {
    let chunks = d.field_chunks(level);
    let decoded = chunks.iter().map(|c| c.decoded).max().unwrap_or(0);
    let stored = chunks.iter().map(|c| c.stored).max().unwrap_or(0);
    let last = chunks.last().map_or(0, |c| u64::from(c.stored));
    let cut = d.cut_chunk(level).map_or(0, |c| u64::from(c.stored));
    (u64::from(decoded), u64::from(stored).max(last + cut))
}
impl Stream {
    async fn open(source: Arc<dyn RangeSource>) -> Result<Self, Error> {
        let mut head = source.read(0..HEADER as u64).await?;
        let len = head_size(&head)?;
        head.extend(source.read(HEADER as u64..len as u64).await?);
        if head.len() != len {
            return Err(Error::Invalid("short stream head"));
        }
        Self::new(source, &head, HEAD_LIMIT)
    }
    fn new(source: Arc<dyn RangeSource>, head: &[u8], limit: u64) -> Result<Self, Error> {
        let directory = Directory::decode(head)?;
        let last = directory.levels().len() - 1;
        let entry = directory.levels()[last];
        // Check the decoded size separately because compressed input can expand
        // substantially.
        if u64::from(entry.field_bytes) > limit {
            return Err(Error::Invalid("decoded fallback exceeds the read limit"));
        }
        let mut fallback = vec![0; entry.field_bytes as usize];
        let mut decoder = Decoder::default();
        let mut at = 0;
        for chunk in directory.field_chunks(last) {
            let start = chunk.offset as usize;
            let end = at + chunk.decoded as usize;
            decode(
                &mut decoder,
                chunk,
                &head[start..start + chunk.stored as usize],
                &mut fallback[at..end],
            )?;
            at = end;
        }
        entry.check_field(directory.layout(), &fallback)?;
        Ok(Self {
            source,
            needs: (0..=last).map(|k| needs(&directory, k)).collect(),
            directory,
            fallback,
        })
    }
}

pub(crate) enum Backing {
    Memory { data: Voxels, profile: Profile },
    Stream(Stream),
}

/// Grid, bounds and size information common to both asset types.
#[derive(Clone, Copy)]
pub(crate) struct Mip {
    pub grid: Grid,
    pub fit: Fit,
    pub bounds: Option<(Vec3, Vec3)>,
    pub original_bytes: usize,
}

impl VoxletAsset {
    /// Read the directory and validate the coarsest level for immediate fallback use.
    /// Finer reads happen on demand. Opening fails on read or format errors, invalid
    /// fallback data or a [`HEAD_LIMIT`] violation. Compressed chunks require the
    /// `zstd` feature.
    pub async fn open(source: Arc<dyn RangeSource>) -> Result<Self, Error> {
        Ok(Self(Arc::new(Backing::Stream(Stream::open(source).await?))))
    }
    /// Open a local `.voxstream` file and block until its fallback is ready. File
    /// errors and [`Self::open`] errors propagate to the caller.
    pub fn open_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        let source = Arc::new(FileRanges::open(path)?);
        bevy::tasks::block_on(Self::open(source))
    }
    /// Inspect a streamed file's metadata. Fully decoded assets return `None`.
    pub fn directory(&self) -> Option<&Directory> {
        self.stream().map(|s| &s.directory)
    }
    /// Borrow all decoded levels. Streamed assets return `None` even after finer
    /// levels reach the GPU.
    pub fn decoded(&self) -> Option<&Voxels> {
        match &*self.0 {
            Backing::Memory { data, .. } => Some(data),
            Backing::Stream(_) => None,
        }
    }
    /// Total number of detail levels, including those still on disk.
    pub fn mips(&self) -> usize {
        match &*self.0 {
            Backing::Memory { data, .. } => data.levels().len(),
            Backing::Stream(s) => s.directory.levels().len(),
        }
    }
    /// Return the grid for a detail level. Level zero is finest. Panics if `level` is
    /// at least [`Self::mips`].
    pub fn grid(&self, level: usize) -> Grid {
        match &*self.0 {
            Backing::Memory { data, .. } => data.levels()[level].grid(),
            Backing::Stream(s) => s.directory.levels()[level].grid,
        }
    }
    /// List occupied cells in the coarsest grid, `self.grid(self.mips() - 1)`. This
    /// works for streamed assets without reading from the GPU. Each call scans the
    /// level again.
    pub fn coarsest_cells(&self) -> Vec<UVec3> {
        match &*self.0 {
            Backing::Memory { data, .. } => data
                .levels()
                .last()
                .expect("assets have at least one mip")
                .occupied_cells(),
            Backing::Stream(s) => s
                .directory
                .levels()
                .last()
                .expect("assets have at least one mip")
                .occupied_cells(s.directory.layout(), &s.fallback)
                .expect("checked when the asset was opened"),
        }
    }
    /// Estimate retained CPU bytes for the asset's data and metadata. Excludes
    /// allocator overhead and memory owned by a stream's range source.
    pub fn cpu_bytes(&self) -> usize {
        size_of::<Backing>()
            + match &*self.0 {
                Backing::Memory { data, profile } => data.heap_bytes() + profile.heap_bytes(),
                Backing::Stream(s) => {
                    s.directory.heap_bytes()
                        + s.fallback.capacity()
                        + s.needs.capacity() * size_of::<(u64, u64)>()
                }
            }
    }
    pub(crate) fn stream(&self) -> Option<&Stream> {
        match &*self.0 {
            Backing::Memory { .. } => None,
            Backing::Stream(s) => Some(s),
        }
    }
    pub(crate) fn mip(&self, level: usize) -> Mip {
        match &*self.0 {
            Backing::Memory { data, profile } => {
                let l = &data.levels()[level];
                Mip {
                    grid: l.grid(),
                    fit: l.fit(),
                    bounds: profile.occupied_bounds(level),
                    original_bytes: l.byte_len(),
                }
            }
            Backing::Stream(s) => {
                let l = &s.directory.levels()[level];
                Mip {
                    grid: l.grid,
                    fit: l.fit,
                    bounds: l.bounds,
                    original_bytes: l.original_bytes(),
                }
            }
        }
    }
}

/// Load the directory and fallback through Bevy's asset server. The world owns the
/// strong reference so the loader and server do not keep each other alive.
#[derive(TypePath)]
pub(crate) struct StreamLoader(Weak<AssetServer>);
#[derive(Resource)]
struct ServerAnchor(Arc<AssetServer>);
impl FromWorld for StreamLoader {
    fn from_world(world: &mut World) -> Self {
        let server = Arc::new(world.resource::<AssetServer>().clone());
        let anchor = world.get_resource_or_insert_with(|| ServerAnchor(server));
        Self(Arc::downgrade(&anchor.0))
    }
}
impl AssetLoader for StreamLoader {
    type Asset = VoxletAsset;
    type Settings = ();
    type Error = Error;
    async fn load(
        &self,
        reader: &mut dyn Reader,
        _: &(),
        context: &mut LoadContext<'_>,
    ) -> Result<VoxletAsset, Error> {
        let mut head = vec![0; HEADER];
        reader.read_exact(&mut head).await?;
        let len = head_size(&head)?;
        head.resize(len, 0);
        reader.read_exact(&mut head[HEADER..]).await?;
        // Reject a source that cannot seek before requesting finer levels.
        if reader.seekable().is_err() {
            return Err(Error::Invalid("streamed assets need a seekable source"));
        }
        let source = AssetRanges {
            server: self.0.clone(),
            path: context.path().clone_owned(),
        };
        let stream = Stream::new(Arc::new(source), &head, HEAD_LIMIT)?;
        Ok(VoxletAsset(Arc::new(Backing::Stream(stream))))
    }
    fn extensions(&self) -> &[&str] {
        &["voxstream"]
    }
}

/// Control how streamed assets load finer detail. Fully decoded assets ignore these
/// settings. The soft limits in [`VoxletSettings::upload_bytes_per_frame`] and
/// `resident_bytes` still apply.
///
/// The staging and stored byte limits are hard limits for new work. If a required
/// chunk cannot fit, the renderer skips the level and keeps a fallback visible. Check
/// `VoxletStreamStats::over_budget_levels`, then raise the limits or package smaller
/// chunks.
///
/// Changes take effect next frame. Work already running can finish under the previous
/// limits. New jobs must fit the remaining budget.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxletStreaming {
    /// Pause new refinement jobs. Fallbacks still load and existing jobs can finish.
    pub paused: bool,
    /// Target decoded bytes per job. Small requests can share a buffer. A larger
    /// chunk can run alone if it fits the hard limits.
    pub batch_bytes: u64,
    /// Maximum total bytes for upload buffers, including idle buffers and those
    /// waiting for GPU copies.
    pub staging_bytes: u64,
    /// Maximum stored bytes reserved by active jobs, including raw chunks and cut
    /// data.
    pub compressed_bytes: u64,
    /// Maximum simultaneous jobs. Each may allocate a Zstandard workspace. Zero
    /// counts as one. Set `paused` to stop new jobs.
    pub jobs: usize,
}
impl Default for VoxletStreaming {
    fn default() -> Self {
        Self {
            paused: false,
            batch_bytes: 1 << 20,
            staging_bytes: 8 << 20,
            compressed_bytes: 4 << 20,
            jobs: 4,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxlets_core::stream::Options;

    fn voxels() -> Voxels {
        let fine = Grid {
            lower: Vec3::ZERO,
            edge: 0.25,
            dims: UVec3::splat(16),
        };
        let cell = [0xff00, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0];
        let coarse = voxlets_core::cluster_grid(fine);
        Voxels::exact(
            [4; 16],
            vec![
                Level::pack(fine, Fit::Scalar, [(0, cell), (700, cell)]).unwrap(),
                Level::pack(coarse, Fit::Scalar, [(0, cell), (80, cell)]).unwrap(),
            ],
        )
        .unwrap()
    }

    fn packed(options: Options) -> Vec<u8> {
        let mut out = Vec::new();
        stream::write(&voxels(), options, |_| Ok(None), &mut out).unwrap();
        out
    }

    struct Fenced {
        bytes: MemoryRanges,
        end: u64,
    }
    impl RangeSource for Fenced {
        fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
            assert!(range.end <= self.end, "read past the fallback");
            self.bytes.read(range)
        }
    }

    #[test]
    fn opening_reads_only_the_head_and_matches_decoded_metadata() {
        let bytes = packed(Options::default());
        let end = Directory::decode(&bytes).unwrap().head_len();
        assert!(end < bytes.len() as u64);
        let asset = bevy::tasks::block_on(VoxletAsset::open(Arc::new(Fenced {
            bytes: MemoryRanges(bytes.into()),
            end,
        })))
        .unwrap();
        let decoded = VoxletAsset::from(voxels());
        assert_eq!(asset.mips(), 2);
        for k in 0..2 {
            let (a, b) = (asset.mip(k), decoded.mip(k));
            assert_eq!(a.grid, b.grid);
            assert_eq!(a.fit, b.fit);
            assert_eq!(a.bounds, b.bounds);
            assert_eq!(a.original_bytes, b.original_bytes);
        }
        assert!(asset.decoded().is_none() && decoded.decoded().is_some());
        assert!(asset.cpu_bytes() < decoded.cpu_bytes());
        // Changing renderer settings must leave the file's layout intact.
        for encoding in [VoxletEncoding::Original, VoxletEncoding::Lossless] {
            let settings = VoxletSettings {
                encoding,
                ..default()
            };
            assert_eq!(
                asset.handoff_grid(&settings, asset.stream().unwrap().fallback.len()),
                Some(decoded.grid(0))
            );
            assert_eq!(
                asset.handoff_grid(&settings, asset.stream().unwrap().fallback.len() - 1),
                None
            );
        }
    }

    #[test]
    fn opening_rejects_every_truncated_or_corrupt_head() {
        let bytes = packed(Options::default());
        let end = Directory::decode(&bytes).unwrap().head_len() as usize;
        let open = |bytes: Vec<u8>| {
            bevy::tasks::block_on(VoxletAsset::open(Arc::new(MemoryRanges(bytes.into())))).is_ok()
        };
        assert!(open(bytes[..end].to_vec()));
        for n in 0..end {
            assert!(!open(bytes[..n].to_vec()), "accepted {n} bytes");
            let mut bad = bytes.clone();
            bad[n] ^= 1;
            assert!(!open(bad), "accepted a change at {n}");
        }
    }

    #[test]
    fn decoded_fallback_is_limited_before_decompressing() {
        let options = Options {
            raw_fallback: false,
            ..default()
        };
        let mut bytes = Vec::new();
        // Check the decoded limit even when the stored frame is tiny.
        stream::write(&voxels(), options, |_| Ok(Some(vec![1])), &mut bytes).unwrap();
        let directory = Directory::decode(&bytes).unwrap();
        let size = u64::from(directory.levels()[1].field_bytes);
        assert!(size > 1);
        let head = &bytes[..directory.head_len() as usize];
        let open = |limit| {
            let source = Arc::new(MemoryRanges(bytes.clone().into()));
            Stream::new(source, head, limit).err().unwrap().to_string()
        };
        assert!(open(size - 1).contains("read limit"));
        assert!(!open(size).contains("read limit"));
    }

    fn wait(app: &mut App, mut done: impl FnMut(&mut App) -> bool) {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while !done(app) {
            assert!(std::time::Instant::now() < end, "timed out");
            app.update();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Track when the server's loader registry is released.
    #[derive(TypePath)]
    struct Token(#[allow(dead_code)] Arc<()>);
    impl AssetLoader for Token {
        type Asset = VoxletAsset;
        type Settings = ();
        type Error = Error;
        async fn load(
            &self,
            _: &mut dyn Reader,
            _: &(),
            _: &mut LoadContext<'_>,
        ) -> Result<VoxletAsset, Error> {
            unreachable!()
        }
        fn extensions(&self) -> &[&str] {
            &["token"]
        }
    }

    #[test]
    fn loader_follows_the_asset_mode_and_releases_assets_and_server() {
        use bevy::asset::{
            AssetMode,
            io::{
                AssetSourceBuilder, AssetSourceId,
                memory::{Dir, MemoryAssetReader},
            },
        };
        let whole = packed(default());
        let split = packed(Options {
            chunk_bytes: Some(64),
            ..default()
        });
        assert_ne!(whole.len(), split.len());
        for (mode, expected) in [
            (AssetMode::Unprocessed, &whole),
            (AssetMode::Processed, &split),
        ] {
            let reader = |bytes: &Vec<u8>| {
                let root = Dir::default();
                root.insert_asset(Path::new("a.voxstream"), bytes.clone());
                move || {
                    let root = root.clone();
                    Box::new(MemoryAssetReader { root }) as _
                }
            };
            let mut app = App::new();
            app.add_plugins(MinimalPlugins)
                .register_asset_source(
                    AssetSourceId::Default,
                    AssetSourceBuilder::new(reader(&whole)).with_processed_reader(reader(&split)),
                )
                .add_plugins(AssetPlugin {
                    mode,
                    use_asset_processor_override: Some(false),
                    ..default()
                })
                .init_asset::<VoxletAsset>()
                .init_asset_loader::<StreamLoader>();
            let token = Arc::new(());
            let registry = Arc::downgrade(&token);
            app.register_asset_loader(Token(token));
            let handle: Handle<VoxletAsset> =
                app.world().resource::<AssetServer>().load("a.voxstream");
            let get = |app: &App| {
                let assets = app.world().resource::<Assets<VoxletAsset>>();
                assets.get(&handle).cloned()
            };
            wait(&mut app, |app| get(app).is_some());
            let asset = get(&app).unwrap();
            assert_eq!(
                asset.directory().unwrap(),
                &Directory::decode(expected).unwrap()
            );
            let source = asset.stream().unwrap().source.clone();
            let read = |range| bevy::tasks::block_on(source.read(range));
            let end = expected.len() as u64;
            assert_eq!(read(100..end).unwrap(), expected[100..]);
            assert!(read(100..end + 1).is_err());
            assert!(read(end..end - 1).is_err());

            let backing = Arc::downgrade(&asset.0);
            drop(asset);
            assert!(backing.upgrade().is_some());
            drop(handle);
            wait(&mut app, |_| backing.upgrade().is_none());

            // Keeping a source alive must still allow the server and its loaders to
            // drop.
            drop(app);
            assert!(read(0..8).is_err());
            let end = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while registry.upgrade().is_some() {
                assert!(std::time::Instant::now() < end, "asset server leaked");
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    #[test]
    fn positioned_file_reads_match_memory() {
        let bytes = packed(Options::default());
        let path = std::env::temp_dir().join(format!("voxlets-{}.voxstream", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let file = FileRanges::open(&path).unwrap();
        let read = |r| bevy::tasks::block_on(file.read(r));
        assert_eq!(read(8..40).unwrap(), bytes[8..40]);
        assert_eq!(read(0..8).unwrap(), bytes[..8]);
        assert!(read(8..bytes.len() as u64 + 1).is_err());
        assert!(VoxletAsset::open_file(&path).is_ok());
        std::fs::remove_file(path).unwrap();
    }
}

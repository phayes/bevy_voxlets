//! Choose how to compress a streamed file. The variant name records the layout,
//! compression policy and chunk size.
use anyhow::{Result, ensure};
use std::io::Write;
use voxlets_core::{
    Error, Voxels,
    encoding::Encoding,
    stream::{self, Directory, Layout, Options},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Policy {
    /// Store every chunk uncompressed.
    Raw,
    /// Leave the coarsest level raw and apply the zstd policy to finer levels.
    RawFallback,
    /// Keep the fallback raw. Compress finer chunks only at 4 KiB or more with at
    /// least 6.25% savings.
    Hybrid,
    /// Use Zstandard wherever it reduces the chunk size.
    Zstd,
}

impl Policy {
    /// Write fields in chunks of `chunk_kib` KiB, or one chunk per level for zero.
    /// Compression uses Zstandard level 3 and requires the `zstd` feature. Sizes
    /// above 2²⁰ KiB return an error.
    pub fn write(
        self,
        data: &Voxels,
        layout: Layout,
        chunk_kib: u32,
        out: impl Write,
    ) -> Result<Directory> {
        ensure!(chunk_kib <= 1 << 20, "chunk size");
        ensure!(
            self == Self::Raw || cfg!(feature = "zstd"),
            "the {self:?} policy needs --features zstd"
        );
        #[cfg(feature = "zstd")]
        let mut encoder = stream::frames::Encoder::new(3)?;
        let compress = |raw: &[u8]| -> Result<Option<Vec<u8>>, Error> {
            let hybrid = self == Self::Hybrid;
            if self == Self::Raw || (hybrid && raw.len() < 4096) {
                return Ok(None);
            }
            #[cfg(feature = "zstd")]
            let frame = encoder.compress(raw)?;
            #[cfg(not(feature = "zstd"))]
            let frame: Option<Vec<u8>> = None;
            Ok(frame.filter(|f| !hybrid || f.len() <= raw.len() - raw.len().div_ceil(16)))
        };
        let options = Options {
            layout,
            chunk_bytes: (chunk_kib > 0).then_some(chunk_kib * 1024),
            raw_fallback: self != Self::Zstd,
        };
        Ok(stream::write(data, options, compress, out)?)
    }

    /// Build the variant name from the layout, policy and chunk size.
    pub fn label(self, layout: Layout, chunk_kib: u32) -> String {
        let encoding = match layout.encoding {
            Encoding::Original => "original",
            Encoding::Lossless => "lossless",
            Encoding::HalfRate => "half-rate",
            Encoding::Normals8 => "normals8",
            Encoding::Compact => "compact",
        };
        let sparse = if layout.sparse { "-sparse" } else { "" };
        let policy = match self {
            Self::Raw => "raw",
            Self::RawFallback => "raw-fallback",
            Self::Hybrid => "hybrid",
            Self::Zstd => "zstd",
        };
        let chunk = match chunk_kib {
            0 => "whole".to_owned(),
            n => format!("{n}k"),
        };
        format!("{encoding}{sparse}-{policy}-{chunk}")
    }
}

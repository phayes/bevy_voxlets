//! Try different GPU upload formats without changing the input files.
use bevy_lodlets::{VoxletEncoding, VoxletSettings};
#[derive(Clone, Copy, clap::ValueEnum)]
enum Format {
    Original,
    Lossless,
    HalfRate,
    Normals8,
    Compact,
}
#[derive(Clone, Copy, Default, clap::Args)]
pub struct Packing {
    /// GPU representation of ordinary fields. No rebake needed.
    #[arg(long, value_enum)]
    encoding: Option<Format>,
    /// Use grouped occupancy for mips where the directory shrinks.
    #[arg(long)]
    sparse_directory: bool,
}
impl Packing {
    pub fn set(self, s: &mut VoxletSettings) {
        if let Some(f) = self.encoding {
            s.encoding = match f {
                Format::Original => VoxletEncoding::Original,
                Format::Lossless => VoxletEncoding::Lossless,
                Format::HalfRate => VoxletEncoding::HalfRate,
                Format::Normals8 => VoxletEncoding::Normals8,
                Format::Compact => VoxletEncoding::Compact,
            };
        }
        s.sparse_directory = self.sparse_directory;
    }
}

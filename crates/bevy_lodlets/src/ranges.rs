//! Reads parts of files through Bevy's asset system.
use bevy::{
    asset::{AssetPath, AssetServerMode, AsyncReadExt, AsyncSeekExt},
    prelude::*,
};
use lodlets::ranges::{RangeFuture, RangeSource};
use std::{
    io,
    ops::Range,
    sync::{Arc, Weak},
};

/// Opens assets again after their loader has finished.
///
/// The asset server owns its loaders, and queued events own assets. So this must not keep the
/// server alive, or neither would ever be freed.
pub(crate) struct Reopen(Weak<AssetServer>);

/// Keeps the server alive for [`Reopen`] as long as the app.
#[derive(Resource)]
struct Anchor(Arc<AssetServer>);

impl FromWorld for Reopen {
    fn from_world(world: &mut World) -> Self {
        let server = world.resource::<AssetServer>().clone();
        let anchor = world.get_resource_or_insert_with(|| Anchor(Arc::new(server)));
        Self(Arc::downgrade(&anchor.0))
    }
}

impl Reopen {
    pub fn file(&self, path: &AssetPath) -> AssetRanges {
        AssetRanges {
            server: self.0.clone(),
            path: path.clone_owned(),
        }
    }
}

/// Reads parts of one asset file, which must come from a source that can seek. Reads fail once
/// the app is gone.
pub(crate) struct AssetRanges {
    server: Weak<AssetServer>,
    path: AssetPath<'static>,
}

impl RangeSource for AssetRanges {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            let length = range.end.checked_sub(range.start);
            let length = length.and_then(|n| usize::try_from(n).ok());
            let length = length.ok_or(io::ErrorKind::InvalidInput)?;
            let server = self.server.upgrade();
            let server = server.ok_or_else(|| io::Error::other("the asset server was dropped"))?;
            let source = server.get_source(self.path.source());
            let source = source.map_err(io::Error::other)?;

            // Read the same version of the file as the loader did.
            let files = match server.mode() {
                AssetServerMode::Unprocessed => source.reader(),
                AssetServerMode::Processed => {
                    source.processed_reader().map_err(io::Error::other)?
                }
            };
            let file = files.read(self.path.path_cow()).await;
            let mut file = file.map_err(io::Error::other)?;
            let file = file.seekable().map_err(io::Error::other)?;
            file.seek(io::SeekFrom::Start(range.start)).await?;
            let mut bytes = vec![0; length];
            file.read_exact(&mut bytes).await?;
            Ok(bytes)
        })
    }
}

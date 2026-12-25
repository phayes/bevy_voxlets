//! Loads models through Bevy's asset system.
use crate::ranges::Reopen;
use bevy::{
    asset::{AssetLoader, AssetPath, LoadContext, io::Reader},
    prelude::*,
};
use lodlets::{GpuModel, ModelFile, ModelLayout, draw::Source};
use std::sync::Arc;
use voxlets::StoredVoxels;

/// A combined model shared by any number of [`LodModel`](crate::LodModel) entities. Load a
/// `.lodlets` file, or a `.voxlets` file for an object that only has voxels. You can also
/// convert a [`ModelFile`] or [`GpuModel`] with `.into()`.
///
/// Finer voxels stay in the file until a camera needs them, so keep the file available and
/// unchanged. If its asset source can't seek, the whole file is kept in memory instead. To read
/// models from somewhere else, open them with [`ModelFile::open`].
///
/// A [`GpuModel`] must come from the same GPU device that Bevy uses.
#[derive(Asset, TypePath, Clone)]
pub struct LodModelAsset(pub(super) Arc<Source>);

impl LodModelAsset {
    /// The model's parts, materials and placements.
    pub fn layout(&self) -> &ModelLayout {
        self.0.layout()
    }

    /// Whether both are the same version of a model.
    pub(super) fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl From<ModelFile> for LodModelAsset {
    fn from(file: ModelFile) -> Self {
        Self(Arc::new(Source::File(file)))
    }
}

impl From<GpuModel> for LodModelAsset {
    fn from(model: GpuModel) -> Self {
        Self(Arc::new(Source::Gpu(model)))
    }
}

#[derive(TypePath)]
pub(super) struct FileLoader(Reopen);

impl FromWorld for FileLoader {
    fn from_world(world: &mut World) -> Self {
        Self(Reopen::from_world(world))
    }
}

impl FileLoader {
    async fn open(
        &self,
        reader: &mut dyn Reader,
        path: &AssetPath<'_>,
    ) -> Result<ModelFile, BevyError> {
        let extension = path.path().extension();
        let only_voxels = extension.is_some_and(|e| e.eq_ignore_ascii_case("voxlets"));
        if reader.seekable().is_ok() {
            let source = Arc::new(self.0.file(path));
            return Ok(if only_voxels {
                ModelFile::from_voxels(StoredVoxels::open(source).await?)?
            } else {
                ModelFile::open(source).await?
            });
        }

        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(if only_voxels {
            ModelFile::from_voxels(StoredVoxels::from_bytes(&bytes)?)?
        } else {
            ModelFile::from_bytes(&bytes)?
        })
    }
}

impl AssetLoader for FileLoader {
    type Asset = LodModelAsset;
    type Settings = ();
    type Error = BevyError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _: &(),
        context: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        Ok(self.open(reader, context.path()).await?.into())
    }

    fn extensions(&self) -> &[&str] {
        &["lodlets", "voxlets"]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        asset::{
            AssetMode, LoadState,
            io::{
                AssetSourceBuilder, AssetSourceId, ReaderNotSeekableError, SeekableReader,
                VecReader,
                memory::{Dir, MemoryAssetReader},
            },
        },
        tasks::{block_on, futures_lite::AsyncRead},
    };
    use std::{
        io,
        path::Path,
        pin::Pin,
        task::{Context, Poll},
        time::{Duration, Instant},
    };
    use voxlets::{Fit, Grid, Level, Voxels, ranges::RangeSource};

    /// Voxels in two sizes. The finer ones are large enough to stay out of the start of a file.
    fn voxels(id: u8) -> Voxels {
        let fine = Grid {
            lower: Vec3::ZERO,
            edge: 0.25,
            dims: UVec3::splat(64),
        };
        let coarse = voxlets::cluster_grid(fine);
        let level = |grid: Grid| {
            let cell = |i: u32| {
                let rate = 1f32.to_bits();
                [i & 0xffffff, 0x3c00, 0x3c000000, 0x3c000000, rate, 0]
            };
            let cells = (0..grid.cells()).step_by(7).map(|i| (i, cell(i)));
            Level::pack(grid, Fit::Scalar, cells).unwrap()
        };
        Voxels::exact([id; 16], vec![level(fine), level(coarse)]).unwrap()
    }

    /// The same voxels in both kinds of files, and a model that ends too early.
    fn files(id: u8) -> [(&'static str, Vec<u8>); 3] {
        let voxels = StoredVoxels::new(&voxels(id), false);
        let mut plain = vec![];
        voxels.write(&mut plain).unwrap();
        let model = ModelFile::from_voxels(voxels).unwrap();
        let model = model.to_bytes().unwrap();
        let cut = model[..100].to_vec();
        [
            ("a.lodlets", model),
            ("a.voxlets", plain),
            ("cut.lodlets", cut),
        ]
    }

    /// Pass a second set of files to use them as the results of Bevy's asset processor.
    fn app(id: u8, processed: Option<u8>) -> App {
        app_with(&folder(id), processed.map(folder).as_ref())
    }

    /// Holds [`files`] in memory.
    fn folder(id: u8) -> Dir {
        let root = Dir::default();
        for (path, bytes) in files(id) {
            root.insert_asset(Path::new(path), bytes);
        }
        root
    }

    fn app_with(root: &Dir, processed: Option<&Dir>) -> App {
        let reader = |root: &Dir| {
            let root = root.clone();
            move || Box::new(MemoryAssetReader { root: root.clone() }) as _
        };
        let mut source = AssetSourceBuilder::new(reader(root));
        let mut mode = AssetMode::Unprocessed;
        if let Some(root) = processed {
            source = source.with_processed_reader(reader(root));
            mode = AssetMode::Processed;
        }
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .register_asset_source(AssetSourceId::Default, source)
            .add_plugins(AssetPlugin {
                mode,
                use_asset_processor_override: Some(false),
                ..default()
            })
            .init_asset::<LodModelAsset>()
            .init_asset_loader::<FileLoader>();
        app
    }

    /// Runs the app until the asset has loaded. Returns `None` if it can't be loaded.
    fn load(app: &mut App, path: &'static str) -> Option<LodModelAsset> {
        let server = app.world().resource::<AssetServer>().clone();
        let handle: Handle<LodModelAsset> = server.load(path);
        let end = Instant::now() + Duration::from_secs(15);
        loop {
            app.update();
            let assets = app.world().resource::<Assets<LodModelAsset>>();
            if let Some(asset) = assets.get(&handle) {
                return Some(asset.clone());
            }
            if let LoadState::Failed(_) = server.load_state(&handle) {
                return None;
            }
            assert!(Instant::now() < end, "timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Checks which voxels a file holds. Returns whether each size still has to be read.
    fn unread(file: &ModelFile, id: u8) -> Vec<bool> {
        assert_eq!(file.layout().parts.len(), 1);
        let voxels = file.voxels()[0].as_ref().unwrap();
        assert_eq!(voxels.source_hash(), [id; 16]);
        let levels = voxels.levels().iter();
        levels.map(|level| level.unread() > 0).collect()
    }

    fn file(asset: &LodModelAsset) -> &ModelFile {
        match &*asset.0 {
            Source::File(file) => file,
            Source::Gpu(_) => panic!("not from a file"),
        }
    }

    #[test]
    fn both_kinds_of_files_leave_finer_voxels_for_later() {
        let mut app = app(1, None);
        for path in ["a.lodlets", "a.voxlets"] {
            let asset = load(&mut app, path).unwrap();
            assert_eq!(unread(file(&asset), 1), [true, false], "{path}");
        }
        assert!(load(&mut app, "cut.lodlets").is_none());
    }

    #[test]
    fn a_damaged_file_keeps_the_last_model_until_it_is_repaired() {
        let root = folder(1);
        let mut app = app_with(&root, None);
        let server = app.world().resource::<AssetServer>().clone();
        let handle: Handle<LodModelAsset> = server.load("a.lodlets");
        let id = |app: &App| {
            let assets = app.world().resource::<Assets<LodModelAsset>>();
            let voxels = &file(assets.get(&handle)?).voxels()[0];
            Some(voxels.as_ref().unwrap().source_hash()[0])
        };
        let mut wait = |done: &dyn Fn(&App) -> bool| {
            let end = Instant::now() + Duration::from_secs(15);
            while !done(&app) {
                assert!(Instant::now() < end, "timed out");
                std::thread::sleep(Duration::from_millis(1));
                app.update();
            }
            id(&app)
        };
        let [(path, repaired), _, (_, cut)] = files(2);

        assert_eq!(wait(&|app| id(app).is_some()), Some(1));
        root.insert_asset(Path::new(path), cut);
        server.reload(path);
        let failed = |_: &App| server.load_state(&handle).is_failed();
        assert_eq!(wait(&failed), Some(1));
        root.insert_asset(Path::new(path), repaired);
        server.reload(path);
        assert_eq!(wait(&|app| id(app) == Some(2)), Some(2));
    }

    /// Bytes that can only be read from start to end, like a download.
    struct Download(VecReader);

    impl AsyncRead for Download {
        fn poll_read(
            mut self: Pin<&mut Self>,
            context: &mut Context<'_>,
            out: &mut [u8],
        ) -> Poll<io::Result<usize>> {
            Pin::new(&mut self.0).poll_read(context, out)
        }
    }

    impl Reader for Download {
        fn seekable(&mut self) -> Result<&mut dyn SeekableReader, ReaderNotSeekableError> {
            Err(ReaderNotSeekableError)
        }
    }

    #[test]
    fn sources_that_cannot_seek_load_everything() {
        // The app has other files, so a second read would be noticed.
        let mut app = app(2, None);
        let loader = FileLoader::from_world(app.world_mut());
        for (path, bytes) in files(1) {
            let mut reader = Download(VecReader::new(bytes));
            let file = block_on(loader.open(&mut reader, &path.into()));
            if path.starts_with("cut") {
                assert!(file.is_err());
            } else {
                assert_eq!(unread(&file.unwrap(), 1), [false, false], "{path}");
            }
        }
    }

    #[test]
    fn later_reads_use_the_same_files_as_the_loader() {
        for processed in [None, Some(2)] {
            let id = processed.unwrap_or(1);
            let mut app = app(1, processed);
            let asset = load(&mut app, "a.lodlets").unwrap();
            assert_eq!(unread(file(&asset), id), [true, false]);

            let source = Reopen::from_world(app.world_mut()).file(&"a.lodlets".into());
            let read = |range| block_on(source.read(range));
            let [(_, expected), ..] = files(id);
            let end = expected.len() as u64;
            assert_eq!(read(100..end).unwrap(), expected[100..]);
            assert!(read(100..end + 1).is_err());

            // Neither the asset nor its source may keep the server alive.
            drop(app);
            assert!(read(0..8).is_err());
        }
    }
}

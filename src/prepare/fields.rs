//! Access complete voxel fields on the GPU and copy them for use across frames.
use super::*;

/// A GPU field valid for the current frame. Its range can move or disappear between
/// frames. Use [`VoxletFields::gather`] to keep a copy of the fallback.
#[derive(Clone)]
pub struct ResidentField {
    pub buffer: Buffer,
    /// Byte offset in `buffer`. Internal field offsets are relative to this position.
    pub offset: u64,
    pub size: u64,
    pub grid: Grid,
    pub fit: Fit,
    /// Bounds enclosing occupied cells, or `None` for an empty level.
    pub bounds: Option<(Vec3, Vec3)>,
    /// If `true`, read this field with the packed decoder. Otherwise, use the original decoder.
    pub packed: bool,
}

/// Insert this resource into the `RenderApp` to access fields already on the GPU. It
/// updates during `RenderSystems::PrepareResources` and omits incomplete levels.
#[derive(Resource, Default)]
pub struct VoxletFields(HashMap<Key, (usize, ResidentField)>);

/// A separate GPU copy of fallback fields that remains valid across frames.
pub struct GatheredFields {
    /// Bind the copied fields as a read-only storage buffer.
    pub buffer: Buffer,
    /// Starting offsets in 32-bit words, in the order requested.
    pub offsets: Vec<u32>,
    /// Field descriptions pointing into the copy. Moving or evicting the originals
    /// leaves these ranges valid.
    pub fields: Vec<ResidentField>,
    pub packed: bool,
}

impl VoxletFields {
    pub fn get(&self, asset: AssetId<VoxletAsset>, level: usize) -> Option<&ResidentField> {
        self.0.get(&(asset, level)).map(|(_, f)| f)
    }
    /// Return the asset's coarsest level, or `None` until that fallback is on the
    /// GPU.
    pub fn coarsest(&self, asset: AssetId<VoxletAsset>) -> Option<&ResidentField> {
        let (mips, _) = self
            .0
            .get(&(asset, 0))
            .or_else(|| (1..voxlets_core::MAX_LEVELS).find_map(|k| self.0.get(&(asset, k))))?;
        self.get(asset, mips - 1)
    }
    /// Record GPU commands to copy each asset's fallback into a single new buffer.
    /// Submit the commands before using the copy. Returns `None` for an empty list,
    /// missing fallbacks, mixed original and packed formats, or data too large for
    /// one storage binding.
    pub fn gather(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        assets: &[AssetId<VoxletAsset>],
    ) -> Option<GatheredFields> {
        let mut fields: Vec<_> = assets
            .iter()
            .map(|&id| self.coarsest(id).cloned())
            .collect::<Option<_>>()?;
        let packed = fields.first()?.packed;
        let sizes: Vec<_> = fields.iter().map(|f| f.size).collect();
        let (offsets, size) = pack(&sizes, binding_limit(&device.limits()) as u64)?;
        if fields.iter().any(|f| f.packed != packed) {
            return None;
        }
        let buffer = storage::allocate(device, size);
        for (f, &at) in fields.iter_mut().zip(&offsets) {
            encoder.copy_buffer_to_buffer(&f.buffer, f.offset, &buffer, at, f.size);
            // Point the copy at its own buffer so the original allocation can be
            // released.
            f.buffer = buffer.clone();
            f.offset = at;
        }
        Some(GatheredFields {
            buffer,
            offsets: offsets.iter().map(|at| (at / 4) as u32).collect(),
            fields,
            packed,
        })
    }

    pub(super) fn update(&mut self, buffers: &HashMap<Key, Resident>) {
        self.0.clear();
        self.0.extend(
            buffers
                .iter()
                .filter(|(_, r)| r.load.is_none())
                .map(|(&key, r)| {
                    let mip = r.asset.mip(key.1);
                    let field = ResidentField {
                        buffer: r.buffer.buffer.clone(),
                        offset: r.buffer.offset,
                        size: r.buffer.size,
                        grid: mip.grid,
                        fit: mip.fit,
                        bounds: mip.bounds,
                        packed: r.codec.decoder() != 0,
                    };
                    (key, (r.asset.mips(), field))
                }),
        );
    }
}

// Adjacent fields need only word alignment because they share one binding.
fn pack(sizes: &[u64], limit: u64) -> Option<(Vec<u64>, u64)> {
    let mut end = 0u64;
    let offsets = sizes
        .iter()
        .map(|&n| {
            let start = end;
            end = end.checked_add(n)?;
            Some(start)
        })
        .collect::<Option<_>>()?;
    (end > 0 && end <= limit).then_some((offsets, end))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gathered_fields_are_adjacent_and_bounded() {
        assert_eq!(pack(&[32, 64, 4], 100), Some((vec![0, 32, 96], 100)));
        assert_eq!(pack(&[32, 64, 4], 99), None);
        assert_eq!(pack(&[u64::MAX, 4], u64::MAX), None);
        assert_eq!(pack(&[], 100), None);
    }
}

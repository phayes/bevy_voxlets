//! Lets another GPU consumer, such as a far mesh baker, use resident mips.
use super::*;

/// A complete mip in GPU memory. Ranges can move or be evicted between
/// frames. Use one only in this frame, or keep a [`VoxletFields::gather`] copy.
#[derive(Clone)]
pub struct ResidentField {
    pub buffer: Buffer,
    /// Byte range of the field. Offsets inside it are relative to its start.
    pub offset: u64,
    pub size: u64,
    pub grid: Grid,
    pub fit: Fit,
    /// Occupied cell faces, or `None` for an empty mip.
    pub bounds: Option<(Vec3, Vec3)>,
    /// Whether the records need the packed decoder instead of the v3 one.
    pub packed: bool,
}

/// Opt-in render-world resource, filled in `RenderSystems::PrepareResources`
/// while present. Insert it into the `RenderApp` to share the fields. Mips
/// that are still loading never appear.
#[derive(Resource, Default)]
pub struct VoxletFields(HashMap<Key, (usize, ResidentField)>);

/// Private copy of several fields for a consumer outliving one frame.
pub struct GatheredFields {
    /// Usable as a read-only storage buffer.
    pub buffer: Buffer,
    /// First 32-bit word of each requested field, in request order.
    pub offsets: Vec<u32>,
    /// The same fields, pointing into `buffer` and not at the renderer's
    /// ranges. They stay valid when the renderer moves or evicts its own.
    pub fields: Vec<ResidentField>,
    pub packed: bool,
}

impl VoxletFields {
    pub fn get(&self, asset: AssetId<VoxletAsset>, level: usize) -> Option<&ResidentField> {
        self.0.get(&(asset, level)).map(|(_, f)| f)
    }
    /// The pinned fallback, resident from the first frame an asset is visible.
    pub fn coarsest(&self, asset: AssetId<VoxletAsset>) -> Option<&ResidentField> {
        let (mips, _) = self
            .0
            .get(&(asset, 0))
            .or_else(|| (1..voxlets_core::MAX_LEVELS).find_map(|k| self.0.get(&(asset, k))))?;
        self.get(asset, mips - 1)
    }
    /// Copy the fallbacks of `assets` into one new buffer on the GPU. No field
    /// passes through the CPU. `None` until all are resident, if original and
    /// packed records are mixed, or if they exceed one storage binding.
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
            // Do not keep the renderer's whole arena alive.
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

// Word offsets are enough, since the whole buffer is bound at once.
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

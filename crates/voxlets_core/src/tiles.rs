//! Storage for the two tile list layouts in `tiles.wesl`. The budget
//! includes global counters, per-tile storage and the shared pool.
pub const TILE: u32 = 8;
pub const INLINE: u64 = 64;
/// Average two-word overflow nodes per tile in a linked shadow view.
pub const POOL_PER_TILE: u64 = 32;

const CAMERA_BYTES_UHD: u64 = 128 << 20;
const UHD_PIXELS: u64 = 3840 * 2160;
// Both linked nodes and GPU buffer allocations are aligned to eight bytes.
// WESL indexes words with u32.
const ALIGN: u64 = 8;
const MAX_BYTES: u64 = u32::MAX as u64 * 4;

fn tiles(width: u32, height: u32) -> u64 {
    u64::from(width.div_ceil(TILE)) * u64::from(height.div_ceil(TILE))
}

/// Default camera budget before device limits. Scale by rendered pixels,
/// rounding up once to a whole node. Even a single tile must fit its bucket.
pub fn buffer_bytes(width: u32, height: u32) -> u64 {
    let pixels = u128::from(width) * u128::from(height);
    let nodes = (pixels * u128::from(CAMERA_BYTES_UHD / ALIGN)).div_ceil(u128::from(UHD_PIXELS));
    u64::try_from(nodes * u128::from(ALIGN))
        .unwrap_or(u64::MAX)
        .max(Layout::Linked.clear_bytes(width, height))
}

#[derive(Clone, Copy, Debug)]
pub enum Layout {
    /// A count, base and scatter cursor per tile, then one word per ID.
    Contiguous,
    /// Interleaved counts, heads and inline IDs, then two words per node.
    Linked,
}

#[derive(Clone, Copy, Debug)]
pub struct Allocation {
    pub bytes: u64,
    /// Clear this prefix before insertion. All referenced pool slots are
    /// overwritten in the current frame, including both words of each link.
    pub clear_bytes: u64,
}

impl Layout {
    fn clear_bytes(self, width: u32, height: u32) -> u64 {
        let words = match self {
            Self::Contiguous => 3,
            Self::Linked => 2 + INLINE,
        };
        tiles(width, height)
            .saturating_mul(4 * words)
            .saturating_add(8)
    }

    /// Allocate per active camera. Pass the smaller of the device's buffer
    /// and storage binding limits. Use ordinary draws if the prefix cannot fit.
    pub fn camera(self, width: u32, height: u32, limit: u64) -> Option<Allocation> {
        self.fit(width, height, buffer_bytes(width, height).min(limit))
    }

    fn fit(self, width: u32, height: u32, limit: u64) -> Option<Allocation> {
        let bytes = limit.min(MAX_BYTES) / ALIGN * ALIGN;
        let clear_bytes = self.clear_bytes(width, height);
        (width != 0 && height != 0 && bytes >= clear_bytes)
            .then_some(Allocation { bytes, clear_bytes })
    }
}

/// Each shadow cascade retains its own smaller linked pool.
pub fn shadow(width: u32, height: u32, limit: u64) -> Option<Allocation> {
    let extra = tiles(width, height).saturating_mul(8 * POOL_PER_TILE);
    let bytes = Layout::Linked
        .clear_bytes(width, height)
        .saturating_add(extra);
    Layout::Linked.fit(width, height, bytes.min(limit))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cameras_scale_with_rendered_pixels_including_headers() {
        for (w, h, bytes) in [
            (1920, 1080, 32 << 20),
            (2560, 1440, 59_652_328),
            (1600, 1440, 37_282_704),
            (3840, 2160, 128 << 20),
        ] {
            for layout in [Layout::Contiguous, Layout::Linked] {
                assert_eq!(layout.camera(w, h, u64::MAX).unwrap().bytes, bytes);
            }
        }
        let list = Layout::Contiguous.camera(1600, 1440, u64::MAX).unwrap();
        assert_eq!(list.clear_bytes, 432_008);
        assert_eq!((list.bytes - list.clear_bytes) / 4, 9_212_674);
        let linked = Layout::Linked.camera(1600, 1440, u64::MAX).unwrap();
        assert_eq!(linked.clear_bytes, 9_504_008);
        assert_eq!((linked.bytes - linked.clear_bytes) / 8, 3_472_337);
    }

    #[test]
    fn device_caps_and_partial_tiles() {
        assert_eq!(Layout::Linked.camera(1, 1, 272).unwrap().bytes, 272);
        assert!(Layout::Linked.camera(9, 8, 535).is_none());
        assert_eq!(Layout::Linked.camera(9, 8, 543).unwrap().bytes, 536);
        assert_eq!(Layout::Contiguous.camera(9, 8, 39).unwrap().clear_bytes, 32);
        assert!(Layout::Contiguous.camera(9, 8, 31).is_none());
        assert!(Layout::Contiguous.camera(0, 8, u64::MAX).is_none());
        assert_eq!(
            Layout::Linked
                .camera(3840, 2160, (64 << 20) + 3)
                .unwrap()
                .bytes,
            64 << 20
        );
        assert_eq!(buffer_bytes(u32::MAX, u32::MAX), u64::MAX);
        assert!(
            Layout::Contiguous
                .camera(u32::MAX, u32::MAX, u64::MAX)
                .is_none()
        );
        assert!(shadow(u32::MAX, u32::MAX, u64::MAX).is_none());
    }

    #[test]
    fn shadows_keep_a_separate_pool_and_skip_clearing_its_nodes() {
        let view = shadow(9, 8, u64::MAX).unwrap();
        assert_eq!(view.bytes, 8 + 2 * 130 * 4);
        assert_eq!(view.clear_bytes, 8 + 2 * 66 * 4);
        assert_eq!(shadow(9, 8, 543).unwrap().bytes, 536);
        assert!(shadow(9, 8, 535).is_none());
    }
}

//! Storage layout for `tiles.wesl`. The host may provision more or fewer
//! overflow nodes. An exhausted pool requests a full per-instance draw.
pub const TILE: u32 = 8;
// Keep 128 words of IDs and overflow links per tile. Depth ordering can
// cover two groups of 32 candidates before following any linked nodes.
pub const INLINE: u64 = 64;
pub const POOL_PER_TILE: u64 = 32;

/// Bytes for the two global words, tile headers, inline IDs and shared nodes.
pub fn buffer_bytes(width: u32, height: u32) -> u64 {
    let tiles = u64::from(width.div_ceil(TILE)) * u64::from(height.div_ceil(TILE));
    tiles
        .saturating_mul(4 * (2 + INLINE + 2 * POOL_PER_TILE))
        .saturating_add(8)
}

#[test]
fn covers_partial_tiles() {
    assert_eq!(buffer_bytes(9, 8), 8 + 2 * 130 * 4);
    assert_eq!(buffer_bytes(u32::MAX, u32::MAX), u64::MAX);
}

// Compiled into both raster and volume passes. Use integer math so even
// independently compiled pipelines agree at threshold ties. The top 16 bits
// encode the voxel share. Bits 1..15 salt the pattern per placement. Bit 0
// is ignored here. MeshTag defaults to zero (all mesh). Phase is frozen in
// shadow maps. The camera advances its phase in lockstep with Bevy.
public fn volume_pixel(pixel: vec2f, tag: u32, phase: u32) -> bool {
    let threshold = tag >> 16u;
    if threshold == 65535u { return true; }
    if threshold == 0u { return false; }
    let p = vec2u(pixel);
    let tile = p >> vec2u(3u);
    let key = (tile.x + 65537u * tile.y) ^ ((tag & 65534u) * 0xda3e39cbu);
    let state = key * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    // Scramble the phase of a low-discrepancy grid in each 8x8 tile.
    let rank = ((word ^ (word >> 22u)) + 49497u*p.x + 37373u*p.y + 25033u*phase) & 65535u;
    return rank < threshold;
}

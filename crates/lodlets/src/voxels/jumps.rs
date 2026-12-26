//! How far rays can jump through empty blocks of voxels.
use glam::UVec3;

/// The furthest jump that fits in four bits.
const MOST: u32 = 15;

/// Stores in the third word of every empty block how far rays can jump from there. Pass the
/// block headers, and the size of the grid in blocks.
///
/// There are four bits for each of eight directions. Bit 0 of the direction is set for rays that
/// go towards positive X, bit 1 for Y and bit 2 for Z. The number is the width in blocks of the
/// largest empty cube that starts at the block and extends in that direction. Everything
/// outside the grid counts as empty. Panics if there are fewer headers than blocks.
pub fn store(headers: &mut [u32], dims: UVec3) {
    let [x, y, z] = dims.to_array().map(|n| n as usize);
    let strides = [1, x, x * y];
    let empty = |headers: &[u32], i: usize| headers[3 * i] | headers[3 * i + 1] == 0;
    for i in 0..x * y * z {
        if empty(headers, i) {
            headers[3 * i + 2] = 0;
        }
    }

    for direction in 0..8 {
        let ahead: [bool; 3] = std::array::from_fn(|axis| direction >> axis & 1 != 0);
        let shift = 4 * direction;
        // Start at the far end, so that the blocks ahead are ready.
        let turn = |axis: usize, n: usize, i: usize| if ahead[axis] { n - 1 - i } else { i };
        for k in 0..z {
            for j in 0..y {
                for i in 0..x {
                    let at = [turn(0, x, i), turn(1, y, j), turn(2, z, k)];
                    let own = at[0] + strides[1] * at[1] + strides[2] * at[2];
                    if !empty(headers, own) {
                        continue;
                    }
                    // The cube is one block wider than the smallest one that starts next to it.
                    let mut least = MOST - 1;
                    for step in 1..8 {
                        let moves = |axis: usize| step >> axis & 1 != 0;
                        // The first block in each loop is at the edge.
                        let outside = [i, j, k]
                            .iter()
                            .enumerate()
                            .any(|(axis, &n)| moves(axis) && n == 0);
                        if outside {
                            continue;
                        }
                        let mut next = own;
                        for axis in (0..3).filter(|&axis| moves(axis)) {
                            match ahead[axis] {
                                true => next += strides[axis],
                                false => next -= strides[axis],
                            }
                        }
                        let jump = match empty(headers, next) {
                            true => headers[3 * next + 2] >> shift & MOST,
                            false => 0,
                        };
                        least = least.min(jump);
                    }
                    headers[3 * own + 2] |= (least + 1) << shift;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Finds the largest empty cube by looking at every block in it.
    fn search(filled: &[bool], dims: UVec3, at: UVec3, direction: u32) -> u32 {
        let step = |axis: u32| if direction >> axis & 1 != 0 { 1 } else { -1 };
        let step = glam::IVec3::new(step(0), step(1), step(2));
        let clear = |width: u32| {
            (0..width.pow(3)).all(|n| {
                let own = UVec3::new(n % width, n / width % width, n / width / width);
                let p = at.as_ivec3() + step * own.as_ivec3();
                let inside = p.cmpge(glam::IVec3::ZERO).all() && p.cmplt(dims.as_ivec3()).all();
                let p = p.as_uvec3();
                !inside || !filled[(p.x + dims.x * (p.y + dims.y * p.z)) as usize]
            })
        };
        (1..=MOST).take_while(|&width| clear(width)).count() as u32
    }

    #[test]
    fn jumps_are_the_largest_empty_cubes() {
        for (dims, one_in) in [([7, 5, 6], 9), ([20, 3, 4], 40), ([17, 18, 2], 1000)] {
            let dims = UVec3::from(dims);
            let mut state = 7u32;
            let mut random = || {
                state = state.wrapping_mul(747796405).wrapping_add(2891336453);
                state >> 16
            };
            let count = dims.element_product();
            let filled: Vec<bool> = (0..count).map(|_| random() % one_in == 0).collect();

            // Give filled blocks a number that must stay, and empty ones some rubbish.
            let mut headers = vec![];
            for (i, &own) in filled.iter().enumerate() {
                headers.extend([0, u32::from(own) << (i % 32), 1000 + i as u32]);
            }
            store(&mut headers, dims);
            for (i, &own) in filled.iter().enumerate() {
                let word = headers[3 * i + 2];
                if own {
                    assert_eq!(word, 1000 + i as u32);
                    continue;
                }
                let n = i as u32;
                let at = UVec3::new(n % dims.x, n / dims.x % dims.y, n / dims.x / dims.y);
                for direction in 0..8 {
                    let jump = word >> (4 * direction) & MOST;
                    assert_eq!(
                        jump,
                        search(&filled, dims, at, direction),
                        "{at} {direction}"
                    );
                }
            }
        }
    }
}

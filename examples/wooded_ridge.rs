//! The Ridge walk with continuous woodland across the valley and far slopes.
//! cargo run --release --locked --features gpu-bake --example wooded_ridge -- --overlook
#[path = "ridge/main.rs"]
pub mod ridge;

use ridge::{
    stand::{self, Placement},
    terrain::{Sequence, trail},
};

pub fn main() -> anyhow::Result<()> {
    ridge::run("Wooded ridge", "WOODED RIDGE", layout)
}

pub fn layout() -> Vec<Placement> {
    // Keep the original trees first so their positions and sway phases stay fixed.
    let mut trees = stand::layout();
    let mut rng = Sequence::new(70631);

    // The 20 by 14 terrain tiles span x = -160..160 and s = -8..216.
    // Try one tree per four-metre square, jittered to avoid visible rows.
    for row in 0..56 {
        for col in 0..80 {
            for _ in 0..4 {
                let x = -160. + 4. * (col as f32 + rng.next());
                let s = -8. + 4. * (row as f32 + rng.next());
                if (s < 45. && (x - trail(s)).abs() < 3.7) || (x - 14.6).hypot(s - 79.24) < 4. {
                    continue;
                }
                let distance_sq = |p: &Placement| (p.x - x).powi(2) + (p.s - s).powi(2);
                if trees.iter().any(|p| distance_sq(p) < 2.7 * 2.7) {
                    continue;
                }

                // Keep the expensive pine meshes away from the walk and leave
                // space around the existing stand at the pine viewpoint.
                let grove = (0.083 * x + 0.047 * s).sin() * (0.12 * s - 0.034 * x).cos();
                let pine = s > 50.
                    && rng.next() < 0.38 + 0.34 * grove
                    && (x - 14.6).hypot(s - 79.24) > 10.
                    && !trees.iter().any(|p| p.pine && distance_sq(p) < 8. * 8.);

                // Younger growth below the overlook keeps the far ridge in view.
                let distance = (x - 18.).hypot(s + 13.);
                let growth = 0.48 + 0.52 * ((distance - 8.) / 28.).clamp(0., 1.);
                let scale = growth * (0.73 + 0.37 * rng.next() + 0.09 * grove);
                trees.push(Placement {
                    x,
                    s,
                    scale,
                    pine,
                    yaw: rng.next() * std::f32::consts::TAU,
                });
                break;
            }
        }
    }
    trees
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trees_reach_every_terrain_tile_but_leave_the_walk_clear() {
        let mut covered = [[false; 20]; 14];
        for p in layout() {
            let col = ((p.x + 160.) / 16.).floor() as usize;
            let row = ((p.s + 8.) / 16.).floor() as usize;
            covered[row][col] = true;
            if p.s < 40. {
                assert!((p.x - trail(p.s)).abs() >= 3.7);
                assert!(!p.pine);
            }
        }
        assert!(covered.into_iter().flatten().all(|occupied| occupied));
    }
}

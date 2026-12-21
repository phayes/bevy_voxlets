//! The same stand, trail clearance and transforms in both ridge examples.
use super::terrain::{Sequence, height, trail};
use bevy::prelude::{Quat, Transform, Vec3};

pub struct Placement {
    pub x: f32,
    pub s: f32,
    pub scale: f32,
    pub pine: bool,
    pub yaw: f32,
}

impl Placement {
    pub fn transform(&self) -> Transform {
        let spread = 1.21 + 0.19 * (self.yaw * 5.).cos();
        Transform::from_xyz(self.x, height(self.x, self.s) - 0.32, -self.s)
            .with_rotation(Quat::from_rotation_y(self.yaw))
            .with_scale(Vec3::new(spread, 1., spread) * self.scale)
    }
}

pub fn layout() -> Vec<Placement> {
    let mut trees = vec![];
    let mut rng = Sequence::new(231877);
    // Jittered cross-slope transects leave an open strip for the trail.
    for (row, n) in [3, 5, 6, 6, 6, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17]
        .into_iter()
        .enumerate()
    {
        let depth = 5. + row as f32 * 8.4;
        for i in 0..n {
            let s = depth + 5.6 * (rng.next() - 0.5);
            let mut x = (i as f32 - 0.5 * (n - 1) as f32 + 0.74 * (rng.next() - 0.5)) * 7.35;
            if s < 40. && (x - trail(s)).abs() < 3.7 {
                x = trail(s) + if row % 2 == 0 { 4.1 } else { -4.1 };
            }
            let pine = s > 82. && rng.next() < 0.68;
            let scale = if pine {
                0.88 + 0.26 * rng.next()
            } else {
                0.69 + 0.36 * rng.next()
            };
            trees.push(Placement {
                x,
                s,
                scale,
                pine,
                yaw: rng.next() * std::f32::consts::TAU,
            });
        }
    }
    trees
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pine_line_stays_distant() {
        let stand = layout();
        assert_eq!(stand.len(), 155);
        assert_eq!(stand.iter().filter(|p| p.pine).count(), 63);
        assert!(stand.iter().any(|p| !p.pine && p.s < 12.));
        assert!(stand.iter().filter(|p| p.pine).all(|p| p.s > 82.));
    }
}

//! Example-only animation. A hierarchy can express shear exactly even
//! though neither individual Transform can. Parent all representations to tip.
use bevy::prelude::*;

#[derive(Component, Default)]
pub struct Sway(pub f32);

#[derive(Component)]
pub struct Tip;

pub fn spawn(world: &mut World, placement: Transform) -> (Entity, Entity) {
    let root = world.spawn((placement, Visibility::Inherited)).id();
    let joint = world
        .spawn((
            Transform::IDENTITY,
            Visibility::Inherited,
            ChildOf(root),
            Sway::default(),
        ))
        .id();
    let tip = world
        .spawn((
            Transform::IDENTITY,
            Visibility::Inherited,
            ChildOf(joint),
            Tip,
        ))
        .id();
    (joint, tip)
}

// R(a) diag(c+d, c-d) R(b) with a-b = pi/2, tan(a+b) = -d.
// This maps (x,y,z) to (x + amount*y, y, z), fixing the trunk base.
fn joints(amount: f32) -> (Transform, Transform) {
    if amount == 0. {
        return (Transform::IDENTITY, Transform::IDENTITY);
    }
    let d = amount * 0.5;
    let c = (1. + d * d).sqrt();
    let half = -0.5 * d.atan();
    let turn = std::f32::consts::FRAC_PI_4;
    (
        Transform::from_rotation(Quat::from_rotation_z(half + turn)).with_scale(Vec3::new(
            c + d,
            c - d,
            1.,
        )),
        Transform::from_rotation(Quat::from_rotation_z(half - turn)),
    )
}

pub fn apply(
    mut bases: Query<(&Sway, &mut Transform, &Children), Changed<Sway>>,
    mut tips: Query<&mut Transform, (With<Tip>, Without<Sway>)>,
) {
    for (sway, mut base, children) in &mut bases {
        let (a, b) = joints(sway.0);
        *base = a;
        for child in children {
            if let Ok(mut tip) = tips.get_mut(*child) {
                *tip = b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_directions_preserve_height_and_base() {
        for amount in [-0.14, -0.022, 0., 0.022, 0.14] {
            let (base, tip) = joints(amount);
            let global = GlobalTransform::from(base) * tip;
            for p in [Vec3::X, Vec3::Z, Vec3::new(1., 20., -3.)] {
                assert!(
                    global
                        .transform_point(p)
                        .abs_diff_eq(p + Vec3::X * (amount * p.y), 1e-5)
                );
            }
        }
    }
}

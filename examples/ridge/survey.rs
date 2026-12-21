//! A repeatable distant camera. The requested scale is the projection at
//! the focus point in physical pixels per metre, even after resizing.
use super::*;
pub const CENTRE: Vec3 = Vec3::new(0., 23., -104.);
pub const FOV: f32 = std::f32::consts::FRAC_PI_3;

#[derive(Clone, Copy, Debug)]
pub struct Survey {
    pub ppm: f32,
    pub elevation: f32,
    pub azimuth: f32,
}

impl Survey {
    pub fn new(ppm: f32, elevation: f32, azimuth: f32) -> Result<Self> {
        ensure!(
            (0.25..=3.5).contains(&ppm),
            "--ppm must be between 0.25 and 3.5"
        );
        ensure!(
            (5.0..=90.).contains(&elevation) && azimuth.is_finite(),
            "invalid survey angles, use 5 to 90 degrees of elevation"
        );
        Ok(Self {
            ppm,
            elevation,
            azimuth,
        })
    }

    pub fn pose(self, height: f32) -> Transform {
        // Preserve a meaningful right vector even looking straight down.
        let rot = Quat::from_rotation_y(self.azimuth.to_radians())
            * Quat::from_rotation_x(-self.elevation.to_radians());
        let dist = self.focal(height) / self.ppm;
        Transform::from_translation(CENTRE + rot * Vec3::Z * dist).with_rotation(rot)
    }

    fn focal(self, height: f32) -> f32 {
        height.max(1.) / (2. * (0.5 * FOV).tan())
    }

    pub fn density(self, centre: Vec3, height: f32) -> f32 {
        let pose = self.pose(height);
        let depth = (centre - pose.translation).dot(*pose.forward());
        self.focal(height) / depth.max(0.01)
    }

    pub fn navigate(&mut self, movement: Vec3, drag: Vec2, wheel: f32, dt: f32) {
        self.azimuth = (self.azimuth + movement.x * dt * 46. - drag.x * 0.2).rem_euclid(360.);
        self.elevation = (self.elevation + movement.y * dt * 32. + drag.y * 0.2).clamp(5., 90.);
        self.ppm = (self.ppm * 2f32.powf(movement.z * dt + wheel * 0.13)).clamp(0.25, 3.5);
    }
}

/// Single-camera HUD data for the optional GPU study.
#[derive(Resource, Default)]
pub struct FarStatus {
    pub pitch: f32,
    pub side: u32,
    pub mode: &'static str,
    pub ready: usize,
    pub total: usize,
    pub active: usize,
    pub transitioning: usize,
    pub shares: std::collections::HashMap<Entity, u16>,
    pub error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn screen_scale_is_physical_even_at_the_pole() {
        for height in [540., 900., 1800.] {
            for degrees in [7., 48., 90.] {
                let v = Survey::new(0.6, degrees, -53.).unwrap();
                let t = v.pose(height);
                assert!((v.density(CENTRE, height) - 0.6).abs() < 1e-5);
                use bevy::camera::CameraProjection;
                let p = PerspectiveProjection {
                    fov: FOV,
                    aspect_ratio: 16. / 9.,
                    near: 0.08,
                    ..default()
                };
                let m = p.get_clip_from_view() * t.to_matrix().inverse();
                let p = m.project_point3(CENTRE);
                let y = m.project_point3(CENTRE + *t.up());
                assert!((p.xy().length()) < 1e-5);
                assert!(((y.y - p.y) * height / 2. - 0.6).abs() < 0.001);
            }
        }
    }
}

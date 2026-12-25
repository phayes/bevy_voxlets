//! Groups overlapping objects by distance from the camera. Drawing the nearest groups first
//! lets later passes skip voxels hidden behind them.
use glam::{Vec3, Vec4};
use lodlets_core::view::View;

/// The most slices of a view.
pub const MOST: usize = 8;
/// How often boxes of voxels have to cover the image, on average, before slices are worth it.
const LAYERS: f32 = 4.;
/// The area of a box, seen from any side, compared with the square of its bounding sphere's radius.
const AREA: f32 = 1.3;
/// Steps for each doubling of the distance from a camera with perspective.
const STEPS: f32 = 32.;
/// Such cameras count distances from 2⁻¹⁶ to 2¹⁶. Nearer and farther ones use the first and last.
const BINS: usize = 32 * STEPS as usize;
/// Places along a crowd's depth that share its objects.
const SAMPLES: usize = 8;

/// The depths between slices, nearest first. The rest are zero, and all are if there is only one
/// slice. Depth is reversed, so 0 is the farthest. Must match `cuts` in `levels.wesl`.
pub type Cuts = [Vec4; MOST / 4];

/// Objects of similar size around a place in the world.
#[derive(Clone, Copy, Debug)]
pub struct Clump {
    pub center: Vec3,
    /// How far from the center the objects can be.
    pub reach: f32,
    /// The radius of the largest object.
    pub size: f32,
    pub count: u32,
}

/// Finds where to split a view. A box of voxels belongs to the first slice whose depth isn't larger
/// than the depth of the box's nearest corner. This only estimates the slices from the centers of
/// objects, so they don't come out exactly alike.
///
/// Pass only objects with voxels that the view might see.
pub fn cuts(view: &View, clumps: impl Iterator<Item = Clump>) -> Cuts {
    let clip = view.clip_from_view;
    let ahead = view.view_from_world.row(2);
    let mut bins = vec![0f32; BINS];
    // Pixels per unit at distance one, or at any distance for parallel rays.
    let across = clip.row(0).truncate().length() * view.image.x;
    let down = clip.row(1).truncate().length() * view.image.y;
    let scale = 0.5 * across.max(down);
    let image = view.image.element_product();
    let depth = |distance: f32| {
        let place = clip * Vec4::new(0., 0., -distance, 1.);
        (place.z / place.w).clamp(0., 1.)
    };
    // With parallel rays, depth changes evenly with distance.
    let parallel = clip.row(3).truncate() == Vec3::ZERO;
    let bin = |distance: f32| {
        let bin = match parallel {
            true => (1. - depth(distance)) * BINS as f32,
            false => (distance.log2() + 16.) * STEPS,
        };
        (bin.max(0.) as usize).min(BINS - 1)
    };
    let start = if parallel { f32::MIN } else { 1e-3 };
    for clump in clumps {
        let Clump {
            center,
            reach,
            size,
            count,
        } = clump;
        let middle = -ahead.dot(center.as_dvec3().extend(1.)) as f32;
        let samples = if reach > 0. { SAMPLES } else { 1 };
        for i in 0..samples {
            let along = (2 * i + 1) as f32 / samples as f32 - 1.;
            let distance = middle + reach * along;
            if !parallel && distance < -size {
                // Behind the camera.
                continue;
            }
            let distance = distance.max(start);
            let w = clip.row(3).dot(Vec4::new(0., 0., -distance, 1.));
            let pixels = size * scale / w.max(1e-3);
            let area = (AREA * pixels * pixels).min(image);
            bins[bin(distance)] += area * count as f32 / samples as f32;
        }
    }

    let all: f32 = bins.iter().sum();
    let mut cuts = [0.; MOST];
    if all >= LAYERS * image {
        let (mut sum, mut full, mut next) = (0., 0, 0);
        for (i, own) in bins.iter().enumerate() {
            sum += own;
            // How many slices have all of their objects. One distance can fill several at once.
            let now = (sum * MOST as f32 / all) as usize;
            if now > full && now < MOST {
                cuts[next] = match parallel {
                    true => 1. - (i + 1) as f32 / BINS as f32,
                    false => depth(((i + 1) as f32 / STEPS - 16.).exp2()),
                };
                next += 1;
                full = now;
            }
        }
    }
    bytemuck::cast(cuts)
}

/// How many slices these depths make.
pub fn count(cuts: &Cuts) -> usize {
    let cuts: &[f32] = bytemuck::cast_slice(cuts);
    1 + cuts.iter().filter(|&&cut| cut > 0.).count()
}

/// Returns the zero-based pass index for `slice`. The renderer divides the `count` slices as
/// evenly as possible among up to `passes` passes, keeping them in near-to-far order.
pub fn pass(slice: usize, count: usize, passes: usize) -> usize {
    slice * count.min(passes) / count
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{
        DMat4, Mat4, Vec2,
        camera::rh::proj::directx::{orthographic, perspective_infinite_reverse},
    };

    fn view(clip_from_view: Mat4, shadow: bool) -> View {
        View {
            view_from_world: DMat4::IDENTITY,
            clip_from_view,
            last: None,
            image: Vec2::new(1000., 1000.),
            shadow,
            error_scale: 1.,
        }
    }

    /// Single objects in a row away from the viewer.
    fn row(count: u32, first: f32, step: f32, size: f32) -> impl Iterator<Item = Clump> + Clone {
        (0..count).map(move |i| Clump {
            center: Vec3::new(0., 0., -first - step * i as f32),
            reach: 0.,
            size,
            count: 1,
        })
    }

    fn list(cuts: &Cuts) -> Vec<f32> {
        let all: &[f32] = bytemuck::cast_slice(cuts);
        let used = all[..count(cuts) - 1].to_vec();
        assert!(all[used.len()..].iter().all(|&cut| cut == 0.));
        used
    }

    /// How many objects have their center in each slice.
    fn sizes(view: &View, cuts: &Cuts, objects: impl Iterator<Item = Clump>) -> Vec<usize> {
        let mut sizes = vec![0; count(cuts)];
        for own in objects {
            let depth = view.clip_from_view.project_point3(own.center).z;
            sizes[list(cuts).iter().filter(|&&cut| depth < cut).count()] += 1;
        }
        sizes
    }

    #[test]
    fn only_dense_views_are_split() {
        let own = view(perspective_infinite_reverse(1., 1., 0.1), false);
        assert_eq!(count(&cuts(&own, std::iter::empty())), 1);
        // One object covers about a hundredth of the image.
        assert_eq!(count(&cuts(&own, row(50, 100., 0.01, 5.))), 1);
        assert!(count(&cuts(&own, row(5000, 100., 0.01, 5.))) > 1);
    }

    #[test]
    fn slices_go_from_near_to_far_and_cover_similar_areas() {
        let lens = perspective_infinite_reverse(1., 1., 0.1);
        let light = orthographic(-50., 50., -50., 50., 1100., 0.);
        for (lens, shadow) in [(lens, false), (light, true)] {
            let own = view(lens, shadow);
            let objects = row(8000, 500., 0.05, 30.);
            let found = cuts(&own, objects.clone());
            let depths = list(&found);
            assert_eq!(depths.len(), MOST - 1);
            assert!(depths.is_sorted_by(|a, b| a > b), "{depths:?}");
            let sizes = sizes(&own, &found, objects);
            assert!(sizes.iter().all(|&own| own > 500), "{sizes:?}");
        }
    }

    #[test]
    fn a_crowd_is_split_like_its_objects() {
        let own = view(perspective_infinite_reverse(1., 1., 0.1), false);
        let crowd = Clump {
            center: Vec3::new(0., 0., -700.),
            reach: 200.,
            size: 30.,
            count: 8000,
        };
        let found = cuts(&own, [crowd].into_iter());
        let sizes = sizes(&own, &found, row(8000, 500., 0.05, 30.));
        assert!(sizes.len() > 4, "{sizes:?}");
        assert!(sizes.iter().all(|&own| own > 300), "{sizes:?}");
    }

    #[test]
    fn objects_at_the_viewer_do_no_harm() {
        let own = view(perspective_infinite_reverse(1., 1., 0.1), false);
        // They surround the camera, and some are behind it.
        let found = cuts(&own, row(1000, -5., 0.01, 5.));
        assert!(list(&found).iter().all(|cut| (0. ..=1.).contains(cut)));
        // Those behind it don't count.
        assert_eq!(count(&cuts(&own, row(1000, -500., 0.01, 5.))), 1);
    }

    #[test]
    fn passes_go_from_near_to_far() {
        let passes = |count, most| {
            (0..count)
                .map(|slice| pass(slice, count, most))
                .collect::<Vec<_>>()
        };
        assert_eq!(passes(8, 4), [0, 0, 1, 1, 2, 2, 3, 3]);
        assert_eq!(passes(5, 4), [0, 0, 1, 2, 3]);
        assert_eq!(passes(2, 4), [0, 1]);
        assert_eq!(passes(1, 4), [0]);
        assert_eq!(passes(4, 1), [0, 0, 0, 0]);
        assert_eq!(passes(8, 3), [0, 0, 0, 1, 1, 1, 2, 2]);
        // Three slices need at most three passes, even when the limit is 100.
        assert_eq!(passes(3, 100), [0, 1, 2]);
    }
}

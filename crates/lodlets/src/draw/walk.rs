//! Chooses the largest tiles each camera or shadow map can draw as a group.
use super::{
    tiles::{Tile, Tiles},
    view::{Frustum, Seen},
};
use glam::{Mat4, Vec3, Vec4};

/// Minimum number of objects worth drawing as a group.
const FEWEST: usize = 4;

/// Above this object count, split a tile into its children whenever possible.
const MOST: usize = 4096;

/// Maximum object count for a parent tile at the edge of a view. Even objects outside the view
/// take up space on the GPU.
const MOST_AT_EDGE: usize = 64;

/// Maximum radius of a parent tile as a fraction of the view's [`Scale`]. Smaller groups near
/// the camera limit how many levels of detail the GPU needs to handle at once.
const WIDEST: f32 = 0.5;

/// Each camera or shadow map has a viewing region and a scale. Both slices must list the same
/// views in the same order.
#[derive(Clone, Copy)]
pub struct Views<'a> {
    pub frusta: &'a [Frustum],
    pub scales: &'a [Scale],
}

/// Reference length for limiting tile size in a view.
#[derive(Clone, Copy, Debug)]
pub enum Scale {
    /// Distance from this eye position to the tile center. Distant tiles can be larger.
    From(Vec3),
    /// Half the smaller of the view's width and height in world units, for orthographic views.
    Across(f32),
}

impl Scale {
    /// Uses the eye position in `eye.xyz` for perspective views. Set `eye.w` to zero for an
    /// orthographic view to derive its size from the world-to-clip matrix.
    pub fn new(clip_from_world: Mat4, eye: Vec4) -> Self {
        if eye.w != 0. {
            return Self::From(eye.truncate());
        }
        let sides = [0, 1].map(|i| clip_from_world.row(i).truncate().length());
        Self::Across(sides[0].max(sides[1]).recip())
    }
}

/// Tiles that may be visible this frame. Each view gets each object at most once.
pub struct Found<T> {
    /// Each entry gives the tile number, the views drawing it as a group, and the value returned
    /// by `whole` in [`find`]. Views that need different drawing data get separate entries for the
    /// same tile.
    pub crowds: Vec<(u32, Seen, T)>,
    /// Tile numbers paired with the views that need to check each object separately.
    pub others: Vec<(u32, Seen)>,
}

/// Finds potentially visible tiles, largest first. For each tile, `whole` receives the views
/// that might see it and returns those that can draw it as a group, along with the drawing data.
/// Each call to `whole` can group another set of views for the same tile. When it returns `None`,
/// the remaining views try smaller tiles or individual objects.
///
/// Views 63 and above share a bit in [`Seen`] and choose together. Other views choose
/// independently. Results follow a stable traversal order.
pub fn find<T>(
    tiles: &Tiles,
    views: Views,
    whole: impl Fn(u32, &Tile, Seen) -> Option<(Seen, T)>,
) -> Found<T> {
    let mut found = Found {
        crowds: vec![],
        others: vec![],
    };
    let all = Seen::which(views.frusta.len(), |_| true);
    for root in tiles.roots() {
        visit(tiles, views, &whole, (root, all), &mut found);
    }
    found
}

/// Records this tile for views that can use it and tries its children for the remaining views.
fn visit<T>(
    tiles: &Tiles,
    views: Views,
    whole: &impl Fn(u32, &Tile, Seen) -> Option<(Seen, T)>,
    (number, mut seen): (u32, Seen),
    found: &mut Found<T>,
) {
    let Some(tile) = tiles.get(number) else {
        return;
    };
    // Without valid stretch bounds, the sphere may miss objects. Keep all remaining views.
    let common = &tile.common;
    if common.stretches.is_some() {
        seen = seen.and(Seen::new(views.frusta, common.sphere));
    }
    if seen.is_empty() {
        return;
    }

    let (count, smallest) = (tile.slots.len(), tile.children.is_empty());
    if count >= FEWEST {
        let mut fits = if smallest {
            seen
        } else {
            let misfit = |view: usize| {
                let sees = views.frusta[view].sees(common.sphere);
                sees && !views.fits(view, common.sphere, count)
            };
            seen.without(Seen::which(views.frusta.len(), misfit))
        };
        while !fits.is_empty()
            && let Some((able, own)) = whole(number, tile, fits)
        {
            debug_assert!(!able.and(fits).is_empty(), "this would never end");
            found.crowds.push((number, able, own));
            (seen, fits) = (seen.without(able), fits.without(able));
        }
    }
    if seen.is_empty() {
        return;
    }
    if smallest || count < FEWEST {
        found.others.push((number, seen));
        return;
    }
    for &child in &tile.children {
        visit(tiles, views, whole, (child, seen), found);
    }
}

impl Views<'_> {
    /// Checks whether a parent tile meets this view's size and object count limits.
    fn fits(&self, view: usize, sphere: Vec4, count: usize) -> bool {
        let scale = match self.scales[view] {
            Scale::From(eye) => eye.distance(sphere.truncate()),
            Scale::Across(half) => half,
        };
        count <= MOST
            && sphere.w <= WIDEST * scale
            && (count <= MOST_AT_EDGE || self.frusta[view].holds(sphere))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::{Camera, Object, ObjectId, Scene};
    use glam::{
        DVec3, UVec2,
        camera::rh::proj::directx::{orthographic, perspective_infinite_reverse},
        dcamera::rh::view::look_at_mat4,
    };
    use lodlets_core::rules::HandoffMode;
    use std::collections::HashMap;

    /// Places unit spheres on a square XZ grid with spacing `apart` in world units.
    fn grid(side: u64, apart: f32) -> (Scene, Tiles) {
        let (mut scene, mut tiles) = (Scene::default(), Tiles::new(32., 8));
        for id in 0..side * side {
            let place = Vec3::new((id % side) as f32, 0., (id / side) as f32);
            scene.insert(Object {
                id: ObjectId(id),
                look: Some(0),
                world: Mat4::from_translation(apart * place),
                mode: HandoffMode::Auto,
                seed: 0,
                shadows: true,
                error_scale: 1.,
                voxel_scale: 1.,
                reach: 0.,
                strength: 1.,
                custom: [0; 2],
            });
        }
        scene.advance();
        let about = |slot| Some((sphere(&scene, slot), 0));
        tiles.update(&scene, (scene.changed(), scene.redrawn()), about);
        (scene, tiles)
    }

    fn sphere(scene: &Scene, slot: u32) -> Vec4 {
        let place = scene.get(slot).unwrap().object.world.w_axis;
        place.truncate().extend(1.)
    }

    type View = (Frustum, Scale);

    fn camera(eye: DVec3, target: DVec3) -> View {
        let lens = perspective_infinite_reverse(1., 1.5, 0.1);
        viewer(eye, target, lens, 1.)
    }

    /// Creates a square orthographic view with side length `width` in world units.
    fn parallel(eye: DVec3, target: DVec3, width: f32) -> View {
        let half = 0.5 * width;
        let lens = orthographic(-half, half, -half, half, 10_000., 0.);
        viewer(eye, target, lens, 0.)
    }

    fn viewer(eye: DVec3, target: DVec3, lens: Mat4, w: f32) -> View {
        let up = DVec3::new(0., 1., 0.1);
        let view = Camera::new(look_at_mat4(eye, target, up), lens, UVec2::splat(100));
        let scale = Scale::new(view.clip_from_world, eye.as_vec3().extend(w));
        (Frustum::new(&view.view(1.)), scale)
    }

    fn find<T>(tiles: &Tiles, views: Vec<View>, whole: impl Fn(u32) -> Option<T>) -> Found<T> {
        let (frusta, scales): (Vec<_>, Vec<_>) = views.into_iter().unzip();
        let views = Views {
            frusta: &frusta,
            scales: &scales,
        };
        super::find(tiles, views, |number, _, seen| Some((seen, whole(number)?)))
    }

    /// Lists tile numbers for one view, separating groups from tiles checked object by object.
    fn found_by<T>(view: usize, found: &Found<T>) -> [Vec<u32>; 2] {
        let crowds = found.crowds.iter().filter(|own| own.1.by(view));
        let others = found.others.iter().filter(|own| own.1.by(view));
        [
            crowds.map(|own| own.0).collect(),
            others.map(|own| own.0).collect(),
        ]
    }

    /// Checks that every visible object appears and no object appears twice. Returns the number
    /// of groups and the number of objects handled individually.
    fn check(scene: &Scene, tiles: &Tiles, view: &View, own: &[Vec<u32>; 2]) -> [usize; 2] {
        let mut times = HashMap::new();
        for &number in own.iter().flatten() {
            for &slot in &tiles.get(number).unwrap().slots {
                *times.entry(slot).or_insert(0) += 1;
            }
        }
        assert!(times.values().all(|&times| times == 1));
        for slot in 0..scene.slots() as u32 {
            assert!(times.contains_key(&slot) || !view.0.sees(sphere(scene, slot)));
        }
        let others = own[1].iter();
        let others = others.map(|&number| tiles.get(number).unwrap().slots.len());
        [own[0].len(), others.sum()]
    }

    #[test]
    fn distant_objects_are_found_in_a_few_large_tiles() {
        // Space 10,000 objects about one small tile width apart across a 3 km square.
        let (scene, tiles) = grid(100, 30.);
        let middle = DVec3::new(1500., 0., 1500.);
        let above = || camera(middle + 5000. * DVec3::Y, middle);
        let found = find(&tiles, vec![above()], |_| Some(()));
        let [crowds, others] = check(&scene, &tiles, &above(), &found_by(0, &found));
        assert!(crowds < 50 && others < 100, "{crowds} and {others}");

        // Close to the ground, nearby groups must shrink as the camera approaches them.
        let inside = || camera(middle + 10. * DVec3::Y, DVec3::ZERO);
        let found = find(&tiles, vec![inside()], |_| Some(()));
        let own = found_by(0, &found);
        check(&scene, &tiles, &inside(), &own);
        let eye = (middle + 10. * DVec3::Y).as_vec3();
        for &number in &own[0] {
            let sphere = tiles.get(number).unwrap().common.sphere;
            assert!(sphere.w <= 0.5 * sphere.truncate().distance(eye));
        }

        // Reject every group and check that individual objects still cover the view.
        let found = find(&tiles, vec![inside()], |_| None::<()>);
        let [crowds, _] = check(&scene, &tiles, &inside(), &found_by(0, &found));
        assert_eq!(crowds, 0);
    }

    #[test]
    fn views_choose_their_tiles_without_each_other() {
        let (scene, tiles) = grid(100, 10.);
        let middle = DVec3::new(500., 0., 500.);
        let sun = middle + DVec3::new(300., 1000., 200.);
        let make = |view: usize| match view {
            0 => camera(middle + 10. * DVec3::Y, DVec3::ZERO),
            1 => parallel(sun, middle, 60.),
            2 => parallel(sun, middle, 3000.),
            _ => camera(middle + 3000. * DVec3::Y, middle),
        };
        // Reject every seventh tile to exercise both grouping and splitting in each view.
        let whole = |number: u32| (!number.is_multiple_of(7)).then_some(());
        let together = find(&tiles, (0..4).map(make).collect(), whole);
        for i in 0..4 {
            let own = found_by(i, &together);
            check(&scene, &tiles, &make(i), &own);
            let alone = find(&tiles, vec![make(i)], whole);
            assert_eq!(own, found_by(0, &alone), "view {i}");
        }

        // Check that offscreen objects take up limited space in the small shadow map's groups.
        let slots = |number: &u32| tiles.get(*number).unwrap().slots.len();
        let listed: usize = found_by(1, &together)[0].iter().map(slots).sum();
        let small = make(1).0;
        let all = 0..scene.slots() as u32;
        let seen = all.filter(|&slot| small.sees(sphere(&scene, slot))).count();
        assert!(seen > 20 && listed < 20 * seen, "{listed} for {seen}");
    }

    /// Views can draw the same tile as a group even when they need separate drawing data.
    #[test]
    fn views_that_disagree_still_get_whole_tiles() {
        let (scene, tiles) = grid(60, 10.);
        let middle = DVec3::new(300., 0., 300.);
        let make = |view: usize| {
            let eye = middle + DVec3::new(20. * view as f64, 900., 0.);
            camera(eye, middle)
        };
        let (frusta, scales): (Vec<_>, Vec<_>) = (0..4).map(make).unzip();
        let views = Views {
            frusta: &frusta,
            scales: &scales,
        };
        // Views 0 and 2 share data. View 1 needs its own entry. View 3 never takes a whole tile.
        let whole = |_: u32, _: &Tile, seen: Seen| {
            let groups = [[0, 2], [1, 1]].into_iter().enumerate();
            let mut groups = groups.map(|(kind, group)| {
                let own = |view: usize| group.contains(&view) && seen.by(view);
                (Seen::which(4, own), kind)
            });
            groups.find(|own| !own.0.is_empty())
        };
        let found = super::find(&tiles, views, whole);
        for i in 0..4 {
            let [crowds, others] = check(&scene, &tiles, &make(i), &found_by(i, &found));
            assert_eq!((crowds > 0, others > 0), (i < 3, i == 3), "view {i}");
        }
        for (_, seen, kind) in &found.crowds {
            let own = [0, 1, 2, 3].map(|view| seen.by(view));
            assert!(if *kind == 1 {
                own == [false, true, false, false]
            } else {
                !own[1]
            });
        }
        assert!(found.crowds.iter().any(|own| own.1.by(0) && own.1.by(2)));
    }

    /// Changes anywhere in a group can force a cached shadow map to redraw. Keep distant objects
    /// out of groups used by small maps.
    #[test]
    fn small_shadow_maps_ignore_what_is_far_away() {
        // Space objects far enough apart to test how tile size affects a narrow view.
        let (scene, tiles) = grid(20, 100.);
        let middle = DVec3::new(1000., 0., 1000.);
        let sun = middle + DVec3::new(300., 1000., 200.);
        // Allow some objects beyond each map's edges while excluding distant corners.
        for (width, furthest) in [(24., 60.), (800., 1000.)] {
            let view = || parallel(sun, middle, width);
            let own = found_by(0, &find(&tiles, vec![view()], |_| Some(())));
            check(&scene, &tiles, &view(), &own);
            for &number in own.iter().flatten() {
                for &slot in &tiles.get(number).unwrap().slots {
                    let place = sphere(&scene, slot).truncate();
                    let apart = place.distance(middle.as_vec3());
                    assert!(apart < furthest, "{apart} from the middle of {width}");
                }
            }
        }
    }

    #[test]
    fn views_that_share_a_bit_miss_nothing() {
        let (scene, tiles) = grid(60, 10.);
        let make = |view: usize| {
            let eye = DVec3::new(10. * view as f64, 40., 300.);
            camera(eye, eye - DVec3::new(0., 40., 30.))
        };
        let found = find(&tiles, (0..70).map(make).collect(), |_| Some(()));
        for i in 0..70 {
            check(&scene, &tiles, &make(i), &found_by(i, &found));
        }
    }
}

//! CPU queries shared by fitting and projected validation. Use the bake
//! crate's tree layout for both transformed children and candidate faces.
use super::super::Observation;
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Ray {
    pub o: Vec3,
    pub d: Vec3,
    pub end: f32,
}
impl Ray {
    pub fn clip(self, lo: Vec3, hi: Vec3) -> Option<(f32, f32)> {
        let (mut a, mut b) = (0f32, self.end);
        for k in 0..3 {
            if self.d[k] == 0. {
                if self.o[k] < lo[k] || self.o[k] > hi[k] {
                    return None;
                }
            } else {
                let t = (lo[k] - self.o[k]) / self.d[k];
                let u = (hi[k] - self.o[k]) / self.d[k];
                a = a.max(t.min(u));
                b = b.min(t.max(u));
            }
        }
        (a <= b).then_some((a, b))
    }
    fn crossing(self, [a, b, c]: [Vec3; 3]) -> Option<(f32, Vec2, bool)> {
        let (u, v) = (b - a, c - a);
        let p = self.d.cross(v);
        let det = u.dot(p);
        if det.abs() <= 1e-7 * u.length() * v.length() {
            return None;
        }
        let s = self.o - a;
        let q = s.cross(u);
        let st = Vec2::new(s.dot(p), self.d.dot(q)) / det;
        let t = v.dot(q) / det;
        if st.min_element() < -1e-6 || st.element_sum() > 1.000001 || t < 0. || t >= self.end {
            return None;
        }
        Some((t, st, det > 0.))
    }
}

pub(super) struct Index {
    nodes: Vec<Node>,
    count: u32,
}
impl Index {
    pub fn new(mut items: Vec<(Bounds, u32)>) -> Self {
        let mut nodes = Vec::new();
        let count = items.len() as u32;
        if count > 0 {
            nodes.resize(accel::node_count(items.len()), Node::default());
            accel::tree(&mut nodes, &mut items, false);
        }
        Self { nodes, count }
    }
    pub fn visit(&self, ray: Ray, mut leaf: impl FnMut(u32)) {
        if self.count == 0 {
            return;
        }
        let mut stack = [0; accel::MAX_DEPTH as usize + 1];
        let mut n = 1;
        while n > 0 {
            n -= 1;
            let node = self.nodes[stack[n] as usize];
            for (flag, id, lo, hi) in [
                (1, node.left, node.lo, node.hi),
                (2, node.right, node.rlo, node.rhi),
            ] {
                if (flag == 2 && self.count == 1) || ray.clip(lo, hi).is_none() {
                    continue;
                }
                if node.flags & flag != 0 {
                    leaf(id);
                } else {
                    stack[n] = id;
                    n += 1;
                }
            }
        }
    }

    /// The first outward crossing ends the current component's contribution.
    /// No ray traverses the gap to another component for material fitting.
    pub fn exit(&self, mesh: &Geometry, face: usize, ray: Ray) -> Option<f32> {
        let mut stop = None;
        self.visit(ray, |id| {
            if id as usize != face
                && let Some((t, _, false)) = ray.crossing(mesh.triangle(id as usize))
                && t > 0.
                && t < stop.unwrap_or(ray.end)
            {
                stop = Some(t);
            }
        });
        stop
    }
}

pub(super) struct Sources<'a, 'b> {
    pub projection: Projection,
    pub tile: Tile,
    scene: &'a Scene<'b>,
    index: Index,
}
#[derive(Default)]
pub(super) struct Work<'a, 'b> {
    scratch: Scratch,
    local: Vec<&'a Placed<'b>>,
}
impl<'a, 'b> Sources<'a, 'b> {
    pub fn new(scene: &'a Scene<'b>, projection: Projection, tile: Tile) -> Self {
        let base = origin(projection, tile);
        let size = extent(projection, tile);
        let inv = projection.axes.transpose();
        let index = Index::new(
            scene
                .children
                .iter()
                .enumerate()
                .filter_map(|(i, s)| {
                    let h = (s.hi - s.lo) * 0.5;
                    let c = inv * (s.lo + h - base);
                    let delta = inv.abs() * h;
                    let (lo, hi) = (c - delta, c + delta);
                    (lo.cmplt(size).all() && hi.cmpgt(Vec3::ZERO).all())
                        .then_some((Bounds(lo, hi), i as u32))
                })
                .collect(),
        );
        Self {
            projection,
            tile,
            scene,
            index,
        }
    }
    pub fn observe(
        &self,
        work: &mut Work<'a, 'b>,
        ray: Ray,
        segment: impl FnMut(f32, f32, f32, f32),
    ) -> Observation {
        work.local.clear();
        self.index
            .visit(ray, |i| work.local.push(&self.scene.children[i as usize]));
        let axes = self.projection.axes;
        let mut obs = work.scratch.trace_segments(
            &work.local,
            origin(self.projection, self.tile) + axes * ray.o,
            axes * ray.d,
            ray.end,
            segment,
        );
        obs.moment = axes.transpose() * obs.moment * axes;
        obs
    }
}

impl Proxy {
    pub(super) fn events(&self, index: &Index, ray: Ray, events: &mut Vec<(f32, usize, Vec2)>) {
        events.clear();
        index.visit(ray, |i| {
            let face = i as usize;
            if let Some((t, st, front)) = ray.crossing(self.geometry.triangle(face))
                && front
            {
                events.push((t, face, st));
            }
        });
        events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        // Rays exactly on the diagonal belong to just one triangle.
        events.dedup_by(|a, b| (a.0 - b.0).abs() <= 4. * f32::EPSILON * a.0.abs().max(1.));
    }
}

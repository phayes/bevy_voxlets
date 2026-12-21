//! Median-split bounds for triangles inside each mesh and for instances in
//! world space. The hierarchy stores indices, so a shoot mesh is built once.
use glam::{DAffine3, DVec3};

use crate::ray::{Bounds, Ray};

impl Bounds {
    pub fn from_points(points: impl IntoIterator<Item = DVec3>) -> Self {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for p in points {
            min = min.min(p);
            max = max.max(p);
        }
        Self { min, max }
    }

    pub fn transformed(self, transform: DAffine3) -> Self {
        // Adding the absolute column contributions works for reflection and shear.
        let centre = transform.transform_point3(self.centre());
        let radius = transform.matrix3.abs() * ((self.max - self.min) * 0.5);
        Self {
            min: centre - radius,
            max: centre + radius,
        }
    }

    fn centre(self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    fn padded(self) -> Self {
        // Conservative culling only. Actual intersections use unpadded geometry.
        let pad = 32. * f64::EPSILON * self.min.abs().max(self.max.abs()).max(DVec3::ONE);
        Self {
            min: self.min - pad,
            max: self.max + pad,
        }
    }
}

enum Children {
    Items(std::ops::Range<usize>),
    Branch(usize, usize),
}

struct Node {
    bounds: Bounds,
    children: Children,
}

pub struct Bvh {
    nodes: Vec<Node>,
    order: Vec<usize>,
}

impl Bvh {
    pub fn new(boxes: Vec<Bounds>) -> Self {
        let mut bvh = Self {
            nodes: Vec::new(),
            order: (0..boxes.len()).collect(),
        };
        if !boxes.is_empty() {
            bvh.split(&boxes, 0, boxes.len());
        }
        bvh
    }

    fn split(&mut self, boxes: &[Bounds], start: usize, end: usize) -> usize {
        let items = &mut self.order[start..end];
        let bounds = Bounds::from_points(items.iter().flat_map(|&i| [boxes[i].min, boxes[i].max]));
        let node = self.nodes.len();
        self.nodes.push(Node {
            bounds: bounds.padded(),
            children: Children::Items(start..end),
        });
        if items.len() > 6 {
            let centres = Bounds::from_points(items.iter().map(|&i| boxes[i].centre()));
            let axis = (centres.max - centres.min).max_position();
            let mid = (end + start) / 2;
            items.select_nth_unstable_by(mid - start, |&a, &b| {
                boxes[a].centre()[axis]
                    .total_cmp(&boxes[b].centre()[axis])
                    .then(a.cmp(&b))
            });
            let left = self.split(boxes, start, mid);
            let right = self.split(boxes, mid, end);
            self.nodes[node].children = Children::Branch(left, right);
        }
        node
    }

    pub fn root(&self) -> Option<Bounds> {
        self.nodes.first().map(|n| n.bounds)
    }

    pub fn visit(&self, ray: Ray, limit: &mut f64, mut visit: impl FnMut(usize, &mut f64)) {
        if let Some(bounds) = self.root()
            && bounds.interval(ray).is_some()
        {
            self.descend(0, ray, limit, &mut visit);
        }
    }

    fn descend(
        &self,
        id: usize,
        ray: Ray,
        limit: &mut f64,
        visit: &mut impl FnMut(usize, &mut f64),
    ) {
        match &self.nodes[id].children {
            Children::Items(range) => {
                for &i in &self.order[range.clone()] {
                    visit(i, limit);
                }
            }
            &Children::Branch(a, b) => {
                let entry = |i: usize| {
                    self.nodes[i]
                        .bounds
                        .interval(Ray { far: *limit, ..ray })
                        .map_or(f64::INFINITY, |(near, _)| near)
                };
                let (ta, tb) = (entry(a), entry(b));
                let pair = if ta <= tb {
                    [(a, ta), (b, tb)]
                } else {
                    [(b, tb), (a, ta)]
                };
                for (child, near) in pair {
                    if near <= *limit {
                        self.descend(child, ray, limit, visit);
                    }
                }
            }
        }
    }
}

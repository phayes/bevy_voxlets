use glam::{DAffine3, DVec3};

use crate::{
    bvh::Bvh,
    film::{Layer, Sample},
    ray::{Bounds, Intersection, Projection, Ray},
};

pub struct Mesh {
    pub layer: Layer,
    pub vertices: Vec<DVec3>,
    pub faces: Vec<[u32; 3]>,
}

impl Mesh {
    pub fn quad(layer: Layer, p: DVec3, u: DVec3, v: DVec3) -> Self {
        Self {
            layer,
            vertices: vec![p, p + u, p + u + v, p + v],
            faces: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    pub fn triangle(&self, face: usize) -> [DVec3; 3] {
        self.faces[face].map(|i| self.vertices[i as usize])
    }

    fn bvh(&self) -> Bvh {
        Bvh::new(
            (0..self.faces.len())
                .map(|i| Bounds::from_points(self.triangle(i)))
                .collect(),
        )
    }
}

pub struct Instance {
    pub mesh: usize,
    pub local_to_world: DAffine3,
}

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub instance: usize,
    pub face: usize,
    pub intersection: Intersection,
}

pub struct Scene {
    pub meshes: Vec<Mesh>,
    pub instances: Vec<Instance>,
    mesh_trees: Vec<Bvh>,
    world_to_local: Vec<DAffine3>,
    instance_tree: Bvh,
    coverage: Option<Box<dyn Fn(Hit) -> bool + Send + Sync>>,
}

impl Scene {
    pub fn untransformed(meshes: Vec<Mesh>) -> Self {
        let instances = (0..meshes.len())
            .map(|mesh| Instance {
                mesh,
                local_to_world: DAffine3::IDENTITY,
            })
            .collect();
        Self::new(meshes, instances)
    }

    pub fn new(meshes: Vec<Mesh>, instances: Vec<Instance>) -> Self {
        let mesh_trees: Vec<_> = meshes.iter().map(Mesh::bvh).collect();
        let boxes = instances
            .iter()
            .map(|i| {
                mesh_trees[i.mesh]
                    .root()
                    .expect("mesh has faces")
                    .transformed(i.local_to_world)
            })
            .collect();
        let world_to_local = instances
            .iter()
            .map(|i| i.local_to_world.inverse())
            .collect();
        Self {
            meshes,
            instances,
            mesh_trees,
            world_to_local,
            instance_tree: Bvh::new(boxes),
            coverage: None,
        }
    }

    /// Install one cutout predicate for primary, light and paired bake rays.
    /// Rejected hits never shorten the BVH search interval.
    pub fn with_coverage(mut self, test: impl Fn(Hit) -> bool + Send + Sync + 'static) -> Self {
        self.coverage = Some(Box::new(test));
        self
    }

    fn accepts(&self, hit: Hit) -> bool {
        self.coverage.as_ref().is_none_or(|test| test(hit))
    }

    pub fn bounds(&self) -> Option<Bounds> {
        self.instance_tree.root()
    }

    pub fn mesh(&self, hit: Hit) -> &Mesh {
        &self.meshes[self.instances[hit.instance].mesh]
    }

    pub fn geometric_normal(&self, hit: Hit) -> DVec3 {
        let [a, b, c] = self.mesh(hit).triangle(hit.face);
        let m = self.instances[hit.instance].local_to_world.matrix3;
        (m * (b - a)).cross(m * (c - a)).normalize()
    }

    // Both the camera and the baker visit the same intersections. Only the
    // camera shrinks the search interval after an accepted surface.
    fn visit(&self, ray: Ray, mut process: impl FnMut(&Mesh, Hit, &mut f64)) {
        let mut limit = ray.far;
        self.instance_tree.visit(ray, &mut limit, |id, limit| {
            let mesh_id = self.instances[id].mesh;
            let mesh = &self.meshes[mesh_id];
            let inv = self.world_to_local[id];
            let local = Ray {
                origin: inv.transform_point3(ray.origin),
                direction: inv.transform_vector3(ray.direction),
                far: *limit,
            };
            let projection = Projection::new(local.direction);
            self.mesh_trees[mesh_id].visit(local, limit, |face, limit| {
                let Some(intersection) = projection.intersect(
                    Ray {
                        far: *limit,
                        ..local
                    },
                    mesh.triangle(face),
                ) else {
                    return;
                };
                process(
                    mesh,
                    Hit {
                        instance: id,
                        face,
                        intersection,
                    },
                    limit,
                );
            });
        });
    }

    pub fn hits(&self, ray: Ray, output: &mut Vec<Hit>) {
        output.clear();
        self.visit(ray, |_, hit, _| {
            if self.accepts(hit) {
                output.push(hit);
            }
        });
        output.sort_unstable_by(|a, b| {
            a.intersection
                .distance
                .total_cmp(&b.intersection.distance)
                .then((a.instance, a.face).cmp(&(b.instance, b.face)))
        });
    }

    /// A rejected intersection cannot update the depth limit. The predicate
    /// gets the triangle and barycentrics for eventual UV mask evaluation.
    pub fn first_hit(&self, ray: Ray, accept: impl Fn(&Mesh, Hit) -> bool) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        self.visit(ray, |mesh, hit, limit| {
            if let Some(old) = best
                && hit.intersection.distance == *limit
                && (hit.instance, hit.face) >= (old.instance, old.face)
            {
                return;
            }
            if self.accepts(hit) && accept(mesh, hit) {
                *limit = hit.intersection.distance;
                best = Some(hit);
            }
        });
        best
    }

    pub fn sample(&self, ray: Ray) -> Sample {
        match self.first_hit(ray, |_, _| true) {
            None => Sample::Sky,
            Some(hit) => Sample::Surface {
                layer: self.meshes[self.instances[hit.instance].mesh].layer,
                depth: hit.intersection.distance,
            },
        }
    }
}

//! Appearance-guided endpoint collapses. Projected error is evaluated on
//! the refitted candidate against the original children at every round.
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct Optimization {
    /// Stop at this many triangles, or earlier when no edit is acceptable.
    pub target: usize,
    pub rounds: u32,
    /// Total increase over the initial mesh, never reset per round.
    pub max_extra_loss: f32,
}
#[derive(Clone, Copy, Debug)]
pub struct Edit {
    pub triangles: usize,
    pub error: Error,
    pub accepted: bool,
}
pub struct Optimized {
    pub mesh: Proxy,
    pub initial: Error,
    /// Includes rejected trials to separate quality stops from topology stops.
    pub trials: Vec<Edit>,
}

struct Offer {
    keep: u32,
    remove: u32,
    cost: f32,
}
fn normal([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a).normalize_or_zero()
}

impl Geometry {
    fn proposals(&self, size: Vec3, importance: &[f32]) -> Vec<Offer> {
        let mut star = vec![Vec::new(); self.points.len()];
        for (i, face) in self.faces.iter().enumerate() {
            for &v in face {
                star[v as usize].push(i);
            }
        }
        let mut offers = Vec::new();
        for (v, ids) in star.iter().enumerate() {
            let remove = v as u32;
            let from = self.points[v];
            // Preserve every planar seam vertex and all edges on a tile seam.
            if from.truncate().min_element() <= 0. || from.truncate().cmpge(size.truncate()).any() {
                continue;
            }
            let mut ring = Vec::new();
            for &id in ids {
                for w in self.faces[id] {
                    if w != remove {
                        ring.push(w);
                    }
                }
            }
            ring.sort_unstable();
            // Skip ambiguous surface-net junctions with non-manifold edges.
            if ring.chunks(2).any(|p| p.len() != 2 || p[0] != p[1])
                || ring.windows(3).any(|p| p[0] == p[2])
            {
                continue;
            }
            ring.dedup();
            'edge: for &keep in &ring {
                let to = self.points[keep as usize];
                if (from.z == 0. || from.z == size.z) && from.z != to.z {
                    continue;
                }
                let dst = &star[keep as usize];
                let mut opposite = Vec::new();
                for &i in ids {
                    let face = self.faces[i];
                    if face.contains(&keep) {
                        opposite.extend(face.into_iter().filter(|&w| w != keep && w != remove));
                    }
                }
                if opposite.len() != 2 || opposite[0] == opposite[1] {
                    continue;
                }
                // Link condition including the tetrahedral duplicate case.
                for &i in dst {
                    let f = self.faces[i];
                    if f.contains(&remove) {
                        continue;
                    }
                    for w in f {
                        if w != keep && ring.contains(&w) && !opposite.contains(&w) {
                            continue 'edge;
                        }
                    }
                    if opposite.iter().all(|w| f.contains(w))
                        && ids
                            .iter()
                            .any(|&j| opposite.iter().all(|w| self.faces[j].contains(w)))
                    {
                        continue 'edge;
                    }
                }
                let mut cost = 0.;
                for &i in ids {
                    let f = self.faces[i];
                    let old = normal(self.triangle(i));
                    let displacement = (to - from).dot(old).abs() / size.max_element();
                    let angle = if f.contains(&keep) {
                        1.
                    } else {
                        let new = f.map(|w| {
                            if w == remove {
                                to
                            } else {
                                self.points[w as usize]
                            }
                        });
                        let cosine = old.dot(normal(new));
                        if cosine <= 0.1 {
                            continue 'edge;
                        }
                        1. - cosine.min(1.)
                    };
                    cost += importance[i] * (angle + displacement) + displacement;
                }
                offers.push(Offer { keep, remove, cost });
            }
        }
        offers.sort_by(|a, b| {
            a.cost
                .total_cmp(&b.cost)
                .then(a.remove.cmp(&b.remove))
                .then(a.keep.cmp(&b.keep))
        });
        let mut claimed = vec![false; star.len()];
        offers.retain(|o| {
            let vertices = [o.keep, o.remove]
                .into_iter()
                .flat_map(|v| star[v as usize].iter().flat_map(|&id| self.faces[id]));
            if vertices.clone().any(|v| claimed[v as usize]) {
                return false;
            }
            for v in vertices {
                claimed[v as usize] = true;
            }
            true
        });
        offers
    }

    fn collapse(&self, offers: &[Offer]) -> Self {
        let mut remap = (0..self.points.len() as u32).collect::<Vec<_>>();
        for o in offers {
            remap[o.remove as usize] = o.keep;
        }
        let mut compact = vec![u32::MAX; self.points.len()];
        let mut out = Self::default();
        for face in &self.faces {
            let f = face.map(|v| remap[v as usize] as usize);
            if f[0] == f[1] || f[1] == f[2] || f[2] == f[0] {
                continue;
            }
            out.faces.push(f.map(|v| {
                if compact[v] == u32::MAX {
                    compact[v] = out.points.len() as u32;
                    out.points.push(self.points[v]);
                }
                compact[v]
            }));
        }
        out
    }
}

impl Scene<'_> {
    /// Use a surface net, use the same material policy, and train only
    /// on the supplied views. Reserve a separate Reference for evaluation.
    pub fn optimize_proxy(
        &self,
        base: &Proxy,
        training: &Reference,
        config: Optimization,
    ) -> Result<Optimized> {
        let side = base.chart_side;
        ensure!(
            config.max_extra_loss.is_finite() && config.max_extra_loss >= 0.,
            "invalid loss budget"
        );
        let initial = training.measure(base)?;
        let limit = initial.loss() + config.max_extra_loss;
        let sources = Sources::new(self, base.projection, base.tile);
        let size = extent(base.projection, base.tile);
        let mut trials = Vec::new();
        let mut mesh = base.clone();
        for _ in 0..config.rounds {
            let available = mesh.geometry.faces.len().saturating_sub(config.target) / 2;
            if available == 0 {
                break;
            }
            let offers = mesh.geometry.proposals(size, &training.importance(&mesh));
            let mut count = offers.len().min(available);
            while count != 0 {
                let geometry = mesh.geometry.collapse(&offers[..count]);
                let candidate = sources.fit(geometry, side, base.oblique)?;
                let error = training.measure(&candidate)?;
                let accepted = error.loss() <= limit;
                trials.push(Edit {
                    triangles: candidate.geometry.faces.len(),
                    error,
                    accepted,
                });
                if accepted {
                    mesh = candidate;
                    break;
                }
                count /= 2;
            }
            if count == 0 {
                break;
            }
        }
        Ok(Optimized {
            mesh,
            initial,
            trials,
        })
    }
}

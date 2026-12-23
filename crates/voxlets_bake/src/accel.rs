use super::*;
use rayon::prelude::*;
use std::sync::OnceLock;

/// Matches nibe_gpu::spatial::bvh::BvhNode. Internal links are relative to the tree root.
#[derive(Copy, Clone, Default, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Node {
    pub lo: Vec3,
    pub left: u32,
    pub hi: Vec3,
    pub right: u32,
    pub rlo: Vec3,
    pub parent: u32,
    pub rhi: Vec3,
    pub flags: u32,
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Instance {
    pub inv: Mat4,
    pub base: u32,
    pub count: u32,
    pub pad: u32,
    pub force_scalar: u32,
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Surface {
    pub base: u32,
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub cutoff: f32,
    pub pad: [u32; 3],
}
#[derive(Clone, Copy)]
pub(crate) struct Bounds(pub Vec3, pub Vec3);
impl Bounds {
    fn combine(self, b: Self) -> Self {
        Self(self.0.min(b.0), self.1.max(b.1))
    }
    fn transform(self, m: Mat4) -> Self {
        let c = m.transform_point3((self.1 + self.0) * 0.5);
        let e = (self.1 - self.0) * 0.5;
        let d = m.x_axis.truncate().abs() * e.x
            + m.y_axis.truncate().abs() * e.y
            + m.z_axis.truncate().abs() * e.z;
        Self(c - d, c + d)
    }
}
// Every subtree can finish with median splits within this depth. The
// reference traverser sizes its pending stack from the same bound.
pub(super) const MAX_DEPTH: u32 = u32::BITS;
type Items = Vec<(Bounds, u32)>;
// For a tree shared by many placements, pay the extra CPU build time
// once to reduce the number of visited nodes for every ray. Compare
// binned surface area on each axis. Fall back to the median if the
// centroids coincide or the split would lead to deep recursion.
fn split_sah(items: &mut [(Bounds, u32)]) -> Option<usize> {
    const BINS: usize = 12;
    let centre = |b: Bounds| (b.0 + b.1) * 0.5;
    let mut low = Vec3::splat(f32::INFINITY);
    let mut high = -low;
    for (b, _) in items.iter() {
        low = low.min(centre(*b));
        high = high.max(centre(*b));
    }
    let empty = Bounds(Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    let area = |b: Bounds| {
        let d = b.1 - b.0;
        d.x * d.y + d.y * d.z + d.z * d.x
    };
    let bin = |b: Bounds, k: usize| {
        let f = (centre(b)[k] - low[k]) / (high[k] - low[k]);
        ((f * BINS as f32) as usize).min(BINS - 1)
    };
    let mut best = None;
    let mut cost = f32::INFINITY;
    for axis in 0..3 {
        if high[axis] <= low[axis] {
            continue;
        }
        let mut buckets = [(empty, 0usize); BINS];
        for (b, _) in items.iter() {
            let slot = &mut buckets[bin(*b, axis)];
            slot.0 = slot.0.combine(*b);
            slot.1 += 1;
        }
        let mut suffix = [empty; BINS];
        suffix[BINS - 1] = buckets[BINS - 1].0;
        for i in (0..BINS - 1).rev() {
            suffix[i] = suffix[i + 1].combine(buckets[i].0);
        }
        let mut left = empty;
        let mut count = 0;
        for i in 0..BINS - 1 {
            left = left.combine(buckets[i].0);
            count += buckets[i].1;
            let right = items.len() - count;
            if count.min(right) < items.len().div_ceil(16) {
                continue;
            }
            let score = area(left) * count as f32 + area(suffix[i + 1]) * right as f32;
            if score < cost {
                cost = score;
                best = Some((axis, i));
            }
        }
    }
    let (axis, cut) = best?;
    let mut n = 0;
    for i in 0..items.len() {
        if bin(items[i].0, axis) <= cut {
            items.swap(n, i);
            n += 1;
        }
    }
    Some(n)
}

// Build smaller branches on one thread to avoid scheduling overhead.
const PARALLEL_ITEMS: usize = 1024;

/// Returns whether every item passes the check. Large batches run in parallel.
fn all<T: Sync>(items: &[T], check: impl Fn(&T) -> bool + Send + Sync) -> bool {
    if items.len() < PARALLEL_ITEMS {
        items.iter().all(check)
    } else {
        items.par_iter().all(check)
    }
}

/// Converts each index and item in parallel for large batches.
/// Appends results in input order regardless of batch size.
fn append<T: Sync, U: Send>(
    out: &mut Vec<U>,
    items: &[T],
    convert: impl Fn(usize, &T) -> U + Sync,
) {
    if items.len() < PARALLEL_ITEMS {
        out.extend(items.iter().enumerate().map(|(i, item)| convert(i, item)));
    } else {
        out.par_extend(
            items
                .par_iter()
                .enumerate()
                .map(|(i, item)| convert(i, item)),
        );
    }
}

/// Returns how many nodes to allocate for a nonempty [`tree`].
/// Even a single item needs a root node.
pub(crate) fn node_count(items: usize) -> usize {
    items.saturating_sub(1).max(1)
}

/// Returns the smallest box that contains all the items. Panics on empty input.
fn enclose(items: &[(Bounds, u32)]) -> Bounds {
    items.iter().map(|x| x.0).reduce(Bounds::combine).unwrap()
}

/// Groups nearby items so a ray can skip whole groups it misses.
/// Pass at least one item and exactly `node_count(items.len())` nodes.
/// Building the tree reorders `items` and puts the root at `nodes[0]`.
pub(crate) fn tree(nodes: &mut [Node], items: &mut [(Bounds, u32)], sah: bool) {
    // Links count from the tree root. This slice starts at `index`.
    fn emit(
        nodes: &mut [Node],
        index: u32,
        items: &mut [(Bounds, u32)],
        parent: u32,
        levels_left: u32,
    ) -> Bounds {
        let bounds = enclose(items);
        // Allow an uneven split only if there's room to finish the tree
        // by splitting the remaining groups in half.
        let split = if items.len() >= 4 && (items.len() - 1).ilog2() + 1 < levels_left {
            split_sah(items)
        } else {
            None
        };
        let mid = split.unwrap_or_else(|| {
            let axis = (bounds.1 - bounds.0).max_position();
            let mid = items.len().div_ceil(2);
            if items.len() > 2 {
                items.select_nth_unstable_by(mid, |a, b| {
                    let key = |v: Bounds| v.0[axis] + v.1[axis];
                    key(a.0).total_cmp(&key(b.0)).then(a.1.cmp(&b.1))
                });
            }
            mid
        });
        let parallel = items.len() >= PARALLEL_ITEMS;
        let (l, r) = items.split_at_mut(mid);
        let flags = u32::from(l.len() == 1) | (u32::from(r.len() == 1) << 1);

        // Store the left branch before the right, regardless of which finishes first.
        // A lone item goes directly in its parent, so it needs no extra node.
        let (node, rest) = nodes.split_first_mut().unwrap();
        let (left_nodes, right_nodes) = rest.split_at_mut(l.len().saturating_sub(1));
        let left_index = index + 1;
        let right_index = left_index + left_nodes.len() as u32;
        let child = |nodes: &mut [Node], at: u32, chunk: &mut [(Bounds, u32)]| match chunk {
            [] => (0, Bounds(Vec3::ZERO, Vec3::ZERO)),
            [(box_, id)] => (*id, *box_),
            _ => (
                at,
                emit(nodes, at, chunk, index, levels_left.saturating_sub(1)),
            ),
        };
        let mut build_left = || child(left_nodes, left_index, l);
        let mut build_right = || child(right_nodes, right_index, r);
        let ((left, Bounds(lo, hi)), (right, Bounds(rlo, rhi))) = if parallel {
            rayon::join(build_left, build_right)
        } else {
            (build_left(), build_right())
        };
        *node = Node {
            lo,
            hi,
            left,
            right,
            rlo,
            rhi,
            parent,
            flags,
        };
        bounds
    }
    assert_eq!(nodes.len(), node_count(items.len()));
    emit(nodes, 0, items, 0, if sah { MAX_DEPTH } else { 0 });
}

/// Immutable two-level BVH and packed inputs shared across all bake levels.
pub struct Prepared {
    pub(crate) vertices: Vec<Vertex>,
    pub(crate) faces: Vec<[u32; 4]>,
    pub(crate) instances: Vec<Instance>,
    /// Each mesh's range of triangles in `faces`.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    pub(crate) meshes: Vec<std::ops::Range<u32>>,
    /// Mesh index and original transform for each placement, in `instances` order.
    /// Reconstructing the transform from its inverse can shift nearly flat meshes.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    pub(crate) placed: Vec<(u32, Mat4)>,
    /// Trees built during preparation, with zeroed space for deferred trees.
    pub(crate) small_nodes: Vec<Node>,
    /// Meshes whose trees can wait until the baker chooses a CPU or GPU build.
    pub(crate) large: Vec<LargeMesh>,
    /// Complete set of trees cached after the CPU fills the reserved space.
    all_nodes: OnceLock<Vec<Node>>,
    pub(crate) surfaces: Vec<Surface>,
    pub(crate) texels: Vec<Texel>,
    pub(crate) root: u32,
    pub(crate) bounds: Bounds,
    pub(crate) hash: [u8; 16],
    candidates: Vec<Bounds>,
}

/// A mesh placed once with enough triangles to qualify for GPU tree building.
pub(crate) struct LargeMesh {
    /// Index of the first node in the shared node array.
    pub root: u32,
    /// Range of triangle indices in `Prepared::faces`.
    pub faces: std::ops::Range<u32>,
    /// Box enclosing all triangles in mesh coordinates.
    #[cfg_attr(not(feature = "gpu"), expect(dead_code))]
    pub bounds: Bounds,
}
impl LargeMesh {
    /// Returns the slots reserved for this mesh in the shared node array.
    pub fn nodes(&self) -> std::ops::Range<usize> {
        let root = self.root as usize;
        root..root + node_count(self.faces.len())
    }
}

// Minimum triangle count for building a mesh tree on the GPU.
const LARGE_MESH: usize = 65_536;

/// Instructions for building one search tree.
struct Job {
    /// Bounding boxes and indices of triangles or mesh placements.
    items: Items,
    /// Use surface area to choose splits that can reduce the work per ray.
    sah: bool,
    /// Reserve space now and build the tree at bake time.
    later: bool,
}

/// Pairs each triangle's bounding box with its face index, starting at `first`.
fn triangle_items(vertices: &[Vertex], faces: &[[u32; 4]], first: u32) -> Items {
    let mut items = vec![];
    append(&mut items, faces, |i, face| {
        let [a, b, c] = [face[0], face[1], face[2]].map(|v| vertices[v as usize].position);
        let bb = Bounds(a.min(b).min(c), a.max(b).max(c));
        (bb, first + i as u32)
    });
    items
}

impl Prepared {
    pub(crate) fn build(src: &Source, selection: Option<(&[Option<Fit>], Fit)>) -> Result<Self> {
        ensure!(!src.placements.is_empty(), "no placements");
        let included = |i: usize| selection.is_none_or(|(fits, _)| fits[i].is_some());
        // Drop unused materials before validation, upload and cache hashing.
        // Preserve original ordering among the included meshes and surfaces.
        let mut used = vec![selection.is_none(); src.materials.len()];
        for (i, mesh) in src.meshes.iter().enumerate().filter(|(i, _)| included(*i)) {
            ensure!(mesh.material < used.len(), "missing material on mesh {i}");
            used[mesh.material] = true;
        }
        let mut remap = vec![0u32; used.len()];
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
        let mut instances = Vec::new();
        let mut surfaces = Vec::new();
        let mut texels = Vec::new();
        for (i, m) in src.materials.iter().enumerate() {
            if !used[i] {
                continue;
            }
            remap[i] = surfaces.len().try_into()?;
            ensure!(
                m.width > 0
                    && m.height > 0
                    && m.width.checked_mul(m.height) == u32::try_from(m.texels.len()).ok()
                    && m.cutoff.is_finite()
                    && m.cutoff >= 0.
                    && m.texels.iter().all(|t| t.rgba.is_finite()
                        && t.normal.is_finite()
                        && t.rgba.min_element() >= 0.
                        && t.rgba.max_element() <= 1.),
                "invalid material"
            );
            surfaces.push(Surface {
                base: texels.len().try_into()?,
                width: m.width,
                height: m.height,
                flags: u32::from(m.double_sided)
                    | u32::from(m.bilinear) << 1
                    | (m.wrap[0] as u32) << 2
                    | (m.wrap[1] as u32) << 4,
                cutoff: m.cutoff,
                pad: [0; 3],
            });
            texels.extend_from_slice(&m.texels);
        }
        // Use the more expensive split for reused meshes and the top
        // level. A single mesh placement keeps the cheap median build.
        let mut uses = vec![0usize; src.meshes.len()];
        for p in &src.placements {
            ensure!(p.mesh < uses.len(), "missing mesh");
            uses[p.mesh] += 1;
        }
        let mut meshes = vec![];
        let mut placed = vec![];
        let mut roots = vec![];
        // Keep triangle trees in mesh order so each shape indexes its own triangles.
        // The placement tree comes last.
        let mut trees: Vec<Job> = vec![];
        let mut large = vec![];
        let mut node_total = 0;
        for (idx, mesh) in src.meshes.iter().enumerate() {
            if !included(idx) {
                roots.push(None);
                continue;
            }
            ensure!(!mesh.faces.is_empty(), "empty mesh");
            let finite = |v: &Vertex| {
                v.position.is_finite()
                    && v.normal.is_finite()
                    && v.uv.is_finite()
                    && v.tangent.is_finite()
            };
            ensure!(all(&mesh.vertices, finite), "non-finite vertex");
            let valid = |f: &[u32; 3]| f.iter().all(|&i| (i as usize) < mesh.vertices.len());
            ensure!(all(&mesh.faces, valid), "invalid vertex index");

            // Adjust vertex indices as each mesh joins the shared arrays.
            let base = vertices.len() as u32;
            let first = faces.len() as u32;
            let material = remap[mesh.material];
            append(&mut vertices, &mesh.vertices, |_, v| *v);
            append(&mut faces, &mesh.faces, |_, &[a, b, c]| {
                [base + a, base + b, base + c, material]
            });
            let items = triangle_items(&vertices, &faces[first as usize..], first);
            let range = first..faces.len() as u32;
            let shape = meshes.len() as u32;
            meshes.push(range.clone());

            // Reserve the same node range whichever device builds the tree.
            // The CPU spends more time choosing splits for meshes used more than once.
            let root = node_total as u32;
            node_total += node_count(items.len());
            let bounds = enclose(&items);
            roots.push(Some((shape, root, bounds)));
            let sah = uses[idx] > 1;
            let later = cfg!(feature = "gpu") && !sah && items.len() >= LARGE_MESH;
            if later {
                large.push(LargeMesh {
                    root,
                    faces: range,
                    bounds,
                });
            }
            trees.push(Job { items, sah, later });
        }
        let mut top = vec![];
        let mut candidates = vec![];
        let count_kept: usize = uses
            .iter()
            .enumerate()
            .filter(|(i, _)| included(*i))
            .map(|(_, n)| *n)
            .sum();
        for p in &src.placements {
            let Some((shape, base, bb)) = roots[p.mesh] else {
                continue;
            };
            let triangles = &trees[shape as usize].items;
            let count = triangles.len() as u32;
            let m = p.transform;
            placed.push((shape, m));
            ensure!(
                m.is_finite() && m.row(3) == Vec4::W && m.determinant() != 0.,
                "expected invertible affine placement"
            );
            let inv = m.inverse();
            ensure!(inv.is_finite(), "invalid transform");
            let b = bb.transform(m);
            top.push((b, instances.len() as u32));
            instances.push(Instance {
                inv,
                base,
                count,
                pad: 0,
                force_scalar: u32::from(selection.is_some_and(|(fits, layout)| {
                    layout == Fit::Directional && fits[p.mesh] == Some(Fit::Scalar)
                })),
            });
            // Large instanced shoots stay instanced through both traversal and culling.
            if count_kept.saturating_mul(count as usize) < 1_000_000 {
                append(&mut candidates, triangles, |_, (bb, _)| bb.transform(m));
            } else {
                candidates.push(b);
            }
        }
        let bounds = enclose(&top);
        let root = node_total as u32;
        node_total += node_count(top.len());
        trees.push(Job {
            items: top,
            sah: true,
            later: false,
        });

        // Give each tree its own slice so workers can build them in parallel
        // without changing the root positions recorded above.
        let build_trees = || {
            // Request zeroed storage so workers can fill their slices directly.
            let mut nodes: Vec<Node> = bytemuck::zeroed_vec(node_total);
            let mut rest = nodes.as_mut_slice();
            let mut jobs = Vec::with_capacity(trees.len());
            for job in &mut trees {
                let (own, others) = rest.split_at_mut(node_count(job.items.len()));
                rest = others;
                if !job.later {
                    jobs.push((own, job));
                }
            }
            jobs.into_par_iter()
                .for_each(|(nodes, job)| tree(nodes, &mut job.items, job.sah));
            nodes
        };
        let hash_inputs = || {
            let mut hash = XxHash3_128::new();
            for bytes in [
                bytemuck::cast_slice::<_, u8>(&vertices),
                bytemuck::cast_slice(&faces),
                bytemuck::cast_slice(&instances),
                bytemuck::cast_slice(&surfaces),
                bytemuck::cast_slice(&texels),
            ] {
                hash.write(&(bytes.len() as u64).to_le_bytes());
                hash.write(bytes);
            }
            hash.finish_128().to_be_bytes()
        };
        let (small_nodes, hash) = rayon::join(build_trees, hash_inputs);
        Ok(Self {
            vertices,
            faces,
            instances,
            meshes,
            placed,
            small_nodes,
            large,
            all_nodes: OnceLock::new(),
            surfaces,
            texels,
            root,
            bounds,
            hash,
            candidates,
        })
    }

    /// Returns all trees, building and caching any missing ones on the CPU.
    /// Call once before parallel searches to avoid duplicate builds.
    pub(crate) fn nodes(&self) -> &[Node] {
        if self.large.is_empty() {
            return &self.small_nodes;
        }
        if let Some(nodes) = self.all_nodes.get() {
            return nodes;
        }
        let mut nodes = self.small_nodes.clone();
        for mesh in &self.large {
            let faces = &self.faces[mesh.faces.start as usize..mesh.faces.end as usize];
            let mut items = triangle_items(&self.vertices, faces, mesh.faces.start);
            tree(&mut nodes[mesh.nodes()], &mut items, false);
        }
        // Build before taking the lock. Otherwise Rayon could run a second task
        // on this thread that waits forever for the lock held by the first.
        self.all_nodes.get_or_init(|| nodes)
    }
    pub(crate) fn active(&self, grid: Grid) -> Vec<u32> {
        let cell = |p: Vec3| {
            ((p - grid.lower) / grid.edge)
                .floor()
                .as_uvec3()
                .min(grid.dims - 1)
        };
        // Set one bit for each cell that might contain geometry.
        let mark = |boxes: &[Bounds]| {
            let mut bits = vec![0u64; grid.cells() as usize / 64];
            for &Bounds(lo, hi) in boxes {
                let a = cell(lo);
                let b = cell(hi);
                for z in a.z..=b.z {
                    for y in a.y..=b.y {
                        for x in a.x..=b.x {
                            let i = grid.index(glam::UVec3::new(x, y, z));
                            bits[i as usize / 64] |= 1u64 << (i % 64);
                        }
                    }
                }
            }
            bits
        };
        // Merge separate grids so workers never write to the same bits.
        let share = self
            .candidates
            .len()
            .div_ceil(rayon::current_num_threads())
            .max(PARALLEL_ITEMS);
        let bits = self
            .candidates
            .par_chunks(share)
            .map(mark)
            .reduce_with(|mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a |= b);
                a
            })
            .unwrap_or_default();
        let mut ids = Vec::new();
        for (block, mut word) in bits.into_iter().enumerate() {
            while word != 0 {
                ids.push(block as u32 * 64 + word.trailing_zeros());
                word &= word - 1;
            }
        }
        ids
    }
}

#[test]
fn bvh_depth_and_coverage() {
    for coincident in [false, true] {
        let mut items: Items = (0..4096)
            .map(|i| {
                let x = if coincident {
                    0.
                } else {
                    (i as f32 / 48.).exp2()
                };
                let p = Vec3::new(x, 0., 0.);
                (Bounds(p, p + Vec3::ONE), i)
            })
            .collect();
        let mut nodes = vec![Node::default(); node_count(items.len())];
        tree(&mut nodes, &mut items, true);
        let mut ids = vec![false; items.len()];
        let mut todo = vec![(0, 0)];
        while let Some((idx, depth)) = todo.pop() {
            assert!(depth < MAX_DEPTH);
            let node = nodes[idx];
            for (bit, child) in [(1, node.left), (2, node.right)] {
                if node.flags & bit != 0 {
                    assert!(!std::mem::replace(&mut ids[child as usize], true));
                } else {
                    assert_eq!(nodes[child as usize].parent, idx as u32);
                    todo.push((child as usize, depth + 1));
                }
            }
        }
        assert!(ids.iter().all(|seen| *seen));
    }
}

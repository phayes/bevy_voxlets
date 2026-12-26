use super::*;
use anyhow::Context;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::{ops::Range, sync::OnceLock};

/// Matches nibe_gpu::spatial::bvh::BvhNode. Internal links are relative to the tree root.
#[derive(Copy, Clone, Default, Pod, Zeroable)]
#[repr(C)]
pub struct Node {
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
pub struct Instance {
    pub inv: Mat4,
    pub base: u32,
    pub count: u32,
    /// Placement tint packed with a shared exponent, or zero when [`Placed::tinted`] is false.
    pub color: u32,
    pub force_scalar: u32,
}

/// Encodes a colour that passes [`valid_color`] using 9 bits per channel and a shared
/// exponent. Matches Nibe's `pack_rgb9e5ufloat`.
pub(crate) fn pack_color(color: Vec3) -> u32 {
    // Use the smallest exponent that lets the brightest channel fit in 9 bits after rounding.
    let largest = color.max_element();
    let fits = |e: &i32| (largest * 2f32.powi(24 - e)).round() < 512.;
    let exponent = (0..31).find(fits).unwrap_or(31);
    let channels = (color * 2f32.powi(24 - exponent)).round().as_uvec3();
    channels.x | channels.y << 9 | channels.z << 18 | (exponent as u32) << 27
}

pub(crate) fn unpack_color(packed: u32) -> Vec3 {
    let channels = Vec3::from_array([0, 9, 18].map(|shift| (packed >> shift & 511) as f32));
    channels * 2f32.powi((packed >> 27) as i32 - 24)
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct Surface {
    pub base: u32,
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub cutoff: f32,
    pub pad: [u32; 3],
}
impl Surface {
    /// Pass the first texel index, texture dimensions in pixels and wrap modes in U, V order.
    pub fn new(
        base: u32,
        [width, height]: [u32; 2],
        cutoff: f32,
        bilinear: bool,
        double_sided: bool,
        wrap: [Wrap; 2],
    ) -> Self {
        let flags = u32::from(double_sided)
            | u32::from(bilinear) << 1
            | (wrap[0] as u32) << 2
            | (wrap[1] as u32) << 4;
        Self {
            base,
            width,
            height,
            flags,
            cutoff,
            pad: [0; 3],
        }
    }
}
#[derive(Clone, Copy)]
pub struct Bounds(pub Vec3, pub Vec3);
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
    #[cfg(feature = "parallel")]
    if items.len() >= PARALLEL_ITEMS {
        return items.par_iter().all(check);
    }
    items.iter().all(check)
}

/// Converts each index and item in parallel for large batches.
/// Appends results in input order regardless of batch size.
fn append<T: Sync, U: Send>(
    out: &mut Vec<U>,
    items: &[T],
    convert: impl Fn(usize, &T) -> U + Sync,
) {
    #[cfg(feature = "parallel")]
    if items.len() >= PARALLEL_ITEMS {
        out.par_extend(
            items
                .par_iter()
                .enumerate()
                .map(|(i, item)| convert(i, item)),
        );
        return;
    }
    out.extend(items.iter().enumerate().map(|(i, item)| convert(i, item)));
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
            #[cfg(feature = "parallel")]
            {
                rayon::join(build_left, build_right)
            }
            #[cfg(not(feature = "parallel"))]
            {
                (build_left(), build_right())
            }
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

/// The ranges and material for one mesh in the shared buffers.
#[derive(Clone)]
pub struct Shape {
    pub vertices: Range<u32>,
    /// Triangle indices. The search tree starts at node `faces.start`.
    pub faces: Range<u32>,
    pub surface: u32,
    /// Box around the triangles before placement.
    pub bounds: Bounds,
}

/// Mesh placements in the scene. Keep all three lists in the same order.
pub struct Placed {
    pub instances: Vec<Instance>,
    /// Shape index and original transform. Reconstructing it from the inverse can shift
    /// nearly flat meshes.
    pub copies: Vec<(u32, Mat4)>,
    pub boxes: Vec<Bounds>,
    /// Box enclosing every placement.
    pub bounds: Bounds,
    /// Whether any placement supplies a tint.
    pub tinted: bool,
}

/// One copy of a shape for [`Placed::new`].
pub struct Copied {
    pub shape: u32,
    pub transform: Mat4,
    pub color: Option<Vec3>,
    /// Use the same voxel density in every direction for this copy.
    pub force_scalar: bool,
}

impl Placed {
    /// Returns an error if there are no copies, a tint fails [`valid_color`], or a transform
    /// is not finite and affine with a finite inverse. Panics on an out-of-range shape index.
    pub fn new(shapes: &[Shape], copies: &[Copied]) -> Result<Self> {
        let mut instances = vec![];
        let mut boxes = vec![];
        let mut kept = vec![];
        let tinted = copies.iter().any(|c| c.color.is_some());
        for copy in copies {
            let (id, transform) = (copy.shape, copy.transform);
            let color = copy.color.unwrap_or(Vec3::ONE);
            ensure!(
                transform.is_finite()
                    && transform.row(3) == Vec4::W
                    && transform.determinant() != 0.,
                "expected invertible affine placement"
            );
            let inv = transform.inverse();
            ensure!(inv.is_finite(), "invalid transform");
            ensure!(
                valid_color(color),
                "a placement has a colour that is negative, too large or not a number"
            );
            let shape = &shapes[id as usize];
            instances.push(Instance {
                inv,
                base: shape.faces.start,
                count: shape.faces.len() as u32,
                color: if tinted { pack_color(color) } else { 0 },
                force_scalar: copy.force_scalar.into(),
            });
            boxes.push(shape.bounds.transform(transform));
            kept.push((id, transform));
        }
        let bounds = boxes.iter().copied().reduce(Bounds::combine);
        Ok(Self {
            instances,
            copies: kept,
            boxes,
            bounds: bounds.context("no placements")?,
            tinted,
        })
    }
}

/// Validated triangles, textures and placements. Reuse these for different voxel sizes.
pub struct Prepared {
    pub(crate) vertices: Vec<Vertex>,
    /// Colours in vertex order. Empty if no included mesh supplies vertex colours.
    pub(crate) colors: Vec<Vec3>,
    pub(crate) faces: Vec<[u32; 4]>,
    pub(crate) shapes: Vec<Shape>,
    pub(crate) placed: Placed,
    pub(crate) surfaces: Vec<Surface>,
    pub(crate) texels: Vec<Texel>,
    pub(crate) hash: [u8; 16],
    /// Search trees for CPU baking, built on first use.
    trees: OnceLock<Trees>,
}

/// What the CPU baker uses to find triangles near a cell or ray.
pub(crate) struct Trees {
    /// Store shape trees in mesh order, followed by the placement tree.
    pub nodes: Vec<Node>,
    /// Boxes around triangles or whole placements that flag cells worth checking.
    candidates: Vec<Bounds>,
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
        // For a selection, validate and hash only the materials its meshes use.
        // Keep the original order of both meshes and materials.
        let mut used = vec![selection.is_none(); src.materials.len()];
        for (i, mesh) in src.meshes.iter().enumerate().filter(|(i, _)| included(*i)) {
            ensure!(mesh.material < used.len(), "missing material on mesh {i}");
            used[mesh.material] = true;
        }
        let mut remap = vec![0u32; used.len()];
        let mut vertices = Vec::new();
        let mut faces = Vec::new();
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
                    && u64::from(m.width) * u64::from(m.height) == m.texels.len() as u64
                    && m.cutoff.is_finite()
                    && m.cutoff >= 0.
                    && m.texels.iter().all(|t| t.rgba.is_finite()
                        && t.normal.is_finite()
                        && t.rgba.min_element() >= 0.
                        && t.rgba.max_element() <= 1.),
                "invalid material"
            );
            surfaces.push(Surface::new(
                texels.len().try_into()?,
                [m.width, m.height],
                m.cutoff,
                m.bilinear,
                m.double_sided,
                m.wrap,
            ));
            texels.extend_from_slice(&m.texels);
        }

        // Fill missing colours with white so all meshes can use the same vertex indices for RGB.
        let mut meshes = src.meshes.iter().enumerate();
        let colored = meshes.any(|(i, mesh)| included(i) && !mesh.colors.is_empty());
        let mut colors = vec![];

        let mut shapes = vec![];
        let mut numbers = vec![None; src.meshes.len()];
        for (idx, mesh) in src.meshes.iter().enumerate() {
            if !included(idx) {
                continue;
            }
            ensure!(!mesh.faces.is_empty(), "empty mesh");
            ensure!(
                mesh.colors.is_empty() || mesh.colors.len() == mesh.vertices.len(),
                "a mesh has the wrong number of vertex colours"
            );
            ensure!(
                all(&mesh.colors, |&c| valid_color(c)),
                "a vertex colour is negative, too large or not a number"
            );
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
            let base = u32::try_from(vertices.len())?;
            let first = u32::try_from(faces.len())?;
            let surface = remap[mesh.material];
            append(&mut vertices, &mesh.vertices, |_, v| *v);
            let end = u32::try_from(vertices.len())?;
            if colored {
                colors.extend_from_slice(&mesh.colors);
                colors.resize(vertices.len(), Vec3::ONE);
            }
            append(&mut faces, &mesh.faces, |_, &[a, b, c]| {
                [base + a, base + b, base + c, surface]
            });
            numbers[idx] = Some(shapes.len() as u32);
            shapes.push(Shape {
                vertices: base..end,
                faces: first..faces.len().try_into()?,
                surface,
                bounds: enclose(&triangle_items(&vertices, &faces[first as usize..], first)),
            });
        }

        // Keep the placements of included meshes, in their original order.
        let mut copies = vec![];
        for p in &src.placements {
            let number = numbers.get(p.mesh).context("missing mesh")?;
            let scalar = selection.is_some_and(|(fits, layout)| {
                layout == Fit::Directional && fits[p.mesh] == Some(Fit::Scalar)
            });
            copies.extend(number.map(|shape| Copied {
                shape,
                transform: p.transform,
                color: p.color,
                force_scalar: scalar,
            }));
        }
        let placed = Placed::new(&shapes, &copies)?;

        let mut hash = XxHash3_128::new();
        for bytes in [
            bytemuck::cast_slice::<_, u8>(&vertices),
            bytemuck::cast_slice(&faces),
            bytemuck::cast_slice(&placed.instances),
            bytemuck::cast_slice(&surfaces),
            bytemuck::cast_slice(&texels),
        ] {
            hash.write(&(bytes.len() as u64).to_le_bytes());
            hash.write(bytes);
        }
        // Preserve existing cache keys for sources without colours.
        if colored || placed.tinted {
            hash.write(&[placed.tinted.into()]);
            hash.write(bytemuck::cast_slice(&colors));
        }
        Ok(Self {
            vertices,
            colors,
            faces,
            shapes,
            placed,
            surfaces,
            texels,
            hash: hash.finish_128().to_be_bytes(),
            trees: OnceLock::new(),
        })
    }

    /// Returns the node where the tree of placements starts.
    pub(crate) fn root(&self) -> u32 {
        self.faces.len() as u32
    }

    /// Returns the search trees, building them on the first call. Call this once before
    /// parallel searches to avoid duplicate builds.
    pub(crate) fn trees(&self) -> &Trees {
        // Build before locking. Rayon may run another task on this thread during the
        // build. If it asks for the same lock, neither task can finish.
        match self.trees.get() {
            Some(trees) => trees,
            None => {
                let trees = self.build_trees();
                self.trees.get_or_init(|| trees)
            }
        }
    }

    fn build_trees(&self) -> Trees {
        let mut uses = vec![0usize; self.shapes.len()];
        for &(shape, _) in &self.placed.copies {
            uses[shape as usize] += 1;
        }
        #[cfg(feature = "parallel")]
        let shapes = self.shapes.par_iter();
        #[cfg(not(feature = "parallel"))]
        let shapes = self.shapes.iter();
        let mut items: Vec<Items> = shapes
            .map(|shape| {
                let Range { start, end } = shape.faces;
                let faces = &self.faces[start as usize..end as usize];
                triangle_items(&self.vertices, faces, start)
            })
            .collect();

        // For large scenes, use one box per copy to avoid storing a box per triangle.
        let mut candidates = vec![];
        for (&(shape, transform), &whole) in self.placed.copies.iter().zip(&self.placed.boxes) {
            let triangles = &items[shape as usize];
            if self.placed.copies.len().saturating_mul(triangles.len()) < 1_000_000 {
                append(&mut candidates, triangles, |_, (b, _)| {
                    b.transform(transform)
                });
            } else {
                candidates.push(whole);
            }
        }

        // Optimize splits for placements and repeated meshes. Split other meshes in half.
        items.push(self.placed.boxes.iter().copied().zip(0..).collect());
        uses.push(usize::MAX);

        // Give each tree its own slice so workers can build them in parallel. A tree of
        // several items leaves the last node of its slice unused.
        let total = self.faces.len() + self.placed.boxes.len();
        let mut nodes: Vec<Node> = bytemuck::zeroed_vec(total);
        let mut rest = nodes.as_mut_slice();
        let mut jobs = vec![];
        for (items, uses) in items.iter_mut().zip(uses) {
            let (own, others) = rest.split_at_mut(items.len());
            rest = others;
            jobs.push((&mut own[..node_count(items.len())], items, uses > 1));
        }
        #[cfg(feature = "parallel")]
        let jobs = jobs.into_par_iter();
        #[cfg(not(feature = "parallel"))]
        let jobs = jobs.into_iter();
        jobs.for_each(|(nodes, items, sah)| tree(nodes, items, sah));
        Trees { nodes, candidates }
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
        let candidates = &self.trees().candidates;
        #[cfg(not(feature = "parallel"))]
        let bits = mark(candidates);
        #[cfg(feature = "parallel")]
        let share = candidates
            .len()
            .div_ceil(rayon::current_num_threads())
            .max(PARALLEL_ITEMS);
        #[cfg(feature = "parallel")]
        let bits = candidates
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
fn packed_colors_stay_close() {
    assert_eq!(pack_color(Vec3::ONE), 0x84020100);
    assert_eq!(pack_color(Vec3::ZERO), 0);
    assert_eq!(unpack_color(pack_color(Vec3::ZERO)), Vec3::ZERO);
    // Check rounding at the midpoint and at the nearest representable value below it.
    let half = 2f32.powi(-9);
    assert_eq!(
        pack_color(Vec3::new(1., half, half.next_down())),
        0x80000300
    );
    // Rounding up to 512 requires a larger shared exponent.
    let values = [1e-6, 0.3, 0.99999, 1.7, 4.2, 511.6, MAX_COLOR];
    for largest in values {
        let color = Vec3::new(largest, 0.4 * largest, 0.01 * largest);
        for color in [color, Vec3::new(color.z, color.x, color.y)] {
            let apart = (unpack_color(pack_color(color)) - color).abs();
            let most = (largest / 511.).max(2f32.powi(-25));
            assert!(apart.max_element() <= most, "{color}");
        }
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

/// Read-only slices into a validated source, suitable for device upload.
pub struct PreparedView<'a> {
    pub vertices: &'a [Vertex],
    pub colors: &'a [Vec3],
    pub faces: &'a [[u32; 4]],
    pub shapes: &'a [Shape],
    pub placed: &'a Placed,
    pub surfaces: &'a [Surface],
    pub texels: &'a [Texel],
}
impl Prepared {
    pub fn view(&self) -> PreparedView<'_> {
        PreparedView {
            vertices: &self.vertices,
            colors: &self.colors,
            faces: &self.faces,
            shapes: &self.shapes,
            placed: &self.placed,
            surfaces: &self.surfaces,
            texels: &self.texels,
        }
    }
}

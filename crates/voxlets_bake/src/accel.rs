use super::*;
use sha2::{Digest, Sha256};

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
    pub flip: u32,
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
type Items = Vec<(Bounds, u32)>;
fn tree(nodes: &mut Vec<Node>, mut items: Items) -> (u32, u32, Bounds) {
    fn emit(
        nodes: &mut Vec<Node>,
        base: u32,
        items: &mut [(Bounds, u32)],
        parent: u32,
    ) -> (u32, Bounds) {
        let index = nodes.len() as u32 - base;
        nodes.push(Node::default());
        let bounds = items.iter().map(|x| x.0).reduce(Bounds::combine).unwrap();
        let axis = (bounds.1 - bounds.0).max_position();
        let mid = items.len().div_ceil(2);
        if items.len() > 2 {
            items.select_nth_unstable_by(mid, |a, b| {
                let key = |v: Bounds| v.0[axis] + v.1[axis];
                key(a.0).total_cmp(&key(b.0)).then(a.1.cmp(&b.1))
            });
        }
        let (l, r) = items.split_at_mut(mid);
        let mut child = |chunk: &mut [(Bounds, u32)]| match chunk {
            [] => (0, Bounds(Vec3::ZERO, Vec3::ZERO)),
            [(box_, id)] => (*id, *box_),
            _ => emit(nodes, base, chunk, index),
        };
        let (left, Bounds(lo, hi)) = child(l);
        let (right, Bounds(rlo, rhi)) = child(r);
        let flags = u32::from(l.len() == 1) | (u32::from(r.len() == 1) << 1);
        nodes[(base + index) as usize] = Node {
            lo,
            hi,
            left,
            right,
            rlo,
            rhi,
            parent,
            flags,
        };
        (index, bounds)
    }
    let base = nodes.len() as u32;
    let (_, bounds) = emit(nodes, base, &mut items, 0);
    (base, items.len() as u32, bounds)
}

/// Immutable two-level BVH and packed inputs shared across all bake levels.
pub struct Prepared {
    pub(crate) vertices: Vec<Vertex>,
    pub(crate) faces: Vec<[u32; 4]>,
    pub(crate) instances: Vec<Instance>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) surfaces: Vec<Surface>,
    pub(crate) texels: Vec<Texel>,
    pub(crate) root: u32,
    pub(crate) bounds: Bounds,
    pub(crate) hash: [u8; 32],
    candidates: Vec<Bounds>,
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
        let mut nodes = Vec::new();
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
                    && (0.0..=1.0).contains(&m.cutoff)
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
                flags: u32::from(m.double_sided) + 2 * u32::from(m.bilinear),
                cutoff: m.cutoff,
                pad: [0; 3],
            });
            texels.extend_from_slice(&m.texels);
        }
        let mut roots = vec![];
        let mut boxes = vec![];
        for (idx, mesh) in src.meshes.iter().enumerate() {
            if !included(idx) {
                roots.push(None);
                boxes.push(Vec::new());
                continue;
            }
            ensure!(!mesh.faces.is_empty(), "empty mesh");
            ensure!(
                mesh.vertices.iter().all(|v| v.position.is_finite()
                    && v.normal.is_finite()
                    && v.uv.is_finite()
                    && v.tangent.is_finite()),
                "non-finite vertex"
            );
            let base = vertices.len() as u32;
            vertices.extend_from_slice(&mesh.vertices);
            let mut entries = vec![];
            for &face in &mesh.faces {
                ensure!(
                    face.iter().all(|&i| (i as usize) < mesh.vertices.len()),
                    "invalid vertex index"
                );
                let [a, b, c] = face.map(|i| mesh.vertices[i as usize].position);
                let bb = Bounds(a.min(b).min(c), a.max(b).max(c));
                entries.push((bb, faces.len() as u32));
                faces.push([
                    base + face[0],
                    base + face[1],
                    base + face[2],
                    remap[mesh.material],
                ]);
            }
            boxes.push(entries.iter().map(|x| x.0).collect::<Vec<_>>());
            roots.push(Some(tree(&mut nodes, entries)));
        }
        let mut top = vec![];
        let mut candidates = vec![];
        let count_kept = src
            .placements
            .iter()
            .filter(|p| p.mesh < roots.len() && included(p.mesh))
            .count();
        for p in &src.placements {
            ensure!(p.mesh < roots.len(), "missing mesh");
            let Some((base, count, bb)) = roots[p.mesh] else {
                continue;
            };
            let m = p.transform;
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
                flip: u32::from(m.determinant() < 0.),
                force_scalar: u32::from(selection.is_some_and(|(fits, layout)| {
                    layout == Fit::Directional && fits[p.mesh] == Some(Fit::Scalar)
                })),
            });
            // Large instanced shoots stay instanced through both traversal and culling.
            if count_kept.saturating_mul(count as usize) < 1_000_000 {
                candidates.extend(boxes[p.mesh].iter().map(|bb| bb.transform(m)));
            } else {
                candidates.push(b);
            }
        }
        let (root, _, bounds) = tree(&mut nodes, top);
        let mut hash = Sha256::new();
        for bytes in [
            bytemuck::cast_slice::<_, u8>(&vertices),
            bytemuck::cast_slice(&faces),
            bytemuck::cast_slice(&instances),
            bytemuck::cast_slice(&surfaces),
            bytemuck::cast_slice(&texels),
        ] {
            hash.update((bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
        Ok(Self {
            vertices,
            faces,
            instances,
            nodes,
            surfaces,
            texels,
            root,
            bounds,
            hash: hash.finalize().into(),
            candidates,
        })
    }
    pub(crate) fn active(&self, grid: Grid) -> Vec<u32> {
        let mut bits = vec![0u64; grid.cells() as usize / 64];
        for &Bounds(lo, hi) in &self.candidates {
            let cell = |p: Vec3| {
                ((p - grid.lower) / grid.edge)
                    .floor()
                    .as_uvec3()
                    .min(grid.dims - 1)
            };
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

//! Ordinary draws bind aligned ranges, scene draws bind their common buffer.
//! A change of traversal never requires re-encoding an already resident mip.
use super::*;

#[derive(Clone)]
pub(crate) struct Field {
    pub buffer: Buffer,
    pub offset: u64,
    pub size: u64,
}
impl From<Buffer> for Field {
    fn from(buffer: Buffer) -> Self {
        Self {
            size: buffer.size(),
            offset: 0,
            buffer,
        }
    }
}
impl Field {
    pub fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: self.offset,
            size: std::num::NonZeroU64::new(self.size),
        })
    }
}

pub(super) struct Arena {
    pub buffer: Buffer,
    levels: usize,
}

// Offset alignment applies to the starts. The last range needs no tail pad.
fn ranges(sizes: &[u64], alignment: u64, limit: u64) -> Option<(Vec<u64>, u64)> {
    let mut end = 0u64;
    let mut offsets = Vec::with_capacity(sizes.len());
    for &size in sizes {
        let start = end.checked_next_multiple_of(alignment)?;
        end = start.checked_add(size)?;
        if end > limit {
            return None;
        }
        offsets.push(start);
    }
    (end > 0).then_some((offsets, end))
}

fn allocate(d: &wgpu::Device, size: u64) -> Buffer {
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Voxlets resident fields"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

pub(super) fn wants_index(cache: &Cache, d: &wgpu::Device) -> bool {
    let settings = cache.settings;
    cache.method == VoxletExperiment::Off
        && (!cache.dense_lists.is_empty()
            || [false, true]
                .into_iter()
                .any(|s| match settings.for_view(s) {
                    VoxletTraversal::RayQuery => d
                        .features()
                        .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
                    VoxletTraversal::TileLists => true,
                    _ => false,
                }))
}

// Try the largest admissions first, each in the smallest gap that fits.
// Reconstruct free ranges only on membership changes. Queue ordering
// protects the previous draw's reads when a range is reused.
fn gaps(
    mut live: Vec<(u64, u64)>,
    requests: &[u64],
    alignment: u64,
    size: u64,
) -> Option<Vec<u64>> {
    use std::collections::BTreeSet;
    live.sort_unstable();
    let mut cursor = 0;
    let mut free = BTreeSet::new();
    for (start, len) in live.into_iter().chain([(size, 0)]) {
        if start > cursor {
            free.insert((start - cursor, cursor));
        }
        cursor = (start + len).next_multiple_of(alignment);
    }
    let mut order: Vec<_> = (0..requests.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(requests[i]));
    let mut slots = vec![0; requests.len()];
    for i in order {
        let len = requests[i];
        let &(room, start) = free.range((len, 0)..).next()?;
        free.remove(&(room, start));
        slots[i] = start;
        let used = len.next_multiple_of(alignment);
        if used < room {
            free.insert((room - used, start + used));
        }
    }
    Some(slots)
}

// If the scene exceeds one binding, split surviving ranges back into
// ordinary buffers. Never strand a small survivor in a large stale slab.
pub(super) fn arrange(
    cache: &mut Cache,
    admitted: &[Key],
    cost: impl Fn(Key) -> usize,
    stats: &mut VoxletStats,
    d: &wgpu::Device,
    queue: &wgpu::Queue,
) -> HashMap<Key, Field> {
    let mut fresh: Vec<_> = admitted
        .iter()
        .copied()
        .filter(|k| !cache.buffers.contains_key(k))
        .collect();
    let settings = cache.settings;
    let want = wants_index(cache, d);
    let limits = d.limits();
    let alignment = u64::from(limits.min_storage_buffer_offset_alignment);
    let ceiling = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        .min(
            settings
                .resident_bytes
                .saturating_sub(stats.cut_table_bytes) as u64,
        );
    if let Some(a) = cache.arena.as_mut() {
        let size = a.buffer.size();
        if size <= ceiling && fresh.is_empty() && a.levels == cache.buffers.len() {
            stats.shared_bytes = size as usize;
            return HashMap::new();
        }
        if want && size <= ceiling && !cache.buffers.is_empty() {
            let used = cache.buffers.values().map(|r| r.buffer.size).sum::<u64>();
            let requests: Vec<_> = fresh.iter().map(|&k| cost(k) as u64).collect();
            let total = used + requests.iter().sum::<u64>();
            if total <= size
                && total >= size / 2
                && let Some(offsets) = gaps(
                    cache
                        .buffers
                        .values()
                        .map(|r| (r.buffer.offset, r.buffer.size))
                        .collect(),
                    &requests,
                    alignment,
                    size,
                )
            {
                stats.shared_bytes = size as usize;
                a.levels = cache.buffers.len() + fresh.len();
                return fresh
                    .into_iter()
                    .enumerate()
                    .map(|(i, k)| {
                        (
                            k,
                            Field {
                                buffer: a.buffer.clone(),
                                offset: offsets[i],
                                size: requests[i],
                            },
                        )
                    })
                    .collect();
            }
        }
    } else if !want {
        return HashMap::new();
    }
    fresh.extend(cache.buffers.keys().copied());
    fresh.sort_unstable();
    let sizes: Vec<_> = fresh.iter().map(|&k| cost(k) as u64).collect();
    let plan = want
        .then(|| {
            ranges(
                &sizes,
                u64::from(limits.min_storage_buffer_offset_alignment),
                ceiling,
            )
        })
        .flatten();
    if plan.is_none() && cache.arena.is_none() {
        return HashMap::new();
    }
    let mut new = HashMap::new();
    let arena = plan.map(|(offsets, size)| {
        // Grow streaming slabs geometrically. Keep small fixed stands exact.
        let size = if fresh.len() > 64 {
            let growth = cache.arena.as_ref().map_or(size, |a| {
                a.buffer.size().saturating_mul(2).min(size + size / 2)
            });
            size.max(growth).max(size + size / 16).min(ceiling) & !3
        } else {
            size
        };
        stats.shared_bytes = size as usize;
        stats.new_field_bytes += size as usize;
        (
            Arena {
                buffer: allocate(d, size),
                levels: fresh.len(),
            },
            offsets,
        )
    });
    let mut encoder = None;
    for (i, key) in fresh.into_iter().enumerate() {
        let dest = if let Some((a, offsets)) = &arena {
            Field {
                buffer: a.buffer.clone(),
                offset: offsets[i],
                size: sizes[i],
            }
        } else if cache.buffers.contains_key(&key) {
            stats.new_field_bytes += sizes[i] as usize;
            allocate(d, sizes[i]).into()
        } else {
            continue;
        };
        if let Some(r) = cache.buffers.get_mut(&key) {
            let old = &r.buffer;
            debug_assert_eq!(old.size, dest.size);
            encoder
                .get_or_insert_with(|| d.create_command_encoder(&default()))
                .copy_buffer_to_buffer(
                    &old.buffer,
                    old.offset,
                    &dest.buffer,
                    dest.offset,
                    old.size,
                );
            stats.moved_bytes += old.size as usize;
            r.buffer = dest;
        } else {
            new.insert(key, dest);
        }
    }
    if let Some(e) = encoder {
        queue.submit([e.finish()]);
    }
    cache.arena = arena.map(|a| a.0);
    new
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reuse_fragmented_ranges() {
        let live = vec![(256, 32), (64, 64)];
        assert_eq!(
            gaps(live.clone(), &[32, 100, 64], 32, 320),
            Some(vec![288, 128, 0])
        );
        assert!(gaps(live, &[132], 32, 320).is_none());
    }
    #[test]
    fn padding_and_fallback() {
        assert_eq!(
            ranges(&[12, 256, 32], 256, 544),
            Some((vec![0, 256, 512], 544))
        );
        assert!(ranges(&[12, 256, 32], 256, 543).is_none());
        assert!(ranges(&[], 256, 4096).is_none());
        assert!(ranges(&[u64::MAX, 4], 256, u64::MAX).is_none());
    }
}

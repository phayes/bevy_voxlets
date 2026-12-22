//! Manage GPU memory for voxel fields. Keep a coarse fallback for each visible
//! asset and use the remaining space for more detail.
use super::*;

/// Evict an unused field once it reaches this age, or sooner if space runs out.
const COLD_FRAMES: u32 = 120;

/// GPU memory reserved for fields and tables that choose detail by region.
struct Budget {
    /// Maximum bytes a shader can bind in one buffer range.
    limit: usize,
    /// Total space limit, including padding, when adding optional data.
    quota: usize,
    align: usize,
    reserved: usize,
    /// Reserved bytes including gaps needed to align fields in GPU memory.
    padded: usize,
}

impl Budget {
    /// Reserve pinned fallbacks even if they exceed the memory target. Skip only
    /// those too large for a shader to bind.
    fn new(frame: &Frame, cache: &Cache, pins: &HashSet<Key>, stats: &mut VoxletStats) -> Self {
        // Leave room in large indexed scenes to reduce the need to move
        // fields in GPU memory when levels change.
        let capacity = frame.scene.settings.resident_bytes;
        let indexed = storage::wants_index(cache, frame.dev);
        let mut budget = Self {
            limit: frame.limit,
            quota: if indexed && pins.len() > 64 {
                capacity - capacity / 20
            } else {
                capacity
            },
            align: if indexed {
                frame.dev.limits().min_storage_buffer_offset_alignment as usize
            } else {
                1
            },
            reserved: 0,
            padded: 0,
        };

        // Count cached fallbacks too, since the memory target can change.
        for n in pins.iter().map(|&key| frame.cost(key)) {
            if n <= budget.limit {
                budget.add_field(n);
            }
        }
        stats.pinned_excess_bytes = budget.reserved.saturating_sub(capacity);
        budget
    }
    fn fits_field(&self, n: usize) -> bool {
        self.padded + n.next_multiple_of(self.align) <= self.quota
    }
    fn add_field(&mut self, n: usize) {
        self.reserved += n;
        self.padded += n.next_multiple_of(self.align);
    }
    // Each table has its own buffer and needs no alignment gap.
    fn fits_table(&self, n: usize) -> bool {
        n <= self.limit && self.padded + n <= self.quota
    }
    fn add_table(&mut self, n: usize) {
        self.reserved += n;
        self.padded += n;
    }
}

/// Discard cached fields when an asset disappears, reloads or changes its
/// GPU encoding.
pub(super) fn discard_replaced(scene: &Scene, cache: &mut Cache) {
    let cancelled = &mut cache.loads.stats.cancelled_levels;
    cache.buffers.retain(|(id, _), b| {
        let keep = scene.assets.get(id).is_some_and(|a| {
            Arc::ptr_eq(&b.asset.0, &a.0) && b.codec == Codec::of(&scene.settings, a)
        });
        *cancelled += u64::from(!keep && b.load.is_some());
        keep
    });
}

/// Fields selected for this frame. Call the methods in the order shown, from
/// [`Self::admit`] through [`Self::bytes`]. Each step relies on earlier ones.
pub(super) struct Residency {
    budget: Budget,
    admitted: Vec<Key>,
    used: HashSet<Key>,
    /// Pending streamed levels counted at admission, including new requests.
    /// Later completions and cancellations leave this count unchanged.
    loading: usize,
}

impl Residency {
    /// Choose which fields to keep or load. Take every pinned fallback a shader
    /// can bind, then try finer levels in [`Demand::refinements`] order as the
    /// memory and loading limits allow.
    pub fn admit(
        frame: &Frame,
        demand: &Demand,
        cache: &mut Cache,
        stats: &mut VoxletStats,
    ) -> Self {
        let order = demand.refinements(frame);
        let mut budget = Budget::new(frame, cache, &demand.pins, stats);
        let mut admitted = Vec::new();
        let mut loading = cache.buffers.values().filter(|r| r.load.is_some()).count();
        for key in demand.pins.iter().copied().chain(order) {
            let n = frame.cost(key);
            if n > budget.limit {
                continue;
            }
            let coarse = demand.pins.contains(&key);
            let fresh = !cache.buffers.contains_key(&key);
            // Reserve space for the whole streamed field now. Charge each piece
            // to the upload budget when it's copied.
            let asset = &frame.scene.assets[&key.0];
            let streamed = !coarse && asset.stream().is_some();
            // Skip partial loads that the current limits prevent from finishing.
            if streamed
                && !cache.ready(key)
                && cache.loads.over_budget(asset, key.1, frame.streaming)
            {
                continue;
            }
            let now = if streamed {
                cache
                    .loads
                    .admits(key, asset, frame.scene.frame, loading, frame.streaming)
            } else {
                frame.can_upload(n, stats)
            };
            if !coarse && (!budget.fits_field(n) || (fresh && !now)) {
                cache.loads.stats.deferred_levels += usize::from(streamed && fresh);
                continue;
            }
            // Pinned fallbacks already have space reserved.
            if !coarse {
                budget.add_field(n);
            }
            if fresh && streamed {
                loading += 1;
            } else if fresh {
                stats.uploaded_bytes += n;
            }
            admitted.push(key);
        }
        let used = admitted.iter().copied().collect();
        Self {
            budget,
            admitted,
            used,
            loading,
        }
    }

    /// Build or reuse tables that let individual regions use the next coarser
    /// level. Give selected fields first claim on memory, then tables, then
    /// unused fields that could stay cached.
    pub fn cut_tables(
        &mut self,
        frame: &Frame,
        demand: &Demand,
        cache: &Cache,
        stats: &mut VoxletStats,
    ) -> HashMap<Key, CutTable> {
        let mut tables = HashMap::new();
        if demand.cut_fields.is_empty() {
            return tables;
        }
        for &key in &self.admitted {
            // A region can switch only if we keep both levels.
            if !demand.cut_fields.contains(&key) || !self.used.contains(&(key.0, key.1 + 1)) {
                continue;
            }
            let resident = cache.buffers.get(&key);
            let backing = &*frame.scene.assets[&key.0].0;
            // For streamed fields, the last piece supplies the error per region.
            let errors = match backing {
                Backing::Memory { data, .. } => data.cluster(key.1).map(|(_, errors)| errors),
                Backing::Stream(_) => resident
                    .and_then(|r| r.cuts.as_ref())
                    .map(|c| c.errors.as_slice()),
            };
            let Some(errors) = errors else {
                continue;
            };
            let bytes = std::mem::size_of_val(errors);
            if !self.budget.fits_table(bytes) {
                continue;
            }

            let old = resident
                .and_then(|r| r.decisions.as_ref())
                .filter(|table| table.tolerance == frame.tolerance);
            let table = if let Some(table) = old {
                table.clone()
            } else {
                if !frame.can_upload(bytes, stats) {
                    continue;
                }
                let words = match backing {
                    Backing::Memory { data, .. } => {
                        let [fine, parent] = [0, 1].map(|i| &data.levels()[key.1 + i]);
                        cuts::cut_words(fine, parent, errors, frame.tolerance)
                    }
                    Backing::Stream(_) => {
                        let scores = cache.buffers[&key].cuts.as_ref().unwrap();
                        cuts::streamed_words(scores, frame.tolerance)
                    }
                };
                stats.uploaded_bytes += bytes;
                CutTable {
                    tolerance: frame.tolerance,
                    buffer: buffer(frame.dev, bytemuck::cast_slice(&words)),
                    active_bands: cuts::active_bands(&words),
                }
            };
            self.budget.add_table(bytes);
            stats.cut_table_bytes += bytes;
            tables.insert(key, table);
        }
        tables
    }

    /// Free unselected fields, keeping recent, complete ones while space lasts.
    /// Consider the most recently used fields first.
    pub fn evict(&mut self, frame: &Frame, cache: &mut Cache) {
        let mut cold: Vec<_> = cache
            .buffers
            .iter()
            .filter(|(k, _)| !self.used.contains(k))
            .map(|(&key, b)| (frame.scene.frame.wrapping_sub(b.used), key))
            .collect();
        cold.sort_unstable();
        for (age, key) in cold {
            let n = frame.cost(key);
            let resident = cache.buffers.get_mut(&key).unwrap();
            resident.decisions = None;
            // Removing an unfinished field also cancels its load.
            let partial = resident.load.is_some();
            if partial || age >= COLD_FRAMES || !self.budget.fits_field(n) {
                cache.loads.stats.cancelled_levels += u64::from(partial);
                cache.buffers.remove(&key);
            } else {
                self.budget.add_field(n);
            }
        }
    }

    /// Assign GPU space and any decision tables to the selected fields. Upload
    /// new decoded fields and coarse fallbacks now. Finer streamed fields get
    /// their data in [`Self::stream`].
    pub fn load(
        &self,
        frame: &Frame,
        mut tables: HashMap<Key, CutTable>,
        cache: &mut Cache,
        stats: &mut VoxletStats,
    ) {
        let cost = |key| frame.cost(key);
        let mut ranges =
            storage::arrange(cache, &self.admitted, cost, stats, frame.dev, frame.queue);
        for &key in &self.admitted {
            let loads = &mut cache.loads;
            let resident = cache.buffers.entry(key).or_insert_with(|| {
                let range = ranges.remove(&key);
                let asset = &frame.scene.assets[&key.0];
                let streamed = asset.stream().is_some() && key.1 + 1 < asset.mips();
                Resident {
                    codec: Codec::of(&frame.scene.settings, asset),
                    buffer: if streamed {
                        range.unwrap_or_else(|| {
                            let n = frame.cost(key);
                            stats.new_field_bytes += n;
                            storage::allocate(frame.dev, n as u64).into()
                        })
                    } else {
                        upload(frame, key, range, stats)
                    },
                    decisions: None,
                    used: frame.scene.frame,
                    load: streamed.then(|| loads.begin(asset, key.1)),
                    cuts: None,
                    asset: asset.clone(),
                }
            });
            resident.used = frame.scene.frame;
            resident.decisions = tables.remove(&key);
        }
    }

    /// Copy ready pieces into the GPU space assigned by [`Self::load`], then
    /// start more reads. Levels completed here can be drawn this frame.
    pub fn stream(&mut self, frame: &Frame, cache: &mut Cache, stats: &mut VoxletStats) {
        cache.loads.collect(frame.dev, frame.streaming);
        self.budget.reserved -= cache.loads.publish(
            &mut cache.buffers,
            stats,
            frame.scene.frame,
            frame.scene.settings.upload_bytes_per_frame,
            (frame.dev, frame.queue),
        );
        // If no loads were pending at admission, there's no work to dispatch.
        if self.loading > 0 {
            cache.loads.dispatch(
                &mut cache.buffers,
                &self.admitted,
                frame.streaming,
                frame.dev,
            );
        }
    }

    /// Total field and table bytes on the GPU, excluding alignment gaps.
    pub fn bytes(&self) -> usize {
        self.budget.reserved
    }
}

/// Copy a decoded level or a streamed asset's fallback to the GPU. Allocate a
/// buffer if no range was set aside.
fn upload(frame: &Frame, key: Key, range: Option<Field>, stats: &mut VoxletStats) -> Field {
    let asset = &frame.scene.assets[&key.0];
    let words;
    let data: &[u8] = match &*asset.0 {
        Backing::Stream(s) => &s.fallback,
        Backing::Memory { data, profile } => {
            let codec = Codec::of(&frame.scene.settings, asset);
            let level = &data.levels()[key.1];
            words = if codec.decoder() != 0 {
                codec.plan(data, profile, key.1).encode(level)
            } else {
                std::borrow::Cow::Borrowed(level.words())
            };
            if let std::borrow::Cow::Owned(ref temp) = words {
                stats.encode_scratch_bytes = stats.encode_scratch_bytes.max(temp.capacity() * 4);
            }
            bytemuck::cast_slice(&words)
        }
    };
    if let Some(field) = range {
        frame.queue.write_buffer(&field.buffer, field.offset, data);
        field
    } else {
        stats.new_field_bytes += data.len();
        buffer(frame.dev, data).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn padding_counts_for_fields_but_not_for_tables() {
        let mut budget = Budget {
            limit: 600,
            quota: 1000,
            align: 256,
            reserved: 0,
            padded: 0,
        };
        budget.add_field(300);
        assert_eq!((budget.reserved, budget.padded), (300, 512));
        // Only 488 bytes remain. A 257-byte field rounds up to 512 bytes.
        assert!(budget.fits_field(256) && !budget.fits_field(257));
        assert!(budget.fits_table(488) && !budget.fits_table(489));
        budget.add_table(100);
        assert_eq!((budget.reserved, budget.padded), (400, 612));
        // Even with space to spare, the shader can bind only 600 bytes.
        budget.quota = 10_000;
        assert!(budget.fits_table(600) && !budget.fits_table(601));
    }
}

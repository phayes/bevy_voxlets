//! Decide which fields fit on the GPU, then load and evict them to match.
use super::*;

/// Unused fields stay on the GPU for this many frames if there is room.
const COLD_FRAMES: u32 = 120;

/// GPU bytes promised to fields and cut tables in this frame.
struct Budget {
    /// Largest range a shader can bind.
    limit: usize,
    /// Most padded bytes that optional data may fill.
    quota: usize,
    align: usize,
    reserved: usize,
    /// Reserved bytes including the alignment of each field.
    padded: usize,
}

impl Budget {
    /// Start with the pinned levels, which are never refused for lack of space.
    fn new(frame: &Frame, cache: &Cache, pins: &HashSet<Key>, stats: &mut VoxletStats) -> Self {
        // Account for binding alignment independently of actual transfer bytes.
        // A small streaming reserve limits repacking when a nearly full scene
        // cycles through many differently sized levels.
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

        // Reserve the active coarse grids before any refinement. This also
        // handles a budget reduction while all requests are already resident.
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
    // Tables have buffers of their own, so they need no padding.
    fn fits_table(&self, n: usize) -> bool {
        n <= self.limit && self.padded + n <= self.quota
    }
    fn add_table(&mut self, n: usize) {
        self.reserved += n;
        self.padded += n;
    }
}

/// Drop fields whose asset was removed, replaced by a hot reload or needs another
/// record format.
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

/// The fields admitted for this frame. Call the methods in the order they appear.
pub(super) struct Residency {
    budget: Budget,
    admitted: Vec<Key>,
    used: HashSet<Key>,
    /// Streamed levels that were waiting for data at the end of [`Self::admit`]. Later
    /// steps can finish or cancel some of them without updating this count.
    loading: usize,
}

impl Residency {
    /// Choose the fields to keep or load. Coarse fallbacks are mandatory. Finer
    /// fields are admitted in the order of [`Demand::refinements`] while they fit the
    /// budget.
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
            // Reserve GPU space now and count streamed bytes against the upload budget
            // when the copy runs.
            let asset = &frame.scene.assets[&key.0];
            let streamed = !coarse && asset.stream().is_some();
            // Release a partial field if the new limits prevent it from finishing.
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
            // The budget already includes the coarse levels.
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

    /// Build or reuse the tables that let regions of a level switch to its parent.
    /// Pinned and requested fields have priority over tables, and tables over
    /// fields that nothing requested.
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
            // A table is useful only while both of its levels are on the GPU.
            if !demand.cut_fields.contains(&key) || !self.used.contains(&(key.0, key.1 + 1)) {
                continue;
            }
            let resident = cache.buffers.get(&key);
            let backing = &*frame.scene.assets[&key.0].0;
            // The last chunk of a streamed level arrives with its regional errors.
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

    /// Release fields that were not admitted, oldest last. Recently used ones stay
    /// while there is room.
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
            // Dropping an unneeded partial field also cancels its worker.
            let partial = resident.load.is_some();
            if partial || age >= COLD_FRAMES || !self.budget.fits_field(n) {
                cache.loads.stats.cancelled_levels += u64::from(partial);
                cache.buffers.remove(&key);
            } else {
                self.budget.add_field(n);
            }
        }
    }

    /// Give every admitted field its GPU range and its cut table. Uploads decoded
    /// fields and fallbacks. A finer streamed level only gets its space here.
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

    /// Copy finished streamed data to the GPU and start more reads. Needs the final
    /// GPU ranges from [`Self::load`]. Completed levels can be drawn in this frame.
    pub fn stream(&mut self, frame: &Frame, cache: &mut Cache, stats: &mut VoxletStats) {
        cache.loads.collect(frame.dev, frame.streaming);
        self.budget.reserved -= cache.loads.publish(
            &mut cache.buffers,
            stats,
            frame.scene.frame,
            frame.scene.settings.upload_bytes_per_frame,
            (frame.dev, frame.queue),
        );
        // Skip the search when the scene has no streamed assets.
        if self.loading > 0 {
            cache.loads.dispatch(
                &mut cache.buffers,
                &self.admitted,
                frame.streaming,
                frame.dev,
            );
        }
    }

    /// Bytes held by fields and cut tables, without padding.
    pub fn bytes(&self) -> usize {
        self.budget.reserved
    }
}

/// Upload a decoded level or a streamed fallback into `range`, or into a new buffer.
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
        // 257 bytes would fit unpadded, but take up two aligned blocks.
        assert!(budget.fits_field(256) && !budget.fits_field(257));
        assert!(budget.fits_table(488) && !budget.fits_table(489));
        budget.add_table(100);
        assert_eq!((budget.reserved, budget.padded), (400, 612));
        // A table must fit one binding even when the quota has room.
        budget.quota = 10_000;
        assert!(budget.fits_table(600) && !budget.fits_table(601));
    }
}

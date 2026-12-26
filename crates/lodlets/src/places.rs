//! Gives each object a fixed place for the voxel sizes that cameras remember.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::atomic::{AtomicU64, Ordering},
};

/// Room for one number per part of an object, at the same offset for every view.
#[derive(Debug, PartialEq)]
pub struct Place {
    /// Offset of the first part.
    pub first: u32,
    parts: u32,
    /// The value of [`Stamp::now`] when the object got this place. What cameras remember from
    /// before then belongs to another object.
    pub since: u64,
}

impl Place {
    pub fn parts(&self) -> u32 {
        self.parts
    }
}

/// Hands out places that never overlap. A place that is given back goes to a later object with
/// the same number of parts.
pub struct Places {
    /// Offsets by the number of parts, and the number of parts by offset. Nothing is free at the
    /// very end, because the end moves back instead.
    free: BTreeMap<u32, BTreeSet<u32>>,
    sizes: BTreeMap<u32, u32>,
    stamp: Stamp,
}

/// The state of [`Places`] in one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stamp {
    /// Tells [`Places`] apart. No two have the same number.
    pub id: u64,
    pub now: u64,
    /// All places are below this offset.
    pub end: u32,
}

impl Default for Places {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            free: BTreeMap::new(),
            sizes: BTreeMap::new(),
            stamp: Stamp {
                id: NEXT.fetch_add(1, Ordering::Relaxed),
                now: 0,
                end: 0,
            },
        }
    }
}

impl Places {
    /// Call this before the changes for each camera, so that it can tell which places are new.
    pub fn advance(&mut self) {
        self.stamp.now += 1;
    }

    pub fn take(&mut self, parts: u32) -> Place {
        // Use low offsets first, so that the end can move back.
        let free = self.free.get_mut(&parts).and_then(BTreeSet::pop_first);
        let first = if let Some(first) = free {
            self.sizes.remove(&first);
            first
        } else {
            let first = self.stamp.end;
            self.stamp.end += parts;
            first
        };
        Place {
            first,
            parts,
            since: self.stamp.now,
        }
    }

    pub fn give(&mut self, place: Place) {
        // Models without parts take up nothing, so their offset can belong to another place.
        if place.parts == 0 {
            return;
        }
        self.sizes.insert(place.first, place.parts);
        self.free
            .entry(place.parts)
            .or_default()
            .insert(place.first);
        while let Some((&first, &parts)) = self.sizes.last_key_value()
            && first + parts == self.stamp.end
        {
            self.sizes.pop_last();
            if let Some(same) = self.free.get_mut(&parts) {
                same.remove(&first);
            }
            self.stamp.end = first;
        }
    }

    pub fn stamp(&self) -> Stamp {
        self.stamp
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_are_reused_but_never_shared() {
        let mut places = Places::default();
        places.advance();
        let (a, b) = (places.take(3), places.take(2));
        assert_eq!((a.first, b.first, places.stamp().end), (0, 3, 5));
        places.give(a);
        places.advance();
        // One with another number of parts doesn't fit there.
        let (c, d, e) = (places.take(2), places.take(3), places.take(3));
        assert_eq!((c.first, d.first, e.first), (5, 0, 7));
        assert_eq!((b.since, d.since), (1, 2));
        assert_eq!(places.stamp().end, 10);

        // The end moves back past everything that is free there, but not past `b`.
        places.give(c);
        assert_eq!(places.stamp().end, 10);
        places.give(e);
        assert_eq!(places.stamp().end, 5);
        places.give(d);
        assert_eq!((places.take(3).first, places.take(2).first), (0, 5));
    }

    #[test]
    fn many_changes_leave_no_overlaps_and_no_waste() {
        let mut places = Places::default();
        let mut own: Vec<Place> = vec![];
        let mut random = 1u32;
        for step in 0..5000 {
            places.advance();
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            let number = (random >> 16) as usize;
            if own.is_empty() || (number % 5 < 3 && step < 4000) {
                own.push(places.take(number as u32 / 5 % 4));
            } else {
                let place = own.swap_remove(number / 5 % own.len());
                places.give(place);
            }
            let mut ranges: Vec<_> = own.iter().filter(|own| own.parts > 0).collect();
            ranges.sort_by_key(|own| own.first);
            let apart = |pair: &[&Place]| pair[0].first + pair[0].parts <= pair[1].first;
            assert!(ranges.windows(2).all(apart));
            let end = ranges.last().map_or(0, |own| own.first + own.parts);
            assert_eq!(places.stamp().end, end);
        }
        own.into_iter().for_each(|place| places.give(place));
        assert_eq!((places.stamp().end, places.sizes.len()), (0, 0));
    }
}

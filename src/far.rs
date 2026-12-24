//! Ownership of camera samples during handoff to a finished far mesh.
use bevy::prelude::{Entity, Resource};
use std::collections::HashMap;

/// Insert this resource into the render world for a single-camera far pass.
/// Clear it once during extraction, then add each ready mesh and its source
/// entities together. Unlisted entities and light views use ordinary Voxlets.
#[derive(Resource, Default)]
pub struct ProxyHandoff {
    pub(crate) tags: HashMap<Entity, u32>,
}

impl ProxyHandoff {
    pub fn clear(&mut self) {
        self.tags.clear();
    }

    /// Record one caller-owned group and return its shared fade tag.
    /// Each entity belongs to at most one group. A mesh share of zero leaves
    /// all samples with the individual fields. At u16::MAX the camera can
    /// skip their traversal. In between, use the complement of
    /// `fade::volume_pixel(pixel, tag, phase)` in the mesh fragment shader.
    /// Use the same sampling phase as the voxel camera and a stable group seed.
    #[must_use = "the far mesh needs the same tag to take complementary samples"]
    pub fn insert_group(&mut self, members: &[Entity], seed: u32, mesh_share: u16) -> u32 {
        let tag = Self::tag(seed, mesh_share);
        if mesh_share != 0 {
            self.tags
                .extend(members.iter().map(|&entity| (entity, tag)));
        }
        tag
    }

    /// Encodes the group's sampling pattern and the fraction left to individual models.
    pub(crate) fn tag(seed: u32, mesh_share: u16) -> u32 {
        let salt = seed.wrapping_mul(31337).wrapping_add(1) & 32767;
        (u32::from(u16::MAX - mesh_share) << 16) | (salt << 1)
    }

    /// Preserve independent first-hit samples while making render::owns
    /// recover exactly the same tile salt as the raster pass.
    pub(crate) fn seed(seed: u32, tag: u32) -> u32 {
        let hi = seed.wrapping_mul(0x9e3779b9) >> 16;
        (hi << 16) | (hi ^ ((tag >> 1) & 32767))
    }
}

#[test]
fn proxy_salt_survives_shader_seed_fold() {
    for seed in [0, 1, 7919, u32::MAX] {
        for salt in 0..32768 {
            let tag = 0xabcd0000 | (salt << 1);
            let s = ProxyHandoff::seed(seed, tag);
            assert_eq!(((s ^ (s >> 16)) << 1) & 65534, tag & 65534);
        }
    }
}

#[test]
fn handoff_respects_membership_and_endpoints() {
    let mut world = bevy::prelude::World::new();
    let group = [world.spawn_empty().id(), world.spawn_empty().id()];
    let other = world.spawn_empty().id();
    let mut h = ProxyHandoff::default();
    assert_eq!(h.insert_group(&group, 7, 0) >> 16, 65535);
    assert!(h.tags.is_empty());
    let t = h.insert_group(&group, 7, 32768);
    assert_eq!(t >> 16, 32767);
    assert_eq!(h.tags[&group[0]], t);
    assert_eq!(h.tags[&group[1]], t);
    assert!(!h.tags.contains_key(&other));
    h.clear();
    assert!(h.tags.is_empty());
    let final_tag = h.insert_group(&group, 7, u16::MAX);
    assert_eq!(final_tag >> 16, 0);
    assert_eq!(final_tag, t & 65535);
}

//! Group rest poses once and upload one coarse field per source asset.
//! Geometry, fitting, indirect publication and drawing stay on Bevy's device.
use crate::{Group, Source, ridge::PlacedTree};
use anyhow::{Result, ensure};
use bevy::{
    prelude::*,
    render::{
        RenderApp,
        renderer::{RenderDevice, RenderQueue},
    },
};
use bevy_voxlets::{GatheredFields, Voxlet, VoxletAsset, VoxletFields};
use std::collections::{HashMap, hash_map::Entry};
use voxlets_core::encoding::Profile;
use voxlets_proxies::{
    Mesh, Quality, Renderer, Resident, Target, Tile, View,
    bounds::{self, Shape},
    paint::{Fit, Painter, Painting, Reservation, Settings},
};
use wgpu::{self as w, util::DeviceExt};

pub const PITCH: f32 = 2. / 3.;
const QUAL: Quality = Quality {
    chart_side: 1,
    bin_capacity: 32,
    quad_budget: 65535,
    threshold: 0.012,
    pixels_per_unit: 0.6,
    max_patch_error: 0.04,
};

#[derive(Clone, Copy)]
pub struct Recipe {
    pub pitch: f32,
    pub side: u32,
    pub spacing: f32,
    pub diagonal_spacing: Option<f32>,
    pub views: u32,
    pub batch: usize,
    pub reuse: bool,
    pub reserve: Reservation,
    pub pixels_per_unit: f32,
    /// All placements of a field share its bounds. `None` checks the full grid.
    pub bounds: Option<Shape>,
    /// Count queued rays. Disable this extra GPU work when measuring bake time.
    pub count_jobs: bool,
}
impl Recipe {
    pub fn new(pitch: f32, side: u32) -> Result<Self> {
        ensure!(
            (0.65..=10.).contains(&pitch) && (1..=8).contains(&side),
            "use 0.65 to 10 metres for pitch and 1 to 8 texels per side"
        );
        Ok(Self {
            pitch,
            side,
            spacing: 0.5,
            diagonal_spacing: None,
            views: 7,
            batch: 1,
            reuse: false,
            reserve: Reservation::Atomic,
            pixels_per_unit: 0.6,
            bounds: None,
            count_jobs: false,
        })
    }
    fn quality(self) -> Quality {
        // Reserve progressively fewer quads for coarse nets. Cap the
        // 80-byte evidence array at 80 MiB even on dense charts.
        let estimate =
            (2. * 65535. * (0.4 / (self.pitch * self.pixels_per_unit)).powi(2)).ceil() as u32;
        Quality {
            chart_side: self.side,
            pixels_per_unit: self.pixels_per_unit,
            quad_budget: estimate
                .clamp(1024, 65535)
                .min((1 << 20) / (self.side * self.side)),
            ..QUAL
        }
    }
}

/// Returns the default limits on the area a bake checks.
/// Queued bakes use these limits to skip empty space around occupied cells.
/// Other sources check the full grid.
pub fn default_bounds(source: Source) -> Option<Shape> {
    (source == Source::Queue).then_some(Shape { slabs: 2, boxes: 0 })
}

// Only the projection budget varies. The net and all fitted chart
// locations remain identical within the study.
pub fn budgets() -> Vec<(&'static str, Source, Recipe)> {
    let reference = Recipe::new(2., 2).unwrap();
    let queued = Recipe {
        batch: 7,
        reuse: true,
        bounds: default_bounds(Source::Queue),
        ..reference
    };
    vec![
        ("original", Source::Trace, reference),
        ("queued", Source::Queue, queued),
        (
            "three",
            Source::Queue,
            Recipe {
                views: 3,
                batch: 3,
                ..queued
            },
        ),
        (
            "four",
            Source::Queue,
            Recipe {
                views: 4,
                batch: 4,
                ..queued
            },
        ),
        (
            "five",
            Source::Queue,
            Recipe {
                views: 5,
                batch: 5,
                ..queued
            },
        ),
        (
            "mixed",
            Source::Queue,
            Recipe {
                diagonal_spacing: Some(0.75),
                ..queued
            },
        ),
        (
            "wide",
            Source::Queue,
            Recipe {
                spacing: 0.75,
                ..queued
            },
        ),
        (
            "sparse",
            Source::Queue,
            Recipe {
                spacing: 1.,
                ..queued
            },
        ),
    ]
}

/// Keep the comparison with plain atomics on the same mesh, charts, and
/// number of directions. Pin the group size at 64 for both Nibe builds.
pub fn timing_cases(subgroups: bool) -> Vec<(&'static str, Source, Recipe)> {
    let mut cases = budgets();
    let full = cases[1].2;
    cases.extend([
        ("single", Source::Queue, Recipe { batch: 1, ..full }),
        ("batch4", Source::Queue, Recipe { batch: 4, ..full }),
        (
            "workgroup",
            Source::Queue,
            Recipe {
                reserve: Reservation::Workgroup,
                ..full
            },
        ),
        (
            "reduce",
            Source::Queue,
            Recipe {
                reserve: Reservation::Reduce,
                ..full
            },
        ),
    ]);
    if subgroups {
        cases.extend([
            (
                "subgroups",
                Source::Queue,
                Recipe {
                    reserve: Reservation::Subgroups,
                    ..full
                },
            ),
            (
                "reduce-sg",
                Source::Queue,
                Recipe {
                    reserve: Reservation::ReduceSubgroups,
                    ..full
                },
            ),
        ]);
    }
    cases
}

/// Returns queued bake settings for comparing ways to skip empty space.
/// `grid` and `repeat` both check the full grid to show how much results
/// vary between identical runs. `slabs2` uses the [default bounds](default_bounds).
pub fn bounds_cases() -> Vec<(&'static str, Recipe)> {
    let queued = budgets()[1].2;
    let shape = |slabs, boxes| Some(Shape { slabs, boxes });
    [
        ("grid", None),
        ("repeat", None),
        ("box", shape(0, 0)),
        ("slabs2", shape(2, 0)),
        ("slabs6", shape(6, 0)),
        ("slabs10", shape(10, 0)),
        ("boxes4", shape(0, 4)),
        ("boxes8", shape(0, 8)),
        ("boxes16", shape(0, 16)),
        ("slabs6-boxes8", shape(6, 8)),
    ]
    .map(|(name, bounds)| (name, Recipe { bounds, ..queued }))
    .into()
}

pub enum TargetView {
    Deferred,
    Diagnostic { scene_scale: f32 },
}

pub struct Baker {
    pub recipe: Recipe,
    pub renderer: Renderer,
    painter: Painter,
    source: Source,
    instances: w::Buffer,
    blocks: w::Buffer,
    levels: w::Buffer,
}

/// Independent GPU copies of the coarsest tree fields. They remain usable after the
/// renderer moves or releases the originals.
pub struct Shared {
    assets: Vec<AssetId<VoxletAsset>>,
    fields: GatheredFields,
}
impl Shared {
    /// Return true when the copied fields require packed decoding.
    pub fn packed(&self) -> bool {
        self.fields.packed
    }
    /// Return the field count and the total GPU buffer size in bytes.
    pub fn size(&self) -> (usize, u64) {
        (self.assets.len(), self.fields.buffer.size())
    }
    /// Advance a headless app until all placed trees have a fallback on the GPU, then
    /// copy those fields together. Requires direct access to the render world.
    /// Returns an error if gathering fails for 60 updates.
    pub fn gather(app: &mut App) -> Result<Self> {
        let w = app.world_mut();
        let mut assets: Vec<_> = w
            .query_filtered::<&Voxlet, With<PlacedTree>>()
            .iter(w)
            .map(|v| v.asset.id())
            .collect();
        assets.sort_unstable();
        assets.dedup();
        app.sub_app_mut(RenderApp)
            .insert_resource(VoxletFields::default());
        for _ in 0..60 {
            app.update();
            let w = app.sub_app(RenderApp).world();
            let d = w.resource::<RenderDevice>().wgpu_device();
            let mut e = d.create_command_encoder(&default());
            let fields = w.resource::<VoxletFields>().gather(d, &mut e, &assets);
            if let Some(fields) = fields {
                w.resource::<RenderQueue>().submit([e.finish()]);
                app.sub_app_mut(RenderApp)
                    .world_mut()
                    .remove_resource::<VoxletFields>();
                return Ok(Self { assets, fields });
            }
        }
        anyhow::bail!("tree fallbacks never became resident together")
    }
}

// Assign whole placements by their roots. The actual bake bounds expand to
// include protruding crowns, never duplicate a tree in neighbouring tiles.
fn cell(p: Vec3) -> (i32, i32) {
    (
        ((-p.z + 8.) / 32.).floor() as i32,
        ((p.x + 160.) / 32.).floor() as i32,
    )
}

fn bounds(model: Mat4, lo: Vec3, hi: Vec3) -> (Vec3, Vec3) {
    let m = Mat3::from_mat4(model);
    let centre = model.transform_point3((lo + hi) * 0.5);
    let r = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs()) * ((hi - lo) * 0.5);
    (centre - r, centre + r)
}

impl Baker {
    pub fn new(
        d: &w::Device,
        w: &mut World,
        source: Source,
        recipe: Recipe,
        target: TargetView,
    ) -> Result<(Self, Vec<Group>)> {
        Self::with_fields(d, w, source, recipe, target, None)
    }

    /// Build from the gathered GPU fields in `shared`, or upload fully decoded tree
    /// fields when given `None`. Streamed trees require a gathered field for each
    /// asset. Missing placements, missing fields and empty fallbacks return errors.
    pub fn with_fields(
        d: &w::Device,
        w: &mut World,
        source: Source,
        recipe: Recipe,
        target: TargetView,
        shared: Option<Shared>,
    ) -> Result<(Self, Vec<Group>)> {
        let packed = shared.as_ref().is_some_and(|s| s.fields.packed);
        let (study, scale) = match target {
            TargetView::Deferred => (false, 1.),
            TargetView::Diagnostic { scene_scale } => (true, scene_scale),
        };
        let pitch = recipe.pitch;
        let mut query = w.query::<(Entity, &PlacedTree, &Voxlet)>();
        let mut poses: Vec<_> = query.iter(w).collect();
        poses.sort_unstable_by_key(|(_, p, _)| (cell(p.placement.translation), p.index));
        let n = poses.len();
        ensure!(n > 0, "missing tree placements");
        let assets = w.resource::<Assets<VoxletAsset>>();
        let mut offsets = HashMap::new();
        let mut blocks = Vec::new();
        let mut levels = vec![[0u32; 2]; n];
        let mut rows = vec![[0u32; 64]; n];
        let mut groups = vec![];
        // The reference painter projects along tile Z. Map it onto world Y.
        let axes = Mat3::from_cols(Vec3::X, -Vec3::Z, Vec3::Y);
        let mut first = 0;
        for chunk in poses.chunk_by(|(_, a, _), (_, b, _)| {
            cell(a.placement.translation) == cell(b.placement.translation)
        }) {
            let mut lo = Vec3::splat(f32::INFINITY);
            let mut hi = -lo;
            let mut members = vec![];
            for (j, &(entity, p, v)) in chunk.iter().enumerate() {
                let asset = assets
                    .get(&v.asset)
                    .ok_or_else(|| anyhow::anyhow!("missing tree asset"))?;
                let i = asset.mips() - 1;
                let grid = asset.grid(i);
                let id = v.asset.id();
                if let Entry::Vacant(entry) = offsets.entry(id) {
                    let (start, fit, bbox) = if let Some(s) = &shared {
                        let j = s
                            .assets
                            .iter()
                            .position(|&a| a == id)
                            .ok_or_else(|| anyhow::anyhow!("tree field was not gathered"))?;
                        let f = &s.fields.fields[j];
                        (s.fields.offsets[j], f.fit, f.bounds)
                    } else {
                        let data = asset
                            .decoded()
                            .ok_or_else(|| anyhow::anyhow!("streamed trees need shared fields"))?;
                        let field = &data.levels()[i];
                        let start = blocks.len() as u32;
                        blocks.extend_from_slice(field.words());
                        (start, field.fit(), Profile::new(data).occupied_bounds(i))
                    };
                    let record = recipe.bounds.and_then(|shape| {
                        bounds::record_cells(grid, &asset.coarsest_cells(), shape)
                    });

                    // A nonzero link points to the bounds record immediately after
                    // this entry.
                    let index = levels.len();
                    let link = record.as_ref().map_or(0, |_| index + 1);
                    levels.push([start, bounds::with_record(0, link)]);
                    levels.extend(record.into_iter().flatten());
                    entry.insert((index, fit, bbox));
                }
                let (index, fit, bbox) = offsets[&id];
                let (a, b) = bbox.ok_or_else(|| anyhow::anyhow!("empty coarsest field"))?;
                let model = Mat4::from_scale(Vec3::splat(scale)) * p.placement.to_matrix();
                let (a, b) = bounds(Mat4::from_mat3(axes.transpose()) * model, a, b);
                lo = lo.min(a);
                hi = hi.max(b);
                let row = &mut rows[first + j];
                row[..16].copy_from_slice(&model.to_cols_array().map(f32::to_bits));
                row[16..32].copy_from_slice(&model.inverse().to_cols_array().map(f32::to_bits));
                row[52..55].copy_from_slice(&grid.lower.to_array().map(f32::to_bits));
                row[55] = grid.edge.to_bits();
                row[56..59].copy_from_slice(&grid.dims.to_array());
                row[59] = fit as u32;
                row[60] = v.seed.unwrap_or(41 + 31337 * p.index as u32);
                row[62] = levels[index][0];
                levels[first + j] = [index as u32, 1];
                members.push(entity);
            }
            let centre = axes * ((lo + hi) * 0.5);
            // Keep the same lattice phase across the whole ridge. Include
            // an empty support cell around both ends of each interval.
            let start = (lo / pitch).floor() - 1.;
            let end = (hi / pitch).ceil() + 1.;
            let cells = ((end - start).as_uvec3() + 3) / 4 * 4;
            let tile = Tile {
                world_from_tile: Mat4::from_mat3_translation(axes, axes * (start * pitch)),
                extent: cells.as_vec3() * pitch,
                cells,
                first: first as u32,
                count: chunk.len() as u32,
                seed: groups.len() as u32,
                fade: 0xffff0000,
            };
            groups.push(Group {
                tile,
                members,
                centre,
                mesh: None,
                rejected: false,
                share: 0,
                published: 0,
            });
            first += chunk.len();
        }
        println!(
            "Projection inputs · {} trees in {} groups, {} coarsest fields",
            n,
            groups.len(),
            offsets.len()
        );
        let upload = |label, contents| {
            d.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: w::BufferUsages::STORAGE,
            })
        };
        let renderer = Renderer::new(
            d,
            Target {
                color: w::TextureFormat::Rgba8Unorm,
                depth: w::TextureFormat::Depth32Float,
                reverse_z: !study,
                samples: if study { 4 } else { 1 },
            },
            packed,
            View {
                clip_from_world: Mat4::IDENTITY,
                viewport: Vec4::new(0., 0., 1600., 900.),
                toward_sun: Vec3::Y,
                ambient: 0.38,
                phase: 0,
                pixel_shift: 0,
            },
        )?;
        Ok((
            Self {
                recipe,
                renderer,
                painter: if recipe.reuse {
                    Painter::with_reservation(d, packed, recipe.reserve).serial()
                } else {
                    Painter::with_reservation(d, packed, recipe.reserve)
                },
                source,
                instances: upload("Tree rest poses", bytemuck::cast_slice(&rows)),
                blocks: match shared {
                    Some(s) => s.fields.buffer,
                    None => upload("Coarsest tree fields", bytemuck::cast_slice(&blocks)),
                },
                levels: upload("Single-level lists", bytemuck::cast_slice(&levels)),
            },
            groups,
        ))
    }

    pub fn trim(&self) {
        self.painter.trim();
    }
    pub fn reference(&self, d: &w::Device) -> voxlets_proxies::capture::Reference {
        voxlets_proxies::capture::Reference::new(
            d,
            &self.instances,
            &self.blocks,
            (self.instances.size() / 256) as u32,
            true,
        )
    }
    pub fn start(&self, d: &w::Device, e: &mut w::CommandEncoder, tile: Tile) -> Result<Painting> {
        let resident = Resident {
            instances: &self.instances,
            blocks: &self.blocks,
            levels: &self.levels,
        };
        self.painter.unpainted(
            d,
            &self.renderer,
            e,
            tile,
            self.recipe.quality(),
            resident,
            self.source,
            Settings {
                batch: self.recipe.batch,
                spacing: self.recipe.spacing,
                diagonal_spacing: self.recipe.diagonal_spacing,
                count_jobs: self.recipe.count_jobs,
                ..Settings::default()
            },
        )
    }
    pub fn encode(&self, d: &w::Device, e: &mut w::CommandEncoder, tile: Tile) -> Result<Mesh> {
        let mut job = self.start(d, e, tile)?;
        let mut painted = 0;
        while painted < self.recipe.views {
            painted = job.advance_batch(e, (self.recipe.views - painted) as usize)?;
        }
        job.snapshot(
            e,
            match self.recipe.views {
                3 => Fit::Axes,
                7 => Fit::Quadratic,
                _ => Fit::Partial,
            },
            false,
        )
    }
}

// Capture-only check. Reject missing, empty or truncated draws.
pub fn check(d: &w::Device, q: &w::Queue, mesh: &Mesh) -> Result<u32> {
    let mut e = d.create_command_encoder(&default());
    let read = d.create_buffer(&w::BufferDescriptor {
        label: Some("Validate publication"),
        size: 64,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    e.copy_buffer_to_buffer(mesh.commands(), 0, &read, 0, 64);
    let submission = q.submit([e.finish()]);
    ensure!(submission.is_some(), "the GPU rejected the bake commands");
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(w::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    d.poll(w::PollType::Wait {
        submission_index: submission,
        timeout: None,
    })?;
    rx.recv()??;
    let bytes = read.slice(..).get_mapped_range()?;
    let v: &[u32] = bytemuck::cast_slice(&bytes);
    ensure!(
        v[1] == 1 && v[5] > 0 && v[5] <= QUAL.quad_budget && v[0] == 6 * v[5] && v[6] == 0,
        "expected a published, unmerged net, got {v:?}"
    );
    Ok(v[5])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn whole_ridge_uses_seventy_nonempty_groups() {
        let mut counts = HashMap::new();
        for p in crate::wooded::layout() {
            *counts
                .entry(cell(p.transform().translation))
                .or_insert(0usize) += 1;
        }
        assert_eq!(counts.len(), 70);
        assert_eq!(counts.values().sum::<usize>(), 4219);
        assert!(
            counts
                .keys()
                .all(|(row, col)| (0..7).contains(row) && (0..10).contains(col))
        );
        // The original stand adds extra roots in several bins. Exercise
        // the second instance workgroup instead of assuming an 8x8 cap.
        assert!(counts.values().any(|&n| n > 64));
    }
    #[test]
    fn expanded_box_includes_rotated_corners() {
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(0.6, 1.2, 1.4),
            Quat::from_rotation_y(0.76),
            Vec3::new(-19., 4., 12.),
        );
        let (a, b) = bounds(m, -Vec3::ONE, Vec3::splat(2.));
        for k in 0..8 {
            let c = |i| if k & (1 << i) == 0 { -1. } else { 2. };
            let corner = m.transform_point3(Vec3::new(c(0), c(1), c(2)));
            assert!(corner.cmpge(a - 1e-5).all() && corner.cmple(b + 1e-5).all());
        }
    }
}

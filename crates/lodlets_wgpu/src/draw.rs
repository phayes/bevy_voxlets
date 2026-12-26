//! Draws models as meshlets, voxels and far meshes with any wgpu renderer.
//!
//! Load models with a [`Loader`]. Each frame, call [`Renderer::collect`] and then
//! [`Loader::update`], which loads voxels, and update [`Renderer::groups`] once. For every
//! camera, call [`Renderer::prepare`] and then [`Renderer::record`].
use crate::buffer as gpu;
use crate::meshlets::{draw, hidden, meshes, plan};
use crate::voxels::{draw as voxels, streamer};
use lodlets::{ids, view};

mod atlas;
use lodlets::{bounds, handoff, scene, tiles, walk};
mod covers;
mod frame;
mod groups;
mod load;
mod model;
mod report;
mod shadow;
mod shift;
#[cfg(test)]
#[path = "../tests/single/mod.rs"]
mod single;
mod table;

pub use crate::buffer::{Bindings, Canvas, Formats, Resources, Targets};
pub use crate::meshlets::draw::{
    Kind, Material, Pass, PipelineMaterial, PlacementTable, Program, Shader, ShadowProgram, begin,
};
pub use crate::voxels::{
    draw::Program as VoxelProgram,
    streamer::{Job, Settings as Streaming, Spawn, Stats as StreamStats, Wants},
};
pub use frame::{Counts, Frame, FrameSettings, Look, Object, Renderer, Stage};
pub use groups::{FarGroup, FarTotals, Groups, Member, Update};
pub use load::{Loader, Loading, Source};
pub use lodlets::{
    ids::{GroupId, ObjectId, ViewId},
    rules::{HandoffMode, seed},
    view::{Camera, FrameView, Pattern, PreviousUniform, ViewUniform},
};
pub use model::{DrawModel, Pipelines, Programs, sampler};
pub use report::Totals;
pub use scene::{Entry, Scene};
pub use shadow::Layer;
pub use shift::Shift;

pub use crate::meshlets::{draw::Pipelines as MeshletPipelines, meshes::DrawMesh};

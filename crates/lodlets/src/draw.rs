//! Draws models as meshlets, voxels and far meshes with any wgpu renderer.
//!
//! Load models with a [`Loader`]. Each frame, call [`Renderer::collect`] and then
//! [`Loader::update`], which loads voxels, and update [`Renderer::groups`] once. For every
//! camera, call [`Renderer::prepare`] and then [`Renderer::record`].
use lodlets_core::{gpu, ids, view};
use meshlets::{draw, hidden, meshes, plan};
use voxlets::{draw as voxels, streamer};

mod atlas;
mod bounds;
mod covers;
mod frame;
mod groups;
mod handoff;
mod load;
mod model;
mod report;
mod scene;
mod shadow;
mod shift;
mod table;
mod tiles;
mod walk;

pub use frame::{Counts, Frame, FrameSettings, Look, Object, Renderer};
pub use groups::{FarGroup, FarTotals, Groups, Member, Update};
pub use load::{Loader, Loading, Source};
pub use lodlets_core::{
    gpu::{Bindings, Canvas, Formats, Resources, Targets},
    ids::{GroupId, ObjectId, ViewId},
    rules::{HandoffMode, seed},
    view::{Camera, FrameView, Pattern, PreviousUniform, ViewUniform},
};
pub use meshlets::draw::{
    Kind, Material, Pass, PipelineMaterial, Program, Shader, ShadowProgram, begin,
};
pub use model::{DrawModel, Pipelines, Programs, sampler};
pub use report::Totals;
pub use scene::{Entry, Scene};
pub use shadow::Layer;
pub use shift::Shift;
pub use voxlets::{
    draw::Program as VoxelProgram,
    streamer::{Job, Settings as Streaming, Spawn, Stats as StreamStats, StreamedVoxels, Wants},
};

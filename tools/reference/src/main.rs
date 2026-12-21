//! Standalone reference tool. No Bevy renderer, window or GPU required.
mod analytic;
mod branch;
mod bvh;
mod capture;
mod film;
mod ray;
mod scene;
#[cfg(test)]
mod tests;
mod tree;
mod voxel;

use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(about, version)]
struct Cli {
    #[command(subcommand)]
    command: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Bake uncompressed shared line observations from a RAMI GLB.
    Bake(voxel::bake::Bake),
    /// Compare voxel reconstructions with a saved geometry capture.
    Compare(voxel::compare::Compare),
    /// Check convergence and reprojected noise under a moving foreground.
    Temporal(voxel::temporal::Temporal),
    /// Render a controlled branch rotation with known projected cover.
    Branch {
        #[arg(long, default_value = "bakes/reference/branch")]
        out: PathBuf,
    },
    /// Trace the instanced RAMI foliage GLBs, optionally including wood.
    Tree(tree::Tree),
    /// Render the six calibration scenes and check their closed-form coverage.
    Analytic {
        #[arg(long, default_value = "bakes/reference/analytic")]
        out: PathBuf,
    },
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Task::Compare(args) => args.run(),
        Task::Temporal(args) => args.run(),
        Task::Bake(args) => args.run(),
        Task::Branch { out } => branch::run(&out),
        Task::Analytic { out } => analytic::run(&out),
        Task::Tree(tree) => tree.run(),
    }
}

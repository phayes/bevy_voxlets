//! The Ridge walk with continuous woodland across the valley and far slopes.
//! cargo run --release --locked --features gpu-bake --example wooded_ridge -- --overlook
#[path = "old_ridge/main.rs"]
pub mod ridge;
#[path = "ridge/woods.rs"]
mod woods;

use ridge::{stand, terrain};
pub use woods::layout;

pub fn main() -> anyhow::Result<()> {
    ridge::run("Wooded ridge", "WOODED RIDGE", layout)
}

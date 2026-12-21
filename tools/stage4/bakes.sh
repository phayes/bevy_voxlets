#!/bin/sh
# Only the fixed grids used for the lit comparison. Keep earlier completed bakes.
set -eu
cd "$(dirname "$0")/../.."
cargo build --locked --release -p voxlets_reference
for name in TICO5 PISY5; do
    case "$name" in
        TICO5) edges="0.4 0.2 0.1 0.0513 0.05" ;;
        PISY5) edges="0.2 0.1 0.05 0.0308 0.025" ;;
    esac
    for edge in $edges; do
        out="bakes/experiments/$name/h$edge-offset0-n8-seed1"
        if [ -f "$out/bake.json" ] && [ -f "$out/cells.u32le" ] && [ -f "$out/hits.u32le" ]; then
            continue
        fi
        target/release/voxlets_reference bake "assets/local/rami/$name.glb" --edge "$edge" --out "$out"
    done
done

#!/bin/sh
# Measure disjoint cuts on existing aligned fields and the source meshes.
# Run from the repository root after sh tools/quality/forest.sh bake.
set -eu
out=${1:-bakes/cuts}
forest=${VOXLETS_BAKES:-bakes/forest}
cards=${VOXLETS_QUALITY:-bakes/quality/assets}
bin=${CARGO_TARGET_DIR:-target}/release/voxlets_cli
mkdir -p "$out"
. tools/quality/power.sh
study() {
    source=$1
    field=$2
    edges=$3
    shift 3
    path="$out/$(basename "$field" .voxlets).csv"
    power_check
    "$bin" "assets/local/$source" "$field" --study-cuts --edges "$edges" "$@" > "$path"
    power_check
    echo "$path"
}
study rami/TICO5.glb "$forest/linden.voxlets" 0.05,0.1,0.2,0.4
study rami/TICO5.glb "$forest/linden-10cm.voxlets" 0.1,0.2,0.4
study rami/PISY5.glb "$forest/pine.voxlets" 0.05,0.1,0.2
if [ -f "$cards/maple-detail.voxlets" ]; then
    study cards/single.json "$cards/maple-detail.voxlets" 0.0025,0.005,0.01,0.02 --bilinear
fi
if [ -f "$cards/branch.voxlets" ]; then
    study cards/branch.json "$cards/branch.voxlets" 0.025,0.05,0.1 --bilinear
fi

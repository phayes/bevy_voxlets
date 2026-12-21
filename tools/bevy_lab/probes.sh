#!/bin/sh
# Run experiments.sh first. All geometry and voxel captures stay local.
set -eu
cd "$(dirname "$0")/../.."
output=${1:-bakes/gpu}
fields=${2:-bakes/experiments}
geometry=${3:-bakes/reference}
cargo build --locked --release -p voxlets_reference
cargo build --locked --manifest-path tools/bevy_lab/Cargo.toml
exe=tools/bevy_lab/target/debug/voxlets_bevy_lab

probe() {
    name=$1
    edge=$2
    view=$3
    scale=$4
    shift 4
    echo "$code $name"
    "$exe" "$fields/$code/h$edge-offset0-n8-seed1" --reference "$view" \
        --out "$output/$code/$name" --scale "$scale" --runs 32 "$@"
}

for code in TICO5 PISY5; do
    case "$code" in
        TICO5) h=0.1 packed=0.09 mask=0.0555 crown=0,14,0 span=15 ;;
        PISY5) h=0.05 packed=0.035 mask=0.0275 crown=0,13.5,0 span=6 ;;
    esac
    # Freeze the below-crown camera before evaluating this held-out view.
    target/release/voxlets_reference tree "assets/local/rami/$code.glb" \
        --centre "$crown" --azimuth 67 --elevation=-28 --span "$span" \
        --width 192 --height 192 --samples 8 --out "$output/$code/geometry-below"
    probe front "$h" "$geometry/$code/orbit" 4
    probe oblique "$h" "$geometry/$code/oblique" 4
    probe below "$h" "$output/$code/geometry-below" 4
    probe strips "$h" "$geometry/$code/oblique" 4 --poles
    probe packed-budget "$packed" "$geometry/$code/oblique" 4
    probe mask-budget "$mask" "$geometry/$code/oblique" 4
    if [ "$code" = TICO5 ]; then
        probe precision "$h" "$geometry/$code/oblique" 2
    fi
done

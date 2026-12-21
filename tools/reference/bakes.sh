#!/bin/sh
# Run from the two local geometry assets. These logs can take several GiB.
set -eu
cd "$(dirname "$0")/../.."
output=${1:-bakes/experiments}
cargo build --locked --release -p voxlets_reference

bake() {
    target/release/voxlets_reference bake "assets/local/rami/$code.glb" \
        --edge "$1" --shift "$2" --samples "$3" --seed "$4" \
        --out "$output/$code/h$1-offset$2-n$3-seed$4"
}

for code in TICO5 PISY5; do
    case "$code" in
        TICO5) edges="0.4 0.2 0.1 0.05" anchor=0.1 ;;
        PISY5) edges="0.2 0.1 0.05 0.025" anchor=0.05 ;;
    esac
    for h in $edges; do
        for offset in 0 0.5; do
            bake "$h" "$offset" 8 1
        done
    done
    # A fresh jitter pattern and denser shared probes at fixed spacing.
    bake "$anchor" 0 8 2
    bake "$anchor" 0 16 1
    bake "$anchor" 0 32 1
done

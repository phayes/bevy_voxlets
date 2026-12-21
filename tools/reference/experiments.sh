#!/bin/sh
# Run captures.sh and bakes.sh first. Also bake the two additional resolutions
# per species used to match the dense scalar memory ceiling.
set -eu
cd "$(dirname "$0")/../.."
output=${1:-bakes/experiments}
geometry=${2:-bakes/reference}
cargo build --locked --release -p voxlets_reference
exe=target/release/voxlets_reference

compare() {
    name=$1
    view=$2
    frame=$3
    bin=$4
    samples=$5
    shift 5
    "$exe" compare "$dir" --reference "$geometry/$code/$view" \
        --out "$dir/$name" --bin "$bin" --samples "$samples" --frame "$frame" "$@"
}

views() {
    compare patch-40 patch-40 0 10 16 "$@"
    compare orbit orbit 0 2 8 "$@"
    compare side orbit 4 2 8 "$@"
    compare oblique oblique 0 2 8 "$@"
    compare overhead overhead 0 2 8 "$@"
}

seeds() {
    for draw in 18 19 20 21; do
        compare "mask-$draw" patch-40 0 10 16 --seed "$draw"
    done
}

for code in TICO5 PISY5; do
    case "$code" in
        TICO5) edges="0.4 0.2 0.1 0.05" anchor=0.1 binary=0.0555 packed=0.09 ;;
        PISY5) edges="0.2 0.1 0.05 0.025" anchor=0.05 binary=0.0275 packed=0.035 ;;
    esac
    for h in $edges; do
        for offset in 0 0.5; do
            dir="$output/$code/h$h-offset$offset-n8-seed1"
            echo "$dir"
            views
        done
    done
    for extra in n8-seed2 n16-seed1 n32-seed1; do
        dir="$output/$code/h$anchor-offset0-$extra"
        compare patch-40 patch-40 0 10 16
    done
    dir="$output/$code/h$anchor-offset0-n8-seed1"
    seeds
    compare density patch-40 0 10 4 --distributions
    compare fine-quadrature patch-40 0 10 64
    compare coarser-reference patch-20 0 10 16
    "$exe" temporal "$dir" --reference "$geometry/$code/patch-40" --bin 5 --out "$dir/temporal"

    "$exe" transition "$dir" --reference "$geometry/$code/zoom" --out "$dir/transition"

    for edge in "$binary" "$packed"; do
        dir="$output/$code/h$edge-offset0-n8-seed1"
        "$exe" bake "assets/local/rami/$code.glb" --edge "$edge" --out "$dir"
        views --sparse
        if [ "$edge" = "$binary" ]; then seeds; fi
    done
done

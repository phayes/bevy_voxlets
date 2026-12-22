#!/bin/sh
# Run from the repository root. See docs/forest.md.
set -eu
out=${2:-bakes/forest}
bin=${CARGO_TARGET_DIR:-target}/release
mkdir -p "$out"
. tools/quality/power.sh

bake() {
    power_check
    "$bin/voxlets_cli" "assets/local/rami/$1.glb" "$out/$2.voxlets" \
        --edges "$3" --gpu
    power_check
}
forest() {
    "$bin/examples/forest" --bakes "$out" "$@"
}
# Keep the original output labels for the paired depth comparison.
variant() {
    name=$1
    shift
    if [ "$name" = trace ]; then set -- --no-depth-clip "$@"; fi
    forest --method instance "$@"
}
measure() {
    label=$1
    shift
    power_check
    echo "$label $*" | tee -a "$out/power.log"
    "$@" > "$out/$label.log"
    power_check
    tail -4 "$out/$label.log"
}
case "${1:-}" in
bake)
    bake TICO5 linden 0.05,0.1,0.2,0.4
    bake PISY5 pine 0.05,0.1,0.2
    bake TICO5 linden-10cm 0.1,0.2,0.4
    ;;
review)
    for m in trace depth trace2 depth2; do
        variant "${m%2}" --review "$out/$m" > "$out/$m.log"
    done
    ;;
time)
    for m in trace depth; do
        measure "scene-$m" variant "$m" --pairs 240 --profile --csv "$out/scene-$m.csv"
    done
    for m in depth trace; do
        measure "again-$m" variant "$m" --pairs 240 --csv "$out/again-$m.csv"
    done
    ;;
*) echo "Usage: sh tools/quality/forest.sh bake|review|time [output-dir]" >&2; exit 2 ;;
esac

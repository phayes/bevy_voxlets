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
        --edges "$3" --gpu --clusters
    power_check
}
forest() {
    "$bin/examples/forest" --bakes "$out" "$@"
}
stand() {
    "$bin/examples/grove" "$out/linden-10cm.voxlets" "$out/pine.voxlets" "$@"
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
    for m in trace depth trace2 depth2 clusters cached table; do
        forest --method "${m%2}" --review "$out/$m" > "$out/$m.log"
    done
    for m in clusters cached table; do
        stand --method "$m" --work --capture "$out/stand-$m.png" > "$out/stand-$m.log"
    done
    ;;
time)
    for m in trace depth; do
        measure "scene-$m" forest --method "$m" --pairs 240 --profile --csv "$out/scene-$m.csv"
    done
    for m in depth trace; do
        measure "again-$m" forest --method "$m" --pairs 240 --csv "$out/again-$m.csv"
    done
    for m in trace clusters cached table; do
        measure "field-$m" stand --method "$m" --pairs 300 --profile "$out/field-$m.csv"
    done
    for m in table cached clusters trace; do
        measure "repeat-$m" stand --method "$m" --pairs 300 --profile "$out/repeat-$m.csv"
    done
    for m in clusters cached table; do
        measure "scene-$m" forest --method "$m" --pairs 240 --profile --csv "$out/scene-$m.csv"
    done
    for m in table cached clusters; do
        measure "again-$m" forest --method "$m" --pairs 240 --csv "$out/again-$m.csv"
    done
    ;;
*) echo "Usage: sh tools/quality/forest.sh bake|review|time [output-dir]" >&2; exit 2 ;;
esac

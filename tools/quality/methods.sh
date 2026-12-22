#!/bin/sh
# From the repository root, after a release build. See docs/performance-experiments.md.
set -eu
out=${2:-bakes/methods}
bin=${CARGO_TARGET_DIR:-target}/release
mkdir -p "$out"

. tools/quality/power.sh
bake() {
    power_check
    "$bin/voxlets_cli" "assets/local/$1" "$out/$2.voxlets" \
        --gpu --edges "$3" --bilinear
    power_check
}
stand() {
    "$bin/examples/grove" "$out/linden.voxlets" "$out/pine.voxlets" "$@"
}
measure() {
    name=$1
    shift
    power_check
    echo "$name $*" | tee -a "$out/power.log"
    stand --pairs 300 "$@" > "$out/$name.log"
    power_check
    tail -4 "$out/$name.log"
}
review() {
    name=$1
    file=$2
    specimen=$3
    frames=$4
    shift 4
    "$bin/examples/tree" --specimen "$specimen" --bake "$out/$file.voxlets" \
        --review "$out/$name" --frames "$frames" "$@"
}
case "${1:-}" in
bake)
    bake rami/TICO5.glb linden 0.1,0.2,0.4
    bake rami/PISY5.glb pine 0.05,0.1,0.2
    bake cards/single.json maple 0.025,0.05,0.1
    bake cards/branch.json branch 0.025,0.05,0.1
    ;;
time)
    for name in a-trace a-depth b-trace b-depth repeat-b-depth repeat-b-trace repeat-a-depth repeat-a-trace; do
        method=${name##*-}
        set --
        case "$name" in
            a-*|b-*) set -- --profile "$out/$name.csv" ;;
        esac
        case "$name" in b-*|repeat-b-*) set -- "$@" --occluded ;; esac
        if [ "$method" = trace ]; then set -- --no-depth-clip "$@"; fi
        measure "$name" --method instance "$@"
    done
    ;;
work)
    for scene in open walls; do
        set --
        if [ "$scene" = walls ]; then set -- --occluded; fi
        for method in depth trace; do
            file="$out/$scene-$method"
            if [ "$method" = trace ]; then set -- --no-depth-clip "$@"; fi
            stand "$@" --method instance --work --capture "$file.png" > "$file.log"
        done
        cmp "$out/$scene-trace.png" "$out/$scene-depth.png"
    done
    ;;
review)
    for m in trace depth; do
        set -- --method instance
        if [ "$m" = trace ]; then set -- --no-depth-clip "$@"; fi
        review "motion-linden-$m" linden TICO5 16 "$@" --motion
    done
    for f in "$out"/motion-linden-trace/fade/*.png; do
        cmp "$f" "$out/motion-linden-depth/fade/${f##*/}"
    done
    ;;
*) echo "Usage: sh tools/quality/methods.sh bake|time|work|review [output-dir]" >&2; exit 2 ;;
esac

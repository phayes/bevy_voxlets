#!/bin/sh
# From the repository root, after a release build. See docs/performance-experiments.md.
set -eu
out=${2:-bakes/methods}
bin=${CARGO_TARGET_DIR:-target}/release
mkdir -p "$out"

power_check() {
    if command -v pmset >/dev/null 2>&1; then
        report=$(pmset -g batt)
        printf '%s\n' "$report" >> "$out/power.log"
        case "$report" in
            *discharging*|*"Battery Power"*) echo "Connect to AC first" >&2; exit 3 ;;
            *"AC Power"*) ;;
            *) echo "Power source unknown" >&2; exit 3 ;;
        esac
    elif [ -d /sys/class/power_supply ]; then
        for status in /sys/class/power_supply/*/status; do
            if [ -f "$status" ] && grep -q '^Discharging' "$status"; then
                echo "Connect to AC first" >&2
                exit 3
            fi
        done
    fi
}
bake() {
    power_check
    "$bin/voxlets_cli" "assets/local/$1" "$out/$2.voxlets" \
        --gpu --clusters --edges "$3" --bilinear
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
    for name in a-trace a-clusters a-wide a-depth a-tiles b-trace b-depth b-tiles a-splat \
        repeat-a-splat repeat-b-tiles repeat-b-depth repeat-b-trace repeat-a-tiles \
        repeat-a-depth repeat-a-wide repeat-a-clusters repeat-a-trace \
        far-trace far-clusters far-splat repeat-far-splat repeat-far-clusters repeat-far-trace; do
        method=${name##*-}
        set --
        case "$name" in
            a-*|b-*) set -- --profile "$out/$name.csv" ;;
            far-*|repeat-far-*) set -- --pixels 43 ;;
        esac
        case "$name" in b-*|repeat-b-*) set -- "$@" --occluded ;; esac
        if [ "$method" = wide ]; then
            method=clusters
            set -- "$@" --cluster-error 0.10
        fi
        measure "$name" --method "$method" "$@"
    done
    ;;
work)
    for scene in open walls; do
        set --
        if [ "$scene" = walls ]; then set -- --occluded; fi
        for method in trace depth tiles clusters splat; do
            file="$out/$scene-$method"
            stand "$@" --method "$method" --work --capture "$file.png" > "$file.log"
        done
        cmp "$out/$scene-trace.png" "$out/$scene-depth.png"
        cmp "$out/$scene-trace.png" "$out/$scene-tiles.png"
    done
    ;;
review)
    for m in trace clusters splat; do
        review "still-linden-$m" linden TICO5 16 --method "$m" --switch 108
        review "still-pine-$m" pine PISY5 8 --method "$m" --switch 108
        review "still-maple-$m" maple single 16 --method "$m" --angle 76 --sun 248 --sun-height 12
        review "still-branch-$m" branch branch 16 --method "$m"
        review "motion-linden-$m" linden TICO5 16 --method "$m" --motion
    done
    review still-linden-wide linden TICO5 16 --method clusters --cluster-error 0.10 --switch 108
    review still-pine-wide pine PISY5 8 --method clusters --cluster-error 0.10 --switch 108
    for m in depth tiles; do
        review "motion-linden-$m" linden TICO5 16 --method "$m" --motion
        for f in "$out"/motion-linden-trace/fade/*.png; do
            cmp "$f" "$out/motion-linden-$m/fade/${f##*/}"
        done
    done
    ;;
*) echo "Usage: sh tools/quality/methods.sh bake|time|work|review [output-dir]" >&2; exit 2 ;;
esac

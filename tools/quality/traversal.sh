#!/bin/sh
# Run from the repository root with the forest bakes already built.
set -eu
mode=${1:-}
out=${2:-bakes/traversal}
bakes=${VOXLETS_BAKES:-bakes/forest}
bin=${CARGO_TARGET_DIR:-target}/release/examples
if [ "$mode" != plan ]; then mkdir -p "$out"; fi
. tools/quality/power.sh
if [ "$#" -ge 3 ]; then
    shift 2
    methods="$*"
else
    methods="auto lists query cuts adaptive"
fi
scenes=${SCENES:-"open dense side stack forest"}
if [ "$methods" = passes ]; then
    methods="pass-base pass-split pass-camera pass-light pass-both pass-combined"
    scenes=${SCENES:-"open deep occluded side stack forest"}
fi
run() {
    case "$scene" in
        open) "$bin/grove" "$bakes/linden-10cm.voxlets" "$bakes/pine.voxlets" "$@" ;;
        dense) "$bin/grove" "$bakes/linden-10cm.voxlets" "$bakes/pine.voxlets" --spacing 0.32 "$@" ;;
        deep|occluded)
            if [ "$scene" = occluded ]; then set -- --occluded "$@"; fi
            "$bin/grove" "$bakes/linden-10cm.voxlets" "$bakes/pine.voxlets" --count 4096 --pixels 88 --spacing 0.22 "$@"
            ;;
        side|stack) "$bin/grove" --gratings "$scene" --spacing 1.3 "$@" ;;
        forest) "$bin/forest" --bakes "$bakes" --root "${VOXLETS_ROOT:-.}" "$@" ;;
        cards) "$bin/grove" "${VOXLETS_CARDS:-bakes/methods}/branch.voxlets" --spacing 0.42 "$@" ;;
        *) echo "Unknown scene $scene" >&2; exit 2 ;;
    esac
}
trial() {
    key=$out/$scene-$method
    case "${method%-shadows}" in
        adaptive) set -- --method cuts --cut-tolerance 0.05 ;;
        pass-*)
            set -- --method lists --scene-shadows --no-shadow-cache
            case "$method" in
                pass-base) set -- "$@" --baseline-passes ;;
                pass-split) set -- "$@" --split-visibility ;;
                pass-camera) set -- "$@" --projected-masks camera ;;
                pass-light) set -- "$@" --projected-masks shadows ;;
                pass-both) set -- "$@" --projected-masks both ;;
                pass-combined) set -- "$@" --split-visibility --projected-masks both ;;
                *) echo "Unknown trial $method" >&2; exit 2 ;;
            esac
            ;;
        *) set -- --method "${method%-shadows}" ;;
    esac
    case "$method" in *-shadows) set -- "$@" --scene-shadows ;; esac
    case "$mode" in
        review)
            if [ "$scene" = forest ]; then
                set -- "$@" --review "$key"
            else
                set -- "$@" --work --capture "$key.png"
            fi
            ;;
        plan|time|plain)
            key="$key-$round"
            if [ "$scene" = forest ]; then
                set -- "$@" --pairs "${FOREST_PAIRS:-240}" --csv "$key.csv"
                if [ "$mode" != plain ]; then set -- "$@" --profile; fi
            else
                set -- "$@" --pairs "${GROVE_PAIRS:-300}"
                if [ "$mode" != plain ]; then set -- "$@" --profile "$key.csv"; fi
            fi
            ;;
        *) echo "Usage: sh tools/quality/traversal.sh plan|review|time|plain [output] [passes|method ...]" >&2; exit 2 ;;
    esac
    if [ "$mode" = plan ]; then echo "$key $*"; return; fi
    echo "$key $*" | tee -a "$out/power.log"
    power_check
    run "$@" > "$key.log" 2>&1 || { tail -30 "$key.log" >&2; exit 1; }
    power_check
    tail -1 "$key.log"
}
for scene in $scenes; do
    round=1
    reverse=""
    for method in $methods; do
        trial
        reverse="$method $reverse"
    done
    if [ "$mode" != review ]; then
        round=2
        for method in $reverse; do trial; done
    fi
done

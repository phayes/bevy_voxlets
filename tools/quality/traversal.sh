#!/bin/sh
# Run from the repository root with the forest bakes already built.
set -eu
mode=${1:-}
out=${2:-bakes/traversal}
bakes=${VOXLETS_BAKES:-bakes/forest}
bin=${CARGO_TARGET_DIR:-target}/release/examples
mkdir -p "$out"
. tools/quality/power.sh
if [ "$#" -ge 3 ]; then
    shift 2
    methods="$*"
else
    methods="auto lists query cuts adaptive"
fi
scenes=${SCENES:-"open dense side stack forest"}
run() {
    case "$scene" in
        open) "$bin/grove" "$bakes/linden-10cm.voxlets" "$bakes/pine.voxlets" "$@" ;;
        dense) "$bin/grove" "$bakes/linden-10cm.voxlets" "$bakes/pine.voxlets" --spacing 0.32 "$@" ;;
        side|stack) "$bin/grove" --gratings "$scene" --spacing 1.3 "$@" ;;
        forest) "$bin/forest" --bakes "$bakes" --root "${VOXLETS_ROOT:-.}" "$@" ;;
        cards) "$bin/grove" "${VOXLETS_CARDS:-bakes/methods}/branch.voxlets" --spacing 0.42 "$@" ;;
        *) echo "Unknown scene $scene" >&2; exit 2 ;;
    esac
}
trial() {
    key=$out/$scene-$method
    case "${method%-shadows}" in
        adaptive) set -- --method cuts --cluster-error 0.05 ;;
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
        time)
            key="$key-$round"
            if [ "$scene" = forest ]; then
                set -- "$@" --pairs "${FOREST_PAIRS:-240}" --profile --csv "$key.csv"
            else
                set -- "$@" --pairs "${GROVE_PAIRS:-300}" --profile "$key.csv"
            fi
            ;;
        *) echo "Usage: sh tools/quality/traversal.sh review|time [output] [method ...]" >&2; exit 2 ;;
    esac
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
    if [ "$mode" = time ]; then
        round=2
        for method in $reverse; do trial; done
    fi
done

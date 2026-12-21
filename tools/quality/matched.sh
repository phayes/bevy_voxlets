#!/bin/sh
# Run from the repository root after building the feature-gated examples.
set -eu
out=${1:-bakes/matched}
mode=${2:-all}
root=${VOXLETS_ROOT:-.}
bin=${CARGO_TARGET_DIR:-target}/release
forest=${VOXLETS_BAKES:-$root/bakes/forest}
cards=${VOXLETS_QUALITY:-$root/bakes/quality/assets}
frames=${FRAMES:-24}
pairs=${PAIRS:-64}
mkdir -p "$out"
. tools/quality/power.sh
checked() {
    power_check
    printf '%s %s\n' "$(date -u)" "$*" >> "$out/power.log"
    "$@" || return $?
    power_check
}
quality() {
    pose=$1
    shift
    echo "$name $size px $pose"
    checked "$bin/examples/tree" --root "$root" --specimen "$species" --bake "$field" \
        --match-cuts "$scores" --review "$folder/$pose" --pixels "$size" --frames "$frames" \
        "$@" > "$folder/$pose.log" 2>&1 || { tail -12 "$folder/$pose.log"; exit 1; }
}
stand() {
    dest=$1
    shift
    echo "$name $size px $(basename "$dest")"
    checked "$bin/examples/grove" "$field" --match-cuts "$scores" --study-dir "$dest" \
        --count 64 --pairs "$pairs" --pixels "$size" "$@" > "$dest.log" 2>&1 || { tail -12 "$dest.log"; exit 1; }
}
asset() {
    name=$1 species=$2 source=$3 field=$4 edges=$5
    shift 5
    scores="$out/$name.json"
    if [ "$mode" = scores ] || [ "$mode" = all ]; then
        echo "Direct errors for $name"
        checked "$bin/voxlets_cli" "$root/assets/local/$source" "$field" --edges "$edges" \
            --cut-scores "$@" > "$scores.tmp"
        mv "$scores.tmp" "$scores"
    fi
    for size in ${SIZES:-108 43}; do
        folder="$out/$name-$size"
        mkdir -p "$folder"
        if [ "$mode" = quality ] || [ "$mode" = all ]; then
            quality fit --angle 18 --elevation 7 --sun 53 --sun-height 39
            quality side --angle 76 --elevation 12 --sun 248 --sun-height 12
            quality test --angle 157 --elevation 23 --sun 312 --sun-height 25
        fi
        if [ "$mode" = cost ] || [ "$mode" = all ]; then
            stand "$folder/stand"
        fi
        if [ "$mode" = overlap ]; then
            stand "$folder/overlap" --spacing 0.42 --occluded
        fi
    done
}
case "$mode" in all|scores|quality|cost|overlap) ;; *) echo "Use all, scores, quality, cost or overlap" >&2; exit 2;; esac
for label in ${ASSETS:-linden pine branch maple}; do
    case "$label" in
        linden) asset linden TICO5 rami/TICO5.glb "$forest/linden.voxlets" 0.05,0.1,0.2,0.4 ;;
        pine) asset pine PISY5 rami/PISY5.glb "$forest/pine.voxlets" 0.05,0.1,0.2 ;;
        branch) asset branch branch cards/branch.json "$cards/branch.voxlets" 0.025,0.05,0.1 --bilinear ;;
        maple) asset maple single cards/single.json "$cards/maple-detail.voxlets" 0.0025,0.005,0.01,0.02 --bilinear ;;
        *) echo "Unknown specimen $label" >&2; exit 2 ;;
    esac
done

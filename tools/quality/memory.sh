#!/bin/sh
# Run from the repository root after preparing the forest, production,
# and quality bakes. Keep generated files in the ignored directory.
set -eu
out=${1:-bakes/memory}
mkdir -p "$out"
. tools/quality/power.sh
root=${VOXLETS_ROOT:-.}
b="$root/bakes"
bin="${CARGO_TARGET_DIR:-target}/release/examples"
if [ -z "${SKIP_BUILD:-}" ]; then
    cargo build --release --locked --features gpu-bake,cut-study \
        --example footprint --example tree --example grove --example old_ridge --example check
fi
power_check
"$bin/check" > "$out/check.log"
"$bin/footprint" --emit "$out/frames" "$b/forest/linden.voxlets" "$b/forest/pine.voxlets" \
    "$b/production/linden-whole.voxlets" "$b/production/pine-whole.voxlets" \
    "$b/production/branch.voxlets" "$b/production/maple.voxlets" "$b/production/cross.voxlets" > "$out/audit.csv"
if python3 -c 'import compression.zstd' 2>/dev/null; then
    power_check
    python3 tools/quality/frames.py "$out/frames" > "$out/disk.csv"
fi
review(){
    power_check
    label=$1; specimen=$2; asset=$3; frames=$4
    shift 4
    for codec in original compact; do
        power_check
        dest=$label
        if [ "$codec" = original ]; then dest=$label-original; fi
        "$bin/tree" --root "$root" --review "$out/$dest" --switch 240 --frames "$frames" \
            --specimen "$specimen" --bake "$b/quality/assets/$asset.voxlets" --encoding "$codec" "$@" > "$out/$dest.log"
    done
}
review linden-lit TICO5 linden 16
review pine-lit PISY5 pine 8
review fir-lit branch branch-6 16 --mip 6
review grazing-lit single single 16 --angle 76 --sun 248 --sun-height 12
for layout in original compact combined; do
    power_check
    if [ "$layout" = combined ]; then set -- --encoding compact --sparse-directory
    else set -- --encoding "$layout"; fi
    "$bin/old_ridge" --root "$root" "$@" --no-hud --stream-report "$out/pressure-$layout.csv"
done
run() {
    power_check
    name=$1; frames=$2; shift 2
    "$bin/grove" "$@" --pairs "$frames" --compression-dir "$out/$name" > "$out/$name.log"
}
run linden 96 "$b/forest/linden.voxlets"
run mixed 96 "$b/forest/linden.voxlets" "$b/forest/pine.voxlets" "$b/production/branch.voxlets" \
    "$b/production/linden-whole.voxlets" --spacing 0.72 --occluded
run pine 64 "$b/forest/pine.voxlets" --pixels 150
run cards 64 "$b/production/branch.voxlets" "$b/production/maple.voxlets" "$b/production/cross.voxlets"
for method in auto cuts lists query; do
    if [ "$method" = query ] && grep -q 'Skipping native query' "$out/check.log"; then continue; fi
    set --
    if [ "$method" = cuts ]; then set -- --cut-tolerance 0.05; fi
    run "policy-$method" 24 "$b/forest/linden.voxlets" "$b/forest/pine.voxlets" \
        "$b/production/maple.voxlets" "$b/production/linden-whole.voxlets" --spacing 0.7 \
        --method "$method" --scene-shadows "$@"
done
power_check
python3 tools/quality/encoding_report.py "$out/linden" "$out/mixed" "$out/pine" "$out/cards" "$out"/policy-*/ > "$out/results.csv"

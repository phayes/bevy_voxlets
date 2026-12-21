#!/bin/sh
# Run from the repo root after preparing the RAMI and Procgena fixtures.
# Rebuild the test bakes here to leave the interactive viewer's assets alone.
set -eu
out=${1:-bakes/quality}
assets="$out/assets"
mkdir -p "$assets"

bake() {
    input=$1
    name=$2
    edges=$3
    shift 3
    cargo run --quiet --release --locked -p voxlets_cli -- \
        "assets/local/$input" "$assets/$name.voxlets" --gpu --edges "$edges" "$@"
}

bake rami/TICO5.glb linden 0.1,0.2,0.4
bake rami/PISY5.glb pine 0.05,0.1,0.2
bake rami/TICO5.glb linden-detail 0.05,0.1,0.2,0.4
bake cards/single.json maple-detail 0.0025,0.005,0.01,0.02 --bilinear
for card in single cross branch; do
    bake "cards/$card.json" "$card" 0.025,0.05,0.1 --bilinear
done
for mip in 3 6; do
    bake cards/branch.json "branch-$mip" 0.025,0.05,0.1 --bilinear --mip "$mip"
done

review() {
    name=$1
    specimen=$2
    asset=$3
    shift 3
    frames=16
    if [ "$specimen" = PISY5 ]; then
        frames=8
    fi
    cargo run --quiet --release --locked --example tree -- \
        --review "$out/$name" --frames "$frames" --specimen "$specimen" \
        --bake "$assets/$asset.voxlets" "$@"
}

review linden TICO5 linden
review pine PISY5 pine
review linden-back TICO5 linden --angle 88 --sun 260 --sun-height 9
review linden-fine TICO5 linden-detail
review maple single single
review cross cross cross
review fir branch branch
review grazing single single --angle 76 --sun 248 --sun-height 12
review grazing-fine single maple-detail --angle 76 --sun 248 --sun-height 12
for mip in 3 6; do
    review "fir-mip$mip" branch "branch-$mip" --mip "$mip"
done
review motion-pine PISY5 pine --motion
review motion-linden TICO5 linden --motion
review motion-maple single single --motion
for tree in linden pine; do
    species=TICO5
    if [ "$tree" = pine ]; then
        species=PISY5
    fi
    for pixels in 108 43; do
        width=54
        if [ "$pixels" = 43 ]; then
            width=21.5
        fi
        review "$tree-$pixels" "$species" "$tree" --switch "$pixels" --fade "$width"
        review "$tree-$pixels-fine" "$species" "$tree" --switch "$pixels" --fade "$width" --cell-pixels 0.5
    done
done

# Keep a small set of comparable rows alongside the larger capture folders.
for name in summary motion levels; do
    awk -F, 'NR == 1 { print "specimen," $0 }
             FNR > 1 { n = split(FILENAME, parts, "/"); print parts[n-1] "," $0 }' \
        "$out"/*/"$name.csv" > "$out/$name.csv"
done

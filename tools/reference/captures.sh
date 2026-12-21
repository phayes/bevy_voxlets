#!/bin/sh
# Reproduce the Stage 0 tree views from the repository's local RAMI models.
set -eu
cd "$(dirname "$0")/../.."
output=${1:-bakes/reference}

for code in TICO5 PISY5; do
    asset="assets/local/rami/$code.glb"
    if [ ! -f "$asset" ]; then
        echo "Missing $asset. See docs/test-assets.md." >&2
        exit 1
    fi
done

render_tree() {
    name=$1
    shift
    cargo run -q --release --locked -p voxlets_reference -- tree \
        "assets/local/rami/$code.glb" --out "$output/$code/$name" "$@"
}

for code in TICO5 PISY5; do
    case "$code" in
        TICO5) patch=0.34,15.1,0 crown=0,14,0 span=15 ;;
        PISY5) patch=0.17,13.9,0 crown=0,13.5,0 span=6 ;;
    esac

    # Identical 1.5 x 1 m patches at three reference sampling densities.
    for samples in 10 20 40; do
        render_tree "patch-$samples" --centre "$patch" --span 1 --width 300 --height 200 --samples "$samples"
    done

    # Only the whole-tree portrait includes wood. The light views are
    # orthographic visibility maps as seen from a directional light.
    render_tree whole --wood --width 144 --height 384 --span 22 --samples 6
    render_tree overhead --elevation 90 --centre "$crown" --span 7 --samples 6
    render_tree oblique --elevation 35 --azimuth 40 --centre "$crown" --span "$span" --samples 6

    render_tree orbit --centre "$crown" --span "$span" --frames 36 --orbit-step 10 --samples 4
    render_tree zoom --centre "$patch" --span 6 --frames 33 --zoom 4 --samples 4
done

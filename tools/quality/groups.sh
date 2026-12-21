#!/bin/sh
# Single-generation aggregation. Run from the repository root.
set -eu
out=${1:-bakes/groups}
mkdir -p "$out"
. tools/quality/power.sh
if [ -z "${SKIP_BUILD:-}" ]; then
    cargo build --release --locked --features aggregate-study --example groups
fi
bin=${GROUPS_BIN:-${CARGO_TARGET_DIR:-target}/release/examples/groups}
run() {
    power_check
    name=$1
    shift
    case " $* " in
        *" --quality "*) log="$out/$name-quality.log" ;;
        *) log="$out/$name.log" ;;
    esac
    "$bin" --root "${VOXLETS_ROOT:-.}" --out "$out/$name" "$@" >"$log"
    echo "$name"
    power_check
}
for kind in trees industry; do
    run "$kind-side" --kind "$kind"
    run "$kind-stack" --kind "$kind" --stack
    run "$kind-256" --kind "$kind" --stack --count 256 --pixels 64,16,4 --sizes 1,4,16,64,256
done
run trees-wide --count 256 --pixels 64,16,4
run cards-stack --kind cards --stack
run trees-edge --count 256 --stack --pixels 64,16,4 --occluded --partial
for kind in trees industry; do
    for layout in side stack; do
        set --
        if [ "$layout" = stack ]; then set -- --stack; fi
        run "$kind-$layout-work" --kind "$kind" "$@" --work --frames 8 --pixels 64,16,4
    done
done
for kind in trees industry cards; do
    run "$kind-stack" --kind "$kind" --stack --quality
    if [ "$kind" != cards ]; then run "$kind-side" --kind "$kind" --quality; fi
done
run trees-256 --count 256 --stack --quality
run trees-wide --count 256 --quality
run industry-256 --kind industry --count 256 --stack --quality
# Repeat the promising range with a longer path and camera histories.
run confirm-auto --count 256 --stack --sizes 1,64,256 --modes native,x2,x4,x8 \
    --pixels 64,16,4 --frames 64 --warm 32 --capture
run confirm-edge --count 256 --stack --sizes 1,64,256 --modes native,x4,x8 \
    --pixels 64,16,4 --frames 48 --warm 32 --partial --occluded
run confirm-compact --count 256 --stack --sizes 1,256 --modes native,x4,x8 \
    --pixels 64,16,4 --frames 48 --warm 32 --encoding compact
for method in lists query; do
    if [ "$method" = query ] && ! grep -q 'enabled=true' "$out/confirm-auto.log"; then continue; fi
    run "confirm-$method" --count 256 --stack --sizes 1,256 --modes native,x4,x8 \
        --pixels 16,4 --frames 32 --warm 16 --method "$method" --scene-shadows
done
for kind in trees industry cards; do
    run "$kind-irregular" --kind "$kind" --irregular
done
python3 tools/quality/group_report.py "$out"

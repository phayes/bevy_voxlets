# Shared by the replay scripts. The caller sets the output directory.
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

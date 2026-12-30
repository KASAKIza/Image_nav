#!/usr/bin/env bash
# Run paired trials. Preserve failed navigation outcomes, abort infrastructure errors.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${MOTION_OUT:-runs/motion/$(date +%Y%m%d-%H%M%S)}"
seed="${MOTION_SEED:-9101}"
mkdir -p "$out"
echo "Results: $out"
if (( $# == 0 )); then set -- west north short straight; fi
for route in "$@"; do
    start=(-2.03043 0.36527 0.07290)
    config=()
    limit=75
    case "$route" in
        west) goal=(-10 -3); limit=90 ;;
        north) goal=(-7.25 3.8) ;;
        short) goal=(-0.3 0.1) ;;
        straight) start=(-7.175 -3.125 0); goal=(-1.375 -3.125); limit=45 ;;
        classroom)
            config=(--config runs/new_maps/classroom.json)
            start=(9.227890341071227 -5.232757076950906 -2.458058823886957)
            goal=(4.475 4.975)
            limit=120 ;;
        atrium_reverse)
            config=(--config runs/new_maps/atrium.json)
            start=(9.025 -4.475 3.141592653589793)
            goal=(-5.075 -4.475)
            limit=100 ;;
        atrium)
            config=(--config runs/new_maps/atrium.json)
            start=(-5.075 -4.475 0)
            goal=(9.025 -4.475)
            limit=100 ;;
        *) echo "Unknown route: $route" >&2; exit 2 ;;
    esac
    modes=(base motion)
    planner=single
    if [[ "${MOTION_ABLATE:-0}" == 1 ]]; then modes=(original recovery base speed retry motion); fi
    if [[ "${MOTION_SWEEP:-0}" == 1 ]]; then modes=(cap05 cap10); fi
    if [[ "${MOTION_EARLY:-0}" == 1 ]]; then modes=(cap10 early); fi
    if [[ "${MOTION_LOCAL:-0}" == 1 ]]; then modes=(local_guard); fi
    if [[ "${MOTION_ISOLATE:-0}" == 1 ]]; then modes=(local_only guard_only); fi
    if [[ "${MOTION_PRECISE:-0}" == 1 ]]; then modes=(precise); fi
    if [[ "${MOTION_CENTER:-0}" == 1 ]]; then modes=(center); fi
    if [[ "${MOTION_DIRECT:-0}" == 1 ]]; then modes=(direct); fi
    if [[ "${MOTION_PAIR:-0}" == 1 ]]; then modes=(early efficient); fi
    if [[ "${MOTION_SUSTAIN:-0}" == 1 ]]; then modes=(sustain); fi
    if [[ "${MOTION_EFFICIENT:-0}" == 1 ]]; then modes=(efficient); fi
    if [[ "${MOTION_ESCAPE:-0}" == 1 ]]; then modes=(escape); fi
    if [[ "${MOTION_GEOMETRIC:-0}" == 1 ]]; then
        modes=(geometric)
        planner=multi
        if [[ $route == north || $route == short ]]; then limit=90; fi
    fi
    for mode in "${modes[@]}"; do
        flags=(--robust-localization --forward-when-aligned)
        case "$mode" in
            cap05) flags+=(--adaptive-speed --speed-cap 0.5 --stuck-recovery) ;;
            local_only) flags+=(--local-speed --speed-cap 1.0 --stuck-recovery) ;;
            guard_only) flags+=(--adaptive-speed --depth-guard --speed-cap 1.0 --stuck-recovery) ;;
            escape) flags=(--efficient-nav --active-recovery) ;;
            efficient) flags=(--efficient-nav) ;;
            sustain) flags+=(--local-speed --depth-guard --precision-approach --center-passages --sustain-cruise --speed-cap 1.0 --stuck-recovery) ;;
            direct) flags+=(--local-speed --depth-guard --precision-approach --center-passages --direct-finish --speed-cap 1.0 --stuck-recovery) ;;
            center) flags+=(--local-speed --depth-guard --precision-approach --center-passages --speed-cap 1.0 --stuck-recovery) ;;
            precise) flags+=(--local-speed --depth-guard --precision-approach --speed-cap 1.0 --stuck-recovery) ;;
            local_guard) flags+=(--local-speed --depth-guard --speed-cap 1.0 --stuck-recovery) ;;
            early) flags+=(--adaptive-speed --speed-cap 1.0 --stuck-recovery) ;;
            cap10) flags+=(--adaptive-speed --speed-cap 1.0 --stuck-recovery --no-early-cruise) ;;
            geometric)
                flags=(--strategy geometric)
                if [[ -n "${MOTION_CAP:-}" ]]; then flags+=(--local-speed --speed-cap "$MOTION_CAP"); fi
                ;;
            original) flags=(--strategy temporal) ;;
            recovery) flags=(--stuck-recovery) ;;
            speed) flags+=(--adaptive-speed --speed-cap 0.5) ;;
            retry) flags+=(--stuck-recovery) ;;
            motion) flags+=(--adaptive-speed --speed-cap 0.5 --stuck-recovery) ;;
        esac
        trace="$out/$route-$mode.jsonl"
        if [[ -e "$trace" ]]; then echo "Already exists: $trace" >&2; exit 2; fi
        echo "$route $mode seed=$seed"
        if ! bash scripts/run_go2_sim.sh --headless --seed "$seed" "${config[@]}" \
            --planner "$planner" --initial-pose "${start[@]}" --goal-xy "${goal[@]}" --max-seconds "$limit" \
            "${flags[@]}" --diagnostics "$trace"; then
            tail -1 "$trace" | grep -q '"event": "result"' || exit 1
        fi
        bash scripts/python.sh -m go2_gs_image_nav.gsnav.diagnostic_report "$trace"
    done
done

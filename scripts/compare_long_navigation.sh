#!/usr/bin/env bash
# Three paired visual-start trials on each map by default. Keep navigation
# failures for the comparison and stop on infrastructure or trace failures.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-runs/long-$(date +%Y%m%d-%H%M%S)}"
if (( $# )); then shift; fi
reference=""
strategies=(temporal recovery)
extra=()
if [[ ${1:-} == --speed-reference || ${1:-} == --matched-reference ]]; then
    reference=${2:?Pass the directory of completed temporal and recovery pairs}
    if [[ $1 == --speed-reference ]]; then
        source_strategy=recovery
        comparison=--speed-pairs
        extra=(--speed-cap .5)
    else
        source_strategy=temporal
        comparison=--matched-pairs
        extra=(--speed-cap .35)
    fi
    shift 2
    strategies=(recovery)
fi
if (( ! $# )); then set -- 9101 9102 9103; fi
declare -A seen=()
for seed in "$@"; do
    if [[ ! $seed =~ ^(0|[1-9][0-9]{0,8})$ || -n ${seen[$seed]:-} ]]; then
        echo "Expected unique non-negative integer seeds up to nine digits." >&2
        exit 2
    fi
    seen[$seed]=1
done
if [[ -n $reference ]]; then
    reference_files=()
    for seed in "$@"; do
        for route in west atrium; do
            file="$reference/$route-$seed-$source_strategy.jsonl"
            [[ -s $file ]] || { echo "Missing reference: $file" >&2; exit 2; }
            reference_files+=("$file")
        done
    done
fi
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
echo "Results in $out"
bash scripts/python.sh - <<'PY'
import json
from pathlib import Path
from go2_gs_image_nav.gsnav.map_selection import prepare_course_map

cache = Path("runs/new_maps/atrium")
cfg = cache.with_suffix(".json")
if (not cfg.is_file() or not (cache/"gaussian_atlas.npz").is_file()
        or Path(json.loads(cfg.read_text())["prepared"]) != cache.resolve()):
    prepare_course_map("中庭11")
PY
for route in west atrium; do
    if [[ $route == west ]]; then
        task=(--case 0 --initial-pose -2.03043 0.36527 0.07290 --goal-xy -10 -3 --max-seconds 90)
    else
        task=(--config runs/new_maps/atrium.json --initial-pose -5.075 -4.475 0 --goal-xy 9.025 -4.475 --max-seconds 100)
    fi
    for seed in "$@"; do
        for strategy in "${strategies[@]}"; do
            trace="$out/$route-$seed-$strategy"
            echo "$route seed=$seed $strategy"
            result=0
            bash scripts/run_go2_sim.sh --headless --seed "$seed" "${task[@]}" \
                --planner single --strategy "$strategy" \
                "${extra[@]}" --diagnostics "$trace.jsonl" > "$trace.log" 2>&1 || result=$?
            if (( result > 1 )) || [[ ! -s $trace.jsonl ]] || ! tail -1 "$trace.jsonl" | grep -q '"event": "result"'; then
                tail -10 "$trace.log" >&2
                exit 1
            fi
        done
    done
done
if [[ -n $reference ]]; then
    bash scripts/python.sh scripts/verify_navigation.py "$comparison" --out "$out/summary.csv" "$out" "${reference_files[@]}"
    if [[ $comparison == --matched-pairs ]]; then
        bash scripts/python.sh scripts/plot_long_comparison.py "$out/summary.csv" --out "$out/comparison.png"
    fi
else
    bash scripts/python.sh scripts/verify_navigation.py --paired --out "$out/summary.csv" "$out"
    bash scripts/python.sh scripts/plot_long_comparison.py "$out/summary.csv" --out "$out/comparison.png"
fi

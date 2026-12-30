#!/usr/bin/env bash
# A fresh process for each Tk/CUDA test suite keeps their resources independent.
set -euo pipefail
cd "$(dirname "$0")/.."
export MUJOCO_GL=osmesa
for suite in gui_layout gui_maps; do
    xvfb-run -a -s "-screen 0 1440x900x24 -nolisten tcp" \
        bash scripts/python.sh -m "go2_gs_image_nav.tests.$suite" -v
done

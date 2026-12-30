#!/usr/bin/env bash
# This is the only launcher mode with a writable dependency volume.
set -euo pipefail
cd "$(dirname "$0")/.."
if bash scripts/python.sh -c 'import gsplat, cv2, mujoco, torch; assert gsplat.__version__ == "1.4.0"' 2>/dev/null; then
    bash scripts/python.sh scripts/warm_renderer.py
else
    bash scripts/setup.sh
fi
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check
if [[ ! -f .deps/.setup-ok ]]; then touch .deps/.setup-ok; fi

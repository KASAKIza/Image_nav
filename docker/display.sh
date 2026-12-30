#!/usr/bin/env bash
set -euo pipefail
if [[ ! -f .deps/.setup-ok ]]; then
    echo "Run scripts/run_go2_docker.ps1 setup before the first launch." >&2
    exit 1
fi
if [[ -z ${DISPLAY:-} ]]; then
    exec xvfb-run -a -s "-screen 0 1440x900x24 -nolisten tcp" bash "$0" "$@"
fi
openbox >/tmp/openbox.log 2>&1 &
x11vnc -display "$DISPLAY" -localhost -rfbport 5900 -forever -shared -nopw -xkb -noxdamage >/tmp/vnc.log 2>&1 &
websockify --web /usr/share/novnc 6080 127.0.0.1:5900 >/tmp/display.log 2>&1 &
(
    xdotool search --sync --onlyvisible --name "Go2" >/dev/null
    wmctrl -r "Go2" -b add,maximized_vert,maximized_horz
) &
exec bash scripts/run_go2_sim.sh "$@"

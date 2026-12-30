"""Opt-in physical regression of the editor's coordinate/photo and strategy switches."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
from go2_gs_image_nav.goal import load_goal
from go2_gs_image_nav.gsnav.evaluate_layouts import _simulate
from go2_gs_image_nav.gsnav.layout import Layout
from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.gsnav.strategy import NavigationOptions, PLANNERS, STRATEGIES
from go2_gs_image_nav.scripts.verify_navigation import main as verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=9101, type=int)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must be a new directory")
    args.out.mkdir(parents=True)
    cv2.setNumThreads(1)
    root = DEFAULT_CONFIG.parent.parent
    layout = Layout.load(root/"config/layouts/corridor_slalom.json")
    base = Session(load_config(), 0, seed=args.seed, layout=layout)
    # Like the editor, match the real image once and keep its exact target
    # fixed across changes. Every run starts with a fresh physical state.
    photo = base.resolve_photo(*load_goal(root/"assets/examples/long_far_end/goal.png"))
    failures = []
    for source, goal, match in (("coordinates", layout, None), ("photo", replace(layout, goal=photo.xy), photo)):
        for planner in PLANNERS:
            for mode in STRATEGIES:
                options = NavigationOptions(mode, planner)
                session = base.reconfigure(goal, options, photo=match)
                case = args.out/f"{source}-{planner}-{mode}"
                case.mkdir()
                _, result = _simulate(session, case, 40., record=False)
                print(json.dumps(dict(case=case.name, status=result["status"], elapsed_s=result["elapsed_s"],
                                      actual_remaining_m=result["actual_remaining_m"], reason=result["reason"]),
                                 ensure_ascii=False), flush=True)
                if result["status"] != "reached":
                    failures.append(case.name)
                del session
    verify([str(args.out), "--out", str(args.out/"summary.csv")])
    if failures:
        print("Failed trials:", *failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

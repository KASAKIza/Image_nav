"""Compare layouts on one prepared map, optionally driving the simulated Go2."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..configuration import DEFAULT_CONFIG, load_config
from ..navigation_map import NavigationMap
from .diagnostics import Trace, json_value
from .layout import Layout
from .layout_navigation import Plan
from .map_selection import COURSE_MAPS, prepare_course_map
from .route_view import comparison


def _baseline(grid, layout):
    """Time the original single-route planner on exactly the same inflated map."""
    from ..visual_route import ExternalRoutePlanner
    start = perf_counter()
    planner = ExternalRoutePlanner(grid)
    built = perf_counter()
    try:
        route = planner.path(layout.start[:2], layout.goal)
    except ValueError:
        route = None
    end = perf_counter()
    return dict(baseline_build_ms=round((built-start)*1000, 3),
                baseline_query_ms=round((end-built)*1000, 3),
                baseline_length_m=None if route is None else
                round(float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum()), 3))


def _simulate(session, case, max_seconds, record):
    from .live_sim import drive
    with (case / "trace.jsonl").open("x", encoding="utf-8") as stream:
        trace = Trace(stream)
        layout = session.layout.to_dict()
        trace.write("invocation", config=session.config, seed=session.seed, layout=layout,
                    max_seconds=max_seconds)
        trace.attach(session, layout, session.seed, 0)
        session.diagnostics = trace
        trace.capture()
        trace.goal()
        try:
            return drive(session, max_seconds, record=case / "demo.avi" if record else None)
        finally:
            session.diagnostics = session.navigator.guide.on_refresh = None


def evaluate(config, paths, out, *, simulate=False, seed=9101, max_seconds=90.,
             record=False, all_routes=False, compare=False):
    simulate = simulate or record or all_routes
    if simulate:
        import cv2
        from .live_sim import Session
        cv2.setNumThreads(1)
    else:
        base = NavigationMap.load(Path(config["prepared"]) / "navigation.npz")
    safety = config["gsnav"]["safety"]
    scene = None
    rows = []
    for path in paths:
        layout = Layout.load(path)
        if simulate:
            session = Session(config, 0, seed=seed, layout=layout, reuse=scene)
            scene = session.scene
            base, grid, boxes = scene.base_map, scene.map, scene.boxes
            plan = session.navigator.initial_plan
        else:
            grid, boxes = layout.apply(base, safety)
            plan = Plan.build(grid, layout.start, layout.goal, safety)
        common = dict(case=path.stem, seed=seed if simulate else None,
                      original_line_clear=base.line_clear(layout.start[:2], layout.goal),
                      line_clear=plan.line_clear, candidates=len(plan.routes),
                      planning_ms=round(plan.planning_ms, 3))
        if compare:
            common.update(_baseline(grid, layout))
        for index in range(max(1, len(plan.routes)) if all_routes else 1):
            case = out / path.stem
            if all_routes and plan.routes:
                case /= f"route-{index+1}"
            case.mkdir(parents=True)
            if simulate:
                if index:
                    session.reset()
                session.navigator.selected = index
                result = _simulate(session, case, max_seconds, record)
                measured = session.trace
            else:
                result = dict(status="planned" if plan.routes else "unreachable", **plan.metrics())
                measured = []
            comparison(grid, layout, boxes, plan, index, measured).save(case / "routes.png")
            result = {**common, **result}
            result.update(map=Path(config["prepared"]).name, layout=layout.to_dict(), boxes_xy=boxes,
                          initial_plan=plan.metrics(index), paths=[r.points for r in plan.routes],
                          trace=measured)
            (case / "result.json").write_text(json.dumps(result, default=json_value, indent=2,
                                                ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
            route = plan.routes[index] if plan.routes else None
            row = dict(common, status=result["status"], route=index+1 if route else None,
                       length_m=round(route.length_m, 3) if route else None,
                       clearance_m=round(route.clearance_m, 3) if route else None)
            for key in ("travelled_m", "elapsed_s", "actual_remaining_m", "contact", "fallen", "replans"):
                value = result.get(key)
                row[key] = round(value, 5) if isinstance(value, (float, np.floating)) else value
            row["reason"] = result.get("reason") or plan.reason
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    with (out / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layouts", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new directory for comparison artifacts")
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    maps.add_argument("--course-map", choices=COURSE_MAPS, help="prepare and use a course scan")
    parser.add_argument("--seed", type=int, default=9101)
    parser.add_argument("--max-seconds", type=float, default=90.)
    parser.add_argument("--simulate", action="store_true", help="execute each selected route in MuJoCo")
    parser.add_argument("--compare", action="store_true", help="measure original planner build, query and length")
    parser.add_argument("--all-routes", action="store_true", help="simulate every candidate with the same seed")
    parser.add_argument("--record", action="store_true", help="record third-person simulation and route overlay")
    args = parser.parse_args(argv)
    if len(set(p.stem for p in args.layouts)) != len(args.layouts):
        parser.error("layout filenames must have unique stems")
    if not np.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error("--max-seconds must be finite and positive")
    if args.out.exists():
        parser.error("--out must be a new directory")
    try:
        config = prepare_course_map(args.course_map) if args.course_map else args.config
        rows = evaluate(load_config(config), args.layouts, args.out, simulate=args.simulate,
                        seed=args.seed, max_seconds=args.max_seconds, record=args.record,
                        all_routes=args.all_routes, compare=args.compare)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return int(any(r["status"] in ("failed", "unreachable") for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())

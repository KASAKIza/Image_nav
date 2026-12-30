"""Compare corridor plans from explicit map points or a fresh first-frame measurement."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import label

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
from go2_gs_image_nav.gsnav.candidates import _different, plan_routes
from go2_gs_image_nav.gsnav.layout import Layout
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.scripts.box_trials import DEPTHS, ROUTE_FIELDS, WIDTH, XS, YS


ROOT = Path(__file__).resolve().parents[1]
CORRIDOR_BOX = ROOT / "config/layouts/corridor_box.json"
FIELDS = ["case", "start_mode", "origin_x", "origin_y", "origin_yaw", "x", "y", "width", "depth", "routes", "status", "reason",
          "connected", "line_clear", "apply_ms", "plan_ms", "total_ms",
          "unrefined_routes", "unrefined_ms"]
FIELDS += [f"{name}_{index}" for index in range(1, 4) for name in ROUTE_FIELDS]


def _safety(config):
    gsnav = config.get("gsnav")
    if not isinstance(gsnav, dict):
        raise ValueError("config gsnav must be an object")
    safety = gsnav.get("safety")
    if not isinstance(safety, dict):
        raise ValueError("config gsnav.safety must be an object")
    half = safety.get("body_half_size_m")
    if (not isinstance(half, (list, tuple)) or len(half) != 2 or
            not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) and v > 0 for v in half)):
        raise ValueError("safety body_half_size_m must be two finite positive numbers")
    margin = safety.get("margin_m")
    if (not isinstance(margin, (int, float)) or isinstance(margin, bool)
            or not math.isfinite(margin) or margin < 0):
        raise ValueError("safety margin_m must be finite and non-negative")
    return safety


def _base_layout(path):
    layout = Layout.load(path)
    if len(layout.obstacles) != 1:
        raise ValueError("corridor_box must define exactly one obstacle")
    if not math.isclose(layout.obstacles[0][2], WIDTH, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"corridor_box obstacle width must be {WIDTH}")
    return layout


def _validate_routes(routes, start, goal):
    if not 1 <= len(routes) <= 3:
        raise ValueError("planner returned an invalid route count")
    previous = -math.inf
    for route in routes:
        points = np.asarray(route.points, float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                or not np.isfinite(points).all()):
            raise ValueError("route points must be finite 2-D coordinates")
        if (not np.allclose(points[0], start[:2], rtol=0, atol=1e-6)
                or not np.allclose(points[-1], goal, rtol=0, atol=1e-6)):
            raise ValueError("route endpoints do not match layout start and goal")
        values = tuple(float(getattr(route, name)) for name in ROUTE_FIELDS)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("route score, length, clearance and turn must be finite")
        if values[0] < previous:
            raise ValueError("routes are not ordered by ascending score")
        previous = values[0]
    for first in range(len(routes)):
        for second in range(first + 1, len(routes)):
            if not _different(routes[first].points, routes[second].points):
                raise ValueError("returned routes are not pairwise different")


def sweep(base, layout, safety, *, compare=False, localize=None):
    rows = []
    for x in XS:
        for y in YS:
            for depth in DEPTHS:
                candidate = _layout(layout, x, y, depth)
                row = {name: "" for name in FIELDS}
                row.update(case=f"box_{len(rows)+1:03}", x=x, y=y, width=WIDTH, depth=depth, routes=0,
                           status="failed", reason="")
                began = perf_counter()
                try:
                    grid, _ = candidate.apply(base, safety)
                except ValueError as exc:
                    row["reason"] = str(exc) or "layout apply failed"
                    rows.append(row)
                    continue
                applied = perf_counter()
                row["apply_ms"] = round((applied - began) * 1000, 3)
                row["start_mode"] = "map_preview" if localize is None else "visual"
                try:
                    origin = candidate.start if localize is None else localize(candidate)
                except ValueError as exc:
                    row.update(status="unlocalized", reason=str(exc))
                    rows.append(row)
                    continue
                row["origin_x"], row["origin_y"], row["origin_yaw"] = origin
                row["line_clear"] = grid.line_clear(origin[:2], candidate.goal)
                # Independent four-neighbour test. The planner permits a diagonal
                # only when both adjacent orthogonal cells are open.
                components, _ = label(grid.free)
                ids = components[tuple(grid.cells([origin[:2], candidate.goal]).T)]
                row["connected"] = bool(ids[0] and ids[0] == ids[1])
                if compare:
                    before = perf_counter()
                    try:
                        original = plan_routes(grid, origin, candidate.goal, safety, refine=False)
                    except ValueError:
                        original = []
                    row["unrefined_ms"] = round((perf_counter()-before)*1000, 3)
                    row["unrefined_routes"] = len(original)
                before = perf_counter()
                try:
                    routes = plan_routes(grid, origin, candidate.goal, safety)
                except ValueError as exc:
                    row["plan_ms"] = round((perf_counter() - before) * 1000, 3)
                    row["total_ms"] = round(row["apply_ms"] + row["plan_ms"], 3)
                    row["status"] = "no_safe_route" if row["connected"] else "disconnected"
                    row["reason"] = str(exc) or "route planning failed"
                    rows.append(row)
                    continue
                row["plan_ms"] = round((perf_counter() - before) * 1000, 3)
                if not row["connected"] or (compare and len(routes) < len(original)):
                    raise ValueError(f"inconsistent route count at {row['case']}")
                _validate_routes(routes, origin, candidate.goal)
                row.update(status="planned", reason="", routes=len(routes),
                           total_ms=round(row["apply_ms"] + row["plan_ms"], 3))
                for index, route in enumerate(routes, 1):
                    for name in ROUTE_FIELDS:
                        row[f"{name}_{index}"] = float(getattr(route, name))
                rows.append(row)
    return rows


def _layout(base, x, y, depth):
    return Layout(base.start, base.goal, ((x, y, WIDTH, depth),), base.look_at)


def _write(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new CSV file to create")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--layouts", type=Path, help="export all variants to a new folder, grouped by status")
    parser.add_argument("--visual-seed", type=int, help="measure the start through the onboard camera for each layout")
    parser.add_argument("--compare", action="store_true", help="also run the original multi-route search without refinement")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must be a new file")
    if args.layouts is not None and args.layouts.exists():
        parser.error("--layouts must be a new directory")
    try:
        config = load_config(args.config)
        safety = _safety(config)
        layout = _base_layout(CORRIDOR_BOX)
        base = NavigationMap.load(Path(config["prepared"]) / "navigation.npz")
        layout.apply(base, safety)
        def locate(candidate):
            from go2_gs_image_nav.gsnav.live_sim import Session
            nonlocal scene
            run = Session(config, 0, seed=args.visual_seed, layout=candidate, reuse=scene, defer_goal=True)
            scene = run.scene
            return run.localize_start()

        scene = None
        rows = sweep(base, layout, safety, compare=args.compare,
                     localize=locate if args.visual_seed is not None else None)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        _write(args.out, rows)
        if args.layouts is not None:
            for row in rows:
                folder = args.layouts / row["status"]
                folder.mkdir(parents=True, exist_ok=True)
                variant = _layout(layout, row["x"], row["y"], row["depth"])
                with (folder / f"{row['case']}.json").open("x", encoding="utf-8") as stream:
                    json.dump(variant.to_dict(), stream, indent=2)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    counts = Counter(row["routes"] for row in rows)
    failures = Counter(row["reason"] for row in rows if row["routes"] == 0)
    summary = {"route_counts": {str(k): counts.get(k, 0) for k in range(4)},
               "failures": dict(sorted(failures.items()))}
    if args.compare:
        summary["unrefined_counts"] = dict(Counter(str(r["unrefined_routes"]) or "skipped" for r in rows))
    print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
    return int(any(row["status"] not in ("planned", "disconnected")
                   or row["routes"] in (1, 2) for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())

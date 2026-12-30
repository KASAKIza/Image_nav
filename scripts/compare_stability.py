"""Compare body tilt, route tracking and localisation over paired Go2 runs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from .verify_navigation import check_pairs, read_trial
else:
    from verify_navigation import check_pairs, read_trial


def route_distance(xy, path):
    """Euclidean distance to a polyline, including segment interiors and endpoints."""
    if not path:
        raise ValueError("missing active route")
    x, y = xy
    ax, ay = path[0]
    best = (x-ax)**2 + (y-ay)**2
    for bx, by in path[1:]:
        dx, dy = bx-ax, by-ay
        length2 = dx*dx + dy*dy
        if length2:
            u, v = x-ax, y-ay
            t = (u*dx + v*dy)/length2
            if t < 0:
                t = 0.
            elif t > 1:
                t = 1.
            squared = (u-t*dx)**2 + (v-t*dy)**2
            if squared < best:
                best = squared
        ax, ay = bx, by
    return math.sqrt(best)


def samples(path):
    """Use plan changes at their logged step, even if written after that pose."""
    previous = None
    length = 0.
    poses, plans = [], {}
    with path.open(encoding="utf-8") as stream:
        for event in map(json.loads, stream):
            if event["event"] == "capture" and previous is None:
                previous = event["true_at_capture"][:2]
            if event["event"] == "plan":
                selected = event["route"]
                if "paths" in event and selected != event["paths"][event["selected"]-1]:
                    raise ValueError("selected route differs from logged path")
                plans[event.get("step", 0)] = selected
            if event["event"] == "layout_change":
                raise ValueError("expected paired runs without layout edits")
            if event["event"] == "tick":
                xy = event["true"][:2]
                length += math.dist(previous, xy)
                error = math.dist(event["estimated"][:2], xy)
                poses.append((event["step"], xy, length, event["tilt_deg"], error))
                previous = xy
    if not poses:
        raise ValueError(f"no motion samples in {path.name}")
    points = []
    route = plans.get(0)
    for step, xy, length, tilt, error in poses:
        route = plans.get(step, route)
        points.append((length, tilt, route_distance(xy, route), error))
    return points


def compare_windows(first, second):
    """Include each tick up to and including the common time or distance."""
    limit = min(len(first), len(second))
    metres = min(first[-1][0], second[-1][0])
    record = dict(shared_ticks=limit, shared_m=metres)
    for label, values in (("temporal", first), ("recovery", second)):
        prefix = [point for point in values if point[0] <= metres]
        if not prefix:
            raise ValueError("no shared travel interval")
        record[f"{label}_distance_ticks"] = len(prefix)
        for mode, window in (("full", values), ("time", values[:limit]), ("distance", prefix)):
            record[f"{label}_{mode}_rms_deg"] = math.sqrt(mean(p[1]**2 for p in window))
            if len(window[0]) == 4:
                record[f"{label}_{mode}_mean_route_m"] = mean(p[2] for p in window)
                record[f"{label}_{mode}_mean_position_m"] = mean(p[3] for p in window)
    return record


def paired_windows(baseline, matched):
    """Read temporal records from the original comparison, plus the slower recovery group."""
    grouped = {}
    checked = []
    for folder, policy in ((baseline, "temporal"), (matched, "recovery")):
        for path in sorted(folder.rglob("*.jsonl")):
            row = read_trial(path)
            if row["strategy"] != policy:
                if policy == "temporal" and row["strategy"] == "recovery":
                    continue  # The original comparison also includes the 1.0 m/s runs.
                raise ValueError(f"unexpected strategy in {path.name}")
            checked.append(row)
            key = (row["scene"], row["seed"], row["task_seed"], row["policy_seed"], row["goal_sha256"])
            group = grouped.setdefault(key, {})
            if policy in group:
                raise ValueError(f"duplicate {policy} sample for {key[:2]}")
            group[policy] = path
    check_pairs(checked, matched=True)
    rows = []
    for (scene, seed, task, policy, photo), paths in grouped.items():
        data = compare_windows(samples(paths["temporal"]), samples(paths["recovery"]))
        rows.append(dict(scene=scene, seed=seed, task_seed=task, policy_seed=policy, goal_sha256=photo, **data))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="comparison containing the original temporal trials")
    parser.add_argument("matched", type=Path, help="matching 0.35 m/s recovery trials")
    parser.add_argument("--out", type=Path, required=True, help="new CSV file")
    args = parser.parse_args(argv)
    try:
        rows = paired_windows(args.baseline, args.matched)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    for mode in ("full", "time", "distance"):
        first = [row[f"temporal_{mode}_rms_deg"] for row in rows]
        second = [row[f"recovery_{mode}_rms_deg"] for row in rows]
        lower = sum(b < a for a, b in zip(first, second))
        print(f"{mode}: {mean(first):.4f} vs {mean(second):.4f} degrees RMS, {lower}/{len(rows)} lower")
        for key in ("mean_route_m", "mean_position_m"):
            a = [r[f"temporal_{mode}_{key}"] for r in rows]
            b = [r[f"recovery_{mode}_{key}"] for r in rows]
            lower = sum(y < x for x, y in zip(a, b))
            print(f"{mode} {key}: {mean(a):.5f} vs {mean(b):.5f} m, {lower}/{len(rows)} lower")


if __name__ == "__main__":
    main()

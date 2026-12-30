"""Reproduce and audit the corridor box trials. Checking existing logs uses only Python."""
import csv
from itertools import product
import json
import math
from pathlib import Path

XS = (-6.4, -5.6, -4.8, -4.0, -3.2)
YS = (-3.45, -3.25, -3.05, -2.85, -2.65)
DEPTHS = (.4, .6, .8, 1.0)
WIDTH = .5
ROUTE_FIELDS = ("score", "length_m", "clearance_m", "turn_rad")


def layout_key(path):
    key = path.stem
    if key == "trace":
        parent = path.parent
        if parent.name.startswith("route-"):
            parent = parent.parent
        key = parent.name
    return key


def join_sweep(path, cases):
    """Link the sweep to matching physical runs by case, geometry and route ID."""
    with path.open(encoding="utf-8-sig") as stream:
        layouts = list(csv.DictReader(stream))
    if not layouts or len(layouts) != len({r["case"] for r in layouts}):
        raise ValueError("expected a sweep with unique case names")
    if set(cases) != {r["case"] for r in layouts}:
        raise ValueError("provide every sweep layout, including all disconnected trials")
    if len({float(row["width"]) for row in layouts}) != 1:
        raise ValueError("all sweep boxes must have the same width")
    conditions = ("scene", "seed", "start_x", "start_y", "yaw", "goal_x", "goal_y",
                  "strategy", "planner", "start_mode", "source", "command_cap_mps")
    if len({tuple(t["stats"][k] for k in conditions) for runs in cases.values() for _, t in runs}) != 1:
        raise ValueError("all sweep runs must use the same scene, task and controls")
    result = []
    seen = set()
    for row in layouts:
        key = row["case"]
        box = [float(row[k]) for k in ("x", "y", "width", "depth")]
        position = (box[0], box[1], box[3])
        blind = row.get("status") == "unlocalized"
        if position in seen or (not blind and not row.get("unrefined_routes")):
            raise ValueError(f"{key}: need distinct positions and a sweep with --compare")
        seen.add(position)
        count = int(row["routes"])
        before = int(row["unrefined_routes"]) if row["unrefined_routes"] else None
        connected = None if blind else row["connected"] == "True"
        valid = (not row["connected"] and before is None) if blind else (
            row["connected"] in ("True", "False") and before in range(4))
        if not valid or count not in range(4) or (count and not connected):
            raise ValueError(f"{key}: inconsistent route count or connectivity")
        if row.get("start_mode") != "visual":
            raise ValueError(f"{key}: use --visual-seed for a sweep of physical runs")
        trials = cases[key]
        expected = list(range(1, count+1)) if count else [0]
        if sorted(t["stats"]["selected"] or 0 for _, t in trials) != expected:
            raise ValueError(f"{key}: missing or duplicated route selections")
        indices = []
        for index, item in sorted(trials, key=lambda pair: pair[1]["stats"]["selected"] or 0):
            record = item["stats"]
            for field in ("origin_x", "origin_y", "origin_yaw"):
                if blind and not row[field] and record[field] is None:
                    continue
                if blind or record[field] is None or not math.isclose(record[field], float(row[field]), abs_tol=1e-7):
                    raise ValueError(f"{key}: visual origin differs from the sweep")
            if (json.loads(record["boxes"]) != [box] or record["changes"] or record["candidates"] != count
                    or (not count and record["ticks"] != 0)):
                raise ValueError(f"{key}: recorded obstacles or candidates differ from the sweep")
            if blind and (record["status"] != "failed" or not str(record["reason"]).startswith("起点视觉定位失败")):
                raise ValueError(f"{key}: expected a rejected visual start")
            if count:
                for field in ROUTE_FIELDS:
                    reference = float(row[f"{field}_{record['selected']}"])
                    if not math.isclose(record[field], reference, rel_tol=1e-7, abs_tol=1e-7):
                        raise ValueError(f"{key}: {field} differs from the sweep")
            indices.append(index)
        result.append(dict(case=key, box=box, before=before, after=count, connected=connected, trials=indices))
    return result


def audit(root, seed, read_trial):
    """Check the full grid against independent physical logs, including every refusal."""
    reference = json.loads((Path(__file__).resolve().parents[1]/"config/layouts/corridor_box.json")
                           .read_text(encoding="utf-8"))
    groups = {}
    arrivals, refused, unlocalized = [], 0, 0
    for index, path in enumerate(sorted(root.rglob("*.jsonl"))):
        case = layout_key(path)
        row = read_trial(path)
        if (row["scene"] != "test2_corridor" or row["seed"] != seed
                or row["source"] != "coordinates" or row["strategy"] != "geometric"
                or row["planner"] != "multi" or row["start_mode"] != "visual"
                or [row["start_x"], row["start_y"], row["yaw"]] != reference["start"]
                or [row["goal_x"], row["goal_y"]] != reference["goal"]
                or row["arrival_radius_m"] != .22 or row["contact"] or row["fallen"]):
            raise ValueError(f"{path}: task, settings or safety mismatch")
        groups.setdefault(case, []).append((index, {"stats": row}))
    records = join_sweep(root/"sweep.csv", groups)
    expected = {f"box_{i:03}": [x, y, WIDTH, depth]
                for i, (x, y, depth) in enumerate(product(XS, YS, DEPTHS), start=1)}
    if {r["case"]: r["box"] for r in records} != expected:
        raise ValueError("missing or changed layout in the 100-case sweep")
    for item in records:
        name = item["case"]
        for _, run in groups[name]:
            row = run["stats"]
            if item["connected"] is None:
                unlocalized += 1
            elif item["connected"]:
                if (item["after"] != 3 or row["status"] != "reached"
                        or row["final_speed_mps"] >= .02 or row["replans"]):
                    raise ValueError(f"{name}: missing route, changed path or did not arrive and settle")
                arrivals.append(row["actual_remaining_m"])
            else:
                if row["status"] != "failed" or "不连通" not in row["reason"]:
                    raise ValueError(f"{name}: expected explicit refusal without motion")
                refused += 1
    print(f"100 layouts. {len(arrivals)} arrivals on {len(arrivals)//3} connected layouts, "
          f"{refused} disconnected and {unlocalized} unlocalized without motion. No contacts or falls.")
    if arrivals:
        print(f"Mean/max final error {sum(arrivals)/len(arrivals):.4f}/{max(arrivals):.4f} m.")
    if refused > 12 or len(arrivals) > 264:
        raise ValueError("connectivity changed in the reference corridor")
    return not unlocalized


def simulate(root, seed, run):
    """Bound the memory of the physical sweep by restarting every 22 layouts."""
    layouts, routes, closed = root/"layouts", root/"routes", root/"blocked"
    csv_file = root/"sweep.csv"
    run("generate", ["scripts/check_layout_sweep.py", "--compare", "--visual-seed", seed,
                     "--layouts", layouts, "--out", csv_file], outcome=True)
    planned = sorted((layouts/"planned").glob("*.json"))
    stopped = sorted((layouts/"disconnected").glob("*.json")) + sorted((layouts/"unlocalized").glob("*.json"))
    if not planned or not stopped or len(planned) + len(stopped) != 100:
        raise ValueError("unexpected reference layout counts; check sweep.csv before simulating")
    cli = ["-m", "go2_gs_image_nav.gsnav.cli", "layouts", "--seed", seed, "--max-seconds", 55]
    for offset in range(0, len(planned), 22):
        label = f"part-{offset//22}"
        run(label, [*cli, "--all-routes", "--compare", "--out", routes/label,
                    *planned[offset:offset+22]], outcome=True)
    run("blocked", [*cli, "--simulate", "--out", closed, *stopped], outcome=True)
    verify = ["scripts/verify_navigation.py", "--clearance"]
    run("verify", [*verify, "--three-routes", "--out", routes/"verified.csv", routes])
    run("refusals", [*verify, "--out", closed/"verified.csv", closed])
    run("replay", ["scripts/export_replay.py", "--sweep", csv_file, "--out", root/"replay.html",
                   "--group", "走廊摆箱", routes, "--group", "走廊摆箱", closed])

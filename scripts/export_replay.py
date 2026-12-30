"""Export verified navigation traces into one self-contained, offline replay."""
import argparse
import base64
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image

from go2_gs_image_nav.gsnav.footprint_metrics import _base
from go2_gs_image_nav.gsnav.layout import rasterize
from go2_gs_image_nav.gsnav.route_view import grid_image
from go2_gs_image_nav.scripts.box_trials import join_sweep, layout_key
from go2_gs_image_nav.scripts.validate_scenarios import LAYOUT, SCENES, SHIFTS, shifted_layouts
from go2_gs_image_nav.scripts.verify_navigation import read_trial

NAMES = {"test2_corridor": "原走廊", "classroom": "曹西501", "atrium": "中庭11", "corridor": "走廊11"}
LAYOUTS = {"corridor_clear": "无新增障碍", "corridor_box": "单箱绕行", "corridor_slalom": "双箱绕障",
           "corridor_drawn": "交互布局", "corridor_west": "西侧门", "corridor_narrow": "窄道",
           "corridor_wall": "迎面遮挡", "corridor_wall_visible": "可见走廊 · 封路", "classroom_aisle": "教室过道", "atrium_box": "中庭绕箱",
           "long_corridor": "长走廊", "add-box": "途中加箱", "add-slalom": "途中加双箱",
           "add-wall": "途中封路", "case0": "课程基线"}


def _map(grid, name):
    out = BytesIO()
    grid_image(grid).save(out, format="PNG")
    return dict(name=NAMES.get(name, name), origin=grid.origin.tolist(), shape=list(grid.free.shape),
                step=grid.config.resolution_m, png=base64.b64encode(out.getvalue()).decode("ascii"))


def _title(path):
    key = layout_key(path)
    if re.fullmatch(r"box_\d+", key):
        return f"箱体布局 {key[4:]}"
    moved = re.fullmatch(r"(classroom|atrium|corridor)_move_([1-8])", key)
    if moved:
        dx, dy = SHIFTS[int(moved[2])-1]
        return f"移箱 {moved[2]} · X {dx:+d} cm，Y {dy:+d} cm"
    task = re.sub(r"-\d+(?:-r[1-3])?$", "", key)
    tasks = {"west": "西侧过门", "north": "北侧走廊", "short": "室内短程", "classroom": "教室长程",
             "atrium": "中庭正向", "atrium_reverse": "中庭反向", "case_0": "随机任务 0",
             "boxes": "中庭双箱", "boxes_2": "中庭双箱", "boxes_3": "中庭双箱",
             "imagebox": "中庭双箱 · 照片", "added": "中庭途中加双箱", "example_doorway": "门口",
             "example_humanoid": "人形模型", "example_long_far_end": "走廊远端", "example_long_lower_hall": "下层走廊"}
    if task in tasks:
        return tasks[task]
    if re.fullmatch(r"photo_(classroom|atrium|corridor)_[12]", task):
        return "远端照片 0" + task[-1]
    if re.fullmatch(r"(west|atrium)-\d+-(recovery|temporal)", key):
        return "西侧过门" if key.startswith("west-") else "中庭长程"
    if re.fullmatch(r"(classroom|atrium|corridor)-0[12]-(geometric|recovery|temporal)", key):
        return "远端照片 " + key.split("-")[1]
    if re.fullmatch(r"(photo|coordinates)-(multi|single)-\w+", key):
        return "双箱 · " + ("照片终点" if key.startswith("photo-") else "坐标终点")
    return LAYOUTS.get(key, key)


def _snapshots(path):
    """Include only explicitly requested, co-located simulator PNGs."""
    name = "snapshots.png" if path.name == "trace.jsonl" else path.stem + ".png"
    image = path.with_name(name)
    if not image.is_file():
        return None
    data = image.read_bytes()
    with Image.open(BytesIO(data), formats=("PNG",)) as frame:
        frame.verify()
    return base64.b64encode(data).decode("ascii")


def _row(pose, estimate=None, command=None, tilt=None):
    return [round(v, 5) if v is not None else None
            for v in [*pose, *(estimate if estimate is not None else [None]*3),
                      *(command if command is not None else [0., 0.]), tilt]]


def _obstacles(grid, step, boxes):
    """Pack the exact cells lost to box inflation as horizontal runs."""
    if not boxes:
        return [step, [], []]
    updated, bounds = rasterize(grid, boxes)
    padding = grid.free & ~updated.free
    changes = np.diff(np.pad(padding.T, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    y, start = np.nonzero(changes == 1)
    _, end = np.nonzero(changes == -1)
    return [step, bounds.round(5).tolist(), np.column_stack((start, y, end-start)).tolist()]


def _trial(path, group, maps):
    metrics = read_trial(path, clearance=True)
    name = metrics["scene"]
    states, plans, edits, actions = [], [], [], []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            kind, at = event["event"], event.get("step", 0)
            if kind == "invocation":
                config = event["config"]
                grid = _base(config["prepared"])
                if name not in maps:
                    maps[name] = _map(grid, name)
                boxes = (event.get("layout") or {}).get("obstacles", [])
                edits.append(_obstacles(grid, 0, boxes))
            elif kind == "goal":
                body_goal = event["body_goal_xy"]
            elif kind == "capture" and not states:
                states.append(_row(event["true_at_capture"], event.get("estimated_at_capture")))
            elif kind == "visual" and at == 0 and event["decision"] == "accepted":
                states[0] = _row(event["true_at_capture"], event["estimated_after"])
            elif kind == "tick":
                states.append(_row(event["true"], event["estimated"], event["command"], event["tilt_deg"]))
            elif kind == "motion":
                pair = [event["mode"], event["depth_state"]]
                if not actions or actions[-1][1:] != pair:
                    actions.append([at, *pair])
            elif kind == "layout_change":
                edits.append(_obstacles(grid, at, event["layout"]["obstacles"]))
                if not event["plan"]["candidates"]:
                    plans.append(dict(at=at, trigger="obstacle_change", paths=[], **event["plan"]))
            elif kind == "plan":
                paths = [np.asarray(p).round(5).tolist() for p in event["paths"]]
                if not np.array_equal(np.asarray(event["route"]), event["paths"][event["selected"]-1]):
                    raise ValueError(f"{path}: selected path differs from recorded plan")
                plans.append(dict(at=at, paths=paths, **{key: event[key] for key in (
                    "trigger", "candidates", "selected", "planning_ms", "line_clear", "planning_error")}))
    if len(states) != metrics["ticks"]+1:
        raise ValueError(f"{path}: missing poses")
    if not plans:
        plans.append(dict(at=0, trigger="layout", candidates=[], selected=None, paths=[],
                          planning_ms=metrics["planning_ms"], planning_error=metrics["reason"], line_clear=False))
    return dict(title=_title(path), group=group, stats=metrics, track=states, plans=plans,
                body_goal=body_goal, edits=edits, actions=actions,
                half=config["gsnav"]["safety"]["body_half_size_m"])


def repeated_sweep(path, cases):
    """Validate each complete trial grid separately, then join by layout."""
    by_seed = {}
    settings = ("scene", "start_x", "start_y", "yaw", "goal_x", "goal_y", "strategy",
                "planner", "start_mode", "source", "command_cap_mps", "control_hz",
                "max_seconds", "arrival_radius_m", "gpu", "mujoco", "torch")
    controls = set()
    for name, records in cases.items():
        for index, item in records:
            row = item["stats"]
            controls.add(tuple(row.get(k) for k in settings))
            by_seed.setdefault(row["seed"], {}).setdefault(name, []).append((index, item))
    if len(controls) != 1:
        raise ValueError("repeat the same task and controls across all seeds")
    combined = []
    for seed in sorted(by_seed):
        rows = join_sweep(path, by_seed[seed])
        if not combined:
            combined = rows
        else:
            # join_sweep follows the CSV order and validates every case.
            for row, other in zip(combined, rows, strict=True):
                row["trials"].extend(other["trials"])
    return combined


def shift_grid(cases):
    """Pair measured routes by box offset, optionally including the original centre."""
    expected = {}
    include_center = any(name in cases for _, _, (name,) in SCENES[1:])
    for scene, _, (name,) in SCENES[1:]:
        if include_center:
            original = json.loads((LAYOUT/f"{name}.json").read_text(encoding="utf-8"))
            expected[name] = scene, (0, 0), original
        for (case, layout), shift in zip(shifted_layouts(scene, name), SHIFTS, strict=True):
            expected[case] = scene, shift, layout
    if set(cases) != set(expected):
        raise ValueError("provide all eight shifts per map and either all or no centre layouts")
    seeds = sorted({trial["stats"]["seed"] for runs in cases.values() for _, trial in runs})
    settings = ("strategy", "planner", "start_mode", "source", "command_cap_mps", "control_hz",
                "max_seconds", "arrival_radius_m", "gpu", "mujoco", "torch")
    controls, items = set(), []
    for case, (scene, shift, layout) in expected.items():
        indices = {}
        for i, trial in cases[case]:
            row = trial["stats"]
            key = row["seed"], row["selected"]
            controls.add(tuple(row[k] for k in settings))
            if (row["scene"] != scene or [row["start_x"], row["start_y"], row["yaw"]] != layout["start"]
                    or [row["goal_x"], row["goal_y"]] != layout["goal"]
                    or json.loads(row["boxes"]) != layout["obstacles"] or row["changes"]
                    or row["candidates"] != 3 or key in indices):
                raise ValueError(f"{case}: wrong layout, changed obstacles or duplicate route")
            indices[key] = i
        slots = [(seed, rank) for seed in seeds for rank in (1, 2, 3)]
        if set(indices) != set(slots) or len(controls) != 1:
            raise ValueError(f"{case}: require all three routes at the same seeds and settings")
        items.append(dict(case=case, scene=scene, shift=shift, box=layout["obstacles"][0],
                          after=3, trials=[indices[key] for key in slots]))
    return items


def physics_index(source):
    """Tie the independent 200 Hz pass to the exact JSONL, regardless of folder."""
    rows = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row.get("sha256", "")
            if not re.fullmatch("[a-f0-9]{64}", key) or key in rows:
                raise ValueError(f"{source}: invalid or duplicate SHA-256")
            if not row.get("aabb_body"):
                raise ValueError(f"{source}: run the physics check with --bounds")
            rows[key] = row
    if not rows:
        raise ValueError(f"{source}: no physics results")
    return rows


def physics_for(path, metrics, index):
    row = index.get(hashlib.sha256(path.read_bytes()).hexdigest())
    if row is None:
        raise ValueError(f"{path}: no matching physics check")
    try:
        hz, count = float(row["physics_hz"]), int(row["physics_steps"])
        step, gap = int(row["aabb_physics_step"]), float(row["aabb_min_m"])
        padding = float(row["physics_padding_m"])
        coarse = float(row["control_padding_m"])
        matches = (row["logged_status"] == metrics["status"]
                   and all(row[key] == str(metrics[key]) for key in ("contact", "fallen", "changes", "ticks"))
                   and float(row["control_hz"]) == metrics["control_hz"]
                   and math.isclose(coarse, metrics["min_body_padding_m"], abs_tol=1e-8)
                   and math.isfinite(padding) and padding <= coarse + 1e-9
                   and math.isfinite(gap) and gap >= 0 and row["aabb_body"]
                   and math.isfinite(hz) and hz >= metrics["control_hz"] > 0
                   and count == math.floor(metrics["ticks"] * hz / metrics["control_hz"] + 1e-8)
                   and 0 <= step <= count)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: invalid physics table") from exc
    if not matches:
        raise ValueError(f"{path}: inconsistent physics result")
    return dict(hz=hz, step=step, gap=gap, body=row["aabb_body"], geom=row["aabb_geom"], padding=padding)


def encode(data):
    # Log names and error messages are text, even when they contain HTML.
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, nargs=2, action="append", metavar=("NAME", "FILE_OR_DIR"),
                        help="add a named JSONL or directory, repeat for more groups")
    parser.add_argument("--prior", nargs=2, action="append", default=[], metavar=("NAME", "FILE_OR_DIR"),
                        help="label older recordings in a named group for before/after comparisons")
    parser.add_argument("--out", type=Path, required=True, help="new offline HTML file")
    parser.add_argument("--physics-csv", type=Path, help="attach the matching physics --bounds results")
    frames = parser.add_mutually_exclusive_group()
    frames.add_argument("--snapshots", action="store_true",
                        help="include corresponding snapshots.png or <trace-stem>.png files, if present")
    frames.add_argument("--tightest-snapshots", action="store_true",
                        help="include only the run with the least body padding per grid cell")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--sweep", type=Path, help="add a clickable layout grid from the matching --compare CSV")
    grid.add_argument("--shifts", action="store_true", help="show measured clearances by map and box offset")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("choose a new output file")
    if args.tightest_snapshots and not (args.sweep or args.shifts):
        parser.error("--tightest-snapshots requires a layout grid")
    versions = {name for name, _ in args.prior}
    if not versions.issubset({name for name, _ in args.group}) or (args.prior and (args.sweep or args.shifts)):
        parser.error("use --prior with a matching --group outside the sweep grid")
    physics = physics_index(args.physics_csv) if args.physics_csv else None
    maps, trials, seen, cases, sources = {}, [], set(), {}, []
    for batch, (name, src) in enumerate(args.group + args.prior):
        source = Path(src)
        paths = sorted(source.rglob("*.jsonl")) if source.is_dir() else [source]
        if not paths or not all(p.is_file() for p in paths):
            parser.error(f"missing traces under {source}")
        for path in paths:
            if path.resolve() in seen:
                parser.error(f"duplicate trace {path}")
            seen.add(path.resolve())
            item = _trial(path, name, maps)
            if physics is not None:
                item["physics"] = physics_for(path, item["stats"], physics)
            if name in versions:
                item["version"] = "调整前" if batch >= len(args.group) else "调整后"
                item["title"] = f"{item['title']} · {item['version']}"
            if args.snapshots:
                item["snapshots"] = _snapshots(path)
            if args.sweep or args.shifts:
                cases.setdefault(layout_key(path), []).append((len(trials), item))
            trials.append(item)
            sources.append(path)
    if args.sweep and (len({item["group"] for item in trials}) != 1 or len(maps) != 1):
        parser.error("use one group name and one scene for all sweep recordings")
    sweep = repeated_sweep(args.sweep, cases) if args.sweep else []
    if args.shifts:
        if len({item["group"] for item in trials}) != 1:
            parser.error("use one group name for the three maps")
        sweep = shift_grid(cases)
    if args.tightest_snapshots:
        for cell in sweep:
            if cell["after"]:
                index = min(cell["trials"], key=lambda i: trials[i]["stats"]["min_body_padding_m"])
                trials[index]["snapshots"] = _snapshots(sources[index])
    html = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(html.replace("{{TRIAL_DATA}}", encode(dict(maps=maps, trials=trials, sweep=sweep))))
    print(f"{len(trials)} verified trials on {len(maps)} maps saved to {args.out}")


if __name__ == "__main__":
    main()

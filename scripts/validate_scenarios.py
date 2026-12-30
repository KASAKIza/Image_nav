"""Run four-map Go2 acceptance checks, or audit existing JSONL without a GPU."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import box_trials
    from .verify_navigation import read_trial
else:
    import box_trials
    from verify_navigation import read_trial


ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT/"config"/"layouts"
INDOOR = ("corridor_slalom", "corridor_narrow", "corridor_west",
          "corridor_clear", "corridor_box", "corridor_drawn")
SCENES = (("indoor", None, INDOOR),
          ("classroom", "曹西501", ("classroom_aisle",)),
          ("atrium", "中庭11", ("atrium_box",)),
          ("corridor", "走廊11", ("long_corridor",)))
CLOSED = ("corridor_wall", "corridor_wall_visible")
UPDATES = (("box", 4.), ("slalom", 1.6), ("wall", 4.))
SHIFTS = tuple((x, y) for x in (-20, 0, 20) for y in (-20, 0, 20) if x or y)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shifted_layouts(folder, name):
    """Move just the first box on a fixed course map, in centimetres."""
    layout = json.loads((LAYOUT/f"{name}.json").read_text(encoding="utf-8"))
    first, *others = layout["obstacles"]
    for i, (dx, dy) in enumerate(SHIFTS, 1):
        moved = [round(first[0]+dx/100, 5), round(first[1]+dy/100, 5), *first[2:]]
        yield f"{folder}_move_{i}", dict(layout, obstacles=[moved, *others])


def checks(root, *, shifts=False):
    """Yield every expected recording exactly once, including negative controls."""
    if shifts:
        for folder, _, (name,) in SCENES[1:]:
            for case, layout in shifted_layouts(folder, name):
                for index in range(1, 4):
                    path = root/folder/case/f"route-{index}"/"trace.jsonl"
                    yield path, name, index, None, layout
        return
    for folder, _, names in SCENES:
        for name in names:
            for index in range(1, 4):
                yield root/folder/name/f"route-{index}"/"trace.jsonl", name, index, None, None
    for name in CLOSED:
        yield root/"indoor"/name/"trace.jsonl", name, None, None, None
    for name, when in UPDATES:
        yield root/"dynamic"/f"add-{name}.jsonl", "corridor_"+name, None, when, None


def check_trial(path, name, index, when, seed, layout=None):
    row = read_trial(path)
    if layout is None:
        layout = json.loads((LAYOUT/f"{name}.json").read_text(encoding="utf-8"))
    scene = next((folder for folder, _, names in SCENES if name in names), "indoor")
    require(row["scene"] == ("test2_corridor" if scene == "indoor" else scene), "wrong scene")
    require(row["seed"] == seed and row["planner"] == "multi" and row["strategy"] == "geometric"
            and row["start_mode"] == "visual" and row["source"] == "coordinates", "unexpected settings")
    require([row["start_x"], row["start_y"], row["yaw"]] == layout["start"]
            and [row["goal_x"], row["goal_y"]] == layout["goal"]
            and json.loads(row["boxes"]) == layout["obstacles"], "layout does not match the input")
    require(row["arrival_radius_m"] == .22 and not row["contact"] and not row["fallen"],
            "contact, fall or changed goal tolerance")
    blocked = name in CLOSED
    if blocked:
        require(row["status"] == "failed", "closed map did not stop the robot")
        if row["localized"]:
            require("不连通" in row["reason"], "localized but failed to identify a closed map")
        else:
            require(name == "corridor_wall" and when is None and row["reason"].startswith("起点视觉定位失败"),
                    "unexplained localization failure or missing view of the corridor")
    else:
        require(row["status"] == "reached", row["reason"] or "did not reach goal")
        require(row["final_speed_mps"] < .02, "robot was still moving at the end")
    if when is None:
        require(row["changes"] == 0 and row["selected"] == index, "wrong route or unexpected edit")
        if blocked:
            require(row["ticks"] == row["candidates"] == 0, "robot moved on a closed map")
        else:
            require(row["candidates"] == 3, "missing initial routes")
    else:
        require(row["changes"] == 1 and row["replans"] >= 1, "missing obstacle change or replan")
        with path.open(encoding="utf-8") as stream:
            events = [e for e in map(json.loads, stream) if e["event"] in ("invocation", "plan", "layout_change")]
        change = next(e for e in events if e["event"] == "layout_change")
        require(not events[0]["layout"]["obstacles"] and change["layout"]["obstacles"] == layout["obstacles"],
                "incorrect initial or replacement obstacles")
        require(change["previous_path_clear"] is False and math.isclose(change["at_s"], when)
                and len(change["plan"]["candidates"]) == (0 if blocked else 3),
                "unexpected change time, blockage or replacement route count")
        if not blocked:
            require(any(e["event"] == "plan" and e["trigger"] == "obstacle_change"
                        and e["step"] == change["step"] for e in events),
                    "replacement plan was not activated")
        if blocked:
            require(math.isclose(row["elapsed_s"]-when, 1.) and row["final_speed_mps"] < .02,
                    "robot did not settle after the road closed")
    return row


def audit(root, seed, *, shifts=False):
    expected = list(checks(root, shifts=shifts))
    recorded = set(root.rglob("*.jsonl"))
    require(recorded == {path for path, *_ in expected}, "missing or extra traces in scenario directory")
    rows = []
    for path, name, index, when, layout in expected:
        try:
            rows.append(check_trial(path, name, index, when, seed, layout))
        except (ValueError, OSError, KeyError, TypeError, StopIteration) as error:
            raise ValueError(f"{path}: {error}") from error
    if shifts:
        print(f"PASS: {len(rows)} arrivals in {len(rows)//3} shifted layouts. No contacts or falls.")
        return
    print(f"PASS: {len(rows)} recordings. 27 static arrivals, 2 arrivals after replanning, "
          "2 refusals before startup, 1 safe stop after closure. No contacts or falls.")


def simulate(root, seed, *, boxes=False, shifts=False):
    root.mkdir(parents=True)

    def run(label, args, *, outcome=False):
        print(label, flush=True)
        with (root/f"{label}.log").open("x", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT,
                                    stdout=log, stderr=subprocess.STDOUT)
        # The simulation CLI uses 1 for navigation failure, including correct
        # refusals. Read the complete physical results before accepting a run.
        require(result.returncode == 0 or (outcome and result.returncode == 1),
                f"command failed, inspect {root/label}.log")

    if boxes:
        return box_trials.simulate(root, seed, run)
    connected, groups = [], []
    if shifts:
        inputs = root/"layouts"
        inputs.mkdir()
        for folder, scene, (name,) in SCENES[1:]:
            paths = []
            for case, layout in shifted_layouts(folder, name):
                path = inputs/f"{case}.json"
                path.write_text(json.dumps(layout, indent=2)+"\n", encoding="utf-8")
                paths.append(path)
            run(folder, ["-m", "go2_gs_image_nav.gsnav.cli", "layouts", "--seed", seed,
                         "--course-map", scene, "--all-routes", "--compare", "--snapshots",
                         "--out", root/folder, *paths], outcome=True)
            groups.extend(["--group", "三图移箱", root/folder])
        run("triples", ["scripts/verify_navigation.py", "--three-routes", "--clearance",
                        "--out", root/"triples.csv", root])
        run("replay", ["scripts/export_replay.py", "--tightest-snapshots", "--shifts",
                       "--out", root/"replay.html", *groups])
        return
    for folder, scene, names in SCENES:
        options = ["--course-map", scene] if scene else []
        paths = [LAYOUT/f"{name}.json" for name in names]
        if not scene:
            paths.extend(LAYOUT/f"{name}.json" for name in CLOSED)
        run(folder, ["-m", "go2_gs_image_nav.gsnav.cli", "layouts", "--seed", seed, *options,
                     "--all-routes", "--compare", "--snapshots", "--out", root/folder, *paths], outcome=True)
        for name in names:
            connected.append(root/folder/name)
            groups.extend(["--group", "静态布局 · 三条路线", root/folder/name])
    for name, when in UPDATES:
        dest = root/"dynamic"/f"add-{name}"
        run(f"add-{name}", ["-m", "go2_gs_image_nav.gsnav.live_sim", "--headless", "--seed", seed,
                            "--layout", LAYOUT/"corridor_clear.json", "--change-at", when,
                            LAYOUT/f"corridor_{name}.json", "--diagnostics", dest.with_suffix(".jsonl"),
                            "--snapshots", dest.with_suffix(".png")], outcome=True)
    groups.extend(["--group", "途中修改障碍", root/"dynamic"])
    for name in CLOSED:
        groups.extend(["--group", "出发前封路", root/"indoor"/name])
    run("verify", ["scripts/verify_navigation.py", "--clearance", "--out", root/"verified.csv", root])
    run("replay", ["scripts/export_replay.py", "--snapshots", "--out", root/"replay.html", *groups])
    run("triples", ["scripts/verify_navigation.py", "--three-routes", "--clearance", "--out",
                    root/"triples.csv", *connected])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="create a new directory and run all scenarios")
    mode.add_argument("--review", type=Path, help="check existing recordings, standard library only")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--boxes", action="store_true", help="100 obstacle layouts instead of four maps")
    suite.add_argument("--shifts", action="store_true", help="move one box in eight directions on three maps")
    parser.add_argument("--seed", type=int, default=9101)
    args = parser.parse_args(argv)
    root = (args.out or args.review).resolve()
    try:
        require(args.seed >= 0, "choose a non-negative seed")
        if args.out:
            require(not root.exists(), "choose a new output directory")
            simulate(root, args.seed, boxes=args.boxes, shifts=args.shifts)
        if args.boxes:
            return int(not box_trials.audit(root, args.seed, read_trial))
        else:
            audit(root, args.seed, shifts=args.shifts)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

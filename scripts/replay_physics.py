"""Run logged commands through the Go2 gait and MuJoCo again, without a renderer.

Compare every control pose and safety flag and measure the rectangular footprint
at the physics rate. This checks motion given the commands, not perception.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from go2_gs_image_nav.gsnav.footprint_metrics import _base, minimum_padding
from go2_gs_image_nav.gsnav.layout import rasterize
from go2_gs_image_nav.gsnav.quadruped import Go2Plant


def check(condition, message):
    if not condition:
        raise ValueError(message)


def physics_count(tick, hz, dt):
    # The plant retains fractional steps between 30 Hz control updates.
    return math.floor((tick / hz + 1e-10) / dt)


def integrated_pose(plant):
    # mj_step updates qpos after computing xmat/xpos and detecting contacts.
    # Include the last integrated base pose even if there is no next step.
    x, y, _, w, a, b, c = plant.data.qpos[:7]
    return (x, y, math.atan2(2 * (w*c + a*b), 1 - 2 * (b*b + c*c)))


def check_sample(plant, row, pairs):
    # The logged names are the union over one full control interval.
    contacts = [[plant.model.geom(i).name, plant.model.geom(j).name] for i, j in sorted(pairs)]
    tick = row["step"]
    check(contacts == row["obstacle_contacts"], f"contact pair mismatch at tick {tick}")
    check(plant.contact == row["contact_ever"] and plant.fallen == row["fallen"],
          f"contact or fall mismatch at tick {tick}")
    up = plant.data.xmat[plant.base_id, 8]
    tilt = math.degrees(math.acos(max(-1., min(1., up))))
    check(math.isclose(tilt, row["tilt_deg"], abs_tol=1e-7), f"tilt mismatch at tick {tick}")
    check(np.allclose(plant.twist, row["body_twist"], atol=1e-8, rtol=0), f"twist mismatch at tick {tick}")


def replay(path, *, bounds=False):
    observer = None
    if bounds:
        from go2_gs_image_nav.gsnav.collision_bounds import CollisionBounds
        observer = CollisionBounds()
    raw = path.read_bytes()
    events = iter(map(json.loads, raw.splitlines()))
    initial, session = next(events, {}), next(events, {})
    check(initial.get("event") == "invocation" and session.get("event") == "session", "missing setup")
    config = initial["config"]
    hz = float(config["rates"]["control_hz"])
    base = _base(config["prepared"])
    layout = initial.get("layout") or {}
    grid = rasterize(base, layout.get("obstacles", ()))[0] if layout.get("obstacles") else base
    plant = Go2Plant(grid, session["initial_pose"])
    plant.initialise()
    plant.obstacle_contacts = set()
    nav = config["gsnav"]
    if nav.get("adaptive_speed"):
        plant.controller.forward_limit = nav.get("speed_cap", 1.)
    half = nav["safety"]["body_half_size_m"]
    dt = plant.model.opt.timestep
    check(0 < hz <= 1 / dt, "invalid control frequency")
    ticks = steps = changes = 0
    first = result = None
    control, physics = [plant.xyyaw], [plant.xyyaw]
    max_error = max_angle = 0.
    coarse = dense = math.inf

    def measure():
        if observer is not None:
            observer.integrated(plant, steps)
        last = integrated_pose(plant)
        return (minimum_padding(grid, control, half)[0],
                minimum_padding(grid, physics + [last], half)[0])

    for row in events:
        check(result is None, "unexpected data after final state")
        kind = row["event"]
        if kind == "capture" and first is None:
            first = row["true_at_capture"]
            if "contact_ever" in row:
                check((plant.contact, plant.fallen) == (row["contact_ever"], row["fallen"]),
                      "initial contact or fall mismatch")
            check(not ticks and np.allclose(first, plant.xyyaw, atol=1e-9, rtol=0), "different initial pose")
        elif kind == "layout_change":
            check(row["step"] == ticks, "unexpected obstacle update time")
            a, b = measure()
            coarse, dense = min(coarse, a), min(dense, b)
            layout = row["layout"]
            grid = rasterize(base, layout["obstacles"])[0]
            plant = Go2Plant(grid, layout["start"], previous=plant)
            # Keep the same pre-edit control pose on both sides of the edit.
            control, physics = control[-1:], [control[-1], plant.xyyaw]
            changes += 1
        elif kind == "tick":
            ticks += 1
            check(first is not None and row["step"] == ticks, "missing or unordered control sample")
            check(math.isclose(row["time_s"], ticks / hz, abs_tol=1e-9), "invalid control time")
            end = physics_count(ticks, hz, dt)
            pairs = set()
            for index in range(steps, end):
                plant.step(row["command"], dt)
                if observer is not None:
                    observer.observe(plant, index)
                physics.append(plant.xyyaw)
                pairs.update(plant.obstacle_contacts)
            steps = end
            control.append(physics[-1])
            dx, dy, da = control[-1] - row["true"]
            max_error = max(max_error, math.hypot(dx, dy))
            max_angle = max(max_angle, abs(math.remainder(da, 2*math.pi)))
            check(np.isfinite([dx, dy, da]).all() and max_error < 1e-8 and max_angle < 1e-8,
                  f"pose mismatch at tick {ticks}, {max_error:.9g} m, {max_angle:.9g} rad")
            check_sample(plant, row, pairs)
        elif kind == "result":
            result = row
    check(first is not None and result is not None and result["step"] == ticks, "missing final state")
    check(changes == len(result["layout_changes"]), "layout change count mismatch")
    check(plant.contact == result["contact"] and plant.fallen == result["fallen"], "final flag mismatch")
    a, b = measure()
    coarse, dense = min(coarse, a), min(dense, b)
    check(dense <= coarse + 1e-9, "physics sample set lost a control pose")
    report = dict(sha256=hashlib.sha256(raw).hexdigest(), ticks=ticks, physics_steps=steps,
                  control_hz=hz, physics_hz=1/dt, changes=changes, logged_status=result["status"],
                  contact=plant.contact, fallen=plant.fallen, max_position_delta_m=max_error,
                  max_heading_delta_rad=max_angle, control_padding_m=coarse,
                  physics_padding_m=dense, planning_margin_m=nav["safety"]["margin_m"])
    if observer is not None:
        keys = ("aabb_min_m", "aabb_physics_step", "aabb_body", "aabb_geom", "aabb_obstacle")
        report.update(zip(keys, observer.nearest or (None,)*len(keys)))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="recording files or folders")
    parser.add_argument("--out", required=True, type=Path, help="new CSV path")
    parser.add_argument("--bounds", action="store_true", help="also check 3D collision shape bounds")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("use a new output file")
    files = []
    for path in args.paths:
        entries = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
        if not entries or any(not f.is_file() or f.suffix != ".jsonl" for f in entries):
            parser.error(f"expected JSONL files in {path}")
        files.extend(entries)
    if len({f.resolve() for f in files}) != len(files):
        parser.error("duplicate recording")
    rows = []
    for path in files:
        try:
            row = replay(path, bounds=args.bounds)
        except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
            parser.error(f"{path}: {exc}")
        rows.append(dict(trace=path.as_posix(), **row))
        if len(rows) % 10 == 0:
            print(f"Checked {len(rows)}/{len(files)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Matched {len(rows)} runs, {sum(r['ticks'] for r in rows)} control updates, "
          f"{sum(r['physics_steps'] for r in rows)} physics steps, "
          f"{sum(r['contact'] for r in rows)} runs with contact and {sum(r['fallen'] for r in rows)} falls.")
    print(f"Minimum sampled padding {100*min(r['physics_padding_m'] for r in rows):.4f} cm.")


if __name__ == "__main__":
    main()

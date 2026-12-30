"""Independently check MuJoCo ticks and export one CSV row per complete trial.

This reader uses only the Python standard library. Navigation failures are valid
measurements. Incomplete traces and inconsistent success claims are errors.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _equal(a, b, field):
    _check(math.isfinite(a) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8),
           f"{field}: computed {a}, recorded {b}")


def read_trial(path, *, clearance=False, route_groups=None):
    """Recompute distances, contact, elapsed time and tilt from physical samples."""
    header = {}
    plans = []
    segments = []
    first = previous = last = visual_start = None
    ticks = stalls = changes = visual_updates = 0
    pose_errors = []
    peak = sum_squares = distance = 0.
    yaw_change = steering_change = last_turn = 0.
    previous_yaw = None
    fastest_command = 0.
    contact = fallen = False
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            entry = json.loads(line)
            kind = entry["event"]
            _check("result" not in header, f"event after result at line {line_no}")
            if kind in ("invocation", "session", "goal", "result"):
                _check(kind not in header, f"duplicate {kind}")
                header[kind] = entry
                if kind == "invocation":
                    hz = entry["config"]["rates"]["control_hz"]
                    _check(math.isfinite(hz) and hz > 0, "invalid control rate")
                elif kind == "goal":
                    target = entry["true_camera_xy"] or entry["body_goal_xy"]
            elif kind == "capture" and first is None:
                first = previous = entry["true_at_capture"][:2]
                previous_yaw = entry["true_at_capture"][2]
                contact = entry.get("contact_ever", False)
                fallen = entry.get("fallen", False)
                visual_start = entry.get("estimated_at_capture")
                if clearance:
                    layout = header["invocation"].get("layout") or {}
                    segments.append((0, layout.get("obstacles", []), [entry["true_at_capture"]]))
                _check(entry["step"] == 0, "missing initial capture")
            elif kind == "capture" and entry.get("estimated_at_capture") is not None:
                # Compare at acquisition time, before the current camera correction.
                pose_errors.append(math.dist(entry["estimated_at_capture"][:2], entry["true_at_capture"][:2]))
            elif kind == "visual" and entry["decision"] == "accepted":
                if entry["step"] == 0:
                    visual_start = entry["estimated_after"]
                else:
                    visual_updates += 1
            elif kind == "plan":
                plans.append(entry)
            elif kind == "layout_change":
                changes += 1
                _check(entry["step"] == ticks, "missing sample at obstacle change")
                if clearance:
                    segments.append((ticks, entry["layout"]["obstacles"], [segments[-1][2][-1]]))
            elif kind == "error":
                raise ValueError(entry["reason"])
            elif kind == "tick":
                ticks += 1
                _check(previous is not None and entry["step"] == ticks, f"missing tick {ticks}")
                _check("goal" in header and "invocation" in header, "tick before task definition")
                _equal(ticks/hz, entry["time_s"], f"time at tick {ticks}")
                _equal(math.dist(entry["true"][:2], target), entry["actual_remaining_m"],
                       f"actual distance at tick {ticks}")
                if entry["estimated"] is not None:
                    _equal(math.dist(entry["estimated"][:2], header["goal"]["body_goal_xy"]),
                           entry["estimated_remaining_m"], f"estimated distance at tick {ticks}")
                _check(all(math.isfinite(value) for key in ("true", "command", "body_twist")
                           for value in entry[key]), f"non-finite motion at tick {ticks}")
                last = entry
                if clearance:
                    segments[-1][2].append(entry["true"])
                point = entry["true"][:2]
                distance += math.dist(previous, point)
                previous = point
                yaw = entry["true"][2]
                yaw_change += abs(math.remainder(yaw-previous_yaw, 2*math.pi))
                previous_yaw = yaw
                steering_change += abs(entry["command"][1] - last_turn)
                fastest_command = max(fastest_command, abs(entry["command"][0]))
                last_turn = entry["command"][1]
                tilt = entry["tilt_deg"]
                _check(0 <= tilt <= 180, f"invalid tilt at step {ticks}")
                peak = max(peak, tilt)
                sum_squares += tilt**2
                contact |= entry["contact_ever"] or bool(entry["obstacle_contacts"])
                fallen |= entry["fallen"]
                stalls += int(entry["stalled"])
    _check({"invocation", "session", "goal", "result"} <= header.keys() and first is not None, "incomplete trace")
    session, goal, result = (header[key] for key in ("session", "goal", "result"))
    config = header["invocation"]["config"]
    initial_distance = math.dist(first, target)
    options = config.get("gsnav", {})
    cap = (options.get("speed_cap", 1.) if options.get("adaptive_speed")
           else config.get("robot", {}).get("maximum_speed"))
    if cap is not None:
        _check(fastest_command <= cap + 1e-6, "speed command exceeds configured limit")
    _check(result["step"] == ticks and changes == len(result["layout_changes"]), "event count mismatch")
    _equal(ticks/hz, result["elapsed_s"], "elapsed seconds")
    _equal(distance, result["travelled_m"], "travelled metres")
    _equal(peak, result["peak_tilt_deg"], "peak tilt")
    rms = math.sqrt(sum_squares/ticks) if ticks else 0.
    _equal(rms, result["rms_tilt_deg"], "RMS tilt")
    _check((contact, fallen) == (result["contact"], result["fallen"]), "contact or fall mismatch")
    status = result["status"]
    _check(status in ("reached", "failed"), "non-terminal status")
    radius = config["local_policy"]["stopping_radius_m"]
    _equal(radius, result["arrival_radius_m"], "arrival radius")
    actual = math.dist(previous, target) if ticks else None
    if ticks:
        _equal(actual, result["actual_remaining_m"], "arrival error")
        if last["estimated"] is not None:
            _equal(math.dist(last["estimated"][:2], goal["body_goal_xy"]),
                   result["estimated_remaining_m"], "estimated remaining distance")
    if status == "reached":
        _check(ticks and plans and last["status"] == status and actual <= radius
               and not (contact or fallen or result["reason"]), "invalid arrival")
    else:
        _check(bool(result["reason"]), "failure without a reason")
    plan = plans[0] if plans else result
    candidates = plan["candidates"]
    selected = plan["selected"]
    candidate = next((r for r in candidates if r["id"] == selected), {})
    _check(not candidates or candidate, "invalid route selection")
    _check(session["start_mode"] == "visual" and result["odometry_calibration"] == "none",
           "requires a visual start and unmodified odometry")
    if plans:
        route = plans[0]["route"]
        _check(visual_start is not None and math.dist(visual_start[:2], route[0]) < 1.e-7,
               "first route must start at the visual estimate")
        _equal(sum(map(math.dist, route, route[1:])), candidate["length_m"], "planned metres")
    for key in ("strategy", "planner", "start_mode"):
        _check(result[key] == session[key], f"changed {key}")
    start = session["initial_pose"]
    origin = visual_start if visual_start is not None else (None, None, None)
    margins = {}
    if clearance:
        from go2_gs_image_nav.gsnav.footprint_metrics import sampled_clearance
        margins = sampled_clearance(config, segments)
    row = dict(scene=Path(config["prepared"]).name, seed=session["sensor_seed"],
                task_seed=session["task_seed"], policy_seed=session["policy_seed"],
                max_seconds=header["invocation"].get("max_seconds"), control_hz=hz,
                strategy=session["strategy"], planner=session["planner"], start_mode=session["start_mode"],
                localized=visual_start is not None, calibration=result["odometry_calibration"], source=goal["source"],
                start_x=start[0], start_y=start[1], yaw=start[2], goal_x=target[0], goal_y=target[1],
                origin_x=origin[0], origin_y=origin[1], origin_yaw=origin[2],
                start_error_m=math.dist(first, origin[:2]) if visual_start is not None else None,
                visual_updates=visual_updates, pose_samples=len(pose_errors),
                capture_rmse_m=math.sqrt(sum(x*x for x in pose_errors)/len(pose_errors)) if pose_errors else None,
                goal_sha256=goal["rgb_sha256"], status=status, reason=result["reason"],
                candidates=len(candidates), selected=selected, planning_ms=plan["planning_ms"],
                length_m=candidate.get("length_m"), clearance_m=candidate.get("clearance_m"),
                turn_rad=candidate.get("turn_rad"), score=candidate.get("score"),
                travelled_m=distance, elapsed_s=ticks/hz, estimated_remaining_m=result["estimated_remaining_m"],
                actual_remaining_m=actual, arrival_radius_m=radius, contact=contact, fallen=fallen,
                initial_distance_m=initial_distance,
                progress_fraction=1.-actual/initial_distance if ticks and initial_distance > 1e-6 else None,
                command_cap_mps=cap, max_abs_command_mps=fastest_command,
                peak_tilt_deg=peak if ticks else None, rms_tilt_deg=rms if ticks else None,
                yaw_rad_per_m=yaw_change/distance if distance > 1e-6 else None,
                yaw_command_variation_per_m=steering_change/distance if distance > 1e-6 else None,
                final_speed_mps=math.hypot(*last["body_twist"][:2]) if ticks else None,
                stalled_s=stalls/hz, replans=result["replans"], changes=changes, ticks=ticks,
                gpu=session["gpu"], mujoco=session["mujoco"], torch=session["torch"],
                boxes=json.dumps(result["layout"]["obstacles"], separators=(",", ":")), **margins)
    if route_groups is not None:
        from go2_gs_image_nav.scripts.check_candidate_set import check_record
        check_record(header["invocation"], plan, row, route_groups, visual_start)
    return row


def check_pairs(rows, *, speed=False, photos=False, matched=False):
    """Reject a comparison when one mode is missing or task inputs differ."""
    _check(sum((speed, photos, matched)) <= 1, "choose a single comparison")
    pairs = {}
    source = "photo" if photos else "synthetic_photo"
    for row in rows:
        _check(row["planner"] == "single" and row["start_mode"] == "visual"
               and row["calibration"] == "none" and row["source"] == source and row["goal_sha256"],
               "expected a single-route, camera-initialized photo task")
        key = tuple(row[k] for k in ("scene", "seed", "policy_seed", "task_seed", "max_seconds", "control_hz",
                                     "start_x", "start_y", "yaw", "goal_x", "goal_y", "boxes",
                                     "goal_sha256", "arrival_radius_m", "gpu", "mujoco", "torch"))
        if speed:
            _check(row["strategy"] == "recovery", "a speed pair must use the same recovery controller")
            key += (row["calibration"], row["length_m"])
            pairs.setdefault(key, []).append(float(row["command_cap_mps"]))
        else:
            if matched:
                _check(row.get("command_cap_mps") is not None and float(row["command_cap_mps"]) == .35,
                       "both policies must use the baseline 0.35 m/s cap")
            pairs.setdefault(key, []).append(row["strategy"])
    _check(bool(pairs), "no trials to compare")
    for key, modes in pairs.items():
        expected = [.5, 1.] if speed else ["recovery", "temporal"]
        _check(sorted(modes) == expected, f"unpaired case {key[:2]}: {modes}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="trace files or directories containing JSONL")
    parser.add_argument("--out", required=True, type=Path, help="CSV to create, never overwritten")
    pairs = parser.add_mutually_exclusive_group()
    pairs.add_argument("--paired", action="store_true", help="require paired temporal and recovery runs")
    pairs.add_argument("--matched-pairs", action="store_true",
                       help="require both temporal and recovery to use the baseline 0.35 m/s cap")
    pairs.add_argument("--photo-pairs", action="store_true",
                       help="require paired temporal and recovery trials using identical external photos")
    pairs.add_argument("--speed-pairs", action="store_true", help="require matching recovery trials at 0.5 and 1 m/s")
    parser.add_argument("--clearance", action="store_true",
                        help="measure sampled body padding using the prepared maps, NumPy and SciPy")
    parser.add_argument("--three-routes", action="store_true",
                        help="check each static coordinate layout has all three distinct, safe routes executed")
    args = parser.parse_args(argv)
    paths = []
    for source in args.inputs:
        files = sorted(source.rglob("*.jsonl")) if source.is_dir() else [source]
        if not files:
            parser.error(f"no traces under {source}")
        paths.extend(files)
    if len({p.resolve() for p in paths}) != len(paths):
        parser.error("duplicate trace paths")
    rows = []
    groups = {} if args.three_routes else None
    for path in paths:
        try:
            row = read_trial(path, clearance=args.clearance, route_groups=groups)
        except (OSError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError) as error:
            parser.error(f"{path}: {error}")
        rows.append(dict(trace=Path(os.path.relpath(path, args.out.parent)).as_posix(), **row))
    if groups is not None:
        from go2_gs_image_nav.scripts.check_candidate_set import check_complete
        try:
            check_complete(groups)
        except ValueError as error:
            parser.error(str(error))
        print(f"Checked all three candidate routes in {len(groups)} layouts")
    if args.paired or args.speed_pairs or args.photo_pairs or args.matched_pairs:
        try:
            check_pairs(rows, speed=args.speed_pairs, photos=args.photo_pairs, matched=args.matched_pairs)
        except ValueError as error:
            parser.error(str(error))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.out.open("x", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0])
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})
    except FileExistsError:
        parser.error(f"already exists: {args.out}")
    for scene, mode, speed in sorted({(r["scene"], r["strategy"], r["command_cap_mps"]) for r in rows}):
        group = [r for r in rows if (r["scene"], r["strategy"], r["command_cap_mps"]) == (scene, mode, speed)]
        errors = [r["actual_remaining_m"] for r in group if r["status"] == "reached"]
        accuracy = f"{mean(errors):.3f} m" if errors else "n/a"
        print(f"{scene} {mode} (cap {speed} m/s): {len(errors)}/{len(group)} reached, "
              f"{sum(r['contact'] for r in group)} contacts, "
              f"{sum(r['fallen'] for r in group)} falls, mean error on arrival {accuracy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

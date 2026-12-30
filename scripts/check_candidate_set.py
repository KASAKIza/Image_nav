"""Independent checks for a static, visual-start, three-route experiment.

Use the positions actually written to the plan, not a new planner run. Resample
segments and in-place rotations, including the initial change of heading. The
instantaneous oriented-rectangle padding uses the same map as the simulation.
"""
from itertools import combinations
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from go2_gs_image_nav.gsnav.footprint_metrics import _base, minimum_padding
from go2_gs_image_nav.gsnav.layout import rasterize


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def swept_samples(path, yaw, half, margin, resolution):
    """Include every vertex, every segment midpoint and all intermediate headings."""
    delta = np.diff(path, axis=0)
    ds = np.linalg.norm(delta, axis=1)
    _require(len(ds) and ds.min() > 1e-9 and ds.max() <= resolution/2 + 1e-8,
             "expected dense, non-duplicate route samples")
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    turns = np.diff(np.r_[yaw, heading])
    turns = np.arctan2(np.sin(turns), np.cos(turns))
    poses = [np.c_[path[:-1], heading], np.c_[path[1:], heading],
             np.c_[path[:-1] + delta/2, heading]]
    radius = np.linalg.norm(np.asarray(half) + margin)
    for i in np.flatnonzero(abs(turns) > 1e-8):
        n = math.ceil(abs(turns[i])*radius/(resolution/4))
        angles = np.linspace(heading[i] - turns[i], heading[i], n+1)
        poses.append(np.c_[np.tile(path[i], (n+1, 1)), angles])
    return np.vstack(poses), float(ds.sum()), float(abs(turns).sum())


def check_geometry(grid, start, goal, safety, candidates, paths):
    """Validate all three scores, clearance margins and both difference thresholds."""
    _require(len(candidates) == len(paths) == 3, "expected three candidates")
    resolution = grid.config.resolution_m
    centers = distance_transform_edt(np.pad(grid.floor & ~grid.obstacles, 1))[1:-1, 1:-1] * resolution
    lines = [np.asarray(p, dtype=float) for p in paths]
    scores, padding = [], []
    for i, (record, path) in enumerate(zip(candidates, lines), 1):
        _require(record["id"] == i and path.ndim == 2 and path.shape[1] == 2
                 and len(path) >= 2 and np.isfinite(path).all(), "invalid route data")
        _require(np.allclose(path[[0, -1]], [start[:2], goal], atol=1e-7, rtol=0.),
                 "route endpoint differs from task")
        cells = grid.cells(path)
        _require((cells >= 0).all() and (cells < grid.free.shape).all()
                 and grid.free[tuple(cells.T)].all(), "route centre outside free space")
        gap = float(centers[tuple(cells.T)].min())
        poses, length, turn = swept_samples(path, start[2], safety["body_half_size_m"],
                                            safety["margin_m"], resolution)
        pad, _ = minimum_padding(grid, poses, safety["body_half_size_m"])
        _require(pad >= safety["margin_m"] - 1e-8, "insufficient planned body padding")
        score = length + .12*turn + .30/gap
        for key, value in zip(("length_m", "clearance_m", "turn_rad", "score"), (length, gap, turn, score)):
            _require(math.isclose(record[key], value, rel_tol=1e-7, abs_tol=1e-7),
                     f"route {i} {key}: computed {value}, recorded {record[key]}")
        scores.append(score)
        padding.append(pad)
    _require(np.all(np.diff(scores) >= -1e-7), "routes not ranked by score")
    peaks, means = [], []
    for a, b in combinations(lines, 2):
        distance = np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]]
        peaks.append(float(distance.max()))
        means.append(float(distance.mean()))
    _require(min(peaks) >= .32 and min(means) >= .08, "insufficient candidate separation")
    return padding, min(peaks), min(means)


def check_record(invocation, plan, row, groups, visual_start):
    _require(row["planner"] == "multi" and row["start_mode"] == "visual" and row["changes"] == 0
             and row["ticks"] > 0 and row["selected"] in (1, 2, 3), "expected a static, visual-start trial")
    task = invocation["layout"]
    _require(task is not None and row["source"] == "coordinates", "expected a coordinate layout")
    key = tuple(row[k] for k in ("scene", "seed", "strategy", "start_x", "start_y", "yaw", "goal_x",
                                  "goal_y", "boxes", "control_hz", "max_seconds", "gpu", "mujoco", "torch"))
    config = invocation["config"]
    inputs = (task, visual_start, config["gsnav"]["safety"], plan["candidates"], plan["paths"])
    _require(plan["route"] == plan["paths"][row["selected"]-1], "wrong selected path")
    if key not in groups:
        grid = rasterize(_base(config["prepared"]), task["obstacles"])[0]
        result = check_geometry(grid, visual_start, task["goal"], *inputs[2:])
        groups[key] = (inputs, result, set())
    previous, (padding, peak, average), seen = groups[key]
    _require(previous == inputs, "candidate set differs across repeats")
    _require(row["selected"] not in seen, "duplicate selected route")
    seen.add(row["selected"])
    row.update(planned_padding_m=padding[row["selected"]-1],
               min_pair_peak_m=peak, min_pair_mean_m=average)


def check_complete(groups):
    _require(bool(groups), "no route sets")
    for key, (_, _, seen) in groups.items():
        _require(seen == {1, 2, 3}, f"missing route for {key[0]}, seed {key[1]}: {sorted(seen)}")

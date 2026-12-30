"""Offline footprint measurements on true MuJoCo samples, independent of navigation."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ..navigation_map import NavigationMap
from .layout import rasterize


def minimum_padding(grid, poses, half_size):
    """Return the minimum uniform rectangle expansion to touch a cell, and its sample.

    Positive values are available space, negative values indicate overlap of
    the nominal rectangle. This is a planar footprint proxy, not mesh contact.
    """
    poses = np.asarray(poses, float)
    half = np.asarray(half_size, float)
    if poses.ndim != 2 or poses.shape[1] != 3 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("expected a non-empty array of finite SE(2) poses")
    if half.shape != (2,) or not np.isfinite(half).all() or min(half) <= 0:
        raise ValueError("invalid body half size")
    step = grid.config.resolution_m
    # A rim of virtual cells represents the outside of the map.
    cells = grid.cells(poses[:, :2])
    if np.any(cells < 0) or np.any(cells >= grid.free.shape):
        raise ValueError("body centre outside map")
    solid = ~np.pad(grid.floor & ~grid.obstacles, 1)
    centers = grid.world(np.argwhere(solid) - 1)
    tree = cKDTree(centers)
    distances, _ = tree.query(poses[:, :2])
    # The nearest cell centre can always be reached with this much padding.
    # Even a corner of the enlarged body cannot touch a cell beyond radius.
    upper = max(0., float(distances.min()) - float(half.min()))
    radius = np.linalg.norm(half + upper) + step/np.sqrt(2.) + 1e-9
    best, index = np.inf, None
    relevant = np.flatnonzero(distances <= radius)
    for offset in range(0, len(relevant), 128):
        ids = relevant[offset:offset+128]
        nearby = tree.query_ball_point(poses[ids, :2], radius)
        samples = np.repeat(ids, [len(n) for n in nearby])
        dx, dy = (centers[np.concatenate(nearby)] - poses[samples, :2]).T
        c, s = np.cos(poses[samples, 2]), np.sin(poses[samples, 2])
        a, b = abs(c), abs(s)
        # Solve all four separating-axis inequalities for extra padding.
        padding = np.maximum.reduce((
            (abs(dx) - step/2 - half[0]*a - half[1]*b)/(a+b),
            (abs(dy) - step/2 - half[0]*b - half[1]*a)/(a+b),
            abs(dx*c + dy*s) - half[0] - step/2*(a+b),
            abs(dy*c - dx*s) - half[1] - step/2*(a+b),
        ))
        k = int(np.argmin(padding))
        if padding[k] < best:
            best, index = float(padding[k]), int(samples[k])
    return best, index


@lru_cache(maxsize=4)
def _base(prepared):
    root = Path(prepared)
    if not (root/"navigation.npz").is_file():
        parent = Path(__file__).resolve().parents[1]
        root = parent / ("assets" if root.name == "test2_corridor" else "runs/new_maps") / root.name
    return NavigationMap.load(root/"navigation.npz")


def sampled_clearance(config, segments):
    """Obstacle edits start a new segment at the same physical pose."""
    grid = _base(config["prepared"])
    safety = config["gsnav"]["safety"]
    best, at = np.inf, None
    for step, boxes, poses in segments:
        updated = rasterize(grid, boxes)[0] if boxes else grid
        value, index = minimum_padding(updated, poses, safety["body_half_size_m"])
        if value < best:
            best, at = value, step + index
    return dict(min_body_padding_m=best, closest_at_s=at/config["rates"]["control_hz"],
                planning_margin_m=safety["margin_m"])

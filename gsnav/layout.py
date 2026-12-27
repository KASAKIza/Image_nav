"""Editable Go2 poses and rectangular obstacles in navigation metres."""
from dataclasses import asdict, dataclass
import json
from numbers import Real
from pathlib import Path

import numpy as np

from ..navigation_map import NavigationMap

BOX_HEIGHT = .8


def _numbers(values, n, name):
    message = f"{name} requires {n} finite numbers"
    if not isinstance(values, (tuple, list)) or len(values) != n or not all(
            isinstance(v, Real) and not isinstance(v, bool) for v in values):
        raise ValueError(message)
    try:
        numbers = tuple(map(float, values))
    except OverflowError as error:
        raise ValueError(message) from error
    if not np.isfinite(numbers).all():
        raise ValueError(message)
    return numbers


@dataclass(frozen=True)
class Layout:
    start: tuple[float, float, float]
    goal: tuple[float, float]
    obstacles: tuple[tuple[float, float, float, float], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "start", _numbers(self.start, 3, "start"))
        object.__setattr__(self, "goal", _numbers(self.goal, 2, "goal"))
        if not isinstance(self.obstacles, (list, tuple)):
            raise ValueError("obstacles must be a list of [x, y, width, depth]")
        boxes = tuple(_numbers(b, 4, "obstacle") for b in self.obstacles)
        if any(min(box[2:]) <= 0 for box in boxes):
            raise ValueError("obstacle dimensions must be positive")
        object.__setattr__(self, "obstacles", boxes)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not {"start", "goal"} <= data.keys() <= {"start", "goal", "obstacles"}:
            raise ValueError("expected start, goal and optional obstacles")
        return cls(**data)

    def to_dict(self):
        return asdict(self)

    def check_update(self, other):
        if (self.start, self.goal) != (other.start, other.goal):
            raise ValueError("途中仅可修改障碍物，起终点或朝向改变时请从起点重跑")

    def apply(self, base, safety):
        occupied = base.obstacles.copy()
        step = base.config.resolution_m
        bounds = []
        for i, (x, y, w, h) in enumerate(self.obstacles, 1):
            center = (np.array([x, y]) - base.origin) / step
            half = np.array([w, h]) / (2 * step)
            # Round outwards, ignoring round-off at an exact grid boundary.
            lo, hi = np.floor(center-half+1e-9), np.ceil(center+half-1e-9)
            if np.any(lo < 0) or np.any(hi > occupied.shape) or np.any(hi <= lo):
                raise ValueError(f"obstacle {i} outside map or too small")
            x0, y0 = lo.astype(int)
            x1, y1 = hi.astype(int)
            occupied[x0:x1, y0:y1] = True
            bounds.append(base.origin + np.stack((lo, hi))*step)
        grid = NavigationMap(base.floor, occupied, base.origin, base.config)
        if not grid.is_free(self.start[:2]) or not poses_clear(grid, [self.start], safety):
            raise ValueError("起点越界，或机身与障碍物、安全区重叠")
        if not grid.is_free(self.goal):
            raise ValueError("终点越界，或落在障碍物、安全区内")
        return grid, np.asarray(bounds, float).reshape(-1, 2, 2)


def poses_clear(grid, poses, safety, padding=0.):
    """Separating-axis test between oriented buffered bodies and occupied/unknown cells."""
    poses = np.asarray(poses, float)
    half = np.asarray(safety["body_half_size_m"]) + safety["margin_m"] + padding
    step = grid.config.resolution_m
    radius = int(np.ceil(np.linalg.norm(half) / step)) + 1
    offsets = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2, -1).T
    for start in range(0, len(poses), 128):
        part = poses[start:start+128]
        cells = grid.cells(part[:, :2])[:, None, :] + offsets
        inside = ((cells >= 0) & (cells < grid.free.shape)).all(axis=2)
        ids = tuple(cells[inside].T)
        inside[inside] = grid.floor[ids] & ~grid.obstacles[ids]
        rows, cols = np.nonzero(~inside)
        if not len(rows):
            continue
        delta = grid.world(cells[rows, cols]) - part[rows, :2]
        yaw = part[rows, 2]
        c, s = np.cos(yaw), np.sin(yaw)
        # Project onto world X/Y and both body axes. Cell half-extents are step/2.
        a, b = abs(c), abs(s)
        dx, dy = delta.T
        extra = step/2 * (a+b)
        if np.any((abs(dx) <= half[0]*a + half[1]*b + step/2) &
                  (abs(dy) <= half[0]*b + half[1]*a + step/2) &
                  (abs(dx*c + dy*s) <= half[0]+extra) &
                  (abs(dy*c - dx*s) <= half[1]+extra)):
            return False
    return True

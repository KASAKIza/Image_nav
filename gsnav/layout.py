"""Editable Go2 poses and rectangular obstacles in navigation metres."""
from dataclasses import asdict, dataclass
import json
import math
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
    look_at: tuple[float, float] | None = None

    def __post_init__(self):
        object.__setattr__(self, "start", _numbers(self.start, 3, "start"))
        object.__setattr__(self, "goal", _numbers(self.goal, 2, "goal"))
        if self.look_at is not None:
            point = _numbers(self.look_at, 2, "look_at")
            if math.dist(point, self.goal) < .01:
                raise ValueError("观察目标与终点重合，请将它们分开或移除观察目标。")
            object.__setattr__(self, "look_at", point)
        if not isinstance(self.obstacles, (list, tuple)):
            raise ValueError("obstacles must be a list of [x, y, width, depth]")
        boxes = tuple(_numbers(b, 4, "obstacle") for b in self.obstacles)
        if any(min(box[2:]) <= 0 for box in boxes):
            raise ValueError("obstacle dimensions must be positive")
        object.__setattr__(self, "obstacles", boxes)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not {"start", "goal"} <= data.keys() <= {
                "start", "goal", "obstacles", "look_at"}:
            raise ValueError("expected start, goal and optional obstacles, look_at")
        return cls(**data)

    def to_dict(self):
        data = asdict(self)
        if self.look_at is None:
            data.pop("look_at")
        return data

    @property
    def preview_pose(self):
        """Only the preview faces this optional landmark. Arrival is still positional."""
        a, b = (self.start, self.goal) if self.look_at is None else (self.goal, self.look_at)
        return (*self.goal, math.atan2(b[1] - a[1], b[0] - a[0]))

    def check_update(self, other):
        if (self.start, self.goal, self.look_at) != (other.start, other.goal, other.look_at):
            raise ValueError("原位重规划仅可修改障碍物，其他改动请选择从起点重跑。")

    def apply(self, base, safety):
        grid, bounds = rasterize(base, self.obstacles)
        self.validate(grid, safety)
        return grid, bounds

    def validate(self, grid, safety):
        if self.look_at is not None and not grid.in_bounds(grid.cells(self.look_at)):
            raise ValueError("观察目标超出地图范围。")
        if not grid.is_free(self.start[:2]) or not poses_clear(grid, [self.start], safety):
            raise ValueError("起点越界，或机身与障碍物、安全区重叠")
        if not grid.is_free(self.goal):
            raise ValueError("终点越界，或落在障碍物、安全区内")


def rasterize(base, boxes):
    """Share snapped box geometry between draft previews, navigation and physics."""
    occupied = base.obstacles.copy()
    step = base.config.resolution_m
    bounds = []
    for i, (x, y, w, h) in enumerate(boxes, 1):
        center = (np.array([x, y]) - base.origin) / step
        half = np.array([w, h]) / (2 * step)
        # Round outwards, ignoring round-off at an exact grid boundary.
        lo, hi = np.floor(center-half+1e-9), np.ceil(center+half-1e-9)
        if np.any(lo < 0) or np.any(hi > occupied.shape) or np.any(hi <= lo):
            raise ValueError(f"第 {i} 个障碍物超出地图范围或尺寸过小。")
        x0, y0 = lo.astype(int)
        x1, y1 = hi.astype(int)
        occupied[x0:x1, y0:y1] = True
        bounds.append(base.origin + np.stack((lo, hi))*step)
    grid = NavigationMap(base.floor, occupied, base.origin, base.config)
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

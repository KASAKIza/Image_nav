"""Transactional edits in world metres. No rendered or simulation state lives here."""
from dataclasses import dataclass, replace
import math

import numpy as np

from .box_edit import corners, edit_box, rect_between
from .layout import Layout


@dataclass(frozen=True)
class Draft:
    start: tuple
    goal: tuple | None = None
    boxes: tuple = ()
    look_at: tuple | None = None
    # Session-local index only. Saved layouts contain the resolved coordinates.
    photo_index: int | None = None

    @classmethod
    def from_layout(cls, layout):
        return cls(layout.start, layout.goal, layout.obstacles, layout.look_at)

    def layout(self):
        if self.goal is None:
            raise ValueError("请在浅色可通行区域放置终点，或选择目标照片。")
        return Layout(self.start, self.goal, self.boxes, self.look_at)

    def points(self):
        yield self.start[:2]
        if self.goal is not None:
            yield self.goal
        if self.look_at is not None:
            yield self.look_at
        for box in self.boxes:
            yield from corners(box)

    def bounds(self):
        """Unsnapped box previews while dragging, even when the draft is incomplete."""
        boxes = np.asarray(self.boxes, float).reshape(-1, 4)
        center, half = boxes[:, :2], boxes[:, 2:] / 2
        return np.stack((center - half, center + half), axis=1)

    def remove(self, key):
        if isinstance(key, int):
            return replace(self, boxes=self.boxes[:key] + self.boxes[key + 1:])
        if key == "goal":
            return replace(self, goal=None, photo_index=None)
        if key == "look_at":
            return replace(self, look_at=None)
        return self


@dataclass(frozen=True)
class Drag:
    """Every motion is relative to the initial press. Only release enters history."""
    before: Draft
    action: str
    anchor: tuple
    index: int | None = None
    corner: int | None = None

    def at(self, xy, moved):
        draft, action = self.before, self.action
        if not moved and action in ("move_start", "move_goal", "move_look_at", "move_box", "resize", "turn"):
            return draft
        if action == "start":
            yaw = math.atan2(xy[1] - self.anchor[1], xy[0] - self.anchor[0]) if moved else draft.start[2]
            return replace(draft, start=(*self.anchor, yaw))
        if action == "turn":
            x, y, yaw = draft.start
            if math.dist((x, y), xy) > .01:
                yaw = math.atan2(xy[1] - y, xy[0] - x)
            return replace(draft, start=(x, y, yaw))
        if action == "box":
            box = rect_between(self.anchor, xy) if moved else (*self.anchor, .5, .5)
            return replace(draft, boxes=draft.boxes + (box,))
        if action in ("resize", "move_box"):
            boxes = list(draft.boxes)
            boxes[self.index] = edit_box(boxes[self.index], self.corner, self.anchor, xy)
            return replace(draft, boxes=tuple(boxes))
        if action.startswith("move_"):
            key = action[5:]
            old = getattr(draft, key)
            point = tuple(o + (b - a) for o, a, b in zip(old, self.anchor, xy))
            if key == "goal":
                return replace(draft, goal=point, photo_index=None)
            return replace(draft, **{key: point + old[2:]})
        if action == "goal":
            return replace(draft, goal=xy, photo_index=None)
        if action == "look_at":
            return replace(draft, look_at=xy)
        raise ValueError(action)


class History:
    def __init__(self, draft):
        self.steps = [draft]
        self.position = 0

    @property
    def current(self):
        return self.steps[self.position]

    def push(self, draft):
        if draft != self.current:
            self.position += 1
            self.steps[self.position:] = [draft]

    def move(self, delta):
        self.position = min(max(self.position + delta, 0), len(self.steps) - 1)
        return self.current

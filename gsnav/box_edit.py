"""Pure geometry for dragging and resizing axis-aligned obstacle boxes."""

import math

Rect = tuple[float, float, float, float]
Point = tuple[float, float]

_BOUNDARY_TOLERANCE = 1e-9


def corners(box: Rect) -> tuple[Point, Point, Point, Point]:
    """Return corners in cyclic order, starting at the lower-left."""
    cx, cy, width, depth = box
    hw, hd = width / 2, depth / 2
    return (
        (cx - hw, cy - hd),
        (cx + hw, cy - hd),
        (cx + hw, cy + hd),
        (cx - hw, cy + hd),
    )


def hit_box(boxes, xy: Point, tolerance: float):
    """Return (box index, corner or None) for the topmost hit, else None.

    Boxes later in the sequence are on top. On a given box, corners within
    tolerance take priority over interior dragging.
    """
    x, y = xy
    for index in range(len(boxes) - 1, -1, -1):
        box_corners = corners(boxes[index])
        nearest = min(range(4), key=lambda i: math.dist(xy, box_corners[i]))
        if math.dist(xy, box_corners[nearest]) <= tolerance:
            return index, nearest

        cx, cy, width, depth = boxes[index]
        if (abs(x - cx) <= width / 2 + _BOUNDARY_TOLERANCE and
                abs(y - cy) <= depth / 2 + _BOUNDARY_TOLERANCE):
            return index, None
    return None


def rect_between(a: Point, b: Point) -> Rect:
    """Build a box from opposite points, normalizing any drag direction."""
    ax, ay = a
    bx, by = b
    return ((ax + bx) / 2, (ay + by) / 2, abs(bx - ax), abs(by - ay))


def edit_box(box: Rect, corner, anchor: Point, xy: Point) -> Rect:
    """Translate or resize a box while preserving the initial mouse offset.

    With corner None the box follows the pointer without changing size.
    Otherwise the grabbed corner follows the pointer while its original
    opposite corner stays fixed; dragging across it flips the box.
    """
    anchor_x, anchor_y = anchor
    x, y = xy
    if corner is None:
        cx, cy, width, depth = box
        return (cx + (x - anchor_x), cy + (y - anchor_y), width, depth)

    box_corners = corners(box)
    fixed = box_corners[(corner + 2) % 4]
    grabbed_x, grabbed_y = box_corners[corner]
    moved = (grabbed_x + (x - anchor_x), grabbed_y + (y - anchor_y))
    return rect_between(moved, fixed)

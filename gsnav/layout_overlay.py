"""Placement handles and landmarks shared by the floor plan and scene camera."""
import math

from .box_edit import corners
from .layout import BOX_HEIGHT
from .route_view import ACTUAL, BOX

START, GOAL, LANDMARK = "#00776c", "#c23750", "#7047ac"
DARK = "#15374b"


def marker(canvas, point, *, landmark=False, selected=False):
    if point is None:
        return
    x, y = point
    color = LANDMARK if landmark else GOAL
    if selected:
        canvas.create_oval(x-13, y-13, x+13, y+13, outline=color, width=2, tags="overlay")
    canvas.create_oval(x-7, y-7, x+7, y+7, fill=color, outline="white", width=2, tags="overlay")
    if landmark:
        canvas.create_oval(x-3, y-3, x+3, y+3, fill="white", outline="", tags="overlay")
        canvas.create_line(x, y-7, x, y-20, fill=color, width=2, tags="overlay")
        canvas.create_polygon(x, y-30, x+8, y-22, x, y-14, x-8, y-22,
                              fill=color, outline="white", tags="overlay")
    else:
        canvas.create_line(x, y-3, x, y-30, fill="white", width=4, tags="overlay")
        canvas.create_line(x, y-3, x, y-30, fill=color, width=2, tags="overlay")
        canvas.create_polygon(x, y-31, x+18, y-25, x, y-19, fill=color, outline="white", tags="overlay")


def _handle(canvas, point, color):
    x, y = point
    canvas.create_rectangle(x-4, y-4, x+4, y+4, fill="white", outline=color, width=2, tags="overlay")


def draw_box(canvas, points, selected, *, solid):
    if None in points:
        return
    canvas.create_polygon(points, fill=BOX if solid else "", outline=DARK if selected else "#8e461b",
                          width=2 if selected else 1, tags="overlay")
    if selected:
        for point in points:
            _handle(canvas, point, DARK)


def arrow_end(start, length=.72):
    x, y, yaw = start
    return x+length*math.cos(yaw), y+length*math.sin(yaw)


def _dog(canvas, view, start, selected):
    x, y = view.pixel(start)
    c, s = math.cos(start[2]), math.sin(start[2])
    scale = max(40, view.scale)

    def point(a, b):
        return x+scale*(a*c-b*s), y-scale*(a*s+b*c)

    def rect(a, b, w, h, color):
        canvas.create_polygon([point(a+i*w, b+j*h) for i, j in ((-1,-1), (1,-1), (1,1), (-1,1))],
                              fill=color, outline="white", width=1, tags="overlay")

    for a in (-.21, .21):
        for b in (-.17, .17):
            rect(a, b, .095, .055, DARK)
    rect(0, 0, .31, .13, START)
    rect(.27, 0, .07, .10, "#12b699")
    tip = view.pixel(arrow_end(start, max(.72, 30/view.scale)))
    canvas.create_line(*point(.31, 0), *tip, arrow="last", width=3, fill=START, tags="overlay")
    if selected:
        _handle(canvas, tip, START)
    canvas.create_text(x, y, text="起", fill="white", font=("sans", 9, "bold"), tags="overlay")
    return tip


def draw_plan(canvas, view, draft, selection, *, trace=()):
    canvas.delete("overlay")
    if draft.goal is not None:
        canvas.create_line(*view.pixel(draft.start), *view.pixel(draft.goal),
                           dash=(5, 4), width=2, fill="#63798a", tags="overlay")
        if draft.look_at is not None:
            canvas.create_line(*view.pixel(draft.goal), *view.pixel(draft.look_at),
                               dash=(4, 3), width=2, fill=LANDMARK, tags="overlay")
    for i, box in enumerate(draft.boxes):
        draw_box(canvas, [view.pixel(p) for p in corners(box)], selection == i, solid=True)
    if draft.goal is not None:
        marker(canvas, view.pixel(draft.goal), selected=selection == "goal")
    if draft.look_at is not None:
        marker(canvas, view.pixel(draft.look_at), landmark=True, selected=selection == "look_at")
    if len(trace) > 1:
        canvas.create_line([view.pixel(p) for p in trace], width=3, fill=ACTUAL, tags="overlay")
        x, y = view.pixel(trace[-1])
        canvas.create_oval(x-6, y-6, x+6, y+6, fill=ACTUAL, outline="white", tags="overlay")
    return _dog(canvas, view, draft.start, selection == "start")


def draw_world(canvas, view, draft, selection, *, show_start=True):
    if draft.goal is not None:
        marker(canvas, view.pixel(draft.goal), selected=selection == "goal")
    if draft.look_at is not None:
        marker(canvas, view.pixel(draft.look_at), landmark=True, selected=selection == "look_at")
    if isinstance(selection, int):
        points = [view.pixel(p, BOX_HEIGHT) for p in corners(draft.boxes[selection])]
        draw_box(canvas, points, True, solid=False)
    if show_start:
        head = view.pixel(arrow_end(draft.start, .36), .34)
        tip = view.pixel(arrow_end(draft.start), .34)
        if head and tip:
            canvas.create_line(*head, *tip, arrow="last", width=3, fill=START, tags="overlay")
            if selection == "start":
                _handle(canvas, tip, START)
            return tip

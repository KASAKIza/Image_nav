"""Summarize a Go2 JSONL trace and draw the observed route over the map."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..navigation_map import NavigationMap


def intervals(rows, field, period):
    spans = []
    for row in rows:
        if not row[field]:
            continue
        time = row["time_s"]
        if spans and time - spans[-1][1] <= period * 1.01:
            spans[-1][1] = time
        else:
            spans.append([time, time])
    return [[round(time, 3) for time in span] for span in spans]


def residual(pose, truth):
    difference = np.asarray(pose) - truth
    return [float(np.linalg.norm(difference[:2])),
            float(abs(np.arctan2(np.sin(difference[2]), np.cos(difference[2]))))]


def summarize(events):
    invocation = next(event for event in events if event["event"] == "invocation")
    ticks = [row for row in events if row["event"] == "tick"]
    period = 1 / invocation["config"]["rates"]["control_hz"]
    contacts = [row for row in ticks if row["obstacle_contacts"]]
    localization = []
    for row in events:
        if row["event"] != "visual":
            continue
        truth = row["true_at_capture"]
        localization.append(dict(
            capture_s=row["capture_time_s"], application_or_query_s=row["time_s"],
            decision=row["decision"], reason=row["reason"], nis=row.get("nis"),
            visual_error_m_rad=residual(row["visual_at_capture"], truth)
            if "visual_at_capture" in row else None,
            prior_error_m_rad=residual(row["estimated_at_capture"], truth)
            if row["estimated_at_capture"] is not None else None,
            quality=row.get("quality")))
    decisions = [row for row in events if row["event"] == "motion"]
    transitions = []
    for row in decisions:
        if not transitions or transitions[-1]["mode"] != row["mode"]:
            transitions.append(row)
    depth_changes = []
    for row in decisions:
        if row.get("depth_state", "off") == "off":
            continue
        if not depth_changes or row["depth_state"] != depth_changes[-1]["depth_state"]:
            depth_changes.append(row)
    return dict(
        depth_transitions=depth_changes,
        motion_transitions=transitions,
        recovery_attempts=max((row["attempts"] for row in decisions), default=0),
        resumed_motion=max((row.get("resumed", 0) for row in decisions), default=0),
        boosted_s=period * sum(row["command"][0] > invocation["config"]["robot"]["maximum_speed"] + 1e-6
                               for row in ticks),
        session=next((row for row in events if row["event"] == "session"), None),
        result=next((row for row in reversed(events) if row["event"] in ("result", "error")), None),
        initial_plan=next((row for row in events if row["event"] == "plan"), None),
        first_contact=contacts[0] if contacts else None,
        contact_intervals_s=intervals(ticks, "obstacle_contacts", period),
        stall_intervals_s=intervals(ticks, "stalled", period),
        subgoal_refreshes=sum(row["event"] == "subgoal" for row in events),
        turn_in_place_s=period * sum(abs(row["command"][0]) < .05
                                     and abs(row["command"][1]) > .2 for row in ticks),
        preferred_forward_s=period * sum(row.get("preferred_forward", False)
                                         and row["command"][0] > 0 for row in ticks),
        localization=localization)


def plot(events, output):
    invocation = next(row for row in events if row["event"] == "invocation")
    grid = NavigationMap.load(Path(invocation["config"]["prepared"]) / "navigation.npz")
    boxes = []
    layout_data = next((row["layout"] for row in reversed(events) if row["event"] == "layout_change"),
                       invocation.get("layout"))
    if layout_data:
        from .layout import Layout
        layout = Layout(**layout_data)
        grid, boxes = layout.apply(grid, invocation["config"]["gsnav"]["safety"])
    pixels = np.full((*grid.free.shape, 3), (32, 41, 53), np.uint8)
    pixels[grid.floor] = (118, 129, 142)
    pixels[grid.free] = (215, 224, 222)
    pixels[grid.obstacles] = (104, 72, 59)
    width, height = grid.free.shape
    scale = max(2, round(1100 / width))
    chart = Image.fromarray(pixels.transpose(1, 0, 2)[::-1]).resize(
        (width * scale, height * scale), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (max(chart.width, 840), chart.height + 60), "white")
    canvas.paste(chart, (0, 0))
    draw = ImageDraw.Draw(canvas)

    def pixel(xy):
        x, y = (np.asarray(xy[:2]) - grid.origin) / grid.config.resolution_m
        return x * scale, (height - y) * scale

    def track(points, color, weight):
        if len(points) > 1:
            draw.line([pixel(p) for p in points], fill=color, width=weight)

    def mark(point, color, radius=3):
        x, y = pixel(point)
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)

    colors = dict(plan="#f18b20", true="#0073d1", estimated="#a137a0",
                  subgoal="#08723e", contact="#f32344")
    ticks = [row for row in events if row["event"] == "tick"]
    if len(boxes):
        colors["box"] = "#de6126"
        for low, high in boxes:
            draw.rectangle([pixel([low[0], high[1]]), pixel([high[0], low[1]])], fill=colors["box"])
    for plan in (row for row in events if row["event"] == "plan"):
        track(plan["route"], colors["plan"], 4)
    track([row["estimated"] for row in ticks if row["estimated"] is not None], colors["estimated"], 3)
    track([row["true"] for row in ticks], colors["true"], 3)
    for row in events:
        if row["event"] == "subgoal":
            target = np.asarray(row["target"])
            yaw = row["heading_rad"]
            track([target, target + .15*np.array([np.cos(yaw), np.sin(yaw)])], colors["subgoal"], 1)
            mark(target, colors["subgoal"], 2)
    for row in ticks:
        if row["obstacle_contacts"]:
            mark(row["true"], colors["contact"], 2)
    if ticks:
        for row, label in ((ticks[0], "Start"), (ticks[-1], "End")):
            x, y = pixel(row["true"])
            draw.text((x+6, y+4), f"{label} {row['time_s']:.1f}s", fill="white",
                      stroke_width=2, stroke_fill="black")
    for index, (key, color) in enumerate(colors.items()):
        x = 14 + index * 135
        draw.rectangle((x, chart.height+15, x+12, chart.height+22), fill=color)
        draw.text((x+18, chart.height+12), key, fill="black")
    draw.text((14, chart.height+35),
              f"Map coordinates: +X right, +Y up. Grid cell: {grid.config.resolution_m:.2f} m.",
              fill="black")
    canvas.save(output)


def plot_timeline(events, summary, output):
    ticks = [row for row in events if row["event"] == "tick"]
    if not ticks:
        return
    visual = summary["localization"]
    duration = ticks[-1]["time_s"]
    peak_xy = max([.25] + [row[field][0] for row in visual
                           for field in ("visual_error_m_rad", "prior_error_m_rad")
                           if row[field] is not None])
    peak_nis = max([12.] + [row["nis"] or 0. for row in visual])
    motion = summary["motion_transitions"]
    depth = summary["depth_transitions"]
    height = 653 if depth else 610 if motion else 465
    image = Image.new("RGB", (1040, height), "white")
    draw = ImageDraw.Draw(image)
    left, right = 72, 1014

    def x(time):
        return left + (right - left) * time / duration

    def panel(top, bottom, maximum, title, minimum=0.):
        draw.text((left, top-19), title, fill="#202935")
        for value in np.linspace(minimum, maximum, 5):
            y = bottom - (bottom-top)*(value-minimum)/(maximum-minimum)
            draw.line((left, y, right, y), fill="#dee3e9")
            draw.text((12, y-6), f"{value:.2g}", fill="#202935")
        return lambda value: bottom - (bottom-top)*(value-minimum)/(maximum-minimum)

    xy = panel(35, 155, peak_xy, "Position error (m) at image capture: blue EKF prediction, green vision")
    nis = panel(196, 316, peak_nis, "NIS at application: red rejected, green accepted, dashed gate 11.345")
    for q in range(left, right, 10):
        draw.line((q, nis(11.345), min(q+5, right), nis(11.345)), fill="#9b2c32")

    def dot(time, y, color):
        px = x(time)
        draw.ellipse((px-3, y-3, px+3, y+3), fill=color)

    for row in visual:
        for field, color in (("prior_error_m_rad", "#0875bf"), ("visual_error_m_rad", "#20834a")):
            if row[field] is not None:
                dot(row["capture_s"], xy(row[field][0]), color)
        if row["nis"] is not None:
            dot(row["application_or_query_s"], nis(row["nis"]),
                "#bc232e" if row["decision"] == "rejected" else "#20834a")
        if row["decision"] == "no_match":
            px = x(row["application_or_query_s"])
            draw.line((px, 400, px, 409), fill="#445166", width=2)
    for label, field, y, color in (
        ("Contact", "contact_intervals_s", 350, "#bc232e"),
        ("Stall", "stall_intervals_s", 377, "#dd7a15"),
        ("No match", None, 404, "#445166"),
    ):
        draw.text((8, y-7), label, fill=color)
        if field is not None:
            for start, end in summary[field]:
                draw.line((x(start), y, max(x(start)+1, x(end)), y), fill=color, width=6)
    for time in np.linspace(0, duration, 7):
        draw.text((x(time)-10, 435), f"{time:.1f}s", fill="#202935")
    if motion:
        speed = panel(496, 557, 1., "Forward command (m/s)   |   teal passage, blue cruise, red stop, purple scan, orange replan, green retry, black blocked, pink reverse, lime detour", -.4)
        palette = dict(reverse="#e56db5", settle="#907767", detour="#7aa320", normal="#cfd7df", passage="#078e92", cruise="#0073d1", stop="#bc232e",
                       scan="#8b45aa", replan="#dd7a15", retry="#21845b", blocked="#171717")
        for row, end in zip(motion, motion[1:] + [{"time_s": duration}]):
            draw.rectangle((x(row["time_s"]), 568, x(end["time_s"]), 581),
                           fill=palette[row["mode"]])
        if len(ticks) > 1:
            draw.line([(x(row["time_s"]), speed(row["command"][0])) for row in ticks],
                      fill="#123d5d", width=2)
    if depth:
        colors = dict(idle="#d7dde3", approach="#154523", clear="#b6debd", obstacle="#e9d784",
                      slow="#ee952a", stop="#bc232e", hold="#9b80ad",
                      pivot="#306ab0", missing="#171717")
        draw.text((left, 596), "Depth: gray idle, green clear, dark green approach, yellow return, orange brake, red stop, purple hold, blue pivot, black missing",
                  fill="#202935")
        for row, end in zip(depth, depth[1:] + [{"time_s": duration}]):
            draw.rectangle((x(row["time_s"]), 618, x(end["time_s"]), 632),
                           fill=colors[row["depth_state"]])
    image.save(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args(argv)
    with args.trace.open(encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    summary = summarize(events)
    args.trace.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if summary["initial_plan"] is not None:
        plot(events, args.trace.with_suffix(".png"))
        plot_timeline(events, summary, args.trace.with_suffix(".timeline.png"))


if __name__ == "__main__":
    main()

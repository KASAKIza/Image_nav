"""Read-only snapshots from the GUI thread, between simulation steps."""
from collections import deque
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .diagnostics import json_value


FAULTS = Path(__file__).resolve().parents[1] / "runs" / "faults"


def nearby_boxes(plant, radius=2.5):
    ids = np.array(sorted(plant.obstacles), dtype=int)
    centers = plant.data.geom_xpos[ids]
    half = plant.model.geom_size[ids]
    # Long walls may have their centre far outside the plot.
    delta = np.maximum(abs(centers[:, :2] - plant.xyyaw[:2]) - half[:, :2], 0.)
    return [dict(id=int(ids[i]), name=plant.model.geom(int(ids[i])).name,
                 center_m=centers[i], half_size_m=half[i])
            for i in np.flatnonzero(np.linalg.norm(delta, axis=1) <= radius)]


def sample(s):
    p, nav, motion = s.plant, s.navigator, s.motion
    contacts = [dict(ids=pair, names=[p.model.geom(i).name for i in pair])
                for pair in sorted(p.obstacle_contacts)]
    guard = None
    if motion is not None:
        guard = dict(mode=motion.mode, depth_state=motion.depth_state,
                     obstacle_m=motion.obstacle_m, clear_m=motion.clear_m,
                     target=motion.target.tolist(), attempts=motion.attempts,
                     resumed=motion.resumed, recovery=motion.escape.stage if motion.escape else None)
    return dict(time_s=s.step_index*s.control_period, status=s.status, frame_id=s.frame.frame_id,
                true_xyyaw=p.xyyaw.tolist(), body_vx_vy_wz=p.twist.tolist(),
                estimated_xyyaw=None if nav.tracker.x is None else nav.tracker.x.tolist(),
                command_vx_wz=s.command.tolist(), obstacle_contacts=contacts, motion=guard)


def local_map(s, boxes, contacts):
    image = Image.new("RGB", (600, 600), "white")
    draw = ImageDraw.Draw(image)
    origin = s.plant.xyyaw[:2]

    def pixel(xy):
        return tuple(np.rint(300 + (np.asarray(xy)[:2]-origin)*[120, -120]).astype(int))

    touched = {i for pair in contacts for i in pair["ids"]}
    for box in boxes:
        c, h = box["center_m"], box["half_size_m"]
        draw.rectangle([pixel(c+[-h[0], h[1], 0]), pixel(c+[h[0], -h[1], 0])],
                       fill="tomato" if box["id"] in touched else "silver")
    for points, color in ((s.navigator.route, "orange"), (s.trace, "royalblue")):
        if points is not None and len(points) > 1:
            draw.line([pixel(x) for x in points], fill=color, width=3)
    for pose, color in ((s.navigator.tracker.x, "purple"), (s.plant.xyyaw, "blue")):
        if pose is not None:
            x, y = pixel(pose)
            draw.ellipse((x-5, y-5, x+5, y+5), fill=color)
            draw.line([(x, y), pixel(pose[:2]+.4*np.array([np.cos(pose[2]), np.sin(pose[2])]))],
                      fill=color, width=4)
    draw.rectangle((0, 0, 600, 21), fill="white")
    draw.text((5, 4), "5 m | +Y up | blue truth | purple EKF | orange route | grey boxes | red contact", fill="black")
    return image


class FaultRecorder:
    def __init__(self, session):
        self.session = session
        if session.plant.obstacle_contacts is None:
            session.plant.obstacle_contacts = set()
        self.history = deque(maxlen=round(5/session.control_period))
        self.epoch = session.epoch

    def record(self):
        if self.epoch != self.session.epoch:
            self.history.clear()
            self.epoch = self.session.epoch
        self.history.append(sample(self.session))

    def save(self, map_name, root=FAULTS):
        s = self.session
        frame, nav = s.frame, s.navigator
        current = sample(s)
        boxes = nearby_boxes(s.plant)
        info = dict(map=map_name, seed=s.seed, epoch=s.epoch, start=s.plant.start,
                    control_period_s=s.control_period, current=current, reason=s.reason,
                    frame_time_s=frame.timestamp-1000., visual_counts=s.visual_counts,
                    visual_issue=s.visual_issue, covariance=nav.tracker.P,
                    goal_marker=s.goal_marker, goal_K=s.goal_K,
                    goal_xy=getattr(nav.goal, "navigation_position_xy", None),
                    route=nav.route, trace=s.trace, nearby_boxes=boxes,
                    history=list(self.history) if self.epoch == s.epoch else [])
        if nav.subgoal_rgb is not None:
            info.update(subgoal_xy=nav.guide.target, subgoal_yaw=nav.guide.heading)
        if getattr(s, "layout", None) is not None:
            info.update(**asdict(s.options), goal_source=s.goal_source,
                        layout=s.layout.to_dict(), boxes_xy=s.scene.boxes, layout_changes=s.layout_changes,
                        plan=nav.proposal.metrics(nav.selected),
                        replans=nav.replans+nav.recovery_replans+len(s.layout_changes),
                        safety_replans=nav.replans, recovery_replans=nav.recovery_replans)
        metadata = json.dumps(info, default=json_value, ensure_ascii=False, allow_nan=False)
        folder = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True)
        for key, rgb in (("rgb", frame.rgb), ("goal", s.goal_rgb), ("subgoal", nav.subgoal_rgb)):
            if rgb is not None:
                Image.fromarray(rgb).save(folder / (key + ".png"))
        valid = frame.valid & np.isfinite(frame.depth_m)
        depth = np.where(valid, np.clip(frame.depth_m, 0, 5), 0)
        Image.fromarray(np.where(valid, 255-50*depth, 0).astype(np.uint8)).save(folder / "depth.png")
        np.savez_compressed(folder / "sensor.npz", depth_m=frame.depth_m, valid=frame.valid,
                            K=frame.K, T_base_camera=frame.T_base_camera,
                            T_odometry_base=frame.T_odometry_base)
        local_map(s, boxes, current["obstacle_contacts"]).save(folder / "map.png")
        (folder / "metadata.json").write_text(metadata, encoding="utf-8")
        return folder

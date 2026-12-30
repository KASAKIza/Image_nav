"""Read-only JSONL telemetry for the headless Go2 baseline."""
from collections import deque
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ..geometry import inverse, wrap


def json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported trace value: {type(value).__name__}")


def planar(transform):
    return np.r_[transform[:2, 3], np.arctan2(transform[1, 0], transform[0, 0])]


def quality(estimate):
    fields = ("method", "inliers", "matches", "reprojection_median_px", "reference_view",
              "elapsed_ms", "photometric_mae", "depth_relative_mae")
    return {field: getattr(estimate, field, None) for field in fields} | {
        "estimator": type(estimate).__name__
    }


class Trace:
    def __init__(self, stream):
        self.stream = stream
        self.session = None

    def write(self, event, **fields):
        if self.session is not None and hasattr(self.session, "step_index"):
            fields = dict(step=self.session.step_index,
                          time_s=self.session.step_index * self.session.control_period, **fields)
        print(json.dumps(dict(event=event, **fields), default=json_value,
                         ensure_ascii=False, allow_nan=False), file=self.stream)

    def attach(self, session, task, seed, case):
        import cv2
        import mujoco
        import torch

        self.session = session
        self.tracker = session.navigator.tracker
        session.navigator.guide.on_refresh = self.refresh
        session.plant.obstacle_contacts = set()
        self.window_ticks = round(2.0 / session.control_period)
        self.motion = deque(maxlen=self.window_ticks)
        self.pending = None
        self.write("session", case=case, task=task, initial_pose=session.plant.start, **asdict(session.options),
                   task_seed=seed, sensor_seed=session.seed,
                   policy_seed=getattr(session.navigator.policy, "seed", None),
                   python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                   mujoco=mujoco.__version__, opencv=cv2.__version__, gpu=torch.cuda.get_device_name(),
                   stall_window_s=2., stall_command_m=.30, stall_displacement_m=.10)

    def goal(self):
        session = self.session
        image = session.goal_rgb
        self.write("goal", source=session.goal_source, body_goal_xy=session.layout.goal,
                   image_xy=None if session.photo is None else session.photo.goal.image_position_xy,
                   true_camera_xy=None if session.photo is None else session.photo.camera_truth, K=session.goal_K,
                   rgb_sha256=None if image is None else hashlib.sha256(image.tobytes()).hexdigest())

    def capture(self):
        session = self.session
        frame = session.frame
        self.sample = dict(frame_id=frame.frame_id,
                           capture_time_s=session.step_index * session.control_period,
                           true_at_capture=session.plant.xyyaw,
                           estimated_at_capture=None if self.tracker.x is None else self.tracker.x.copy(),
                           odometry_xyyaw=planar(frame.T_odometry_base))
        # A planar projection drops roll and pitch before the relative transform.
        # A placement can already touch a wall before the first control tick.
        initial = dict(contact_ever=session.plant.contact, fallen=session.plant.fallen) if session.step_index == 0 else {}
        self.write("capture", **self.sample, odometry_matrix=frame.T_odometry_base, **initial)

    def query(self, prior):
        self.pending = dict(self.sample, query_time_s=self.session.step_index * self.session.control_period,
                            prior_camera=prior)
        self.write("visual_query", **self.pending)

    def no_match(self, error, prior=None):
        self.write("visual", **self.sample, decision="no_match", reason=str(error),
                   prior_camera=prior)

    def visual_input(self, frame, estimate):
        tracker = self.tracker
        sample = self.pending if self.pending is not None else self.sample
        self.pending = None
        raw = planar(estimate.T_navigation_camera @ inverse(tracker.T_base_camera))
        covariance = tracker.measurement_covariance(estimate)
        predicted = None if tracker.x is None else tracker.x.copy()
        stale = tracker.epoch is not None and tracker.epoch != frame.odometry_epoch
        measured = None if stale else tracker.measurement(estimate, frame.T_odometry_base)
        innovation = S = score = None
        if not stale and predicted is not None:
            innovation, S = tracker.innovation(measured, covariance)
            score = float(innovation @ np.linalg.solve(S, innovation))
        error = raw - sample["true_at_capture"]
        error[2] = wrap(error[2])
        return dict(**sample, true_at_application=self.session.plant.xyyaw,
                    estimated_before=predicted, visual_at_capture=raw, visual_propagated=measured,
                    visual_error_at_capture=error, quality=quality(estimate),
                    measurement_covariance=covariance, innovation=innovation, innovation_covariance=S,
                    nis=score, nis_limit=tracker.INNOVATION_LIMIT, stale=stale)

    def visual_output(self, details, accepted):
        stale = details.pop("stale")
        if accepted:
            reason = "initialized" if details["estimated_before"] is None else "within_gate"
        else:
            reason = "epoch_mismatch" if stale else "innovation_gate"
        self.write("visual", **details, decision="accepted" if accepted else "rejected",
                   reason=reason, estimated_after=self.tracker.x)

    def refresh(self, route, triggers):
        nav = self.session.navigator
        self.write("subgoal", frame_id=self.session.frame.frame_id, triggers=triggers,
                   serial=nav.guide.serial, route=route, target=nav.guide.target,
                   heading_rad=nav.guide.heading, estimated=nav.tracker.x)

    def plan(self, trigger=None):
        nav = self.session.navigator
        if nav.route is not None:
            self.write("plan", route=nav.route, goal_xy=nav.goal.navigation_position_xy,
                       image_xy=nav.goal.image_position_xy if nav.goal.localization is not None else None,
                       goal_quality=quality(nav.goal.localization) if nav.goal.localization is not None else None,
                       trigger=trigger or nav.plan_trigger,
                       paths=[r.points for r in nav.proposal.routes],
                       **nav.proposal.metrics(nav.selected))

    def tick(self, command):
        session = self.session
        plant = session.plant
        guide = session.navigator.guide
        truth = plant.xyyaw
        self.motion.append((session.trace[-2][:2], abs(command[0]) * session.control_period))
        displacement = float(np.linalg.norm(truth[:2] - self.motion[0][0]))
        commanded = sum(distance for _, distance in self.motion)
        stalled = (len(self.motion) == self.window_ticks and commanded >= .30 and displacement < .10)
        contacts = [[plant.model.geom(i).name, plant.model.geom(j).name]
                    for i, j in sorted(plant.obstacle_contacts)]
        remaining = session.goal_distances
        self.write("tick", true=truth, estimated=self.tracker.x, body_twist=plant.twist,
                   tilt_deg=session.tilt_deg[-1],
                   command=command, obstacle_contacts=contacts, contact_ever=plant.contact,
                   fallen=plant.fallen, status=session.status, reason=session.reason,
                   estimated_remaining_m=remaining[0], actual_remaining_m=remaining[1],
                   subgoal_serial=guide.serial, subgoal_xy=guide.target, subgoal_yaw=guide.heading,
                   preferred_forward=getattr(self.session.navigator, "preferred_forward", False),
                   aligning_to_path=getattr(self.session.navigator, "aligning_to_path", False),
                   window_displacement_m=displacement, window_commanded_m=commanded, stalled=stalled)

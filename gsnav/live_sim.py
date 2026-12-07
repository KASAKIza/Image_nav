"""Interactive Go2 image navigation with articulated MuJoCo physics."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import signal

import cv2
import numpy as np

from ..configuration import load_config
from ..control import make_controller
from ..geometry import pose
from ..goal import load_goal
from ..rgbd import RGBDFrame
from .navigator import TemporalNavigator
from .quadruped import Go2Plant
from .scene import Scene, perturb_image
from .sim_sensors import FieldSensors

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config/baseline.json"
INDOOR_START = (-2.03043, 0.36527, 0.07290)


class Session:
    """The viewer drives this same loop used by the headless variant."""

    def __init__(self, config, case, *, seed=None, start=None, preset_goal=False, diagnostics=None):
        self.config = deepcopy(config)
        self.diagnostics = diagnostics
        seed = config["gsnav"]["sampling"]["validation_seed"] if seed is None else seed
        self.seed = seed + case
        self.scene = Scene(self.config)
        task = self.scene.tasks(seed, case + 1)[case] if start is None or preset_goal else None
        self.plant = Go2Plant(self.scene.map, task["start"] if start is None else start)
        self.navigator = TemporalNavigator(self.config, self.scene.root, self.scene.renderer)
        self.navigator.policy.seed = config["gsnav"]["inference"]["seed"] + self.seed
        self.control_period = 1. / config["rates"]["control_hz"]
        self.sensor_interval = round(config["rates"]["control_hz"] / config["rates"]["sensor_hz"])
        self.sensors = FieldSensors(self.scene.K, config["gsnav"]["sim2real"], self.seed)
        # Real visual queries were usually separated by about 1.13 seconds.
        visual_period = 1.13 / config["rates"]["visual_hz"]
        self.visual_interval = round(visual_period/self.control_period)
        if diagnostics is not None:
            diagnostics.attach(self, task, seed, case)
        self.epoch = 0
        self.goal_rgb = None
        self.goal_K = None
        self.goal_marker = None
        self.reset()
        if preset_goal:
            goal_camera = pose(*task["goal"], z=self.config["camera"]["body_height_m"]) @ self.scene.mount
            view = self.scene.renderer.render(goal_camera, self.scene.K, *self.scene.size)
            self.select_goal(perturb_image(view.rgb), self.scene.K, goal_camera[:2, 3])

    def reset(self):
        self.plant.initialise()
        self.controller = make_controller(self.config["robot"])
        self.command = np.zeros(2)
        self.reset_navigation()
        self.status, self.reason = "ready", None
        self.capture()

    def reset_navigation(self):
        self.epoch += 1
        self.sensors.reset(self.plant.xyyaw)
        self.visual_counts = dict(accepted=0, no_match=0, rejected=0)
        self.visual_issue = None
        self.navigator.tracker.reset()
        self.navigator.follower = self.navigator.route = self.navigator.goal = None
        self.navigator.subgoal_rgb = None
        self.step_index = 0
        self.pending = None
        self.braking_ticks = 0
        self.trace = [self.plant.xyyaw.tolist()]

    def select_goal(self, rgb, K, marker=None):
        self.stop()
        self.goal_rgb = np.asarray(rgb, dtype=np.uint8)
        self.goal_K = np.asarray(K, dtype=float)
        self.goal_marker = marker
        self.navigator.goal = self.navigator.route = self.navigator.follower = None
        self.navigator.subgoal_rgb = None
        self.status, self.reason = "ready", None

    def select_point(self, xy):
        cell = self.scene.map.cells(xy)
        if not self.scene.map.in_bounds(cell) or not self.scene.map.free[tuple(cell)]:
            raise ValueError("请在浅色可通行区域点击目标。")
        target = self.scene.map.world(cell)
        delta = target - self.plant.xyyaw[:2]
        yaw = math.atan2(delta[1], delta[0])
        view = self.scene.render([*target, yaw])
        self.select_goal(perturb_image(view.rgb), view.K, view.T_navigation_camera[:2, 3])

    def capture(self):
        base = self.plant.transform
        K = self.sensors.K
        view = self.scene.renderer.render(base @ self.scene.mount, K, *self.scene.size)
        rgb, depth, valid, odometry = self.sensors.observe(
            view, base, self.plant.xyyaw, self.sensor_interval*self.control_period)
        self.frame = RGBDFrame(f"sim:{self.epoch}:{self.step_index}",
                               1000. + self.step_index*self.control_period, rgb,
                               depth, valid, K, self.scene.mount,
                               odometry, f"go2-sim:{self.epoch}", {})
        self.navigator.observe_odometry(self.frame)
        self.navigator.observe_rgbd(self.frame)
        if self.diagnostics is not None:
            self.diagnostics.capture()

    def begin(self):
        if self.status == "paused":
            self.status, self.reason = "running", None
            return
        if self.status in ("running", "braking"):
            return
        if self.plant.fallen:
            raise ValueError("机器狗已跌倒，请重置起点。")
        if self.goal_rgb is None:
            raise ValueError("请先选择目标照片。")
        self.reset_navigation()
        self.navigator.set_image_goal(self.goal_rgb, self.goal_K)
        self.capture()
        try:
            estimate = self.navigator.database.localize_frame(self.frame)
        except ValueError as error:
            if self.diagnostics is not None:
                self.diagnostics.no_match(error)
            self.navigator.tracker.clear_reanchor_candidate()
            self.visual_counts["no_match"] += 1
            self.visual_issue = "图像未匹配"
            raise
        accepted = self.apply_visual(self.frame, estimate)
        if not accepted or self.navigator.follower is None:
            raise ValueError("initial camera association did not establish a navigable route")
        self.status, self.reason = "running", None
        if self.diagnostics is not None:
            self.diagnostics.plan()

    def apply_visual(self, frame, estimate):
        details = None if self.diagnostics is None else self.diagnostics.visual_input(frame, estimate)
        _, accepted = self.navigator.apply_image_pose(frame, estimate)
        if self.diagnostics is not None:
            self.diagnostics.visual_output(details, accepted)
        self.visual_counts["accepted" if accepted else "rejected"] += 1
        self.visual_issue = None if accepted else "位姿校正被拒绝"
        return accepted

    @property
    def goal_distances(self):
        goal = self.navigator.goal
        if goal is None:
            return None, None
        actual_goal = goal.navigation_position_xy if self.goal_marker is None else self.goal_marker
        actual = float(np.linalg.norm(self.plant.xyyaw[:2]-actual_goal))
        tracked = self.navigator.tracker.x
        estimated = None if tracked is None else float(np.linalg.norm(tracked[:2]-goal.navigation_position_xy))
        return estimated, actual

    def stop(self):
        if self.status in ("running", "braking"):
            self.status = "paused"
        self.controller.reset()
        self.command[:] = 0.
        self.plant.controller.set_command(0., 0.)

    def finish(self, status, reason=None):
        self.stop()
        self.status, self.reason = status, reason

    def tick(self):
        if self.status not in ("running", "braking"):
            return
        if self.status == "running":
            if self.step_index and self.step_index % self.sensor_interval == 0:
                self.capture()
            if self.step_index and self.step_index % self.visual_interval == 0:
                prior = self.navigator.tracker.matrix() @ self.scene.mount
                try:
                    estimate = self.navigator.database.localize_frame(self.frame, prior=prior)
                    delay = math.ceil(self.config["simulation"]["visual_delay_s"] / self.control_period)
                    self.pending = (self.step_index+delay, self.frame, estimate)
                    if self.diagnostics is not None:
                        self.diagnostics.query(prior)
                except ValueError as error:
                    if self.diagnostics is not None:
                        self.diagnostics.no_match(error, prior=prior)
                    self.navigator.tracker.clear_reanchor_candidate()
                    self.visual_counts["no_match"] += 1
                    self.visual_issue = "图像未匹配"
            if self.pending is not None and self.step_index >= self.pending[0]:
                _, frame, estimate = self.pending
                self.apply_visual(frame, estimate)
                self.pending = None
            try:
                reference = self.navigator.reference(applied_command=self.command)
            except ValueError as error:
                self.finish("failed", str(error))
                return
            if self.navigator.follower.completed:
                self.stop()
                self.status = "braking"
                self.braking_ticks = round(1. / self.control_period)
            else:
                now = self.step_index*self.control_period
                self.command = self.controller.preview(reference, now)
                self.controller.commit(self.command, now)
        applied_command = self.command.copy() if self.diagnostics is not None else None
        self.plant.step(self.command, self.control_period)
        self.step_index += 1
        self.trace.append(self.plant.xyyaw.tolist())
        if self.plant.fallen:
            self.finish("failed", "机器狗跌倒")
        elif self.status == "braking":
            self.braking_ticks -= 1
            if self.braking_ticks <= 0:
                self.finish("reached")
        if self.diagnostics is not None:
            self.diagnostics.tick(applied_command)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case", type=int, default=0, help="preset task index")
    parser.add_argument("--seed", type=int, help="task sampling seed")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--start", action="store_true", help="start the selected goal after loading")
    parser.add_argument("--forward-when-aligned", action="store_true",
                        help="prefer checked forward actions when aligned with the route")
    parser.add_argument("--robust-localization", action="store_true",
                        help="increase EKF position process noise with odometry distance")
    parser.add_argument("--reanchor", action="store_true",
                        help="allow a bounded EKF reanchor after consistent visual rejections")
    parser.add_argument("--diagnostics", type=Path, help="write a new JSONL trace")
    parser.add_argument("--max-seconds", type=float, help="headless simulated time limit")
    parser.add_argument("--initial-pose", nargs=3, type=float, metavar=("X", "Y", "YAW"))
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--goal-xy", nargs=2, type=float, metavar=("X", "Y"),
                         help="synthesize the goal photo as with a GUI map click")
    targets.add_argument("--goal", type=Path, help="goal photo, optionally with a .camera.json sidecar")
    args = parser.parse_args(argv)
    if args.case < 0:
        parser.error("case must be nonnegative")
    if args.max_seconds is not None and (not args.headless or not math.isfinite(args.max_seconds)
                                         or args.max_seconds <= 0):
        parser.error("--max-seconds requires headless mode and a finite positive value")
    if args.diagnostics is not None and not args.headless:
        parser.error("--diagnostics requires headless mode")
    if any(values is not None and not np.isfinite(values).all()
           for values in (args.initial_pose, args.goal_xy)):
        parser.error("pose and goal coordinates must be finite")
    config = load_config(args.config)
    if args.forward_when_aligned:
        config["gsnav"]["forward_when_aligned"] = True
    if args.robust_localization:
        config["gsnav"]["localization"]["position_process_sigma_per_sqrt_m"] = .15
    if args.reanchor:
        config["gsnav"]["localization"]["reanchor"] = True
    if config["local_policy"]["backend"] != "temporal":
        parser.error("a temporal image-navigation checkpoint is required")
    if not args.headless:
        # Tk catches KeyboardInterrupt raised inside callbacks. Let the OS
        # interrupt this desktop process even during rendering or loading.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    # The camera frame is small. Avoid OpenCV worker contention with MuJoCo
    # and the desktop graphics loop.
    cv2.setNumThreads(1)
    print("正在加载 Unitree Go2、3DGS 场景和导航权重…", flush=True)
    preset_goal = args.goal is None and args.goal_xy is None and (args.headless or args.start)
    start = args.initial_pose
    if start is None and not args.headless and not args.start and args.case == 0 and args.config.resolve() == DEFAULT_CONFIG:
        start = INDOOR_START
    if args.diagnostics is None:
        return run(args, config, start, preset_goal)
    from .diagnostics import Trace
    with args.diagnostics.open("x", encoding="utf-8", buffering=1) as stream:
        trace = Trace(stream)
        trace.write("invocation", config=config, goal_file=args.goal, goal_xy=args.goal_xy,
                    max_seconds=args.max_seconds, case=args.case, seed=args.seed, initial_pose=start)
        try:
            return run(args, config, start, preset_goal, trace)
        except Exception as error:
            trace.write("error", error_type=type(error).__name__, reason=str(error))
            raise


def run(args, config, start, preset_goal, diagnostics=None):
    session = Session(config, args.case, seed=args.seed, start=start, preset_goal=preset_goal,
                      diagnostics=diagnostics)
    if args.goal_xy is not None:
        session.select_point(args.goal_xy)
    if args.goal:
        rgb, K = load_goal(args.goal, fallback_fov=config["camera"]["horizontal_fov_deg"])
        session.select_goal(rgb, K)
    if diagnostics is not None:
        diagnostics.goal()
    if args.headless:
        try:
            session.begin()
            while session.status in ("running", "braking"):
                if args.max_seconds is not None and session.step_index * session.control_period >= args.max_seconds:
                    session.finish("failed", "time_limit")
                    break
                session.tick()
        except ValueError as error:
            session.finish("failed",str(error))
        estimated, actual = session.goal_distances
        status = session.status
        reason = session.reason
        if status == "reached" and actual > session.navigator.stopping_radius:
            status, reason = "failed", "estimated_arrival_outside_goal"
        summary = dict(status=status, reason=reason, controller_status=session.status,
            elapsed_s=session.step_index*session.control_period,
            estimated_remaining_m=estimated, actual_remaining_m=actual, visual=session.visual_counts,
            contact=session.plant.contact, fallen=session.plant.fallen)
        if diagnostics is not None:
            diagnostics.write("result", **summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if status == "reached" else 1
    from .live_view import run
    run(session, autostart=args.start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

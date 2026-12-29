"""Interactive Go2 image navigation with articulated MuJoCo physics."""
import argparse
from contextlib import nullcontext
from functools import cached_property
from copy import deepcopy
import json
import math
from pathlib import Path
import signal

import cv2
import numpy as np

from ..configuration import DEFAULT_CONFIG, load_config
from ..control import make_controller
from ..geometry import pose
from ..goal import load_goal
from ..rgbd import RGBDFrame
from .navigator import TemporalNavigator
from .quadruped import Go2Plant
from .scene import Scene, perturb_image
from .sim_sensors import FieldSensors

INDOOR_START = (-2.03043, 0.36527, 0.07290)
PHOTO_SWITCHES = ("forward_when_aligned", "sustain_cruise", "direct_finish", "center_passages",
                  "precision_approach", "calibrate_odometry", "depth_guard", "local_speed", "stuck_recovery")


class Session:
    """The viewer drives this same loop used by the headless variant."""

    def __init__(self, config, case, *, seed=None, start=None, preset_goal=False, diagnostics=None,
                 layout=None, reuse=None):
        self.config = deepcopy(config)
        self.diagnostics = diagnostics
        seed = config["gsnav"]["sampling"]["validation_seed"] if seed is None else seed
        self.seed = seed + case
        self.layout = layout
        self.scene = Scene(self.config, layout=layout, reuse=reuse)
        if layout is None:
            task = self.scene.tasks(seed, case + 1)[case] if start is None or preset_goal else None
            start = task["start"] if start is None else start
            self.navigator = TemporalNavigator(self.config, self.scene.root, self.scene.renderer,
                                               navigation=self.scene.map)
            self.navigator.policy.seed = config["gsnav"]["inference"]["seed"] + self.seed
        else:
            from .layout_navigation import LayoutNavigator
            task, start = layout.to_dict(), layout.start
            self.navigator = LayoutNavigator(self.scene, layout)
        self.plant = Go2Plant(self.scene.map, start)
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
        if layout is not None:
            self.layout_preview()
        elif preset_goal:
            goal_camera = pose(*task["goal"], z=self.config["camera"]["body_height_m"]) @ self.scene.mount
            view = self.scene.renderer.render(goal_camera, self.scene.K, *self.scene.size)
            self.select_goal(perturb_image(view.rgb), self.scene.K, goal_camera[:2, 3])

    def reconfigure(self, layout):
        return Session(self.config, 0, seed=self.seed, layout=layout, reuse=self.scene)

    def layout_preview(self):
        self.goal_marker = np.asarray(self.layout.goal)
        view = self.scene.render(self.layout.preview_pose)
        self.goal_rgb, self.goal_K = view.rgb, view.K

    @cached_property
    def goal_database(self):
        from .navigator import with_atlas
        database = self.navigator.database
        if self.layout is not None:
            return with_atlas(database, self.scene.root, self.scene.renderer, self.scene.mount, self.config)
        return database

    def match_layout_goal(self, rgb, K):
        """Locate a photo without changing the running route, EKF or goal."""
        localize = getattr(self.goal_database, "localize_goal", self.goal_database.localize)
        try:
            xy = localize(rgb, K).T_navigation_camera[:2, 3]
        except cv2.error as error:
            raise ValueError("无法提取图像特征，请换一张清晰的照片。") from error
        if not np.isfinite(xy).all():
            raise ValueError("照片定位未返回有效坐标。")
        tolerance = self.config["gsnav"].get("localization", {}).get("maximum_goal_projection_m", .5)
        return tuple(self.scene.base_map.nearest(xy, tolerance=tolerance))

    def change_obstacles(self, layout):
        """Replace static obstacles without restarting the robot or resetting the EKF."""
        from .layout import poses_clear
        if self.layout is None or self.status not in ("paused", "running") or self.braking_ticks:
            raise ValueError("请在布局导航途中修改障碍物")
        self.layout.check_update(layout)
        scene = Scene(self.config, layout=layout, reuse=self.scene)
        nav = self.navigator
        # Reject a box placed on the physical robot. Route search only gets the estimate.
        if not poses_clear(scene.map, [self.plant.xyyaw], nav.safety):
            raise ValueError("新增障碍物与当前机身或安全区重叠")
        plant = Go2Plant(scene.map, layout.start, previous=self.plant)
        remaining = nav.route[nav.follower.progress:]
        valid = scene.map.free[tuple(scene.map.cells(remaining).T)].all()
        self.scene, self.plant, self.layout = scene, plant, layout
        self.pending = None
        self.capture()
        nav.configure(scene, layout)
        self.layout_preview()
        event = dict(at_s=self.step_index*self.control_period, layout=layout.to_dict(),
                     previous_path_clear=bool(valid), estimated_pose=nav.tracker.x.tolist(),
                     plan=nav.proposal.metrics())
        self.layout_changes.append(event)
        if self.diagnostics is not None:
            self.diagnostics.write("layout_change", **event)
            self.diagnostics.plan("obstacle_change")
        if nav.proposal.reason:
            self.brake(nav.proposal.reason)
        return self

    def reset(self):
        self.plant.initialise()
        self.layout_changes = []
        if self.layout is not None:
            self.navigator.reset_plan()
        robot = self.config["robot"]
        if self.layout is None and self.config["gsnav"].get("adaptive_speed"):
            # Keep the learned policy's original action scale.
            limit = self.config["gsnav"].get("speed_cap", 1.)
            if limit not in (.5, .8, 1.):
                raise ValueError("Invalid adaptive speed cap")
            robot = dict(robot, maximum_speed=limit)
            self.plant.controller.forward_limit = limit
        self.controller = make_controller(robot)
        self.command = np.zeros(2)
        self.reset_navigation()
        self.status, self.reason = "ready", None
        self.capture()

    def reset_navigation(self):
        self.calibration = None
        if self.layout is None and self.config["gsnav"].get("calibrate_odometry"):
            from .odometry_scale import ForwardScale
            minimum = 6 if self.config["gsnav"].get("precision_approach") else 3
            self.calibration = ForwardScale(min_samples=minimum)
        self.motion = None
        if self.layout is None and any(self.config["gsnav"].get(key)
                                       for key in ("adaptive_speed", "stuck_recovery", "depth_guard")):
            from .motion import MotionSupervisor
            self.motion = MotionSupervisor(self.navigator, self.config)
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
        self.capture_step = self.step_index
        base = self.plant.transform
        K = self.sensors.K
        view = self.scene.composite(self.scene.renderer.render(base @ self.scene.mount, K, *self.scene.size))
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
            self.status = "braking" if self.braking_ticks else "running"
            return
        if self.status in ("running", "braking"):
            return
        if self.layout is not None:
            if self.status != "ready":
                self.reset()
            self.navigator.begin()
            self.status, self.reason = "running", None
            if self.diagnostics is not None:
                self.diagnostics.plan()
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
        if accepted and self.calibration is not None:
            self.calibration.observe(frame, estimate)
            self.navigator.tracker.forward_scale = self.calibration.scale
            if details is not None:
                details["forward_scale"] = self.navigator.tracker.forward_scale
                details["scale_samples"] = len(self.calibration.ratios)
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

    def brake(self, reason=None):
        self.stop()
        self.status, self.reason = "braking", reason
        self.braking_ticks = round(1. / self.control_period)

    def summary(self):
        estimated, actual = self.goal_distances
        status, reason = self.status, self.reason
        if status == "reached" and actual > self.navigator.stopping_radius:
            status, reason = "failed", "estimated_arrival_outside_goal"
        result = dict(status=status, reason=reason, controller_status=self.status,
                      elapsed_s=self.step_index*self.control_period,
                      estimated_remaining_m=estimated, actual_remaining_m=actual, visual=self.visual_counts,
                      contact=self.plant.contact, fallen=self.plant.fallen)
        if self.layout is not None:
            nav = self.navigator
            result.update(nav.proposal.metrics(nav.selected), replans=nav.replans+len(self.layout_changes),
                          safety_replans=nav.replans,
                          layout_changes=self.layout_changes,
                          layout=self.layout.to_dict(), boxes_xy=self.scene.boxes.tolist(),
                          travelled_m=float(np.linalg.norm(np.diff(np.asarray(self.trace)[:, :2], axis=0),
                                                           axis=1).sum()),
                          arrival_radius_m=nav.stopping_radius)
        return result

    def tick(self):
        if self.status not in ("running", "braking"):
            return
        if self.status == "running":
            if self.step_index != self.capture_step and self.step_index % self.sensor_interval == 0:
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
                    self.visual_counts["no_match"] += 1
                    self.visual_issue = "图像未匹配"
            if self.pending is not None and self.step_index >= self.pending[0]:
                _, frame, estimate = self.pending
                self.apply_visual(frame, estimate)
                self.pending = None
            try:
                previous_route = self.navigator.route
                reference = self.navigator.reference(applied_command=self.command)
                now = self.step_index*self.control_period
                fresh = self.motion is not None and self.motion.frame_id != self.frame.frame_id
                if (self.motion is not None and self.navigator.follower.completed
                        and self.motion.finish_step(self.navigator, self.command)):
                    self.navigator.follower.completed = False
                if self.motion is not None and not self.navigator.follower.completed:
                    reference = self.motion.update(self.navigator, reference, self.command, now)
                    if fresh and self.diagnostics is not None:
                        escape = self.motion.escape
                        self.diagnostics.write("motion", mode=self.motion.mode,
                            recovery_reason=escape.reason if escape else None,
                            backed_m=escape.backed if escape else None,
                            detour_xy=escape.waypoints if escape else None,
                            attempts=self.motion.attempts, resumed=self.motion.resumed, target=reference,
                            position_sigma_m=float(np.sqrt(max(self.navigator.tracker.P.diagonal()[:2]))),
                            local_clear_m=self.motion.clear_m, obstacle_m=self.motion.obstacle_m,
                            depth_state=self.motion.depth_state,
                            commanded_m=self.motion.monitor.distance,
                            odometry_m=self.motion.monitor.displacement)
                if self.diagnostics is not None and self.navigator.route is not previous_route:
                    self.diagnostics.plan()
            except ValueError as error:
                if self.layout is None:
                    self.finish("failed", str(error))
                else:
                    self.brake(str(error))
                return
            if self.navigator.follower.completed:
                self.brake()
            else:
                self.command = motion_command(self.controller, self.motion, reference, now, self.control_period)
        applied_command = self.command.copy() if self.diagnostics is not None else None
        if self.motion is not None:
            self.motion.monitor.commanded += max(0., float(self.command[0])) * self.control_period
        self.plant.step(self.command, self.control_period)
        self.step_index += 1
        self.trace.append(self.plant.xyyaw.tolist())
        if self.plant.fallen:
            self.finish("failed", "机器狗跌倒")
        elif self.layout is not None and self.plant.contact:
            self.finish("failed", "obstacle_contact")
        elif self.status == "braking":
            self.braking_ticks -= 1
            if self.braking_ticks <= 0:
                if self.layout and not self.reason and self.goal_distances[1] > self.navigator.stopping_radius:
                    self.reason = "estimated_arrival_outside_goal"
                self.finish("failed" if self.reason else "reached", self.reason)
        if self.diagnostics is not None:
            self.diagnostics.tick(applied_command)


def motion_command(controller, motion, reference, now, period):
    """Keep reverse isolated from the general forward-only velocity controller."""
    if motion is not None and motion.mode == "reverse":
        if np.array_equal(reference, [0., 0.]):
            controller.reset()
            return np.zeros(2)
        if motion.escape is None or motion.escape.stage != "reverse" or not np.array_equal(reference, [-.35, 0.]):
            raise ValueError("invalid recovery command")
        controller.reset()
        return reference.copy()
    if motion is not None and (motion.mode in ("stop", "settle", "replan", "blocked")
                               or motion.depth_state in ("stop", "hold", "missing", "pivot")):
        controller.reset()
    command = controller.preview(reference, now)
    if motion is not None and motion.speed:
        if motion.mode == "cruise" and motion.depth_state != "slow":
            command[0] = min(command[0], max(reference[0], controller.command[0] - period))
        else:
            command[0] = min(command[0], reference[0])
    controller.commit(command, now)
    return command


def apply_options(config, args):
    if args.active_recovery:
        config["gsnav"].update(active_recovery=True, stuck_recovery=True, depth_guard=True)
    if args.efficient_nav:
        config["gsnav"].update(forward_when_aligned=True, adaptive_speed=True,
            speed_cap=args.speed_cap, local_speed=True, depth_guard=True, stuck_recovery=True,
            calibrate_odometry=True, precision_approach=True, center_passages=True,
            sustain_cruise=True, direct_finish=True, smooth_finish=True)
        config["gsnav"]["localization"]["position_process_sigma_per_sqrt_m"] = .15
    for key in PHOTO_SWITCHES:
        if getattr(args, key):
            config["gsnav"][key] = True
    if args.robust_localization:
        config["gsnav"]["localization"]["position_process_sigma_per_sqrt_m"] = .15
    if args.adaptive_speed or args.local_speed:
        config["gsnav"]["adaptive_speed"] = True
        config["gsnav"]["speed_cap"] = args.speed_cap
        config["gsnav"]["early_cruise"] = not args.no_early_cruise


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
    parser.add_argument("--adaptive-speed", action="store_true",
                        help="enable tiered speed on clear straight sections")
    parser.add_argument("--local-speed", action="store_true",
                        help="use local route geometry and braking limits for adaptive speed")
    parser.add_argument("--active-recovery", action="store_true",
                        help="enable bounded backtracking and local detours in simulation")
    parser.add_argument("--efficient-nav", action="store_true",
                        help="enable calibrated local cruise, RGB-D guard and smooth final steering")
    parser.add_argument("--sustain-cruise", action="store_true",
                        help="require extra clearance to maintain cruise during EKF uncertainty spikes")
    parser.add_argument("--direct-finish", action="store_true",
                        help="steer toward a visible final goal under footprint and depth checks")
    parser.add_argument("--center-passages", action="store_true",
                        help="align with narrow passages using local speed and depth guard")
    parser.add_argument("--precision-approach", action="store_true",
                        help="use checked approach steps with depth guard and longer scale warmup")
    parser.add_argument("--calibrate-odometry", action="store_true",
                        help="learn forward odometry scale from accepted visual poses")
    parser.add_argument("--depth-guard", action="store_true",
                        help="limit or stop forward motion using live RGB-D along the route")
    parser.add_argument("--no-early-cruise", action="store_true",
                        help="restore the original straight-section speed gates for comparison")
    parser.add_argument("--speed-cap", type=float, choices=(.5, .8, 1.), default=1.,
                        help="adaptive forward limit in m/s (default 1.0)")
    parser.add_argument("--stuck-recovery", action="store_true",
                        help="stop, scan and replan after odometry detects stalled progress")
    parser.add_argument("--diagnostics", type=Path, help="write a new JSONL trace")
    parser.add_argument("--max-seconds", type=float, help="headless simulated time limit")
    parser.add_argument("--initial-pose", nargs=3, type=float, metavar=("X", "Y", "YAW"))
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--layout", type=Path, help="JSON start, exact body target and obstacle boxes")
    parser.add_argument("--route", type=int, choices=(1, 2, 3),
                        help="execute a numbered layout candidate (default: lowest score)")
    parser.add_argument("--change-at", nargs=2, metavar=("SECONDS", "LAYOUT"),
                        help="replace boxes during a headless run, preserving robot state")
    parser.add_argument("--record", type=Path, help="save a headless layout run to a new .avi file")
    targets.add_argument("--goal-xy", nargs=2, type=float, metavar=("X", "Y"),
                         help="synthesize the goal photo as with a GUI map click")
    targets.add_argument("--goal", type=Path, help="goal photo, optionally with a .camera.json sidecar")
    args = parser.parse_args(argv)
    if args.route is not None and args.layout is None:
        parser.error("--route requires --layout")
    if (args.change_at or args.record) and (not args.layout or not args.headless):
        parser.error("--change-at and --record require --layout --headless")
    if args.record and (args.record.suffix.lower() != ".avi" or args.record.exists()):
        parser.error("--record requires a new .avi path")
    if args.layout is not None:
        if args.initial_pose is not None or args.case:
            parser.error("--layout already specifies the start and goal")
        switches = PHOTO_SWITCHES + ("efficient_nav", "active_recovery", "adaptive_speed",
                                     "robust_localization", "no_early_cruise")
        if args.speed_cap != 1. or any(getattr(args, key) for key in switches):
            parser.error("photo-navigation tuning flags do not apply to --layout")
        from .layout import Layout
        try:
            args.layout = Layout.load(args.layout)
            if args.change_at:
                when, path = args.change_at
                when = float(when)
                if not math.isfinite(when) or not 0 < when < (args.max_seconds or 90.):
                    raise ValueError("change time must be positive and before the time limit")
                args.change_at = when, Layout.load(path)
                args.layout.check_update(args.change_at[1])
        except (OSError, ValueError) as error:
            parser.error(str(error))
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
    apply_options(config, args)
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
    preset_goal = args.layout is None and args.goal is None and args.goal_xy is None and (args.headless or args.start)
    start = args.layout.start if args.layout is not None else args.initial_pose
    if start is None and not args.headless and not args.start and args.case == 0 and args.config.resolve() == DEFAULT_CONFIG:
        start = INDOOR_START
    from .diagnostics import Trace
    if args.diagnostics:
        if args.diagnostics.exists() or args.diagnostics == args.record:
            parser.error("--diagnostics requires a new, separate file")
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
    output = args.diagnostics.open("x", encoding="utf-8", buffering=1) if args.diagnostics else nullcontext()
    with output as stream:
        trace = Trace(stream) if stream else None
        if trace:
            trace.write("invocation", config=config, goal_file=args.goal, goal_xy=args.goal_xy,
                        layout=args.layout.to_dict() if args.layout is not None else None,
                        max_seconds=args.max_seconds, case=args.case, seed=args.seed, initial_pose=start)
        try:
            return run(args, config, start, preset_goal, trace)
        except Exception as error:
            if trace:
                trace.write("error", error_type=type(error).__name__, reason=str(error))
            if args.layout and isinstance(error, (ValueError, OSError)):
                parser.error(str(error))
            raise


def drive(session, max_seconds, *, record=None, change_at=None):
    """Run the GUI's control loop, optionally with a timed obstacle edit."""
    recording = nullcontext()
    if record and session.navigator.proposal.routes:
        from .recording import Recorder
        record.parent.mkdir(parents=True, exist_ok=True)
        recording = Recorder(session, record)
    with recording as movie:
        try:
            session.begin()
            while session.status in ("running", "braking"):
                now = session.step_index * session.control_period
                if max_seconds is not None and now >= max_seconds:
                    session.finish("failed", "time_limit")
                    break
                if change_at and now >= change_at[0] and session.status == "running":
                    session.change_obstacles(change_at[1])
                    change_at = None
                    if session.status == "failed":
                        break
                if movie:
                    movie.capture(session)
                session.tick()
        except ValueError as error:
            session.finish("failed", str(error))
        if change_at and session.status == "reached":
            session.finish("failed", "goal_reached_before_scheduled_change")
        summary = session.summary()
        if movie:
            movie.capture(session, summary)
    if session.diagnostics is not None:
        session.diagnostics.write("result", **summary)
    return summary


def run(args, config, start, preset_goal, diagnostics=None):
    session = Session(config, args.case, seed=args.seed, start=start, preset_goal=preset_goal,
                      diagnostics=diagnostics, layout=args.layout)
    if args.route is not None:
        if args.route > len(session.navigator.proposal.routes):
            raise ValueError(f"route {args.route} unavailable for this layout")
        session.navigator.selected = args.route - 1
    if args.goal_xy is not None:
        session.select_point(args.goal_xy)
    if args.goal:
        rgb, K = load_goal(args.goal, fallback_fov=config["camera"]["horizontal_fov_deg"])
        session.select_goal(rgb, K)
    if diagnostics is not None:
        diagnostics.goal()
    if args.headless:
        limit = args.max_seconds or (90. if args.layout is not None else None)
        summary = drive(session, limit, record=args.record, change_at=args.change_at)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if summary["status"] == "reached" else 1
    from .live_view import run
    def load_map(config_path):
        selected = load_config(config_path)
        apply_options(selected, args)
        initial = INDOOR_START if config_path.resolve() == DEFAULT_CONFIG else None
        return Session(selected, 0, seed=args.seed, start=initial)

    run(session, autostart=args.start, load_map=load_map,
        initial_map="原走廊" if args.config.resolve() == DEFAULT_CONFIG else "启动地图",
        initial_config=args.config.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

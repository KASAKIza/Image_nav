"""Interactive Go2 image navigation with articulated MuJoCo physics."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from types import SimpleNamespace
import signal

import cv2
import numpy as np

from ..configuration import DEFAULT_CONFIG, load_config
from ..control import make_controller
from ..geometry import pose
from ..goal import load_goal
from ..navigator import ImageGoal
from ..rgbd import RGBDFrame
from .layout import Layout, poses_clear
from .layout_navigation import LayoutNavigator, Plan
from .strategy import NavigationOptions, add_navigation_options
from .navigator import TemporalNavigator, with_atlas
from .quadruped import Go2Plant
from .scene import Scene, perturb_image
from .sim_sensors import FieldSensors

INDOOR_START = (-2.03043, 0.36527, 0.07290)
SPEED_CAPS = (.35, .5, .8, 1.)
_KEEP_PHOTO = object()
MOTION_SWITCHES = {
    "forward_when_aligned": "prefer checked forward actions when aligned with the route",
    "sustain_cruise": "require extra clearance to maintain cruise during EKF uncertainty spikes",
    "direct_finish": "steer toward a visible final goal under footprint and depth checks",
    "center_passages": "align with narrow passages using local speed and depth guard",
    "precision_approach": "use checked approach steps with depth guard",
    "depth_guard": "limit or stop forward motion using live RGB-D along the route",
    "local_speed": "use local route geometry and braking limits for adaptive speed",
    "stuck_recovery": "stop, scan and replan after odometry detects stalled progress",
}


def navigation_config(settings):
    """Allow only rig, controller and estimator settings."""
    config = {k: settings[k] for k in ("robot", "camera", "rates", "local_policy")}
    keys = (*MOTION_SWITCHES, "safety", "localization", "inference", "route_action_prior",
            "turn_continuity_log_weight", "adaptive_speed", "speed_cap", "early_cruise",
            "active_recovery", "smooth_finish")
    config["gsnav"] = {k: settings["gsnav"][k] for k in keys if k in settings["gsnav"]}
    return config


def navigation_inputs(scene):
    return SimpleNamespace(config=navigation_config(scene.config), root=scene.root, map=scene.map,
                           boxes=scene.boxes, renderer=scene.renderer, K=scene.K, mount=scene.mount)


@dataclass(frozen=True)
class PhotoTarget:
    """One successful photo association, shared by previews, resets and strategy changes."""
    rgb: np.ndarray
    K: np.ndarray
    goal: ImageGoal
    camera_truth: np.ndarray | None = None

    @property
    def xy(self):
        return tuple(self.goal.navigation_position_xy)


class Session:
    """The viewer and CLI run the same resolved task and navigation options."""

    def __init__(self, config, case, *, seed=None, start=None, preset_goal=False, diagnostics=None,
                 layout=None, reuse=None, options=NavigationOptions(), photo=None, defer_goal=False):
        if photo is not None and (layout is None or layout.goal != photo.xy):
            raise ValueError("照片定位结果与布局终点不一致。")
        self.base_config, self.options = config, options
        self.config = options.configure(config)
        self.diagnostics = diagnostics
        seed = config["gsnav"]["sampling"]["validation_seed"] if seed is None else seed
        self.seed = seed + case
        self.layout, self.photo = layout, photo
        self.scene = Scene(self.config, layout=layout, reuse=reuse)
        if layout is not None:
            task, start = layout.to_dict(), layout.start
        else:
            task = self.scene.tasks(seed, case + 1)[case] if start is None or preset_goal else None
            start = task["start"] if start is None else start
        controller = TemporalNavigator if options.temporal else LayoutNavigator
        self.navigator = controller(navigation_inputs(self.scene), options=options)
        self.navigator.database = with_atlas(self.navigator.database, self.scene.root, self.scene.renderer,
                                             self.scene.mount, self.navigator.config)
        self.plant = Go2Plant(self.scene.map, start)
        self.control_period = 1. / config["rates"]["control_hz"]
        self.sensor_interval = round(config["rates"]["control_hz"] / config["rates"]["sensor_hz"])
        self.sensors = FieldSensors(self.scene.K, config["gsnav"]["sim2real"], self.seed)
        rates = self.config["rates"]
        self.visual_interval = max(self.sensor_interval, round(rates["control_hz"] / rates["visual_hz"]))
        if diagnostics is not None:
            diagnostics.attach(self, task, seed, case)
        self.epoch = 0
        self.goal_rgb = self.goal_K = self.goal_marker = None
        self.reset(prepare_goal=not defer_goal)
        if preset_goal:
            goal_camera = pose(*task["goal"], z=self.config["camera"]["body_height_m"]) @ self.scene.mount
            view = self.scene.renderer.render(goal_camera, self.scene.K, *self.scene.size)
            self.select_goal(perturb_image(view.rgb), self.scene.K, goal_camera[:2, 3])

    def reconfigure(self, layout, options=None, photo=_KEEP_PHOTO):
        """Change a choice without discarding the resolved target or re-matching the image."""
        if photo is _KEEP_PHOTO:
            photo = self.photo if self.photo and layout and layout.goal == self.photo.xy else None
        result = Session(self.base_config, 0, seed=self.seed, start=self.plant.start,
                         layout=layout, reuse=self.scene, options=options or self.options, photo=photo)
        if (layout is not None and layout == self.layout
                and self.options.planner == result.options.planner
                and self.navigator.selected < len(result.navigator.proposal.routes)):
            result.navigator.selected = self.navigator.selected
        return result

    @property
    def goal_source(self):
        if self.photo is not None:
            return "synthetic_photo" if self.photo.camera_truth is not None else "photo"
        return "coordinates" if self.layout else None

    def layout_preview(self):
        self.goal_marker = np.asarray(self.layout.goal)
        if self.photo is not None:
            self.goal_rgb, self.goal_K = self.photo.rgb, self.photo.K
            if self.photo.camera_truth is not None:
                self.goal_marker = self.photo.camera_truth
        else:
            view = self.scene.render(self.layout.preview_pose)
            self.goal_rgb, self.goal_K = view.rgb, view.K

    def resolve_photo(self, rgb, K, marker=None):
        """Resolve the target once without changing the running route or the EKF."""
        tolerance = self.navigator.config["gsnav"]["localization"].get("maximum_goal_projection_m", .5)
        try:
            goal = ImageGoal.from_photo(self.navigator.database, self.scene.base_map, rgb, K, tolerance)
        except cv2.error as error:
            raise ValueError("无法提取图像特征，请换一张清晰的照片。") from error
        return PhotoTarget(np.asarray(rgb, np.uint8), np.asarray(K, float), goal, marker)

    def check_obstacle_update(self, layout, grid):
        """Use the same measured pose for editor previews and live map changes."""
        self.layout.check_update(layout)
        nav = self.navigator
        if nav.tracker.x is None:
            raise ValueError("请先完成视觉定位。")
        if not poses_clear(grid, [nav.tracker.x], nav.safety):
            raise ValueError("新增障碍物与当前估计机身或安全区重叠")

    def change_obstacles(self, layout):
        """Replace static obstacles without restarting the robot or resetting the EKF."""
        from .candidates import route_clear
        if self.layout is None or self.status not in ("paused", "running") or self.braking_ticks:
            raise ValueError("请在布局导航途中修改障碍物")
        scene = Scene(self.config, layout=layout, reuse=self.scene)
        self.check_obstacle_update(layout, scene.map)
        nav = self.navigator
        plant = Go2Plant(scene.map, layout.start, previous=self.plant)
        valid = route_clear(scene.map, nav.remaining_route, nav.tracker.x[2], nav.safety)
        self.scene, self.plant, self.layout = scene, plant, layout
        self.pending = None
        self.capture()
        nav.configure(navigation_inputs(scene))
        self.reset_motion()
        if self.diagnostics is not None:
            self.diagnostics.pending = None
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

    def reset(self, *, prepare_goal=True):
        self.plant.initialise()
        self.layout_changes = []
        robot = self.config["robot"]
        if self.config["gsnav"].get("adaptive_speed"):
            # Keep the learned policy's original action scale.
            limit = self.config["gsnav"].get("speed_cap", 1.)
            if limit not in SPEED_CAPS:
                raise ValueError("Invalid adaptive speed cap")
            robot = dict(robot, maximum_speed=limit)
            self.plant.controller.forward_limit = limit
        self.controller = make_controller(robot)
        self.command = np.zeros(2)
        self.reset_motion()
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
        self.tilt_deg = []
        self.status, self.reason = "ready", None
        self.capture()
        if prepare_goal and self.layout is not None:
            self.prepare_destination()

    def reset_motion(self):
        self.motion = None
        self.checked_frame = None
        if any(self.config["gsnav"].get(key) for key in ("adaptive_speed", "stuck_recovery", "depth_guard")):
            from .motion import MotionSupervisor
            self.motion = MotionSupervisor(self.navigator, self.navigator.config)

    def localize_start(self):
        estimate = self.navigator.database.localize_frame(self.frame)
        if not self.apply_visual(self.frame, estimate):
            raise ValueError("初始位姿校正被拒绝。")
        return self.navigator.tracker.x.copy()

    def prepare_destination(self):
        """Build the route menu after resolving the destination and the start independently."""
        self.layout_preview()
        nav = self.navigator
        try:
            self.localize_start()
        except ValueError as error:
            if self.diagnostics is not None:
                self.diagnostics.no_match(error)
            self.visual_counts["no_match"] += 1
            self.visual_issue = "起点图像未匹配"
            nav.proposal = Plan([], 0., False, f"起点视觉定位失败 · {error}")
            return
        xy = np.asarray(self.layout.goal)
        nav.prepare(self.photo.goal if self.photo is not None else ImageGoal(xy, xy, None))

    def select_point(self, xy, *, photo=None):
        """Use an exact body destination. Only a request for a synthetic photo renders and matches one."""
        if photo is not None and tuple(xy) != photo.xy:
            raise ValueError("照片定位结果与布局终点不一致。")
        if not self.scene.map.is_free(xy):
            raise ValueError("终点越界，或落在障碍物、安全区内。")
        layout = (replace(self.layout, goal=tuple(xy)) if self.layout is not None
                  else Layout(tuple(self.plant.start), tuple(xy)))
        self.stop()
        self.layout, self.photo = layout, photo
        if self.status != "ready" or self.navigator.tracker.x is not None:
            self.reset()
        else:
            self.prepare_destination()

    def select_goal(self, rgb, K, marker=None):
        photo = self.resolve_photo(rgb, K, marker)
        self.select_point(photo.xy, photo=photo)

    def synthesize_goal(self, xy):
        """Reproduce the original image-goal experiments, including camera offset and noise."""
        if not self.scene.map.is_free(xy):
            raise ValueError("请在浅色可通行区域点击目标。")
        target = self.scene.map.world(self.scene.map.cells(xy))
        delta = target - self.plant.xyyaw[:2]
        view = self.scene.render([*target, math.atan2(delta[1], delta[0])])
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
        if self.layout is None:
            raise ValueError("请先在地图上设置终点或选择目标照片。")
        if self.status != "ready":
            self.reset()
        if self.plant.fallen:
            raise ValueError("机器狗已跌倒，请重置起点。")
        self.navigator.begin()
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
                      **asdict(self.options), goal_source=self.goal_source,
                      odometry_calibration="none",
                      peak_tilt_deg=max(self.tilt_deg, default=0.),
                      rms_tilt_deg=float(np.sqrt(np.mean(np.square(self.tilt_deg)))) if self.tilt_deg else 0.,
                      elapsed_s=self.step_index*self.control_period,
                      estimated_remaining_m=estimated, actual_remaining_m=actual, visual=self.visual_counts,
                      contact=self.plant.contact, fallen=self.plant.fallen)
        if self.layout is not None:
            nav = self.navigator
            result.update(nav.proposal.metrics(nav.selected),
                          replans=nav.replans+nav.recovery_replans+len(self.layout_changes),
                          safety_replans=nav.replans, recovery_replans=nav.recovery_replans,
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
            if self.step_index and self.pending is None and self.step_index % self.visual_interval == 0:
                prior = self.navigator.tracker.matrix(self.config["camera"]["body_height_m"]) @ self.scene.mount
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
                # Check the final requested motion, including any cruise override,
                # once per new frame. The original single-route benchmark keeps its decoder.
                if (self.options.temporal and (self.navigator.constrain_motion or self.motion is not None)
                        and not self.navigator.follower.completed):
                    if self.checked_frame != self.frame.frame_id:
                        self.checked_frame = self.frame.frame_id
                        self.checked_command = self.navigator.check_command(reference, self.command)
                        if self.diagnostics is not None and not np.array_equal(self.checked_command, reference):
                            self.diagnostics.write("shield", requested=reference, allowed=self.checked_command)
                    # Keep the entire checked command until the next sensor
                    # frame. A reverse timeout can still request an early stop.
                    if np.any(reference):
                        reference = self.checked_command
                if self.diagnostics is not None and self.navigator.route is not previous_route:
                    self.diagnostics.plan()
            except ValueError as error:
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
        # Evaluation only. The direction of the trunk's vertical axis gives
        # total lean relative to gravity, independent of heading.
        up = self.plant.data.xmat[self.plant.base_id, 8]
        self.tilt_deg.append(math.degrees(math.acos(max(-1., min(1., up)))))
        if self.plant.fallen:
            self.finish("failed", "机器狗跌倒")
        elif self.plant.contact:
            self.finish("failed", "obstacle_contact")
        elif self.status == "braking":
            self.braking_ticks -= 1
            if self.braking_ticks <= 0:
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
    if motion is not None and motion.speed and reference[0] == 0. and controller.command[0] > 0.:
        # The speed cap below cancels forward motion immediately. Compute yaw
        # from rest as well, so an in-place turn respects the actuator deadband.
        controller.reset()
    command = controller.preview(reference, now)
    if motion is not None and motion.speed:
        if motion.mode == "cruise" and motion.depth_state != "slow":
            command[0] = min(command[0], max(reference[0], controller.command[0] - period))
        else:
            command[0] = min(command[0], reference[0])
    controller.commit(command, now)
    return command


def navigation_options(args):
    """All target sources default to the same geometric follower."""
    strategy = args.strategy
    if not strategy:
        if args.efficient_nav:
            strategy = "recovery" if args.active_recovery else "efficient"
        elif args.robust_localization:
            strategy = "aligned" if args.forward_when_aligned else "robust"
        elif args.adaptive_speed or args.active_recovery or any(getattr(args, key) for key in MOTION_SWITCHES):
            strategy = "temporal"
    return NavigationOptions(strategy or "geometric", args.planner or "multi")


def apply_options(config, args):
    """Keep individual experiment switches in addition to named presets."""
    nav = config["gsnav"]
    preset = args.options.strategy
    nav.update({key: True for key in MOTION_SWITCHES if getattr(args, key)
                and not (key == "forward_when_aligned" and preset == "aligned")})
    if args.active_recovery and preset != "recovery":
        nav.update(active_recovery=True, stuck_recovery=True, depth_guard=True)
    if args.speed_cap != 1.:
        nav["speed_cap"] = args.speed_cap
    if args.robust_localization and preset not in ("robust", "aligned"):
        nav["localization"]["position_process_sigma_per_sqrt_m"] = .15
    if args.adaptive_speed or args.local_speed:
        nav.update(adaptive_speed=True, early_cruise=not args.no_early_cruise)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case", type=int, default=0, help="preset task index")
    parser.add_argument("--seed", type=int, help="task sampling seed")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--start", action="store_true", help="start the selected goal after loading")
    for key, description in MOTION_SWITCHES.items():
        parser.add_argument("--" + key.replace("_", "-"), action="store_true", help=description)
    parser.add_argument("--robust-localization", action="store_true", help="increase EKF position process noise with odometry distance")
    parser.add_argument("--adaptive-speed", action="store_true", help="enable tiered speed on clear straight sections")
    parser.add_argument("--active-recovery", action="store_true", help="enable bounded backtracking and local detours in simulation")
    parser.add_argument("--efficient-nav", action="store_true", help="enable visual localization, local cruise, RGB-D guard and smooth final steering")
    parser.add_argument("--no-early-cruise", action="store_true", help="restore the original straight-section speed gates for comparison")
    parser.add_argument("--speed-cap", type=float, choices=SPEED_CAPS, default=1.,
                        help="adaptive forward limit in m/s (default 1.0)")
    parser.add_argument("--diagnostics", type=Path, help="write a new JSONL trace")
    parser.add_argument("--max-seconds", type=float,
                        help="headless simulated time limit (180 s for --goal, 90 s otherwise)")
    parser.add_argument("--initial-pose", nargs=3, type=float, metavar=("X", "Y", "YAW"))
    add_navigation_options(parser)
    parser.add_argument("--layout", type=Path, help="JSON start, body target and obstacles. A goal argument replaces only the target")
    targets = parser.add_mutually_exclusive_group()
    parser.add_argument("--route", type=int, choices=(1, 2, 3),
                        help="execute a numbered layout candidate (default: lowest score)")
    parser.add_argument("--change-at", nargs=2, metavar=("SECONDS", "LAYOUT"),
                        help="replace boxes during a headless run, preserving robot state")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--record", type=Path, help="save a headless layout run to a new .avi file")
    outputs.add_argument("--snapshots", type=Path, help="save synchronized simulation views to a new PNG")
    targets.add_argument("--target-xy", nargs=2, type=float, metavar=("X", "Y"),
                         help="exact body destination in metres, without photo matching")
    targets.add_argument("--goal-xy", nargs=2, type=float, metavar=("X", "Y"),
                         help="legacy experiment: synthesize a camera photo at this pose, then match it")
    targets.add_argument("--goal", type=Path, help="goal photo, optionally with a .camera.json sidecar")
    args = parser.parse_args(argv)
    if args.headless and args.max_seconds is None:
        # The external course images include 43 m walks. The nominal gait
        # needs over two minutes even without stops or changes of heading.
        args.max_seconds = 180. if args.goal is not None else 90.
    preset_goal = (args.layout is None and args.goal is None and args.goal_xy is None
                   and args.target_xy is None and (args.headless or args.start))
    args.options = navigation_options(args)
    if args.efficient_nav and args.options.strategy not in ("efficient", "recovery"):
        parser.error("--efficient-nav requires --strategy efficient or recovery when specifying a strategy")
    if args.route and args.options.planner == "single" and args.route > 1:
        parser.error("--route 2/3 requires --planner multi")
    if args.route and not (args.layout or args.goal or args.goal_xy or args.target_xy or preset_goal):
        parser.error("--route requires a destination")
    if args.change_at and not (args.layout and args.headless):
        parser.error("--change-at requires --layout --headless")
    if args.record and not args.headless:
        parser.error("--record requires --headless")
    if args.record and (args.record.suffix.lower() != ".avi" or args.record.exists()):
        parser.error("--record requires a new .avi path")
    if args.snapshots and (not args.headless or args.snapshots.suffix.lower() != ".png" or args.snapshots.exists()):
        parser.error("--snapshots requires --headless and a new .png path")
    if args.layout is not None:
        if args.initial_pose is not None or args.case:
            parser.error("--layout already specifies the start and goal")
        try:
            args.layout = Layout.load(args.layout)
            if args.change_at:
                when, path = args.change_at
                when = float(when)
                if not math.isfinite(when) or not 0 < when < args.max_seconds:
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
           for values in (args.initial_pose, args.goal_xy, args.target_xy)):
        parser.error("pose and goal coordinates must be finite")
    config = load_config(args.config)
    apply_options(config, args)
    if not args.headless:
        # Tk catches KeyboardInterrupt raised inside callbacks. Let the OS
        # interrupt this desktop process even during rendering or loading.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    # The camera frame is small. Avoid OpenCV worker contention with MuJoCo
    # and the desktop graphics loop.
    cv2.setNumThreads(1)
    print("正在加载 Unitree Go2 和 3DGS 场景…", flush=True)
    start = args.layout.start if args.layout is not None else args.initial_pose
    if start is None and not args.headless and not args.start and args.case == 0 and args.config.resolve() == DEFAULT_CONFIG:
        start = INDOOR_START
    from .diagnostics import Trace
    if args.diagnostics:
        if args.diagnostics.exists() or args.diagnostics in (args.record, args.snapshots):
            parser.error("--diagnostics requires a new, separate file")
        args.diagnostics.parent.mkdir(parents=True, exist_ok=True)
    output = args.diagnostics.open("x", encoding="utf-8", buffering=1) if args.diagnostics else nullcontext()
    with output as stream:
        trace = Trace(stream) if stream else None
        if trace:
            trace.write("invocation", config=args.options.configure(config), **asdict(args.options),
                        goal_file=args.goal, goal_xy=args.goal_xy, target_xy=args.target_xy,
                        layout=args.layout.to_dict() if args.layout is not None else None,
                        max_seconds=args.max_seconds, case=args.case, seed=args.seed, initial_pose=start)
        try:
            return run(args, config, start, preset_goal, trace)
        except Exception as error:
            if trace:
                trace.write("error", error_type=type(error).__name__, reason=str(error))
            if isinstance(error, (ValueError, OSError)):
                parser.error(str(error))
            raise


def drive(session, max_seconds, *, record=None, change_at=None, snapshots=None):
    """Run the GUI's control loop, optionally with a timed obstacle edit."""
    recording = nullcontext()
    if record and session.navigator.proposal.routes:
        from .recording import Recorder
        record.parent.mkdir(parents=True, exist_ok=True)
        recording = Recorder(session, record)
    elif snapshots:
        from .snapshots import Snapshots
        snapshots.parent.mkdir(parents=True, exist_ok=True)
        recording = Snapshots(session, snapshots)
    with recording as output:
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
                if output:
                    output.capture(session)
                session.tick()
        except ValueError as error:
            session.finish("failed", str(error))
        if change_at and session.status == "reached":
            session.finish("failed", "goal_reached_before_scheduled_change")
        summary = session.summary()
        if output:
            output.capture(session, summary)
    if session.diagnostics is not None:
        session.diagnostics.write("result", **summary)
    return summary


def run(args, config, start, preset_goal, diagnostics=None):
    override = args.target_xy is not None or args.goal_xy is not None or args.goal is not None
    session = Session(config, args.case, seed=args.seed, start=start, preset_goal=preset_goal,
                      diagnostics=diagnostics, layout=args.layout, options=args.options, defer_goal=override)
    if args.target_xy is not None:
        session.select_point(args.target_xy)
    if args.goal_xy is not None:
        session.synthesize_goal(args.goal_xy)
    if args.goal:
        rgb, K = load_goal(args.goal, fallback_fov=config["camera"]["horizontal_fov_deg"])
        session.select_goal(rgb, K)
    if args.change_at:
        when, changed = args.change_at
        args.change_at = when, replace(changed, goal=session.layout.goal)
    if args.route is not None:
        if args.route > len(session.navigator.proposal.routes):
            raise ValueError(f"route {args.route} unavailable for this layout")
        session.navigator.selected = args.route - 1
    if diagnostics is not None:
        diagnostics.goal()
    if args.headless:
        summary = drive(session, args.max_seconds, record=args.record, change_at=args.change_at, snapshots=args.snapshots)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if summary["status"] == "reached" else 1
    from .live_view import run
    def load_map(config_path, options):
        selected = load_config(config_path)
        apply_options(selected, args)
        initial = INDOOR_START if config_path.resolve() == DEFAULT_CONFIG else None
        return Session(selected, 0, seed=args.seed, start=initial, options=options)

    run(session, autostart=args.start, load_map=load_map,
        initial_map="原走廊" if args.config.resolve() == DEFAULT_CONFIG else "启动地图",
        initial_config=args.config.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

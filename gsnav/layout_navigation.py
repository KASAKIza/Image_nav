"""Known start and body target, with a fixed route tracked from sensors in MuJoCo."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ..control import RouteFollower
from ..geometry import pose
from ..navigator import ImageGoal, ImageGoalNavigator, PoseTracker
from .candidates import Route, plan_routes
from .guide import VisualGuide
from .safety import ActionShield
from .sim_sensors import FieldSensors


@dataclass(frozen=True)
class Plan:
    routes: list[Route]
    planning_ms: float
    line_clear: bool
    reason: str | None = None

    @classmethod
    def build(cls, grid, start, goal, safety):
        before = perf_counter()
        clear = bool(grid.line_clear(start[:2], goal))
        try:
            routes = plan_routes(grid, start, goal, safety)
            reason = None if routes else "no safe route"
        except ValueError as error:
            routes, reason = [], str(error)
        return cls(routes, (perf_counter() - before) * 1000, clear, reason)

    def metrics(self, index=0):
        return dict(planning_ms=self.planning_ms, line_clear=self.line_clear,
                    candidates=[dict(id=i, length_m=r.length_m, clearance_m=r.clearance_m,
                                     turn_rad=r.turn_rad, score=r.score) for i, r in enumerate(self.routes, 1)],
                    selected=index+1 if self.routes else None, planning_error=self.reason)


class LayoutTracker(PoseTracker):
    """Calibrate the simulated encoder and heading biases on horizontal increments."""

    def odometry_delta(self, previous, current):
        # Strip gait pitch and roll before resolving motion along the base axes.
        yaw = np.arctan2(previous[1, 0], previous[0, 0])
        dx, dy = current[:2, 3] - previous[:2, 3]
        c, s = np.cos(yaw), np.sin(yaw)
        forward = (c*dx + s*dy) / FieldSensors.FORWARD_GAIN
        lateral = -s*dx + c*dy
        turn = np.arctan2(current[1, 0], current[0, 0]) - yaw
        turn -= FieldSensors.YAW_BIAS_RAD_PER_M * np.hypot(forward, lateral)
        return pose(forward, lateral, turn, z=0.)


class LayoutNavigator(ImageGoalNavigator):
    """Explicit coordinates bypass goal-photo matching, not the odometry and visual EKF."""

    tracker_class = LayoutTracker

    def __init__(self, scene, layout):
        config = scene.config
        super().__init__(scene.root, scene.mount, config['robot'], navigation=scene.map,
                         position_process_sigma_per_sqrt_m=.015)
        self.safety = config['gsnav']['safety']
        self.stopping_radius = config['local_policy']['stopping_radius_m']
        self.subgoal_rgb = None
        self.replans = 0
        self.configure(scene, layout)

    def configure(self, scene, layout):
        self.layout, self.map = layout, scene.map
        self.guide = VisualGuide(self.map, scene.config)
        self.shield = ActionShield(self.map, self.robot, self.safety)
        self.initial_plan = None
        self.selected = 0
        if self.tracker.x is None:
            self.reset_plan()
        else:
            self.route = self.follower = None
            self.proposal = Plan.build(self.map, self.tracker.x, layout.goal, self.safety)
            if self.proposal.routes:
                self.follow(self.proposal.routes[0])

    def reset_plan(self):
        if self.initial_plan is None:
            self.initial_plan = Plan.build(self.map, self.layout.start, self.layout.goal, self.safety)
        self.proposal = self.initial_plan
        if self.selected >= len(self.proposal.routes):
            self.selected = 0
        self.replans = 0
        self.guide.reset()

    def observe_rgbd(self, frame):
        self.frame = frame

    def begin(self):
        if self.proposal.reason:
            raise ValueError(self.proposal.reason)
        # The layout specifies the spawn pose. Future updates use measured motion
        # and sparse visual matches only.
        self.tracker.x = np.array(self.layout.start, dtype=float)
        self.tracker.P = np.diag([.02, .02, .02]) ** 2
        xy = np.asarray(self.layout.goal)
        self.goal = ImageGoal(xy, xy, None)
        self.replans = 0
        self.follow(self.proposal.routes[self.selected])

    def follow(self, route):
        self.route = route.points
        self.guide.reset()
        self.guide.route = self.route
        self.follower = RouteFollower(self.route, maximum_speed=self.robot['maximum_speed'],
                                      maximum_turn=self.robot['maximum_turn'],
                                      goal_radius_m=min(.12, self.stopping_radius),
                                      lookahead_m=.32, pivot_threshold=.34)
        self.last_frame = None
        self.blocked = 0

    def plan(self):
        if self.replans >= 2:
            raise ValueError("safety check blocked motion after two replans")
        self.replans += 1
        self.proposal = Plan.build(self.map, self.tracker.x, self.layout.goal, self.safety)
        self.selected = 0
        if self.proposal.reason:
            raise ValueError(self.proposal.reason)
        self.follow(self.proposal.routes[0])
        return self.route

    def reference(self, *, applied_command=None):
        if self.frame.frame_id == self.last_frame:
            return self.command
        x = self.tracker.x
        command = self.follower.reference(x)
        self.guide.target = self.follower.target
        self.guide.serial += 1
        if not self.follower.completed:
            safe = self.shield.feasible(x, [command], measured_velocity=applied_command,
                                         applied_command=applied_command)[0]
            self.blocked = 0 if safe else self.blocked + 1
            if not safe:
                command = np.zeros(2)
                if self.blocked >= 3:
                    self.plan()
        self.last_frame = self.frame.frame_id
        self.command = command
        return command

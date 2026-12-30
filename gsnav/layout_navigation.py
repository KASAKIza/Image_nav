"""Plan and execute a resolved destination with either local controller."""
from dataclasses import dataclass, replace
import math
from time import perf_counter

import numpy as np

from ..control import RouteFollower
from ..geometry import wrap
from ..navigator import ImageGoalNavigator
from .candidates import Route, passage_route, plan_routes, smooth_bends, _clearance
from .guide import VisualGuide, along
from .layout import poses_clear
from .passages import sustained_bends
from .safety import ActionShield
from .strategy import NavigationOptions


def bend_approach(route, safety, lookahead):
    """Mark samples up to one steering lookahead before a sustained tight bend."""
    half = np.asarray(safety["body_half_size_m"])
    radius = np.linalg.norm(half + safety["margin_m"])
    sharp = sustained_bends(route, radius, half[1])
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    next_bend = np.minimum.accumulate(np.where(sharp, distance, np.inf)[::-1])[::-1]
    return next_bend - distance <= lookahead


def bend_correction(route, speed, lookahead, *, position=None, tolerance=0.):
    """Feed forward the part of a bend not captured by the heading servo.

    On a circle of curvature k, the steering error to a forward chord is
    about k * L / 2. The 1.6/s feedback therefore supplies 0.8 * k * L
    of the desired k * v yaw rate. Two half chords estimate k locally.
    """
    if speed <= 0. or len(route) < 3:
        return 0.
    mid = along(route, lookahead/2)
    a, b = mid-route[0], along(route, lookahead)-mid
    if np.linalg.norm(b) <= lookahead/4:
        return 0.
    turn = math.atan2(a[0]*b[1]-a[1]*b[0], a @ b)
    if (position is not None and np.linalg.norm(a) > 1e-9
            and abs(turn) > math.atan2(tolerance, lookahead)):
        # When the gait is already cutting a tight corner, adding curvature
        # feed-forward points farther into the obstacle. Let the chord
        # feedback return the body to the route first.
        dx, dy = position - route[0]
        side = (a[0]*dy - a[1]*dx) / np.linalg.norm(a)
        if side * np.sign(turn) > tolerance:
            return 0.
    return max(0., speed/lookahead - .8)*2*turn


@dataclass(frozen=True)
class Plan:
    routes: list[Route]
    planning_ms: float
    line_clear: bool
    reason: str | None = None

    @classmethod
    def build(cls, grid, start, goal, safety, *, single=None, align=False, lookahead=.9):
        before = perf_counter()
        clear = bool(grid.line_clear(start[:2], goal))
        try:
            if single is None:
                routes = plan_routes(grid, start, goal, safety)
            else:
                points = single.path(start[:2], goal)
                # In enhanced mode align the single grid path at tight doors.
                # Keep the course benchmark's original path and decoder intact.
                aligned = passage_route(grid, points, start[2], safety) if align else None
                if align and aligned is None:
                    aligned = smooth_bends(grid, points, start[2], safety, lookahead)
                if aligned is not None:
                    return cls([aligned], (perf_counter() - before) * 1000, clear)
                delta = np.diff(points, axis=0)
                lengths = np.linalg.norm(delta, axis=1)
                headings = np.arctan2(delta[:, 1], delta[:, 0])[lengths > 1e-9]
                turn = float(np.abs(wrap(np.diff(np.r_[start[2], headings]))).sum())
                gap = float(grid.clearance[tuple(grid.cells(points).T)].min())
                length = float(lengths.sum())
                routes = [Route(points, length, gap, length + .12 * turn + .30 / max(gap, .001), turn)]
            reason = None if routes else "no safe route"
        except ValueError as error:
            routes, reason = [], str(error)
        return cls(routes, (perf_counter() - before) * 1000, clear, reason)

    def metrics(self, index=0):
        return dict(planning_ms=self.planning_ms, line_clear=self.line_clear,
                    candidates=[dict(id=i, length_m=r.length_m, clearance_m=r.clearance_m,
                                     turn_rad=r.turn_rad, score=r.score, aligned=r.aligned)
                                for i, r in enumerate(self.routes, 1)],
                    selected=index+1 if self.routes else None, planning_error=self.reason)


class LayoutNavigator(ImageGoalNavigator):
    """Common route lifecycle. The geometric controller does not load actor weights."""

    def __init__(self, scene, *, options=NavigationOptions()):
        config = self.config = scene.config
        self.options = options
        sigma = config["gsnav"]["localization"].get("position_process_sigma_per_sqrt_m", .03)
        super().__init__(scene.root, scene.mount, config['robot'], navigation=scene.map,
                         position_process_sigma_per_sqrt_m=sigma)
        self.safety = config['gsnav']['safety']
        self.stopping_radius = config['local_policy']['stopping_radius_m']
        self.subgoal_rgb = None
        self.policy = None
        self.replans = self.recovery_replans = 0
        self.plan_trigger = "layout"
        self.configure(scene)

    @property
    def constrain_motion(self):
        """Follow the local bend closely for selected candidates and added obstacles."""
        return (self.options.planner == "multi" or self.has_boxes
                or getattr(self, "aligned_route", False))

    @property
    def braking_radius(self):
        if self.constrain_motion or not self.options.temporal:
            return min(.12, self.stopping_radius)
        return self.stopping_radius

    def configure(self, scene):
        self.map = scene.map
        self.has_boxes = bool(len(scene.boxes))
        callback = self.guide.on_refresh if hasattr(self, "guide") else None
        self.guide = VisualGuide(self.map, self.config)
        self.guide.on_refresh = callback
        self.shield = ActionShield(self.map, self.robot, self.safety)
        self.proposal = None
        self.selected = 0
        if self.goal is not None:
            self.route = self.follower = None
            self.proposal = self.build_plan(self.tracker.x)
            if self.proposal.routes:
                self.follow(self.proposal.routes[0])

    def build_plan(self, start):
        single = self.guide.planner if self.options.planner == "single" else None
        if single is None and not poses_clear(self.map, [start], self.safety):
            return Plan([], 0., False, "视觉估计的起点或当前机身没有足够安全间距")
        before = perf_counter()
        goal = self.destination.navigation_position_xy
        plan = Plan.build(self.map, start, goal, self.safety, single=single,
                          align=self.options.align_single, lookahead=self.config["local_policy"]["lookahead_m"])
        if self.destination.localization is None or single is not None or self.options.temporal:
            return plan
        # A clear centreline may still require a detour to fit the body at the tip.
        direct = np.linalg.norm(goal - start[:2])
        if plan.routes and (not plan.line_clear or plan.routes[0].length_m <= direct + self.stopping_radius):
            return plan
        # A camera can be closer to a wall than the body centre. Search the
        # measured photo's goal region, keeping the original target for scoring.
        cells = np.argwhere(self.map.free)
        distances = np.linalg.norm(self.map.world(cells)-self.destination.image_position_xy, axis=1)
        nearby = np.flatnonzero(distances <= self.stopping_radius)
        clearance = _clearance(self.map)[tuple(cells[nearby].T)]
        ranked = nearby[np.argsort(.25*distances[nearby]-clearance)]
        inside = distances[ranked] <= self.stopping_radius - self.safety["margin_m"]
        for i in np.r_[ranked[inside][:3], ranked[~inside][:3]]:
            alternative = Plan.build(self.map, start, self.map.world(cells[i]), self.safety)
            if alternative.routes and (not plan.routes or (
                    len(alternative.routes) >= len(plan.routes)
                    and alternative.routes[0].score + distances[i] < plan.routes[0].score)):
                plan = replace(alternative, line_clear=plan.line_clear)
                break
        return replace(plan, planning_ms=(perf_counter()-before)*1000.)

    def prepare(self, destination):
        """Plan from the first verified image pose, without access to the spawn pose."""
        if self.tracker.x is None:
            raise ValueError("请先完成视觉定位。")
        self.destination = destination
        self.proposal = self.build_plan(self.tracker.x)
        if self.selected >= len(self.proposal.routes):
            self.selected = 0
        self.replans = self.recovery_replans = 0
        self.guide.reset()

    def observe_rgbd(self, frame):
        self.frame = frame

    def begin(self):
        if self.proposal.reason:
            raise ValueError(self.proposal.reason)
        if self.tracker.x is None:
            raise ValueError("请先完成视觉定位。")
        self.goal = self.destination
        self.replans = self.recovery_replans = 0
        self.plan_trigger = "layout"
        self.follow(self.proposal.routes[self.selected])

    def follow(self, route):
        self.aligned_route = route.aligned
        self.final_pivot = route.final_pivot
        self.on_final_leg = False
        self.route = route.points
        self.guide.reset()
        self.guide.route = self.route
        # A short chord keeps the body on a narrow curve. An aligned
        # passage already has a straight tangent through the bottleneck.
        narrow = route.clearance_m < self.map.config.robot_radius_m + self.safety["margin_m"]
        half_width = self.safety["body_half_size_m"][1] + self.safety["margin_m"]
        lookahead = half_width if narrow and not route.aligned else .32
        self.tight_bends = bend_approach(self.route, self.safety, lookahead)
        self.follower = RouteFollower(self.route, maximum_speed=self.robot['maximum_speed'],
                                      maximum_turn=self.robot['maximum_turn'], goal_radius_m=self.braking_radius,
                                      lookahead_m=lookahead, pivot_threshold=.34)
        gap = np.linalg.norm(self.route[-1] - self.goal.navigation_position_xy)
        if gap > 1.e-6:
            self.follower.arrival = self.goal.navigation_position_xy
            radius = max(self.stopping_radius-self.safety["margin_m"], gap+self.map.config.resolution_m/2)
            self.follower.radius = min(self.stopping_radius, radius)
        if self.options.planner == "single" and len(self.route) > 2:
            # The dense planner prepends the exact pose to its starting cell
            # centre. This tiny first segment can point back behind the robot.
            if np.array_equal(self.map.cells(self.route[0]), self.map.cells(self.route[1])):
                self.follower.progress = 1
        self.last_frame = None
        self.blocked = 0
        self.shield_pivot = 0.

    def plan(self, *, safety=False):
        # MotionSupervisor bounds recovery attempts independently of blocked frames.
        if safety:
            if self.replans >= 2:
                raise ValueError("safety check blocked motion after two replans")
            self.replans += 1
        else:
            self.recovery_replans += 1
        self.plan_trigger = "safety" if safety else "recovery"
        self.proposal = self.build_plan(self.tracker.x)
        self.selected = 0
        if self.proposal.reason:
            self.route = None
            raise ValueError(self.proposal.reason)
        self.follow(self.proposal.routes[0])
        return self.route

    @property
    def remaining_route(self):
        return self.route[self.follower.progress:]

    def _steering(self, command, applied, safe, previous):
        """Suggest a correction along the route tangent before testing its footprint."""
        geometric = not self.options.temporal
        if not geometric and (not self.options.align_single or self.aligned_route):
            return None
        x, cell = self.tracker.x, self.map.config.resolution_m
        near = (safe and not previous and geometric and not self.aligned_route
                and applied is not None and applied[0] > 0
                and not poses_clear(self.map, [x], self.safety, padding=cell/4))
        if safe and not (previous or near):
            return None

        route = self.remaining_route
        index = np.argmin(np.linalg.norm(route - x[:2], axis=1))
        minimum = self.robot["minimum_turn"]
        if geometric and len(route) >= 2:
            index = min(index, len(route)-2)
            delta = route[index+1] - route[index]
            # A turn reduces heading error beyond half its angular step.
            threshold = .5 * minimum * self.safety["command_hold_s"]
        else:
            delta = along(route[index:], .55) - x[:2]
            threshold = .15
        error = wrap(np.arctan2(delta[1], delta[0]) - x[2])
        turn = minimum * np.sign(error)
        if near and len(route) >= 2 and applied[1]*error <= 0 and threshold < abs(error) < self.follower.pivot_threshold:
            # Steer while walking only if the next half-body is straight and
            # the corrected heading restores at least half a cell of clearance.
            reach = self.safety["body_half_size_m"][0]
            chord = along(route[index:], reach) - route[index]
            bend = wrap(np.arctan2(chord[1], chord[0]) - x[2] - error)
            if (np.linalg.norm(chord) >= reach - cell/2 and abs(bend) < threshold
                    and poses_clear(self.map, [[x[0], x[1], x[2]+error]], self.safety, padding=cell/2)):
                return np.array([command[0], turn])
        settling = previous*error > 0 and not poses_clear(self.map, [x], self.safety, padding=cell/2)
        if (not safe or settling) and abs(error) > threshold:
            return np.array([0., turn])
        return None

    def check_command(self, command, applied_command):
        def allowed(target):
            return self.shield.feasible(self.tracker.x, [target], measured_velocity=applied_command,
                                        applied_command=applied_command)[0]

        safe = allowed(command)
        previous, self.shield_pivot = self.shield_pivot, 0.
        if command[0] > 0:
            correction = self._steering(command, applied_command, safe, previous)
            if correction is not None and allowed(correction):
                if correction[0] == 0.:
                    self.shield_pivot = correction[1]
                command, safe = correction, True
            elif safe and not self.options.temporal and previous*command[1] < 0:
                # Release steering for one frame before reversing a pivot.
                release = np.array([command[0], 0.])
                if allowed(release):
                    command = release
        self.blocked = 0 if safe else self.blocked + 1
        if self.blocked >= 3:
            self.plan(safety=True)
        return command if safe else np.zeros(2)

    def stop_on_final_leg(self, applied_command):
        """Brake by the end of the tangent even when samples miss the braking circle."""
        if not self.on_final_leg or self.final_pivot is None:
            return False
        offset = self.route[-1] - self.tracker.x[:2]
        leg = self.route[-1] - self.final_pivot
        remaining = (offset @ leg) / np.linalg.norm(leg)
        speed = max(0., applied_command[0]) if applied_command is not None else 0.
        if remaining > speed * self.safety["response_tau_s"][0]:
            return False
        # Leave space for localization error. The simulator still checks
        # the true distance after braking and never trusts this flag alone.
        if np.linalg.norm(self.follower.arrival-self.tracker.x[:2]) <= self.stopping_radius - self.safety["margin_m"]:
            self.follower.completed = True
            return True
        if remaining <= 0.:
            self.plan(safety=True)
            return True
        return False

    def terminal_command(self, applied_command=None):
        """At a wall-side goal, finish the checked pivot before advancing."""
        if self.final_pivot is None:
            return None
        x = self.tracker.x
        delta = self.final_pivot - x[:2]
        distance = np.linalg.norm(delta)
        if not self.on_final_leg and distance > .42:
            return None
        radius = .12
        if (not self.on_final_leg and applied_command is not None and applied_command[0] > 0 and distance > 0.):
            # A new forward command runs for a full sensor period before
            # braking takes effect. Also reserve half an observation for
            # the gait phase as the body starts to yaw.
            heading = np.array([np.cos(x[2]), np.sin(x[2])])
            approach = applied_command[0] * (heading @ delta) / distance
            horizon = 1.5*self.safety["command_hold_s"] + self.safety["response_tau_s"][0]
            radius = np.clip(approach * horizon, radius, radius + self.map.config.resolution_m)
        self.on_final_leg |= distance < radius
        if self.on_final_leg:
            leg = self.route[-1] - self.final_pivot
            axis = leg / np.linalg.norm(leg)
            normal = np.array([-axis[1], axis[0]])
            # Stay on the verified tangent even if braking sway leaves a
            # small lateral offset. The goal tolerance is tested separately.
            delta = axis + np.clip(delta @ normal, -.06, .06)*normal
        error = wrap(np.arctan2(delta[1], delta[0]) - x[2])
        speed = self.robot["minimum_speed"] if abs(error) < .14 else 0.
        return np.array([speed, np.clip(1.6*error, -1., 1.)])

    def reference(self, *, applied_command=None):
        if self.frame.frame_id == self.last_frame:
            return self.command
        x = self.tracker.x
        # Follow the checked chord through a passage when the position
        # uncertainty is larger than the clearance reserve.
        chord = self.aligned_route and self.tracker.P.diagonal()[:2].max() > self.safety["margin_m"]**2
        command = self.follower.reference(x, follow_chord=chord)
        tight = not self.aligned_route and self.tight_bends[self.follower.progress]
        lead = bend_correction(self.remaining_route, command[0], self.follower.lookahead,
                               position=x[:2] if tight else None, tolerance=self.safety["margin_m"])
        limit = self.follower.maximum_turn
        command[1] = np.clip(command[1]+lead, -limit, limit)
        self.guide.target = self.follower.target
        self.guide.serial += 1
        if not self.follower.completed and self.stop_on_final_leg(applied_command):
            command = np.zeros(2)
        elif not self.follower.completed:
            terminal = self.terminal_command(applied_command)
            if terminal is not None:
                command = terminal
            command = self.check_command(command, applied_command)
        self.last_frame = self.frame.frame_id
        self.command = command
        return command

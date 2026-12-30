"""Optional motion decisions at RGB-D cadence, using only navigation observations."""
from collections import deque

import numpy as np

from ..geometry import wrap
from ..rgbd import frontal_obstacle
from .guide import along
from .layout import poses_clear
from .safety import ActionShield
from .recovery import Escape
from .local_motion import (braking_limit, local_path, local_speed, obstacle_reading,
                           straight_distance)


class ProgressMonitor:
    """Compare integrated issued commands to net odometry, independent of EKF jumps."""

    def __init__(self):
        self.history = deque()
        self.commanded = 0.
        self.distance = self.displacement = 0.

    def observe(self, now, xy):
        self.history.append((now, self.commanded, np.array(xy, copy=True)))
        while len(self.history) > 1 and self.history[1][0] <= now - 3. + 1e-8:
            self.history.popleft()
        start, previous, origin = self.history[0]
        self.distance = self.commanded - previous
        self.displacement = float(np.linalg.norm(xy - origin))
        return (now - start >= 3. - 1e-8 and self.distance >= .45
                and self.displacement < .10)


def clear_segment(grid, start, direction, length, margin, samples_per_m=20):
    points = start + np.linspace(0., length, int(np.ceil(length * samples_per_m)) + 1)[:, None] * direction
    cells = grid.cells(points)
    if np.any(cells < 0) or np.any(cells >= grid.free.shape):
        return False
    indices = tuple(cells.T)
    return grid.free[indices].all() and grid.clearance[indices].min() >= margin


def straight_approach(nav, route, axis):
    """Ignore local grid zigzags only on a clear, nearly straight final approach."""
    start = nav.tracker.x[:2]
    delta = nav.goal.navigation_position_xy - start
    distance = np.linalg.norm(delta)
    if distance < 5.:
        return False
    direction = delta / distance
    if axis @ direction < np.cos(np.deg2rad(7)):
        return False
    offset = (route - start) @ np.array([-direction[1], direction[0]])
    if np.max(np.abs(offset)) > .25:
        return False
    # Check the intended corridor and the current heading separately. The
    # latter includes command hold, braking and body length at 1 m/s.
    return (clear_segment(nav.map, start, direction, 5., .60)
            and clear_segment(nav.map, start, axis, 2., .55))


def cruise_allowed(nav, reference, applied, shield, speed=.5, *, early_cruise=True):
    """Higher tiers require longer, wider, better aligned approaches."""
    length, margin, angle = {.5: (2., .65, 12), .8: (3., .75, 10), 1.: (5., .85, 8)}[speed]
    x = nav.tracker.x
    if (reference[0] <= 0 or abs(reference[1]) > .25 or abs(applied[1]) > .25
            or np.linalg.norm(nav.goal.navigation_position_xy - x[:2]) < length
            or max(nav.tracker.P[0, 0], nav.tracker.P[1, 1]) > .15**2):
        return False
    route = nav.guide.route
    nearest = np.argmin(np.linalg.norm(route - x[:2], axis=1))
    axis = np.array([np.cos(x[2]), np.sin(x[2])])
    remaining = route[nearest:]
    if not (early_cruise and speed == 1. and straight_approach(nav, remaining, axis)):
        if abs(reference[1]) > 1e-6:
            return False
        for distance in (.45, 1.2, *range(2, int(length)+1)):
            dx, dy = along(remaining, distance) - x[:2]
            if abs(wrap(np.arctan2(dy, dx) - x[2])) > np.deg2rad(angle):
                return False
        if not clear_segment(nav.map, x[:2], axis, length, margin, samples_per_m=10):
            return False
    if not nav.frame.valid.any() or frontal_obstacle(nav.frame, maximum_speed_m_s=speed):
        return False
    return bool(shield.feasible(x, [[speed, reference[1]]], measured_velocity=applied,
                                applied_command=applied)[0])


class MotionSupervisor:
    """Hold decisions between camera frames. Recovery takes precedence over cruise."""

    def __init__(self, nav, config):
        self.speed = config['gsnav'].get('adaptive_speed', False)
        self.recovery = config['gsnav'].get('stuck_recovery', False)
        self.cap = config['gsnav'].get('speed_cap', 1.)
        self.early_cruise = config['gsnav'].get('early_cruise', True)
        options = config['gsnav']['safety']
        self.local = config['gsnav'].get('local_speed', False)
        self.sustain = config['gsnav'].get('sustain_cruise', False)
        self.curved_entry = None
        self.smooth = config['gsnav'].get('smooth_finish', False)
        self.direct = config['gsnav'].get('direct_finish', False)
        self.escape = Escape() if config['gsnav'].get('active_recovery') else None
        self.center = config['gsnav'].get('center_passages', False)
        self.precision = config['gsnav'].get('precision_approach', False)
        self.guard = config['gsnav'].get('depth_guard', False)
        self.half_length, self.half_width = options['body_half_size_m']
        self.margin = options['margin_m']
        self.minimum = config['robot']['minimum_speed']
        self.latency = max(.3, 1./config['rates']['sensor_hz'] + .1)
        self.clear_m = self.obstacle_m = None
        self.depth_state = 'off'
        self.hold_since = None
        self.inspected_goal = False
        self.clear_frames = 0
        self.shield = ActionShield(nav.map, config['robot'], options)
        # Cover command hold, braking from 1 m/s at 0.35 m/s² down to the
        # minimum gait, and a response tail. Keep recovery checks unchanged.
        self.fast_shield = ActionShield(nav.map, config['robot'],
                                        dict(options, horizon_s=max(2.6, options['horizon_s'])))
        self.monitor = ProgressMonitor()
        self.frame_id = None
        self.mode = 'normal'
        self.attempts = 0
        self.resumed = 0
        self.retry_origin = None
        self.probe = None
        self.failed_scan = None
        self.direction = 0.
        self.deadline = 0.
        self.target = np.zeros(2)

    def update(self, nav, reference, applied, now):
        if self.frame_id != nav.frame.frame_id:
            self.frame_id = nav.frame.frame_id
            self.frame_time = now
            self.clear_m = self.obstacle_m = None
            self.depth_state = 'idle' if self.guard else 'off'
            if self.escape is not None:
                self.escape.observe(nav.frame, now)
            self.target = self.decide(nav, reference, applied, now)
            if self.guard and self.target[0] > 0:
                self.target = self.guard_forward(nav, applied, now)
            elif self.target[0] == 0:
                self.hold_since = None
        if self.mode == 'reverse' and (now >= self.escape.deadline or now - self.frame_time >= .25):
            return np.zeros(2)
        return self.target.copy()

    def direct_step(self, nav, applied):
        """Track the final goal only on a short, clear line of sight."""
        x = nav.tracker.x
        delta = nav.goal.navigation_position_xy - x[:2]
        distance = np.linalg.norm(delta)
        if not .01 < distance <= 1. or not nav.map.line_clear(x[:2], nav.goal.navigation_position_xy):
            self.curved_entry = None
            return None
        # Latch the steering law on entry. Switching from frame to frame
        # would make small steering corrections change the gain mid-turn.
        if self.curved_entry is None:
            self.curved_entry = applied[0] > 0 and abs(applied[1]) > .1
        angle = wrap(np.arctan2(delta[1], delta[0]) - x[2])
        yaw = np.clip(2. * angle, -.85, .85)
        if self.smooth and self.curved_entry and abs(angle) <= .55:
            # Pure pursuit curvature of the arc through the goal.
            yaw = np.clip(2. * self.minimum * np.sin(angle) / distance, -.85, .85)
        command = ([self.minimum, yaw] if abs(angle) <= .55 else
                   [0., np.sign(angle) * max(.5, abs(yaw))])
        if self.shield.feasible(x, [command], measured_velocity=applied,
                                applied_command=applied)[0]:
            return np.array(command)
        return None

    def finish_step(self, nav, applied):
        """Leave room for braking sway only on an unobstructed approach."""
        if not (self.guard and self.precision and self.mode == 'normal'):
            return False
        if self.frame_id == nav.frame.frame_id:
            return self.depth_state == 'approach'
        if self.depth_state == "approach":  # At most one extra sensor interval.
            return False
        x = nav.tracker.x
        delta = nav.goal.navigation_position_xy - x[:2]
        heading = np.array([np.cos(x[2]), np.sin(x[2])])
        if (applied[0] <= 0 or np.linalg.norm(delta) <= .14
                or delta @ heading < .90 * np.linalg.norm(delta)):
            return False
        distance, _ = obstacle_reading(nav.frame, local_path(nav), self.half_width + self.margin, nav=nav)
        if distance is None or distance < self.half_length + self.margin + .04 + (
                self.minimum * self.latency + .5 * self.minimum**2):
            return False
        forward = np.array([self.minimum, 0.])
        if not self.shield.feasible(x, [forward], measured_velocity=applied,
                                    applied_command=applied)[0]:
            return False
        self.frame_id = nav.frame.frame_id
        self.target = forward
        self.depth_state = 'approach'
        self.obstacle_m = float(distance) if np.isfinite(distance) else None
        self.clear_m = None
        return True

    def passage_step(self, nav, applied, reference):
        """Steer toward the narrow section before the front feet enter it."""
        route = nav.guide.route
        x = nav.tracker.x
        nearest = np.argmin(np.linalg.norm(route - x[:2], axis=1))
        upcoming = route[nearest:nearest+24]
        cells = nav.map.cells(upcoming)
        if np.any(cells < 0) or np.any(cells >= nav.map.free.shape):
            return None
        tight = nav.map.clearance[tuple(cells.T)] < self.half_width + self.margin + .12
        if tight.sum() < 6:
            return None
        # Aim through the constriction, avoiding the individual grid stair steps.
        target = along(upcoming, .85)
        delta = target - x[:2]
        angle = wrap(np.arctan2(delta[1], delta[0]) - x[2])
        if abs(angle) > .45 or np.linalg.norm(delta) < .4:
            return None
        yaw = np.clip(1.5 * angle, -.5, .5)
        options = np.array([[self.minimum, w] for w in (yaw, 0., -.25, .25)])
        safe = self.shield.feasible(x, options, measured_velocity=applied, applied_command=applied)
        if np.any(safe):
            choices = options[np.asarray(safe, bool)]
            self.mode = 'passage'
            return choices[np.argmin(abs(choices[:, 1] - yaw))]
        # If the learned pivot turns away from the route, check whether the
        # opposite pivot both realigns the robot and clears the swept footprint.
        if reference[0] == 0 and reference[1] * angle < 0 and abs(angle) > .12:
            pivot = np.array([0., .5 * np.sign(angle)])
            if self.shield.feasible(x, [pivot], measured_velocity=applied,
                                    applied_command=applied)[0]:
                self.mode = 'passage'
                return pivot
        return None

    def aligned_step(self, nav, reference, applied):
        """Avoid spinning off a narrow route when a checked gait is available."""
        if not (self.precision and self.guard and reference[0] == 0 and reference[1] != 0):
            return reference
        x = nav.tracker.x
        if not .6 < np.linalg.norm(nav.goal.navigation_position_xy - x[:2]) < 2.:
            return reference
        path = local_path(nav)
        dx, dy = path[min(12, len(path)-1)]
        angle = np.arctan2(dy, dx)
        if dx < .3 or abs(angle) > .35:
            return reference
        steps = np.array([[self.minimum, w] for w in (0., .5, -.5)])
        safe = self.shield.feasible(x, steps, measured_velocity=applied, applied_command=applied)
        if np.any(safe):
            choices = steps[np.asarray(safe, bool)]
            return choices[np.argmin(abs(choices[:, 1] - 2*angle))]
        return reference

    def begin_escape(self, nav, reason, now, distance):
        if self.attempts >= 3:
            raise ValueError('stuck_recovery_exhausted')
        # A retry which meets the same depth stop before moving 25 cm
        # supplies negative evidence about the previous scan direction.
        if reason == 'depth' and self.retry_origin is not None and self.direction:
            frame = nav.frame
            if np.linalg.norm(frame.T_odometry_base[:2, 3] - self.retry_origin) < .25:
                self.failed_scan = (frame.odometry_epoch, frame.T_odometry_base.copy(), self.direction)
        self.attempts += 1
        self.retry_origin = self.hold_since = None
        self.probe = None
        self.monitor = ProgressMonitor()
        self.escape.begin(nav, reason, now, distance)
        self.mode = 'stop'
        return np.zeros(2)

    def scan_order(self, frame):
        """Prefer the other turn near an unproductive scan, never skip a shield test."""
        first = (self.attempts - 1) % 2
        if self.failed_scan is not None:
            epoch, previous, turn = self.failed_scan
            current = frame.T_odometry_base
            if (frame.odometry_epoch != epoch
                    or np.linalg.norm(current[:2, 3] - previous[:2, 3]) > 2 * self.half_length
                    or current[:2, 0] @ previous[:2, 0] < .5):
                self.failed_scan = None
            elif self.escape is not None and self.escape.reason == 'depth':
                first = int(turn > 0.)
        return first, 1-first

    def guard_forward(self, nav, applied, now):
        if self.mode == 'probe':
            # Test the heading we will actually drive, including its full
            # braking distance, rather than the previously blocked bend.
            path = np.column_stack((np.arange(31)*.05, np.zeros(31)))
        elif self.mode == 'detour':
            route = np.vstack((nav.tracker.x[:2], self.escape.waypoints[self.escape.index:]))
            path = local_path(nav, route)
        else:
            path = local_path(nav)
        distance, away = obstacle_reading(nav.frame, path, self.half_width + self.margin, nav=nav)
        limit = 0.
        if distance is None:
            self.depth_state = 'missing'
        elif np.isfinite(distance):
            self.obstacle_m = distance
            available = distance - self.half_length - self.margin - .04
            limit = braking_limit(available, 0., self.latency)
            self.depth_state = 'stop' if limit < self.minimum else 'obstacle'
        else:
            self.depth_state = 'clear'
            limit = self.cap

        if limit < self.minimum:
            self.clear_frames = 0
            if self.hold_since is None:
                self.hold_since = now
            if (self.escape is not None and distance is not None
                    and np.linalg.norm(nav.goal.navigation_position_xy - nav.tracker.x[:2]) > 1.5
                    and now - self.hold_since >= 3.):
                return self.begin_escape(nav, 'depth', now, distance)
            # Near a featureless end wall progress can stop before the EKF
            # recognizes arrival. Allow one bounded look around, never push.
            if (self.mode != 'detour' and self.recovery and not self.inspected_goal and distance is not None
                    and distance > np.hypot(self.half_length, self.half_width) + self.margin
                    and len(path) <= 15 and now - self.hold_since >= 1.
                    and self.attempts < 3):
                self.inspected_goal = True
                self.attempts += 1
                self.direction = 0.
                self.mode = 'scan'
                self.deadline = now + 3.2
                self.hold_since = None
                return np.zeros(2)
            if now - self.hold_since >= 3.:
                raise ValueError('depth_guard_' + self.depth_state)
            # A wall in the current heading need not block a turn onto the route.
            # Drop translation first and only pivot within the checked footprint.
            dx, dy = path[min(16, len(path)-1)]
            angle = np.arctan2(dy, dx)
            direction = np.sign(angle) if abs(angle) > .25 else 0.
            if away and now - self.hold_since >= .2 - 1e-8:
                direction = away
            if (distance is not None and distance > np.hypot(self.half_length, self.half_width)
                    and direction and applied[0] <= self.minimum):
                turn = np.array([0., .5 * direction])
                if self.shield.feasible(nav.tracker.x, [turn], measured_velocity=applied,
                                        applied_command=applied)[0]:
                    if (self.mode == 'retry' and self.escape is not None and away
                            and getattr(nav, 'aligned_route', False)
                            and np.linalg.norm(nav.goal.navigation_position_xy - nav.tracker.x[:2]) > 1.5):
                        self.probe = (now, nav.tracker.x[2], nav.frame.T_odometry_base[:2, 3].copy())
                    self.depth_state = 'pivot'
                    return turn
            return np.zeros(2)
        if self.hold_since is not None:
            self.clear_frames += 1
            if self.clear_frames < 2:
                self.depth_state = 'hold'
                return np.zeros(2)
            self.hold_since = None
        if limit < self.target[0]:
            self.depth_state = 'slow'
            return np.array([limit, self.target[1]])
        return self.target

    def probe_reserve(self, nav):
        """Extra room for pose uncertainty, in addition to the body margin."""
        cov = np.asarray(nav.tracker.P, float)
        if (cov.shape != (3, 3) or not np.isfinite(cov).all()
                or not np.allclose(cov, cov.T) or np.linalg.eigvalsh(cov)[0] < -1e-10):
            return None
        # A heading error also moves the farthest corner. Sum the two
        # standard deviations to allow for correlated yaw and translation.
        sigma_xy = np.sqrt(max(0., np.linalg.eigvalsh(cov[:2, :2])[-1]))
        extent = np.hypot(self.half_length + .25, self.half_width)
        uncertainty = 3. * (sigma_xy + extent * np.sqrt(max(0., cov[2, 2])))
        # Enter with at least 10 cm extra. A second scan may find a narrow
        # opening; once inside the probe, keep at least one grid cell extra.
        retrying = self.failed_scan is not None and self.mode == 'probe'
        floor = max(nav.map.config.resolution_m, .05 if retrying else .10)
        return max(floor, uncertainty)

    def probe_clear(self, grid, pose, distance, *, reserve=.10):
        """Test the exact swept rectangle of a straight probe at fixed heading."""
        direction = np.array([np.cos(pose[2]), np.sin(pose[2])])
        padding = self.margin + reserve
        if not clear_segment(grid, pose[:2], direction, distance, self.half_width + padding):
            return False
        # A translating rectangle sweeps one longer rectangle. Its centre
        # advances by half the probe length. Apply the reserve on every
        # side, including the corners and the space ahead of the nose.
        midpoint = np.r_[pose[:2] + direction * (distance / 2), pose[2]]
        safety = dict(body_half_size_m=(self.half_length + distance / 2, self.half_width),
                      margin_m=padding)
        return poses_clear(grid, [midpoint], safety)

    def probe_step(self, nav, applied, now):
        """Do not immediately steer back into a one-sided RGB-D obstruction.

        Try a short straight step only on an open approach. The usual depth
        guard still requires two clear frames and may stop or pivot again.
        """
        since, yaw, origin = self.probe
        x = nav.tracker.x
        remaining = .25 - np.linalg.norm(nav.frame.T_odometry_base[:2, 3]-origin)
        # Keep the probe endpoint fixed. The check covers at least the next
        # control hold, with the dynamic shield handling stopping distance.
        hold = self.minimum * self.shield.options["command_hold_s"]
        reserve = self.probe_reserve(nav)
        if (reserve is not None and remaining > 0. and now - since < 2.4
                and abs(wrap(x[2]-yaw)) < .60
                and self.probe_clear(nav.map, x, max(remaining, hold), reserve=reserve)):
            step = np.array([self.minimum, 0.])
            if self.shield.feasible(x, [step], measured_velocity=applied, applied_command=applied)[0]:
                self.mode = 'probe'
                return step
        self.probe = None
        return None

    def local_reference(self, nav, reference, applied):
        variance = max(nav.tracker.P[0, 0], nav.tracker.P[1, 1])
        extra = 0.
        if variance > .15**2:
            # Only sustain an existing cruise. Require room for two position
            # standard deviations in addition to the body and tracking margin.
            if not (self.sustain and self.guard and variance <= .20**2
                    and applied[0] >= .55 and self.target[0] >= .55):
                return reference.copy()
            x = nav.tracker.x
            delta = nav.goal.navigation_position_xy - x[:2]
            if abs(wrap(np.arctan2(delta[1], delta[0]) - x[2])) > .20:
                return reference.copy()
            extra = 2. * np.sqrt(variance) - .18
        if (reference[0] <= 0 or abs(reference[1]) > .25 or abs(applied[1]) > .25
                or not nav.frame.valid.any()):
            return reference.copy()
        path = local_path(nav)
        if len(path) <= 31:  # Leave the last 1.5 m for terminal alignment.
            return reference.copy()
        self.clear_m = straight_distance(path, nav.tracker.x, nav.map,
                                         self.margin + extra, self.half_width)
        speed = local_speed(self.clear_m, self.target[0], self.minimum, self.cap)
        if extra and self.clear_m < 2.:
            return reference.copy()
        if extra:
            speed = min(speed, applied[0])
        if speed <= self.minimum or frontal_obstacle(nav.frame, maximum_speed_m_s=speed):
            return reference.copy()
        candidate = np.array([speed, reference[1]])
        if self.fast_shield.feasible(nav.tracker.x, [candidate], measured_velocity=applied,
                                     applied_command=applied)[0]:
            self.mode = 'cruise'
            return candidate
        return reference.copy()

    def decide(self, nav, reference, applied, now):
        if self.escape is not None and self.escape.stage is not None:
            if self.mode == 'detour' and self.monitor.observe(now, nav.frame.T_odometry_base[:2, 3]):
                return self.begin_escape(nav, 'stall', now, self.half_length + self.margin)
            target = self.escape.step(nav, self.shield, applied, now)
            if target is not None:
                self.mode = self.escape.stage
                return target
            self.hold_since = None
            self.direction = 0.
            self.mode = 'scan'
            self.deadline = now if self.escape.completed else now + 1.
        if self.mode == 'stop' and now >= self.deadline:
            self.mode = 'scan'
            self.deadline = now + 1.
        if self.mode == 'scan':
            if now < self.deadline:
                turns = np.array([[0., .5], [0., -.5]])
                safe = self.shield.feasible(nav.tracker.x, turns, measured_velocity=applied,
                                            applied_command=applied)
                if not self.direction:
                    for index in self.scan_order(nav.frame):
                        if safe[index]:
                            self.direction = turns[index, 1]
                            break
                if self.direction and safe[int(self.direction < 0)]:
                    return np.array([0., self.direction])
            # Even if rotation is unsafe, obtain a fresh route from the latest estimate.
            nav.plan()
            self.mode = 'replan'
            self.retry_origin = nav.frame.T_odometry_base[:2, 3].copy()
            self.deadline = now + 5.
            self.monitor = ProgressMonitor()
            return np.zeros(2)
        if self.mode == 'stop':
            return np.zeros(2)

        if self.recovery and self.monitor.observe(now, nav.frame.T_odometry_base[:2, 3]):
            if (self.escape is not None
                    and np.linalg.norm(nav.goal.navigation_position_xy - nav.tracker.x[:2]) > 1.5):
                return self.begin_escape(nav, 'stall', now, self.half_length + self.margin)
            if self.attempts >= 3:
                raise ValueError('stuck_recovery_exhausted')
            self.attempts += 1
            self.mode = 'stop'
            self.deadline = now + .6
            self.direction = 0.
            return np.zeros(2)

        if self.retry_origin is not None:
            # Count resumed motion only after a real odometry displacement. A plan
            # refresh, an EKF correction or rotating in place cannot satisfy it.
            delta = nav.frame.T_odometry_base[:2, 3] - self.retry_origin
            if np.linalg.norm(delta) >= .25:
                self.resumed += 1
                self.retry_origin = None
                self.probe = None
            elif now >= self.deadline:
                raise ValueError('recovery_no_progress')
            else:
                if self.probe is not None:
                    step = self.probe_step(nav, applied, now)
                    if step is not None:
                        return step
                # After a terminal scan, take the shorter turn back to the
                # goal. Avoid fast pivots next to the wall. Retain both guards.
                if self.precision and self.inspected_goal and reference[0] == 0:
                    x = nav.tracker.x
                    delta = nav.goal.navigation_position_xy - x[:2]
                    error = wrap(np.arctan2(delta[1], delta[0]) - x[2])
                    if np.linalg.norm(delta) < .6 and abs(error) > .4:
                        reference = np.array([0., .5 * np.sign(error)])
                safe = self.shield.feasible(nav.tracker.x, [reference], measured_velocity=applied,
                                            applied_command=applied)
                self.mode = 'retry' if safe[0] else 'blocked'
                return reference.copy() if safe[0] else np.zeros(2)

        self.mode = 'normal'
        if self.center and getattr(nav, "aligned_route", False):
            self.mode = "passage"
            terminal = nav.terminal_command()
            if terminal is not None:
                return terminal
            pose = nav.tracker.x
            route = nav.remaining_route
            nearest = np.argmin(np.linalg.norm(route-pose[:2], axis=1))
            delta = along(route[nearest:], .32) - pose[:2]
            angle = wrap(np.arctan2(delta[1], delta[0])-pose[2])
            return np.array([self.minimum if abs(angle) < .34 else 0., np.clip(1.6*angle, -1., 1.)])
        if self.direct and self.guard:
            step = self.direct_step(nav, applied)
            if step is not None:
                return step
        if self.local:
            if self.center and self.guard:
                step = self.passage_step(nav, applied, reference)
                if step is not None:
                    return step
            if reference[0] == 0:
                return self.aligned_step(nav, reference, applied)
            return self.local_reference(nav, reference, applied)
        if self.speed:
            for speed in (1., .8, .5):
                shield = self.fast_shield if max(speed, applied[0]) > .5 else self.shield
                if speed <= self.cap and cruise_allowed(
                        nav, reference, applied, shield, speed, early_cruise=self.early_cruise):
                    self.mode = 'cruise'
                    return np.array([speed, reference[1]])
        return reference.copy()

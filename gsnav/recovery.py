"""Bounded reverse and local bypass for the simulated Go2."""
from collections import deque

import numpy as np

from ..geometry import wrap


def heading(yaw):
    return np.array([np.cos(yaw), np.sin(yaw)])


def reverse_clear(nav, shield, trail, remaining):
    """Require a recent traversed centerline AND a swept map footprint."""
    if not trail or max(nav.tracker.P[0, 0], nav.tracker.P[1, 1]) > .20**2:
        return False
    odom = nav.frame.T_odometry_base
    axis = odom[:2, 0]
    distances = np.arange(0., remaining + .15, .025)
    points = odom[:2, 3] - distances[:, None] * axis
    history = np.array([xy for _, xy in trail])
    if np.any(np.min(np.linalg.norm(points[:, None] - history, axis=2), axis=1) > .10):
        return False
    pose = nav.tracker.x
    for xy in pose[:2] - distances[:, None] * heading(pose[2]):
        if not shield.pose_clear(np.r_[xy, pose[2]], shield.footprint):
            return False
    return True


def bypass(nav, obstacle, axis, previous_side):
    """Score two doglegs by clearance, progress and reuse of the failed side."""
    grid = nav.map
    start = nav.tracker.x[:2]
    goal = nav.goal.navigation_position_xy
    normal = np.array([-axis[1], axis[0]])
    candidates = []
    for side in (1, -1):
        for offset in (.85, 1.1):
            lateral = normal * side * offset
            entry = start + .12 * axis + lateral
            exit_xy = obstacle + .85 * axis + lateral
            route = np.array([start, entry, exit_xy])
            if not all(grid.line_clear(a, b) for a, b in zip(route, route[1:])):
                continue
            samples = np.vstack([np.linspace(a, b, 40) for a, b in zip(route, route[1:])])
            clearance = grid.clearance[tuple(grid.cells(samples).T)].min()
            if clearance < .48 or np.min(np.linalg.norm(samples - obstacle, axis=1)) < .65:
                continue
            cost = (offset + np.linalg.norm(exit_xy-goal) - min(clearance, 1.)
                    + 2. * (side == previous_side))
            candidates.append((cost, side, route[1:]))
    if not candidates:
        return 0, None
    _, side, waypoints = min(candidates, key=lambda item: item[0])
    return side, waypoints


class Escape:
    """Temporary route. Never change the shared map or image goal."""
    def __init__(self):
        self.trail = deque()
        self.stage = None
        self.side = 0
        self.waypoints = None
        self.reason = None
        self.backed = 0.
        self.epoch = None

    def observe(self, frame, now):
        if frame.odometry_epoch != self.epoch:
            self.__init__()
            self.epoch = frame.odometry_epoch
        while self.trail and now - self.trail[0][0] > 10.:
            self.trail.popleft()
        if self.stage is None:
            self.trail.append((now, frame.T_odometry_base[:2, 3].copy()))

    def begin(self, nav, reason, now, distance):
        self.reason = reason
        x = nav.tracker.x
        self.axis = heading(x[2])
        self.obstacle = x[:2] + distance * self.axis
        self.waypoints = None
        self.backed = 0.
        self.stage = 'stop'
        self.deadline = now + .6
        self.index = 0
        self.completed = False

    def step(self, nav, shield, applied, now):
        odom = nav.frame.T_odometry_base
        if self.stage == 'stop':
            if now < self.deadline:
                return np.zeros(2)
            self.origin = odom[:2, 3].copy()
            self.back_axis = odom[:2, 0].copy()
            self.deadline = now + 1.6
            self.stage = 'reverse'
        if self.stage == 'reverse':
            self.backed = float((self.origin - odom[:2, 3]) @ self.back_axis)
            if (now < self.deadline and -.04 <= self.backed < .26
                    and self.back_axis @ odom[:2, 0] > .96
                    and reverse_clear(nav, shield, self.trail, .26 - self.backed)):
                return np.array([-.35, 0.])
            self.stage = 'settle'
            self.deadline = now + .4
            return np.zeros(2)
        if self.stage == 'settle':
            if now < self.deadline:
                return np.zeros(2)
            self.side, self.waypoints = bypass(nav, self.obstacle, self.axis, self.side)
            if self.waypoints is None:
                self.stage = None
                return None
            self.stage = 'detour'
            self.deadline = now + 16.
        if now >= self.deadline:
            self.stage = None
            return None
        x = nav.tracker.x
        delta = self.waypoints[self.index] - x[:2]
        if np.linalg.norm(delta) < .18:
            self.index += 1
            if self.index == len(self.waypoints):
                self.completed = True
                self.stage = None
                return None
            delta = self.waypoints[self.index] - x[:2]
        angle = wrap(np.arctan2(delta[1], delta[0]) - x[2])
        if abs(angle) > .38:
            target = np.array([0., np.sign(angle) * .75])
        else:
            target = np.array([.35, np.clip(1.5 * angle, -.5, .5)])
        if not shield.feasible(x, [target], measured_velocity=applied, applied_command=applied)[0]:
            self.stage = None
            return None
        return target

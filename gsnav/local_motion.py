"""Local speed limits and RGB-D checks in the robot's horizontal frame."""
import math

import numpy as np
from scipy.spatial import cKDTree


def local_path(nav, route=None):
    """Sample only the next 3.5 m at 5 cm spacing, anchored at the EKF pose."""
    x = nav.tracker.x
    if route is None:
        route = nav.guide.route
    nearest = np.argmin(np.linalg.norm(route - x[:2], axis=1))
    c, s = np.cos(x[2]), np.sin(x[2])
    points = (route[nearest:] - x[:2]) @ np.array([[c, -s], [s, c]])
    points = np.vstack(([0., 0.], points))
    length = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.r_[True, length > 1e-6]
    distance = np.r_[0., length.cumsum()][keep]
    samples = np.arange(0., min(3.5, distance[-1]) + 1e-8, .05)
    return np.column_stack([np.interp(samples, distance, p) for p in points[keep].T])


def straight_distance(path, pose, grid, margin, half_width):
    """Look for a passable local chord, ignoring small grid zigzags."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    rotation = np.array([[c, s], [-s, c]])
    cells = grid.cells(pose[:2] + path @ rotation)
    inside = ((cells >= 0) & (cells < grid.free.shape)).all(axis=1)
    clear = np.zeros(len(path))
    ids = tuple(cells[inside].T)
    clear[inside] = np.where(grid.free[ids], grid.clearance[ids], 0.)
    # Do not cut across an obstacle even if the planner routes around it.
    for i in range(len(path)-1, 18, -2):
        endpoint = path[i]
        length = np.linalg.norm(endpoint)
        if length < .9 or endpoint[0] < .98 * length:
            continue
        normal = np.array([-endpoint[1], endpoint[0]]) / length
        if np.max(np.abs(path[:i+1] @ normal)) > .25:
            continue
        chord = np.linspace([0., 0.], endpoint, i+1)
        ray = chord.copy()
        ray[:, 1] = 0.
        # Include the current heading through a full braking manoeuvre.
        probe = np.vstack((chord, ray[:41]))
        ij = grid.cells(pose[:2] + probe @ rotation)
        if np.any(ij < 0) or np.any(ij >= grid.free.shape):
            continue
        ids = tuple(ij.T)
        if not grid.free[ids].all():
            continue
        # Extra lateral allowance for pose error and gait sway at speed.
        needed = half_width + margin + (.32 if length >= 3 else .25 if length >= 2 else .18)
        if min(clear[:i+1].min(), grid.clearance[ids].min()) >= needed:
            return float(length)
    return 0.


def braking_limit(distance, end_speed, latency=.30, deceleration=1.):
    """Solve v*latency + (v² - end_speed²)/(2*a) <= available distance."""
    lag = latency * deceleration
    return max(0., math.sqrt(lag**2 + end_speed**2 + 2*deceleration*max(distance, 0.)) - lag)


def local_speed(distance, previous, minimum, cap):
    # Hysteresis applies to entering a faster tier, never to the braking limit.
    tier = minimum
    for length, speed in ((1., .55), (2., .8), (3., 1.)):
        if distance >= length - (.15 if previous >= speed else 0.):
            tier = speed
    return min(cap, tier, max(minimum, braking_limit(distance - .55, minimum)))


def floor_returns(level, grid, pose):
    """Estimate a horizontal floor in gravity-aligned camera points.

    Some scans render a raised, slightly rippled floor. Require broad support
    across and along the corridor before discarding any low returns.
    """
    x, y, z = level.T
    patch = (x > .32) & (x < 1.6) & (abs(y) < .35) & (z > -.34) & (z < -.04)
    mask = np.zeros(len(x), dtype=bool)
    if patch.sum() < 80:
        return mask
    height = np.median(z[patch])
    near = abs(z - height) <= .045
    support = patch & near
    if support.sum() < .7 * patch.sum():
        return mask
    # Reject walls, isolated ledges and narrow strips. Check both sides at
    # multiple distances so a distant floor cannot validate a near wall.
    for side in (y < -.08, y > .08):
        samples = x[support & side]
        if len(samples) < 20 or np.ptp(np.percentile(samples, [5, 95])) < .4:
            return mask
    ids = np.flatnonzero((z <= height + .045) & (z < -.035) & (x > .32) & (x < 1.6) & (abs(y) < .35))
    c, s = np.cos(pose[2]), np.sin(pose[2])
    cells = grid.cells(pose[:2] + level[ids, :2] @ np.array([[c, s], [-s, c]]))
    inside = ((cells >= 0) & (cells < grid.free.shape)).all(axis=1)
    mask[ids[inside]] = grid.free[tuple(cells[inside].T)]
    return mask


def obstacle_reading(frame, path, half_width, *, nav=None):
    """Nearest supported obstacle along the route or immediate line of travel.

    Distance is None for insufficient depth, infinity for no supported obstacle.
    The second result suggests a pivot away from a one-sided obstruction.
    """
    depth = frame.depth_m[::4, ::4]
    good = frame.valid[::4, ::4] & np.isfinite(depth) & (depth > .07)
    h, w = depth.shape
    if good[h//4:3*h//4, w//3:2*w//3].mean() < .05:
        return None, 0
    y, x = np.nonzero(good & (depth < 4.))
    z = depth[y, x]
    K = frame.K
    rays = np.column_stack(((4*x-K[0, 2])/K[0, 0]*z, (4*y-K[1, 2])/K[1, 1]*z, z))
    mount = frame.T_base_camera
    body = rays @ mount[:3, :3].T + mount[:3, 3]
    # Remove roll/pitch using measured odometry so the floor is not a wall.
    R = frame.T_odometry_base[:3, :3]
    yaw = math.atan2(R[1, 0], R[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    level = body @ R.T @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    keep = (level[:, 0] > .32) & (level[:, 2] > -.18) & (level[:, 2] < .34)
    if nav is not None and nav.tracker.x is not None and keep.any():
        keep &= ~floor_returns(level, nav.map, nav.tracker.x)
    xy = level[keep, :2]
    if len(xy) < 8:
        return math.inf, 0
    lateral, index = cKDTree(path).query(xy)
    # Do not extrapolate a curved path beyond the last observed waypoint.
    along = np.where(lateral <= half_width, index*.05, np.inf)
    front = (xy[:, 0] <= 1.5) & (abs(xy[:, 1]) <= half_width)
    along[front] = np.minimum(along[front], xy[front, 0])
    # Require a cluster in range, not a single noisy return.
    distances = np.sort(along[np.isfinite(along)])
    if len(distances) >= 8:
        groups = np.flatnonzero(distances[7:] - distances[:-7] <= .10)
        if len(groups):
            nearest = float(distances[groups[0]])
            # Turn away only if the near returns leave the opposite half clear.
            near = xy[along <= nearest + .12, 1]
            pivot = 0
            if np.percentile(near, 10) > .04:
                pivot = -1
            elif np.percentile(near, 90) < -.04:
                pivot = 1
            return nearest, pivot
    return math.inf, 0

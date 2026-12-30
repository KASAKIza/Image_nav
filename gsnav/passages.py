"""Fit approaches through narrow passages and use room between bottlenecks."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d


def interior_lanes(grid, points, safety, clearance):
    """Explore bends and wide sections even when both ends share tight doors.

    Probe both normals up to one body length. Stop each ray at the first
    constrained cell, then taper the shift at the endpoints. These proposals
    must still pass a full swept-body check after smoothing.
    """
    step = grid.config.resolution_m
    half = np.asarray(safety["body_half_size_m"]) + safety["margin_m"]
    arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if arc[-1] < 2*half[0]:
        return
    distance = np.linspace(0., arc[-1], int(np.ceil(arc[-1]/(3*step)))+1)
    center = np.column_stack([np.interp(distance, arc, column) for column in points.T])
    tangent = gaussian_filter1d(center, 2., axis=0, order=1, mode="nearest")
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    taper = np.minimum(1., np.minimum(distance, arc[-1]-distance)/(2*half[0]))
    probes = np.arange(step/2, 2*half[0], step/2)
    widths = []
    for sign in (-1, 1):
        offsets = sign*normal[:, None]*probes[None, :, None]
        cells = grid.cells((center[:, None]+offsets).reshape(-1, 2))
        inside = ((cells >= 0) & (cells < grid.free.shape)).all(axis=1)
        ids = tuple(cells[inside].T)
        inside[inside] = grid.free[ids] & (clearance[ids] > np.linalg.norm(half))
        room = np.logical_and.accumulate(inside.reshape(len(center), -1), axis=1)
        widths.append(room.sum(axis=1)*(step/2)*taper)
    # A door may require a straight approach. Reserve half the padded length
    # plus a smoothing radius so the turn starts after the rear leaves it.
    reach = int(np.ceil((half[0]+half[1])/distance[1]))
    guarded = minimum_filter1d(widths, size=2*reach+1, axis=1)
    for spans, profiles in ((widths, ((.6, safety["body_half_size_m"][0]), (.8, half[0]))),
                            (guarded, ((.6, half[1]), (.8, half[1])))):
        for sign, width in zip((-1, 1), spans):
            if not np.any(width):
                continue
            for fraction, sigma in profiles:
                shifted = center + normal*(sign*fraction*width)[:, None]
                line = gaussian_filter1d(shifted, sigma/distance[1], axis=0, mode="nearest")
                line[[0, -1]] = points[[0, -1]]
                yield line


def sustained_bends(points, reach, min_span):
    """Locate sustained turns over 45 degrees, filtering out grid stair steps."""
    arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]

    def interpolate(distance):
        return np.column_stack([np.interp(distance, arc, column) for column in points.T])

    before = points - interpolate(arc-reach)
    after = interpolate(arc+reach) - points
    # A negative dot product denotes a turn exceeding 90 degrees. Otherwise
    # the cross product exceeds the dot product at turns larger than 45.
    cross = before[:, 0]*after[:, 1] - before[:, 1]*after[:, 0]
    interior = (arc >= reach) & (arc <= arc[-1]-reach)
    sharp = interior & (np.abs(cross) > np.sum(before*after, axis=1))
    first = np.flatnonzero(sharp & ~np.r_[False, sharp[:-1]])
    last = np.flatnonzero(sharp & ~np.r_[sharp[1:], False])
    for i, j in zip(first, last):
        if arc[j]-arc[i] < min_span:
            sharp[i:j+1] = False
    return sharp


def approach_windows(points, tight, lookahead, *, recovering=False):
    """Give a sharp approach room to align before reaching a constriction.

    Measure along the planned route. A nearby passage behind a wall must not
    trigger a turn. The extra lead grows with the turn before the entrance.
    """
    delta = np.diff(points, axis=0)
    arc = np.r_[0., np.linalg.norm(delta, axis=1).cumsum()]
    heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    turn = np.r_[0., np.abs(np.diff(heading)).cumsum(), 0.]
    turn[-1] = turn[-2]
    entrances = np.flatnonzero(tight & ~np.r_[False, tight[:-1]])
    exits = np.flatnonzero(tight & ~np.r_[tight[1:], False])
    windows = []
    for first, last in zip(entrances, exits):
        # The turn at the first in-range knot counts too, including when
        # the incoming segment starts outside the distance window.
        prev = max(0, np.searchsorted(arc, arc[first]-2.5*lookahead) - 1)
        curve = min(1., (turn[first]-turn[prev]) / (np.pi/4))
        # Keep the depth-aware local guide in charge in open space. One
        # extra lookahead is enough to commit before a right-angle turn.
        # After a stall the robot may be pointing away from the new route.
        # Reserve an extra view to realign before a tight bend.
        lead = (2.+curve*(2. if recovering else 1.))*lookahead
        windows.append((arc[first]-lead, arc[last]+2.*lookahead))
    return arc, windows


def _transverse_bounds(grid, points, axis):
    """Contiguous free intervals, never the far side of a wall or unknown cell."""
    step = grid.config.resolution_m
    cells = grid.cells(points)
    normal = np.eye(2, dtype=int)[1-axis]
    offsets = np.arange(1, int(np.ceil(.8/step))+1)[:, None] * normal

    def side(sign):
        scan = cells[:, None] + sign * offsets
        free = ((scan >= 0) & (scan < grid.free.shape)).all(axis=2)
        free[free] = grid.free[tuple(scan[free].T)]
        count = np.cumprod(free, axis=1).sum(axis=1)
        return grid.world(cells)[:, 1-axis] + sign * (count+.5)*step

    return side(-1), side(1)


def passage_lines(grid, points, clearance, safety, extension):
    """Find an approximately centred straight chord across each constriction.

    The dominant axis parameterizes the local path. For every candidate slope,
    intersect the transverse bands of the successive cells, allowing for the
    slope across a full cell. The largest overlap gives a robust intercept.
    This is only a proposal. The planner must still sweep the oriented body.
    """
    step = grid.config.resolution_m
    gap = clearance[tuple(grid.cells(points).T)]
    half_width = safety["body_half_size_m"][1] + safety["margin_m"]
    narrow = np.flatnonzero(gap < half_width + .14)
    if len(narrow) < 3:
        return
    for run in np.split(narrow, np.flatnonzero(np.diff(narrow)*step > .35)+1):
        first, last = run[[0, -1]]
        if len(run) < 3 or first == 0 or last == len(points)-1:
            continue
        axis = np.argmax(abs(points[last]-points[first]))
        direction = np.sign(points[last, axis]-points[first, axis])
        if direction == 0:
            continue
        extra = round(extension/step)
        i, j = max(1, first-extra), min(len(points)-2, last+extra)
        part = points[i:j+1]
        u = (part[:, axis] - points[run, axis].mean()) * direction
        lo, hi = _transverse_bounds(grid, part, axis)
        if np.min(hi-lo) > half_width:
            continue  # A wall on just one side is not a doorway.
        slopes = np.linspace(-1., 1., 401)
        offset = u[None] * slopes[:, None]
        lower = (lo-offset).max(axis=1) + abs(slopes)*step/2
        upper = (hi-offset).min(axis=1) - abs(slopes)*step/2
        best = np.argmax(upper - lower - .08*abs(slopes))
        if upper[best] < lower[best]:
            continue
        line = part[[0, -1]].copy()
        line[:, 1-axis] = (lower[best]+upper[best])/2 + slopes[best]*u[[0, -1]]
        yield i, j, line


def corner_arcs(grid, raw, clearance, safety):
    """Allow an extra bend outside a door when the near end needs a sharp turn."""
    half = safety["body_half_size_m"][0]
    length = half + safety["margin_m"]
    gates = list(passage_lines(grid, raw, clearance, safety, 1.36*length))
    if len(gates) != 1:
        return
    _, _, line = gates[0]
    axis = line[1]-line[0]
    length_m = np.linalg.norm(axis)
    if length_m < 1e-8:
        return
    axis /= length_m
    normal = np.array([-axis[1], axis[0]])
    offset = raw[[0, -1]] - line
    side = int(np.argmax(abs(offset @ normal) / np.maximum(.1, abs(offset @ axis))))
    turn = normal * np.sign(offset[side] @ normal)
    # Roll into the bottleneck with a shallow tangent. Place the extra knot
    # toward the open part of the approach, where the chassis can rotate.
    for shift in (.28, .39):
        for tilt in (0., -.045, .045):
            a, b = line
            trim = half*axis - length*tilt*normal
            lane = [a+trim, b-trim]
            outside = lane[side] + (2*side-1)*(length+safety["margin_m"])*axis + length*shift*turn
            lane.insert(side*2, outside)
            yield np.vstack((raw[0], lane, raw[-1]))

"""Diverse global routes on a single Go2 layout, checked against the swept body."""
from dataclasses import dataclass, replace
from itertools import product

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..geometry import wrap
from .layout import poses_clear
from .passages import corner_arcs, interior_lanes, passage_lines, sustained_bends


@dataclass(frozen=True)
class Route:
    points: np.ndarray
    length_m: float
    clearance_m: float
    score: float
    turn_rad: float
    aligned: bool = False
    final_pivot: np.ndarray | None = None


def _clearance(grid):
    free = np.pad(grid.floor & ~grid.obstacles, 1)
    return distance_transform_edt(free)[1:-1, 1:-1] * grid.config.resolution_m


def _edges(free):
    """Undirected half-graph. Diagonals need both cardinal neighbours."""
    ids = np.arange(free.size, dtype=np.int32).reshape(free.shape)
    u, v, cost = [], [], []
    for dx, dy in ((0, 1), (1, 0), (1, 1), (1, -1)):
        x = slice(0, free.shape[0]-dx)
        y = slice(max(0, -dy), min(free.shape[1], free.shape[1]-dy))
        i = slice(dx, None)
        j = slice(max(0, dy), min(free.shape[1], free.shape[1]+dy))
        valid = free[x, y] & free[i, j]
        if dx and dy:
            valid &= free[i, y] & free[x, j]
        u.append(ids[x, y][valid])
        v.append(ids[i, j][valid])
        cost.append(np.full(len(u[-1]), np.hypot(dx, dy)))
    return np.concatenate(u), np.concatenate(v), np.concatenate(cost)


def _search(edges, weights, start, goal):
    u, v, cost = edges
    w = weights.ravel()
    graph = csr_matrix((cost * (w[u]+w[v])/2, (u, v)), shape=(w.size, w.size))
    source, target = np.ravel_multi_index(np.array([start, goal]).T, weights.shape)
    distances, parent = dijkstra(graph, directed=False, indices=source, return_predecessors=True)
    if not np.isfinite(distances[target]):
        raise ValueError("起点和终点不连通")
    path = [target]
    while path[-1] != source:
        path.append(parent[path[-1]])
    return np.array(np.unravel_index(path[::-1], weights.shape)).T


def _round_corners(points):
    for _ in range(2):
        delta = np.diff(points, axis=0)
        dist = np.linalg.norm(delta, axis=1, keepdims=True)
        trim = delta * np.minimum(.25, .15 / np.maximum(dist, 1e-9))
        mid = np.stack((points[:-1] + trim, points[1:] - trim), axis=1)
        points = np.vstack((points[0], mid.reshape(-1, 2), points[-1]))
    return points


def _padded_radius(safety):
    return np.linalg.norm(np.asarray(safety["body_half_size_m"]) + safety["margin_m"])


def _checked(grid, path, yaw, safety, clearance):
    """Sweep each segment and its preceding pivot. Pad by half a sampling step."""
    step = grid.config.resolution_m / 2
    radius = _padded_radius(safety)
    pieces, pivots = [], []
    turn = 0.
    for a, b in zip(path, path[1:]):
        delta = b-a
        length = np.linalg.norm(delta)
        if length < 1e-9:
            continue
        heading = np.arctan2(delta[1], delta[0])
        change = wrap(heading-yaw)
        turn += abs(change)
        if abs(change) > 1e-6:
            angles = yaw + np.linspace(0., change, int(np.ceil(abs(change)*radius/step))+1)
            pivots.append(np.column_stack((np.tile(a, (len(angles), 1)), angles)))
        n = int(np.ceil(length/step))
        pieces.append(np.column_stack((np.linspace(a, b, n, endpoint=False), np.full(n, heading))))
        yaw = heading
    if not pieces:
        return None
    poses = np.vstack([*pieces, [*path[-1], yaw]])
    indices = grid.cells(poses[:, :2])
    if (indices < 0).any() or (indices >= grid.free.shape).any() or not grid.free[tuple(indices.T)].all():
        return None
    all_poses = np.vstack([poses, *pivots])
    # Centres far enough from any cell boundary admit every body orientation.
    local = clearance[tuple(grid.cells(all_poses[:, :2]).T)] <= radius+4*step
    if local.any() and not poses_clear(grid, all_poses[local], safety, padding=step/2):
        return None
    points = poses[:, :2]
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    gap = float(clearance[tuple(indices.T)].min())
    return Route(points, length, gap, length + .12 * turn + .30 / max(gap, step), float(turn))


def _different(a, b):
    # Compare geometry, not the order or density of sampled route vertices.
    def distance(p, q):
        return cKDTree(p).query(q)[0]
    offsets = np.r_[distance(a, b), distance(b, a)]
    return offsets.max() >= .32 and offsets.mean() >= .08


def _goal_entries(grid, raw, safety, clearance):
    """Back out of a wall-side goal along headings that leave room for the body."""
    length = safety["body_half_size_m"][0] + safety["margin_m"]
    radius = _padded_radius(safety)
    if clearance[tuple(grid.cells(raw[-1]))] >= radius + grid.config.resolution_m:
        yield None
        return
    distance = length * 1.65
    near = np.argmin(abs(np.linalg.norm(raw - raw[-1], axis=1) - distance))
    delta = raw[-1] - raw[near]
    heading = np.arctan2(delta[1], delta[0])
    angles = np.deg2rad(np.arange(-180, 180, 5))
    count = 0
    for angle in angles[np.argsort(abs(wrap(angles-heading)))]:
        pivot = raw[-1] - distance*np.array([np.cos(angle), np.sin(angle)])
        if not grid.line_clear(pivot, raw[-1]):
            continue
        if _checked(grid, [pivot, raw[-1]], angle, safety, clearance) is not None:
            yield pivot
            count += 1
            if count == 4:
                break


def _join(points, a, b, tolerance):
    """Simplify just the free approach, retaining the two prescribed endpoints."""
    if len(points) < 2 or np.isinf(tolerance):
        return np.array([a, b])
    raw = np.vstack((a, points, b)).astype(np.float32)
    line = cv2.approxPolyDP(raw, tolerance, False).reshape(-1, 2).astype(float)
    if len(line) < 2:
        return np.array([a, b])
    line[0], line[-1] = a, b
    return line


def passage_route(grid, raw, yaw, safety, clearance=None):
    """Replace grid stair steps in bottlenecks with aligned entry and exit legs."""
    if clearance is None:
        clearance = _clearance(grid)
    length = safety["body_half_size_m"][0] + safety["margin_m"]
    skip = round(length/grid.config.resolution_m)
    for arc in corner_arcs(grid, raw, clearance, safety):
        route = _checked(grid, _round_corners(arc), yaw, safety, clearance)
        if route is not None:
            return replace(route, aligned=True)
    for extension in (1.8*length, length, .6*length, 1.45*length, None):
        if extension is None:
            # A destination can constrain the final heading even without a
            # doorway. Move the pivot back until there is space for the turn.
            delta = raw[-1] - raw[-2]
            angle = np.arctan2(delta[1], delta[0])
            if poses_clear(grid, [[*raw[-1], angle]], safety, padding=grid.config.resolution_m/4):
                break
            gates = []
            entries = [p for p in _goal_entries(grid, raw, safety, clearance) if p is not None]
            pivots = (raw[-1] + k * (p-raw[-1]) for k in (1., 1.5, 2.25, 3.4) for p in entries)
        else:
            gates = list(passage_lines(grid, raw, clearance, safety, extension))
            if not gates:
                continue
            pivots = _goal_entries(grid, raw, safety, clearance)
        for pivot in pivots:
            if pivot is not None and not grid.is_free(pivot):
                continue
            for tol in (.145, .075, np.inf):
                parts = [raw[0]]
                start = 1
                for i, j, line in gates:
                    parts.extend(_join(raw[start:max(0, i-skip)], parts[-1], line[0], tol)[1:])
                    parts.append(line[1])
                    start = j + skip
                if pivot is None:
                    parts.extend(_join(raw[start:-1], parts[-1], raw[-1], tol)[1:])
                    path = _round_corners(np.array(parts))
                else:
                    stop = max(0, np.argmin(np.linalg.norm(raw-pivot, axis=1))-skip)
                    tail = _join(raw[start:stop], parts[-1], pivot, tol)
                    path = np.vstack((_round_corners(np.vstack([parts, tail[1:-1]])), pivot, raw[-1]))
                route = _checked(grid, path, yaw, safety, clearance)
                if route is not None:
                    return replace(route, aligned=True, final_pivot=pivot)
    return None


def smooth_bends(grid, raw, yaw, safety, lookahead):
    """Round a persistent bend of a single grid path only after a full sweep."""
    if not sustained_bends(raw, lookahead, safety["body_half_size_m"][1]).any():
        return None
    clearance = _clearance(grid)
    for tolerance in (.12, .08, .055, .16):
        knots = cv2.approxPolyDP(raw.astype(np.float32), tolerance, False).reshape(-1, 2).astype(float)
        knots[[0, -1]] = raw[[0, -1]]
        route = _checked(grid, _round_corners(knots), yaw, safety, clearance)
        if route is not None:
            return route
    return None


def _knots(points):
    """Discard only collinear samples when rechecking an unchanged section."""
    if len(points) <= 2:
        return points
    delta = np.diff(points, axis=0)
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    return points[np.r_[True, abs(wrap(np.diff(angle))) > 1e-6, True]]


def route_clear(grid, remaining, yaw, safety):
    """Recheck a stored route after a map edit, including turns and the footprint."""
    if remaining is None or len(remaining) < 2:
        return False
    points = _knots(np.asarray(remaining, float))
    return _checked(grid, points, yaw, safety, _clearance(grid)) is not None


def _offsets(grid, points, arc, i, j, profiles):
    """Move a section sideways, preserving its endpoints and the rest of the route."""
    chord = points[j] - points[i]
    span = arc[j] - arc[i]
    length = np.linalg.norm(chord)
    if span < 1.45 or length < 1.:
        return
    normal = np.array([-chord[1], chord[0]]) / length
    # An interior offset has flat tangents at both ends. Include its peak.
    diameter = 2*(grid.config.robot_radius_m + grid.config.margin_m)
    n = 4*int(np.ceil(span/diameter)) if i else int(np.ceil(span/.17))
    t = np.linspace(0., 1., n+1)
    curve = np.column_stack([np.interp(arc[i]+t*span, arc, col) for col in points.T])
    head = _knots(points[:i+1])
    tail = _knots(points[j:])
    for offset, peak in profiles:
        if i:
            u = (t-peak) / np.where(t < peak, peak, 1.-peak)
            profile = np.cos(.5*np.pi*u)**2
        else:
            profile = np.where(t <= peak, np.sin(.5*np.pi*t/peak),
                               .5+.5*np.cos(np.pi*(t-peak)/(1-peak)))
        for sign in (-1, 1):
            lane = curve + sign*offset*profile[:, None]*normal
            if grid.is_free(lane[np.argmax(profile)]):
                yield np.vstack((head, lane[1:-1], tail))


def _inset_lanes(grid, points, safety, clearance):
    """Try a checked pivot on a straight, or bend only in open intervals between doors."""
    radius = grid.config.robot_radius_m + grid.config.margin_m
    length, width = np.asarray(safety["body_half_size_m"]) + safety["margin_m"]
    if len(_knots(points)) == 2:
        chord = points[-1] - points[0]
        distance = np.linalg.norm(chord)
        if distance < 2*length:
            return
        lateral = radius*np.array([-chord[1], chord[0]]) / distance
        for t in np.linspace(.2, .8, 5):
            for side in (-1, 1):
                yield np.array([points[0], points[0] + t*chord + side*lateral, points[-1]])
        return
    arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    gap = clearance[tuple(grid.cells(points).T)]
    tight = np.flatnonzero(gap <= radius + grid.config.resolution_m)
    for a, b in zip(np.r_[0, tight], np.r_[tight, len(points)-1]):
        if arc[b]-arc[a] < 4*length:
            continue
        for front, rear in product((1., 2.), (.5, 1.)):
            i, j = np.searchsorted(arc, [arc[a]+front*length, arc[b]-rear*length])
            profiles = ((d, p) for p in (.5, .25, .75) for d in (radius, 2*width, 3*width))
            yield from _offsets(grid, points, arc, i, j, profiles)


def _lane_changes(grid, seed, clearance):
    """Vary the open approaches while retaining the tightest passage."""
    points = seed.points
    s = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    gap = clearance[tuple(grid.cells(points).T)]
    inside = np.flatnonzero((s > .6) & (s < s[-1]-.6))
    if not len(inside):
        return
    throat = inside[np.argmin(gap[inside])]
    narrow = inside[gap[inside] <= max(.385, gap[throat]+grid.config.resolution_m/2)]
    breaks = np.flatnonzero(np.diff(s[narrow]) > .30) + 1
    run = next(section for section in np.split(narrow, breaks) if throat in section)
    spans = (s[run[0]], s[-1]-s[run[-1]])
    profiles = ((.45, .28), (.42, .33), (.42, .18), (.8, .42), (.8, .30), (.93, .33))
    for end in np.argsort(spans)[::-1]:
        if spans[end] < 1.7 or (end and seed.final_pivot is not None):
            continue
        q = points[::-1] if end else points
        distance = s[-1]-s[::-1] if end else s
        for buffer in (.10, .40, .75):
            join = np.searchsorted(distance, min(spans[end], 5.2)-buffer)
            for path in _offsets(grid, q, distance, 0, join, profiles):
                yield path[::-1] if end else path


def _add_alternatives(grid, start, routes, safety, clearance, *, preserve_gap=False, extra=()):
    """Rank safe approaches by the same score as the initial global routes."""
    options, seeds = [], (*routes, *extra)
    while len(routes) < 3:
        for seed in seeds:
            for points in _lane_changes(grid, seed, clearance):
                alt = _checked(grid, points, start[2], safety, clearance)
                if alt is not None and (not preserve_gap or alt.clearance_m >= seed.clearance_m):
                    options.append(replace(alt, aligned=seed.aligned, final_pivot=seed.final_pivot))
        options.sort(key=lambda r: r.score)
        best = next((alt for alt in options if all(_different(alt.points, r.points) for r in routes)), None)
        if best is None:
            return
        routes.append(best)
        seeds = [best]  # Only this new approach still needs to be varied.


def _add_interior_lanes(grid, start, routes, safety, clearance):
    # Preserve required alignments and terminal pivots. Deforming a whole path
    # requires more tracking room than moving just an open interior segment.
    buffered = dict(safety, margin_m=safety["margin_m"] + grid.config.resolution_m/2)
    for generate, limits in ((interior_lanes, buffered), (_inset_lanes, safety)):
        for seed in tuple(routes):
            if seed.aligned or seed.final_pivot is not None:
                continue
            for line in generate(grid, seed.points, safety, clearance):
                alt = _checked(grid, line, start[2], limits, clearance)
                if alt and all(_different(alt.points, r.points) for r in routes):
                    routes.append(alt)
                    if len(routes) == 3:
                        return


def _same_passage(grid, first, second):
    """Only replace a route if no occupied or unknown cell separates the paths."""
    boundary = grid.cells(np.vstack((first, second[::-1])))
    between = np.zeros(grid.free.shape, np.uint8)
    cv2.fillPoly(between, [np.ascontiguousarray(boundary[:, ::-1], np.int32)], 1)
    return not np.any(between & (grid.obstacles | ~grid.floor))


def _ease_tight_turns(grid, start, routes, safety, clearance):
    """Improve tight clearance in the same passage, even on a short bend."""
    tight = _padded_radius(safety)
    for worst in sorted(routes, key=lambda r: r.score, reverse=True):
        if worst.aligned or worst.clearance_m >= tight:
            continue
        others = [r for r in routes if r is not worst]
        neighbours = [r for r in others if _same_passage(grid, worst.points, r.points)]
        if any(r.score > worst.score for r in neighbours):
            continue
        best = worst
        for seed in neighbours:
            if seed.aligned:
                continue
            for points in _lane_changes(grid, seed, clearance):
                candidate = _checked(grid, points, start[2], safety, clearance)
                if (candidate is not None and candidate.clearance_m > worst.clearance_m
                        and candidate.turn_rad < worst.turn_rad and candidate.score < best.score
                        and all(_different(candidate.points, r.points) for r in others)
                        and _same_passage(grid, worst.points, candidate.points)):
                    best = candidate
                    break
        if best is not worst:
            routes[:] = [*others, best]
            return


def _center_tight_route(grid, start, raw, routes, safety, clearance):
    """Replace a tight crossing in place and report whether it changed."""
    best = min(routes, key=lambda r: r.score)
    if best.aligned or best.clearance_m >= grid.config.robot_radius_m + safety["margin_m"]:
        return False
    proposal = passage_route(grid, raw, start[2], safety, clearance)
    if (proposal is None or proposal.score >= best.score or proposal.turn_rad >= best.turn_rad
            or proposal.clearance_m <= best.clearance_m or not _same_passage(grid, best.points, proposal.points)):
        return False
    # A larger centre gap can still leave less room at the rear corner.
    # Require the same extra tracking reserve used for offset approaches.
    buffered = dict(safety, margin_m=safety["margin_m"] + grid.config.resolution_m/4)
    if _checked(grid, _knots(proposal.points), start[2], buffered, clearance) is None:
        return False
    others = [route for route in routes if route is not best]
    if not all(_different(proposal.points, route.points) for route in others):
        return False
    routes[:] = [proposal, *others]
    return True


def _complete_routes(grid, start, routes, safety, clearance, extra=()):
    """Fill missing slots, preferring extra room for tracking errors."""
    roomier = list(routes)
    buffered = dict(safety, margin_m=safety["margin_m"] + grid.config.resolution_m/4)
    _add_alternatives(grid, start, roomier, buffered, clearance, preserve_gap=True)
    if len(roomier) == 3:
        return roomier
    # The pre-alignment approach can still yield a distinct safe lane.
    _add_alternatives(grid, start, routes, safety, clearance, extra=extra)
    if len(routes) < 3:
        _add_interior_lanes(grid, start, routes, safety, clearance)
    return routes


def plan_routes(grid, start, goal, safety, *, refine=True):
    """Keep up to three safe routes. Disable refinement only for an ablation."""
    a, b = np.asarray(start[:2], float), np.asarray(goal, float)
    if not grid.is_free(a) or not grid.is_free(b):
        raise ValueError("起点或终点不在可通行区域")
    if np.linalg.norm(a-b) < 1e-6:
        raise ValueError("起点与终点重合")
    resolution = grid.config.resolution_m
    clearance = _clearance(grid)
    free = grid.free & (clearance > grid.config.robot_radius_m)
    edges = _edges(free)
    weights = 1 + .06/np.maximum(clearance-grid.config.robot_radius_m, .05)**1.5
    desired_gap = grid.config.robot_radius_m + 2*grid.config.margin_m
    routes = []
    reserve = None
    for trial in range(7):
        cells = _search(edges, weights, grid.cells(a), grid.cells(b))
        raw = np.vstack([a, grid.world(cells[1:-1]), b])
        if trial == 0:
            initial = raw
        best = None
        for tolerance in (.16, .065, .025):
            line = cv2.approxPolyDP(raw.astype(np.float32), tolerance, False).reshape(-1, 2).astype(float)
            if len(line) < 2:
                line = np.stack((a, b))
            line[0], line[-1] = a, b
            route = _checked(grid, _round_corners(line), start[2], safety, clearance)
            # A shortcut can shave off a useful bend near a box. Keep more
            # vertices if they recover a second margin for tracking error.
            if route is not None and (best is None or route.clearance_m > best.clearance_m):
                best = route
                if best.clearance_m > desired_gap:
                    break
        if best is not None and all(_different(best.points, r.points) for r in routes):
            # If two passages are available, first look for a third one.
            # Keep the original alternative when that requires a long detour.
            if (refine and len(routes) == 2
                    and not _same_passage(grid, routes[0].points, routes[1].points)
                    and any(_same_passage(grid, best.points, r.points) for r in routes)):
                reserve = reserve or best
            elif reserve is None or (best.length_m < 2*routes[0].length_m and best.clearance_m > desired_gap):
                routes.append(best)
        if len(routes) == 3:
            break
        # Explore distinct corridors while retaining common entrances and endpoints.
        other = np.ones_like(free)
        other[tuple(cells.T)] = False
        distance = distance_transform_edt(other) * resolution
        weights += 2.5 * np.exp(-.5 * (distance / (.38 + .06*trial))**2)
    if len(routes) == 2 and reserve is not None:
        routes.append(reserve)
    if not routes:
        aligned = passage_route(grid, initial, start[2], safety, clearance) if refine else None
        if aligned is None:
            raise ValueError("没有通过机身与转向安全检查的路线")
        routes.append(aligned)
    if refine:
        # Build alternate approaches from the centred crossing itself. Doing
        # this afterwards leaves the old off-centre bend in the second route.
        original = list(routes)
        changed = _center_tight_route(grid, start, initial, routes, safety, clearance)
        if len(routes) < 3:
            routes = _complete_routes(grid, start, routes, safety, clearance, original if changed else ())
            if changed and len(routes) < 3:
                fallback = _complete_routes(grid, start, original, safety, clearance)
                if len(fallback) > len(routes):
                    _center_tight_route(grid, start, initial, fallback, safety, clearance)
                    routes = fallback
        else:
            _ease_tight_turns(grid, start, routes, safety, clearance)
    return sorted(routes, key=lambda r: r.score)

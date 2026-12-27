"""Diverse global routes on a single Go2 layout, checked against the swept body."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..geometry import wrap
from .layout import poses_clear


@dataclass(frozen=True)
class Route:
    points: np.ndarray
    length_m: float
    clearance_m: float
    score: float
    turn_rad: float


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


def _checked(grid, path, yaw, safety, clearance):
    """Sweep each segment and its preceding pivot. Pad by half a sampling step."""
    step = grid.config.resolution_m / 2
    radius = np.linalg.norm(np.asarray(safety["body_half_size_m"]) + safety["margin_m"])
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


def plan_routes(grid, start, goal, safety):
    """Penalize already explored lanes and keep up to three distinct safe routes."""
    a, b = np.asarray(start[:2], float), np.asarray(goal, float)
    if not grid.is_free(a) or not grid.is_free(b):
        raise ValueError("起点或终点不在可通行区域")
    if np.linalg.norm(a-b) < 1e-6:
        raise ValueError("起点与终点重合")
    resolution = grid.config.resolution_m
    clearance = distance_transform_edt(np.pad(grid.floor & ~grid.obstacles, 1))[1:-1, 1:-1] * resolution
    free = grid.free & (clearance > grid.config.robot_radius_m)
    edges = _edges(free)
    weights = 1 + .06/np.maximum(clearance-grid.config.robot_radius_m, .05)**1.5
    desired_gap = grid.config.robot_radius_m + 2*grid.config.margin_m
    routes = []
    for trial in range(7):
        cells = _search(edges, weights, grid.cells(a), grid.cells(b))
        raw = np.vstack([a, grid.world(cells[1:-1]), b])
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
            routes.append(best)
        if len(routes) == 3:
            break
        # Explore distinct corridors while retaining common entrances and endpoints.
        other = np.ones_like(free)
        other[tuple(cells.T)] = False
        distance = distance_transform_edt(other) * resolution
        weights += 2.5 * np.exp(-.5 * (distance / (.38 + .06*trial))**2)
    if not routes:
        raise ValueError("没有通过机身与转向安全检查的路线")
    return sorted(routes, key=lambda r: r.score)

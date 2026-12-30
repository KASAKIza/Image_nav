"""Ray-cast grid-aligned crates into the RGB, optical-depth and coverage buffers."""
from itertools import product

import numpy as np

from ..rendering import RenderedView
from .layout import BOX_HEIGHT

_CORNERS = np.array(list(product((0, 1), repeat=3)))


def _rays(view, low, high):
    """Clip to the projected box before allocating any per-pixel arrays."""
    pose, K = view.T_navigation_camera, view.K
    rotation = pose[:3, :3]
    vertices = (low + _CORNERS * (high - low) - pose[:3, 3]) @ rotation
    if vertices[:, 2].max() <= 0:
        return None
    y1, x1 = view.depth_m.shape
    x0 = y0 = 0
    if vertices[:, 2].min() > 1e-4:
        projection = vertices @ K.T
        uv = projection[:, :2] / projection[:, 2:]
        x0, y0 = np.maximum(np.floor(uv.min(axis=0)), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(uv.max(axis=0))+1, [x1, y1]).astype(int)
        if x1 <= x0 or y1 <= y0:
            return None
    # In the camera frame each direction has Z=1. The ray parameter is depth in m.
    matrix = rotation @ np.linalg.inv(K)
    rays = (np.arange(x0, x1)[:, None] * matrix[:, 0] +
            np.arange(y0, y1)[:, None, None] * matrix[:, 1] + matrix[:, 2])
    return (slice(y0, y1), slice(x0, x1)), rays


def _shade(axes, rays, hits, low, high):
    rows = np.arange(len(hits))
    normals = -np.sign(rays[rows, axes])
    diffuse = np.maximum(0., normals * np.array([-.45, -.25, .86])[axes])
    # Ignore the normal axis when measuring distance to the four face edges.
    edges = np.minimum(hits - low, high - hits)
    edges[rows, axes] = np.inf
    rim = edges.min(axis=1)
    z = hits[:, 2]
    color = np.tile([244., 108., 14.], (len(z), 1))
    color[(axes != 2) & (abs(z-.595) <= .025)] = [230, 221, 185]
    color[((axes != 2) & (abs(z-.72) <= .04)) | ((axes == 2) & (abs(rim-.09) < .008))] = [46, 42, 36]
    color[rim < .035] = [25, 24, 22]
    return np.rint(color * (.60 + .43*diffuse[:, None])).clip(0, 255).astype(np.uint8)


def composite_boxes(view, boxes):
    """Depth-test solid boxes against reliable scan surfaces and previously drawn boxes."""
    if not len(boxes):
        return view
    rgb, depth, alpha = view.rgb.copy(), view.depth_m.copy(), view.alpha.copy()
    origin = view.T_navigation_camera[:3, 3]
    for lower, upper in boxes:
        low, high = np.r_[lower, 0.], np.r_[upper, BOX_HEIGHT]
        projected = _rays(view, low, high)
        if projected is None:
            continue
        roi, rays = projected
        parallel = np.abs(rays) < 1e-12
        divisor = np.where(parallel, 1., rays)
        a, b = (low-origin)/divisor, (high-origin)/divisor
        inside = (low <= origin) & (origin <= high)
        near = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(a, b))
        far = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(a, b))
        entry, exit_ = near.max(axis=-1), far.min(axis=-1)
        old = depth[roi]
        occluded = (alpha[roi] >= .7) & (old > 0) & (old < entry)
        hit = (entry >= .0001) & (entry <= exit_ + 1e-10) & ~occluded
        if not hit.any():
            continue
        directions = rays[hit]
        points = origin + entry[hit, None]*directions
        rgb[roi][hit] = _shade(near[hit].argmax(axis=1), directions, points, low, high)
        depth[roi][hit] = entry[hit]
        alpha[roi][hit] = 1.
    return RenderedView(rgb, depth, alpha, view.K.copy(), view.T_navigation_camera.copy())

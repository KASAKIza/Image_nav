"""Pinhole helpers for placing goals in the 3D view and floor map."""
import numpy as np

_EPS = 1e-12


def _array(value, shape):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if array.shape != shape or not np.all(np.isfinite(array)):
        return None
    return array


def _scalar(value):
    array = _array(value, ())
    return None if array is None else float(array)


def _camera(camera_pose, intrinsics):
    pose = _array(camera_pose, (4, 4))
    k = _array(intrinsics, (3, 3))
    if pose is None or k is None:
        return None
    determinant = np.linalg.det(k)
    if not np.isfinite(determinant) or determinant == 0.0:
        return None
    return pose, k


def ground_xy(camera_pose, intrinsics, pixel, z=0.):
    """Intersect the pixel ray with the floor or a horizontal drag plane."""
    camera = _camera(camera_pose, intrinsics)
    uv = _array(pixel, (2,))
    height = _scalar(z)
    if camera is None or uv is None or height is None:
        return None
    pose, k = camera
    try:
        ray = np.linalg.solve(k, np.array([uv[0], uv[1], 1.0]))
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(ray)) or ray[2] <= _EPS:
        return None
    direction = pose[:3, :3] @ ray
    if not np.all(np.isfinite(direction)):
        return None
    if abs(direction[2]) <= _EPS:
        return None
    origin = pose[:3, 3]
    distance = (height - origin[2]) / direction[2]
    if not np.isfinite(distance) or distance <= _EPS:
        return None
    point = origin + distance * direction
    if not np.all(np.isfinite(point)):
        return None
    return float(point[0]), float(point[1])


def project_xy(camera_pose, intrinsics, xy, z=0.):
    """Project a world point into pixels, keeping points outside the image."""
    camera = _camera(camera_pose, intrinsics)
    ground = _array(xy, (2,))
    height = _scalar(z)
    if camera is None or ground is None or height is None:
        return None
    pose, k = camera
    point = np.array([ground[0], ground[1], height])
    camera_point = pose[:3, :3].T @ (point - pose[:3, 3])
    if not np.all(np.isfinite(camera_point)) or camera_point[2] <= _EPS:
        return None
    pixel = k @ camera_point
    if not np.all(np.isfinite(pixel)):
        return None
    u = pixel[0] / camera_point[2]
    v = pixel[1] / camera_point[2]
    if not np.isfinite(u) or not np.isfinite(v):
        return None
    return float(u), float(v)

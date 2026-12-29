import math
import unittest

import numpy as np

from go2_gs_image_nav.gsnav.ground_pick import ground_xy, project_xy


def _intrinsics(fx=100.0, fy=100.0, cx=320.0, cy=240.0):
    return np.array([[fx, 0.0, cx],
                     [0.0, fy, cy],
                     [0.0, 0.0, 1.0]])


def _pose(yaw, pitch, position=(0.0, 0.0, 2.0)):
    c, s = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    forward = np.array([cp * c, cp * s, sp])
    right = np.array([s, -c, 0.0])
    down = np.array([sp * c, sp * s, -cp])
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = down
    pose[:3, 2] = forward
    pose[:3, 3] = position
    return pose


class GroundPickTest(unittest.TestCase):
    def test_off_centre_pixel_hits_ground(self):
        k = _intrinsics()
        pose = _pose(math.pi / 2, -math.pi / 2)
        point = ground_xy(pose, k, (270.0, 290.0))
        self.assertIsNotNone(point)
        self.assertIsInstance(point, tuple)
        self.assertAlmostEqual(point[0], -1.0, places=9)
        self.assertAlmostEqual(point[1], -1.0, places=9)
        self.assertIsInstance(point[0], float)
        self.assertIsInstance(point[1], float)

    def test_rotated_camera_hits_ground(self):
        k = _intrinsics()
        pose = _pose(math.pi / 2, -math.pi / 4)
        point = ground_xy(pose, k, (420.0, 240.0))
        self.assertIsNotNone(point)
        root2 = math.sqrt(2.0)
        self.assertAlmostEqual(point[0], 2.0 * root2, places=9)
        self.assertAlmostEqual(point[1], 2.0, places=9)
        centre = ground_xy(pose, k, (320.0, 240.0))
        self.assertAlmostEqual(centre[0], 0.0, places=9)
        self.assertAlmostEqual(centre[1], 2.0, places=9)

    def test_above_horizon_and_parallel_return_none(self):
        k = _intrinsics()
        pose = _pose(math.pi / 2, -math.pi / 4)
        self.assertIsNone(ground_xy(pose, k, (320.0, 140.0)))
        self.assertIsNone(ground_xy(pose, k, (320.0, 40.0)))
        horizontal = _pose(0.0, 0.0)
        self.assertIsNone(ground_xy(horizontal, k, (320.0, 240.0)))

    def test_roundtrip_between_ground_and_image(self):
        k = _intrinsics()
        pose = _pose(0.6, -0.5, position=(1.0, -2.0, 1.5))
        xy = (2.0, 0.5)
        pixel = project_xy(pose, k, xy)
        self.assertIsNotNone(pixel)
        hit = ground_xy(pose, k, pixel)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit[0], xy[0], places=8)
        self.assertAlmostEqual(hit[1], xy[1], places=8)
        pixel = (500.0, 300.0)
        hit = ground_xy(pose, k, pixel)
        self.assertIsNotNone(hit)
        pixel = project_xy(pose, k, hit)
        self.assertIsNotNone(pixel)
        self.assertAlmostEqual(pixel[0], 500.0, places=8)
        self.assertAlmostEqual(pixel[1], 300.0, places=8)

    def test_projection_allows_points_outside_the_image(self):
        k = _intrinsics()
        pose = _pose(math.pi / 2, -math.pi / 4)
        pixel = project_xy(pose, k, (50.0, 2.0))
        self.assertIsNotNone(pixel)
        self.assertGreater(pixel[0], 640.0)
        expected_u = 320.0 + 100.0 * 50.0 / (4.0 * math.sqrt(0.5))
        self.assertAlmostEqual(pixel[0], expected_u, places=7)
        self.assertAlmostEqual(pixel[1], 240.0, places=7)

    def test_top_face_handles_drag_in_their_own_plane(self):
        k = _intrinsics()
        pose = _pose(.68, -.9)
        xy = (1.4, 1.7)
        pixel = project_xy(pose, k, xy, .8)
        np.testing.assert_allclose(ground_xy(pose, k, pixel, .8), xy)
        self.assertIsNone(ground_xy(pose, k, pixel, 3.))
        self.assertIsNone(ground_xy(pose, k, pixel, np.nan))

    def test_projection_rejects_points_not_in_front(self):
        k = _intrinsics()
        pose = _pose(0.0, 0.0)
        self.assertIsNone(project_xy(pose, k, (-1.0, 0.0)))
        self.assertIsNone(project_xy(pose, k, (0.0, 0.0), z=2.0))

    def test_bad_inputs_return_none(self):
        k = _intrinsics()
        pose = _pose(math.pi / 2, -math.pi / 4)
        bad_pose = pose.copy()
        bad_pose[0, 3] = np.nan
        bad_k = k.copy()
        bad_k[0, 0] = np.nan
        singular_k = np.zeros((3, 3))
        self.assertIsNone(ground_xy(pose, k, (np.nan, 100.0)))
        self.assertIsNone(ground_xy(pose, k, (np.inf, 100.0)))
        self.assertIsNone(ground_xy(pose, k, (100.0,)))
        self.assertIsNone(ground_xy(pose, k, (100.0, 100.0, 1.0)))
        self.assertIsNone(ground_xy(bad_pose, k, (320.0, 240.0)))
        self.assertIsNone(ground_xy(pose, bad_k, (320.0, 240.0)))
        self.assertIsNone(ground_xy(pose, singular_k, (320.0, 240.0)))
        self.assertIsNone(ground_xy(np.eye(3), k, (320.0, 240.0)))
        self.assertIsNone(ground_xy(pose, np.eye(4), (320.0, 240.0)))
        self.assertIsNone(ground_xy(None, k, (320.0, 240.0)))
        self.assertIsNone(project_xy(pose, k, (np.nan, 0.0)))
        self.assertIsNone(project_xy(pose, k, (0.0, np.inf)))
        self.assertIsNone(project_xy(pose, k, (0.0,)))
        self.assertIsNone(project_xy(pose, k, (0.0, 0.0), z=np.nan))
        self.assertIsNone(project_xy(pose, k, (0.0, 0.0), z=np.inf))
        self.assertIsNone(project_xy(bad_pose, k, (0.0, 0.0)))
        self.assertIsNone(project_xy(pose, bad_k, (0.0, 0.0)))
        self.assertIsNone(project_xy(pose, singular_k, (0.0, 0.0)))
        self.assertIsNone(project_xy(np.eye(3), k, (0.0, 0.0)))
        self.assertIsNone(project_xy(pose, np.eye(4), (0.0, 0.0)))
        self.assertIsNone(project_xy(pose, k, None))


if __name__ == "__main__":
    unittest.main()

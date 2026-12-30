"""Optical depth, clipping and occlusion of the added boxes in 3DGS RGB-D."""
from types import SimpleNamespace
import unittest

import numpy as np

from go2_gs_image_nav.gsnav.box_render import composite_boxes


BOX = [[2., -1.], [3., 1.]]


def view(origin=(0., 0., .4), yaw=0., width=21, height=21, focal=20.):
    # Camera z points along world +X at zero yaw. Image y points down.
    c, s = np.cos(yaw), np.sin(yaw)
    transform = np.eye(4)
    transform[:3, :3] = [[s, 0, c], [-c, 0, s], [0, -1, 0]]
    transform[:3, 3] = origin
    K = np.array([[focal, 0, (width-1)/2], [0, focal, (height-1)/2], [0, 0, 1.]])
    return SimpleNamespace(rgb=np.full((height, width, 3), [10, 20, 30], np.uint8),
                           depth_m=np.zeros((height, width), np.float32),
                           alpha=np.zeros((height, width), np.float32),
                           K=K, T_navigation_camera=transform)


class BoxRenderTests(unittest.TestCase):
    def test_empty_boxes_preserve_the_original_view(self):
        scan = view()
        self.assertIs(composite_boxes(scan, []), scan)

    def test_front_intersection_has_optical_depth_and_preserves_input(self):
        scan = view()
        original = {key: value.copy() for key, value in vars(scan).items()}
        result = composite_boxes(scan, [BOX])
        self.assertEqual(result.rgb.shape, (21, 21, 3))
        self.assertEqual(result.depth_m.dtype, np.float32)
        self.assertEqual(result.depth_m[10, 12], 2.)
        self.assertEqual(result.alpha[10, 10], 1.)
        self.assertTrue(np.all(np.diff(result.rgb[10, 12].astype(int)) < 0))
        for key, value in original.items():
            np.testing.assert_array_equal(getattr(scan, key), value)
        for key in ("K", "T_navigation_camera"):
            np.testing.assert_array_equal(getattr(result, key), original[key])

    def test_parallel_ray_outside_box_misses_but_neighbouring_ray_hits(self):
        result = composite_boxes(view((0, 2, .4)), [BOX])
        self.assertEqual(result.alpha[10, 10], 0)
        self.assertAlmostEqual(float(result.depth_m[10, 19]), 1/.45, places=5)

    def test_rotated_camera_uses_optical_depth_not_ray_length(self):
        scan = view(yaw=.35)
        ray = scan.T_navigation_camera[:3, :3] @ np.linalg.solve(scan.K, [12, 10, 1])
        result = composite_boxes(scan, [BOX])
        self.assertAlmostEqual(float(result.depth_m[10, 12]), 2/ray[0], places=5)
        self.assertGreater(np.linalg.norm(ray), 1.)

    def test_boxes_behind_the_camera_and_at_the_image_boundary(self):
        scan = view()
        behind = composite_boxes(scan, [[[-4., -1.], [-2., 1.]]])
        np.testing.assert_array_equal(behind.rgb, scan.rgb)
        np.testing.assert_array_equal(behind.depth_m, scan.depth_m)
        partial = composite_boxes(scan, [[[2., .8], [3., 1.5]]])
        self.assertEqual(partial.depth_m[10, 0], 2.)
        np.testing.assert_array_equal(partial.rgb[:, 10:], scan.rgb[:, 10:])

    def test_nearest_box_wins_in_either_order(self):
        scan = view()
        far = [[3., -.5], [4., .5]]
        a, b = (composite_boxes(scan, boxes) for boxes in ([far, BOX], [BOX, far]))
        self.assertEqual(a.depth_m[10, 10], 2.)
        np.testing.assert_array_equal(a.depth_m, b.depth_m)
        np.testing.assert_array_equal(a.rgb, b.rgb)

    def test_only_a_reliable_nearer_surface_hides_the_box(self):
        scan = view()
        scan.depth_m[10, 8:11] = [1.5, .8, 5.]
        scan.alpha[10, 8:11] = [.9, .3, 1.]
        result = composite_boxes(scan, [BOX])
        np.testing.assert_array_equal(result.depth_m[10, 8:11], [1.5, 2., 2.])
        np.testing.assert_allclose(result.alpha[10, 8:11], [.9, 1., 1.])
        np.testing.assert_array_equal(result.rgb[10, 8], scan.rgb[10, 8])

    def test_face_bands_and_edges_have_contrast(self):
        scan = view(width=81, height=61, focal=80.)
        result = composite_boxes(scan, [[[2., -.6], [3., .6]]])
        face, light, dark, edge = result.rgb[[30, 22, 18, 14], 40].mean(axis=1)
        self.assertTrue(light > face > dark > edge)
        np.testing.assert_array_equal(result.rgb[0, 0], scan.rgb[0, 0])
        self.assertEqual(result.alpha[0, 0], 0.)

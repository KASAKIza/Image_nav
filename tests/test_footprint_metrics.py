"""Independent readout of post-execution map padding for the oriented body."""
from unittest import TestCase

import numpy as np

from go2_gs_image_nav.gsnav.footprint_metrics import minimum_padding
from go2_gs_image_nav.gsnav.layout import poses_clear
from go2_gs_image_nav.navigation_map import MapConfig, NavigationMap


class FootprintMetricTests(TestCase):
    def setUp(self):
        floor = np.ones((100, 100), dtype=bool)
        occupied = np.zeros_like(floor)
        occupied[60, :] = True
        self.grid = NavigationMap(floor, occupied, [0., 0.], MapConfig(resolution_m=.05))
        self.half = [.38, .20]

    def test_axis_aligned_body_and_unknown_exterior(self):
        poses = [[1., 2., 0.], [2.55, 2., 0.], [2.55, 2., np.pi/2]]
        margin, step = minimum_padding(self.grid, poses, self.half)
        self.assertAlmostEqual(margin, .07)
        self.assertEqual(step, 1)
        self.assertAlmostEqual(minimum_padding(self.grid, [[.4, 1., 0.]], self.half)[0], .02)

    def test_corner_uses_both_half_axes_and_matches_boolean_sweep(self):
        pose = [2.5, 2., np.pi/4]
        gap, _ = minimum_padding(self.grid, [pose], self.half)
        self.assertAlmostEqual(gap, (.5*np.sqrt(2)-sum(self.half))/2)
        for theta in np.linspace(-np.pi, np.pi, 25):
            pose[2] = theta
            padding, _ = minimum_padding(self.grid, [pose], self.half)
            for delta, clear in ((-.0001, True), (.0001, False)):
                cfg = dict(body_half_size_m=self.half, margin_m=padding+delta)
                self.assertEqual(poses_clear(self.grid, [pose], cfg), clear)

    def test_overlapping_body_has_negative_padding(self):
        margin, _ = minimum_padding(self.grid, [[2.7, 2., 0.]], self.half)
        self.assertAlmostEqual(margin, -.08)
        with self.assertRaises(ValueError):
            minimum_padding(self.grid, [[-1., 2., 0.]], self.half)

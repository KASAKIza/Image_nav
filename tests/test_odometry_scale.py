from types import SimpleNamespace
import unittest

import numpy as np

from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.odometry_scale import ForwardScale
from go2_gs_image_nav.navigator import PoseTracker


class ScaleTests(unittest.TestCase):
    def setUp(self):
        self.cal = ForwardScale()

    def observe(self, t, x, visual, yaw=0., epoch=1):
        mount = pose(.26, 0., 0.)
        frame = SimpleNamespace(timestamp=t, odometry_epoch=epoch, T_base_camera=mount,
                                T_odometry_base=pose(x, 0., yaw))
        self.cal.observe(frame, SimpleNamespace(T_navigation_camera=pose(visual, 0., yaw) @ mount))

    def test_median_and_warmup(self):
        for i in range(3):
            self.observe(i, i, 1.15*i)
        self.assertEqual(self.cal.scale, 1.)
        self.observe(3, 3., 3.2)
        self.assertAlmostEqual(self.cal.scale, 1.15)

    def test_ignore_unreliable_pairs(self):
        self.observe(0, 0, 0)
        self.observe(1, .1, .1)
        self.observe(2, 1, 1, yaw=.8)
        self.observe(3, 2, 2)
        self.observe(6, 3, 3)
        self.observe(7, 4, 4, epoch=2)
        self.observe(8, 5, 6, epoch=2)
        self.assertEqual(len(self.cal.ratios), 0)

    def test_only_forward_translation_scaled_in_prediction_and_delayed_fix(self):
        tracker = PoseTracker(np.eye(4))
        origin = np.eye(4)
        tracker.predict(origin, 1)
        estimate = SimpleNamespace(T_navigation_camera=origin)
        self.assertTrue(tracker.correct(estimate, origin, 1))
        tracker.forward_scale = 1.12
        x = tracker.predict(pose(1., .2, .3), 1)
        np.testing.assert_allclose(x, [1.12, .2, .3])
        np.testing.assert_allclose(tracker.measurement(estimate, origin), x)
        tracker.predict(origin, 2)
        self.assertEqual(tracker.forward_scale, 1.)

    def test_longer_warmup_and_new_epoch(self):
        self.cal = ForwardScale(min_samples=6)
        for i in range(6):
            self.observe(i, i, 1.15*i)
        self.assertEqual(self.cal.scale, 1.)
        self.observe(6, 6, 6.9)
        self.assertAlmostEqual(self.cal.scale, 1.15)
        self.observe(7, 7, 8.05, epoch=2)
        self.assertEqual(self.cal.scale, 1.)
        self.assertFalse(self.cal.ratios)

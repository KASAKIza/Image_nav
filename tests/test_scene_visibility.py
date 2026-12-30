"""The automatic camera must preserve correct picking and manual viewing."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from PIL import Image

from go2_gs_image_nav.gsnav.recording import Recorder
from go2_gs_image_nav.gsnav.scene_view import SceneView, follow_target
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.rendering import _raster_rgb


def survey():
    floor = np.zeros((121, 121), dtype=bool)
    floor[60:, :] = True
    return NavigationMap(floor, np.zeros_like(floor), np.array([-3.025, -3.025]))


class VisibilityTest(unittest.TestCase):
    def fake_view(self, steep):
        view = SceneView.__new__(SceneView)
        view.camera = SimpleNamespace(elevation=-64., distance=3.)
        view.scene = SimpleNamespace(base_map=survey())
        view.plant = SimpleNamespace(base_id=0, data=SimpleNamespace(xpos=np.array([[.1, 0., .32]])),
                                     xyyaw=np.array([.1, 0., 0.]))
        calls = []

        def render(**kwargs):
            angle = view.camera.elevation
            calls.append(angle)
            view.render_center = kwargs["center"]
            view.projection = view.scan_depth = view.scan_alpha = angle
            view.visible_fraction = .45 if angle == -64 else steep
            return angle

        view.render = render
        return view, calls

    def test_occluded_view_switches_once_and_keeps_its_projection(self):
        view, calls = self.fake_view(.97)
        self.assertEqual(view.follow(), -84.)
        self.assertGreater(view.render_center[0], .1)
        self.assertEqual(view.initial_visibility, .45)
        self.assertEqual(view.visible_fraction, .97)
        self.assertEqual(view.projection, -84.)
        self.assertEqual(view.follow(), -84.)
        self.assertEqual(calls, [-64., -84., -84.])

    def test_no_improvement_restores_original_projection_and_depth(self):
        view, _ = self.fake_view(.44)
        self.assertEqual(view.follow(), -64.)
        self.assertEqual(view.projection, -64.)
        self.assertEqual(view.camera.elevation, -64.)
        self.assertEqual(view.scan_depth, -64.)
        self.assertEqual(view.scan_alpha, -64.)
        self.assertEqual(view.visible_fraction, .45)

    def test_manual_or_full_scan_camera_is_never_overridden(self):
        view, calls = self.fake_view(.99)
        self.assertEqual(view.follow(avoid_occlusion=False), -64.)
        self.assertEqual(view.follow(show_ceiling=True), -64.)
        self.assertEqual(calls, [-64., -64.])
        self.assertIsNone(view.render_center)

    def test_automatic_framing_looks_inside_the_survey_and_limits_the_offset(self):
        grid = survey()
        original = np.array([.05, 0., .32])
        copy = original.copy()
        for distance in (.8, 3., 4.):
            center = follow_target(grid, original, np.pi/2, distance)
            self.assertGreater(center[0], original[0])
            self.assertGreater(center[1], original[1])
            self.assertAlmostEqual(center[2], original[2])
            self.assertLessEqual(np.linalg.norm(center-original), .205*distance+1e-9)
        np.testing.assert_array_equal(copy, original)

    def test_framing_stays_continuous_at_cell_boundaries(self):
        grid = survey()
        positions = [follow_target(grid, [x, 0., .32], np.pi/2, 3.) for x in (.02499, .02501)]
        self.assertLess(np.linalg.norm(positions[0]-positions[1]), .002)

    def test_unknown_surroundings_and_empty_crops_leave_the_robot_centered(self):
        grid = survey()
        grid.floor.fill(False)
        for pos in ([.1, 0., .32], [30., -30., .32]):
            np.testing.assert_array_equal(follow_target(grid, pos, 0., 3.), pos)

    def test_headless_composite_uses_the_same_follow_camera(self):
        # Exercise a single in-memory render, without opening a video file.
        robot = SimpleNamespace(xyyaw=[0., 0., 0.], contact=False, fallen=False)
        frames, plan = [], object()
        session = SimpleNamespace(plant=robot, step_index=2, control_period=1/30,
                                  navigator=SimpleNamespace(proposal=plan), trace=[robot.xyyaw],
                                  goal_distances=(.7, .7), status="running")
        rec = Recorder.__new__(Recorder)
        rec.scene = SimpleNamespace(plant=robot, follow=lambda: np.full((562, 864, 3), 89, np.uint8))
        rec.writer = SimpleNamespace(write=frames.append)
        rec.stride, rec.plan = 2, plan
        rec.pixel = lambda point: (1030, 150)
        rec.template = Image.new("RGB", (1440, 810))
        rec.capture(session)
        self.assertEqual(len(frames), 1)
        self.assertTrue(np.all(frames[0][99:661, 32:896] == 89))

    def test_cutaway_recovers_partial_color_without_changing_sensor_rgb_or_depth(self):
        image = torch.tensor([[[[.25, .125, .0625, 2.3], [.5, .25, .125, .4]]]])
        alpha = torch.tensor([[[[.5], [1.]]]])
        before, coverage = image.clone(), alpha.clone()
        display = _raster_rgb(image, alpha, cutaway=True)
        np.testing.assert_array_equal(display, [[[127, 63, 31], [127, 63, 31]]])
        rgb = _raster_rgb(image, alpha, cutaway=False)
        np.testing.assert_array_equal(rgb, [[[63, 31, 15], [127, 63, 31]]])
        self.assertTrue(torch.equal(image, before))
        self.assertTrue(torch.equal(alpha, coverage))

    def test_sparse_rays_retain_falloff_and_empty_rays_stay_empty(self):
        image = torch.tensor([[[[.02, .01, 0., 1.], [0., 0., 0., 0.]]]])
        alpha = torch.tensor([[[[.02], [0.]]]])
        result = _raster_rgb(image, alpha, cutaway=True)
        np.testing.assert_array_equal(result, [[[63, 31, 0], [0, 0, 0]]])

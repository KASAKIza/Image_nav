"""Run the real Go2 plant on CPU. Only the camera and visual lookup are stubbed."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from go2_gs_image_nav.configuration import load_config, rig
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.layout import Layout
from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.rendering import RenderedView


def layout(name):
    return Layout.load(Path(__file__).resolve().parents[1] / f"config/layouts/corridor_{name}.json")


def render(camera, K, width, height):
    return RenderedView(np.full((height, width, 3), 100, np.uint8),
                        np.zeros((height, width), np.float32), np.zeros((height, width), np.float32),
                        K, camera)


class ObstacleChangeTests(unittest.TestCase):
    def setUp(self):
        config = load_config()
        root = Path(config["prepared"])
        source = SimpleNamespace(config=config, root=root, manifest={}, renderer=SimpleNamespace(render=render),
                                 base_map=NavigationMap.load(root / "navigation.npz"))
        visual = SimpleNamespace(T_navigation_camera=pose(*layout("clear").start) @ rig(config))
        with patch("go2_gs_image_nav.navigator.VisualDatabase"), patch(
                "go2_gs_image_nav.gsnav.live_sim.with_atlas") as attach:
            attach.return_value.localize_frame.return_value = visual
            s = self.session = Session(config, 0, layout=layout("clear"), reuse=source)
        s.visual_interval = 10_000
        s.begin()
        for _ in range(72):
            s.tick()
        self.assertEqual(s.status, "running")

    def test_matching_a_draft_photo_does_not_change_the_live_task(self):
        s = self.session
        tracker, route, goal = s.navigator.tracker, s.navigator.route, s.navigator.goal
        camera = np.eye(4)
        camera[:2, 3] = (-4.8, -2.85)
        database = SimpleNamespace(localize=lambda rgb, K: SimpleNamespace(T_navigation_camera=camera))
        with patch.object(s.navigator, "database", database):
            self.assertEqual(s.resolve_photo(s.goal_rgb, s.goal_K).xy, (-4.8, -2.85))
            for bad in ((np.nan, 0.), (100., 100.)):
                camera[:2, 3] = bad
                with self.assertRaises(ValueError):
                    s.resolve_photo(s.goal_rgb, s.goal_K)
        self.assertIs(s.navigator.tracker, tracker)
        self.assertIs(s.navigator.route, route)
        self.assertIs(s.navigator.goal, goal)
        self.assertEqual(s.layout, layout("clear"))

    def test_replan_preserves_integration_state_and_starts_at_the_estimate(self):
        s = self.session
        before = s.plant
        tracker = s.navigator.tracker
        s.change_obstacles(layout("box"))
        self.assertEqual(s.step_index, 72)
        for key in ("qpos", "qvel", "ctrl", "time"):
            np.testing.assert_array_equal(getattr(s.plant.data, key), getattr(before.data, key))
        self.assertIs(before.controller, s.plant.controller)
        self.assertIs(tracker, s.navigator.tracker)
        self.assertIs(s.scene.map, s.navigator.shield.map)
        self.assertFalse(s.layout_changes[0]["previous_path_clear"])
        np.testing.assert_array_equal(s.navigator.route[0], tracker.x[:2])
        self.assertEqual(s.summary()["replans"], 1)
        s.reset()
        self.assertEqual(s.layout_changes, [])
        np.testing.assert_allclose(s.navigator.proposal.routes[0].points[0], s.navigator.tracker.x[:2])

    def test_reject_pose_change_or_box_on_robot_without_losing_current_run(self):
        s = self.session
        xy = s.plant.xyyaw[:2]
        for invalid in (replace(s.layout, goal=(0., 0.)),
                        replace(s.layout, obstacles=[(*xy, .1, .1)])):
            with self.assertRaises(ValueError):
                s.change_obstacles(invalid)
        self.assertEqual(s.layout, layout("clear"))
        self.assertEqual(s.layout_changes, [])
        self.assertEqual(s.status, "running")

    def test_editor_and_live_update_reject_a_box_on_the_estimate(self):
        s = self.session
        edit = layout("box")
        grid, _ = edit.apply(s.scene.base_map, s.navigator.safety)
        x, y = edit.obstacles[0][:2]
        self.assertGreater(np.linalg.norm(s.plant.xyyaw[:2] - [x, y]), 1.)
        s.navigator.tracker.x[:2] = [x, y]
        for check in (lambda: s.check_obstacle_update(edit, grid), lambda: s.change_obstacles(edit)):
            with self.assertRaisesRegex(ValueError, "安全区"):
                check()
        self.assertEqual(s.layout, layout("clear"))
        s.navigator.tracker.reset()
        with self.assertRaisesRegex(ValueError, "视觉定位"):
            s.check_obstacle_update(edit, grid)

    def test_wall_brakes_and_terminates_without_driving_along_stale_route(self):
        s = self.session
        s.change_obstacles(layout("wall"))
        self.assertEqual(s.status, "braking")
        self.assertIsNone(s.navigator.route)
        np.testing.assert_array_equal(s.command, [0., 0.])
        for _ in range(round(1 / s.control_period)):
            s.tick()
        self.assertEqual(s.summary()["status"], "failed")
        self.assertFalse(s.plant.contact or s.plant.fallen)
        self.assertEqual(len(s.tilt_deg), s.step_index)
        self.assertGreater(s.summary()["rms_tilt_deg"], 0.)
        self.assertLessEqual(s.summary()["rms_tilt_deg"], s.summary()["peak_tilt_deg"])
        self.assertLess(np.linalg.norm(s.plant.twist[:2]), .02)

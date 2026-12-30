"""Photo targets, user-defined maps and visual-only initial poses."""
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from go2_gs_image_nav.configuration import load_config, rig
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.live_sim import Session, main
from go2_gs_image_nav.gsnav.navigator import TemporalNavigator
from go2_gs_image_nav.gsnav.strategy import NavigationOptions, PLANNERS, STRATEGIES
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.navigator import PoseTracker
from go2_gs_image_nav.tests.test_layout_changes import layout, render


class ChoicesTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config["local_policy"]["device"] = "cpu"
        root = Path(self.config["prepared"])
        self.source = SimpleNamespace(config=self.config, root=root, manifest={},
                                      renderer=SimpleNamespace(render=render),
                                      base_map=NavigationMap.load(root / "navigation.npz"))
        self.layout = layout("slalom")
        self.photo = np.full((240, 320, 3), 80, np.uint8)
        self.db = Mock()
        self.db.localize_frame.return_value = SimpleNamespace(
            T_navigation_camera=pose(*self.layout.start) @ rig(self.config))
        self.target_xy = (-1.81, -3.38)
        self.db.localize_goal.return_value = SimpleNamespace(T_navigation_camera=pose(*self.target_xy, 0))
        for name in ("go2_gs_image_nav.navigator.VisualDatabase", "go2_gs_image_nav.gsnav.live_sim.with_atlas"):
            stub = patch(name, return_value=self.db)
            stub.start()
            self.addCleanup(stub.stop)

    def session(self, **kwargs):
        return Session(self.config, 0, layout=self.layout, reuse=self.source, **kwargs)

    def test_placement_never_enters_pose_or_route(self):
        start = (-7.61, -2.69, -.1)
        self.db.localize_frame.return_value = SimpleNamespace(T_navigation_camera=pose(*start) @ rig(self.config))
        s = self.session()
        nav = s.navigator
        self.assertNotIn("simulation", nav.config)
        self.assertNotIn("sim2real", nav.config["gsnav"])
        self.assertNotIn("sampling", nav.config["gsnav"])
        self.assertIs(type(nav.tracker), PoseTracker)
        self.assertFalse(hasattr(nav, "layout"))
        nav.selected = 1
        s.begin()
        self.assertIs(nav.route, nav.proposal.routes[1].points)
        np.testing.assert_allclose(nav.route[0], start[:2])
        np.testing.assert_allclose(nav.tracker.x, start)
        self.assertGreater(np.linalg.norm(nav.tracker.x[:2]-s.plant.xyyaw[:2]), .10)
        self.assertEqual(s.summary()["odometry_calibration"], "none")
        self.assertIsNone(nav.policy)

    def test_synthetic_truth_cannot_change_the_plan_or_the_first_command(self):
        def start_with_marker(marker):
            s = self.session(defer_goal=True)
            s.select_goal(self.photo, s.scene.K, np.asarray(marker))
            s.begin()
            s.tick()
            return s.navigator.route, s.command, s.goal_distances[1]

        a, u, first = start_with_marker((-5., -1.))
        b, v, second = start_with_marker((22., 10.))
        self.assertNotEqual(first, second)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(u, v)

    def test_safe_turn_is_held_for_the_whole_camera_frame(self):
        s = self.session(options=NavigationOptions("recovery"))
        s.begin()
        nav = s.navigator
        x = nav.tracker.x
        nav.guide.route = np.array([x[:2], x[:2]+[0., 1.]])
        nav.guide.fixed_route = None
        with patch.object(nav, "reference", return_value=np.array([.35, 0.])), \
             patch.object(s.motion, "update", return_value=np.array([.35, 0.])), \
             patch.object(nav.shield, "feasible", side_effect=([False], [True])) as shield:
            for _ in range(s.sensor_interval):
                s.tick()
                self.assertEqual(s.command[0], 0.)
                self.assertGreater(s.command[1], 0.)
            self.assertEqual(shield.call_count, 2)
            self.assertEqual(nav.replans, 0)

    def test_photo_and_exact_coordinates_feed_the_same_route_and_command(self):
        self.db.localize_frame.return_value = SimpleNamespace(
            T_navigation_camera=pose(*self.layout.start) @ rig(self.config))
        for strategy, planner in product(STRATEGIES, PLANNERS):
            options = NavigationOptions(strategy, planner)
            with self.subTest(options=options):
                self.db.reset_mock()
                s = self.session(options=options, defer_goal=True)
                s.select_goal(self.photo, s.scene.K)
                self.assertEqual(s.layout, replace(self.layout, goal=self.target_xy))
                self.assertEqual(s.goal_source, "photo")
                index = 1 if planner == "multi" else 0
                s.navigator.selected = index
                s.begin()
                s.tick()
                path, command = s.navigator.route.copy(), s.command.copy()
                target = s.navigator.guide.target.copy()
                s.select_point(self.target_xy)
                self.assertEqual(s.goal_source, "coordinates")
                s.navigator.selected = index
                s.begin()
                s.tick()
                self.assertEqual(s.options, options)
                np.testing.assert_array_equal(path, s.navigator.route)
                np.testing.assert_array_equal(target, s.navigator.guide.target)
                np.testing.assert_array_equal(command, s.command)
                self.db.localize_goal.assert_called_once()
                self.assertEqual(self.db.localize_frame.call_count, 2)

    def test_switch_all_presets_keeps_photo_boxes_and_candidate_without_relocalizing(self):
        s = self.session()
        s.select_goal(self.photo, s.scene.K)
        s.navigator.selected = 1
        route = s.navigator.proposal.routes[1].points.copy()
        target, task = s.photo, s.layout
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                options = NavigationOptions(strategy)
                s = s.reconfigure(task, options)
                self.assertIs(s.photo, target)
                self.assertEqual(s.layout, task)
                self.assertEqual(s.navigator.selected, 1)
                self.assertEqual(isinstance(s.navigator, TemporalNavigator), options.temporal)
                self.assertEqual(s.navigator.policy is not None, options.temporal)
                self.assertEqual(s.motion is not None, strategy in ("efficient", "recovery"))
                rates = s.config["rates"]
                self.assertEqual(s.visual_interval, round(rates["control_hz"] / rates["visual_hz"]))
                s.begin()
                s.tick()
                self.assertEqual(s.status, "running")
                np.testing.assert_array_equal(s.navigator.route, route)
                np.testing.assert_array_equal(s.navigator.goal.navigation_position_xy, self.target_xy)
                if options.temporal:
                    self.assertIs(s.navigator.guide.fixed_route, s.navigator.route)
                    self.assertEqual(s.navigator.policy.calls, 1)
                    self.assertIsNotNone(s.navigator.subgoal_rgb)
                    self.assertLess(min(np.linalg.norm(route - s.navigator.guide.target, axis=1)), .03)
                self.assertEqual(s.summary()["strategy"], strategy)
        s = s.reconfigure(task, NavigationOptions())
        self.assertIsNone(s.motion)
        self.assertNotIn("adaptive_speed", s.config["gsnav"])
        self.assertNotIn("track_view", self.config["gsnav"]["localization"])
        self.db.localize_goal.assert_called_once()

    def test_direct_point_uses_submillimetre_coordinates_and_no_photo_match(self):
        s = Session(self.config, 0, start=self.layout.start, reuse=self.source,
                    options=NavigationOptions("temporal", "single"))
        goal = (-1.7213, -3.4241)
        s.select_point(goal)
        self.assertEqual(len(s.navigator.proposal.routes), 1)
        s.begin()
        s.tick()
        np.testing.assert_array_equal(s.navigator.route[-1], goal)
        self.assertIsNone(s.navigator.guide.fixed_route)
        self.assertIsNotNone(s.navigator.subgoal_rgb)
        self.db.localize_goal.assert_not_called()
        self.assertIsNone(s.photo)

    def test_photo_or_coordinate_blocked_by_a_box_keeps_the_previous_task(self):
        s = self.session()
        plan = s.navigator.proposal
        box_xy = self.layout.obstacles[0][:2]
        self.db.localize_goal.return_value = SimpleNamespace(T_navigation_camera=pose(*box_xy, 0))
        for operation in (lambda: s.select_point(box_xy), lambda: s.select_goal(self.photo, s.scene.K)):
            with self.assertRaises(ValueError):
                operation()
            self.assertIs(plan, s.navigator.proposal)
            self.assertIsNone(s.photo)
            self.assertEqual(s.layout, self.layout)

    def test_visual_start_uses_first_frame_regardless_of_backend(self):
        start = (-7.62, -2.70, -.116)
        for strategy in ("geometric", "temporal"):
            self.db.localize_frame.return_value = SimpleNamespace(T_navigation_camera=pose(*start) @ rig(self.config))
            s = self.session(options=NavigationOptions(strategy, "multi"))
            s.begin()
            np.testing.assert_allclose(s.navigator.tracker.x, start)
            np.testing.assert_allclose(s.navigator.route[0], start[:2])
            self.assertEqual(s.visual_counts["accepted"], 1)
        self.db.localize_frame.side_effect = ValueError("no correspondence")
        s = self.session(options=NavigationOptions("geometric", "single"))
        with self.assertRaisesRegex(ValueError, "no correspondence"):
            s.begin()
        self.assertIsNone(s.navigator.tracker.x)
        self.assertFalse(s.navigator.proposal.routes)
        self.db.localize_goal.assert_not_called()

    def test_single_route_skips_backward_segment_in_start_cell(self):
        start = (-7.71458, -2.72551, -.116)
        self.db.localize_frame.return_value = SimpleNamespace(T_navigation_camera=pose(*start) @ rig(self.config))
        s = Session(self.config, 0, layout=layout("clear"), reuse=self.source,
                    options=NavigationOptions("geometric", "single"))
        s.begin()
        nav = s.navigator
        self.assertLess(nav.route[1, 0], start[0])
        self.assertEqual(nav.follower.progress, 1)
        nav.tracker.x[0] += .36
        nav.reference()
        self.assertGreater(nav.follower.target[0], nav.tracker.x[0])

    def test_live_edit_rebinds_policy_guard_and_recovery_without_losing_state(self):
        s = Session(self.config, 0, layout=layout("clear"), reuse=self.source,
                    options=NavigationOptions("recovery"))
        s.select_goal(self.photo, s.scene.K)
        s.begin()
        for _ in range(12):
            s.tick()
        original, tracker, actor = s.photo, s.navigator.tracker, s.navigator.policy
        state = s.plant.data.qpos.copy()
        s.change_obstacles(replace(self.layout, goal=self.target_xy))
        nav = s.navigator
        self.assertIs(s.photo, original)
        self.assertIs(nav.tracker, tracker)
        self.assertIs(nav.policy, actor)
        self.assertIs(nav.guide.fixed_route, nav.route)
        self.assertIs(nav.forward_shield.map, s.scene.map)
        self.assertIs(s.motion.shield.map, s.scene.map)
        self.assertIs(s.motion.fast_shield.map, s.scene.map)
        np.testing.assert_array_equal(state, s.plant.data.qpos)
        np.testing.assert_allclose(nav.route[0], tracker.x[:2])
        s.tick()
        self.assertEqual(s.status, "running")
        s.change_obstacles(replace(layout("wall"), goal=self.target_xy))
        self.assertEqual(s.status, "braking")
        self.assertIsNone(nav.route)
        np.testing.assert_array_equal(s.command, [0., 0.])
        self.db.localize_goal.assert_called_once()


class CommandLineTests(unittest.TestCase):
    def parsed(self, *argv):
        with patch("go2_gs_image_nav.gsnav.live_sim.run") as run, redirect_stdout(StringIO()):
            main(["--headless", *argv])
        return run.call_args.args[0]

    def test_external_photo_limit_preserves_the_baseline_and_explicit_overrides(self):
        self.assertEqual(self.parsed("--goal", "far.png").max_seconds, 180.)
        self.assertEqual(self.parsed("--goal", "far.png", "--max-seconds", "45").max_seconds, 45.)
        self.assertEqual(self.parsed("--goal-xy", "-10", "-3").max_seconds, 90.)
        self.assertEqual(self.parsed("--case", "0").max_seconds, 90.)

    def test_photo_coordinate_and_layout_accept_the_same_choices(self):
        path = str(Path(__file__).resolve().parents[1] / "config/layouts/corridor_box.json")
        for args in (["--goal", "image.jpg"], ["--target-xy", "1", "2"], ["--layout", path],
                     ["--layout", path, "--goal", "image.jpg"], ["--layout", path, "--target-xy", "1", "2"]):
            self.assertEqual(self.parsed(*args).options, NavigationOptions())
            self.assertEqual(self.parsed(*args, "--efficient-nav").options, NavigationOptions("efficient"))
            for strategy in STRATEGIES:
                parsed = self.parsed(*args, "--strategy", strategy, "--planner", "multi", "--route", "2")
                self.assertEqual(parsed.options, NavigationOptions(strategy))
        flags = self.parsed("--layout", path, "--efficient-nav", "--active-recovery")
        self.assertEqual(flags.options.strategy, "recovery")
        self.assertEqual(self.parsed("--case", "0").options, NavigationOptions())
        self.assertEqual(self.parsed("--goal-xy", "-10", "-3").options, NavigationOptions())
        for args in (["--case", "0"], ["--goal-xy", "-10", "-3"]):
            for strategy in STRATEGIES:
                self.assertEqual(self.parsed(*args, "--strategy", strategy).options, NavigationOptions(strategy))

    def test_impossible_requests_rejected_before_start(self):
        for args in (["--start-mode", "known"], ["--calibrate-odometry"],
                     ["--goal", "photo.png", "--target-xy", "0", "0"],
                     ["--snapshots", "frames.pdf"],
                     ["--record", "out.avi", "--snapshots", "frames.png"],
                     ["--diagnostics", "frames.png", "--snapshots", "frames.png"],
                     ["--planner", "single", "--route", "2"],
                     ["--strategy", "not-a-strategy"], ["--target-xy", "inf", "2"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                self.parsed(*args)
            self.assertEqual(error.exception.code, 2)

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
from go2_gs_image_nav.control import make_controller
from go2_gs_image_nav.gsnav.live_sim import motion_command
from go2_gs_image_nav.gsnav.motion import MotionSupervisor
from go2_gs_image_nav.gsnav.recovery import bypass, reverse_clear
from go2_gs_image_nav.navigation_map import MapConfig, NavigationMap


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        config = load_config(DEFAULT_CONFIG)
        config['gsnav'].update(depth_guard=True, stuck_recovery=True, active_recovery=True)
        self.controller = make_controller(config['robot'])
        floor = np.ones((160, 120), bool)
        grid = NavigationMap(floor, ~floor, [-2., -3.], MapConfig(resolution_m=.05))
        frame = SimpleNamespace(T_odometry_base=np.eye(4), odometry_epoch=1, frame_id=0)
        self.nav = SimpleNamespace(map=grid, frame=frame, goal=SimpleNamespace(
            navigation_position_xy=np.array([4., 0.])),
            tracker=SimpleNamespace(x=np.zeros(3), P=np.eye(3)*.001))
        self.motion = MotionSupervisor(self.nav, config)
        self.escape = self.motion.escape
        for x in np.linspace(-.6, 0., 13):
            frame.T_odometry_base[0, 3] = x
            self.escape.observe(frame, x)

    def test_cruise_to_pivot_uses_stationary_turn_limit(self):
        config = load_config(DEFAULT_CONFIG)
        controller = make_controller(dict(config["robot"], maximum_speed=1.))
        motion = SimpleNamespace(mode="normal", speed=True, depth_state="idle")
        for direction in (-1., 1.):
            controller.commit([1., 0.], 0.)
            turn = motion_command(controller, motion, [0., .5 * direction], 1/30, 1/30)
            np.testing.assert_array_equal(turn, [0., .5 * direction])

    def test_reverse_needs_recent_trail_and_clear_map(self):
        check = lambda: reverse_clear(self.nav, self.motion.shield, self.escape.trail, .26)
        self.assertTrue(check())
        self.nav.map.obstacles[26, 60] = True
        self.assertFalse(check())
        self.nav.map.obstacles[:] = False
        self.nav.tracker.P[0, 0] = .05
        self.assertFalse(check())
        self.nav.tracker.P[0, 0] = .001
        self.escape.observe(self.nav.frame, 11.)
        self.assertFalse(check())

    def test_one_sided_recovery_does_not_drive_on_missing_depth_or_one_clear_frame(self):
        nav, motion = self.nav, self.motion
        nav.aligned_route = True
        nav.remaining_route = np.array([[0., 0.], [2., .1]])
        nav.guide = SimpleNamespace(route=nav.remaining_route)
        motion.retry_origin = np.zeros(2)
        motion.deadline = 5.
        def step(t, desired):
            nav.frame.frame_id += 1
            return motion.update(nav, np.asarray(desired), np.zeros(2), t)
        with patch("go2_gs_image_nav.gsnav.motion.obstacle_reading",
                   side_effect=[(.54, -1), (.54, -1), (None, 0), (np.inf, 0), (np.inf, 0)]):
            np.testing.assert_allclose(step(0., [.35, 0.]), 0.)
            np.testing.assert_allclose(step(.2, [.35, 0.]), [0., -.5])
            self.assertIsNotNone(motion.probe)
            np.testing.assert_allclose(step(.4, [0., .5]), 0.)
            self.assertEqual(motion.depth_state, "missing")
            np.testing.assert_allclose(step(.6, [0., .5]), 0.)
            self.assertEqual(motion.depth_state, "hold")
            np.testing.assert_allclose(step(.8, [0., .5]), [.35, 0.])
            self.assertEqual(motion.mode, "probe")
        nav.frame.T_odometry_base[0, 3] = .26
        nav.terminal_command = lambda: None
        step(1., [0., .5])
        self.assertIsNone(motion.probe)

    def test_depth_retry_does_not_repeat_a_recent_failed_scan(self):
        nav, motion = self.nav, self.motion
        motion.attempts = 1
        motion.retry_origin = np.zeros(2)
        motion.direction = .5
        motion.begin_escape(nav, 'depth', 8., .55)
        # A short advance puts the robot beside the same corner. On the
        # third attempt alternating the scan blindly would repeat the first.
        motion.attempts = 3
        nav.frame.T_odometry_base[0, 3] = .4
        self.assertEqual(motion.scan_order(nav.frame), (1, 0))
        self.escape.stage = None
        motion.mode, motion.direction, motion.deadline = 'scan', 0., 10.
        with patch.object(motion.shield, "feasible", return_value=[True, False]):
            turn = motion.decide(nav, np.zeros(2), np.zeros(2), 9.)
        np.testing.assert_allclose(turn, [0., .5])

    def test_scan_preference_expires_with_pose_or_odometry_epoch(self):
        frame, motion = self.nav.frame, self.motion
        motion.attempts = 3
        self.escape.reason = 'depth'
        for epoch, distance, heading in ((1, .8, 1.), (1, .1, -1.), (2, .1, 1.)):
            motion.failed_scan = (1, np.eye(4), .5)
            frame.odometry_epoch = epoch
            frame.T_odometry_base[0, 3] = distance
            frame.T_odometry_base[0, 0] = heading
            self.assertEqual(motion.scan_order(frame), (0, 1))
            self.assertIsNone(motion.failed_scan)

    def test_probe_sweeps_the_whole_body_and_keeps_ten_extra_centimetres(self):
        config = MapConfig(resolution_m=.05, robot_radius_m=.29, margin_m=.04)

        def test_wall(axis, position, yaw=0., map_config=config):
            floor = np.ones((120, 120), bool)
            blocked = np.zeros_like(floor)
            index = int(round((3.+position)/.05))
            if axis == 0:
                blocked[index, :] = True
            else:
                blocked[:, index] = True
            grid = NavigationMap(floor, blocked, [-3., -3.], map_config)
            return self.motion.probe_clear(grid, np.array([0., 0., yaw]), .25)

        # Side reserve is .20+.06+.10, forward extent .38+.06+.10+.25.
        self.assertTrue(test_wall(1, .45))
        self.assertFalse(test_wall(1, .45, yaw=np.pi/2))
        self.assertFalse(test_wall(1, .45, map_config=MapConfig(resolution_m=.05)))
        self.assertFalse(test_wall(1, .35))
        self.assertFalse(test_wall(0, .75))
        self.assertTrue(test_wall(0, .85))
        self.assertFalse(test_wall(0, -.55))

    def test_probe_reserve_uses_the_corner_uncertainty_and_never_spends_the_body_margin(self):
        nav, motion = self.nav, self.motion
        nav.tracker.P = np.diag([.01, .02, .01])**2
        self.assertEqual(motion.probe_reserve(nav), .10)
        motion.failed_scan = (nav.frame.odometry_epoch, np.eye(4), .5)
        self.assertEqual(motion.probe_reserve(nav), .10)
        motion.mode = "probe"
        expected = 3.*(.02 + np.hypot(.38+.25, .20)*.01)
        self.assertAlmostEqual(motion.probe_reserve(nav), expected)
        nav.tracker.P = np.zeros((3, 3))
        self.assertEqual(motion.probe_reserve(nav), .05)
        self.assertEqual(motion.margin, .06)
        nav.tracker.P = np.eye(3)*.01
        self.assertGreater(motion.probe_reserve(nav), .30)
        nav.tracker.P[0, 0] = np.nan
        motion.probe = (0., 0., np.zeros(2))
        self.assertIsNone(motion.probe_step(nav, np.zeros(2), 1.))
        self.assertIsNone(motion.probe)

    def test_probe_checks_remaining_distance_and_at_least_one_command_hold(self):
        nav, motion = self.nav, self.motion
        for moved, expected in ((.10, .15), (.24, .07)):
            motion.probe = (0., 0., np.zeros(2))
            nav.frame.T_odometry_base[0, 3] = moved
            with patch.object(motion, "probe_clear", return_value=False) as check:
                self.assertIsNone(motion.probe_step(nav, np.zeros(2), 1.))
                self.assertAlmostEqual(check.call_args.args[-1], expected)

    def test_guarded_probe_expires_and_respects_the_swept_body(self):
        nav, motion = self.nav, self.motion
        for age, angle, allowed in ((2.5, 0., True), (1., .7, True), (1., 0., False)):
            motion.probe = (0., angle, np.zeros(2))
            with patch.object(motion.shield, "feasible", return_value=[allowed]):
                self.assertIsNone(motion.probe_step(nav, np.zeros(2), age))
                self.assertIsNone(motion.probe)

    def test_stall_brake_reverse_and_expiry(self):
        step = lambda t: self.motion.update(self.nav, np.zeros(2), np.zeros(2), t)
        step(0.)
        self.motion.monitor.commanded = 1.
        self.nav.frame.frame_id += 1
        np.testing.assert_array_equal(step(3.), [0., 0.])
        self.assertEqual(self.escape.reason, 'stall')
        self.nav.frame.frame_id += 1
        cmd = step(3.6)
        self.assertEqual(self.motion.mode, 'reverse')
        np.testing.assert_allclose(motion_command(self.controller, self.motion, cmd, 3.6, 1/30), [-.35, 0])
        with self.assertRaises(ValueError):
            motion_command(self.controller, self.motion, [-.5, 0.], 3.6, 1/30)
        np.testing.assert_array_equal(step(3.9), [0., 0.])
        self.nav.frame.T_odometry_base[0, 3] = -.27
        self.nav.frame.frame_id += 1
        np.testing.assert_array_equal(step(4.), [0., 0.])
        self.assertEqual(self.motion.mode, 'settle')
        self.assertEqual(self.motion.resumed, 0)

    def test_no_reverse_without_history(self):
        self.escape.trail.clear()
        self.motion.begin_escape(self.nav, 'depth', 0., .55)
        cmd = self.motion.update(self.nav, np.zeros(2), np.zeros(2), .6)
        self.assertEqual(self.motion.mode, 'settle')
        np.testing.assert_array_equal(cmd, [0, 0])

    def test_side_choice_and_no_route(self):
        def choose(side):
            return bypass(self.nav, np.array([.9, 0.]), np.array([1., 0.]), side)
        self.nav.map.clearance[:] = 1.
        side, points = choose(0)
        self.assertEqual(points.shape, (2, 2))
        self.assertEqual(choose(side)[0], -side)
        self.nav.map.free[:, 70:] = False
        self.assertEqual(choose(0)[0], -1)
        self.nav.map.free[:, :50] = False
        self.assertEqual(choose(0), (0, None))

    def test_attempts_bounded(self):
        self.motion.attempts = 3
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            self.motion.begin_escape(self.nav, 'stall', 0., .44)

    def test_depth_wait_does_not_back_up_near_goal_or_on_missing_data(self):
        from unittest.mock import patch
        self.nav.guide = SimpleNamespace(route=np.array([[0., 0.], [4., 0.]]))
        self.motion.target = np.array([.35, 0.])
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [False]
        with patch('go2_gs_image_nav.gsnav.motion.obstacle_reading', return_value=(.5, 0)):
            self.motion.guard_forward(self.nav, np.zeros(2), 0.)
            self.motion.guard_forward(self.nav, np.zeros(2), 2.8)
            self.assertIsNone(self.escape.stage)
            self.nav.goal.navigation_position_xy[0] = .8
            with self.assertRaisesRegex(ValueError, 'depth_guard_stop'):
                self.motion.guard_forward(self.nav, np.zeros(2), 3.)
        self.nav.goal.navigation_position_xy[0] = 4.
        with patch('go2_gs_image_nav.gsnav.motion.obstacle_reading', return_value=(None, 0)):
            with self.assertRaisesRegex(ValueError, 'depth_guard_missing'):
                self.motion.guard_forward(self.nav, np.zeros(2), 3.)
        self.assertIsNone(self.escape.stage)

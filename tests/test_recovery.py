import unittest
from types import SimpleNamespace
from unittest.mock import Mock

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

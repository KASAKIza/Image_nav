import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from go2_gs_image_nav.gsnav.motion import MotionSupervisor, ProgressMonitor, cruise_allowed


def fixture():
    frame = SimpleNamespace(frame_id=0, T_odometry_base=np.eye(4),
                            K=np.eye(3), T_base_camera=np.eye(4),
                            valid=np.ones((8, 8), bool), depth_m=np.full((8, 8), 3.))
    grid = SimpleNamespace(free=np.ones((40, 40), bool), clearance=np.ones((40, 40)),
                           cells=lambda xy: (xy * 10 + 10).astype(int))
    return SimpleNamespace(frame=frame, tracker=SimpleNamespace(x=np.zeros(3), P=np.eye(3)*.001),
                           map=grid, guide=SimpleNamespace(route=np.array([[0., 0.], [3., 0.]])),
                           goal=SimpleNamespace(navigation_position_xy=np.array([3., 0.])),
                           plan=Mock())


class MotionTests(unittest.TestCase):
    def test_progress_window(self):
        for speed, displacement, stuck in [(0, 0, False), (.35, .5, False), (.35, .05, True)]:
            monitor = ProgressMonitor()
            for i in range(16):
                monitor.commanded = speed*i/5
                result = monitor.observe(i/5, np.array([displacement*i/15, 0.]))
                self.assertEqual(result, i == 15 and stuck)
            self.assertFalse(monitor.observe(3.2, np.array([.5, 0.])))

    def test_boost_gates(self):
        nav = fixture()
        shield = Mock()
        shield.feasible.return_value = [True]

        def check(v=.35, w=0):
            return cruise_allowed(nav, [v, w], [0, 0], shield)

        self.assertTrue(check())
        self.assertFalse(check(0., .5))
        self.assertFalse(check(.35, .75))
        nav.tracker.P[0, 0] = .04
        self.assertFalse(check())
        nav.tracker.P[0, 0] = .001
        nav.map.clearance[:] = .4
        self.assertFalse(check())
        nav.map.clearance[:] = 1.
        nav.frame.valid[:] = False
        self.assertFalse(check())
        nav.frame.valid[:] = True
        nav.guide.route[-1] = [0., 3.]
        self.assertFalse(check())
        nav.guide.route[-1] = [3., 0.]
        nav.goal.navigation_position_xy[0] = 1.
        self.assertFalse(check())
        nav.goal.navigation_position_xy[0] = 3.
        shield.feasible.return_value = [False]
        self.assertFalse(check())

    def supervisor(self):
        from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
        config = load_config(DEFAULT_CONFIG)
        config['gsnav'].update(stuck_recovery=True, adaptive_speed=True)
        nav = fixture()
        supervisor = MotionSupervisor(nav, config)
        supervisor.shield = Mock()
        supervisor.shield.feasible.return_value = [False, True]
        return supervisor, nav

    def test_speed_tiers_and_cap(self):
        motion, nav = self.supervisor()
        nav.map.free = np.ones((80, 80), bool)
        nav.map.clearance = np.ones((80, 80))
        nav.guide.route[-1] = [6., 0.]
        nav.goal.navigation_position_xy[:] = [6., 0.]
        motion.fast_shield = Mock()
        motion.fast_shield.feasible.return_value = [True]
        motion.shield.feasible.return_value = [True]

        def choose(clearance, cap=1., turn=0.):
            motion.cap = cap
            nav.frame.frame_id += 1
            nav.map.clearance[:] = clearance
            return motion.update(nav, np.array([.35, turn]), np.zeros(2),
                                 nav.frame.frame_id / 5)[0]

        # A bend beyond the five-metre lookahead uses the previous tier rules.
        nav.guide.route = np.array([[0., 0.], [5.5, 0.], [6., 1.]])
        nav.goal.navigation_position_xy[:] = [6., 1.]
        self.assertEqual(choose(1.), 1.)
        self.assertEqual(choose(.8), .8)
        self.assertEqual(choose(.7), .5)
        self.assertEqual(choose(.6), .35)
        self.assertEqual(choose(1., .5), .5)
        self.assertEqual(choose(1., .8), .8)
        self.assertEqual(choose(1., turn=.5), .35)
        motion.fast_shield.feasible.return_value = [False]
        self.assertEqual(choose(1.), .5)
        motion.shield.feasible.return_value = [False]
        self.assertEqual(choose(1.), .35)

    def test_early_cruise_requires_clear_straight_approach(self):
        motion, nav = self.supervisor()
        nav.map.free = np.ones((100, 100), bool)
        nav.map.clearance = np.full((100, 100), .68)
        nav.guide.route = np.array([[0., 0.], [.4, -.11], [7., 0.]])
        nav.goal.navigation_position_xy[:] = [7., 0.]
        shield = Mock()
        shield.feasible.return_value = [True]

        def check():
            return cruise_allowed(nav, [.35, 0.], [0., 0.], shield, 1.)

        self.assertTrue(check())
        self.assertFalse(cruise_allowed(nav, [.35, 0.], [0., 0.], shield, 1., early_cruise=False))
        self.assertTrue(cruise_allowed(nav, [.35, -.25], [0., 0.], shield, 1.))
        self.assertEqual(shield.feasible.call_args.args[1], [[1., -.25]])
        self.assertFalse(cruise_allowed(nav, [.35, -.5], [0., 0.], shield, 1.))
        nav.map.clearance[45, 10] = .4
        self.assertFalse(check())
        nav.map.clearance[45, 10] = .68
        nav.tracker.x[2] = .15
        self.assertFalse(check())
        nav.tracker.x[2] = 0.
        nav.guide.route[1, 1] = -.35
        self.assertFalse(check())
        nav.guide.route[1, 1] = -.11
        shield.feasible.return_value = [False]
        self.assertFalse(check())

    def test_stop_scan_recheck_and_replan(self):
        motion, nav = self.supervisor()

        def step(t):
            nav.frame.frame_id = t
            return motion.update(nav, np.array([.35, 0.]), np.zeros(2), t)

        step(0)
        motion.monitor.commanded = 1.
        np.testing.assert_array_equal(step(3.), [0., 0.])
        self.assertEqual(motion.mode, 'stop')
        np.testing.assert_array_equal(step(3.2), [0., 0.])
        np.testing.assert_array_equal(step(3.6), [0., -.5])
        motion.shield.feasible.return_value = [False, False]
        np.testing.assert_array_equal(step(3.8), [0., 0.])
        self.assertEqual(motion.mode, 'replan')
        step(3.8)
        nav.plan.assert_called_once()
        self.assertEqual(motion.attempts, 1)
        np.testing.assert_array_equal(step(4.), [0., 0.])
        self.assertEqual(motion.mode, 'blocked')
        motion.shield.feasible.return_value = [True]
        self.assertEqual(step(4.2)[0], .35)
        self.assertEqual(motion.mode, 'retry')
        nav.tracker.x[0] += .4
        step(4.4)
        self.assertEqual(motion.resumed, 0)
        nav.frame.T_odometry_base[0, 3] = .26
        step(4.6)
        self.assertEqual(motion.resumed, 1)

    def test_blocked_retry_times_out(self):
        motion, nav = self.supervisor()
        motion.mode = 'replan'
        motion.retry_origin = np.zeros(2)
        motion.deadline = 5.
        with self.assertRaisesRegex(ValueError, 'no_progress'):
            motion.update(nav, np.array([.35, 0.]), np.zeros(2), 5.)

    def test_retry_limit(self):
        motion, nav = self.supervisor()
        motion.attempts = 3
        motion.monitor.observe(0, np.zeros(2))
        motion.monitor.commanded = .6
        with self.assertRaisesRegex(ValueError, 'exhausted'):
            motion.update(nav, np.zeros(2), np.zeros(2), 3.)

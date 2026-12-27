import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
from go2_gs_image_nav.gsnav.local_motion import (braking_limit, local_path, local_speed,
                                               obstacle_reading, straight_distance)
from go2_gs_image_nav.gsnav.motion import MotionSupervisor


class LocalMotionTests(unittest.TestCase):
    def setUp(self):
        # Optical right/down/forward to body forward/left/up.
        mount = np.array([[0., 0., 1., .26], [-1., 0., 0., 0.],
                          [0., -1., 0., .1], [0., 0., 0., 1.]])
        self.frame = SimpleNamespace(frame_id=0, valid=np.ones((120, 160), bool),
                                     depth_m=np.full((120, 160), 5.),
                                     K=np.array([[100., 0., 80.], [0., 100., 60.], [0., 0., 1.]]),
                                     T_odometry_base=np.eye(4), T_base_camera=mount)
        grid = SimpleNamespace(free=np.ones((160, 160), bool), clearance=np.ones((160, 160)),
                               cells=lambda p: np.floor(p*20+40).astype(int))
        self.nav = SimpleNamespace(frame=self.frame, map=grid,
            guide=SimpleNamespace(route=np.array([[0., 0.], [4., 0.], [4., 5.]])),
            tracker=SimpleNamespace(x=np.zeros(3), P=np.eye(3)*.001))
        config = load_config(DEFAULT_CONFIG)
        config['gsnav'].update(local_speed=True, adaptive_speed=True, depth_guard=True)
        self.motion = MotionSupervisor(self.nav, config)
        self.motion.fast_shield = Mock()
        self.motion.fast_shield.feasible.return_value = [True]

    def step(self, i):
        self.frame.frame_id = i
        return self.motion.update(self.nav, np.array([.35, 0.]), np.zeros(2), i*.2)[0]

    def test_bend_only_limits_nearby_sections(self):
        self.assertEqual(self.step(0), 1.)
        self.nav.tracker.x[0] = 2.5
        distance = straight_distance(local_path(self.nav), self.nav.tracker.x, self.nav.map, .06, .2)
        self.assertLess(distance, 2.)
        self.assertLess(self.step(1), .8)
        self.nav.tracker.x[0] = 3.6
        self.assertEqual(self.step(2), .35)

    def test_braking_and_hysteresis(self):
        v = braking_limit(.4, .35)
        self.assertAlmostEqual(v*.3 + (v**2-.35**2)/2, .4)
        self.assertEqual(local_speed(2.95, 1., .35, 1.), 1.)
        self.assertEqual(local_speed(2.95, .8, .35, 1.), .8)
        self.assertEqual(local_speed(.5, 1., .35, 1.), .35)

    def raised_floor(self):
        # Simulate a horizontal surface 10 cm below the body origin.
        rows = np.arange(76, 120)
        self.frame.depth_m[rows] = (20. / (rows - 60))[:, None]

    def test_raised_floor_requires_free_map(self):
        self.raised_floor()
        path = local_path(self.nav)
        self.assertLess(obstacle_reading(self.frame, path, .26)[0], .7)
        self.assertGreater(self.step(0), 0.)
        self.nav.map.free[:] = False
        self.assertEqual(self.step(1), 0.)

    def test_unmapped_box_above_raised_floor_still_stops(self):
        self.raised_floor()
        self.frame.depth_m[52:108, 68:92] = .31
        self.assertEqual(self.step(0), 0.)
        self.assertEqual(self.motion.depth_state, 'stop')

    def test_low_vertical_strip_is_not_a_floor(self):
        self.frame.depth_m[96:, :] = .32
        self.assertEqual(self.step(0), 0.)

    def test_side_column_and_isolated_noise(self):
        self.frame.depth_m[40:80, 0:20] = 1.
        self.frame.depth_m[60, 80] = .3
        self.assertEqual(self.step(0), 1.)

    def test_route_beyond_turn(self):
        self.nav.guide.route = np.array([[0., 0.], [1.5, 0.], [1.5, 1.]])
        self.frame.depth_m[40:80, 24:40] = 1.24
        d, _ = obstacle_reading(self.frame, local_path(self.nav), .26)
        self.assertTrue(1.9 < d < 2.3)

    def test_brake_stop_and_resume(self):
        self.frame.depth_m[40:80, 60:100] = .7
        self.assertTrue(.35 < self.step(0) < 1.)
        self.assertEqual(self.motion.depth_state, 'slow')
        self.frame.depth_m[40:80, 60:100] = .3
        self.assertEqual(self.step(1), 0.)
        self.assertEqual(self.motion.depth_state, 'stop')
        self.frame.depth_m[:] = 5.
        self.assertEqual(self.step(2), 0.)
        self.assertEqual(self.step(2), 0.)
        self.assertEqual(self.step(3), 1.)

    def test_pivot_only_when_route_turns_and_shield_allows(self):
        self.nav.guide.route = np.array([[0., 0.], [0., 3.]])
        self.frame.depth_m[:] = .32
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True]
        self.assertEqual(self.step(0), 0.)
        self.assertEqual(self.motion.target[1], .5)
        self.motion.shield.feasible.return_value = [False]
        self.assertEqual(self.step(1), 0.)
        self.assertEqual(self.motion.target[1], 0.)

    def test_side_obstacle_never_commands_forward(self):
        self.frame.depth_m[40:80, 16:40] = .33
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True]
        self.assertEqual(self.step(0), 0.)
        self.assertEqual(self.step(1), 0.)
        self.assertEqual(self.motion.target[1], -.5)
        self.assertEqual(self.motion.depth_state, 'pivot')

    def test_one_goal_scan_only_with_recovery(self):
        self.frame.depth_m[:] = .32
        self.nav.guide.route = np.array([[0., 0.], [.55, 0.]])
        self.assertEqual(self.step(0), 0.)
        self.assertEqual(self.step(5), 0.)
        self.assertFalse(self.motion.inspected_goal)
        self.motion.recovery = True
        self.assertEqual(self.step(6), 0.)
        self.assertEqual(self.motion.mode, 'scan')
        self.assertTrue(self.motion.inspected_goal)
        self.assertEqual(self.motion.attempts, 1)
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True, True]
        self.assertEqual(self.step(7), 0.)
        self.assertEqual(self.motion.target[1], .5)

    def test_missing_depth_timeout(self):
        self.frame.valid[:] = False
        self.assertEqual(self.step(0), 0.)
        with self.assertRaisesRegex(ValueError, 'depth_guard_missing'):
            self.step(15)

    def test_guard_without_speed_or_during_retry(self):
        self.motion.local = self.motion.speed = False
        self.frame.depth_m[:] = .3
        self.assertEqual(self.step(0), 0.)
        self.motion.retry_origin = np.zeros(2)
        self.motion.deadline = 5.
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True]
        self.assertEqual(self.step(1), 0.)
        self.assertEqual(self.motion.depth_state, 'stop')

    def test_finish_step_needs_clearance_and_forward_motion(self):
        self.motion.precision = True
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True]
        self.nav.goal = SimpleNamespace(navigation_position_xy=np.array([.2, 0.]))
        self.nav.guide.route = np.array([[0., 0.], [.2, 0.]])
        moving = np.array([.35, 0.])
        self.assertFalse(self.motion.finish_step(self.nav, np.zeros(2)))
        self.frame.depth_m[:] = .31
        self.assertFalse(self.motion.finish_step(self.nav, moving))
        self.frame.depth_m[:] = 5.
        self.motion.shield.feasible.return_value = [False]
        self.assertFalse(self.motion.finish_step(self.nav, moving))
        self.motion.shield.feasible.return_value = [True]
        self.assertTrue(self.motion.finish_step(self.nav, moving))
        self.assertEqual(self.step(0), .35)
        self.assertEqual(self.motion.depth_state, 'approach')
        self.frame.frame_id += 1
        self.assertFalse(self.motion.finish_step(self.nav, moving))
        self.motion.depth_state = "clear"
        self.nav.tracker.x[0] = .08
        self.assertFalse(self.motion.finish_step(self.nav, moving))

    def test_checked_step_never_overrides_depth_stop(self):
        self.motion.precision = True
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True, False, False]
        self.nav.goal = SimpleNamespace(navigation_position_xy=np.array([1.5, 0.]))
        turn = np.array([0., .5])
        result = self.motion.update(self.nav, turn, np.zeros(2), 0.)
        np.testing.assert_allclose(result, [.35, 0.])
        self.frame.frame_id += 1
        self.frame.depth_m[:] = .3
        result = self.motion.update(self.nav, turn, np.zeros(2), .2)
        self.assertEqual(result[0], 0.)
        self.assertEqual(self.motion.depth_state, 'stop')
        self.motion.shield.feasible.return_value = [False]*3
        np.testing.assert_allclose(self.motion.aligned_step(self.nav, turn, np.zeros(2)), turn)

    def test_passage_requires_sustained_narrowing_and_feasible_gait(self):
        self.motion.center = True
        self.nav.guide.route = np.column_stack((np.arange(60)*.05, np.arange(60)*.005))
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True]*4
        self.assertIsNone(self.motion.passage_step(self.nav, np.zeros(2), np.zeros(2)))
        self.nav.map.clearance[48:56, :] = .34
        self.assertEqual(self.step(0), .35)
        self.assertEqual(self.motion.mode, 'passage')
        self.assertGreater(self.motion.target[1], 0)
        self.motion.shield.feasible.return_value = [False]*4
        self.assertIsNone(self.motion.passage_step(self.nav, np.zeros(2), np.zeros(2)))
        self.motion.shield.feasible.return_value = [True]*4
        self.frame.depth_m[:] = .3
        self.assertEqual(self.step(1), 0.)

    def test_passage_pivot_requires_clear_footprint(self):
        self.nav.guide.route = np.column_stack((np.arange(60)*.05, np.arange(60)*.01))
        self.nav.map.clearance[48:56, :] = .34
        self.motion.shield = Mock()
        self.motion.shield.feasible.side_effect = [[False]*4, [True], [False]*4, [False]]
        wrong_turn = np.array([0., -.5])
        step = self.motion.passage_step(self.nav, np.zeros(2), wrong_turn)
        np.testing.assert_allclose(step, [0., .5])
        self.assertIsNone(self.motion.passage_step(self.nav, np.zeros(2), wrong_turn))

    def test_retry_uses_short_turn_and_respects_shield(self):
        self.motion.precision = self.motion.inspected_goal = True
        self.motion.retry_origin = np.zeros(2)
        self.motion.deadline = 5.
        self.nav.goal = SimpleNamespace(navigation_position_xy=np.array([-.2, -.2]))
        self.motion.shield = Mock()
        self.motion.shield.feasible.side_effect = [[True], [False]]
        turn = np.array([0., 1.])
        result = self.motion.update(self.nav, turn, np.zeros(2), 0.)
        np.testing.assert_allclose(result, [0., -.5])
        self.frame.frame_id += 1
        result = self.motion.update(self.nav, turn, np.zeros(2), .2)
        np.testing.assert_allclose(result, [0., 0.])

    def test_uncertain_cruise_needs_extra_space_and_cannot_accelerate(self):
        self.motion.sustain = True
        self.nav.goal = SimpleNamespace(navigation_position_xy=np.array([4., 0.]))
        self.nav.tracker.P[0, 0] = .16**2
        ref = np.array([.35, 0.])
        moving = np.array([.8, 0.])
        self.assertEqual(self.motion.local_reference(self.nav, ref, moving)[0], .35)
        self.motion.target = moving.copy()
        self.assertEqual(self.motion.local_reference(self.nav, ref, moving)[0], .8)
        self.nav.map.clearance[:] = .6
        self.assertEqual(self.motion.local_reference(self.nav, ref, moving)[0], .35)
        self.nav.map.clearance[:] = 1.
        self.nav.tracker.P[0, 0] = .21**2
        self.assertEqual(self.motion.local_reference(self.nav, ref, moving)[0], .35)

    def test_final_turn_uses_goal_and_checks_map_and_footprint(self):
        self.nav.goal = SimpleNamespace(navigation_position_xy=np.array([.3, -.4]))
        self.nav.map.line_clear = Mock(return_value=True)
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True]
        command = self.motion.direct_step(self.nav, np.zeros(2))
        self.assertEqual(command[0], 0.)
        self.assertLess(command[1], 0.)
        self.motion.shield.feasible.return_value = [False]
        self.assertIsNone(self.motion.direct_step(self.nav, np.zeros(2)))
        self.nav.map.line_clear.return_value = False
        self.motion.shield.feasible.return_value = [True]
        self.assertIsNone(self.motion.direct_step(self.nav, np.zeros(2)))

    def test_pursuit_curvature_and_obstacle_override(self):
        self.motion.direct = self.motion.smooth = True
        self.nav.map.line_clear = Mock(return_value=True)
        self.nav.goal = SimpleNamespace(navigation_position_xy=np.array([.7, -.2]))
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True]
        command = self.motion.direct_step(self.nav, np.array([.35, -.25]))
        self.assertAlmostEqual(command[1], 2 * .35 * (-.2) / (.7**2+.2**2))
        self.frame.depth_m[:] = .3
        self.assertEqual(self.step(0), 0.)

    def test_uncertain_cruise_disallows_upcoming_turn_or_depth_loss(self):
        self.motion.sustain = True
        self.nav.tracker.P[0, 0] = .16**2
        self.nav.goal = SimpleNamespace(navigation_position_xy=np.array([4., 3.]))
        ref = np.array([.35, 0.])
        self.motion.target = np.array([1., 0.])
        self.assertEqual(self.motion.local_reference(self.nav, ref, self.motion.target)[0], .35)
        self.nav.goal.navigation_position_xy[1] = 0.
        self.frame.valid[:] = False
        self.assertEqual(self.motion.local_reference(self.nav, ref, self.motion.target)[0], .35)

    def test_direct_steering_latched_until_exit(self):
        self.motion.direct = self.motion.smooth = True
        self.nav.map.line_clear = Mock(return_value=True)
        self.nav.goal = SimpleNamespace(navigation_position_xy=np.array([.7, .1]))
        self.motion.shield = Mock()
        self.motion.shield.feasible.return_value = [True]
        first = self.motion.direct_step(self.nav, np.array([.35, 0.]))
        turning = np.array([.35, .25])
        np.testing.assert_allclose(self.motion.direct_step(self.nav, turning), first)
        self.nav.map.line_clear.return_value = False
        self.assertIsNone(self.motion.direct_step(self.nav, turning))
        self.nav.map.line_clear.return_value = True
        self.assertNotEqual(self.motion.direct_step(self.nav, turning)[1], first[1])

"""Candidate quality, route execution, visual initialization and batch artifacts."""
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.candidates import _checked, _edges, _search
from go2_gs_image_nav.gsnav.evaluate_layouts import evaluate
from go2_gs_image_nav.gsnav.layout import Layout, poses_clear
from go2_gs_image_nav.gsnav.layout_navigation import (
    LayoutNavigator, Plan, bend_approach, bend_correction,
)
from go2_gs_image_nav.navigator import ImageGoal
from go2_gs_image_nav.navigation_map import NavigationMap


ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ROOT / "config/layouts"
CONFIG = load_config()
SAFETY = CONFIG['gsnav']['safety']


def corridor(case):
    layout = Layout.load(LAYOUTS / f"corridor_{case}.json")
    base = NavigationMap.load(Path(CONFIG["prepared"]) / "navigation.npz")
    grid, _ = layout.apply(base, SAFETY)
    return layout, grid


class CandidateTests(unittest.TestCase):
    def test_direct_path_blocked_and_detour_reaches_exact_xy(self):
        for name in ("clear", "box", "slalom"):
            layout, grid = corridor(name)
            plan = Plan.build(grid, layout.start, layout.goal, SAFETY)
            self.assertEqual(plan.line_clear, name == "clear")
            self.assertEqual(len(plan.routes), 3)
            scores = [r.score for r in plan.routes]
            self.assertEqual(sorted(scores), scores)
            for route in plan.routes:
                p = route.points
                np.testing.assert_array_equal(p[[0, -1]], [layout.start[:2], layout.goal])
                delta = np.diff(p, axis=0)
                self.assertAlmostEqual(np.linalg.norm(delta, axis=1).sum(), route.length_m)
                self.assertGreater(route.clearance_m, grid.config.robot_radius_m)
                headings = np.arctan2(delta[:, 1], delta[:, 0])
                self.assertTrue(poses_clear(grid, np.c_[p, np.r_[headings, headings[-1]]], SAFETY))
            for a, b in combinations(plan.routes, 2):
                distances = cdist(a.points, b.points)
                offsets = np.r_[distances.min(axis=0), distances.min(axis=1)]
                self.assertGreaterEqual(offsets.max(), .32)
                self.assertGreaterEqual(offsets.mean(), .08)
            if name == "box":
                # A shortcut next to the box previously lost 10 cm of clearance.
                self.assertGreaterEqual(min(r.clearance_m for r in plan.routes), .39)

    def test_fully_blocked_and_coincident_return_no_route(self):
        layout, grid = corridor("wall")
        for goal in (layout.goal, layout.start[:2]):
            plan = Plan.build(grid, layout.start, goal, SAFETY)
            self.assertTrue(plan.reason)
            self.assertEqual(plan.routes, [])
            self.assertIsNone(plan.metrics()["selected"])

    def test_diagonal_cannot_slip_through_two_blocked_cells(self):
        free = np.eye(2, dtype=bool)
        with self.assertRaises(ValueError):
            _search(_edges(free), np.ones_like(free, float), (0, 0), (1, 1))

    def test_unsafe_turn_between_safe_orientations_is_rejected(self):
        # A box in the diagonal corner is clear at 0 and 90 degrees.
        floor = np.ones((80, 80), bool)
        occupied = ~floor
        occupied[47, 47] = True
        _, original = corridor("clear")
        grid = NavigationMap(floor, occupied, [-2, -2], original.config)
        self.assertTrue(poses_clear(grid, [[0, 0, 0], [0, 0, np.pi/2]], SAFETY))
        self.assertIsNone(_checked(grid, np.array([[0., 0.], [0., .8]]), 0., SAFETY, grid.clearance))

    def test_single_route_comparison_uses_the_same_camera_origin_or_skips_query(self):
        from go2_gs_image_nav.gsnav.evaluate_layouts import _baseline
        layout, grid = corridor("clear")
        origin = (-7.65, -2.70, -.18)
        with patch("go2_gs_image_nav.visual_route.ExternalRoutePlanner") as planner:
            self.assertIsNone(_baseline(grid, None, layout.goal)["baseline_length_m"])
            planner.assert_not_called()
            query = planner.return_value.path
            query.return_value = np.array([origin[:2], layout.goal])
            _baseline(grid, origin, layout.goal)
            query.assert_called_once_with(origin[:2], layout.goal)

    def test_batch_reports_before_after_and_a_blocked_case(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            paths = [LAYOUTS / f"corridor_{case}.json" for case in ("clear", "box", "wall")]
            rows = evaluate(CONFIG, paths, out)
            self.assertEqual([r['original_line_clear'] for r in rows], [True]*3)
            self.assertEqual([r['line_clear'] for r in rows], [True, False, False])
            self.assertEqual([r['candidates'] for r in rows], [3, 3, 0])
            self.assertEqual(rows[2]["status"], "unreachable")
            self.assertIsNone(rows[2]["length_m"])
            self.assertTrue((out / "summary.csv").is_file())
            for path, row in zip(paths, rows):
                self.assertTrue((out / path.stem / "routes.png").is_file())
                data = json.loads((out / path.stem / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(len(data["paths"]), row["candidates"])
                self.assertEqual(len(data["candidates"]), row["candidates"])


class ExecutionTests(unittest.TestCase):
    def test_shorter_lookahead_only_for_unaligned_narrow_routes(self):
        nav = self.navigator("clear")
        nav.begin()
        ordinary = nav.follower.lookahead
        route = replace(nav.proposal.routes[0], clearance_m=nav.map.config.robot_radius_m + .01)
        nav.follow(route)
        self.assertLess(nav.follower.lookahead, ordinary)
        self.assertAlmostEqual(nav.follower.lookahead,
                               SAFETY["body_half_size_m"][1] + SAFETY["margin_m"])
        nav.follow(replace(route, aligned=True))
        self.assertEqual(nav.follower.lookahead, ordinary)

    def test_centred_passage_uses_normal_lookahead_after_lateral_correction(self):
        nav = self.navigator("clear")
        nav.begin()
        nav.aligned_route = True
        start = nav.route[0]
        axis = nav.route[-1] - start
        axis /= np.linalg.norm(axis)
        nav.tracker.x[:2] = start + .04 * np.array([-axis[1], axis[0]])
        nav.observe_rgbd(SimpleNamespace(frame_id=1))
        speed, turn = nav.reference()
        self.assertGreater(speed, 0.)
        self.assertLess(turn, 0.)
        np.testing.assert_allclose(nav.guide.target, start + axis * nav.follower.lookahead, atol=.001)

    def test_uncertain_passage_holds_chord_until_a_precise_fix(self):
        nav = self.navigator("clear")
        nav.begin()
        nav.aligned_route = True
        axis = nav.route[-1] - nav.route[0]
        axis /= np.linalg.norm(axis)
        x = nav.tracker.x
        x[:2] += .04 * np.array([-axis[1], axis[0]])
        x[2] = np.arctan2(axis[1], axis[0])
        nav.tracker.P[:2, :2] = np.eye(2) * (2*SAFETY["margin_m"])**2
        nav.observe_rgbd(SimpleNamespace(frame_id=1))
        with patch.object(nav, "check_command", side_effect=lambda cmd, _: cmd) as check:
            speed, turn = nav.reference()
            self.assertGreater(speed, 0.)
            self.assertAlmostEqual(turn, 0., places=5)
            nav.tracker.P[:2, :2] = np.eye(2) * .01**2
            nav.observe_rgbd(SimpleNamespace(frame_id=2))
            self.assertLess(nav.reference()[1], 0.)
            self.assertEqual(check.call_count, 2)

    def test_bend_correction_uses_signed_curvature_and_stops_at_the_final_chord(self):
        theta = np.linspace(0., .6, 101)
        curve = np.column_stack((np.sin(theta), 1.-np.cos(theta)))
        for sign in (1., -1.):
            lead = bend_correction(curve*[1., sign], .35, .32)
            self.assertAlmostEqual(lead, sign*(.35-.8*.32), places=4)
        self.assertEqual(bend_correction(curve, 0., .32), 0.)
        self.assertEqual(bend_correction(curve[-20:], .35, .32), 0.)
        self.assertEqual(bend_correction(curve*[1., 0.], .35, .32), 0.)

    def test_sustained_corner_mask_includes_approach_but_not_endpoints(self):
        x = np.linspace(0., 1., 51)
        route = np.vstack((np.column_stack((x, x*0)),
                           np.column_stack((1.+0*x[1:], x[1:]))))
        mask = bend_approach(route, SAFETY, .32)
        self.assertTrue(mask[35] and mask[50])
        self.assertFalse(mask[0] or mask[-1])
        self.assertFalse(bend_approach(route*[1., 0.], SAFETY, .32).any())
        self.assertFalse(bend_approach(route[:2], SAFETY, .32).any())

    def test_curvature_lead_is_suppressed_only_for_inside_drift(self):
        theta = np.linspace(0., 1.4, 101)
        for sign in (-1., 1.):
            arc = .4*np.column_stack((np.sin(theta), sign*(1.-np.cos(theta))))
            def lead(lateral):
                return bend_correction(arc, .35, .32, position=np.array([0., sign*lateral]),
                                       tolerance=.06)
            self.assertEqual(lead(.075), 0.)
            self.assertGreater(sign*lead(.04), 0.)
            self.assertAlmostEqual(lead(-.075), bend_correction(arc, .35, .32))

    def test_terminal_pivot_anticipates_only_a_moving_approach(self):
        nav = self.navigator()
        nav.begin()
        nav.final_pivot = np.zeros(2)
        nav.route = np.array([[-1., 0.], [0., 0.], [0., 1.]])
        nav.tracker.x = np.array([-.15, 0., np.pi])
        nav.terminal_command([.35, 0.])
        self.assertFalse(nav.on_final_leg)
        nav.tracker.x[2] = 0.
        self.assertGreater(nav.terminal_command([0., 0.])[0], 0.)
        self.assertFalse(nav.on_final_leg)
        speed, turn = nav.terminal_command([.35, 0.])
        self.assertTrue(nav.on_final_leg)
        self.assertEqual(speed, 0.)
        self.assertGreater(turn, 0.)

    def test_final_leg_stops_even_if_one_stride_skips_the_braking_circle(self):
        nav = self.navigator()
        nav.begin()
        nav.final_pivot = nav.route[-1] - [.7, 0.]
        nav.on_final_leg = True
        nav.tracker.x = np.r_[nav.route[-1] + [-.04, .10], 0.]
        self.assertFalse(nav.stop_on_final_leg([0., 0.]))
        self.assertFalse(nav.follower.completed)
        nav.observe_rgbd(SimpleNamespace(frame_id=17))
        np.testing.assert_array_equal(nav.reference(applied_command=[.35, 0.]), [0., 0.])
        self.assertTrue(nav.follower.completed)

    def test_large_lateral_miss_needs_a_new_route(self):
        nav = self.navigator()
        nav.begin()
        nav.final_pivot = nav.route[-1] - [.7, 0.]
        nav.on_final_leg = True
        nav.tracker.x = np.r_[nav.route[-1] + [.02, .26], 0.]
        with patch.object(nav, "plan") as plan:
            self.assertTrue(nav.stop_on_final_leg([.35, 0.]))
            plan.assert_called_once_with(safety=True)
        self.assertFalse(nav.follower.completed)

    def navigator(self, case="box"):
        layout, grid = corridor(case)
        scene = SimpleNamespace(config=CONFIG, root=ROOT, mount=np.eye(4), map=grid, boxes=layout.obstacles)
        with patch("go2_gs_image_nav.navigator.VisualDatabase"):
            nav = LayoutNavigator(scene)
        nav.tracker.predict(np.eye(4), 1)
        visual = SimpleNamespace(T_navigation_camera=pose(*layout.start))
        nav.tracker.correct(visual, np.eye(4), 1)
        nav.prepare(ImageGoal(np.array(layout.goal), np.array(layout.goal), None))
        self.assertIs(nav.map, grid)
        self.assertIs(nav.shield.map, grid)
        return nav

    def test_wall_near_photo_does_not_force_a_detour_or_move_the_scoring_target(self):
        nav = self.navigator("clear")
        floor = np.ones((120, 80), bool)
        wall = ~floor
        wall[100, :] = True
        nav.map = NavigationMap(floor, wall, [-3., -2.], nav.map.config)
        start = nav.tracker.x = np.array([-1., .025, 0.])
        goal = np.array([1.59, .025])
        nav.prepare(ImageGoal(goal, goal, None))
        exact = nav.proposal.routes[0]
        np.testing.assert_allclose(exact.points[-1], goal)
        nav.prepare(ImageGoal(goal, goal, object()))
        nav.begin()
        self.assertEqual(len(nav.proposal.routes), 3)
        self.assertLess(nav.proposal.routes[0].length_m, exact.length_m - 1.)
        self.assertLess(np.linalg.norm(nav.route[-1] - goal), nav.stopping_radius)
        np.testing.assert_allclose(nav.route[0], start[:2])
        np.testing.assert_allclose(nav.follower.arrival, goal)
        self.assertLessEqual(nav.follower.radius, nav.stopping_radius)

    def test_selected_route_survives_begin_and_is_not_replaced_by_photo_goal(self):
        nav = self.navigator()
        nav.selected = 2
        nav.begin()
        self.assertIs(nav.route, nav.proposal.routes[2].points)
        np.testing.assert_allclose(nav.tracker.x, corridor("box")[0].start)
        np.testing.assert_array_equal(nav.goal.navigation_position_xy, corridor("box")[0].goal)
        self.assertEqual(nav.proposal.metrics(nav.selected)["selected"], 3)
        with self.assertRaises(ValueError):
            self.navigator("wall").begin()

    def test_blocked_step_can_align_to_tangent_without_cutting_the_bend(self):
        nav = self.navigator()
        nav.begin()
        nav.route = np.array([[0., 0.], [.08, 0.], [.2, -.4]])
        nav.tracker.x = np.array([0., 0., -.18])
        with patch.object(nav.shield, "feasible", side_effect=[[False], [True]]) as shield:
            # The forward target is to the right. First free the rear by
            # rotating to the left onto the local tangent at this corner.
            step = nav.check_command(np.array([.35, -.2]), np.array([.35, -.1]))
            np.testing.assert_array_equal(step, [0., .5])
            self.assertEqual(shield.call_count, 2)
            np.testing.assert_array_equal(shield.call_args.args[1][0], step)
        with patch.object(nav.shield, "feasible", return_value=[True]):
            nav.tracker.x[2] = 0.
            command = np.array([.35, -.2])
            # Release exactly one update before reversing the steering rate.
            np.testing.assert_array_equal(nav.check_command(command, step), [.35, 0.])
            np.testing.assert_array_equal(nav.check_command(command, [.35, 0.]), command)

    def test_narrow_straight_corrects_drift_before_a_full_stop(self):
        # Replay a near-wall estimate from a noisy traversal. The current
        # command can still stop, but continuing off-axis would use the buffer.
        old, base = corridor("clear")
        layout = Layout(old.start, old.goal, ((-4.8, -3.25, .5, 1.),))
        grid, _ = layout.apply(base, SAFETY)
        scene = SimpleNamespace(config=CONFIG, root=ROOT, mount=np.eye(4), map=grid, boxes=layout.obstacles)
        with patch("go2_gs_image_nav.navigator.VisualDatabase"):
            nav = LayoutNavigator(scene)
        nav.tracker.predict(np.eye(4), 1)
        visual = SimpleNamespace(T_navigation_camera=pose(*layout.start))
        nav.tracker.correct(visual, np.eye(4), 1)
        nav.prepare(ImageGoal(np.array(layout.goal), np.array(layout.goal), None))
        nav.selected = 1
        nav.begin()
        nav.tracker.x = np.array([-4.8404, -2.3990, -.1191])
        requested, applied = np.array([.35, .01]), np.array([.35, -.024])
        self.assertTrue(poses_clear(grid, [nav.tracker.x], SAFETY))
        self.assertFalse(poses_clear(grid, [nav.tracker.x], SAFETY, padding=.0125))
        np.testing.assert_allclose(nav.check_command(requested, applied), [.35, .5])
        np.testing.assert_allclose(nav.check_command(requested, [.35, .024]), requested)
        # Do not send an unapproved alternative, override the doorway
        # controller, or reintroduce forward motion after a stop.
        with patch.object(nav.shield, "feasible", side_effect=[[True], [False]]):
            np.testing.assert_array_equal(nav.check_command(requested, applied), requested)
        np.testing.assert_array_equal(nav.check_command(np.zeros(2), applied), [0., 0.])
        nav.aligned_route = True
        np.testing.assert_array_equal(nav.check_command(requested, applied), requested)
        nav.aligned_route = False
        nav.route = np.array([[-4.84, -2.425], [-4.8, -2.425], [-4.35, -2.67]])
        np.testing.assert_array_equal(nav.check_command(requested, applied), requested)

        # Near a wall after a bend, a 0.10 rad steering step improves a
        # 0.07 rad misalignment but would increase a 0.04 rad one.
        nav.route = np.array([[-4.8, -2.425], [-4.6, -2.425], [-4.2, -2.425]])
        nav.tracker.x = np.array([-4.8, -2.46, -.07])
        straight = np.array([.35, 0.])
        np.testing.assert_array_equal(nav.check_command(straight, straight), [.35, .5])
        nav.tracker.x[2] = -.04
        np.testing.assert_array_equal(nav.check_command(straight, straight), straight)

    def test_pivot_cannot_override_a_stop_or_an_unsafe_motion(self):
        nav = self.navigator()
        nav.begin()
        nav.shield_pivot = .5
        with patch.object(nav.shield, "feasible", return_value=[True]):
            np.testing.assert_array_equal(nav.check_command(np.zeros(2), [0., .5]), [0., 0.])
        self.assertEqual(nav.shield_pivot, 0.)
        nav.tracker.x[2] -= .7
        with patch.object(nav.shield, "feasible", return_value=[False]):
            np.testing.assert_array_equal(nav.check_command(np.array([.35, 0.]), [.35, 0.]), [0., 0.])
        self.assertEqual(nav.blocked, 1)
        nav.shield_pivot = .5
        nav.follow(nav.proposal.routes[0])
        self.assertEqual(nav.shield_pivot, 0.)

    def test_narrow_restart_requires_same_turn_and_footprint_clearance(self):
        nav = self.navigator()
        nav.begin()
        nav.route = np.array([[0., 0.], [.5, 0.]])
        nav.tracker.x = np.array([0., 0., -.23])
        nav.shield_pivot = .5
        forward = np.array([.35, .25])
        with patch.object(nav.shield, "feasible", return_value=[True]), patch(
                "go2_gs_image_nav.gsnav.layout_navigation.poses_clear", return_value=False):
            np.testing.assert_array_equal(nav.check_command(forward, [0., .5]), [0., .5])
            nav.shield_pivot = -.5
            np.testing.assert_array_equal(nav.check_command([.35, 0.], [0., -.5]), [.35, 0.])

    def test_replan_from_estimate_only_after_three_distinct_unsafe_frames(self):
        nav = self.navigator()
        nav.begin()
        nav.tracker.x[0] += .1
        with patch.object(nav.shield, "feasible", return_value=[False]):
            for frame in [1, 1, 2]:
                nav.observe_rgbd(SimpleNamespace(frame_id=frame))
                np.testing.assert_array_equal(nav.reference(), [0, 0])
            self.assertEqual(nav.replans, 0)
            nav.observe_rgbd(SimpleNamespace(frame_id=3))
            nav.reference()
            self.assertEqual(nav.replans, 1)
            np.testing.assert_array_equal(nav.route[0], nav.tracker.x[:2])
            for frame in range(4, 9):
                nav.observe_rgbd(SimpleNamespace(frame_id=frame))
                nav.reference()
            self.assertEqual(nav.replans, 2)
            nav.observe_rgbd(SimpleNamespace(frame_id=9))
            with self.assertRaisesRegex(ValueError, "two replans"):
                nav.reference()

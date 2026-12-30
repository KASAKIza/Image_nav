"""Diverse candidate routes from lateral approach/exit alternatives."""
from itertools import combinations
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import distance_transform_edt

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.candidates import (
    _add_alternatives, _checked, _clearance, _different, _ease_tight_turns, _round_corners, _same_passage,
    plan_routes, route_clear, smooth_bends,
)
from go2_gs_image_nav.gsnav.layout import Layout, poses_clear
from go2_gs_image_nav.gsnav.passages import approach_windows, sustained_bends
from go2_gs_image_nav.navigation_map import NavigationMap


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config()
SAFETY = CONFIG["gsnav"]["safety"]
START = (-7.725, -2.725, -.116)
GOAL = (-1.725, -3.425)
OBSTACLES = ((-4.8, -3.25, .5, .8), (-4.8, -3.05, .5, .6),
             (-6.4, -2.85, .5, .6), (-3.2, -3.45, .5, 1.), (-4., -3.05, .5, .8))


class CandidateDiversityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = NavigationMap.load(Path(CONFIG["prepared"]) / "navigation.npz")

    def plan(self, layout):
        grid, _ = layout.apply(self.base, SAFETY)
        clearance = distance_transform_edt(
            np.pad(grid.floor & ~grid.obstacles, 1))[1:-1, 1:-1] * grid.config.resolution_m
        return grid, clearance, plan_routes(grid, layout.start, layout.goal, SAFETY)

    def test_default_corridor_examples_reach_three_safe_distinct_routes(self):
        for obstacle in OBSTACLES:
            with self.subTest(obstacle=obstacle):
                layout = Layout(START, GOAL, (obstacle,))
                grid, clearance, routes = self.plan(layout)
                self.assertEqual(len(routes), 3)
                for route in routes:
                    p = route.points
                    np.testing.assert_array_equal(p[0], layout.start[:2])
                    np.testing.assert_array_equal(p[-1], layout.goal)
                    delta = np.diff(p, axis=0)
                    self.assertAlmostEqual(
                        np.linalg.norm(delta, axis=1).sum(), route.length_m)
                    self.assertGreater(route.clearance_m, grid.config.robot_radius_m)
                    rechecked = _checked(
                        grid, p, layout.start[2], SAFETY, clearance)
                    self.assertIsNotNone(rechecked)
                for a, b in combinations(routes, 2):
                    self.assertTrue(_different(a.points, b.points))
                    self.assertTrue(_different(b.points, a.points))

    def test_three_passages_take_priority_over_two_lanes_on_the_same_side(self):
        floor = np.ones((192, 192), bool)
        room = NavigationMap(floor, ~floor, [0., 0.], self.base.config)
        start, goal = (1.5, 3.5, 0.), (6.5, 3.5)
        boxes = ((4.2, 3.5, .6, .6), (4.2, 5.5, .6, .6))
        grid, _ = Layout(start, goal, boxes).apply(room, SAFETY)
        routes = plan_routes(grid, start, goal, SAFETY)
        self.assertEqual(len(routes), 3)
        for a, b in combinations(routes, 2):
            self.assertFalse(_same_passage(grid, a.points, b.points))
        crossings = sorted(r.points[np.argmin(abs(r.points[:, 0]-4.2)), 1] for r in routes)
        self.assertTrue(crossings[0] < 3.2 < 3.8 < crossings[1] < 5.2 < 5.8 < crossings[2])
        self.assertTrue(all(route_clear(grid, r.points, 0., SAFETY) for r in routes))

    def test_alternative_cost_beats_generation_order_and_can_use_the_next_lane(self):
        floor = np.ones((160, 160), bool)
        grid = NavigationMap(floor, ~floor, [0., 0.], self.base.config)
        clearance = _clearance(grid)
        start, goal = (1., 4., 0.), (7., 4.)
        straight = _checked(grid, np.array([start[:2], goal]), 0., SAFETY, clearance)

        def lanes(grid, seed, clearance):
            offsets = (1.6, .5) if seed is straight else (-.5,)
            for offset in offsets:
                yield np.array([start[:2], [4., 4.+offset], goal])

        routes = [straight]
        with patch("go2_gs_image_nav.gsnav.candidates._lane_changes", lanes):
            _add_alternatives(grid, start, routes, SAFETY, clearance)
        self.assertEqual(len(routes), 3)
        for candidate in routes[1:]:
            self.assertAlmostEqual(max(abs(candidate.points[:, 1]-4.)), .5)
        self.assertTrue(_different(routes[1].points, routes[2].points))

    def test_shorter_than_one_body_length_needs_no_sideways_detour(self):
        floor = np.ones((100, 100), bool)
        grid = NavigationMap(floor, ~floor, [0., 0.], self.base.config)
        start, goal = (2., 2., 0.), (2.35, 2.)
        routes = plan_routes(grid, start, goal, SAFETY)
        self.assertEqual(len(routes), 1)
        self.assertAlmostEqual(routes[0].length_m, .35)

    def test_three_checked_lanes_on_short_and_doorway_photo_routes(self):
        # Rounded image matches, not the robot's physical placement.
        start = (-8.70468, 1.55328, -.69215)
        for origin, goal in (((-2.0601, .36311, .07289), (-.06816, .03179)),
                             (start, (-11.245, -2.24983)), (start, (-7.74959, -3.17551))):
            with self.subTest(destination=goal):
                grid, _, routes = self.plan(Layout(origin, goal))
                self.assertEqual(len(routes), 3)
                self.assertTrue(all(_different(a.points, b.points) for a, b in combinations(routes, 2)))
                for route in routes:
                    np.testing.assert_allclose(route.points[[0, -1]], [origin[:2], goal])
                    self.assertTrue(route_clear(grid, route.points, origin[2], SAFETY))

    def test_a_short_bend_can_still_need_more_room_for_the_rear_corner(self):
        layout = Layout((-7.777, -2.73, -.115), GOAL, ((-6.4, -3.45, .5, 1.),))
        grid, _, routes = self.plan(layout)
        raw = plan_routes(grid, layout.start, GOAL, SAFETY, refine=False)
        self.assertLess(raw[-1].turn_rad, np.pi)
        self.assertEqual(len(routes), 3)
        self.assertGreater(min(r.clearance_m for r in routes), min(r.clearance_m for r in raw))
        self.assertLess(max(r.score for r in routes), max(r.score for r in raw))
        for a, b in combinations(routes, 2):
            self.assertTrue(_different(a.points, b.points))

    def test_west_door_and_wall_side_goal_have_swept_approaches(self):
        layout = Layout((-2.06010, .36311, .07289), (-10.21525, -3.07511))
        grid, clearance, routes = self.plan(layout)
        self.assertEqual(len(routes), 3)
        for route in routes:
            self.assertTrue(route.aligned)
            self.assertIsNotNone(route.final_pivot)
            np.testing.assert_array_equal(route.points[[0, -1]], [layout.start[:2], layout.goal])
            self.assertIsNotNone(_checked(grid, route.points, layout.start[2], SAFETY, clearance))
            gate = route.points[(route.points[:, 1] < -1.) & (route.points[:, 1] > -1.5)]
            self.assertGreater(len(gate), 10)
            self.assertLess(np.ptp(gate[:, 0]), .07)
            # There is no room to finish facing down the hall.
            self.assertFalse(poses_clear(grid, [[*layout.goal, -np.pi/2]], SAFETY))
        for a, b in combinations(routes, 2):
            self.assertTrue(_different(a.points, b.points))

    def test_a_uniform_narrow_tunnel_is_not_filled_with_duplicate_candidates(self):
        floor = np.ones((170, 48), dtype=bool)
        occupied = np.ones_like(floor)
        occupied[:, 17:31] = False
        grid = NavigationMap(floor, occupied, [0., 0.], self.base.config)
        routes = plan_routes(grid, (1., 1.2, 0.), (7., 1.2), SAFETY)
        self.assertEqual(len(routes), 1)
        occupied[72:77, :] = True
        grid = NavigationMap(floor, occupied, [0., 0.], self.base.config)
        with self.assertRaisesRegex(ValueError, "不连通"):
            plan_routes(grid, (1., 1.2, 0.), (7., 1.2), SAFETY)

    def test_wide_interior_between_two_narrow_doors_allows_three_routes(self):
        floor = np.ones((178, 86), dtype=bool)
        occupied = np.ones_like(floor)
        occupied[:, 36:50] = False
        occupied[48:132, 21:65] = False
        grid = NavigationMap(floor, occupied, [0., 0.], self.base.config)
        for y in (2.125, 2.15, 2.175):
            with self.subTest(y=y):
                start, goal = (.925, y, 0.), (7.975, y)
                routes = plan_routes(grid, start, goal, SAFETY)
                self.assertEqual(len(routes), 3)
                self.assertEqual([r.score for r in routes], sorted(r.score for r in routes))
                for route in routes:
                    np.testing.assert_array_equal(route.points[[0, -1]], [start[:2], goal])
                    self.assertTrue(route_clear(grid, route.points, start[2], SAFETY))
                for first, second in combinations(routes, 2):
                    self.assertTrue(_different(first.points, second.points))

    def test_wall_side_goal_without_a_door_requires_room_for_the_final_turn(self):
        floor = np.ones((150, 160), dtype=bool)
        grid = NavigationMap(floor, ~floor, [0., 0.], self.base.config)
        start, goal = (1.5, 4.025, 0.), (7.175, 4.025)
        self.assertTrue(grid.line_clear(start[:2], goal))
        self.assertFalse(route_clear(grid, [start[:2], goal], start[2], SAFETY))
        routes = plan_routes(grid, start, goal, SAFETY)
        self.assertEqual(len(routes), 3)
        for route in routes:
            self.assertIsNotNone(route.final_pivot)
            self.assertTrue(route_clear(grid, route.points, start[2], SAFETY))
            np.testing.assert_allclose(route.points[-1], goal)

    def test_existing_three_route_layouts_do_not_use_the_fallback(self):
        for name in ("clear", "slalom"):
            with self.subTest(layout=name):
                layout = Layout.load(ROOT / "config/layouts" / f"corridor_{name}.json")
                grid, _ = layout.apply(self.base, SAFETY)
                with patch("go2_gs_image_nav.gsnav.candidates._add_alternatives") as add:
                    routes = plan_routes(grid, layout.start, layout.goal, SAFETY)
                self.assertEqual(len(routes), 3)
                add.assert_not_called()

    def test_ablation_retains_the_pre_refinement_counts(self):
        for obstacle, expected in (((-4., -3.05, .5, .8), 0), ((-4.8, -3.25, .5, .8), 2)):
            grid, _ = Layout(START, GOAL, [obstacle]).apply(self.base, SAFETY)
            if not expected:
                with self.assertRaisesRegex(ValueError, "机身"):
                    plan_routes(grid, START, GOAL, SAFETY, refine=False)
            else:
                self.assertEqual(len(plan_routes(grid, START, GOAL, SAFETY, refine=False)), expected)
            self.assertEqual(len(plan_routes(grid, START, GOAL, SAFETY)), 3)

    def test_tight_detours_keep_their_passage_and_gain_tracking_room(self):
        for box in ((-4., -2.85, .5, 1.), (-3.2, -3.05, .5, .8), (-3.2, -2.65, .5, 1.)):
            with self.subTest(box=box):
                grid, _, routes = self.plan(Layout(START, GOAL, (box,)))
                original = plan_routes(grid, START, GOAL, SAFETY, refine=False)
                self.assertEqual(len(routes), 3)
                changed, = [route for route in routes
                            if all(not np.array_equal(route.points, r.points) for r in original)]
                self.assertGreater(changed.clearance_m, original[-1].clearance_m)
                self.assertLess(changed.turn_rad, original[-1].turn_rad)
                self.assertTrue(_same_passage(grid, changed.points, original[-1].points))
                self.assertTrue(all(_different(a.points, b.points) for a, b in combinations(routes, 2)))

    def test_centered_oblique_crossing_improves_clearance_without_losing_routes(self):
        x, y = (np.indices((136, 120))+.5)*self.base.config.resolution_m
        wall = abs(y-(1.55+.625*(x-1.25))) > .95
        box = (abs(x-3.1) < .15) & (abs(y-2.9) < .2)
        grid = NavigationMap(np.ones_like(wall), wall | box, [0., 0.], self.base.config)
        start, goal = (1.25, 1.55, .58), (5.25, 4.05)
        original = plan_routes(grid, start, goal, SAFETY, refine=False)[0]
        routes = plan_routes(grid, start, goal, SAFETY)
        self.assertEqual(len(routes), 3)
        self.assertTrue(routes[0].aligned)
        self.assertGreater(routes[0].clearance_m, original.clearance_m)
        self.assertLess(routes[0].turn_rad, original.turn_rad)
        self.assertLess(routes[0].score, original.score)
        self.assertTrue(all(_different(a.points, b.points) for a, b in combinations(routes, 2)))

    def test_a_long_detour_does_not_hide_a_sharp_bend_in_the_shorter_passage(self):
        floor = np.ones((170, 160), dtype=bool)
        occupied = ~floor
        occupied[72:88, 60:80] = True
        grid = NavigationMap(floor, occupied, [0., 0.], self.base.config)
        start, goal = (1., 4.75, 0.), (7., 4.75)
        clearance = _clearance(grid)

        def route(*knots):
            path = _round_corners(np.array([start[:2], *knots, goal]))
            return _checked(grid, path, start[2], SAFETY, clearance)

        straight = route()
        bend = route((2., 5.5), (3., 4.335), (4.9, 4.335), (5.8, 5.3))
        detour = route((1.7, 1.8), (6., 1.8))
        routes = [straight, bend, detour]
        self.assertGreater(detour.score, bend.score)
        self.assertFalse(_same_passage(grid, bend.points, detour.points))
        _ease_tight_turns(grid, start, routes, SAFETY, clearance)
        improved, = [r for r in routes if r is not straight and r is not detour]
        self.assertTrue(_same_passage(grid, bend.points, improved.points))
        self.assertGreater(improved.clearance_m, bend.clearance_m)
        self.assertLess(improved.turn_rad, bend.turn_rad)
        self.assertLess(improved.score, bend.score)

    def test_alternate_exits_keep_the_centered_crossing_across_two_box_depths(self):
        for box in ((-5.6, -3.25, .5, 1.), (-5.6, -3.05, .5, .6)):
            with self.subTest(box=box):
                grid, _, routes = self.plan(Layout(START, GOAL, (box,)))
                self.assertEqual(len(routes), 3)
                enlarged = dict(SAFETY, margin_m=SAFETY["margin_m"]+grid.config.resolution_m/4)
                for route in routes:
                    self.assertTrue(route.aligned)
                    self.assertTrue(route_clear(grid, route.points, START[2], enlarged))
                for a, b in combinations(routes, 2):
                    self.assertTrue(_different(a.points, b.points))

    def test_center_gap_cannot_override_the_extra_rear_corner_clearance(self):
        grid, _, routes = self.plan(Layout(START, GOAL, ((-4., -3.25, .5, .8),)))
        enlarged = dict(SAFETY, margin_m=SAFETY["margin_m"]+grid.config.resolution_m/4)
        self.assertEqual(len(routes), 3)
        for route in routes:
            self.assertTrue(route_clear(grid, route.points, START[2], enlarged))

    def test_parallel_lanes_are_not_equivalent_when_an_obstacle_separates_them(self):
        floor = np.ones((100, 60), dtype=bool)
        occupied = np.zeros_like(floor)
        occupied[43:53, 27:33] = True
        grid = NavigationMap(floor, occupied, [0., 0.], self.base.config)
        def lane(y):
            return np.array([[.7, 1.5], [2., y], [3., y], [4.3, 1.5]])
        self.assertFalse(_same_passage(grid, lane(.7), lane(2.3)))
        self.assertTrue(_same_passage(grid, lane(.7), lane(.85)))

    def test_sustained_turn_uses_metric_chords_and_rejects_isolated_stair_steps(self):
        x = np.linspace(-3., 3., 121)
        bend = np.column_stack((np.minimum(x, 0.), np.maximum(x, 0.)))
        mask = sustained_bends(bend, .9, .20)
        self.assertTrue(mask[60])
        self.assertFalse(mask[:35].any() or mask[85:].any())
        rotated = np.column_stack((-bend[:, 1], bend[:, 0])) + [1.5, 2.5]
        np.testing.assert_array_equal(mask, sustained_bends(rotated, .9, .20))
        self.assertFalse(sustained_bends(bend, .9, 1.5).any())
        staircase = np.cumsum(np.tile([[.05, 0.], [0., .05]], (65, 1)), axis=0)
        self.assertFalse(sustained_bends(staircase, .9, .20).any())

    def test_single_route_smoothing_rechecks_the_swept_body_and_preserves_endpoints(self):
        floor = np.ones((160, 160), dtype=bool)
        grid = NavigationMap(floor, ~floor, [0., 0.], self.base.config)
        x = np.linspace(-3., 3., 121)
        points = np.column_stack((np.minimum(x, 0.), np.maximum(x, 0.))) + [4., 3.]
        route = smooth_bends(grid, points, 0., SAFETY, .9)
        self.assertIsNotNone(route)
        self.assertLess(route.length_m, 6.)
        np.testing.assert_array_equal(route.points[[0, -1]], points[[0, -1]])
        self.assertTrue(route_clear(grid, route.points, 0., SAFETY))
        blocked = ~floor
        blocked[77:83, 57:63] = True
        grid = NavigationMap(floor, blocked, [0., 0.], self.base.config)
        self.assertIsNone(smooth_bends(grid, points, 0., SAFETY, .9))

    def test_sharp_entry_commits_before_the_bend_and_open_stretches_are_released(self):
        tight = np.zeros(11, dtype=bool)
        tight[6:8] = True
        straight = np.column_stack([np.arange(11), np.zeros(11)])
        curve = straight.copy()
        curve[5:] = [(4, i) for i in range(1, 7)]
        for route, before in ((straight, False), (curve, True)):
            arc, windows = approach_windows(route, tight, .9)
            self.assertEqual(len(windows), 1)
            lo, hi = windows[0]
            self.assertEqual(lo < arc[4], before)
            self.assertLess(arc[7], hi)
            self.assertLess(hi, arc[-1])
            _, recovery = approach_windows(route, tight, .9, recovering=True)
            self.assertEqual(recovery[0][0] < lo, before)
        self.assertEqual(approach_windows(curve, ~np.ones_like(tight), .9)[1], [])


if __name__ == "__main__":
    unittest.main()

"""Candidate quality, route execution, sensor calibration and batch artifacts."""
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
from go2_gs_image_nav.gsnav.layout_navigation import LayoutNavigator, LayoutTracker, Plan
from go2_gs_image_nav.gsnav.sim_sensors import FieldSensors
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
    def navigator(self, case="box"):
        layout, grid = corridor(case)
        scene = SimpleNamespace(config=CONFIG, root=ROOT, mount=np.eye(4), map=grid)
        with patch("go2_gs_image_nav.navigator.VisualDatabase"):
            nav = LayoutNavigator(scene, layout)
        self.assertIs(nav.map, grid)
        self.assertIs(nav.shield.map, grid)
        return nav

    def test_selected_route_survives_begin_and_is_not_replaced_by_photo_goal(self):
        nav = self.navigator()
        nav.selected = 2
        nav.begin()
        self.assertIs(nav.route, nav.proposal.routes[2].points)
        np.testing.assert_array_equal(nav.tracker.x, nav.layout.start)
        np.testing.assert_array_equal(nav.goal.navigation_position_xy, nav.layout.goal)
        self.assertEqual(nav.proposal.metrics(nav.selected)["selected"], 3)
        with self.assertRaises(ValueError):
            self.navigator("wall").begin()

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

    def test_calibrated_horizontal_delta_for_prediction_and_delayed_measurements(self):
        tracker = LayoutTracker(np.eye(4))
        start = pose(0, 0, np.pi/2, z=.24)
        end = pose(0, FieldSensors.FORWARD_GAIN, np.pi/2 + FieldSensors.YAW_BIAS_RAD_PER_M, z=.35)
        tracker.predict(start, "trial")
        tracker.x, tracker.P = np.zeros(3), np.eye(3)
        np.testing.assert_allclose(tracker.predict(end, "trial"), [1, 0, 0], atol=1e-12)
        visual = SimpleNamespace(T_navigation_camera=np.eye(4))
        np.testing.assert_allclose(tracker.measurement(visual, start), [1, 0, 0], atol=1e-12)

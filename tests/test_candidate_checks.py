"""Recompute geometry from logged candidate coordinates, including negative checks."""
from pathlib import Path
import unittest


from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.candidates import plan_routes
from go2_gs_image_nav.gsnav.layout import Layout
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.scripts.check_candidate_set import check_complete, check_geometry, check_record


class CandidateChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.safety = cls.config["gsnav"]["safety"]
        root = Path(__file__).resolve().parents[1]
        cls.layout = Layout.load(root/"config/layouts/corridor_slalom.json")
        base = NavigationMap.load(Path(cls.config["prepared"])/"navigation.npz")
        cls.grid, _ = cls.layout.apply(base, cls.safety)
        routes = plan_routes(cls.grid, cls.layout.start, cls.layout.goal, cls.safety)
        cls.metrics = [dict(id=i, score=r.score, clearance_m=r.clearance_m,
                            length_m=r.length_m, turn_rad=r.turn_rad) for i, r in enumerate(routes, 1)]
        cls.paths = [r.points.tolist() for r in routes]

    def check(self, metrics, paths):
        return check_geometry(self.grid, self.layout.start, self.layout.goal, self.safety, metrics, paths)

    def test_fresh_plan_resampled_including_the_initial_turn(self):
        pads, peak, mean = self.check(self.metrics, self.paths)
        self.assertGreaterEqual(min(pads), self.safety["margin_m"])
        self.assertGreaterEqual(peak, .32)
        self.assertGreaterEqual(mean, .08)

    def test_changed_score_or_duplicate_geometry_cannot_pass(self):
        bad = [dict(self.metrics[0], score=0.), *self.metrics[1:]]
        with self.assertRaisesRegex(ValueError, "score"):
            self.check(bad, self.paths)
        with self.assertRaisesRegex(ValueError, "separation"):
            self.check([self.metrics[0], self.metrics[1], dict(self.metrics[1], id=3)],
                       self.paths[:2]+[self.paths[1]])

    def test_coverage_must_include_each_selection_once(self):
        invocation = dict(layout=self.layout.to_dict(), config=self.config)
        groups = {}
        def select(i):
            row = dict(scene="test2_corridor", seed=9101, strategy="geometric", control_hz=30,
                       planner="multi", start_mode="visual", source="coordinates", ticks=50, changes=0,
                       start_x=-7.725, start_y=-2.725, yaw=-.116, goal_x=-1.725, goal_y=-3.425,
                       boxes=str(self.layout.obstacles), selected=i, max_seconds=90., gpu="test",
                       mujoco="test", torch="test")
            plan = dict(paths=self.paths, candidates=self.metrics, route=self.paths[i-1])
            check_record(invocation, plan, row, groups, self.layout.start)
            self.assertGreater(row["planned_padding_m"], .06)
        select(1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select(1)
        select(3)
        with self.assertRaisesRegex(ValueError, "missing route"):
            check_complete(groups)
        select(2)
        check_complete(groups)

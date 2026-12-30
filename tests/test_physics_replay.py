"""Cross-check split physics steps against the actual 30 Hz Go2 plant."""
import csv
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from go2_gs_image_nav.gsnav.layout import rasterize
from go2_gs_image_nav.gsnav.quadruped import Go2Plant
from go2_gs_image_nav.navigation_map import MapConfig, NavigationMap
from go2_gs_image_nav.scripts.replay_physics import main, physics_count, replay


class PhysicsReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "sample.jsonl"

    def record(self):
        floor = np.ones((80, 80), bool)
        grid = NavigationMap(floor, ~floor, [-2., -2.], MapConfig(resolution_m=.05))
        grid.save(self.root / "navigation.npz")
        start = [0., 0., math.pi - .04]
        robot = Go2Plant(grid, start)
        robot.initialise()
        safety = dict(body_half_size_m=[.38, .2], margin_m=.06)
        config = dict(prepared=str(self.root), gsnav=dict(safety=safety), rates=dict(control_hz=30.))
        items = [dict(event="invocation", config=config, layout=None),
                 dict(event="session", initial_pose=start),
                 dict(event="capture", step=0, true_at_capture=robot.xyyaw.tolist())]
        edits = []
        for tick in range(1, 31):
            if tick == 13:
                layout = dict(start=start, obstacles=[[-1.3, .2, .25, .3]])
                robot = Go2Plant(rasterize(grid, layout["obstacles"])[0], start, previous=robot)
                edits.append(layout)
                items.append(dict(event="layout_change", step=tick-1, layout=layout))
            command = [.25, .4] if tick <= 24 else [0., 0.]
            robot.step(command, 1./30)
            up = robot.data.xmat[robot.base_id, 8]
            items.append(dict(event="tick", step=tick, time_s=tick/30, true=robot.xyyaw.tolist(),
                              command=command, tilt_deg=math.degrees(math.acos(np.clip(up, -1., 1.))),
                              body_twist=robot.twist.tolist(), obstacle_contacts=[],
                              contact_ever=bool(robot.contact), fallen=bool(robot.fallen)))
        items.append(dict(event="result", step=30, layout_changes=edits, status="failed",
                          contact=bool(robot.contact), fallen=bool(robot.fallen)))
        return items

    def save(self, items):
        self.path.write_text("".join(json.dumps(row)+"\n" for row in items), encoding="utf-8")

    def test_retains_fractional_physics_steps(self):
        self.assertEqual([physics_count(t, 30, .005) for t in range(7)], [0, 6, 13, 20, 26, 33, 40])
        self.assertEqual(physics_count(3600, 30, .005), 24000)

    def test_reproduces_sensor_pose_after_real_plant_edit(self):
        self.save(self.record())
        row = replay(self.path)
        self.assertEqual((row["ticks"], row["physics_steps"], row["changes"]), (30, 200, 1))
        self.assertLess(row["max_position_delta_m"], 1e-10)
        self.assertLess(row["max_heading_delta_rad"], 1e-10)
        self.assertLessEqual(row["physics_padding_m"], row["control_padding_m"] + 1e-12)
        self.assertGreater(row["physics_padding_m"], row["planning_margin_m"])
        self.assertFalse(row["contact"] or row["fallen"])
        self.assertEqual(row["logged_status"], "failed")

    def test_rejects_incorrect_state_and_missing_samples(self):
        items = self.record()
        for key, wrong, label in [("true", [0., 0., 1.], "pose mismatch"), ("tilt_deg", 88., "tilt"),
                                  ("contact_ever", True, "contact"), ("step", 2, "unordered")]:
            with self.subTest(key=key):
                self.save(items[:3] + [{**items[3], key: wrong}] + items[4:])
                with self.assertRaisesRegex(ValueError, label):
                    replay(self.path)
        self.save(items[:-1])
        with self.assertRaisesRegex(ValueError, "missing final"):
            replay(self.path)

    def test_cli_writes_once_and_rejects_duplicate_paths(self):
        self.save(self.record())
        out = self.root / "checks" / "motions.csv"
        args = [str(self.path), "--out", str(out)]
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                main([str(self.root), *args])
            self.assertFalse(out.exists())
            main(args)
            content = out.read_bytes()
            with self.assertRaises(SystemExit):
                main(args)
        self.assertEqual(content, out.read_bytes())
        with out.open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual(next(csv.DictReader(f))["physics_steps"], "200")

    def test_moving_collision_bounds_match_all_transformed_corners(self):
        from itertools import product

        from go2_gs_image_nav.gsnav.collision_bounds import CollisionBounds

        floor = np.ones((100, 100), bool)
        grid = NavigationMap(floor, ~floor, [-2., -2.], MapConfig(resolution_m=.05))
        layout = [[-1.3, .5, .2, .3], [.5, 1.1, .5, .5], [1., -.7, .3, .4]]
        plant = Go2Plant(rasterize(grid, layout)[0], [.0, .0, 1.23])
        plant.initialise()
        model, data = plant.model, plant.data
        signs = np.array(list(product((-1., 1.), repeat=3)))
        distance = math.inf
        observer = CollisionBounds()
        for i in range(8):
            plant.step([.25, -.2], 1. / 30)
            observer.observe(plant, i)
            # Independent exhaustive enumeration, no broad-phase pruning.
            for geom in range(model.ngeom):
                if not model.geom_bodyid[geom] or not (model.geom_contype[geom] | model.geom_conaffinity[geom]):
                    continue
                box = model.geom_aabb[geom]
                rotation = data.geom_xmat[geom].reshape(3, 3)
                points = data.geom_xpos[geom] + (box[:3] + signs * box[3:]) @ rotation.T
                for obstacle in plant.obstacles:
                    low = data.geom_xpos[obstacle] - model.geom_size[obstacle]
                    high = data.geom_xpos[obstacle] + model.geom_size[obstacle]
                    gap = np.maximum(np.maximum(low-points.max(axis=0), points.min(axis=0)-high), 0.)
                    distance = min(distance, np.linalg.norm(gap))
            self.assertAlmostEqual(observer.nearest[0], distance, places=12)
        self.assertGreater(distance, .1)
        self.assertTrue(observer.nearest[4].startswith("map_obstacle_"))

    def test_collision_bounds_follow_new_box_and_preserve_30_hz_result(self):
        self.save(self.record())
        before = replay(self.path)
        after = replay(self.path, bounds=True)
        self.assertEqual(before, {k: after[k] for k in before})
        self.assertGreater(after["aabb_min_m"], .1)
        self.assertGreaterEqual(after["aabb_physics_step"], 80)
        self.assertLessEqual(after["aabb_physics_step"], 200)
        self.assertTrue(after["aabb_obstacle"].startswith("map_obstacle_"))

    def test_overlap_of_enclosing_boxes_cannot_be_reported_as_positive_distance(self):
        from go2_gs_image_nav.gsnav.collision_bounds import CollisionBounds

        floor = np.ones((80, 80), bool)
        grid = NavigationMap(floor, ~floor, [-2., -2.], MapConfig(resolution_m=.05))
        plant = Go2Plant(grid, [0., 0., 0.])
        plant.initialise()
        observer = CollisionBounds()
        observer.observe(plant, 0)
        self.assertIsNone(observer.nearest)
        # Force an invalid placement in an isolated model, bypassing the editor.
        next_grid = rasterize(grid, [[0., 0., .5, .5]])[0]
        collided = Go2Plant(next_grid, plant.start, previous=plant)
        observer.integrated(collided, 0)
        self.assertEqual(observer.nearest[0], 0.)

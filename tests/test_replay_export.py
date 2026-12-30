"""Offline replay must carry real samples, metric map bounds and safe text."""
import base64
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.layout import Layout, rasterize
from go2_gs_image_nav.navigation_map import NavigationMap
from go2_gs_image_nav.scripts.export_replay import (
    _obstacles, _snapshots, _title, _trial, encode, join_sweep, main, physics_for, physics_index,
    repeated_sweep, shift_grid,
)
from go2_gs_image_nav.scripts.validate_scenarios import LAYOUT, checks


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.grid = NavigationMap.load(Path(self.config["prepared"])/"navigation.npz")
        self.layout = Layout.load(Path(__file__).resolve().parents[1]/"config/layouts/corridor_box.json")

    def test_shifted_layouts_match_displayed_offsets_and_preserve_second_box(self):
        expected = list(checks(Path("results"), shifts=True))
        self.assertEqual(len({p for p, *_ in expected}), 72)
        seen = {}
        for path, name, route, when, moved in expected:
            original = json.loads((LAYOUT/f"{name}.json").read_text(encoding="utf-8"))
            self.assertIsNone(when)
            self.assertEqual(moved["start"], original["start"])
            self.assertEqual(moved["goal"], original["goal"])
            box, *rest = moved["obstacles"]
            first, *others = original["obstacles"]
            self.assertEqual(rest, others)
            self.assertEqual(box[2:], first[2:])
            dx, dy = (round((box[j]-first[j])*100) for j in (0, 1))
            self.assertEqual(max(abs(dx), abs(dy)), 20)
            self.assertIn(f"X {dx:+d} cm，Y {dy:+d} cm", _title(path))
            seen.setdefault((name, dx, dy), set()).add(route)
        self.assertEqual(len(seen), 24)
        self.assertTrue(all(routes == {1, 2, 3} for routes in seen.values()))

    def test_shift_grid_matches_seed_and_route_and_rejects_stale_or_duplicate_runs(self):
        cases = {}
        for seed in (9207, 9101):
            for i, (path, _, rank, _, layout) in enumerate(checks(Path("runs"), shifts=True)):
                x, y, yaw = layout["start"]
                gx, gy = layout["goal"]
                stats = dict(seed=seed, selected=rank, scene=path.parts[1], candidates=3, changes=0,
                             start_x=x, start_y=y, yaw=yaw, goal_x=gx, goal_y=gy,
                             boxes=json.dumps(layout["obstacles"]), planner="multi", strategy="geometric",
                             source="coordinates", command_cap_mps=.35, max_seconds=90, start_mode="visual",
                             arrival_radius_m=.22, control_hz=30, gpu="test", mujoco="test", torch="test")
                cases.setdefault(path.parts[2], []).append((seed*100+i, dict(stats=stats)))
        items = shift_grid(cases)
        self.assertEqual(len(items), 24)
        self.assertEqual(items[0]["trials"], [910100, 910101, 910102, 920700, 920701, 920702])
        first = cases["classroom_move_1"]
        first.append(first[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            shift_grid(cases)
        first.pop()
        saved = first.pop()
        with self.assertRaisesRegex(ValueError, "all three routes"):
            shift_grid(cases)
        first.append(saved)
        saved[1]["stats"]["boxes"] = "[]"
        with self.assertRaisesRegex(ValueError, "wrong layout"):
            shift_grid(cases)

    def test_snapshot_names_preserve_exact_png_and_do_not_pick_unrelated_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for trace, sheet in (("trace.jsonl", "snapshots.png"), ("add-wall.jsonl", "add-wall.png")):
                self.assertIsNone(_snapshots(root/trace))
                path = root/sheet
                Image.new("RGB", (5, 3), "orange").save(path)
                self.assertEqual(base64.b64decode(_snapshots(root/trace)), path.read_bytes())
            self.assertIsNone(_snapshots(root/"other.jsonl"))

    def test_rendered_safety_band_matches_rasterization_exactly(self):
        step, boxes, spans = _obstacles(self.grid, 12, self.layout.obstacles)
        self.assertEqual(step, 12)
        grid, bounds = rasterize(self.grid, self.layout.obstacles)
        np.testing.assert_allclose(boxes, bounds)
        mask = np.zeros_like(self.grid.free)
        for i, j, n in spans:
            mask[i:i+n, j] = True
        np.testing.assert_array_equal(mask, self.grid.free & ~grid.free)
        self.assertEqual(_obstacles(self.grid, 15, []), [15, [], []])

    def test_names_are_plain_text_even_inside_the_data_element(self):
        label = "</script><b>测试</b>"
        text = encode(dict(group=label))
        self.assertNotIn("<", text)
        self.assertEqual(json.loads(text)["group"], label)

    def test_sweep_matches_geometry_and_sorts_by_selection_without_losing_refusals(self):
        def trial(at, x, route):
            metrics = dict(scene="test", seed=9, start_x=0., start_y=0., yaw=.1, goal_x=6., goal_y=0.,
                           strategy="geometric", planner="multi", start_mode="visual", source="coordinates",
                           origin_x=.01, origin_y=.02, origin_yaw=.09,
                           command_cap_mps=.35, selected=route, boxes=json.dumps([[x, 1., .5, .6]]),
                           candidates=3 if route else 0, changes=0, ticks=8 if route else 0,
                           score=5., length_m=4., clearance_m=.5, turn_rad=.2)
            return at, {"stats": metrics}

        with TemporaryDirectory() as directory:
            path = Path(directory)/"boxes.csv"
            columns = "".join(f",score_{i},length_m_{i},clearance_m_{i},turn_rad_{i}" for i in [1, 2, 3])
            path.write_text(f"case,x,y,width,depth,unrefined_routes,routes,connected,start_mode,origin_x,origin_y,origin_yaw{columns}\n"
                            "open,2,1,.5,.6,1,3,True,visual,.01,.02,.09"+",5,4,.5,.2"*3+
                            "\nclosed,3,1,.5,.6,0,0,False,visual,.01,.02,.09\n", encoding="utf-8")
            runs = {"open": [trial(0, 2, 3), trial(1, 2, 1), trial(2, 2, 2)],
                    "closed": [trial(3, 3, None)]}
            result = join_sweep(path, runs)
            self.assertEqual(result[0]["trials"], [1, 2, 0])
            self.assertEqual(result[0]["before"], 1)
            self.assertFalse(result[1]["connected"])
            self.assertEqual(result[1]["trials"], [3])
            second = {key: [(index+4, {"stats": dict(item["stats"], seed=item["stats"]["seed"]+1)})
                            for index, item in group] for key, group in runs.items()}
            repeated = {key: second[key]+group for key, group in runs.items()}
            combined = repeated_sweep(path, repeated)
            self.assertEqual(combined[0]["trials"], [1, 2, 0, 5, 6, 4])
            self.assertEqual(combined[1]["trials"], [3, 7])
            second["closed"][0][1]["stats"]["start_x"] = 45.
            with self.assertRaisesRegex(ValueError, "same task"):
                repeated_sweep(path, repeated)
            repeated["closed"] = runs["closed"]
            with self.assertRaisesRegex(ValueError, "every sweep"):
                repeated_sweep(path, repeated)
            with self.assertRaisesRegex(ValueError, "every sweep"):
                join_sweep(path, {"open": runs["open"]})
            for change, error in (({"seed": 10}, "same scene"), ({"changes": 1}, "obstacles"),
                                  ({"boxes": "[]"}, "obstacles"), ({"selected": 2}, "duplicated"),
                                  ({"origin_x": 0.}, "visual origin"), ({"score": 9.}, "score differs")):
                index, data = trial(0, 2, 3)
                data["stats"].update(change)
                runs["open"][0] = index, data
                with self.assertRaisesRegex(ValueError, error):
                    join_sweep(path, runs)

    def test_unlocalized_start_is_not_reported_as_a_blocked_route(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"boxes.csv"
            path.write_text("case,x,y,width,depth,status,unrefined_routes,routes,connected,start_mode,"
                            "origin_x,origin_y,origin_yaw\nblind,1,2,.5,.6,unlocalized,,0,,visual,,,\n",
                            encoding="utf-8")
            metrics = dict(scene="test", seed=9, start_x=0., start_y=0., yaw=.1, goal_x=6., goal_y=0.,
                           strategy="geometric", planner="multi", start_mode="visual", source="coordinates",
                           origin_x=None, origin_y=None, origin_yaw=None, command_cap_mps=.35, selected=None,
                           boxes="[[1,2,0.5,0.6]]", candidates=0, changes=0, ticks=0,
                           status="failed", reason="起点视觉定位失败")
            runs = {"blind": [(0, {"stats": metrics})]}
            record, = join_sweep(path, runs)
            self.assertIsNone(record["connected"])
            self.assertIsNone(record["before"])
            for field, value in (("origin_x", 0.), ("ticks", 1), ("reason", "不连通")):
                with self.assertRaises(ValueError):
                    join_sweep(path, {"blind": [(0, {"stats": dict(metrics, **{field: value})})]})

    def test_export_retains_failed_trials_without_inventing_motion(self):
        layout = self.layout.to_dict()
        p = layout["start"]
        target = layout["goal"]
        options = dict(strategy="geometric", planner="multi", start_mode="visual")
        entries = [dict(event="invocation", config=self.config, layout=layout),
                   dict(event="session", initial_pose=p, sensor_seed=9101, task_seed=9101,
                        policy_seed=None, gpu="test", torch="test", mujoco="test", **options),
                   dict(event="goal", source="coordinates", body_goal_xy=target, true_camera_xy=None,
                        rgb_sha256="preview"),
                   dict(event="capture", step=0, true_at_capture=p),
                   dict(event="result", step=0, status="failed", reason="no route", elapsed_s=0.,
                        travelled_m=0., peak_tilt_deg=0., rms_tilt_deg=0., contact=False, fallen=False,
                        planning_ms=1., candidates=[], selected=None, arrival_radius_m=.22,
                        actual_remaining_m=None, estimated_remaining_m=None, replans=0, layout_changes=[],
                        odometry_calibration="none", layout=layout, **options)]
        with TemporaryDirectory() as directory:
            path = Path(directory)/"test.jsonl"
            out = Path(directory)/"viewer.html"
            path.write_text("".join(json.dumps(e, default=str)+"\n" for e in entries), encoding="utf-8")
            item = _trial(path, "测试", {})
            self.assertEqual(len(item["track"]), 1)
            self.assertEqual(item["plans"][0]["paths"], [])
            self.assertEqual(item["stats"]["status"], "failed")
            main(["--out", str(out), "--group", "测试", str(path)])
            html = out.read_text(encoding="utf-8")
            self.assertIn("data:image/png;base64,", html)
            self.assertNotIn("{{TRIAL_DATA}}", html)
            self.assertNotIn("<script src", html)
            self.assertNotIn(str(path), html)
            previous = path.with_name("old.jsonl")
            previous.write_bytes(path.read_bytes())
            pair = out.with_name("compare.html")
            main(["--out", str(pair), "--group", "测试", str(path), "--prior", "测试", str(previous)])
            text = pair.read_text(encoding="utf-8").split('id="data" type="application/json">')[1]
            data = json.loads(text.split("</script>")[0])
            self.assertEqual([r["version"] for r in data["trials"]], ["调整后", "调整前"])
            self.assertEqual([r["stats"]["status"] for r in data["trials"]], ["failed", "failed"])


class PhysicsPanelTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trace.jsonl"
        self.path.write_bytes(b'{"event":"example"}\n')
        self.csv = self.path.with_suffix(".csv")
        self.summary = dict(status="reached", contact=False, fallen=False,
                            control_hz=30., changes=1, ticks=6, min_body_padding_m=.09)
        self.row = dict(sha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
                        logged_status="reached", contact=False, fallen=False,
                        control_hz=30., changes=1, ticks=6, physics_hz=200., physics_steps=40,
                        control_padding_m=.09, physics_padding_m=.083,
                        aabb_min_m=.023, aabb_body="RL_calf", aabb_geom="RL", aabb_physics_step=29)

    def write(self, rows):
        with self.csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.row))
            writer.writeheader()
            writer.writerows(rows)

    def test_links_independent_physics_data_and_rejects_a_changed_recording(self):
        self.write([self.row])
        index = physics_index(self.csv)
        result = physics_for(self.path, self.summary, index)
        self.assertEqual(result, dict(step=29, hz=200., gap=.023, body="RL_calf", geom="RL", padding=.083))
        self.path.write_bytes(b'{"event":"modified"}\n')
        with self.assertRaisesRegex(ValueError, "matching"):
            physics_for(self.path, self.summary, index)

    def test_ambiguous_or_missing_collision_measurements_are_rejected(self):
        for rows in ([], [self.row]*2, [dict(self.row, aabb_body="")], [dict(self.row, sha256="")]):
            self.write(rows)
            with self.assertRaises(ValueError):
                physics_index(self.csv)

    def test_range_status_and_cadence_are_checked_before_export(self):
        for key, value in (("aabb_physics_step", 41), ("physics_steps", 1), ("contact", True),
                           ("logged_status", "failed"), ("physics_padding_m", .3),
                           ("aabb_min_m", "nan"), ("aabb_min_m", -.1), ("control_hz", 60.)):
            self.write([{**self.row, key: value}])
            with self.subTest(key=key), self.assertRaises(ValueError):
                physics_for(self.path, self.summary, physics_index(self.csv))

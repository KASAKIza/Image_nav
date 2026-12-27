"""Geometry and file contracts for custom obstacle layouts. No GPU required."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.layout import Layout, poses_clear
from go2_gs_image_nav.gsnav.route_view import MapView
from go2_gs_image_nav.navigation_map import MapConfig, NavigationMap, merged_rectangles


SAFETY = load_config()['gsnav']['safety']
ROOM = Layout((0, 0, 0), (6, 0), ((3, 0, .5, .6),))


def room():
    floor = np.ones((160, 90), bool)
    return NavigationMap(floor, ~floor, [-1, -2.25],
                         MapConfig(resolution_m=.05, robot_radius_m=.29, margin_m=.04))


class LayoutTests(unittest.TestCase):
    def test_json_roundtrip_handles_windows_bom_and_rejects_typos(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scene.json"
            path.write_text(json.dumps(ROOM.to_dict()), encoding="utf-8-sig")
            self.assertEqual(Layout.load(path), ROOM)
            for obj in ([], {}, {"start": [0, 0, 0]}, dict(ROOM.to_dict(), obstacle=[])):
                path.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):
                    Layout.load(path)

    def test_invalid_numbers_and_dimensions(self):
        for updates in (dict(start=(0, 0)), dict(goal=("1", 1)), dict(start=(False, 0, 0)),
                        dict(goal=(np.nan, 0)), dict(start=(0, 0, np.inf)), dict(goal=(10**500, 0)),
                        dict(obstacles=None), dict(obstacles=[(2, 1, -.1, .2)]),
                        dict(obstacles=[(1, 0, .2, 0)]), dict(obstacles=[(0, 1, 2)])):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                replace(ROOM, **updates)

    def test_grid_snaps_outwards_and_preserves_original(self):
        base = room()
        layout = replace(ROOM, obstacles=((3.001, .001, .09, .1), (3, 0, .1, .1)))
        grid, boxes = layout.apply(base, SAFETY)
        np.testing.assert_allclose(boxes, [[[2.95, -.05], [3.05, .10]], [[2.95, -.05], [3.05, .05]]])
        self.assertEqual(grid.obstacles.sum(), 6)
        self.assertFalse(base.obstacles.any())
        self.assertFalse(grid.is_free((3, .2)))  # safety buffer beyond the actual box
        self.assertTrue(base.line_clear(ROOM.start[:2], ROOM.goal))
        self.assertFalse(grid.line_clear(ROOM.start[:2], ROOM.goal))
        empty, boxes = replace(ROOM, obstacles=()).apply(base, SAFETY)
        self.assertEqual(boxes.shape, (0, 2, 2))
        np.testing.assert_array_equal(base.free, empty.free)

    def test_mujoco_rectangles_cover_exact_union(self):
        layout = replace(ROOM, obstacles=ROOM.obstacles + ((3.2, .2, .2, .4),))
        base = room()
        base.obstacles[60, 8:13] = True
        grid, _ = layout.apply(base, SAFETY)
        cover = np.zeros_like(grid.obstacles, dtype=int)
        for x0, x1, y0, y1 in merged_rectangles(grid.obstacles):
            cover[x0:x1, y0:y1] += 1
        np.testing.assert_array_equal(cover, grid.obstacles)

    def test_bad_points_and_outside_box_are_not_silently_clamped(self):
        for change in (dict(start=(2.35, 0, 0)), dict(goal=(3, 0)), dict(goal=(7, 0)),
                       dict(start=(-.99, 0, 0)), dict(obstacles=[(6.95, 0, .2, .2)])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(ROOM, **change).apply(room(), SAFETY)

    def test_body_axes_unknown_floor_and_map_edge(self):
        grid, _ = ROOM.apply(room(), SAFETY)
        self.assertTrue(grid.is_free((2.35, 0)))
        self.assertFalse(poses_clear(grid, [(2.35, 0, 0)], SAFETY))
        self.assertTrue(poses_clear(grid, [(2.35, 0, np.pi/2)], SAFETY))
        self.assertFalse(poses_clear(grid, [(-.7, 0, 0)], SAFETY))
        grid.floor[tuple(grid.cells((1, .2)))] = False
        self.assertFalse(poses_clear(grid, [(1, 0, np.pi/4)], SAFETY))

    def test_display_coordinates_round_trip_with_upward_y(self):
        grid, boxes = ROOM.apply(room(), SAFETY)
        for view in (MapView(grid, (511, 251)), MapView.preview(grid, (417, 270), ROOM, boxes, [])):
            for point in (ROOM.start[:2], ROOM.goal, (3.125, -.14)):
                np.testing.assert_allclose(view.xy(view.pixel(point)), point, atol=1e-12)
            self.assertLess(view.pixel((0, 1))[1], view.pixel((0, 0))[1])

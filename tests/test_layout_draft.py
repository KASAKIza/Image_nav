"""Placement gestures and serialization, independent of Tk, MuJoCo and CUDA."""
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from go2_gs_image_nav.gsnav.layout import Layout, rasterize
from go2_gs_image_nav.gsnav.layout_draft import Draft, Drag, History
from go2_gs_image_nav.gsnav.route_view import MapView
from go2_gs_image_nav.navigation_map import MapConfig, NavigationMap


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.empty = Draft((1., 1., .5))
        self.draft = replace(self.empty, goal=(5., 1.))
        self.grid = NavigationMap(np.ones((150, 80), bool), np.zeros((150, 80), bool),
                                  [0., 0.], MapConfig(resolution_m=.05))
        self.safety = {"body_half_size_m": [.38, .2], "margin_m": .06}

    def test_dog_click_keeps_yaw_drag_chooses_it_and_handle_turns_in_place(self):
        drag = Drag(self.empty, "start", (2., 1.))
        self.assertEqual(drag.at((2., 1.), False).start, (2., 1., .5))
        dog = drag.at((2., 3.), True)
        self.assertEqual(dog.start, (2., 1., math.pi/2))
        turn = Drag(dog, "turn", (2., 1.7))
        self.assertEqual(turn.at((1., 1.), True).start, (2., 1., math.pi))
        self.assertEqual(turn.at((2., 1.), True), dog)
        with self.assertRaises(ValueError):
            dog.layout()

    def test_dragging_objects_keeps_the_grab_offset(self):
        draft = Drag(self.draft, "look_at", (6., 2.)).at((6., 2.), False)
        for key in ("start", "goal", "look_at"):
            old = getattr(draft, key)
            drag = Drag(draft, "move_" + key, (2.2, .8))
            moved = drag.at((3.2, 1.8), True)
            np.testing.assert_allclose(getattr(moved, key)[:2], np.add(old[:2], 1.))
            self.assertEqual(moved.start[2], draft.start[2])
        self.assertIsNone(draft.remove("look_at").look_at)
        self.assertIsNone(draft.remove("goal").goal)
        self.assertEqual(draft.remove("start"), draft)

    def test_click_box_drag_resize_undo_and_redo_branch(self):
        h = History(self.draft)
        add = Drag(h.current, "box", (3., 1.))
        self.assertEqual(add.at((3., 1.), False).boxes, ((3., 1., .5, .5),))
        h.push(add.at((2., 2.), True))
        self.assertEqual(h.current.boxes, ((2.5, 1.5, 1., 1.),))
        move = Drag(h.current, "move_box", (2., 1.), 0)
        resize = Drag(h.current, "resize", (3., 2.), 0, 2)
        self.assertIs(resize.at((3.015, 2.01), False), h.current)
        h.push(resize.at((3.5, 2.), True))
        self.assertEqual(h.current.boxes[0][2:], (1.5, 1.))
        self.assertEqual(h.move(-1).boxes[0][2:], (1., 1.))
        self.assertEqual(h.move(1).boxes[0][2:], (1.5, 1.))
        h.move(-1)
        h.push(move.at((3., 1.), True))
        h.push(h.current)
        self.assertEqual(len(h.steps), 3)
        self.assertEqual(h.move(1).boxes, ((3.5, 1.5, 1., 1.),))
        self.assertEqual(h.current.remove(0), self.draft)
        self.assertEqual(h.move(-100), self.draft)

    def test_landmark_affects_view_not_destination_or_footprint(self):
        plain = self.draft.layout()
        self.assertNotIn("look_at", plain.to_dict())
        self.assertEqual(plain.preview_pose, (5., 1., 0.))
        aimed = replace(plain, look_at=(5., 2.))
        self.assertEqual(aimed.preview_pose, (5., 1., math.pi/2))
        before, _ = plain.apply(self.grid, self.safety)
        after, _ = aimed.apply(self.grid, self.safety)
        np.testing.assert_array_equal(before.free, after.free)
        with self.assertRaises(ValueError):
            plain.check_update(aimed)
        for bad in ((1.,), (5., 1.), (0., float("nan")), (-1., 2.)):
            with self.subTest(point=bad), self.assertRaises(ValueError):
                replace(plain, look_at=bad).apply(self.grid, self.safety)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.json"
            path.write_text(json.dumps(aimed.to_dict()))
            self.assertEqual(Draft.from_layout(Layout.load(path)).layout(), aimed)

    def test_draft_and_final_obstacles_use_the_same_safety_zone(self):
        draft = replace(self.draft, boxes=((2.98, 1., .47, .53),))
        preview, bounds = rasterize(self.grid, draft.boxes)
        actual, applied = draft.layout().apply(self.grid, self.safety)
        np.testing.assert_array_equal(bounds, applied)
        np.testing.assert_array_equal(preview.free, actual.free)
        self.assertFalse(preview.line_clear(draft.start[:2], draft.goal))
        self.assertTrue(self.grid.line_clear(draft.start[:2], draft.goal))
        self.assertEqual(self.empty.bounds().shape, (0, 2, 2))
        for attr, change in (("start", (3., 1., 0.)), ("goal", (2.98, 1.))):
            with self.assertRaises(ValueError):
                replace(draft, **{attr: change}).layout().validate(preview, self.safety)

    def test_panned_and_zoomed_map_projects_the_same_point(self):
        center = np.array([2., 1.3])
        for factor in (.25, 1., 4.):
            view = MapView(self.grid, (480, 295), viewport=(center, 60.*factor))
            np.testing.assert_allclose(view.pixel(center), (240, 147.5))
            np.testing.assert_allclose(view.xy(view.pixel(self.draft.goal)), self.draft.goal)

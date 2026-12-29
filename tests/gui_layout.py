"""Opt-in GUI regression on the real map, renderer and robot. Requires a display and GPU."""
import math
from pathlib import Path
import time
import tkinter as tk
from unittest import TestCase, main

import numpy as np

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
from go2_gs_image_nav.gsnav.box_edit import corners
from go2_gs_image_nav.gsnav.layout import BOX_HEIGHT, Layout
from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.gsnav.live_view import Application


class PlacementTest(TestCase):
    def setUp(self):
        self.sample = Path(DEFAULT_CONFIG).parent / "layouts/corridor_clear.json"
        self.session = Session(load_config(), 0, seed=9101, layout=Layout.load(self.sample))
        self.root = tk.Tk()
        self.errors = []
        self.root.report_callback_exception = lambda _, exc, tb: self.errors.append(exc)
        self.app = Application(self.root, self.session, load_map=None, initial_map="原走廊",
                               initial_config=DEFAULT_CONFIG)
        self.addCleanup(self.app.close)
        self.root.update()

    def wait_for(self, done):
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            self.root.update()
            if self.errors:
                raise self.errors[0]
            if done():
                return
            time.sleep(.01)
        self.fail(f"GUI timeout: {self.app.status.get()} / {self.app.notice.get()}")

    def idle(self):
        def done():
            editor = self.app.editor
            return self.app.job is None and (not editor or not (
                editor.busy or editor.redraw_world or editor.redraw_preview))
        self.wait_for(done)

    def tool(self, key):
        self.app.tool_buttons[key].invoke()
        self.idle()
        return self.app.editor

    def gesture(self, widget, start, end=None):
        def emit(event, xy):
            widget.event_generate(event, x=round(xy[0]), y=round(xy[1]))
            self.root.update()
        emit("<ButtonPress-1>", start)
        if end is not None:
            emit("<B1-Motion>", end)
        emit("<ButtonRelease-1>", start if end is None else end)
        self.idle()

    def test_placement_and_in_place_replanning(self):
        app, session = self.app, self.session
        state = session.plant.data.qpos.copy()
        editor = self.tool("start")
        pixel = editor.scene.pixel
        self.gesture(app.world, pixel((-7.62, -2.70)), pixel((-6.59, -2.82)))
        np.testing.assert_allclose(editor.draft.start, (-7.62, -2.70, -.116), atol=.025)
        self.tool("goal")
        target = (-1.81, -3.38)
        self.gesture(editor.canvas, editor.view.pixel(target))
        self.assertLess(math.dist(editor.draft.goal, target), .025)
        self.tool("look_at")
        self.gesture(editor.canvas, editor.view.pixel((-.99, -2.71)))
        self.assertIsNotNone(editor.draft.look_at)
        self.tool("box")
        self.gesture(app.world, pixel((-5.05, -3.16)), pixel((-4.55, -2.56)))
        box, = editor.draft.boxes
        np.testing.assert_allclose(box, (-4.80, -2.86, .5, .6), atol=.025)
        handle = corners(box)[2]
        self.gesture(app.world, pixel(handle, BOX_HEIGHT), pixel(np.add(handle, (.18, .15)), BOX_HEIGHT))
        self.assertGreater(editor.draft.boxes[0][2], box[2] + .14)
        editor.undo_button.invoke()
        self.assertEqual(editor.draft.boxes, (box,))
        self.tool("goal")
        self.gesture(editor.canvas, editor.view.pixel(box))
        self.assertTrue(editor.apply_button.instate(["disabled"]))
        editor.cancel()
        self.idle()
        np.testing.assert_array_equal(state, session.plant.data.qpos)
        self.assertEqual(session.layout, Layout.load(self.sample))

        app.start()
        self.wait_for(lambda: session.step_index >= 115)
        app.pause()
        trace, state = list(session.trace), session.plant.data.qpos.copy()
        editor = self.tool("box")
        self.gesture(app.world, pixel((-5.05, -3.15)), pixel((-4.55, -2.55)))
        self.assertTrue(editor.live_button.instate(["!disabled"]))
        editor.live_button.invoke()
        self.idle()
        self.assertIs(app.session, session)
        self.assertEqual(trace, session.trace)
        np.testing.assert_array_equal(state, session.plant.data.qpos)
        self.assertFalse(session.layout_changes[-1]["previous_path_clear"])
        self.assertGreaterEqual(len(session.navigator.proposal.routes), 1)
        app.start()
        self.wait_for(lambda: session.status in ("failed", "reached"))
        self.assertEqual(session.status, "reached")
        self.assertLessEqual(session.goal_distances[1], session.navigator.stopping_radius)
        self.assertFalse(session.plant.fallen or session.plant.contact)
        print(f"Replanned at {session.layout_changes[0]['at_s']:.2f} s, "
              f"arrived {session.goal_distances[1]:.4f} m from the goal without contact or fall.")


if __name__ == "__main__":
    main()

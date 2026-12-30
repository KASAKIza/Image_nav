"""Opt-in GUI regression on the real map, renderer and robot. Requires a display and GPU."""
import gc
import math
from pathlib import Path
import time
import tkinter as tk
from unittest import TestCase, main

import numpy as np

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
from go2_gs_image_nav.goal import load_goal
from go2_gs_image_nav.gsnav.box_edit import corners
from go2_gs_image_nav.gsnav.layout import BOX_HEIGHT, Layout
from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.gsnav.live_view import Application


class EditorCase(TestCase):
    def setUp(self):
        self.sample = Path(DEFAULT_CONFIG).parent / "layouts/corridor_clear.json"
        self.session = Session(load_config(), 0, seed=9101, layout=Layout.load(self.sample))
        self.root = tk.Tk()
        errors = self.errors = []
        self.root.report_callback_exception = lambda _, exc, tb: errors.append(exc)
        self.app = Application(self.root, self.session, load_map=None, initial_map="原走廊",
                               initial_config=DEFAULT_CONFIG)
        self.addCleanup(self.close_window)
        self.root.update()

    def close_window(self):
        # A later executor thread may trigger cyclic GC. Finalize the Tk
        # objects from this interpreter before creating any other window.
        self.app.close()
        del self.app, self.root
        gc.collect()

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

    def choose(self, name, key):
        picker, labels = self.app.pickers[name]
        picker.set(labels[key])
        picker.event_generate("<<ComboboxSelected>>")
        self.idle()
        self.assertEqual(getattr(self.app.session.options, name), key, self.app.notice.get())


class PlacementTest(EditorCase):
    def test_constrained_examples_are_visible_and_selectable(self):
        self.assertTrue(self.app.auto_camera.get())
        self.app.world.event_generate("<ButtonPress-3>", x=220, y=190)
        self.app.world.event_generate("<B3-Motion>", x=226, y=200)
        self.app.world.event_generate("<ButtonRelease-3>", x=226, y=200)
        self.root.update()
        self.assertFalse(self.app.auto_camera.get())
        self.app.auto_camera.set(True)
        editor = self.tool("box")
        self.assertEqual(len(editor.example_buttons), 6)
        for key, button in editor.example_buttons.items():
            self.assertTrue(button.winfo_ismapped(), key)
            self.assertGreaterEqual(button.winfo_width(), button.winfo_reqwidth(), key)
            self.assertLessEqual(button.winfo_rootx()+button.winfo_width(),
                                 self.root.winfo_rootx()+self.root.winfo_width(), key)
        for key in ("corridor_narrow", "corridor_west"):
            editor.example_buttons[key].invoke()
            self.idle()
            self.assertEqual(editor.draft.layout(), Layout.load(self.sample.with_name(key+".json")))
            self.assertTrue(editor.apply_button.instate(["!disabled"]), editor.status.get())
        editor.apply_button.invoke()
        self.idle()
        plan = self.app.session.navigator.proposal
        self.assertEqual(len(plan.routes), 3, plan.reason)
        self.assertTrue(all(route.final_pivot is not None for route in plan.routes))
        self.app.routes[2].invoke()
        self.assertEqual(self.app.session.navigator.selected, 2)

    def test_photo_and_point_share_navigation_choices(self):
        app = self.app
        editor = self.tool("goal")
        editor.load(self.sample.with_name("corridor_slalom.json"))
        path = self.sample.parents[2] / "assets/examples/long_far_end/goal.png"
        editor.match_photo(*load_goal(path))
        self.idle()
        self.assertIsNotNone(editor.photo, editor.status.get())
        matched = editor.photo
        self.assertEqual(editor.draft.goal, matched.xy)
        editor.set_goal(matched.xy)
        self.assertIsNone(editor.photo)
        editor.undo()
        self.assertIs(editor.photo, matched)
        editor.redo()
        self.assertIsNone(editor.photo)
        editor.undo()
        editor.apply_button.invoke()
        self.idle()
        layout = app.session.layout
        self.assertEqual(layout.goal, matched.xy)
        self.assertEqual(len(layout.obstacles), 2)
        self.assertGreater(len(app.session.navigator.proposal.routes), 1)
        app.routes[1].invoke()
        path = app.session.navigator.proposal.routes[1].points
        self.choose("strategy", "temporal")
        self.assertIs(app.session.photo, matched)
        self.assertEqual(app.session.layout, layout)
        self.assertEqual(app.session.navigator.selected, 1)
        self.assertIn("照片匹配终点", app.goal_caption.cget("text"))
        app.start()
        self.wait_for(lambda: app.session.step_index > 6)
        app.pause()
        self.assertEqual(app.session.status, "paused")
        picker, labels = app.pickers["strategy"]
        picker.set(labels["geometric"])
        app.choose_navigation()
        self.assertEqual(picker.get(), labels["temporal"])
        self.assertIs(app.session.photo, matched)
        np.testing.assert_array_equal(app.session.navigator.guide.fixed_route, path)
        self.assertIsNotNone(app.session.navigator.subgoal_rgb)
        app.reset()
        self.idle()
        self.choose("planner", "single")
        self.assertEqual(len(app.session.navigator.proposal.routes), 1)
        self.choose("strategy", "geometric")
        self.assertIs(app.session.photo, matched)
        self.assertEqual(app.session.layout, layout)
        self.assertIsNone(app.session.navigator.policy)
        editor = self.tool("goal")
        editor.set_goal((-1.81, -3.38))
        self.idle()
        editor.apply_button.invoke()
        self.idle()
        self.assertEqual(app.session.goal_source, "coordinates")
        self.assertIn("坐标终点", app.goal_caption.cget("text"))
        self.assertEqual(app.session.layout.obstacles, layout.obstacles)
        self.assertEqual(app.session.options.planner, "single")
        self.choose("planner", "multi")
        self.choose("strategy", "recovery")
        self.assertIsNotNone(app.session.motion.escape)
        self.assertEqual(app.session.layout.goal, (-1.81, -3.38))
        self.assertIsNone(app.session.photo)
        self.assertEqual(app.session.visual_counts["accepted"], 1)
        np.testing.assert_allclose(app.session.navigator.proposal.routes[0].points[0],
                                   app.session.navigator.tracker.x[:2])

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
        self.assertEqual(app.status.get(), "到达目标附近并停车")
        self.assertIn(f"实际 {session.goal_distances[1]:.3f} m", app.metrics.get())
        self.assertLessEqual(session.goal_distances[1], session.navigator.stopping_radius)
        self.assertFalse(session.plant.fallen or session.plant.contact)
        print(f"Replanned at {session.layout_changes[0]['at_s']:.2f} s, "
              f"arrived {session.goal_distances[1]:.4f} m from the goal without contact or fall.")


if __name__ == "__main__":
    main()

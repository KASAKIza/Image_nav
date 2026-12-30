"""Exercise the desktop map picker with all three cached course scans and the original map."""
from unittest import main

from go2_gs_image_nav.configuration import DEFAULT_CONFIG, load_config
from go2_gs_image_nav.gsnav.live_sim import INDOOR_START, Session
from go2_gs_image_nav.tests.gui_layout import EditorCase


class CourseMapTest(EditorCase):
    def test_round_trip_preserves_choices_and_loads_the_right_scene(self):
        def load(path, options):
            start = INDOOR_START if path.resolve() == DEFAULT_CONFIG else None
            return Session(load_config(path), 0, seed=9101, start=start, options=options)

        app = self.app
        app.load_map = load
        options = app.session.options
        for name, scene, filename in (("曹西501", "classroom", "classroom_aisle"),
                                      ("中庭11", "atrium", "atrium_box"),
                                      ("走廊11", "corridor", "long_corridor"),
                                      ("原走廊", "test2_corridor", "corridor_slalom")):
            with self.subTest(name=name):
                app.map_choice.set(name)
                app.map_picker.event_generate("<<ComboboxSelected>>")
                self.idle()
                self.assertEqual(app.current_map, name, app.notice.get())
                self.assertEqual(app.session.scene.root.name, scene)
                self.assertEqual(app.session.options, options)
                self.assertIsNone(app.session.layout)
                editor = self.tool("box")
                editor.example_buttons[filename].invoke()
                self.idle()
                editor.apply_button.invoke()
                self.idle()
                self.assertIsNone(app.editor, app.notice.get())
                self.assertEqual(len(app.session.navigator.proposal.routes), 3)
                self.assertIs(app.scene_view.plant, app.session.plant)
                self.assertIs(app.scene_view.scan, app.session.scene.renderer)
                self.assertGreater(app.scene_view.visible_fraction, .5)
                print(name, filename, "visible", round(app.scene_view.visible_fraction, 3), flush=True)


if __name__ == "__main__":
    main()

import unittest

from go2_gs_image_nav.gsnav.box_edit import corners, edit_box, hit_box, rect_between


class CornersTest(unittest.TestCase):
    def test_cyclic_order_and_opposites(self):
        box = (1, 2, 4, 2)
        result = corners(box)
        self.assertEqual(result, ((-1, 1), (3, 1), (3, 3), (-1, 3)))
        self.assertEqual(len(set(result)), 4)
        for i, (x, y) in enumerate(result):
            ox, oy = result[(i + 2) % 4]
            self.assertEqual(((x + ox) / 2, (y + oy) / 2), (1, 2))


class HitBoxTest(unittest.TestCase):
    def test_topmost_box_wins_on_overlap(self):
        boxes = [(0, 0, 4, 4), (0, 0, 2, 2)]
        self.assertEqual(hit_box(boxes, (0.5, 0), 0.05), (1, None))
        self.assertEqual(hit_box(boxes, (1.5, 1.5), 0.05), (0, None))

    def test_corner_priority_tolerance_and_interior(self):
        box = (0, 0, 4, 4)
        self.assertEqual(hit_box([box], (2, 2), 0.1), (0, 2))
        self.assertEqual(hit_box([box], (1.96, 1.96), 0.1), (0, 2))
        self.assertEqual(hit_box([box], (2.2, 2), 0.1), None)
        self.assertEqual(hit_box([box], (1.8, 1.8), 0.1), (0, None))

    def test_boundary_is_interior_drag(self):
        box = (0, 0, 4, 4)
        tolerance = 0.2
        self.assertEqual(hit_box([box], (2, 0), tolerance), (0, None))
        self.assertEqual(hit_box([box], (2, -2), tolerance), (0, 1))
        self.assertEqual(hit_box([box], (2, 2.01), tolerance), (0, 2))
        self.assertEqual(hit_box([box], (2.3, 0), tolerance), None)
        self.assertEqual(hit_box([box], (2, 2.3), tolerance), None)

    def test_corner_of_topmost_box_precedes_interior_of_lower(self):
        boxes = [(0, 0, 4, 4), (0, 0, 2, 2)]
        self.assertEqual(hit_box(boxes, (1, 1), 0.05), (1, 2))
        self.assertEqual(hit_box(boxes, (-2, -2), 0.05), (0, 0))

    def test_miss(self):
        self.assertIsNone(hit_box([(0, 0, 2, 2)], (5, 5), 0.2))
        self.assertIsNone(hit_box([], (0, 0), 0.2))


class EditBoxTest(unittest.TestCase):
    def test_translation_preserves_mouse_offset(self):
        box = (1, 2, 4, 2)
        anchor = (2, 2.5)
        xy = (5, 4)
        result = edit_box(box, None, anchor, xy)
        self.assertEqual(result, (4, 3.5, 4, 2))
        self.assertEqual(corners(result)[0], (2, 2.5))
        self.assertEqual(
            (anchor[0] - corners(box)[0][0], anchor[1] - corners(box)[0][1]),
            (xy[0] - corners(result)[0][0], xy[1] - corners(result)[0][1]),
        )

    def test_resize_keeps_opposite_fixed(self):
        box = (0, 0, 4, 2)
        result = edit_box(box, 2, (2, 1), (5, 4))
        self.assertEqual(result, (1.5, 1.5, 7, 5))
        self.assertEqual(corners(box)[0], corners(result)[0])
        self.assertEqual(corners(result)[2], (5, 4))

    def test_resize_preserves_initial_mouse_offset(self):
        box = (0, 0, 4, 2)
        result = edit_box(box, 2, (2.1, 1.05), (5, 4))
        for got, expected in zip(result, (1.45, 1.475, 6.9, 4.95)):
            self.assertAlmostEqual(got, expected)
        for got, expected in zip(corners(result)[0], (-2, -1)):
            self.assertAlmostEqual(got, expected)
        for got, expected in zip(corners(result)[2], (4.9, 3.95)):
            self.assertAlmostEqual(got, expected)

    def test_resize_across_opposite_flips_direction(self):
        box = (0, 0, 4, 2)
        result = edit_box(box, 0, (-2, -1), (4, 3))
        self.assertEqual(result, (3, 2, 2, 2))
        self.assertEqual(corners(result)[0], (2, 1))
        self.assertEqual(corners(result)[2], (4, 3))

    def test_resize_across_both_axes_is_normalized(self):
        box = (0, 0, 4, 2)
        result = edit_box(box, 1, (2, -1), (-3, 2))
        self.assertEqual(result, (-2.5, 1.5, 1, 1))
        self.assertEqual(corners(result)[0], (-3, 1))
        self.assertEqual(corners(result)[2], (-2, 2))

    def test_rect_between_is_direction_independent(self):
        self.assertEqual(rect_between((0, 0), (2, 4)), (1, 2, 2, 4))
        self.assertEqual(rect_between((2, 4), (0, 0)), (1, 2, 2, 4))
        self.assertEqual(rect_between((-3, 2), (1, -2)), (-1, 0, 4, 4))
        self.assertEqual(rect_between((1, 1), (1, 1)), (1, 1, 0, 0))


if __name__ == "__main__":
    unittest.main()

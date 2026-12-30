"""Test the estimator using only measurements, without any simulator."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from go2_gs_image_nav.geometry import camera_matrix, pose
from go2_gs_image_nav.gsnav.atlas import GaussianAtlas, HybridDatabase, RenderPose, descriptor, track_view
from go2_gs_image_nav.localization import _map_reader
from go2_gs_image_nav.navigator import PoseTracker


class PoseInputs(unittest.TestCase):
    def setUp(self):
        self.mount = pose(.21, -.02, .11, z=.13)
        self.odom = pose(5., -2., .9, z=0.)
        self.tracker = PoseTracker(self.mount)
        self.tracker.predict(self.odom, 1)

    def image(self, *xyyaw, **quality):
        return SimpleNamespace(T_navigation_camera=pose(*xyyaw) @ self.mount, **quality)

    def test_only_the_observed_rigid_delta_advances_prediction_and_delayed_images(self):
        t = self.tracker
        rng = np.random.default_rng(7)
        for delta in rng.uniform(-1., 1., (30, 3)):
            t.reset()
            self.assertTrue(t.correct(self.image(0., 0., 0.), self.odom, 1))
            latest = self.odom @ pose(*delta, z=0.)
            np.testing.assert_allclose(t.predict(latest, 1), delta, atol=1.e-12)
            delayed = t.measurement(self.image(0., 0., 0.), self.odom)
            np.testing.assert_allclose(delayed, delta, atol=1.e-12)
            np.testing.assert_array_equal(t.last_odometry, latest)

    def test_synchronous_fix_is_identical_for_arbitrary_odometry_origins(self):
        fix = self.image(-2.1, 1.4, -.14)
        first = None
        for xyz in np.random.default_rng(6).uniform(-32., 32., (12, 3)):
            t = PoseTracker(self.mount)
            self.assertTrue(t.correct(fix, pose(*xyz, z=0.), 1))
            if first is None:
                first = t.x.copy()
            np.testing.assert_array_equal(t.x, first)

    def test_changing_the_odometry_origin_cannot_move_the_robot_on_the_map(self):
        def follow(origin):
            t = PoseTracker(self.mount)
            fix = self.image(-.5, 1.2, 3.)
            t.correct(fix, origin, 1)
            cursor = origin
            for step in ((.2, .1, .3), (-.1, .07, -.12), (.3, -.08, .2)):
                cursor = cursor @ pose(*step, z=0.)
                t.predict(cursor, 1)
            before = t.x.copy()
            self.assertTrue(t.correct(fix, origin, 1))
            np.testing.assert_allclose(t.x, before, atol=1.e-12)
            return t.x, t.P, t.matrix()

        ordinary, shifted = follow(np.eye(4)), follow(pose(18., -31., -2.1, z=0.))
        np.testing.assert_array_equal(ordinary[-1], shifted[-1])
        for a, b in zip(ordinary, shifted):
            np.testing.assert_allclose(a, b, atol=1.e-12)

    def test_changed_epoch_needs_a_new_image_and_rejects_stale_matches(self):
        t = self.tracker
        fix = self.image(1., -2., .2)
        t.correct(fix, self.odom, 1)
        self.assertIsNone(t.predict(np.eye(4), 2))
        self.assertFalse(t.correct(fix, self.odom, 1))
        self.assertIsNone(t.x)
        self.assertTrue(t.correct(fix, np.eye(4), 2))
        np.testing.assert_allclose(t.x, [1., -2., .2])

    def test_precise_visual_fix_wins_but_outliers_cannot_force_a_reset(self):
        t = self.tracker
        self.assertFalse(t.correct(self.image(np.nan, 0., 0.), self.odom, 1))
        for sigma in (0., np.inf, np.nan):
            self.assertFalse(t.correct(self.image(0., 0., 0., yaw_sigma_rad=sigma), self.odom, 1))
        self.assertIsNone(t.x)
        t.correct(self.image(0., 0., 0.), self.odom, 1)
        precise = self.image(.08, -.03, .05, position_sigma_m=.01, yaw_sigma_rad=.01)
        self.assertTrue(t.correct(precise, self.odom, 1))
        np.testing.assert_allclose(t.x, [.08, -.03, .05], atol=.005)
        before = t.x.copy()
        for _ in range(5):
            self.assertFalse(t.correct(self.image(-4., 2., -2., inliers=200), self.odom, 1))
        np.testing.assert_array_equal(before, t.x)


class RenderTracking(unittest.TestCase):
    def test_cached_landmarks_are_immutable_and_invalidated_on_rebuild(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "view_00003.npz"
            np.savez(path, world_points=[1.])
            first = _map_reader(root, 1, 2)(3)["world_points"]
            with self.assertRaises(ValueError):
                first[0] = 9.
            np.savez(path, world_points=[2.])
            self.assertIs(_map_reader(root, 1, 2)(3)["world_points"], first)
            self.assertEqual(_map_reader(root, 2, 2)(3)["world_points"][0], 2.)

    def setUp(self):
        self.image = np.random.default_rng(123).integers(0, 256, (120, 160, 3), dtype=np.uint8)
        self.depth = np.full((120, 160), 2., np.float32)
        self.K = camera_matrix(160, 120)
        view = SimpleNamespace(rgb=self.image, depth_m=self.depth, alpha=np.ones_like(self.depth))
        self.map = SimpleNamespace(render=lambda *args: view)

    def test_uniform_target_is_rejected_before_search(self):
        db = HybridDatabase(Mock(), Mock(), refine_goal=True)
        with self.assertRaisesRegex(ValueError, "目标照片"):
            db.localize_goal(np.full_like(self.image, [140, 80, 10]), self.K)
        db.sparse.localize.assert_not_called()
        db.atlas.localize.assert_not_called()

    def test_pooled_matches_do_not_bypass_failed_render_verification(self):
        sparse, atlas = Mock(), Mock()
        proposal = sparse.localize.return_value = SimpleNamespace(reference_view=-1)
        atlas.localize.side_effect = ValueError("different view")
        db = HybridDatabase(sparse, atlas, refine_goal=True)
        with self.assertRaisesRegex(ValueError, "different view"):
            db.localize_goal(self.image, self.K)
        atlas.localize.assert_called_once_with(self.image, self.K, depth_m=None, valid=None,
                                                goal=True, seed=proposal)

    @patch("go2_gs_image_nav.gsnav.atlas.track_view")
    def test_uncertain_goal_needs_geometric_support(self, track):
        sparse, atlas = Mock(), Mock()
        sparse.localize.side_effect = ValueError("no keypoints")
        pose = atlas.localize.return_value = RenderPose(np.eye(4), 0, 0, None, -1, 0., .02)
        db = HybridDatabase(sparse, atlas, refine_goal=True, maximum_photometric_mae=.04)
        track.return_value = None
        with self.assertRaisesRegex(ValueError, "渲染匹配不可靠"):
            db.localize_goal(self.image, self.K)
        track.return_value = SimpleNamespace(inliers=38)
        self.assertIs(db.localize_goal(self.image, self.K), track.return_value)
        track.return_value = None
        pose.photometric_mae = .003
        self.assertIs(db.localize_goal(self.image, self.K), pose)

    def test_low_contrast_goal_keeps_wall_colour_when_normalized_views_match(self):
        # A weak brightness ramp occurs in two locations with different colours.
        ramp = np.broadcast_to(np.arange(96)//24, (72, 96))
        target = (ramp[..., None] + [90, 105, 120]).astype(np.uint8)
        other = target[..., ::-1].copy()
        atlas = GaussianAtlas.__new__(GaussianAtlas)
        options = dict(refinement_candidates=1, refinement_evaluations=12, maximum_photometric_mae=.04)
        atlas.config = dict(camera=dict(width=96, height=72, body_height_m=.3),
                            gsnav=dict(localization=options))
        atlas.mount = np.eye(4)
        atlas.poses = np.array([[0., 0., 0.], [3., 0., 0.]])
        atlas.features = np.stack([descriptor(other), descriptor(target)])
        np.testing.assert_allclose(*atlas.features, atol=1e-5)
        atlas.features[1] += 1.e-4  # Small retrieval noise puts the wrong colour first.
        atlas.thumbs = np.stack([image[::3, ::3] for image in (other, target)])
        atlas.renderer = SimpleNamespace(render=lambda T, *_: SimpleNamespace(
            rgb=target if T[0, 3] > 1.5 else other))
        K = camera_matrix(96, 72)
        self.assertEqual(atlas.localize(target, K).T_navigation_camera[0, 3], 0.)
        estimate = atlas.localize(target, K, goal=True)
        self.assertAlmostEqual(estimate.T_navigation_camera[0, 3], 3.)
        self.assertLess(estimate.photometric_mae, .001)

    def test_shifted_texture_localizes_from_calibrated_pixels_and_map_depth(self):
        shifted = np.roll(self.image, -4, axis=1)
        estimate = track_view(self.map, shifted, self.K, np.eye(4), self.depth, self.depth > 0)
        self.assertGreater(estimate.inliers, 50)
        np.testing.assert_allclose(estimate.T_navigation_camera[:3, 3], [8./self.K[0, 0], 0., 0.],
                                   atol=.012)

    def test_textureless_tracking_needs_a_local_depth_match(self):
        sparse, atlas = Mock(), Mock(renderer=self.map)
        sparse.localize.side_effect = ValueError("no features")
        db = HybridDatabase(sparse, atlas, track_view=True, rgbd_alignment=True)
        self.image[:] = 0
        prior = np.eye(4)
        frame = SimpleNamespace(rgb=self.image, K=self.K, depth_m=self.depth, valid=self.depth > 0)
        fix = atlas.localize.return_value = RenderPose(prior, 0, 0, None, -1, 1., .02, depth_relative_mae=.025)
        estimate = db.localize_frame(frame, prior=prior)
        self.assertIs(estimate.T_navigation_camera, prior)
        self.assertAlmostEqual(estimate.position_sigma_m, .05)
        atlas.localize.assert_called_once_with(self.image, self.K, prior=prior,
                                               depth_m=self.depth, valid=frame.valid)
        fix.depth_relative_mae = .001
        self.assertGreater(db.localize_frame(frame, prior=prior).position_sigma_m, .001)
        for error in (.35, float("nan")):
            fix.depth_relative_mae = error
            with self.assertRaises(ValueError):
                db.localize_frame(frame, prior=prior)
        atlas.reset_mock()
        with self.assertRaises(ValueError):
            db.localize(self.image, self.K, prior=prior)
        atlas.localize.assert_not_called()

    def test_no_correspondence_when_foreground_occludes_the_map(self):
        self.assertIsNone(track_view(self.map, self.image, self.K, np.eye(4),
                                     self.depth/4, self.depth > 0))
        self.image[:] = 0
        self.assertIsNone(track_view(self.map, self.image, self.K, np.eye(4)))

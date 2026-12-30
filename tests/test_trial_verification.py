"""Reject partial traces, stale success summaries, and unpaired photo tests."""
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from go2_gs_image_nav.scripts.compare_stability import compare_windows, paired_windows, route_distance, samples
from go2_gs_image_nav.scripts.review_recordings import review
from go2_gs_image_nav.scripts.verify_navigation import check_pairs, read_trial


class TrialVerificationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.jsonl"
        config = dict(prepared="/maps/hall", rates=dict(control_hz=10),
                      local_policy=dict(stopping_radius_m=.22))
        options = dict(strategy="temporal", planner="single", start_mode="visual")
        self.events = [
            dict(event="invocation", config=config, max_seconds=90),
            dict(event="session", initial_pose=[0., 0., 0.], sensor_seed=901, task_seed=901,
                 policy_seed=1002, gpu="test", torch="test", mujoco="test", **options),
            dict(event="goal", source="synthetic_photo", body_goal_xy=[.10, 0.],
                 true_camera_xy=[.15, 0.], rgb_sha256="frame"),
            dict(event="capture", step=0, true_at_capture=[0., 0., 0.], estimated_at_capture=[0., 0., .1]),
            dict(event="plan", candidates=[dict(id=1, length_m=.1)], selected=1, planning_ms=1.,
                 route=[[0., 0.], [.10, 0.]]),
            dict(event="tick", step=1, time_s=.1, true=[.02, 0., 0.], estimated=[.03, 0., 0.],
                 estimated_remaining_m=.07,
                 command=[0., 0.], body_twist=[0., 0., 0.],
                 actual_remaining_m=.13, tilt_deg=2., stalled=False, contact_ever=False,
                 fallen=False, obstacle_contacts=[], status="reached"),
            dict(event="result", step=1, status="reached", reason=None, elapsed_s=.1,
                 travelled_m=.02, peak_tilt_deg=2., rms_tilt_deg=2., contact=False, fallen=False,
                 arrival_radius_m=.22, actual_remaining_m=.13, estimated_remaining_m=.07,
                 replans=0, layout_changes=[], odometry_calibration="none",
                 layout=dict(obstacles=[]), **options)
        ]

    def read(self):
        self.path.write_text("".join(json.dumps(r)+"\n" for r in self.events), encoding="utf-8")
        return read_trial(self.path)

    def test_stability_uses_the_common_time_and_distance_separately(self):
        first = [(.1, 1.), (.2, 2.), (.25, 3.), (.4, 4.)]
        second = [(.05, 6.), (.25, 8.)]
        row = compare_windows(first, second)
        self.assertEqual(row["shared_ticks"], 2)
        self.assertEqual(row["temporal_distance_ticks"], 3)
        self.assertAlmostEqual(row["temporal_full_rms_deg"]**2, 7.5)
        self.assertAlmostEqual(row["temporal_time_rms_deg"]**2, 2.5)
        self.assertAlmostEqual(row["temporal_distance_rms_deg"]**2, 14/3)
        self.assertAlmostEqual(row["recovery_distance_rms_deg"]**2, 50.)
        with self.assertRaisesRegex(ValueError, "no shared"):
            compare_windows(first, [(.01, 1.)])

    def test_route_distance_projects_onto_segments_and_clamps_endpoints(self):
        line = [[0., 0.], [0., 0.], [2., 0.], [2., 2.]]
        self.assertAlmostEqual(route_distance([.9, .1], line), .1)
        self.assertAlmostEqual(route_distance([3., 3.], line)**2, 2.)
        self.assertAlmostEqual(route_distance([2., 1.], line), 0.)
        self.assertAlmostEqual(route_distance([-3., 4.], [[0., 0.]]), 5.)
        with self.assertRaisesRegex(ValueError, "missing"):
            route_distance([0., 0.], [])

    def test_tracking_changes_reference_on_the_logged_replan_step(self):
        self.read()
        row = samples(self.path)[0]
        self.assertAlmostEqual(row[2], 0.)
        self.assertAlmostEqual(row[3], .01)
        event = dict(event="plan", step=1, route=[[0., .4], [.1, .4]])
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event)+"\n")
        row = samples(self.path)[0]
        self.assertAlmostEqual(row[2], .4)
        self.assertAlmostEqual(row[3], .01)

    def test_tracking_and_estimation_windows_use_the_same_samples_as_tilt(self):
        first = [(.1, 1., .01, .11), (.2, 2., .02, .12), (.25, 3., .06, .16)]
        second = [(.12, 6., .1, .2), (.3, 8., .3, .4)]
        row = compare_windows(first, second)
        self.assertAlmostEqual(row["temporal_full_mean_route_m"], .03)
        self.assertAlmostEqual(row["temporal_time_mean_position_m"], .115)
        self.assertAlmostEqual(row["recovery_distance_mean_route_m"], .1)
        self.assertAlmostEqual(row["recovery_full_mean_position_m"], .3)

    def test_tilt_analysis_requires_a_complete_speed_matched_pair(self):
        self.events[0]["config"]["robot"] = {"maximum_speed": .35}
        self.read()
        old = self.path.parent
        with self.assertRaisesRegex(ValueError, "unpaired"):
            paired_windows(old, old / "empty")
        with TemporaryDirectory() as other:
            self.path = Path(other) / "new.jsonl"
            for e in (self.events[1], self.events[-1]):
                e["strategy"] = "recovery"
            self.read()
            rows = paired_windows(old, self.path.parent)
            self.assertAlmostEqual(rows[0]["shared_m"], .02)
            self.assertAlmostEqual(rows[0]["recovery_full_rms_deg"], 2.)
            self.events[0]["config"]["robot"]["maximum_speed"] = .5
            self.read()
            with self.assertRaisesRegex(ValueError, "0.35"):
                paired_windows(old, self.path.parent)

    def test_portable_index_recomputes_rounded_results_and_rejects_stale_entries(self):
        row = self.read()
        index = self.path.with_suffix(".csv")
        row.update(experiment="sample", trace=self.path.name,
                   sha256=hashlib.sha256(self.path.read_bytes()).hexdigest())
        row["progress_fraction"] = round(row["progress_fraction"], 8)

        def write(*entries):
            with index.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
                writer.writerows(entries)

        write(row)
        self.assertEqual(review(index, complete=True)["sample"]["ticks"], 1)
        (self.path.parent / "extra.jsonl").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unlisted"):
            review(index, complete=True)
        for fields, reason in [(dict(status="failed"), "status"), (dict(sha256="0"*64), "changed"),
                               (dict(trace="../outside.jsonl"), "within the index")]:
            write(dict(row, **fields))
            with self.assertRaisesRegex(ValueError, reason):
                review(index)
        write(row, row)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            review(index)

    def test_truth_and_estimate_have_separate_reference_points(self):
        row = self.read()
        self.assertAlmostEqual(row["actual_remaining_m"], .13)
        self.assertAlmostEqual(row["estimated_remaining_m"], .07)
        self.assertAlmostEqual(row["travelled_m"], .02)
        self.assertEqual(row["rms_tilt_deg"], 2.)
        self.assertAlmostEqual(row["progress_fraction"], 1.-.13/.15)

    def test_cannot_certify_spawn_poses_or_calibrated_odometry(self):
        self.events[3]["estimated_at_capture"] = [.1, 0., .1]
        with self.assertRaisesRegex(ValueError, "visual estimate"):
            self.read()
        self.events[3]["estimated_at_capture"] = [0., 0., .1]
        self.events[-1]["odometry_calibration"] = "sensor"
        with self.assertRaisesRegex(ValueError, "unmodified odometry"):
            self.read()

    def test_speed_pairs_require_both_limits_and_the_same_planned_task(self):
        row = dict(self.read(), strategy="recovery", command_cap_mps=1.)
        slow = dict(row, command_cap_mps=.5)
        check_pairs([row, slow], speed=True)
        for bad in (dict(slow, seed=902), dict(slow, length_m=.8), row):
            with self.assertRaisesRegex(ValueError, "unpaired"):
                check_pairs([row, bad], speed=True)

    def test_matched_pairs_reject_a_speed_advantage_on_either_side(self):
        before = dict(self.read(), strategy="temporal", command_cap_mps=.35)
        after = dict(before, strategy="recovery")
        check_pairs([before, after], matched=True)
        for trials in ([dict(before, command_cap_mps=.5), after], [before, dict(after, command_cap_mps=1.)]):
            with self.assertRaisesRegex(ValueError, "0.35 m/s"):
                check_pairs(trials, matched=True)

    def test_photo_pairs_match_both_image_content_and_resolved_destination(self):
        before = dict(self.read(), strategy="temporal", source="photo")
        after = dict(before, strategy="recovery")
        check_pairs([before, after], photos=True)
        for bad in (dict(after, goal_sha256="other"), dict(after, goal_x=.125),
                    dict(after, source="synthetic_photo"), dict(after, start_mode="known")):
            with self.assertRaises(ValueError):
                check_pairs([before, bad], photos=True)

    def test_speed_limit_is_checked_against_executed_commands(self):
        self.events[0]["config"]["gsnav"] = {"adaptive_speed": True, "speed_cap": .5}
        self.events[-2]["command"][0] = .8
        with self.assertRaisesRegex(ValueError, "speed command"):
            self.read()

    def test_wrapping_yaw_at_pi_does_not_count_as_a_full_turn(self):
        self.events[3]["true_at_capture"][2] = 3.141592653589793 - .01
        self.events[-2]["true"][2] = -3.141592653589793 + .01
        self.assertAlmostEqual(self.read()["yaw_rad_per_m"], 1.)

    def test_each_tick_must_agree_with_its_pose_and_physical_clock(self):
        tick = self.events[-2]
        for key, bad in (("time_s", .2), ("actual_remaining_m", .07), ("estimated_remaining_m", .13),
                         ("body_twist", [float("nan"), 0., 0.])):
            with self.subTest(field=key):
                previous = tick[key]
                tick[key] = bad
                with self.assertRaisesRegex(ValueError, "tick 1"):
                    self.read()
                tick[key] = previous

    def test_missing_result_and_tick_are_errors(self):
        result = self.events.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.read()
        self.events[-1] = result
        with self.assertRaisesRegex(ValueError, "event count"):
            self.read()

    def test_disagreements_are_rejected_even_with_a_success_status(self):
        for key, value in (("travelled_m", 0.), ("actual_remaining_m", .07),
                           ("contact", True), ("rms_tilt_deg", 0.), ("arrival_radius_m", 1.)):
            with self.subTest(key=key):
                old = self.events[-1][key]
                self.events[-1][key] = value
                with self.assertRaises(ValueError):
                    self.read()
                self.events[-1][key] = old

    def test_unpaired_comparisons_do_not_pass(self):
        a = self.read()
        b = dict(a, strategy="recovery")
        check_pairs([a, b])
        for field in ("seed", "goal_sha256", "yaw", "policy_seed", "gpu", "max_seconds"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unpaired"):
                check_pairs([a, dict(b, **{field: "mismatch"})])

    def test_initial_contact_is_measured_even_if_no_command_was_sent(self):
        self.events[3].update(contact_ever=True, fallen=False)
        del self.events[4:6]
        self.events[-1].update(step=0, elapsed_s=0., travelled_m=0., peak_tilt_deg=0., rms_tilt_deg=0.,
                               status="failed", reason="unsafe placement", candidates=[], selected=None,
                               planning_ms=0., actual_remaining_m=None, estimated_remaining_m=None, contact=True)
        row = self.read()
        self.assertEqual(row["ticks"], 0)
        self.assertTrue(row["contact"])
        self.events[-1]["contact"] = False
        with self.assertRaisesRegex(ValueError, "contact or fall mismatch"):
            self.read()

    def test_failed_navigation_stays_in_the_data(self):
        for event in self.events[-2:]:
            event.update(status="failed", reason="obstacle_contact")
        self.events[-2]["contact_ever"] = self.events[-1]["contact"] = True
        self.assertEqual(self.read()["reason"], "obstacle_contact")
        self.events[-2]["status"] = self.events[-1]["status"] = "reached"
        self.events[-1]["reason"] = None
        with self.assertRaisesRegex(ValueError, "invalid arrival"):
            self.read()

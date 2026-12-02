"""Runnable without pytest: PYTHONPATH=src python tests/test_instability_context.py."""

from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from stingray_pp.instability_context import (
    detect_collapses, earlier_clock_visits, enrich_geometry_context, gait_phases, load_history,
    match_full_orientation, match_scalar_controls, uniform_history,
)
from stingray_pp.io_txt import KINEMATICS_COLUMNS


class InstabilityContextTests(unittest.TestCase):
    def test_reject_nonmonotonic_restart(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "KINEMATICS.TXT"
            values = np.zeros((4, 16))
            values[:, 0] = [0, .1, .05, .2]
            np.savetxt(path, values)
            with self.assertRaisesRegex(ValueError, "stitch restart"):
                load_history(path)

    def test_duplicates_retained_last_and_integral(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "KINEMATICS.TXT"
            values = np.zeros((4, 16))
            values[:, 0] = [0, .1, .1, .2]
            values[:, 11] = 1
            values[1, 11] = 100
            np.savetxt(path, values)
            frame, audit = load_history(path)
            self.assertEqual(audit["duplicate_times_removed"], 1)
            self.assertAlmostEqual(frame.yaw_integral_proxy_deg.iloc[-1], np.degrees(.2))

    def test_uniform_sampling_does_not_weight_dense_records_more(self):
        values = np.zeros((5, 16))
        values[:, 0] = [0, .1, .2, .201, .301]
        frame = pd.DataFrame(values, columns=KINEMATICS_COLUMNS)
        frame["record_dt"] = frame.time.diff()
        frame["yaw_integral_proxy_deg"] = 0.0
        result = uniform_history(frame, "inline", sample_step=.001)
        # Only the actual 0.001-s interval gets its short spacing, not the next .1 s.
        row = result.iloc[np.argmin(abs(result.time - .25))]
        self.assertAlmostEqual(row.record_dt, .1)

    def test_collapses_and_short_landing_step(self):
        time = np.arange(0, 2, .001)
        spacing = np.full_like(time, .001)
        spacing[(time >= 1.4) & (time <= 1.45)] = .0001
        spacing[time == 1.6] = .000001
        frame = pd.DataFrame({"time": time, "case_id": "freq_v2", "record_dt_median": spacing})
        events, baseline = detect_collapses(frame)
        self.assertAlmostEqual(baseline, .001)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events.start_time.iloc[0], 1.4)
        self.assertAlmostEqual(events.dt_ratio.iloc[0], .1)

    def test_joint_phase_needs_five_base_cycles(self):
        frequency = 2.385
        phases = gait_phases(np.array([0, 1/frequency, 5/frequency]), "freq_v2", frequency)
        self.assertAlmostEqual(phases["modified_fin_phase"][1], .2)
        self.assertAlmostEqual(phases["relative_phase"][1], .2)
        self.assertAlmostEqual(phases["modified_fin_phase"][2], 0)
        self.assertAlmostEqual(gait_phases(np.array([0]), "phase", frequency)["relative_phase"][0], .75)

    def test_control_match_can_recur_later(self):
        time = np.linspace(.8, 2.0, 121)
        frequency = pd.DataFrame({"time": time, "record_dt_ratio": 1.0})
        control = frequency.copy()
        for column in ("yaw_integral_proxy_deg", "yaw_rate_maneuver", "Cx", "Cz", "forward_speed", "spanwise_speed"):
            frequency[column] = time
            control[column] = time - .3
        matches = match_scalar_controls({"freq_v2": frequency, "amp": control})
        self.assertTrue(np.allclose(matches.matched_time, 1.7))
        self.assertTrue(matches.within_control_range.all())

    def test_prior_visits_do_not_imply_joint_repeats(self):
        time = np.arange(.005, 1.5, .001)
        history = pd.DataFrame({"time": time})
        history["record_dt_ratio"] = 1
        history["yaw_rate_maneuver"] = 0
        history["spanwise_speed"] = 0
        for key, values in gait_phases(time, "freq_v2", 2.385).items():
            history[key] = values
        visits = earlier_clock_visits(history, 1.4, 2.385)
        self.assertEqual(len(visits), 6)
        self.assertTrue((visits.prior_time < 1.4).all())
        self.assertTrue(np.allclose(visits.record_dt_ratio, 1))

    def test_missing_pose_stays_missing(self):
        with TemporaryDirectory() as directory:
            history = pd.DataFrame({"time": [0, 1]})
            result, audit = enrich_geometry_context(history, Path(directory))
            self.assertEqual(audit["rigid_pose"], "unavailable")
            self.assertNotIn("heading_from_matrix_deg", result)

    def test_rotation_distance_checks_all_axes(self):
        times = [1.0, 1.4, 1.8]
        target = pd.DataFrame({"time": times, "record_dt_ratio": 1.0})
        control = target.copy()
        angle = np.deg2rad(20)
        rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)],
                             [0, np.sin(angle), np.cos(angle)]])
        for i in range(3):
            for j in range(3):
                target[f"rotation_{i}{j}"] = np.eye(3)[i, j]
                control[f"rotation_{i}{j}"] = rotation[i, j]
        matches = match_full_orientation({"freq_v2": target, "amp": control})
        self.assertAlmostEqual(matches.orientation_mismatch_deg.iloc[0], 20)

    def test_exact_pose_grid_and_out_of_range_guard(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "RESTART_RIGID").mkdir()
            for frame_id, angle in ((0, 0), (100, np.pi/2)):
                c, s = np.cos(angle), np.sin(angle)
                matrix = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
                values = np.zeros(24, dtype="<f8")
                values[15:] = matrix.reshape(-1, order="F")
                marker = struct.pack("<i", 192)
                (root / "RESTART_RIGID" / f"RIGID{frame_id:08d}_POSITION.DAT").write_bytes(
                    marker + values.tobytes() + marker
                )
            coordinates = np.tile(np.linspace(-2, 2, 5), 3)
            np.savetxt(root / "GRID.IN", coordinates)
            history = pd.DataFrame({"time": [0, .5, 1, 1.5], "Cx": 0, "Cy": 0, "Cz": 0})
            result, audit = enrich_geometry_context(history, root, grid_size=(4, 4, 4))
            self.assertAlmostEqual(result.heading_from_matrix_deg.iloc[1], -45)
            self.assertAlmostEqual(result.orientation_change_deg.iloc[1], 45)
            self.assertAlmostEqual(result.com_to_nearest_spanwise_plane.iloc[1], 2)
            self.assertTrue(np.isnan(result.heading_from_matrix_deg.iloc[-1]))
            for axis in "xyz":
                self.assertTrue(np.isnan(result[f"probe_grid_d{axis}"].iloc[-1]))
                self.assertTrue(np.isnan(result[f"probe_grid_fraction_{axis}"].iloc[-1]))
            self.assertIn("slerp", audit["rigid_pose"])


if __name__ == "__main__":
    unittest.main()

"""Focused tests for frame-safe orientation/time-rate checks."""

import unittest

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from stingray_pp.motion_consistency import ROTATION_COLUMNS, rate_summary, rotation_interval_rates


def make_history(gain=3.0):
    time = np.arange(0, 1.401, .001)
    omega = np.array([.1, -.2, .07])
    q = Rotation.from_rotvec(gain * time[:, None] * omega).as_matrix()
    history = pd.DataFrame(q.transpose(0, 2, 1).reshape(-1, 9), columns=ROTATION_COLUMNS)
    history["time"] = time
    for i, axis in enumerate("xyz"):
        history[f"OMG{axis}"] = omega[i]
        history[f"U{axis}"] = (.4, -.1, .2)[i]
        history[f"pose_center_{axis}"] = time * (.4, -.1, .2)[i]
    return history


class MotionConsistencyTests(unittest.TestCase):
    def test_unit_rotation_and_translation(self):
        result = rate_summary(rotation_interval_rates(make_history(1)))
        self.assertAlmostEqual(result["omega_lab_assumed_scale"], 1, places=10)
        self.assertAlmostEqual(result["translation_scale"], 1, places=10)

    def test_detects_factor_three_without_euler_angles(self):
        result = rate_summary(rotation_interval_rates(make_history(3)))
        self.assertAlmostEqual(result["omega_body_assumed_scale"], 3, places=10)
        self.assertLess(result["omega_body_assumed_relative_residual"], 1e-10)
        self.assertAlmostEqual(result["translation_scale"], 1, places=10)

    def test_missing_pose_gaps_not_bridged(self):
        history = make_history()
        history.loc[history.time.between(.5, .7), ROTATION_COLUMNS] = np.nan
        rates = rotation_interval_rates(history)
        self.assertFalse(rates.time_mid.between(.5, .7).any())

    def test_invalid_interval(self):
        with self.assertRaises(ValueError):
            rotation_interval_rates(make_history(), interval=0)

    def test_body_and_lab_frame_hypotheses_are_distinguished(self):
        history = make_history()
        time = history.time.to_numpy()
        a, b = 1.0, .8
        q = (Rotation.from_euler("y", a*time) * Rotation.from_euler("x", b*time)).as_matrix()
        history[ROTATION_COLUMNS] = q.transpose(0, 2, 1).reshape(-1, 9)
        history["OMGx"] = b/3
        history["OMGy"] = a*np.cos(b*time)/3
        history["OMGz"] = -a*np.sin(b*time)/3
        result = rate_summary(rotation_interval_rates(history))
        self.assertAlmostEqual(result["omega_body_assumed_scale"], 3, places=3)
        self.assertLess(result["omega_body_assumed_relative_residual"], 1e-4)
        self.assertGreater(result["omega_lab_assumed_relative_residual"], .05)


if __name__ == "__main__":
    unittest.main()

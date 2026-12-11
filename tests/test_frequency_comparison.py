"""Checks for time-weighted and fixed-duration run-comparison statistics."""

import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        spec = importlib.util.spec_from_file_location("comparison", scripts / "compare_frequency_runs.py")
        cls.module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            spec.loader.exec_module(cls.module)

    def test_linear_signal_is_time_weighted(self):
        frame = pd.DataFrame({"time": [0., .02, .021, .2, .8, 1.],
                              "value": np.array([0., .02, .021, .2, .8, 1.])*3.})
        result = self.module.signal_statistics(frame, "value", .1, .9)
        self.assertAlmostEqual(result["mean"], 1.5)
        self.assertAlmostEqual(result["max_abs_change_5ms"], .015)

    def test_extrema_are_not_resampled_away(self):
        frame = pd.DataFrame({"time": [0., .123456, .123457, 1.],
                              "value": [0., 100., 0., 0.]})
        result = self.module.signal_statistics(frame, "value", 0., 1.)
        self.assertEqual(result["max_abs"], 100.)
        self.assertEqual(result["peak_time"], .123456)

    def test_no_extrapolation_past_record(self):
        frame = pd.DataFrame({"time": [.1, 1.], "value": [1., 1.]})
        with self.assertRaises(ValueError):
            self.module.window_samples(frame, "value", .0, 1.)


if __name__ == "__main__":
    unittest.main()

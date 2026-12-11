"""Regression checks for isolated corrected-frequency diagnostics."""

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

from stingray_pp.config import get_study_case_ids, load_project_config, validate_config


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FrequencyReviewTests(unittest.TestCase):
    def test_opt_in_case_has_no_old_cutoff(self):
        config = load_project_config(ROOT / "configs")
        validate_config(config)
        case = config["cases_data"]["cases"]["freq_v3"]
        self.assertEqual(case["short_label"], "Frequency")
        self.assertNotIn("approved_plot_window", case)
        self.assertNotIn("flow_field_validity", case)
        self.assertNotIn("gait_driver_source_case", case)
        self.assertNotIn("freq_v3", get_study_case_ids(config, "startup_asymmetry_study"))

    def test_all_preserves_explicit_optional_categories(self):
        module = load_script("plot_metric_diagnostics")
        self.assertEqual(module.expand_categories(["all"]), module.ALL_CATEGORIES)
        self.assertEqual(module.expand_categories(["all", "phase", "legacy", "phase"]),
                         module.ALL_CATEGORIES + ["phase", "legacy"])

    def test_only_output_roots_are_redirected(self):
        module = load_script("review_freq_v3")
        original = {"paths": {"raw_root": "/raw", "processed_root": "/old/processed",
                              "figures_root": "/old/figures", "tecplot_exports_root": "/old/viz"}}
        result = module.isolated_paths(original, Path("/tmp/frequency-review"))
        self.assertEqual(result["paths"]["raw_root"], "/raw")
        self.assertEqual(original["paths"]["processed_root"], "/old/processed")
        for key in ["processed_root", "figures_root", "tecplot_exports_root"]:
            self.assertTrue(result["paths"][key].startswith("/private/tmp/frequency-review")
                            or result["paths"][key].startswith("/tmp/frequency-review"))

    def test_arrow_trajectory_uses_each_full_record(self):
        from stingray_pp import legacy_diagnostics as legacy

        def trajectory(end):
            return pd.DataFrame({"cycle": [0., end],
                                 "lateral_displacement_maneuver": [0., 1.],
                                 "forward_displacement": [0., 2.]})

        bundles = {"short": {"kinematics": trajectory(3.)},
                   "long": {"kinematics": trajectory(6.678)}}
        with patch.object(legacy, "create_figure", return_value=(None, None)), \
                patch.object(legacy, "_draw_arrow_trajectory", return_value=False) as draw, \
                patch.object(legacy.plt, "close"):
            legacy._plot_arrow_trajectory({}, bundles, Path("/tmp"), 0.4192872117400419)
        samples = draw.call_args.args[3]
        self.assertAlmostEqual(samples["short"][-1], 3.)
        self.assertAlmostEqual(samples["long"][-1], 6.678)

    def test_fin_cycle_legend_is_outside_panels(self):
        from stingray_pp import legacy_diagnostics as legacy

        config = load_project_config(ROOT / "configs")
        frame = pd.DataFrame({"cycle": [0., 0.5, 1., 1.5, 2.], "Fz": [0., 1., 0., 1., 0.]})
        with patch.object(legacy, "_save_static") as save:
            legacy._plot_fin_cycle_evolution(
                config, {"startup_inline": {name: frame for name in ["total", "right", "left"]}},
                data_keys=("total", "right", "left"), value_col="Fz",
                panel_labels=("a", "b", "c", "d"), ylabel=r"$F_z$", output_path=Path("/tmp/test"))
        fig = save.call_args.args[0]
        try:
            fig.canvas.draw()
            legend_box = fig.legends[0].get_window_extent()
            for ax in fig.axes[:2]:
                self.assertGreater(legend_box.y0, ax.title.get_window_extent().y1)
        finally:
            legacy.plt.close(fig)

    def test_processor_can_bypass_power_despiking(self):
        module = load_script("process_txt_metrics")
        frame = pd.DataFrame({"time": [0., 1.], "Px": [0., -100.],
                              "Py": [0., 0.], "Pz": [0., 0.], "P": [0., -100.]})
        with patch.object(module, "read_power_family_for_case", return_value={"total": frame}), \
                patch.object(module, "add_time_metadata", side_effect=lambda df, config: df), \
                patch.object(module, "save_csv"):
            result, _ = module.process_power_data(
                {}, "freq_v3", Path("/tmp"), "last", "abs", True, clean_outliers=False)
        self.assertNotIn("P_is_outlier", result["total"])
        self.assertEqual(result["total"]["P_input"].iloc[-1], 100.)


if __name__ == "__main__":
    unittest.main()

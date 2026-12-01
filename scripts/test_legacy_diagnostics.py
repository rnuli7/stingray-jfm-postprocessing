#!/usr/bin/env python3
"""Focused checks for calculations used by legacy figure recreations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stingray_pp.legacy_diagnostics import (
    bin_average,
    completed_cycle_averages,
    completed_cycle_magnitude_averages,
    completed_cycle_yaw_metrics,
    last_common_completed_cycle,
    normalized_window_means,
    sample_trajectory,
    trajectory_sample_cycles_by_case,
)


def main() -> None:
    signal = pd.DataFrame(
        {
            "cycle": np.linspace(0.0, 2.0, 21),
            "value": np.linspace(0.0, 4.0, 21),
        }
    )
    binned = bin_average(
        signal,
        "value",
        n_bins=4,
        start=0.0,
        end=2.0,
    )
    assert len(binned) == 4
    assert np.all(np.diff(binned["cycle"]) > 0.0)
    assert np.isclose(binned["value"].mean(), 2.0, atol=0.15)

    power = {
        "inline": pd.DataFrame(
            {"cycle": [0.5, 1.0, 2.0, 2.5], "P_input": [2.0] * 4}
        ),
        "amp": pd.DataFrame(
            {"cycle": [0.5, 1.0, 2.0, 2.5], "P_input": [3.0] * 4}
        ),
    }
    normalized = normalized_window_means(
        power,
        "P_input",
        "inline",
        start_cycle=0.5,
        end_cycle=2.5,
    )
    assert np.isclose(normalized["inline"], 100.0)
    assert np.isclose(normalized["amp"], 150.0)

    adaptive = pd.DataFrame(
        {
            "cycle": [0.0, 0.13, 0.61, 0.99, 1.0, 1.08, 1.52, 1.99, 2.0, 2.4],
            "value": [2.0] * 10,
            "linear": [0.0, 0.26, 1.22, 1.98, 2.0, 2.16, 3.04, 3.98, 4.0, 4.8],
        }
    )
    cycle_means = completed_cycle_averages(adaptive, ["value", "linear"])
    assert list(cycle_means["cycle_index"]) == [0, 1]
    assert np.allclose(cycle_means["value"], 2.0)
    assert np.allclose(cycle_means["linear"], [1.0, 3.0])

    alternating = pd.DataFrame(
        {
            "cycle": [0.0, 0.25, 0.5, 0.75, 1.0],
            "Fz": [0.0, 1.0, 0.0, -1.0, 0.0],
        }
    )
    signed_mean = completed_cycle_averages(alternating, ["Fz"])
    magnitude_mean = completed_cycle_magnitude_averages(alternating, "Fz")
    assert np.isclose(signed_mean["Fz"].iloc[0], 0.0)
    assert np.isclose(magnitude_mean["Fz"].iloc[0], 0.5)

    yaw_cycle = np.linspace(0.0, 2.0, 401)
    yaw_metrics = completed_cycle_yaw_metrics(
        pd.DataFrame(
            {
                "cycle": yaw_cycle,
                "yaw_rate_maneuver": 2.0 + np.sin(2.0 * np.pi * yaw_cycle),
            }
        ),
        time_period=0.5,
    )
    assert np.allclose(yaw_metrics["yaw_rate_mean"], 2.0, atol=1.0e-4)
    assert np.allclose(
        yaw_metrics["yaw_rate_fluctuation_rms"],
        np.sqrt(0.5),
        atol=1.0e-4,
    )
    assert np.allclose(yaw_metrics["yaw_increment"], 1.0, atol=1.0e-4)
    assert np.allclose(yaw_metrics["yaw_angle_cumulative"], [1.0, 2.0])

    late_start = pd.DataFrame(
        {
            "cycle": [0.1, 0.5, 1.0, 1.5, 2.0],
            "value": [1.0] * 5,
        }
    )
    late_means = completed_cycle_averages(late_start, ["value"])
    assert list(late_means["cycle_index"]) == [1]
    assert last_common_completed_cycle([adaptive, late_start]) == 1

    trajectory = pd.DataFrame(
        {
            "cycle": [0.1, 1.0, 2.0],
            "lateral_displacement_maneuver": [0.0, 1.0, 2.0],
            "forward_displacement": [0.0, 2.0, 4.0],
        }
    )
    lateral, forward = sample_trajectory(trajectory, [0.0, 0.5, 1.5])
    assert len(lateral) == 3
    assert np.isclose(lateral[0], 0.0)
    assert np.isclose(forward[-1], 3.0)

    full_samples = trajectory_sample_cycles_by_case(
        {
            "short": trajectory.loc[trajectory["cycle"] <= 1.0],
            "long": trajectory,
        },
        time_period=0.4,
    )
    assert np.isclose(full_samples["short"][-1], 1.0)
    assert np.isclose(full_samples["long"][-1], 2.0)
    assert len(full_samples["long"]) > len(full_samples["short"])

    print("Legacy-diagnostic calculation checks passed.")


if __name__ == "__main__":
    main()

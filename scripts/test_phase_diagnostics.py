#!/usr/bin/env python3
"""Focused checks for cycle-resolved phase conditioning."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stingray_pp.phase_diagnostics import (
    _with_maneuver_yaw_acceleration,
    circular_phase_lag,
    phase_cycle_samples,
    relative_phase_at_cycle_center,
    summarize_phase_samples,
    yaw_authority_components,
)
from stingray_pp.phase_integrated_diagnostics import (
    cumulative_midpoint_integral,
    cycle_integrals,
    harmonic_coefficients,
    normalize_cycle_waveforms,
    paired_cycle_bootstrap_difference,
)
from stingray_pp.gait_response_diagnostics import (
    center_and_peak_normalize,
    circular_absolute_phase_lag,
)


def main() -> None:
    period = 0.42
    # Deliberately nonuniform samples exercise the adaptive-time-step path.
    cycle = np.sort(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, 41) ** 1.3,
                1.0 + np.linspace(0.0, 1.0, 73) ** 0.8,
                2.0 + np.linspace(0.0, 1.0, 35) ** 1.5,
            ]
        )
    )
    signal = pd.DataFrame(
        {
            "time": period * cycle,
            "constant": 3.0,
            "wave": np.sin(2.0 * np.pi * cycle),
        }
    )
    samples = phase_cycle_samples(
        signal,
        ["constant", "wave"],
        period=period,
        n_phase=32,
    )
    assert list(samples["cycle_index"].unique()) == [0, 1, 2]
    assert len(samples) == 96
    assert np.allclose(samples["constant"], 3.0)

    summary = summarize_phase_samples(samples, ["constant", "wave"])
    expected = np.sin(2.0 * np.pi * summary["phase"])
    assert np.allclose(summary["wave"], expected, atol=5.0e-3)
    assert np.allclose(summary["constant_std"], 0.0)

    driver = np.sin(2.0 * np.pi * np.arange(32) / 32)
    response = np.roll(driver, 6)
    lag, correlation = circular_phase_lag(driver, response)
    assert np.isclose(lag, 6 / 32)
    assert correlation > 0.999

    random_driver = np.random.default_rng(7).normal(size=32)
    negative_response = -np.roll(random_driver, 5)
    lag, signed_correlation, absolute_correlation = circular_absolute_phase_lag(
        random_driver,
        negative_response,
    )
    assert np.isclose(lag, 5 / 32)
    assert signed_correlation < -0.999
    assert absolute_correlation > 0.999

    relative_phase = relative_phase_at_cycle_center([0, 1, 2, 3, 4], 1.2)
    assert np.allclose(relative_phase, [0.1, 0.3, 0.5, 0.7, 0.9])

    enriched = _with_maneuver_yaw_acceleration(
        {"case": {"kinematics": pd.DataFrame({"AAy": [1.0, -2.0]})}},
        yaw_direction_sign=-1,
    )
    assert np.allclose(
        enriched["case"]["kinematics"]["yaw_angular_accel_maneuver"],
        [-1.0, 2.0],
    )

    favorable, opposing = yaw_authority_components(
        np.array([-2.0, 0.0, 3.0, np.nan])
    )
    assert np.allclose(favorable[:3], [0.0, 0.0, 3.0])
    assert np.allclose(opposing[:3], [2.0, 0.0, 0.0])
    assert np.isnan(favorable[-1]) and np.isnan(opposing[-1])

    normalized_chain, chain_mean, chain_amplitude = center_and_peak_normalize(
        np.array([1.0, 2.0, 3.0])
    )
    assert np.isclose(chain_mean, 2.0)
    assert np.isclose(chain_amplitude, 1.0)
    assert np.allclose(normalized_chain, [-1.0, 0.0, 1.0])

    phase_centers = (np.arange(32) + 0.5) / 32
    edges, cumulative = cumulative_midpoint_integral(
        phase_centers,
        np.full(32, 2.0),
        period=period,
    )
    assert np.allclose(edges, np.linspace(0.0, 1.0, 33))
    assert np.isclose(cumulative[-1], 2.0 * period)

    integral_samples = pd.DataFrame(
        {
            "cycle_index": np.repeat([1, 2], 32),
            "phase": np.tile(phase_centers, 2),
            "value": np.concatenate([np.ones(32), 3.0 * np.ones(32)]),
        }
    )
    integrals = cycle_integrals(integral_samples, "value", period=period)
    assert np.allclose(integrals["value"], period * np.array([1.0, 3.0]))

    normalized = normalize_cycle_waveforms(
        pd.DataFrame(
            {
                "cycle_index": np.repeat([0, 1], 32),
                "phase": np.tile(phase_centers, 2),
                "wave": np.concatenate(
                    [
                        3.0 + np.sin(2.0 * np.pi * phase_centers),
                        -2.0 + 4.0 * np.sin(2.0 * np.pi * phase_centers),
                    ]
                ),
            }
        ),
        "wave",
    )
    grouped = normalized.groupby("cycle_index")["wave"]
    assert np.allclose(grouped.mean(), 0.0, atol=1.0e-12)
    assert np.allclose(grouped.apply(lambda x: np.sqrt(np.mean(x**2))), 1.0)

    harmonics = harmonic_coefficients(
        phase_centers,
        2.0 * np.cos(2.0 * np.pi * phase_centers + np.pi / 3.0)
        + 0.5 * np.cos(4.0 * np.pi * phase_centers),
        max_harmonic=4,
    )
    assert np.isclose(harmonics.loc[0, "amplitude"], 2.0)
    assert np.isclose(harmonics.loc[1, "amplitude"], 0.5)
    assert np.isclose(harmonics.loc[0, "phase_angle_cycles"], 1.0 / 6.0)

    reference = integral_samples.rename(columns={"value": "q"})
    comparison = reference.copy()
    comparison["q"] += 0.75
    boot = paired_cycle_bootstrap_difference(
        comparison,
        reference,
        "q",
        n_bootstrap=200,
    )
    assert np.allclose(boot["difference_mean"], 0.75)
    assert np.allclose(boot["ci_lower"], 0.75)
    assert np.allclose(boot["ci_upper"], 0.75)

    print("Phase-diagnostic calculation checks passed.")


if __name__ == "__main__":
    main()

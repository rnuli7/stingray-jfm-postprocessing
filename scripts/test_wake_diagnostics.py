#!/usr/bin/env python3
"""Focused checks for wake-plane circulation integration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stingray_pp.wake_diagnostics import circulation_metrics, relative_fin_phase


def main() -> None:
    config = {
        "cases_data": {
            "cases": {
                "frequency": {
                    "phase_analysis": {
                        "frequency_ratio_to_base": 1.2,
                        "phase_offset_cycles": 0.0,
                    }
                }
            }
        }
    }
    assert np.isclose(relative_fin_phase(config, "frequency", 4.5), 0.9)

    coordinates = np.linspace(-1.0, 1.0, 41)
    z, y = np.meshgrid(coordinates, coordinates)

    symmetric = pd.DataFrame(
        {
            "y": y.ravel(),
            "z": z.ravel(),
            "omega_x": np.ones(z.size),
        }
    )
    symmetric_metrics = circulation_metrics(symmetric)
    assert np.isclose(
        symmetric_metrics["gamma_absolute_total"],
        4.0,
        rtol=0.03,
    )
    assert np.isclose(
        symmetric_metrics["circulation_activity_asymmetry"],
        0.0,
        atol=0.03,
    )

    asymmetric = symmetric.copy()
    asymmetric["omega_x"] = np.where(asymmetric["z"] < 0.0, 2.0, 1.0)
    asymmetric_metrics = circulation_metrics(asymmetric)
    assert asymmetric_metrics["circulation_activity_asymmetry"] > 0.30
    assert asymmetric_metrics["circulation_activity_asymmetry"] < 0.36

    print("Wake-diagnostic calculation checks passed.")


if __name__ == "__main__":
    main()

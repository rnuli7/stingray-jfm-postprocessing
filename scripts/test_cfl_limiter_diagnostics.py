from __future__ import annotations

import numpy as np
import pandas as pd

from analyze_cfl_limiter import enrich_cfl_history, summarize


def test_turn_side_transform_and_event_summary() -> None:
    kinematics = pd.DataFrame(
        {
            "time": [0.0, 1.0, 2.0],
            "Cx": [0.0, 0.0, 0.0],
            "Cy": [0.0, 0.0, 0.0],
            "Cz": [0.0, 0.0, 0.0],
            "yaw": [0.0, 0.0, 0.0],
            "OMGy": [0.0, 0.0, 0.0],
            "Ux": [1.0, 1.0, 1.0],
            "Uz": [0.0, 0.0, 0.0],
        }
    )
    cfl = pd.DataFrame(
        {
            "time": [1.25, 1.40, 1.42],
            "dt_selected": [4.0e-4, 1.0e-4, 5.0e-5],
            "dt_constraint": [4.0e-4, 1.0e-4, 5.0e-5],
            "dt_cfl_limit": [4.0e-4, 1.0e-4, 5.0e-5],
            "component": [1, 2, 3],
            "x": [0.1, 0.1, 0.1],
            "y": [0.0, 0.0, 0.0],
            "z": [-0.1, 0.1, 0.2],
            "psi_over_spacing": [10.0, 1.0, -2.0],
        }
    )
    enriched = enrich_cfl_history(
        cfl,
        kinematics,
        period=0.5,
        turn_side_sign=1,
        modified_fin_side_sign=-1,
        near_surface_cells=4.0,
    )
    assert enriched["on_turn_side"].tolist() == [False, True, True]
    assert enriched["on_modified_fin_side"].tolist() == [True, False, False]
    assert enriched["near_surface"].tolist() == [False, True, True]
    assert np.allclose(enriched["x_body"], 0.1)

    result = summarize(
        enriched,
        baseline_window=(1.2, 1.3),
        event_window=(1.35, 1.5),
    )
    assert np.isclose(result["baseline_median_dt"], 4.0e-4)
    assert result["event"]["turn_side_fraction"] == 1.0
    assert result["severe_event_rows"]["count"] == 2

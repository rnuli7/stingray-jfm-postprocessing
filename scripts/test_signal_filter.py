#!/usr/bin/env python3
"""Focused checks for the temporary time-aware signal filter."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stingray_pp.signal_filter import uniform_hampel_filter_dataframe


def main() -> None:
    regular_cycle = np.linspace(0.0, 6.0, 3001)
    burst_cycle = np.linspace(5.37, 5.38, 200)
    cycle = np.sort(np.concatenate([regular_cycle, burst_cycle]))
    signal = np.sin(2.0 * np.pi * cycle)
    signal[(cycle >= 5.373) & (cycle <= 5.377)] += 20.0

    raw = pd.DataFrame(
        {
            "cycle": cycle,
            "time": 0.42 * cycle,
            "signal": signal,
        }
    )
    filtered, report = uniform_hampel_filter_dataframe(
        raw,
        value_cols=["signal"],
        start_cycle=5.0,
        samples_per_cycle=500,
        context_cycles=1.0,
        window_cycles=0.1,
        n_sigma=6.0,
        min_deviation_fraction=0.2,
    )

    raw_pre = raw[raw["cycle"] < 5.0].reset_index(drop=True)
    filtered_pre = filtered[filtered["cycle"] < 5.0].reset_index(drop=True)

    assert np.array_equal(filtered_pre["cycle"], raw_pre["cycle"])
    assert np.array_equal(filtered_pre["signal"], raw_pre["signal"])
    assert filtered.loc[filtered["cycle"] >= 5.0, "signal"].abs().max() < 2.0
    assert report.original_post_rows > report.resampled_post_rows
    assert report.outliers_by_column["signal"] > 0

    print("Signal-filter checks passed.")


if __name__ == "__main__":
    main()

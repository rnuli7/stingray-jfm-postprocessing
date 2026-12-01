"""
Temporary, time-aware filtering helpers for diagnostic signal plots.

These helpers operate on copies of processed dataframes. They do not modify
raw or processed simulation outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalFilterReport:
    """Summary of one temporary dataframe filtering operation."""

    original_post_rows: int
    resampled_post_rows: int
    outliers_by_column: dict[str, int]

    @property
    def total_outliers(self) -> int:
        return sum(self.outliers_by_column.values())


def _odd_window_size(window_cycles: float, samples_per_cycle: int) -> int:
    size = max(5, int(round(window_cycles * samples_per_cycle)))
    return size + 1 if size % 2 == 0 else size


def _uniform_cycle_grid(
    start: float,
    end: float,
    samples_per_cycle: int,
) -> np.ndarray:
    step = 1.0 / samples_per_cycle
    grid = np.arange(start, end, step, dtype=float)

    if grid.size == 0 or not np.isclose(grid[-1], end):
        grid = np.append(grid, end)

    return grid


def _interpolate_finite(
    x: np.ndarray,
    values: np.ndarray,
    target_x: np.ndarray,
) -> np.ndarray:
    finite = np.isfinite(x) & np.isfinite(values)

    if finite.sum() == 0:
        return np.full_like(target_x, np.nan, dtype=float)

    if finite.sum() == 1:
        return np.full_like(target_x, values[finite][0], dtype=float)

    return np.interp(target_x, x[finite], values[finite])


def _filter_uniform_signal(
    x: np.ndarray,
    values: np.ndarray,
    filter_start_cycle: float,
    reference_start_cycle: float,
    window_points: int,
    n_sigma: float,
    min_deviation_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    series = pd.Series(values, dtype=float)
    min_periods = max(5, window_points // 4)

    local_median = series.rolling(
        window=window_points,
        center=True,
        min_periods=min_periods,
    ).median()
    absolute_deviation = (series - local_median).abs()
    local_mad = absolute_deviation.rolling(
        window=window_points,
        center=True,
        min_periods=min_periods,
    ).median()

    reference = values[
        (x >= reference_start_cycle)
        & (x < filter_start_cycle)
        & np.isfinite(values)
    ]

    if reference.size < 5:
        reference = values[np.isfinite(values)]

    if reference.size:
        lower, upper = np.nanquantile(reference, [0.05, 0.95])
        reference_range = float(upper - lower)
    else:
        reference_range = 0.0

    minimum_deviation = max(
        min_deviation_fraction * reference_range,
        np.finfo(float).eps,
    )
    threshold = np.maximum(
        n_sigma * 1.4826 * local_mad.to_numpy(dtype=float),
        minimum_deviation,
    )

    outlier_mask = (
        (x >= filter_start_cycle)
        & np.isfinite(values)
        & np.isfinite(threshold)
        & (absolute_deviation.to_numpy(dtype=float) > threshold)
    )

    cleaned = values.copy()
    cleaned[outlier_mask] = np.nan
    finite = np.isfinite(cleaned)

    if finite.sum() >= 2:
        cleaned[~finite] = np.interp(x[~finite], x[finite], cleaned[finite])

    return cleaned, outlier_mask


def uniform_hampel_filter_dataframe(
    df: pd.DataFrame,
    value_cols: list[str],
    start_cycle: float,
    cycle_col: str = "cycle",
    time_col: str = "time",
    samples_per_cycle: int = 500,
    context_cycles: float = 1.0,
    window_cycles: float = 0.1,
    n_sigma: float = 6.0,
    min_deviation_fraction: float = 0.2,
) -> tuple[pd.DataFrame, SignalFilterReport]:
    """
    Resample and robustly filter selected signals after a configured cycle.

    Uniform resampling prevents dense adaptive-time-step bursts from receiving
    disproportionate visual weight. A centered Hampel test then removes
    residual short-duration peaks. Samples before ``start_cycle`` are retained
    exactly as supplied.
    """

    if df is None or df.empty:
        return pd.DataFrame(), SignalFilterReport(0, 0, {})

    if cycle_col not in df.columns:
        return df.copy(), SignalFilterReport(0, 0, {})

    if samples_per_cycle <= 0:
        raise ValueError("samples_per_cycle must be positive.")
    if context_cycles <= 0.0:
        raise ValueError("context_cycles must be positive.")
    if window_cycles <= 0.0:
        raise ValueError("window_cycles must be positive.")
    if n_sigma <= 0.0:
        raise ValueError("n_sigma must be positive.")
    if min_deviation_fraction < 0.0:
        raise ValueError("min_deviation_fraction cannot be negative.")

    available_cols = list(
        dict.fromkeys(col for col in value_cols if col in df.columns)
    )

    if not available_cols:
        return df.copy(), SignalFilterReport(0, 0, {})

    work = df.copy()
    work[cycle_col] = pd.to_numeric(work[cycle_col], errors="coerce")
    work = work[np.isfinite(work[cycle_col])].copy()
    work = work.sort_values(cycle_col).drop_duplicates(cycle_col, keep="last")

    if work.empty or float(work[cycle_col].max()) < start_cycle:
        return df.copy(), SignalFilterReport(0, 0, {})

    x = work[cycle_col].to_numpy(dtype=float)
    context_start = max(float(x.min()), start_cycle - context_cycles)
    grid = _uniform_cycle_grid(
        start=context_start,
        end=float(x.max()),
        samples_per_cycle=samples_per_cycle,
    )
    window_points = _odd_window_size(window_cycles, samples_per_cycle)

    output_cols = [cycle_col]
    if time_col in work.columns and time_col not in output_cols:
        output_cols.append(time_col)
    output_cols.extend(col for col in available_cols if col not in output_cols)

    pre_filter = work[work[cycle_col] < start_cycle][output_cols].copy()
    post_grid = grid[grid >= start_cycle]
    filtered_post = pd.DataFrame({cycle_col: post_grid})

    if time_col in output_cols:
        time_values = pd.to_numeric(work[time_col], errors="coerce").to_numpy()
        filtered_post[time_col] = _interpolate_finite(x, time_values, post_grid)

    outliers_by_column: dict[str, int] = {}

    for col in available_cols:
        values = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
        uniform_values = _interpolate_finite(x, values, grid)
        cleaned, outlier_mask = _filter_uniform_signal(
            x=grid,
            values=uniform_values,
            filter_start_cycle=start_cycle,
            reference_start_cycle=context_start,
            window_points=window_points,
            n_sigma=n_sigma,
            min_deviation_fraction=min_deviation_fraction,
        )
        filtered_post[col] = cleaned[grid >= start_cycle]
        outliers_by_column[col] = int(outlier_mask.sum())

    output = pd.concat([pre_filter, filtered_post], ignore_index=True)

    report = SignalFilterReport(
        original_post_rows=int((work[cycle_col] >= start_cycle).sum()),
        resampled_post_rows=len(filtered_post),
        outliers_by_column=outliers_by_column,
    )

    return output, report

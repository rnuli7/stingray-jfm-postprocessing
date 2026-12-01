"""
phase_utils.py

Time, cycle, and phase utilities for the stingray JFM post-processing project.

The swimmer has a prescribed undulation period T. For the current simulations,
T = 1/2.385 s from the active gait source.

This module provides utilities to:

    - get the period from the config files
    - convert time to cycle count
    - convert time to phase
    - add cycle and phase columns to dataframes
    - select analysis windows by time or cycle
    - assign phase bins
    - compute cycle averages
    - compute phase averages

This module is intentionally generic. It should work for force, power, moment,
and kinematics dataframes as long as they contain a time column.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class CycleWindow:
    """
    Analysis window in cycle units.

    If end is None, the window extends to the final available cycle.
    """

    start: float = 0.0
    end: float | None = None


# ---------------------------------------------------------------------
# Config accessors
# ---------------------------------------------------------------------


def get_time_period(
    config: dict[str, Any],
    default: float = 1.0 / 2.385,
) -> float:
    """
    Return the swimmer undulation period from cases.yaml metadata.

    Parameters
    ----------
    config:
        Loaded project configuration from load_project_config().

    default:
        Default period used if the config does not contain one.

    Returns
    -------
    float
        Undulation period.
    """

    cases_data = config.get("cases_data", {})
    metadata = cases_data.get("metadata", {})

    period = metadata.get("time_period", default)

    if period is None:
        period = default

    period = float(period)

    if period <= 0.0:
        raise ValueError(f"time_period must be positive. Got {period}")

    return period


def get_default_phase_bins(config: dict[str, Any], default: int = 32) -> int:
    """
    Return default number of phase bins from cases.yaml metadata.
    """

    cases_data = config.get("cases_data", {})
    metadata = cases_data.get("metadata", {})

    n_bins = int(metadata.get("default_phase_bins", default))

    if n_bins <= 0:
        raise ValueError(f"default_phase_bins must be positive. Got {n_bins}")

    return n_bins


def get_study_cycle_window(
    config: dict[str, Any],
    study_id: str,
    default_start: float = 0.0,
    default_end: float | None = None,
) -> CycleWindow:
    """
    Return the default analysis cycle window for a study.

    This reads:

        studies.yaml:
          studies:
            post_steady_state_asymmetry_study:
              default_time_window_cycles:
                start: 0.0
                end: null

    Parameters
    ----------
    config:
        Loaded project configuration.

    study_id:
        Study ID.

    default_start:
        Default start cycle if not specified.

    default_end:
        Default end cycle if not specified.

    Returns
    -------
    CycleWindow
        Cycle-window dataclass.
    """

    studies_data = config.get("studies_data", {})
    studies = studies_data.get("studies", {})

    if study_id not in studies:
        raise KeyError(f"Study '{study_id}' not found in studies.yaml.")

    study = studies[study_id]
    window = study.get("default_time_window_cycles", {})

    start = window.get("start", default_start)
    end = window.get("end", default_end)

    start = float(start)

    if end is not None:
        end = float(end)

    if end is not None and end <= start:
        raise ValueError(
            f"Invalid cycle window for study '{study_id}': "
            f"start={start}, end={end}"
        )

    return CycleWindow(start=start, end=end)


def get_study_cycle_average_window(
    config: dict[str, Any],
    study_id: str,
    default_start: float = 8.0,
    default_end: float | None = None,
) -> CycleWindow:
    """
    Return the default cycle-averaging window for a study.

    This is intentionally separate from the time-history plotting window:
    diagnostic histories should usually start at ``t/T = 0``, while
    cycle-averaged comparison metrics can exclude the initial transient.
    """

    studies_data = config.get("studies_data", {})
    studies = studies_data.get("studies", {})

    if study_id not in studies:
        raise KeyError(f"Study '{study_id}' not found in studies.yaml.")

    study = studies[study_id]
    window = study.get("default_cycle_average_window_cycles", {})

    start = window.get("start", default_start)
    end = window.get("end", default_end)

    start = float(start)

    if end is not None:
        end = float(end)

    if end is not None and end <= start:
        raise ValueError(
            f"Invalid cycle-average window for study '{study_id}': "
            f"start={start}, end={end}"
        )

    return CycleWindow(start=start, end=end)


def get_study_maneuver_signs(config: dict[str, Any], study_id: str) -> dict[str, int]:
    """
    Return maneuver-direction signs for a study.

    Expected in studies.yaml:

        maneuver:
          lateral_direction_sign_paper: 1
          yaw_direction_sign_paper: -1

    Returns
    -------
    dict[str, int]
        Dictionary with:

            lateral_direction_sign
            yaw_direction_sign
    """

    studies_data = config.get("studies_data", {})
    studies = studies_data.get("studies", {})

    if study_id not in studies:
        raise KeyError(f"Study '{study_id}' not found in studies.yaml.")

    maneuver = studies[study_id].get("maneuver", {})

    lateral_sign = int(maneuver.get("lateral_direction_sign_paper", 1))
    yaw_sign = int(maneuver.get("yaw_direction_sign_paper", -1))

    if lateral_sign not in (-1, 1):
        raise ValueError(
            f"lateral_direction_sign_paper must be +1 or -1. Got {lateral_sign}"
        )

    if yaw_sign not in (-1, 1):
        raise ValueError(
            f"yaw_direction_sign_paper must be +1 or -1. Got {yaw_sign}"
        )

    return {
        "lateral_direction_sign": lateral_sign,
        "yaw_direction_sign": yaw_sign,
    }


# ---------------------------------------------------------------------
# Time to cycle/phase conversion
# ---------------------------------------------------------------------


def time_to_cycle(time: np.ndarray | pd.Series | float, period: float) -> np.ndarray:
    """
    Convert physical time to continuous cycle count.

    cycle = time / period
    """

    if period <= 0.0:
        raise ValueError(f"period must be positive. Got {period}")

    return np.asarray(time, dtype=float) / period


def time_to_phase(
    time: np.ndarray | pd.Series | float,
    period: float,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """
    Convert physical time to phase in [0, 1).

    phase = (time / period + phase_offset) mod 1

    Parameters
    ----------
    time:
        Time values.

    period:
        Undulation period.

    phase_offset:
        Optional phase shift in cycles. For example:

            phase_offset = 0.25

        shifts phase by one quarter cycle.
    """

    cycle = time_to_cycle(time, period)
    return np.mod(cycle + phase_offset, 1.0)


def cycle_to_phase(cycle: np.ndarray | pd.Series | float) -> np.ndarray:
    """
    Convert continuous cycle count to phase in [0, 1).
    """

    return np.mod(np.asarray(cycle, dtype=float), 1.0)


def cycle_to_cycle_index(
    cycle: np.ndarray | pd.Series | float,
    start_index: int = 0,
) -> np.ndarray:
    """
    Convert continuous cycle count to integer cycle index.

    Example:
        cycle in [0, 1) -> 0
        cycle in [1, 2) -> 1
        cycle in [2, 3) -> 2
    """

    return np.floor(np.asarray(cycle, dtype=float)).astype(int) + start_index


# ---------------------------------------------------------------------
# Add cycle and phase columns
# ---------------------------------------------------------------------


def add_cycle_phase_columns(
    df: pd.DataFrame,
    period: float,
    time_col: str = "time",
    phase_offset: float = 0.0,
    cycle_col: str = "cycle",
    phase_col: str = "phase",
    cycle_index_col: str = "cycle_index",
) -> pd.DataFrame:
    """
    Add cycle, phase, and cycle-index columns to a dataframe.

    Parameters
    ----------
    df:
        Input dataframe.

    period:
        Undulation period.

    time_col:
        Name of the time column.

    phase_offset:
        Optional phase shift in cycles.

    cycle_col:
        Output column name for continuous cycle count.

    phase_col:
        Output column name for phase in [0, 1).

    cycle_index_col:
        Output column name for integer cycle index.

    Returns
    -------
    pandas.DataFrame
        Copy of dataframe with added columns.
    """

    if time_col not in df.columns:
        raise KeyError(f"Dataframe is missing time column '{time_col}'.")

    df = df.copy()

    df[cycle_col] = time_to_cycle(df[time_col].to_numpy(), period)
    df[phase_col] = time_to_phase(
        df[time_col].to_numpy(),
        period,
        phase_offset=phase_offset,
    )
    df[cycle_index_col] = cycle_to_cycle_index(df[cycle_col].to_numpy())

    return df


def add_cycle_phase_columns_from_config(
    df: pd.DataFrame,
    config: dict[str, Any],
    time_col: str = "time",
    phase_offset: float = 0.0,
) -> pd.DataFrame:
    """
    Add cycle and phase columns using period from project config.
    """

    period = get_time_period(config)

    return add_cycle_phase_columns(
        df,
        period=period,
        time_col=time_col,
        phase_offset=phase_offset,
    )


# ---------------------------------------------------------------------
# Window selection
# ---------------------------------------------------------------------


def cycle_window_mask(
    df: pd.DataFrame,
    start_cycle: float = 0.0,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
) -> pd.Series:
    """
    Return a Boolean mask selecting rows inside a cycle window.

    The window is:

        start_cycle <= cycle <= end_cycle

    If end_cycle is None, the upper bound is ignored.
    """

    if cycle_col not in df.columns:
        raise KeyError(f"Dataframe is missing cycle column '{cycle_col}'.")

    mask = df[cycle_col] >= start_cycle

    if end_cycle is not None:
        mask = mask & (df[cycle_col] <= end_cycle)

    return mask


def time_window_mask(
    df: pd.DataFrame,
    start_time: float = 0.0,
    end_time: float | None = None,
    time_col: str = "time",
) -> pd.Series:
    """
    Return a Boolean mask selecting rows inside a time window.

    The window is:

        start_time <= time <= end_time

    If end_time is None, the upper bound is ignored.
    """

    if time_col not in df.columns:
        raise KeyError(f"Dataframe is missing time column '{time_col}'.")

    mask = df[time_col] >= start_time

    if end_time is not None:
        mask = mask & (df[time_col] <= end_time)

    return mask


def select_cycle_window(
    df: pd.DataFrame,
    start_cycle: float = 0.0,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
) -> pd.DataFrame:
    """
    Return a copy of dataframe inside the selected cycle window.
    """

    mask = cycle_window_mask(
        df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    return df.loc[mask].copy().reset_index(drop=True)


def select_study_cycle_window(
    df: pd.DataFrame,
    config: dict[str, Any],
    study_id: str,
    cycle_col: str = "cycle",
) -> pd.DataFrame:
    """
    Select the default cycle window for a study using studies.yaml.
    """

    window = get_study_cycle_window(config, study_id)

    return select_cycle_window(
        df,
        start_cycle=window.start,
        end_cycle=window.end,
        cycle_col=cycle_col,
    )


# ---------------------------------------------------------------------
# Phase binning
# ---------------------------------------------------------------------


def assign_phase_bins(
    df: pd.DataFrame,
    n_bins: int = 32,
    phase_col: str = "phase",
    phase_bin_col: str = "phase_bin",
    phase_bin_center_col: str = "phase_bin_center",
) -> pd.DataFrame:
    """
    Assign phase-bin indices and bin centers.

    Phase is expected to be in [0, 1).

    Bin index:
        0, 1, 2, ..., n_bins - 1

    Bin center:
        (bin_index + 0.5) / n_bins
    """

    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive. Got {n_bins}")

    if phase_col not in df.columns:
        raise KeyError(f"Dataframe is missing phase column '{phase_col}'.")

    df = df.copy()

    phase = df[phase_col].to_numpy()

    # Protect against phase = 1.0 due to floating-point roundoff.
    phase = np.mod(phase, 1.0)

    phase_bin = np.floor(phase * n_bins).astype(int)
    phase_bin = np.clip(phase_bin, 0, n_bins - 1)

    df[phase_bin_col] = phase_bin
    df[phase_bin_center_col] = (phase_bin + 0.5) / n_bins

    return df


def assign_phase_bins_from_config(
    df: pd.DataFrame,
    config: dict[str, Any],
    phase_col: str = "phase",
) -> pd.DataFrame:
    """
    Assign phase bins using default number of bins from project config.
    """

    n_bins = get_default_phase_bins(config)

    return assign_phase_bins(
        df,
        n_bins=n_bins,
        phase_col=phase_col,
    )


# ---------------------------------------------------------------------
# Averages and summaries
# ---------------------------------------------------------------------


def _numeric_columns(
    df: pd.DataFrame,
    exclude: Iterable[str] | None = None,
) -> list[str]:
    """
    Return numeric columns, optionally excluding selected columns.
    """

    exclude_set = set(exclude or [])

    return [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in exclude_set
    ]


def cycle_average(
    df: pd.DataFrame,
    value_cols: list[str] | None = None,
    cycle_index_col: str = "cycle_index",
) -> pd.DataFrame:
    """
    Compute cycle-averaged values.

    Parameters
    ----------
    df:
        Input dataframe containing cycle_index.

    value_cols:
        Columns to average. If None, all numeric columns except cycle/phase
        bookkeeping columns are averaged.

    cycle_index_col:
        Column containing integer cycle index.

    Returns
    -------
    pandas.DataFrame
        Cycle-averaged dataframe.
    """

    if cycle_index_col not in df.columns:
        raise KeyError(f"Dataframe is missing '{cycle_index_col}'.")

    if value_cols is None:
        value_cols = _numeric_columns(
            df,
            exclude=[
                "phase",
                "phase_bin",
                "phase_bin_center",
            ],
        )

    grouped = df.groupby(cycle_index_col, as_index=False)

    out = grouped[value_cols].mean()

    # Useful bookkeeping.
    if "time" in df.columns:
        time_stats = grouped["time"].agg(["min", "max"]).reset_index()
        time_stats = time_stats.rename(
            columns={
                "min": "time_min",
                "max": "time_max",
            }
        )
        out = out.merge(time_stats, on=cycle_index_col, how="left")

    return out


def phase_average(
    df: pd.DataFrame,
    value_cols: list[str] | None = None,
    phase_bin_col: str = "phase_bin",
    phase_bin_center_col: str = "phase_bin_center",
) -> pd.DataFrame:
    """
    Compute phase-averaged values.

    The dataframe should already contain phase-bin columns from assign_phase_bins().

    Parameters
    ----------
    df:
        Input dataframe.

    value_cols:
        Columns to average. If None, all numeric columns except bookkeeping
        columns are averaged.

    phase_bin_col:
        Phase-bin index column.

    phase_bin_center_col:
        Phase-bin center column.

    Returns
    -------
    pandas.DataFrame
        Phase-averaged dataframe.
    """

    if phase_bin_col not in df.columns:
        raise KeyError(f"Dataframe is missing '{phase_bin_col}'.")

    if value_cols is None:
        value_cols = _numeric_columns(
            df,
            exclude=[
                "cycle",
                "cycle_index",
                "phase",
                phase_bin_col,
                phase_bin_center_col,
            ],
        )

    grouped = df.groupby(phase_bin_col, as_index=False)

    out = grouped[value_cols].mean()

    if phase_bin_center_col in df.columns:
        centers = grouped[phase_bin_center_col].first()
        out = out.merge(centers, on=phase_bin_col, how="left")

        # Put phase bin columns first.
        front = [phase_bin_col, phase_bin_center_col]
        other = [col for col in out.columns if col not in front]
        out = out[front + other]

    return out


def windowed_mean(
    df: pd.DataFrame,
    value_cols: list[str],
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
) -> pd.Series:
    """
    Compute mean values over an optional cycle window.
    """

    work = df

    if start_cycle is not None or end_cycle is not None:
        work = select_cycle_window(
            df,
            start_cycle=0.0 if start_cycle is None else start_cycle,
            end_cycle=end_cycle,
            cycle_col=cycle_col,
        )

    return work[value_cols].mean()


def windowed_rms(
    df: pd.DataFrame,
    value_cols: list[str],
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
) -> pd.Series:
    """
    Compute RMS values over an optional cycle window.
    """

    work = df

    if start_cycle is not None or end_cycle is not None:
        work = select_cycle_window(
            df,
            start_cycle=0.0 if start_cycle is None else start_cycle,
            end_cycle=end_cycle,
            cycle_col=cycle_col,
        )

    return np.sqrt((work[value_cols] ** 2).mean())


def integrate_trapezoid(
    df: pd.DataFrame,
    value_col: str,
    time_col: str = "time",
) -> float:
    """
    Integrate a quantity over time using the trapezoidal rule.

    Returns
    -------
    float
        Integral of value_col with respect to time.
    """

    if time_col not in df.columns:
        raise KeyError(f"Dataframe is missing time column '{time_col}'.")

    if value_col not in df.columns:
        raise KeyError(f"Dataframe is missing value column '{value_col}'.")

    if len(df) < 2:
        return 0.0

    t = df[time_col].to_numpy(dtype=float)
    y = df[value_col].to_numpy(dtype=float)

    return float(np.trapz(y, t))


def integrate_trapezoid_windowed(
    df: pd.DataFrame,
    value_col: str,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    time_col: str = "time",
    cycle_col: str = "cycle",
) -> float:
    """
    Integrate a quantity over a selected cycle window.
    """

    work = df

    if start_cycle is not None or end_cycle is not None:
        work = select_cycle_window(
            df,
            start_cycle=0.0 if start_cycle is None else start_cycle,
            end_cycle=end_cycle,
            cycle_col=cycle_col,
        )

    return integrate_trapezoid(work, value_col=value_col, time_col=time_col)


# ---------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------


def summarize_phase_timing(
    df: pd.DataFrame,
    time_col: str = "time",
    cycle_col: str = "cycle",
    phase_col: str = "phase",
) -> pd.DataFrame:
    """
    Return a compact timing summary for a dataframe.
    """

    required = [time_col, cycle_col, phase_col]

    for col in required:
        if col not in df.columns:
            raise KeyError(f"Dataframe is missing required column '{col}'.")

    if len(df) > 1:
        dt = np.diff(df[time_col].to_numpy(dtype=float))
        dt_min = float(dt.min())
        dt_max = float(dt.max())
        dt_mean = float(dt.mean())
    else:
        dt_min = np.nan
        dt_max = np.nan
        dt_mean = np.nan

    summary = {
        "n_rows": len(df),
        "time_min": float(df[time_col].min()),
        "time_max": float(df[time_col].max()),
        "dt_min": dt_min,
        "dt_max": dt_max,
        "dt_mean": dt_mean,
        "cycle_min": float(df[cycle_col].min()),
        "cycle_max": float(df[cycle_col].max()),
        "phase_min": float(df[phase_col].min()),
        "phase_max": float(df[phase_col].max()),
    }

    return pd.DataFrame([summary])

"""
moment_metrics.py

Moment-derived maneuvering metrics for the stingray JFM post-processing project.

This module assumes the input moment dataframe has already been transformed
to the paper coordinate system.

Paper-coordinate convention:
    +x = forward swimming direction
    +y = vertical axis
    +z = lateral maneuvering direction

For the current maneuvering cases:
    clockwise yaw about the vertical y-axis is the intended yaw direction.

Therefore:
    yaw_direction_sign = -1

Expected moment columns:
    Mx, My, Mz

where:
    Mx = moment about x axis
    My = moment about y axis, yaw moment
    Mz = moment about z axis
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------


def positive_part(x: pd.Series | np.ndarray | float):
    """
    Return the positive part of a quantity.

    positive_part(x) = 0.5 * (x + |x|)
    """
    return 0.5 * (x + np.abs(x))


def negative_part_magnitude(x: pd.Series | np.ndarray | float):
    """
    Return the magnitude of the negative part of a quantity.

    This is equivalent to positive_part(-x).
    """
    return 0.5 * (-x + np.abs(x))


def safe_divide(
    numerator: pd.Series | np.ndarray | float,
    denominator: pd.Series | np.ndarray | float,
    eps: float = 1.0e-12,
):
    """
    Safely divide numerator by denominator.

    Values where |denominator| <= eps are returned as NaN.
    """

    numerator_arr = np.asarray(numerator, dtype=float)
    denominator_arr = np.asarray(denominator, dtype=float)

    return np.where(
        np.abs(denominator_arr) > eps,
        numerator_arr / denominator_arr,
        np.nan,
    )


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """
    Raise an error if required columns are missing.
    """

    missing = [col for col in columns if col not in df.columns]

    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def _select_cycle_window(
    df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
) -> pd.DataFrame:
    """
    Select a cycle window if cycle information is available.

    If start_cycle and end_cycle are both None, the dataframe is returned.
    """

    if start_cycle is None and end_cycle is None:
        return df.copy()

    if cycle_col not in df.columns:
        raise KeyError(
            f"Cannot select cycle window because '{cycle_col}' is missing."
        )

    mask = pd.Series(True, index=df.index)

    if start_cycle is not None:
        mask = mask & (df[cycle_col] >= start_cycle)

    if end_cycle is not None:
        mask = mask & (df[cycle_col] <= end_cycle)

    return df.loc[mask].copy().reset_index(drop=True)


def _trapz_integral(
    df: pd.DataFrame,
    value_col: str,
    time_col: str = "time",
) -> float:
    """
    Integrate value_col with respect to time using the trapezoidal rule.
    """

    if value_col not in df.columns or time_col not in df.columns:
        return np.nan

    if len(df) < 2:
        return 0.0

    return float(
        np.trapz(
            df[value_col].to_numpy(dtype=float),
            df[time_col].to_numpy(dtype=float),
        )
    )


def _rms(series: pd.Series) -> float:
    """
    Return root-mean-square value.
    """

    return float(np.sqrt(np.mean(series.to_numpy(dtype=float) ** 2)))


# ---------------------------------------------------------------------
# Yaw moment authority
# ---------------------------------------------------------------------


def add_yaw_moment_authority(
    df: pd.DataFrame,
    yaw_direction_sign: int = -1,
    moment_col: str = "My",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add yaw-moment maneuvering metrics.

    Parameters
    ----------
    df:
        Moment dataframe after coordinate transform.

    yaw_direction_sign:
        Desired yaw direction.

            +1 means positive yaw about y is the desired maneuvering direction.
            -1 means negative yaw about y is the desired maneuvering direction.

        For your current maneuvering cases, use -1 because clockwise yaw is
        negative about the vertical y-axis.

    moment_col:
        Column containing yaw moment. Default is 'My'.

    eps:
        Small value used to avoid division by zero.

    Added columns
    -------------
    yaw_moment_signed:
        Maneuver-aligned yaw moment.

            yaw_moment_signed = yaw_direction_sign * My

        Positive values mean the yaw moment acts in the desired maneuvering
        direction.

    yaw_moment_maneuver:
        Positive yaw moment authority in the desired maneuvering direction.

    yaw_moment_opposing:
        Magnitude of yaw moment opposing the desired maneuvering direction.

    yaw_moment_directionality:
        Instantaneous directionality ratio:

            yaw_moment_maneuver /
            (yaw_moment_maneuver + yaw_moment_opposing)

        Values close to 1 indicate yaw moment mostly aligned with the desired
        maneuvering direction.
    """

    if yaw_direction_sign not in (-1, 1):
        raise ValueError("yaw_direction_sign must be either +1 or -1.")

    _require_columns(df, [moment_col])

    df = df.copy()

    s = yaw_direction_sign

    df["yaw_moment_signed"] = s * df[moment_col]

    df["yaw_moment_maneuver"] = positive_part(df["yaw_moment_signed"])
    df["yaw_moment_opposing"] = negative_part_magnitude(df["yaw_moment_signed"])

    df["yaw_moment_directionality"] = safe_divide(
        df["yaw_moment_maneuver"],
        df["yaw_moment_maneuver"] + df["yaw_moment_opposing"],
        eps=eps,
    )

    return df


# ---------------------------------------------------------------------
# Roll and pitch moment contamination
# ---------------------------------------------------------------------


def add_roll_pitch_moment_metrics(
    df: pd.DataFrame,
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add roll/pitch moment contamination metrics.

    Required columns:
        Mx, My, Mz

    Added columns:
        roll_moment_abs
        yaw_moment_abs
        pitch_moment_abs
        roll_to_yaw_moment_ratio
        pitch_to_yaw_moment_ratio

    Notes
    -----
    Here:
        Mx is treated as roll moment.
        My is treated as yaw moment.
        Mz is treated as pitch moment.

    These ratios help quantify whether a maneuvering strategy produces clean
    yaw authority or also introduces unwanted roll/pitch moments.
    """

    _require_columns(df, ["Mx", "My", "Mz"])

    df = df.copy()

    df["roll_moment_abs"] = np.abs(df["Mx"])
    df["yaw_moment_abs"] = np.abs(df["My"])
    df["pitch_moment_abs"] = np.abs(df["Mz"])

    df["roll_to_yaw_moment_ratio"] = safe_divide(
        df["roll_moment_abs"],
        df["yaw_moment_abs"],
        eps=eps,
    )

    df["pitch_to_yaw_moment_ratio"] = safe_divide(
        df["pitch_moment_abs"],
        df["yaw_moment_abs"],
        eps=eps,
    )

    return df


# ---------------------------------------------------------------------
# Combined moment metrics
# ---------------------------------------------------------------------


def add_moment_metrics(
    df: pd.DataFrame,
    yaw_direction_sign: int = -1,
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add all moment-derived maneuvering metrics.

    Assumes dataframe is already in paper coordinates.

    Parameters
    ----------
    df:
        Moment dataframe.

    yaw_direction_sign:
        Desired yaw direction in paper coordinates.
        For your current setup, use -1.

    eps:
        Small value used to avoid division by zero.

    Returns
    -------
    pandas.DataFrame
        Moment dataframe with added metrics.
    """

    df = add_yaw_moment_authority(
        df,
        yaw_direction_sign=yaw_direction_sign,
        moment_col="My",
        eps=eps,
    )

    df = add_roll_pitch_moment_metrics(
        df,
        eps=eps,
    )

    return df


# ---------------------------------------------------------------------
# Moment summaries
# ---------------------------------------------------------------------


def summarize_moment_metrics(
    df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
    time_col: str = "time",
) -> pd.DataFrame:
    """
    Create a compact summary of moment metrics.

    Parameters
    ----------
    df:
        Moment dataframe with metrics already added using add_moment_metrics().

    start_cycle, end_cycle:
        Optional cycle window for summary.

    cycle_col:
        Cycle column name.

    time_col:
        Time column name.

    Returns
    -------
    pandas.DataFrame
        One-row summary table.
    """

    if df.empty:
        raise ValueError("Cannot summarize an empty moment dataframe.")

    work = _select_cycle_window(
        df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    if work.empty:
        raise ValueError("No moment data available inside selected cycle window.")

    summary: dict[str, float | int | str] = {
        "source": "moment",
        "n_rows": len(work),
        "time_min": float(work[time_col].min()) if time_col in work.columns else np.nan,
        "time_max": float(work[time_col].max()) if time_col in work.columns else np.nan,
        "cycle_min": float(work[cycle_col].min()) if cycle_col in work.columns else np.nan,
        "cycle_max": float(work[cycle_col].max()) if cycle_col in work.columns else np.nan,
    }

    mean_cols = [
        "Mx",
        "My",
        "Mz",
        "yaw_moment_signed",
        "yaw_moment_maneuver",
        "yaw_moment_opposing",
        "roll_moment_abs",
        "yaw_moment_abs",
        "pitch_moment_abs",
        "roll_to_yaw_moment_ratio",
        "pitch_to_yaw_moment_ratio",
    ]

    for col in mean_cols:
        if col in work.columns:
            summary[f"{col}_mean"] = float(work[col].mean())
            summary[f"{col}_rms"] = _rms(work[col])
            summary[f"{col}_min"] = float(work[col].min())
            summary[f"{col}_max"] = float(work[col].max())

    # Global yaw moment directionality should be based on mean maneuvering
    # moment divided by total absolute directional moment.
    if "yaw_moment_maneuver" in work.columns and "yaw_moment_opposing" in work.columns:
        summary["yaw_moment_directionality_global"] = float(
            safe_divide(
                work["yaw_moment_maneuver"].mean(),
                work["yaw_moment_maneuver"].mean()
                + work["yaw_moment_opposing"].mean(),
            )
        )

    # Global roll/yaw and pitch/yaw ratios based on RMS values are often more
    # meaningful than averaging instantaneous ratios.
    if "Mx" in work.columns and "My" in work.columns:
        summary["roll_to_yaw_moment_rms_ratio_global"] = float(
            safe_divide(
                _rms(work["Mx"]),
                _rms(work["My"]),
            )
        )

    if "Mz" in work.columns and "My" in work.columns:
        summary["pitch_to_yaw_moment_rms_ratio_global"] = float(
            safe_divide(
                _rms(work["Mz"]),
                _rms(work["My"]),
            )
        )

    # Impulse-type metrics.
    integral_cols = [
        "Mx",
        "My",
        "Mz",
        "yaw_moment_signed",
        "yaw_moment_maneuver",
        "yaw_moment_opposing",
    ]

    for col in integral_cols:
        if col in work.columns:
            summary[f"{col}_impulse"] = _trapz_integral(
                work,
                value_col=col,
                time_col=time_col,
            )

    return pd.DataFrame([summary])


# ---------------------------------------------------------------------
# Cycle-averaged moment metrics
# ---------------------------------------------------------------------


def cycle_average_moment_metrics(
    df: pd.DataFrame,
    cycle_index_col: str = "cycle_index",
) -> pd.DataFrame:
    """
    Compute cycle-averaged moment metrics.

    Parameters
    ----------
    df:
        Moment dataframe with cycle_index column.

    cycle_index_col:
        Integer cycle-index column.

    Returns
    -------
    pandas.DataFrame
        One row per cycle.
    """

    if cycle_index_col not in df.columns:
        raise KeyError(f"Dataframe is missing '{cycle_index_col}'.")

    numeric_cols = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in {"phase", "phase_bin", "phase_bin_center"}
    ]

    grouped = df.groupby(cycle_index_col, as_index=False)

    out = grouped[numeric_cols].mean()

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


# ---------------------------------------------------------------------
# Phase-averaged moment metrics
# ---------------------------------------------------------------------


def phase_average_moment_metrics(
    df: pd.DataFrame,
    phase_bin_col: str = "phase_bin",
    phase_bin_center_col: str = "phase_bin_center",
) -> pd.DataFrame:
    """
    Compute phase-averaged moment metrics.

    The dataframe should already contain phase-bin columns from phase_utils.py.

    Parameters
    ----------
    df:
        Moment dataframe.

    phase_bin_col:
        Phase-bin index column.

    phase_bin_center_col:
        Phase-bin center column.

    Returns
    -------
    pandas.DataFrame
        One row per phase bin.
    """

    if phase_bin_col not in df.columns:
        raise KeyError(f"Dataframe is missing '{phase_bin_col}'.")

    numeric_cols = [
        col
        for col in df.select_dtypes(include=[np.number]).columns
        if col not in {
            "cycle",
            "cycle_index",
            "phase",
            phase_bin_col,
            phase_bin_center_col,
        }
    ]

    grouped = df.groupby(phase_bin_col, as_index=False)

    out = grouped[numeric_cols].mean()

    if phase_bin_center_col in df.columns:
        centers = grouped[phase_bin_center_col].first()
        out = out.merge(centers, on=phase_bin_col, how="left")

        front = [phase_bin_col, phase_bin_center_col]
        other = [col for col in out.columns if col not in front]
        out = out[front + other]

    return out
"""
kinematics_metrics.py

Kinematics-derived maneuvering metrics for the stingray JFM post-processing
project.

This module assumes the kinematics dataframe has already been transformed
to the paper coordinate system.

Paper-coordinate convention:
    +x = forward swimming direction
    +y = vertical direction
    +z = lateral maneuvering direction

For the current maneuvering cases:
    lateral_direction_sign = +1
    yaw_direction_sign = -1

Expected input columns:
    time
    Ax, Ay, Az
    AAx, AAy, AAz
    Ux, Uy, Uz
    OMGx, OMGy, OMGz
    Cx, Cy, Cz

Optional columns:
    cycle
    phase
    cycle_index
    phase_bin
    phase_bin_center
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


def _rms(series: pd.Series) -> float:
    """
    Return root-mean-square value.
    """

    return float(np.sqrt(np.mean(series.to_numpy(dtype=float) ** 2)))


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """
    Trapezoidal integration wrapper.

    Uses np.trapezoid when available, otherwise falls back to np.trapz.
    """

    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))

    return float(np.trapz(y, x))


def _cumulative_trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Cumulative trapezoidal integral without requiring SciPy.

    Returns an array with the same length as y.
    The first value is zero.
    """

    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)

    if len(y) != len(x):
        raise ValueError("x and y must have the same length.")

    if len(y) == 0:
        return np.array([], dtype=float)

    if len(y) == 1:
        return np.array([0.0], dtype=float)

    dx = np.diff(x)
    area = 0.5 * (y[:-1] + y[1:]) * dx

    return np.concatenate(([0.0], np.cumsum(area)))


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


# ---------------------------------------------------------------------
# Instantaneous kinematic metrics
# ---------------------------------------------------------------------


def add_kinematic_maneuver_metrics(
    df: pd.DataFrame,
    lateral_direction_sign: int = 1,
    yaw_direction_sign: int = -1,
    body_length: float | None = None,
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add instantaneous kinematic maneuvering metrics.

    Parameters
    ----------
    df:
        Kinematics dataframe after coordinate transform.

    lateral_direction_sign:
        Desired lateral maneuvering direction in paper coordinates.

        For your current setup:
            lateral_direction_sign = +1

    yaw_direction_sign:
        Desired yaw direction in paper coordinates.

        For your current setup:
            yaw_direction_sign = -1

    body_length:
        Optional body length used to compute nondimensional turning radius.

        If None, nondimensional turning-radius columns are not added.

    eps:
        Small value used to avoid division by zero.

    Returns
    -------
    pandas.DataFrame
        Kinematics dataframe with added maneuvering metrics.
    """

    if lateral_direction_sign not in (-1, 1):
        raise ValueError("lateral_direction_sign must be either +1 or -1.")

    if yaw_direction_sign not in (-1, 1):
        raise ValueError("yaw_direction_sign must be either +1 or -1.")

    _require_columns(
        df,
        [
            "time",
            "Ax",
            "Ay",
            "Az",
            "AAx",
            "AAy",
            "AAz",
            "Ux",
            "Uy",
            "Uz",
            "OMGx",
            "OMGy",
            "OMGz",
            "Cx",
            "Cy",
            "Cz",
        ],
    )

    df = df.copy()

    s_lat = lateral_direction_sign
    s_yaw = yaw_direction_sign

    # ------------------------------------------------------------
    # Linear velocity and acceleration
    # ------------------------------------------------------------

    df["U_forward"] = df["Ux"]
    df["U_lateral"] = df["Uz"]
    df["U_lateral_maneuver"] = s_lat * df["Uz"]
    df["U_vertical"] = df["Uy"]

    df["U_horizontal"] = np.sqrt(df["Ux"] ** 2 + df["Uz"] ** 2)
    df["U_total"] = np.sqrt(df["Ux"] ** 2 + df["Uy"] ** 2 + df["Uz"] ** 2)

    df["A_forward"] = df["Ax"]
    df["A_lateral"] = df["Az"]
    df["A_lateral_maneuver"] = s_lat * df["Az"]
    df["A_vertical"] = df["Ay"]

    df["A_horizontal"] = np.sqrt(df["Ax"] ** 2 + df["Az"] ** 2)
    df["A_total"] = np.sqrt(df["Ax"] ** 2 + df["Ay"] ** 2 + df["Az"] ** 2)

    # ------------------------------------------------------------
    # Angular velocity and acceleration
    # ------------------------------------------------------------

    df["roll_rate"] = df["OMGx"]
    df["yaw_rate"] = df["OMGy"]
    df["pitch_rate"] = df["OMGz"]

    df["yaw_rate_maneuver"] = s_yaw * df["OMGy"]
    df["yaw_rate_maneuver_positive"] = positive_part(df["yaw_rate_maneuver"])
    df["yaw_rate_opposing"] = negative_part_magnitude(df["yaw_rate_maneuver"])

    df["roll_rate_abs"] = np.abs(df["OMGx"])
    df["yaw_rate_abs"] = np.abs(df["OMGy"])
    df["pitch_rate_abs"] = np.abs(df["OMGz"])

    df["roll_angular_accel"] = df["AAx"]
    df["yaw_angular_accel"] = df["AAy"]
    df["pitch_angular_accel"] = df["AAz"]
    df["yaw_angular_accel_maneuver"] = s_yaw * df["AAy"]

    df["angular_velocity_mag"] = np.sqrt(
        df["OMGx"] ** 2 + df["OMGy"] ** 2 + df["OMGz"] ** 2
    )

    df["angular_accel_mag"] = np.sqrt(
        df["AAx"] ** 2 + df["AAy"] ** 2 + df["AAz"] ** 2
    )

    df["roll_to_yaw_rate_ratio"] = safe_divide(
        df["roll_rate_abs"],
        df["yaw_rate_abs"],
        eps=eps,
    )

    df["pitch_to_yaw_rate_ratio"] = safe_divide(
        df["pitch_rate_abs"],
        df["yaw_rate_abs"],
        eps=eps,
    )

    # ------------------------------------------------------------
    # COM displacement
    # ------------------------------------------------------------

    if not df.empty:
        df["dCx"] = df["Cx"] - df["Cx"].iloc[0]
        df["dCy"] = df["Cy"] - df["Cy"].iloc[0]
        df["dCz"] = df["Cz"] - df["Cz"].iloc[0]

        df["forward_displacement"] = df["dCx"]
        df["vertical_displacement"] = df["dCy"]
        df["lateral_displacement"] = df["dCz"]
        df["lateral_displacement_maneuver"] = s_lat * df["dCz"]
    else:
        df["dCx"] = []
        df["dCy"] = []
        df["dCz"] = []
        df["forward_displacement"] = []
        df["vertical_displacement"] = []
        df["lateral_displacement"] = []
        df["lateral_displacement_maneuver"] = []

    # ------------------------------------------------------------
    # Yaw angle by integrating yaw rate
    # ------------------------------------------------------------

    t = df["time"].to_numpy(dtype=float)

    df["yaw_angle"] = _cumulative_trapezoid(
        df["yaw_rate"].to_numpy(dtype=float),
        t,
    )

    df["yaw_angle_maneuver"] = _cumulative_trapezoid(
        df["yaw_rate_maneuver"].to_numpy(dtype=float),
        t,
    )

    df["yaw_angle_deg"] = np.rad2deg(df["yaw_angle"])
    df["yaw_angle_maneuver_deg"] = np.rad2deg(df["yaw_angle_maneuver"])

    # ------------------------------------------------------------
    # Drift angle and heading angle
    # ------------------------------------------------------------

    df["drift_angle"] = np.arctan2(df["Uz"], df["Ux"])
    df["drift_angle_maneuver"] = np.arctan2(
        df["U_lateral_maneuver"],
        df["U_forward"],
    )

    df["drift_angle_deg"] = np.rad2deg(df["drift_angle"])
    df["drift_angle_maneuver_deg"] = np.rad2deg(df["drift_angle_maneuver"])

    # Trajectory heading estimated from velocity in x-z plane.
    heading = np.arctan2(df["Uz"].to_numpy(dtype=float), df["Ux"].to_numpy(dtype=float))
    heading_unwrapped = np.unwrap(heading)

    heading_maneuver = np.arctan2(
        df["U_lateral_maneuver"].to_numpy(dtype=float),
        df["U_forward"].to_numpy(dtype=float),
    )
    heading_maneuver_unwrapped = np.unwrap(heading_maneuver)

    if len(df) > 0:
        df["trajectory_heading"] = heading_unwrapped
        df["trajectory_heading_change"] = heading_unwrapped - heading_unwrapped[0]

        df["trajectory_heading_maneuver"] = heading_maneuver_unwrapped
        df["trajectory_heading_maneuver_change"] = (
            heading_maneuver_unwrapped - heading_maneuver_unwrapped[0]
        )
    else:
        df["trajectory_heading"] = []
        df["trajectory_heading_change"] = []
        df["trajectory_heading_maneuver"] = []
        df["trajectory_heading_maneuver_change"] = []

    df["trajectory_heading_deg"] = np.rad2deg(df["trajectory_heading"])
    df["trajectory_heading_change_deg"] = np.rad2deg(
        df["trajectory_heading_change"]
    )
    df["trajectory_heading_maneuver_deg"] = np.rad2deg(
        df["trajectory_heading_maneuver"]
    )
    df["trajectory_heading_maneuver_change_deg"] = np.rad2deg(
        df["trajectory_heading_maneuver_change"]
    )

    # ------------------------------------------------------------
    # Path length
    # ------------------------------------------------------------

    if len(df) > 1:
        dx = np.diff(df["Cx"].to_numpy(dtype=float))
        dy = np.diff(df["Cy"].to_numpy(dtype=float))
        dz = np.diff(df["Cz"].to_numpy(dtype=float))

        ds_total = np.sqrt(dx**2 + dy**2 + dz**2)
        ds_horizontal = np.sqrt(dx**2 + dz**2)

        df["path_length_total"] = np.concatenate(([0.0], np.cumsum(ds_total)))
        df["path_length_horizontal"] = np.concatenate(
            ([0.0], np.cumsum(ds_horizontal))
        )
    else:
        df["path_length_total"] = 0.0
        df["path_length_horizontal"] = 0.0

    df["path_efficiency"] = safe_divide(
        df["forward_displacement"],
        df["path_length_total"],
        eps=eps,
    )

    df["horizontal_path_efficiency"] = safe_divide(
        df["forward_displacement"],
        df["path_length_horizontal"],
        eps=eps,
    )

    # ------------------------------------------------------------
    # Curvature and turning radius in horizontal x-z plane
    # ------------------------------------------------------------

    numerator = df["Ux"] * df["Az"] - df["Uz"] * df["Ax"]
    denominator = (df["Ux"] ** 2 + df["Uz"] ** 2) ** 1.5

    df["curvature_signed_xz"] = safe_divide(
        numerator,
        denominator,
        eps=eps,
    )

    df["curvature_abs_xz"] = np.abs(df["curvature_signed_xz"])

    df["turning_radius"] = safe_divide(
        1.0,
        df["curvature_abs_xz"],
        eps=eps,
    )

    if body_length is not None:
        if body_length <= 0.0:
            raise ValueError("body_length must be positive.")
        df["turning_radius_over_L"] = df["turning_radius"] / body_length

    # Alternative yaw-rate-based turning radius.
    df["turning_radius_yaw_rate"] = safe_divide(
        df["U_horizontal"],
        np.abs(df["OMGy"]),
        eps=eps,
    )

    if body_length is not None:
        df["turning_radius_yaw_rate_over_L"] = (
            df["turning_radius_yaw_rate"] / body_length
        )

    # ------------------------------------------------------------
    # Centripetal acceleration estimates
    # ------------------------------------------------------------

    df["centripetal_accel_yaw_rate"] = df["U_horizontal"] * np.abs(df["OMGy"])

    df["centripetal_accel_curvature"] = (
        df["U_horizontal"] ** 2 * df["curvature_abs_xz"]
    )

    # ------------------------------------------------------------
    # Turn compactness
    # ------------------------------------------------------------

    df["yaw_angle_per_path_length"] = safe_divide(
        df["yaw_angle_maneuver"],
        df["path_length_total"],
        eps=eps,
    )

    df["yaw_angle_per_forward_distance"] = safe_divide(
        df["yaw_angle_maneuver"],
        df["forward_displacement"],
        eps=eps,
    )

    return df


# ---------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------


def summarize_kinematic_metrics(
    df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
    time_col: str = "time",
) -> pd.DataFrame:
    """
    Create a compact summary of kinematic maneuvering metrics.

    Parameters
    ----------
    df:
        Kinematics dataframe with metrics already added using
        add_kinematic_maneuver_metrics().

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
        raise ValueError("Cannot summarize an empty kinematics dataframe.")

    work = _select_cycle_window(
        df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    if work.empty:
        raise ValueError("No kinematics data available inside selected cycle window.")

    summary: dict[str, float | int | str] = {
        "source": "kinematics",
        "n_rows": len(work),
        "time_min": float(work[time_col].min()) if time_col in work.columns else np.nan,
        "time_max": float(work[time_col].max()) if time_col in work.columns else np.nan,
        "cycle_min": float(work[cycle_col].min()) if cycle_col in work.columns else np.nan,
        "cycle_max": float(work[cycle_col].max()) if cycle_col in work.columns else np.nan,
    }

    mean_cols = [
        "U_forward",
        "U_lateral",
        "U_lateral_maneuver",
        "U_vertical",
        "U_horizontal",
        "U_total",
        "A_forward",
        "A_lateral",
        "A_lateral_maneuver",
        "A_vertical",
        "A_horizontal",
        "A_total",
        "roll_rate",
        "yaw_rate",
        "pitch_rate",
        "yaw_rate_maneuver",
        "yaw_rate_maneuver_positive",
        "yaw_rate_opposing",
        "roll_angular_accel",
        "yaw_angular_accel",
        "pitch_angular_accel",
        "yaw_angular_accel_maneuver",
        "roll_rate_abs",
        "yaw_rate_abs",
        "pitch_rate_abs",
        "angular_velocity_mag",
        "angular_accel_mag",
        "roll_to_yaw_rate_ratio",
        "pitch_to_yaw_rate_ratio",
        "drift_angle",
        "drift_angle_maneuver",
        "drift_angle_deg",
        "drift_angle_maneuver_deg",
        "curvature_signed_xz",
        "curvature_abs_xz",
        "turning_radius",
        "turning_radius_yaw_rate",
        "centripetal_accel_yaw_rate",
        "centripetal_accel_curvature",
        "path_efficiency",
        "horizontal_path_efficiency",
        "yaw_angle_per_path_length",
        "yaw_angle_per_forward_distance",
    ]

    optional_cols = [
        "turning_radius_over_L",
        "turning_radius_yaw_rate_over_L",
    ]

    mean_cols.extend(optional_cols)

    for col in mean_cols:
        if col in work.columns:
            summary[f"{col}_mean"] = float(work[col].mean())
            summary[f"{col}_rms"] = _rms(work[col])
            summary[f"{col}_min"] = float(work[col].min())
            summary[f"{col}_max"] = float(work[col].max())

    # Displacement and path metrics over selected window.
    first = work.iloc[0]
    last = work.iloc[-1]

    summary["forward_displacement_window"] = float(last["Cx"] - first["Cx"])
    summary["vertical_displacement_window"] = float(last["Cy"] - first["Cy"])
    summary["lateral_displacement_window"] = float(last["Cz"] - first["Cz"])

    if "lateral_displacement_maneuver" in work.columns:
        summary["lateral_displacement_maneuver_window"] = float(
            last["lateral_displacement_maneuver"]
            - first["lateral_displacement_maneuver"]
        )

    if "path_length_total" in work.columns:
        summary["path_length_total_window"] = float(
            last["path_length_total"] - first["path_length_total"]
        )

    if "path_length_horizontal" in work.columns:
        summary["path_length_horizontal_window"] = float(
            last["path_length_horizontal"] - first["path_length_horizontal"]
        )

    # Turn angle over selected window.
    if "yaw_angle" in work.columns:
        summary["yaw_angle_window"] = float(last["yaw_angle"] - first["yaw_angle"])
        summary["yaw_angle_window_deg"] = float(
            np.rad2deg(summary["yaw_angle_window"])
        )

    if "yaw_angle_maneuver" in work.columns:
        summary["yaw_angle_maneuver_window"] = float(
            last["yaw_angle_maneuver"] - first["yaw_angle_maneuver"]
        )
        summary["yaw_angle_maneuver_window_deg"] = float(
            np.rad2deg(summary["yaw_angle_maneuver_window"])
        )

    if "trajectory_heading_change" in work.columns:
        summary["trajectory_heading_change_window"] = float(
            last["trajectory_heading_change"] - first["trajectory_heading_change"]
        )
        summary["trajectory_heading_change_window_deg"] = float(
            np.rad2deg(summary["trajectory_heading_change_window"])
        )

    if "trajectory_heading_maneuver_change" in work.columns:
        summary["trajectory_heading_maneuver_change_window"] = float(
            last["trajectory_heading_maneuver_change"]
            - first["trajectory_heading_maneuver_change"]
        )
        summary["trajectory_heading_maneuver_change_window_deg"] = float(
            np.rad2deg(summary["trajectory_heading_maneuver_change_window"])
        )

    # Impulse-like integrals.
    integral_cols = [
        "U_forward",
        "U_lateral_maneuver",
        "U_vertical",
        "yaw_rate_maneuver",
        "yaw_rate_maneuver_positive",
        "yaw_rate_opposing",
        "A_lateral_maneuver",
    ]

    for col in integral_cols:
        if col in work.columns and time_col in work.columns and len(work) >= 2:
            summary[f"{col}_time_integral"] = _trapz(
                work[col].to_numpy(dtype=float),
                work[time_col].to_numpy(dtype=float),
            )

    # Global roll/yaw and pitch/yaw ratios using RMS values.
    if "roll_rate" in work.columns and "yaw_rate" in work.columns:
        summary["roll_to_yaw_rate_rms_ratio_global"] = float(
            safe_divide(
                _rms(work["roll_rate"]),
                _rms(work["yaw_rate"]),
            )
        )

    if "pitch_rate" in work.columns and "yaw_rate" in work.columns:
        summary["pitch_to_yaw_rate_rms_ratio_global"] = float(
            safe_divide(
                _rms(work["pitch_rate"]),
                _rms(work["yaw_rate"]),
            )
        )

    # Turning compactness over selected window.
    if (
        "yaw_angle_maneuver_window" in summary
        and "path_length_total_window" in summary
    ):
        summary["turn_angle_per_path_length_window"] = float(
            safe_divide(
                summary["yaw_angle_maneuver_window"],
                summary["path_length_total_window"],
            )
        )

    if (
        "yaw_angle_maneuver_window" in summary
        and "forward_displacement_window" in summary
    ):
        summary["turn_angle_per_forward_distance_window"] = float(
            safe_divide(
                summary["yaw_angle_maneuver_window"],
                summary["forward_displacement_window"],
            )
        )

    return pd.DataFrame([summary])


# ---------------------------------------------------------------------
# Vehicle-style threshold metrics
# ---------------------------------------------------------------------


def metrics_at_yaw_angle_thresholds(
    df: pd.DataFrame,
    thresholds_deg: list[float] | tuple[float, ...] = (5.0, 10.0, 20.0, 30.0),
    yaw_angle_col: str = "yaw_angle_maneuver",
) -> pd.DataFrame:
    """
    Compute advance and transfer-like metrics at yaw-angle thresholds.

    Parameters
    ----------
    df:
        Kinematics dataframe with yaw_angle_maneuver and displacement columns.

    thresholds_deg:
        Yaw-angle thresholds in degrees.

    yaw_angle_col:
        Column containing maneuver-aligned yaw angle in radians.

    Returns
    -------
    pandas.DataFrame
        One row per threshold.

    Notes
    -----
    This is inspired by vehicle/ship maneuvering metrics such as advance and
    transfer. For each yaw-angle threshold, this function records the first time
    the maneuver-aligned yaw angle reaches that threshold.
    """

    _require_columns(
        df,
        [
            "time",
            yaw_angle_col,
            "forward_displacement",
            "lateral_displacement_maneuver",
        ],
    )

    rows: list[dict[str, float | bool]] = []

    yaw_deg = np.rad2deg(df[yaw_angle_col].to_numpy(dtype=float))

    for threshold in thresholds_deg:
        mask = yaw_deg >= threshold

        if not np.any(mask):
            rows.append(
                {
                    "threshold_deg": float(threshold),
                    "reached": False,
                    "time_at_threshold": np.nan,
                    "cycle_at_threshold": np.nan,
                    "advance_at_threshold": np.nan,
                    "transfer_at_threshold": np.nan,
                    "path_length_at_threshold": np.nan,
                }
            )
            continue

        idx = int(np.argmax(mask))
        row = df.iloc[idx]

        rows.append(
            {
                "threshold_deg": float(threshold),
                "reached": True,
                "time_at_threshold": float(row["time"]),
                "cycle_at_threshold": float(row["cycle"]) if "cycle" in df.columns else np.nan,
                "advance_at_threshold": float(row["forward_displacement"]),
                "transfer_at_threshold": float(row["lateral_displacement_maneuver"]),
                "path_length_at_threshold": float(row["path_length_total"])
                if "path_length_total" in df.columns
                else np.nan,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Cycle-averaged kinematic metrics
# ---------------------------------------------------------------------


def cycle_average_kinematic_metrics(
    df: pd.DataFrame,
    cycle_index_col: str = "cycle_index",
) -> pd.DataFrame:
    """
    Compute cycle-averaged kinematic metrics.

    Parameters
    ----------
    df:
        Kinematics dataframe with cycle_index column.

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
# Phase-averaged kinematic metrics
# ---------------------------------------------------------------------


def phase_average_kinematic_metrics(
    df: pd.DataFrame,
    phase_bin_col: str = "phase_bin",
    phase_bin_center_col: str = "phase_bin_center",
) -> pd.DataFrame:
    """
    Compute phase-averaged kinematic metrics.

    The dataframe should already contain phase-bin columns from phase_utils.py.

    Parameters
    ----------
    df:
        Kinematics dataframe.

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


# ---------------------------------------------------------------------
# Study-level helper
# ---------------------------------------------------------------------


def add_speed_retention_to_summary(
    summary_df: pd.DataFrame,
    reference_case_id: str,
    case_col: str = "case_id",
    speed_col: str = "U_forward_mean",
) -> pd.DataFrame:
    """
    Add speed-retention values to a study-level summary table.

    Parameters
    ----------
    summary_df:
        Summary dataframe containing one row per case.

    reference_case_id:
        Baseline case ID, such as 'asym_inline' or 'ctrl_inline'.

    case_col:
        Column containing case IDs.

    speed_col:
        Column containing mean forward speed.

    Returns
    -------
    pandas.DataFrame
        Copy of summary_df with added speed_retention column.
    """

    _require_columns(summary_df, [case_col, speed_col])

    out = summary_df.copy()

    ref_rows = out.loc[out[case_col] == reference_case_id]

    if ref_rows.empty:
        raise ValueError(
            f"Reference case '{reference_case_id}' not found in summary dataframe."
        )

    ref_speed = float(ref_rows[speed_col].iloc[0])

    out["speed_retention"] = safe_divide(
        out[speed_col].to_numpy(dtype=float),
        ref_speed,
    )

    out["speed_loss_fraction"] = 1.0 - out["speed_retention"]

    return out

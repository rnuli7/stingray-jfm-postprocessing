"""
turning_metrics.py

Vehicle/AUV-style turning and maneuverability metrics for the stingray JFM
post-processing project.

This module assumes the kinematics dataframe has already been:

    1. read from KINEMATICS.TXT
    2. transformed to paper coordinates
    3. assigned cycle and phase columns

Paper-coordinate convention:
    +x = forward swimming direction
    +y = vertical direction
    +z = lateral maneuvering direction

Current maneuvering convention:
    lateral_direction_sign = +1
    yaw_direction_sign = -1

Main metrics:
    - turning radius
    - non-dimensional turning radius
    - advance
    - transfer
    - tactical-diameter proxy
    - drift/sideslip angle
    - speed loss / speed retention
    - turn angle per distance
    - path efficiency
    - threshold-based maneuvering metrics
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------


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


def positive_part(x: pd.Series | np.ndarray | float):
    """
    Return the positive part of a quantity.
    """
    return 0.5 * (x + np.abs(x))


def negative_part_magnitude(x: pd.Series | np.ndarray | float):
    """
    Return the magnitude of the negative part of a quantity.
    """
    return 0.5 * (-x + np.abs(x))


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
    """

    if len(y) < 2:
        return 0.0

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


def _interpolate_row_at_threshold(
    df: pd.DataFrame,
    value_col: str,
    threshold: float,
) -> tuple[bool, dict[str, float]]:
    """
    Interpolate dataframe values at the first crossing of a threshold.

    This assumes threshold is crossed when value_col first becomes >= threshold.

    Returns
    -------
    reached:
        True if threshold was reached.

    values:
        Dictionary of interpolated numeric values at the crossing.
    """

    _require_columns(df, [value_col])

    if df.empty:
        return False, {}

    values = df[value_col].to_numpy(dtype=float)
    mask = values >= threshold

    if not np.any(mask):
        return False, {}

    idx = int(np.argmax(mask))

    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)

    # If the first row already exceeds the threshold, return that row.
    if idx == 0:
        row = df.iloc[0]
        return True, {col: float(row[col]) for col in numeric_cols}

    prev_row = df.iloc[idx - 1]
    curr_row = df.iloc[idx]

    v0 = float(prev_row[value_col])
    v1 = float(curr_row[value_col])

    if np.isclose(v1, v0):
        alpha = 0.0
    else:
        alpha = (threshold - v0) / (v1 - v0)

    alpha = float(np.clip(alpha, 0.0, 1.0))

    interpolated: dict[str, float] = {}

    for col in numeric_cols:
        y0 = float(prev_row[col])
        y1 = float(curr_row[col])
        interpolated[col] = y0 + alpha * (y1 - y0)

    return True, interpolated


# ---------------------------------------------------------------------
# Instantaneous vehicle-style turning metrics
# ---------------------------------------------------------------------


def add_vehicle_turning_metrics(
    df: pd.DataFrame,
    lateral_direction_sign: int = 1,
    yaw_direction_sign: int = -1,
    body_length: float | None = None,
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add vehicle/AUV-style turning metrics to a kinematics dataframe.

    Parameters
    ----------
    df:
        Kinematics dataframe after coordinate transform.

    lateral_direction_sign:
        Intended lateral maneuvering direction.

        For your current paper coordinates:
            lateral_direction_sign = +1

    yaw_direction_sign:
        Intended yaw direction.

        For clockwise yaw about vertical y:
            yaw_direction_sign = -1

    body_length:
        Optional body length used to compute non-dimensional turning metrics.

    eps:
        Small value used to avoid division by zero.

    Required columns
    ----------------
    time, Cx, Cy, Cz, Ux, Uy, Uz, Ax, Az, OMGy

    Added columns
    -------------
    U_forward
    U_lateral_maneuver
    U_horizontal
    U_total

    yaw_rate
    yaw_rate_maneuver
    yaw_angle
    yaw_angle_maneuver

    drift_angle
    drift_angle_maneuver

    path_length_horizontal
    path_length_total

    curvature_signed_xz
    curvature_abs_xz
    turning_radius_curvature
    turning_radius_yaw_rate

    turning_diameter_proxy_curvature
    turning_diameter_proxy_yaw_rate

    advance
    transfer
    path_efficiency
    turn_angle_per_forward_distance
    turn_angle_per_path_length
    """

    if lateral_direction_sign not in (-1, 1):
        raise ValueError("lateral_direction_sign must be either +1 or -1.")

    if yaw_direction_sign not in (-1, 1):
        raise ValueError("yaw_direction_sign must be either +1 or -1.")

    _require_columns(
        df,
        [
            "time",
            "Cx",
            "Cy",
            "Cz",
            "Ux",
            "Uy",
            "Uz",
            "Ax",
            "Az",
            "OMGy",
        ],
    )

    df = df.copy()

    s_lat = lateral_direction_sign
    s_yaw = yaw_direction_sign

    # ------------------------------------------------------------
    # Velocity components
    # ------------------------------------------------------------

    df["U_forward"] = df["Ux"]
    df["U_lateral"] = df["Uz"]
    df["U_lateral_maneuver"] = s_lat * df["Uz"]
    df["U_vertical"] = df["Uy"]

    df["U_horizontal"] = np.sqrt(df["Ux"] ** 2 + df["Uz"] ** 2)
    df["U_total"] = np.sqrt(df["Ux"] ** 2 + df["Uy"] ** 2 + df["Uz"] ** 2)

    # ------------------------------------------------------------
    # Yaw rate and yaw angle
    # ------------------------------------------------------------

    df["yaw_rate"] = df["OMGy"]
    df["yaw_rate_maneuver"] = s_yaw * df["OMGy"]
    df["yaw_rate_maneuver_positive"] = positive_part(df["yaw_rate_maneuver"])
    df["yaw_rate_opposing"] = negative_part_magnitude(df["yaw_rate_maneuver"])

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
    # Drift / sideslip angle
    # ------------------------------------------------------------

    df["drift_angle"] = np.arctan2(df["Uz"], df["Ux"])
    df["drift_angle_maneuver"] = np.arctan2(
        df["U_lateral_maneuver"],
        df["U_forward"],
    )

    df["drift_angle_deg"] = np.rad2deg(df["drift_angle"])
    df["drift_angle_maneuver_deg"] = np.rad2deg(df["drift_angle_maneuver"])

    # ------------------------------------------------------------
    # Displacements, advance, transfer
    # ------------------------------------------------------------

    if not df.empty:
        df["dCx"] = df["Cx"] - df["Cx"].iloc[0]
        df["dCy"] = df["Cy"] - df["Cy"].iloc[0]
        df["dCz"] = df["Cz"] - df["Cz"].iloc[0]
    else:
        df["dCx"] = []
        df["dCy"] = []
        df["dCz"] = []

    df["advance"] = df["dCx"]
    df["transfer"] = s_lat * df["dCz"]
    df["vertical_excursion"] = df["dCy"]

    # ------------------------------------------------------------
    # Path length
    # ------------------------------------------------------------

    if len(df) > 1:
        dx = np.diff(df["Cx"].to_numpy(dtype=float))
        dy = np.diff(df["Cy"].to_numpy(dtype=float))
        dz = np.diff(df["Cz"].to_numpy(dtype=float))

        ds_horizontal = np.sqrt(dx**2 + dz**2)
        ds_total = np.sqrt(dx**2 + dy**2 + dz**2)

        df["path_length_horizontal"] = np.concatenate(
            ([0.0], np.cumsum(ds_horizontal))
        )
        df["path_length_total"] = np.concatenate(([0.0], np.cumsum(ds_total)))
    else:
        df["path_length_horizontal"] = 0.0
        df["path_length_total"] = 0.0

    df["path_efficiency_horizontal"] = safe_divide(
        df["advance"],
        df["path_length_horizontal"],
        eps=eps,
    )

    df["path_efficiency_total"] = safe_divide(
        df["advance"],
        df["path_length_total"],
        eps=eps,
    )

    # ------------------------------------------------------------
    # Curvature and turning radius
    # ------------------------------------------------------------

    # Horizontal-plane curvature:
    # kappa = (x_dot z_ddot - z_dot x_ddot) / (x_dot^2 + z_dot^2)^(3/2)
    numerator = df["Ux"] * df["Az"] - df["Uz"] * df["Ax"]
    denominator = (df["Ux"] ** 2 + df["Uz"] ** 2) ** 1.5

    df["curvature_signed_xz"] = safe_divide(
        numerator,
        denominator,
        eps=eps,
    )

    df["curvature_abs_xz"] = np.abs(df["curvature_signed_xz"])

    df["turning_radius_curvature"] = safe_divide(
        1.0,
        df["curvature_abs_xz"],
        eps=eps,
    )

    # Alternative vehicle-style turning radius using horizontal speed and yaw rate.
    df["turning_radius_yaw_rate"] = safe_divide(
        df["U_horizontal"],
        np.abs(df["yaw_rate"]),
        eps=eps,
    )

    # Diameter-like proxy. Traditional tactical diameter requires a large turn,
    # so this is only a compactness proxy for shorter maneuvers.
    df["turning_diameter_proxy_curvature"] = 2.0 * df["turning_radius_curvature"]
    df["turning_diameter_proxy_yaw_rate"] = 2.0 * df["turning_radius_yaw_rate"]

    if body_length is not None:
        if body_length <= 0.0:
            raise ValueError("body_length must be positive.")

        df["turning_radius_curvature_over_L"] = (
            df["turning_radius_curvature"] / body_length
        )
        df["turning_radius_yaw_rate_over_L"] = (
            df["turning_radius_yaw_rate"] / body_length
        )
        df["turning_diameter_proxy_curvature_over_L"] = (
            df["turning_diameter_proxy_curvature"] / body_length
        )
        df["turning_diameter_proxy_yaw_rate_over_L"] = (
            df["turning_diameter_proxy_yaw_rate"] / body_length
        )
        df["advance_over_L"] = df["advance"] / body_length
        df["transfer_over_L"] = df["transfer"] / body_length
        df["path_length_horizontal_over_L"] = (
            df["path_length_horizontal"] / body_length
        )
        df["path_length_total_over_L"] = df["path_length_total"] / body_length

    # ------------------------------------------------------------
    # Turn compactness
    # ------------------------------------------------------------

    df["turn_angle_per_forward_distance"] = safe_divide(
        df["yaw_angle_maneuver"],
        df["advance"],
        eps=eps,
    )

    df["turn_angle_per_horizontal_path_length"] = safe_divide(
        df["yaw_angle_maneuver"],
        df["path_length_horizontal"],
        eps=eps,
    )

    df["turn_angle_per_total_path_length"] = safe_divide(
        df["yaw_angle_maneuver"],
        df["path_length_total"],
        eps=eps,
    )

    # ------------------------------------------------------------
    # Centripetal acceleration estimates
    # ------------------------------------------------------------

    df["centripetal_accel_yaw_rate"] = (
        df["U_horizontal"] * np.abs(df["yaw_rate"])
    )

    df["centripetal_accel_curvature"] = (
        df["U_horizontal"] ** 2 * df["curvature_abs_xz"]
    )

    return df


# ---------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------


def summarize_turning_metrics(
    df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
    time_col: str = "time",
) -> pd.DataFrame:
    """
    Summarize vehicle/AUV-style turning metrics over a selected cycle window.

    Parameters
    ----------
    df:
        Dataframe with turning metrics already added.

    start_cycle, end_cycle:
        Optional analysis window in cycles.

    Returns
    -------
    pandas.DataFrame
        One-row summary table.
    """

    if df.empty:
        raise ValueError("Cannot summarize an empty turning dataframe.")

    work = _select_cycle_window(
        df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    if work.empty:
        raise ValueError("No turning data available inside selected cycle window.")

    first = work.iloc[0]
    last = work.iloc[-1]

    summary: dict[str, float | int | str] = {
        "source": "turning",
        "n_rows": len(work),
        "time_min": float(work[time_col].min()) if time_col in work.columns else np.nan,
        "time_max": float(work[time_col].max()) if time_col in work.columns else np.nan,
        "cycle_min": float(work[cycle_col].min()) if cycle_col in work.columns else np.nan,
        "cycle_max": float(work[cycle_col].max()) if cycle_col in work.columns else np.nan,
    }

    mean_cols = [
        "U_forward",
        "U_lateral_maneuver",
        "U_horizontal",
        "U_total",
        "yaw_rate",
        "yaw_rate_maneuver",
        "yaw_rate_maneuver_positive",
        "yaw_rate_opposing",
        "drift_angle_maneuver",
        "drift_angle_maneuver_deg",
        "curvature_signed_xz",
        "curvature_abs_xz",
        "turning_radius_curvature",
        "turning_radius_yaw_rate",
        "turning_diameter_proxy_curvature",
        "turning_diameter_proxy_yaw_rate",
        "path_efficiency_horizontal",
        "path_efficiency_total",
        "turn_angle_per_forward_distance",
        "turn_angle_per_horizontal_path_length",
        "turn_angle_per_total_path_length",
        "centripetal_accel_yaw_rate",
        "centripetal_accel_curvature",
    ]

    optional_cols = [
        "turning_radius_curvature_over_L",
        "turning_radius_yaw_rate_over_L",
        "turning_diameter_proxy_curvature_over_L",
        "turning_diameter_proxy_yaw_rate_over_L",
        "advance_over_L",
        "transfer_over_L",
        "path_length_horizontal_over_L",
        "path_length_total_over_L",
    ]

    mean_cols.extend(optional_cols)

    for col in mean_cols:
        if col in work.columns:
            summary[f"{col}_mean"] = float(work[col].mean())
            summary[f"{col}_rms"] = _rms(work[col])
            summary[f"{col}_min"] = float(work[col].min())
            summary[f"{col}_max"] = float(work[col].max())

    # Window-integrated/displacement metrics.
    if "advance" in work.columns:
        summary["advance_window"] = float(last["advance"] - first["advance"])

    if "transfer" in work.columns:
        summary["transfer_window"] = float(last["transfer"] - first["transfer"])

    if "vertical_excursion" in work.columns:
        summary["vertical_excursion_window"] = float(
            last["vertical_excursion"] - first["vertical_excursion"]
        )

    if "path_length_horizontal" in work.columns:
        summary["path_length_horizontal_window"] = float(
            last["path_length_horizontal"] - first["path_length_horizontal"]
        )

    if "path_length_total" in work.columns:
        summary["path_length_total_window"] = float(
            last["path_length_total"] - first["path_length_total"]
        )

    if "yaw_angle_maneuver" in work.columns:
        summary["turn_angle_window"] = float(
            last["yaw_angle_maneuver"] - first["yaw_angle_maneuver"]
        )
        summary["turn_angle_window_deg"] = float(
            np.rad2deg(summary["turn_angle_window"])
        )

    if "yaw_angle" in work.columns:
        summary["signed_yaw_angle_window"] = float(
            last["yaw_angle"] - first["yaw_angle"]
        )
        summary["signed_yaw_angle_window_deg"] = float(
            np.rad2deg(summary["signed_yaw_angle_window"])
        )

    # Compactness over the selected window.
    if "turn_angle_window" in summary and "advance_window" in summary:
        summary["turn_angle_per_advance_window"] = float(
            safe_divide(
                summary["turn_angle_window"],
                summary["advance_window"],
            )
        )

    if "turn_angle_window" in summary and "path_length_horizontal_window" in summary:
        summary["turn_angle_per_horizontal_path_window"] = float(
            safe_divide(
                summary["turn_angle_window"],
                summary["path_length_horizontal_window"],
            )
        )

    if "turn_angle_window" in summary and "path_length_total_window" in summary:
        summary["turn_angle_per_total_path_window"] = float(
            safe_divide(
                summary["turn_angle_window"],
                summary["path_length_total_window"],
            )
        )

    # Integrals over time.
    integral_cols = [
        "U_forward",
        "U_lateral_maneuver",
        "yaw_rate_maneuver",
        "yaw_rate_maneuver_positive",
        "yaw_rate_opposing",
        "centripetal_accel_yaw_rate",
        "centripetal_accel_curvature",
    ]

    for col in integral_cols:
        if col in work.columns and time_col in work.columns:
            summary[f"{col}_time_integral"] = _trapz(
                work[col].to_numpy(dtype=float),
                work[time_col].to_numpy(dtype=float),
            )

    return pd.DataFrame([summary])


# ---------------------------------------------------------------------
# Threshold-based advance/transfer metrics
# ---------------------------------------------------------------------


def compute_turning_threshold_metrics(
    df: pd.DataFrame,
    thresholds_deg: list[float] | tuple[float, ...] = (5.0, 10.0, 20.0, 30.0),
    yaw_angle_col: str = "yaw_angle_maneuver",
) -> pd.DataFrame:
    """
    Compute advance/transfer metrics at selected yaw-angle thresholds.

    Parameters
    ----------
    df:
        Dataframe with turning metrics already added.

    thresholds_deg:
        Maneuver-aligned yaw-angle thresholds in degrees.

    yaw_angle_col:
        Column containing maneuver-aligned yaw angle in radians.

    Returns
    -------
    pandas.DataFrame
        One row per yaw-angle threshold.

    Output columns
    --------------
    threshold_deg
    threshold_rad
    reached
    time_at_threshold
    cycle_at_threshold
    advance_at_threshold
    transfer_at_threshold
    path_length_horizontal_at_threshold
    path_length_total_at_threshold
    drift_angle_maneuver_deg_at_threshold
    U_forward_at_threshold
    U_horizontal_at_threshold
    yaw_rate_maneuver_at_threshold
    turning_radius_curvature_at_threshold
    turning_radius_yaw_rate_at_threshold
    """

    _require_columns(df, [yaw_angle_col])

    rows: list[dict[str, float | bool]] = []

    for threshold_deg in thresholds_deg:
        threshold_rad = float(np.deg2rad(threshold_deg))

        reached, values = _interpolate_row_at_threshold(
            df,
            value_col=yaw_angle_col,
            threshold=threshold_rad,
        )

        if not reached:
            rows.append(
                {
                    "threshold_deg": float(threshold_deg),
                    "threshold_rad": threshold_rad,
                    "reached": False,
                    "time_at_threshold": np.nan,
                    "cycle_at_threshold": np.nan,
                    "advance_at_threshold": np.nan,
                    "transfer_at_threshold": np.nan,
                    "path_length_horizontal_at_threshold": np.nan,
                    "path_length_total_at_threshold": np.nan,
                    "drift_angle_maneuver_deg_at_threshold": np.nan,
                    "U_forward_at_threshold": np.nan,
                    "U_horizontal_at_threshold": np.nan,
                    "yaw_rate_maneuver_at_threshold": np.nan,
                    "turning_radius_curvature_at_threshold": np.nan,
                    "turning_radius_yaw_rate_at_threshold": np.nan,
                }
            )
            continue

        rows.append(
            {
                "threshold_deg": float(threshold_deg),
                "threshold_rad": threshold_rad,
                "reached": True,
                "time_at_threshold": values.get("time", np.nan),
                "cycle_at_threshold": values.get("cycle", np.nan),
                "advance_at_threshold": values.get("advance", np.nan),
                "transfer_at_threshold": values.get("transfer", np.nan),
                "path_length_horizontal_at_threshold": values.get(
                    "path_length_horizontal",
                    np.nan,
                ),
                "path_length_total_at_threshold": values.get(
                    "path_length_total",
                    np.nan,
                ),
                "drift_angle_maneuver_deg_at_threshold": values.get(
                    "drift_angle_maneuver_deg",
                    np.nan,
                ),
                "U_forward_at_threshold": values.get("U_forward", np.nan),
                "U_horizontal_at_threshold": values.get("U_horizontal", np.nan),
                "yaw_rate_maneuver_at_threshold": values.get(
                    "yaw_rate_maneuver",
                    np.nan,
                ),
                "turning_radius_curvature_at_threshold": values.get(
                    "turning_radius_curvature",
                    np.nan,
                ),
                "turning_radius_yaw_rate_at_threshold": values.get(
                    "turning_radius_yaw_rate",
                    np.nan,
                ),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Study-level comparison helpers
# ---------------------------------------------------------------------


def add_speed_retention_metrics(
    summary_df: pd.DataFrame,
    reference_case_id: str,
    case_col: str = "case_id",
    speed_col: str = "U_forward_mean",
) -> pd.DataFrame:
    """
    Add speed retention and speed loss relative to a reference case.

    Parameters
    ----------
    summary_df:
        One-row-per-case summary dataframe.

    reference_case_id:
        Baseline case ID, such as 'asym_inline' or 'ctrl_inline'.

    case_col:
        Column containing case IDs.

    speed_col:
        Column containing the speed metric used for comparison.

    Returns
    -------
    pandas.DataFrame
        Copy of summary_df with:

            speed_retention
            speed_loss_fraction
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


def add_turning_effectiveness_metrics(
    summary_df: pd.DataFrame,
    reference_case_id: str | None = None,
    case_col: str = "case_id",
    speed_col: str = "U_forward_mean",
    yaw_col: str = "yaw_rate_maneuver_rms",
    turn_angle_col: str = "turn_angle_window",
    radius_col: str = "turning_radius_yaw_rate_mean",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add study-level turning effectiveness metrics.

    Parameters
    ----------
    summary_df:
        One-row-per-case summary dataframe.

    reference_case_id:
        Optional baseline case ID. If provided, speed-retention metrics are added.

    speed_col:
        Mean forward speed column.

    yaw_col:
        Yaw response column, usually yaw_rate_maneuver_rms.

    turn_angle_col:
        Turn angle over the analysis window.

    radius_col:
        Turning-radius column.

    Returns
    -------
    pandas.DataFrame
        Summary dataframe with extra effectiveness columns.
    """

    out = summary_df.copy()

    if reference_case_id is not None:
        out = add_speed_retention_metrics(
            out,
            reference_case_id=reference_case_id,
            case_col=case_col,
            speed_col=speed_col,
        )
    else:
        if speed_col in out.columns:
            out["speed_retention"] = np.nan
            out["speed_loss_fraction"] = np.nan

    if yaw_col in out.columns and speed_col in out.columns:
        out["yaw_response_with_speed"] = (
            out[yaw_col].to_numpy(dtype=float)
            * out[speed_col].to_numpy(dtype=float)
        )

    if yaw_col in out.columns and "speed_retention" in out.columns:
        out["yaw_response_with_speed_retention"] = (
            out[yaw_col].to_numpy(dtype=float)
            * out["speed_retention"].to_numpy(dtype=float)
        )

    if turn_angle_col in out.columns and speed_col in out.columns:
        out["turn_angle_times_speed"] = (
            out[turn_angle_col].to_numpy(dtype=float)
            * out[speed_col].to_numpy(dtype=float)
        )

    if radius_col in out.columns and yaw_col in out.columns:
        out["yaw_response_per_turning_radius"] = safe_divide(
            out[yaw_col].to_numpy(dtype=float),
            out[radius_col].to_numpy(dtype=float),
            eps=eps,
        )

    return out


# ---------------------------------------------------------------------
# Cycle and phase averaging
# ---------------------------------------------------------------------


def cycle_average_turning_metrics(
    df: pd.DataFrame,
    cycle_index_col: str = "cycle_index",
) -> pd.DataFrame:
    """
    Compute cycle-averaged turning metrics.

    Parameters
    ----------
    df:
        Dataframe with cycle_index column.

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


def phase_average_turning_metrics(
    df: pd.DataFrame,
    phase_bin_col: str = "phase_bin",
    phase_bin_center_col: str = "phase_bin_center",
) -> pd.DataFrame:
    """
    Compute phase-averaged turning metrics.

    The dataframe should already contain phase-bin columns from phase_utils.py.

    Parameters
    ----------
    df:
        Dataframe with turning metrics.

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
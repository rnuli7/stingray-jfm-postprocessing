"""
force_metrics.py

Force-derived metrics for the stingray JFM post-processing project.

This module assumes the input force dataframe has already been transformed
to the paper coordinate system, where:

    +x = forward swimming direction
    +y = vertical direction
    +z = lateral maneuvering direction

The module supports force data from:

    FORCE1.TXT       -> total swimmer force
    RIGHT_PEC_F.TXT  -> right pectoral fin force
    LEFT_PEC_F.TXT   -> left pectoral fin force

Expected force columns:

    Fpx, Fvx, Fx
    Fpy, Fvy, Fy
    Fpz, Fvz, Fz

where:

    Fp* = pressure contribution
    Fv* = viscous contribution
    F*  = total contribution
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
# Streamwise thrust and drag
# ---------------------------------------------------------------------


def add_streamwise_thrust_drag(
    df: pd.DataFrame,
    prefix: str = "",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add streamwise thrust and drag decomposition.

    Assumes:
        positive x = forward swimming direction

    Required columns:
        Fpx, Fvx, Fx

    Added columns:
        thrust_pressure
        thrust_viscous
        thrust_total

        drag_pressure
        drag_viscous
        drag_total

        thrust_pressure_fraction
        thrust_viscous_fraction

        drag_pressure_fraction
        drag_viscous_fraction

        streamwise_directionality
        net_streamwise_force_check
        net_streamwise_force_error

    Notes
    -----
    The thrust definition follows the paper formulation:

        thrust_pressure = positive_part(Fpx)
        thrust_viscous  = positive_part(Fvx)
        thrust_total    = thrust_pressure + thrust_viscous

    Drag is the magnitude of the streamwise force contribution opposing
    forward swimming:

        drag_pressure = positive_part(-Fpx)
        drag_viscous  = positive_part(-Fvx)
        drag_total    = drag_pressure + drag_viscous

    Therefore:

        Fx = thrust_total - drag_total
    """

    _require_columns(df, ["Fpx", "Fvx", "Fx"])

    df = df.copy()
    p = prefix

    df[f"{p}thrust_pressure"] = positive_part(df["Fpx"])
    df[f"{p}thrust_viscous"] = positive_part(df["Fvx"])
    df[f"{p}thrust_total"] = (
        df[f"{p}thrust_pressure"] + df[f"{p}thrust_viscous"]
    )

    df[f"{p}drag_pressure"] = negative_part_magnitude(df["Fpx"])
    df[f"{p}drag_viscous"] = negative_part_magnitude(df["Fvx"])
    df[f"{p}drag_total"] = (
        df[f"{p}drag_pressure"] + df[f"{p}drag_viscous"]
    )

    df[f"{p}thrust_pressure_fraction"] = safe_divide(
        df[f"{p}thrust_pressure"],
        df[f"{p}thrust_total"],
        eps=eps,
    )
    df[f"{p}thrust_viscous_fraction"] = safe_divide(
        df[f"{p}thrust_viscous"],
        df[f"{p}thrust_total"],
        eps=eps,
    )

    df[f"{p}drag_pressure_fraction"] = safe_divide(
        df[f"{p}drag_pressure"],
        df[f"{p}drag_total"],
        eps=eps,
    )
    df[f"{p}drag_viscous_fraction"] = safe_divide(
        df[f"{p}drag_viscous"],
        df[f"{p}drag_total"],
        eps=eps,
    )

    df[f"{p}streamwise_directionality"] = safe_divide(
        df[f"{p}thrust_total"],
        df[f"{p}thrust_total"] + df[f"{p}drag_total"],
        eps=eps,
    )

    df[f"{p}net_streamwise_force_check"] = (
        df[f"{p}thrust_total"] - df[f"{p}drag_total"]
    )

    df[f"{p}net_streamwise_force_error"] = (
        df[f"{p}net_streamwise_force_check"] - df["Fx"]
    )

    return df


# ---------------------------------------------------------------------
# Lateral maneuvering force
# ---------------------------------------------------------------------


def add_lateral_maneuver_force(
    df: pd.DataFrame,
    direction_sign: int = 1,
    prefix: str = "",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add lateral maneuvering-force decomposition.

    Assumes:
        z is the lateral axis in the paper coordinate system.

    Parameters
    ----------
    df:
        Force dataframe after coordinate transform.

    direction_sign:
        Desired maneuvering direction along z.

            +1 means positive-z maneuvering direction.
            -1 means negative-z maneuvering direction.

        For your current paper-coordinate setup, this should be +1.

    prefix:
        Optional prefix for added column names.

    eps:
        Small value used to avoid division by zero.

    Required columns:
        Fpz, Fvz, Fz

    Added columns:
        lateral_maneuver_pressure
        lateral_maneuver_viscous
        lateral_maneuver_total

        lateral_opposing_pressure
        lateral_opposing_viscous
        lateral_opposing_total

        lateral_maneuver_pressure_fraction
        lateral_maneuver_viscous_fraction

        lateral_opposing_pressure_fraction
        lateral_opposing_viscous_fraction

        lateral_directionality
        net_lateral_force_signed
        net_lateral_force_check
        net_lateral_force_error
    """

    if direction_sign not in (-1, 1):
        raise ValueError("direction_sign must be either +1 or -1.")

    _require_columns(df, ["Fpz", "Fvz", "Fz"])

    df = df.copy()

    p = prefix
    s = direction_sign

    df[f"{p}lateral_maneuver_pressure"] = positive_part(s * df["Fpz"])
    df[f"{p}lateral_maneuver_viscous"] = positive_part(s * df["Fvz"])
    df[f"{p}lateral_maneuver_total"] = (
        df[f"{p}lateral_maneuver_pressure"]
        + df[f"{p}lateral_maneuver_viscous"]
    )

    df[f"{p}lateral_opposing_pressure"] = negative_part_magnitude(s * df["Fpz"])
    df[f"{p}lateral_opposing_viscous"] = negative_part_magnitude(s * df["Fvz"])
    df[f"{p}lateral_opposing_total"] = (
        df[f"{p}lateral_opposing_pressure"]
        + df[f"{p}lateral_opposing_viscous"]
    )

    df[f"{p}lateral_maneuver_pressure_fraction"] = safe_divide(
        df[f"{p}lateral_maneuver_pressure"],
        df[f"{p}lateral_maneuver_total"],
        eps=eps,
    )
    df[f"{p}lateral_maneuver_viscous_fraction"] = safe_divide(
        df[f"{p}lateral_maneuver_viscous"],
        df[f"{p}lateral_maneuver_total"],
        eps=eps,
    )

    df[f"{p}lateral_opposing_pressure_fraction"] = safe_divide(
        df[f"{p}lateral_opposing_pressure"],
        df[f"{p}lateral_opposing_total"],
        eps=eps,
    )
    df[f"{p}lateral_opposing_viscous_fraction"] = safe_divide(
        df[f"{p}lateral_opposing_viscous"],
        df[f"{p}lateral_opposing_total"],
        eps=eps,
    )

    df[f"{p}lateral_directionality"] = safe_divide(
        df[f"{p}lateral_maneuver_total"],
        df[f"{p}lateral_maneuver_total"] + df[f"{p}lateral_opposing_total"],
        eps=eps,
    )

    # Positive means aligned with desired maneuvering direction.
    df[f"{p}net_lateral_force_signed"] = s * df["Fz"]

    df[f"{p}net_lateral_force_check"] = (
        df[f"{p}lateral_maneuver_total"]
        - df[f"{p}lateral_opposing_total"]
    )

    df[f"{p}net_lateral_force_error"] = (
        df[f"{p}net_lateral_force_check"]
        - df[f"{p}net_lateral_force_signed"]
    )

    return df


# ---------------------------------------------------------------------
# Combined force decomposition
# ---------------------------------------------------------------------


def add_force_decomposition_metrics(
    df: pd.DataFrame,
    lateral_direction_sign: int = 1,
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add streamwise and lateral force-decomposition metrics.

    Assumes dataframe is already in paper coordinates.

    Parameters
    ----------
    df:
        Force dataframe.

    lateral_direction_sign:
        Maneuvering direction in paper coordinates.
        For your current setup, use +1.

    eps:
        Small value used to avoid division by zero.

    Returns
    -------
    pandas.DataFrame
        Force dataframe with added metrics.
    """

    df = add_streamwise_thrust_drag(df, eps=eps)
    df = add_lateral_maneuver_force(
        df,
        direction_sign=lateral_direction_sign,
        eps=eps,
    )

    return df


def add_force_metrics_to_family(
    force_data: dict[str, pd.DataFrame],
    lateral_direction_sign: int = 1,
    eps: float = 1.0e-12,
) -> dict[str, pd.DataFrame]:
    """
    Add force metrics to every dataframe in a force-family dictionary.

    Parameters
    ----------
    force_data:
        Dictionary from io_txt.read_force_family_for_case().

        Expected keys may include:
            total
            right_pec
            left_pec

    lateral_direction_sign:
        Maneuvering direction in paper coordinates.

    eps:
        Small value used to avoid division by zero.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Dictionary with the same keys and metric-augmented dataframes.
    """

    out: dict[str, pd.DataFrame] = {}

    for source, df in force_data.items():
        work = add_force_decomposition_metrics(
            df,
            lateral_direction_sign=lateral_direction_sign,
            eps=eps,
        )

        if "source" not in work.columns:
            work["source"] = source

        out[source] = work

    return out


def combine_force_family(
    force_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Combine force-family dataframes into one dataframe.

    The combined dataframe keeps the source column:

        total
        right_pec
        left_pec
    """

    if len(force_data) == 0:
        raise ValueError("No force-family data provided.")

    frames: list[pd.DataFrame] = []

    for source, df in force_data.items():
        work = df.copy()

        if "source" not in work.columns:
            work["source"] = source

        frames.append(work)

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------
# Fin-wise force imbalance
# ---------------------------------------------------------------------


def compute_fin_force_imbalance(
    force_data: dict[str, pd.DataFrame],
    lateral_direction_sign: int = 1,
    merge_on: tuple[str, ...] = ("iteration", "time"),
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Compute right-left pectoral-fin force imbalance metrics.

    Parameters
    ----------
    force_data:
        Force-family dictionary containing at least:

            right_pec
            left_pec

        These dataframes may already have force metrics added. If not,
        this function adds them internally.

    lateral_direction_sign:
        Maneuvering direction in paper coordinates.

    merge_on:
        Columns used to merge right and left fin data.

    eps:
        Small value used for normalized imbalance metrics.

    Returns
    -------
    pandas.DataFrame
        Dataframe containing right-left imbalance metrics.

    Notes
    -----
    Imbalance is defined as:

        right_minus_left = right - left

    Normalized imbalance is defined as:

        (right - left) / (|right| + |left| + eps)

    This is useful for identifying which fin contributes more to thrust,
    drag, lateral maneuvering force, and lateral imbalance.
    """

    if "right_pec" not in force_data:
        raise KeyError("force_data must contain key 'right_pec'.")

    if "left_pec" not in force_data:
        raise KeyError("force_data must contain key 'left_pec'.")

    right = force_data["right_pec"].copy()
    left = force_data["left_pec"].copy()

    required_metric_cols = [
        "thrust_total",
        "drag_total",
        "lateral_maneuver_total",
        "lateral_opposing_total",
        "net_lateral_force_signed",
    ]

    if not all(col in right.columns for col in required_metric_cols):
        right = add_force_decomposition_metrics(
            right,
            lateral_direction_sign=lateral_direction_sign,
            eps=eps,
        )

    if not all(col in left.columns for col in required_metric_cols):
        left = add_force_decomposition_metrics(
            left,
            lateral_direction_sign=lateral_direction_sign,
            eps=eps,
        )

    for col in merge_on:
        if col not in right.columns:
            raise KeyError(f"Right-fin dataframe missing merge column '{col}'.")
        if col not in left.columns:
            raise KeyError(f"Left-fin dataframe missing merge column '{col}'.")

    right_cols = list(merge_on) + [
        "Fx",
        "Fy",
        "Fz",
        "Fpx",
        "Fvx",
        "Fpz",
        "Fvz",
        "thrust_pressure",
        "thrust_viscous",
        "thrust_total",
        "drag_pressure",
        "drag_viscous",
        "drag_total",
        "lateral_maneuver_pressure",
        "lateral_maneuver_viscous",
        "lateral_maneuver_total",
        "lateral_opposing_pressure",
        "lateral_opposing_viscous",
        "lateral_opposing_total",
        "net_lateral_force_signed",
    ]

    left_cols = right_cols.copy()

    right_small = right[right_cols].copy()
    left_small = left[left_cols].copy()

    merged = right_small.merge(
        left_small,
        on=list(merge_on),
        how="inner",
        suffixes=("_right", "_left"),
    )

    imbalance_quantities = [
        "Fx",
        "Fy",
        "Fz",
        "Fpx",
        "Fvx",
        "Fpz",
        "Fvz",
        "thrust_pressure",
        "thrust_viscous",
        "thrust_total",
        "drag_pressure",
        "drag_viscous",
        "drag_total",
        "lateral_maneuver_pressure",
        "lateral_maneuver_viscous",
        "lateral_maneuver_total",
        "lateral_opposing_pressure",
        "lateral_opposing_viscous",
        "lateral_opposing_total",
        "net_lateral_force_signed",
    ]

    for q in imbalance_quantities:
        r = merged[f"{q}_right"]
        l = merged[f"{q}_left"]

        merged[f"{q}_right_minus_left"] = r - l
        merged[f"{q}_imbalance_norm"] = safe_divide(
            r - l,
            np.abs(r) + np.abs(l) + eps,
            eps=eps,
        )

        merged[f"{q}_right_fraction_abs"] = safe_divide(
            np.abs(r),
            np.abs(r) + np.abs(l) + eps,
            eps=eps,
        )

        merged[f"{q}_left_fraction_abs"] = safe_divide(
            np.abs(l),
            np.abs(r) + np.abs(l) + eps,
            eps=eps,
        )

    merged["source"] = "right_minus_left"

    return merged.reset_index(drop=True)


# ---------------------------------------------------------------------
# Force summaries
# ---------------------------------------------------------------------


def summarize_force_metrics(
    df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    source: str | None = None,
    cycle_col: str = "cycle",
    time_col: str = "time",
) -> pd.DataFrame:
    """
    Create a compact summary of force metrics for one dataframe.

    Parameters
    ----------
    df:
        Force dataframe with decomposition metrics already added.

    start_cycle, end_cycle:
        Optional cycle window for summary.

    source:
        Optional source label. If None, the source is taken from df["source"]
        when available.

    Returns
    -------
    pandas.DataFrame
        One-row summary.
    """

    if df.empty:
        raise ValueError("Cannot summarize an empty force dataframe.")

    work = _select_cycle_window(
        df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    if work.empty:
        raise ValueError("No force data available inside selected cycle window.")

    if source is None:
        if "source" in work.columns:
            source = str(work["source"].iloc[0])
        else:
            source = "unknown"

    summary: dict[str, float | int | str | None] = {
        "source": source,
        "n_rows": len(work),
        "time_min": float(work[time_col].min()) if time_col in work.columns else np.nan,
        "time_max": float(work[time_col].max()) if time_col in work.columns else np.nan,
        "cycle_min": float(work[cycle_col].min()) if cycle_col in work.columns else np.nan,
        "cycle_max": float(work[cycle_col].max()) if cycle_col in work.columns else np.nan,
    }

    mean_cols = [
        "Fx",
        "Fy",
        "Fz",
        "Fpx",
        "Fvx",
        "Fpz",
        "Fvz",
        "thrust_pressure",
        "thrust_viscous",
        "thrust_total",
        "drag_pressure",
        "drag_viscous",
        "drag_total",
        "lateral_maneuver_pressure",
        "lateral_maneuver_viscous",
        "lateral_maneuver_total",
        "lateral_opposing_pressure",
        "lateral_opposing_viscous",
        "lateral_opposing_total",
        "net_lateral_force_signed",
    ]

    for col in mean_cols:
        if col in work.columns:
            summary[f"{col}_mean"] = float(work[col].mean())
            summary[f"{col}_rms"] = _rms(work[col])
            summary[f"{col}_min"] = float(work[col].min())
            summary[f"{col}_max"] = float(work[col].max())

    # Global contribution fractions should be based on mean numerator /
    # mean denominator, not mean of instantaneous ratios.
    fraction_pairs = {
        "thrust_pressure_fraction_global": (
            "thrust_pressure",
            "thrust_total",
        ),
        "thrust_viscous_fraction_global": (
            "thrust_viscous",
            "thrust_total",
        ),
        "drag_pressure_fraction_global": (
            "drag_pressure",
            "drag_total",
        ),
        "drag_viscous_fraction_global": (
            "drag_viscous",
            "drag_total",
        ),
        "lateral_maneuver_pressure_fraction_global": (
            "lateral_maneuver_pressure",
            "lateral_maneuver_total",
        ),
        "lateral_maneuver_viscous_fraction_global": (
            "lateral_maneuver_viscous",
            "lateral_maneuver_total",
        ),
        "lateral_opposing_pressure_fraction_global": (
            "lateral_opposing_pressure",
            "lateral_opposing_total",
        ),
        "lateral_opposing_viscous_fraction_global": (
            "lateral_opposing_viscous",
            "lateral_opposing_total",
        ),
    }

    for out_col, (num_col, den_col) in fraction_pairs.items():
        if num_col in work.columns and den_col in work.columns:
            summary[out_col] = float(
                safe_divide(
                    work[num_col].mean(),
                    work[den_col].mean(),
                )
            )

    if "thrust_total" in work.columns and "drag_total" in work.columns:
        summary["streamwise_directionality_global"] = float(
            safe_divide(
                work["thrust_total"].mean(),
                work["thrust_total"].mean() + work["drag_total"].mean(),
            )
        )

    if (
        "lateral_maneuver_total" in work.columns
        and "lateral_opposing_total" in work.columns
    ):
        summary["lateral_directionality_global"] = float(
            safe_divide(
                work["lateral_maneuver_total"].mean(),
                work["lateral_maneuver_total"].mean()
                + work["lateral_opposing_total"].mean(),
            )
        )

    # Impulse-type metrics.
    integral_cols = [
        "Fx",
        "Fz",
        "thrust_total",
        "drag_total",
        "lateral_maneuver_total",
        "lateral_opposing_total",
        "net_lateral_force_signed",
    ]

    for col in integral_cols:
        if col in work.columns:
            summary[f"{col}_impulse"] = _trapz_integral(
                work,
                value_col=col,
                time_col=time_col,
            )

    # Consistency checks.
    if "net_streamwise_force_error" in work.columns:
        summary["net_streamwise_force_error_abs_max"] = float(
            np.abs(work["net_streamwise_force_error"]).max()
        )

    if "net_lateral_force_error" in work.columns:
        summary["net_lateral_force_error_abs_max"] = float(
            np.abs(work["net_lateral_force_error"]).max()
        )

    return pd.DataFrame([summary])


def summarize_force_family_metrics(
    force_data: dict[str, pd.DataFrame],
    start_cycle: float | None = None,
    end_cycle: float | None = None,
) -> pd.DataFrame:
    """
    Summarize force metrics for every source in a force-family dictionary.

    Parameters
    ----------
    force_data:
        Dictionary containing force dataframes for sources such as:

            total
            right_pec
            left_pec

    start_cycle, end_cycle:
        Optional cycle window.

    Returns
    -------
    pandas.DataFrame
        Summary table with one row per source.
    """

    if len(force_data) == 0:
        raise ValueError("No force-family data provided.")

    summaries = []

    for source, df in force_data.items():
        summaries.append(
            summarize_force_metrics(
                df,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
                source=source,
            )
        )

    return pd.concat(summaries, ignore_index=True)


def summarize_fin_imbalance_metrics(
    imbalance_df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
    time_col: str = "time",
) -> pd.DataFrame:
    """
    Summarize right-left fin imbalance metrics.

    Parameters
    ----------
    imbalance_df:
        Output from compute_fin_force_imbalance().

    start_cycle, end_cycle:
        Optional cycle window.

    Returns
    -------
    pandas.DataFrame
        One-row summary of imbalance quantities.
    """

    if imbalance_df.empty:
        raise ValueError("Cannot summarize an empty imbalance dataframe.")

    work = _select_cycle_window(
        imbalance_df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    if work.empty:
        raise ValueError("No imbalance data available inside selected cycle window.")

    summary: dict[str, float | int | str] = {
        "source": "right_minus_left",
        "n_rows": len(work),
        "time_min": float(work[time_col].min()) if time_col in work.columns else np.nan,
        "time_max": float(work[time_col].max()) if time_col in work.columns else np.nan,
        "cycle_min": float(work[cycle_col].min()) if cycle_col in work.columns else np.nan,
        "cycle_max": float(work[cycle_col].max()) if cycle_col in work.columns else np.nan,
    }

    key_cols = [
        "Fx_right_minus_left",
        "Fz_right_minus_left",
        "thrust_total_right_minus_left",
        "drag_total_right_minus_left",
        "lateral_maneuver_total_right_minus_left",
        "lateral_opposing_total_right_minus_left",
        "net_lateral_force_signed_right_minus_left",
        "Fx_imbalance_norm",
        "Fz_imbalance_norm",
        "thrust_total_imbalance_norm",
        "lateral_maneuver_total_imbalance_norm",
        "net_lateral_force_signed_imbalance_norm",
    ]

    for col in key_cols:
        if col in work.columns:
            summary[f"{col}_mean"] = float(work[col].mean())
            summary[f"{col}_rms"] = _rms(work[col])
            summary[f"{col}_min"] = float(work[col].min())
            summary[f"{col}_max"] = float(work[col].max())

    integral_cols = [
        "Fx_right_minus_left",
        "Fz_right_minus_left",
        "thrust_total_right_minus_left",
        "lateral_maneuver_total_right_minus_left",
        "net_lateral_force_signed_right_minus_left",
    ]

    for col in integral_cols:
        if col in work.columns:
            summary[f"{col}_impulse"] = _trapz_integral(
                work,
                value_col=col,
                time_col=time_col,
            )

    return pd.DataFrame([summary])
"""
energy_metrics.py

Energy, power, cost, and maneuvering-efficiency metrics for the stingray JFM
post-processing project.

This module works with:

    POWER1.TXT
    POWER1_RIGHT.TXT
    POWER1_LEFT.TXT

and can optionally combine power with:

    force metrics
    moment metrics
    kinematics metrics

Paper-coordinate convention:
    +x = forward swimming direction
    +y = vertical direction
    +z = lateral maneuvering direction

Current maneuvering convention:
    lateral_direction_sign = +1
    yaw_direction_sign = -1

Recommended input-power convention:
    P_input = |P|

This is safer for efficiency/cost comparisons because the solver output may
contain signed power fluctuations, but energetic cost should normally represent
the magnitude of mechanical input.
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

    if df is None:
        return df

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


def _time_sorted_unique(
    df: pd.DataFrame,
    time_col: str = "time",
) -> pd.DataFrame:
    """
    Sort dataframe by time and collapse duplicate time values by averaging
    numeric columns.
    """

    if time_col not in df.columns:
        raise KeyError(f"Dataframe is missing time column '{time_col}'.")

    work = df.copy()
    work = work.sort_values(time_col)

    numeric_cols = list(work.select_dtypes(include=[np.number]).columns)

    if time_col not in numeric_cols:
        numeric_cols = [time_col] + numeric_cols

    work = work[numeric_cols].groupby(time_col, as_index=False).mean()

    return work


def interpolate_column_to_time(
    source_df: pd.DataFrame,
    target_time: np.ndarray,
    value_col: str,
    time_col: str = "time",
) -> np.ndarray:
    """
    Interpolate a column from source_df onto target_time.

    Parameters
    ----------
    source_df:
        Source dataframe containing time_col and value_col.

    target_time:
        Target time array.

    value_col:
        Column to interpolate.

    time_col:
        Time column name.

    Returns
    -------
    np.ndarray
        Interpolated values.
    """

    _require_columns(source_df, [time_col, value_col])

    source = _time_sorted_unique(source_df, time_col=time_col)

    t_source = source[time_col].to_numpy(dtype=float)
    y_source = source[value_col].to_numpy(dtype=float)

    if len(t_source) == 0:
        raise ValueError("Cannot interpolate from an empty source dataframe.")

    if len(t_source) == 1:
        return np.full_like(target_time, fill_value=y_source[0], dtype=float)

    return np.interp(
        target_time,
        t_source,
        y_source,
        left=y_source[0],
        right=y_source[-1],
    )


# ---------------------------------------------------------------------
# Power outlier cleaning (one-sided Hampel filter)
# ---------------------------------------------------------------------


def hampel_filter_one_sided(
    values: np.ndarray,
    window: int = 101,
    n_sigma: float = 3.5,
    side: str = "lower",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    One-sided Hampel filter using rolling median and MAD.

    Flags points that fall outside a robust rolling-median band as outliers
    and returns them as NaN, so that isolated sudden spikes (e.g. from
    strong-coupling sub-iterations that didn't fully converge) can be
    interpolated over without affecting the rest of the signal.

    Parameters
    ----------
    values:
        Signal to clean.

    window:
        Rolling window size. Should be odd.

    n_sigma:
        Outlier threshold in units of robust sigma (1.4826 * MAD).

    side:
        "lower" removes downward spikes only.
        "upper" removes upward spikes only.
        "both" removes both.

    Returns
    -------
    cleaned:
        Signal with outliers replaced by NaN.
    outlier_mask:
        True where an outlier was detected.
    local_median:
        Rolling median estimate.
    lower_bound:
        Lower outlier bound.
    upper_bound:
        Upper outlier bound.
    """

    values = np.asarray(values, dtype=float)

    if window % 2 == 0:
        window += 1

    s = pd.Series(values)

    local_median = s.rolling(
        window=window,
        center=True,
        min_periods=max(5, window // 4),
    ).median()

    abs_dev = np.abs(s - local_median)

    local_mad = abs_dev.rolling(
        window=window,
        center=True,
        min_periods=max(5, window // 4),
    ).median()

    robust_sigma = 1.4826 * local_mad

    lower_bound = local_median - n_sigma * robust_sigma
    upper_bound = local_median + n_sigma * robust_sigma

    if side == "lower":
        outlier_mask = s < lower_bound
    elif side == "upper":
        outlier_mask = s > upper_bound
    elif side == "both":
        outlier_mask = (s < lower_bound) | (s > upper_bound)
    else:
        raise ValueError("side must be 'lower', 'upper', or 'both'")

    # Do not flag points where the local statistics are unavailable.
    outlier_mask = outlier_mask.fillna(False).to_numpy()

    cleaned = values.copy()
    cleaned[outlier_mask] = np.nan

    return (
        cleaned,
        outlier_mask,
        local_median.to_numpy(),
        lower_bound.to_numpy(),
        upper_bound.to_numpy(),
    )


def interpolate_nan_values(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Linearly interpolate across NaN values in y, using x as the sample axis.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    good = np.isfinite(y)

    if np.sum(good) < 2:
        raise ValueError("Not enough valid points to interpolate.")

    y_interp = y.copy()
    y_interp[~good] = np.interp(x[~good], x[good], y[good])

    return y_interp


def clean_power_outliers(
    df: pd.DataFrame,
    window: int = 101,
    n_sigma: float = 3.5,
    side: str = "lower",
) -> pd.DataFrame:
    """
    Remove sudden power spikes from Px, Py, Pz using a one-sided Hampel filter,
    then recompute P from the cleaned components so that P = Px + Py + Pz
    remains consistent.

    Required columns:
        time, Px, Py, Pz, P

    Added columns:
        Px_is_outlier, Py_is_outlier, Pz_is_outlier, P_is_outlier
    """

    _require_columns(df, ["time", "Px", "Py", "Pz", "P"])

    df = df.copy()
    t = df["time"].to_numpy(dtype=float)

    component_masks: dict[str, np.ndarray] = {}

    for col in ["Px", "Py", "Pz"]:
        raw = df[col].to_numpy(dtype=float)

        raw_with_nan, mask, _, _, _ = hampel_filter_one_sided(
            raw,
            window=window,
            n_sigma=n_sigma,
            side=side,
        )

        df[col] = interpolate_nan_values(t, raw_with_nan)
        df[f"{col}_is_outlier"] = mask
        component_masks[col] = mask

    df["P"] = df["Px"] + df["Py"] + df["Pz"]
    df["P_is_outlier"] = (
        component_masks["Px"] | component_masks["Py"] | component_masks["Pz"]
    )

    return df


# ---------------------------------------------------------------------
# Power metrics
# ---------------------------------------------------------------------


def add_power_metrics(
    df: pd.DataFrame,
    input_power_mode: str = "abs",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add instantaneous power and cumulative energy metrics.

    Required columns:
        time, Px, Py, Pz, P

    Parameters
    ----------
    df:
        Power dataframe.

    input_power_mode:
        Defines the power used as energetic input.

        Options:
            "abs"
                P_input = |P|

            "positive"
                P_input = positive_part(P)

            "negative_magnitude"
                P_input = magnitude of negative P

            "signed"
                P_input = P

        Recommended default:
            "abs"

    eps:
        Small value used to avoid division by zero.

    Added columns:
        P_abs
        P_positive
        P_negative_magnitude
        P_input
        Px_abs
        Py_abs
        Pz_abs
        directional_power_abs_sum
        Px_abs_fraction
        Py_abs_fraction
        Pz_abs_fraction
        cumulative_energy_input
        cumulative_work_signed
        cumulative_energy_abs_components
    """

    _require_columns(df, ["time", "Px", "Py", "Pz", "P"])

    valid_modes = {"abs", "positive", "negative_magnitude", "signed"}

    if input_power_mode not in valid_modes:
        raise ValueError(
            f"Invalid input_power_mode='{input_power_mode}'. "
            f"Valid options are: {sorted(valid_modes)}"
        )

    df = df.copy()

    df["P_abs"] = np.abs(df["P"])
    df["P_positive"] = positive_part(df["P"])
    df["P_negative_magnitude"] = negative_part_magnitude(df["P"])

    if input_power_mode == "abs":
        df["P_input"] = df["P_abs"]
    elif input_power_mode == "positive":
        df["P_input"] = df["P_positive"]
    elif input_power_mode == "negative_magnitude":
        df["P_input"] = df["P_negative_magnitude"]
    elif input_power_mode == "signed":
        df["P_input"] = df["P"]

    df["Px_abs"] = np.abs(df["Px"])
    df["Py_abs"] = np.abs(df["Py"])
    df["Pz_abs"] = np.abs(df["Pz"])

    df["directional_power_abs_sum"] = df["Px_abs"] + df["Py_abs"] + df["Pz_abs"]

    df["Px_abs_fraction"] = safe_divide(
        df["Px_abs"],
        df["directional_power_abs_sum"],
        eps=eps,
    )
    df["Py_abs_fraction"] = safe_divide(
        df["Py_abs"],
        df["directional_power_abs_sum"],
        eps=eps,
    )
    df["Pz_abs_fraction"] = safe_divide(
        df["Pz_abs"],
        df["directional_power_abs_sum"],
        eps=eps,
    )

    t = df["time"].to_numpy(dtype=float)

    df["cumulative_energy_input"] = _cumulative_trapezoid(
        df["P_input"].to_numpy(dtype=float),
        t,
    )

    df["cumulative_work_signed"] = _cumulative_trapezoid(
        df["P"].to_numpy(dtype=float),
        t,
    )

    df["cumulative_energy_abs_components"] = _cumulative_trapezoid(
        df["directional_power_abs_sum"].to_numpy(dtype=float),
        t,
    )

    return df


def add_power_metrics_to_family(
    power_data: dict[str, pd.DataFrame],
    input_power_mode: str = "abs",
    eps: float = 1.0e-12,
    clean_outliers: bool = True,
    outlier_window: int = 101,
    outlier_n_sigma: float = 3.5,
    outlier_side: str = "lower",
) -> dict[str, pd.DataFrame]:
    """
    Add power metrics to every dataframe in a power-family dictionary.

    Expected keys may include:
        total
        right_pec
        left_pec

    Before computing metrics, each source is despiked with
    clean_power_outliers() to remove sudden downward power spikes
    (unless clean_outliers is False).
    """

    out: dict[str, pd.DataFrame] = {}

    for source, df in power_data.items():
        if clean_outliers:
            df = clean_power_outliers(
                df,
                window=outlier_window,
                n_sigma=outlier_n_sigma,
                side=outlier_side,
            )

        work = add_power_metrics(
            df,
            input_power_mode=input_power_mode,
            eps=eps,
        )

        if "source" not in work.columns:
            work["source"] = source

        out[source] = work

    return out


def summarize_power_metrics(
    df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
    time_col: str = "time",
    source: str | None = None,
) -> pd.DataFrame:
    """
    Summarize power and energy metrics over an optional cycle window.

    Parameters
    ----------
    df:
        Power dataframe with metrics from add_power_metrics().

    start_cycle, end_cycle:
        Optional cycle window.

    source:
        Optional source label.

    Returns
    -------
    pandas.DataFrame
        One-row power summary.
    """

    if df.empty:
        raise ValueError("Cannot summarize an empty power dataframe.")

    if "P_input" not in df.columns:
        df = add_power_metrics(df)

    work = _select_cycle_window(
        df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    if work.empty:
        raise ValueError("No power data available inside selected cycle window.")

    if source is None:
        if "source" in work.columns:
            source = str(work["source"].iloc[0])
        else:
            source = "power"

    summary: dict[str, float | int | str] = {
        "source": source,
        "n_rows": len(work),
        "time_min": float(work[time_col].min()) if time_col in work.columns else np.nan,
        "time_max": float(work[time_col].max()) if time_col in work.columns else np.nan,
        "cycle_min": float(work[cycle_col].min()) if cycle_col in work.columns else np.nan,
        "cycle_max": float(work[cycle_col].max()) if cycle_col in work.columns else np.nan,
    }

    mean_cols = [
        "Px",
        "Py",
        "Pz",
        "P",
        "P_abs",
        "P_positive",
        "P_negative_magnitude",
        "P_input",
        "Px_abs",
        "Py_abs",
        "Pz_abs",
        "directional_power_abs_sum",
        "Px_abs_fraction",
        "Py_abs_fraction",
        "Pz_abs_fraction",
    ]

    for col in mean_cols:
        if col in work.columns:
            summary[f"{col}_mean"] = float(work[col].mean())
            summary[f"{col}_rms"] = _rms(work[col])
            summary[f"{col}_min"] = float(work[col].min())
            summary[f"{col}_max"] = float(work[col].max())

    integral_cols = [
        "P",
        "P_abs",
        "P_positive",
        "P_negative_magnitude",
        "P_input",
        "Px_abs",
        "Py_abs",
        "Pz_abs",
        "directional_power_abs_sum",
    ]

    for col in integral_cols:
        if col in work.columns:
            summary[f"{col}_integral"] = _trapz(
                work[col].to_numpy(dtype=float),
                work[time_col].to_numpy(dtype=float),
            )

    # More readable aliases.
    if "P_input_integral" in summary:
        summary["energy_input"] = summary["P_input_integral"]

    if "P_integral" in summary:
        summary["work_signed"] = summary["P_integral"]

    # Global directional fractions based on integrals.
    if "directional_power_abs_sum_integral" in summary:
        den = summary["directional_power_abs_sum_integral"]

        for comp in ["Px_abs", "Py_abs", "Pz_abs"]:
            key = f"{comp}_integral"
            if key in summary:
                summary[f"{comp}_energy_fraction_global"] = float(
                    safe_divide(summary[key], den)
                )

    return pd.DataFrame([summary])


def summarize_power_family_metrics(
    power_data: dict[str, pd.DataFrame],
    start_cycle: float | None = None,
    end_cycle: float | None = None,
) -> pd.DataFrame:
    """
    Summarize power metrics for every source in a power-family dictionary.
    """

    if len(power_data) == 0:
        raise ValueError("No power-family data provided.")

    summaries = []

    for source, df in power_data.items():
        summaries.append(
            summarize_power_metrics(
                df,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
                source=source,
            )
        )

    return pd.concat(summaries, ignore_index=True)


# ---------------------------------------------------------------------
# Fin-wise power imbalance
# ---------------------------------------------------------------------


def compute_fin_power_imbalance(
    power_data: dict[str, pd.DataFrame],
    merge_on: tuple[str, ...] = ("iteration", "time"),
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Compute right-left pectoral-fin power imbalance metrics.

    Parameters
    ----------
    power_data:
        Power-family dictionary containing at least:

            right_pec
            left_pec

    merge_on:
        Columns used to merge right and left fin data.

    Returns
    -------
    pandas.DataFrame
        Right-left power imbalance dataframe.
    """

    if "right_pec" not in power_data:
        raise KeyError("power_data must contain key 'right_pec'.")

    if "left_pec" not in power_data:
        raise KeyError("power_data must contain key 'left_pec'.")

    right = power_data["right_pec"].copy()
    left = power_data["left_pec"].copy()

    if "P_input" not in right.columns:
        right = add_power_metrics(right)

    if "P_input" not in left.columns:
        left = add_power_metrics(left)

    for col in merge_on:
        if col not in right.columns:
            raise KeyError(f"Right-fin dataframe missing merge column '{col}'.")
        if col not in left.columns:
            raise KeyError(f"Left-fin dataframe missing merge column '{col}'.")

    power_cols = [
        "Px",
        "Py",
        "Pz",
        "P",
        "P_abs",
        "P_input",
        "Px_abs",
        "Py_abs",
        "Pz_abs",
        "directional_power_abs_sum",
    ]

    right_small = right[list(merge_on) + power_cols].copy()
    left_small = left[list(merge_on) + power_cols].copy()

    merged = right_small.merge(
        left_small,
        on=list(merge_on),
        how="inner",
        suffixes=("_right", "_left"),
    )

    for q in power_cols:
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

    merged["source"] = "right_minus_left_power"

    return merged.reset_index(drop=True)


def summarize_fin_power_imbalance(
    imbalance_df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
    time_col: str = "time",
) -> pd.DataFrame:
    """
    Summarize right-left pectoral-fin power imbalance.
    """

    if imbalance_df.empty:
        raise ValueError("Cannot summarize an empty power imbalance dataframe.")

    work = _select_cycle_window(
        imbalance_df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    if work.empty:
        raise ValueError("No power imbalance data inside selected cycle window.")

    summary: dict[str, float | int | str] = {
        "source": "right_minus_left_power",
        "n_rows": len(work),
        "time_min": float(work[time_col].min()) if time_col in work.columns else np.nan,
        "time_max": float(work[time_col].max()) if time_col in work.columns else np.nan,
        "cycle_min": float(work[cycle_col].min()) if cycle_col in work.columns else np.nan,
        "cycle_max": float(work[cycle_col].max()) if cycle_col in work.columns else np.nan,
    }

    key_cols = [
        "P_right_minus_left",
        "P_input_right_minus_left",
        "P_abs_right_minus_left",
        "directional_power_abs_sum_right_minus_left",
        "P_imbalance_norm",
        "P_input_imbalance_norm",
        "P_abs_imbalance_norm",
    ]

    for col in key_cols:
        if col in work.columns:
            summary[f"{col}_mean"] = float(work[col].mean())
            summary[f"{col}_rms"] = _rms(work[col])
            summary[f"{col}_min"] = float(work[col].min())
            summary[f"{col}_max"] = float(work[col].max())

    integral_cols = [
        "P_right_minus_left",
        "P_input_right_minus_left",
        "P_abs_right_minus_left",
    ]

    for col in integral_cols:
        if col in work.columns:
            summary[f"{col}_integral"] = _trapz(
                work[col].to_numpy(dtype=float),
                work[time_col].to_numpy(dtype=float),
            )

    return pd.DataFrame([summary])


# ---------------------------------------------------------------------
# Combined energy-efficiency metrics
# ---------------------------------------------------------------------


def compute_combined_energy_efficiency_metrics(
    power_df: pd.DataFrame,
    kinematics_df: pd.DataFrame | None = None,
    force_df: pd.DataFrame | None = None,
    moment_df: pd.DataFrame | None = None,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    lateral_direction_sign: int = 1,
    yaw_direction_sign: int = -1,
    input_power_mode: str = "abs",
    cycle_col: str = "cycle",
    time_col: str = "time",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Compute combined energy, cost, and maneuvering-efficiency metrics.

    Parameters
    ----------
    power_df:
        Total swimmer power dataframe, usually from POWER1.TXT.

    kinematics_df:
        Optional kinematics dataframe with maneuvering metrics.

    force_df:
        Optional total force dataframe with force metrics.

    moment_df:
        Optional moment dataframe with moment metrics.

    start_cycle, end_cycle:
        Optional cycle window.

    lateral_direction_sign:
        Maneuvering lateral direction in paper coordinates.
        For your current setup, use +1.

    yaw_direction_sign:
        Maneuvering yaw direction in paper coordinates.
        For your current setup, use -1.

    input_power_mode:
        Input power convention. Recommended: "abs".

    Returns
    -------
    pandas.DataFrame
        One-row table of combined energy-efficiency metrics.

    Notes
    -----
    This function expects that force_df, moment_df, and kinematics_df have
    already had their own metric columns added. If key columns are missing,
    the function will add the needed metrics internally when possible.
    """

    if power_df.empty:
        raise ValueError("power_df is empty.")

    power = power_df.copy()

    if "P_input" not in power.columns:
        power = add_power_metrics(
            power,
            input_power_mode=input_power_mode,
            eps=eps,
        )

    power = _select_cycle_window(
        power,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        cycle_col=cycle_col,
    )

    if power.empty:
        raise ValueError("No power data available inside selected cycle window.")

    p_time = power[time_col].to_numpy(dtype=float)
    p_input = power["P_input"].to_numpy(dtype=float)

    energy_input = _trapz(p_input, p_time)
    mean_input_power = float(np.mean(p_input))
    rms_input_power = _rms(power["P_input"])

    summary: dict[str, float | int | str] = {
        "source": "combined_energy_efficiency",
        "n_rows_power": len(power),
        "time_min": float(power[time_col].min()),
        "time_max": float(power[time_col].max()),
        "cycle_min": float(power[cycle_col].min()) if cycle_col in power.columns else np.nan,
        "cycle_max": float(power[cycle_col].max()) if cycle_col in power.columns else np.nan,
        "mean_input_power": mean_input_power,
        "rms_input_power": rms_input_power,
        "energy_input": energy_input,
        "signed_work": _trapz(
            power["P"].to_numpy(dtype=float),
            p_time,
        )
        if "P" in power.columns
        else np.nan,
    }

    # ------------------------------------------------------------
    # Kinematics-based energy metrics
    # ------------------------------------------------------------

    kin = None

    if kinematics_df is not None and not kinematics_df.empty:
        kin = _select_cycle_window(
            kinematics_df,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
            cycle_col=cycle_col,
        )

        if not kin.empty:
            # If maneuver metrics are missing, try to add them.
            if "yaw_rate_maneuver" not in kin.columns:
                from stingray_pp.kinematics_metrics import (
                    add_kinematic_maneuver_metrics,
                )

                kin = add_kinematic_maneuver_metrics(
                    kin,
                    lateral_direction_sign=lateral_direction_sign,
                    yaw_direction_sign=yaw_direction_sign,
                )

            first = kin.iloc[0]
            last = kin.iloc[-1]

            if "U_forward" in kin.columns:
                summary["mean_forward_speed"] = float(kin["U_forward"].mean())
                summary["rms_forward_speed"] = _rms(kin["U_forward"])

                summary["cost_of_transport_power_speed"] = float(
                    safe_divide(mean_input_power, summary["mean_forward_speed"])
                )

            if "Cx" in kin.columns:
                forward_distance = float(last["Cx"] - first["Cx"])
                summary["forward_distance"] = forward_distance
                summary["cost_of_transport_energy_distance"] = float(
                    safe_divide(energy_input, forward_distance)
                )

            if "lateral_displacement_maneuver" in kin.columns:
                lateral_disp = float(
                    last["lateral_displacement_maneuver"]
                    - first["lateral_displacement_maneuver"]
                )
                summary["lateral_displacement_maneuver"] = lateral_disp
                summary["lateral_displacement_per_energy"] = float(
                    safe_divide(lateral_disp, energy_input)
                )

            if "yaw_rate_maneuver" in kin.columns:
                yaw_rate_rms = _rms(kin["yaw_rate_maneuver"])
                yaw_rate_mean = float(kin["yaw_rate_maneuver"].mean())

                summary["yaw_rate_maneuver_mean"] = yaw_rate_mean
                summary["yaw_rate_maneuver_rms"] = yaw_rate_rms

                summary["yaw_rate_mean_per_power"] = float(
                    safe_divide(yaw_rate_mean, mean_input_power)
                )
                summary["yaw_rate_rms_per_power"] = float(
                    safe_divide(yaw_rate_rms, mean_input_power)
                )

            if "yaw_rate_maneuver_positive" in kin.columns:
                yaw_rate_pos_mean = float(kin["yaw_rate_maneuver_positive"].mean())
                summary["positive_yaw_rate_mean"] = yaw_rate_pos_mean
                summary["positive_yaw_rate_per_power"] = float(
                    safe_divide(yaw_rate_pos_mean, mean_input_power)
                )

            if "yaw_angle_maneuver" in kin.columns:
                turn_angle = float(
                    last["yaw_angle_maneuver"] - first["yaw_angle_maneuver"]
                )
                summary["turn_angle_maneuver"] = turn_angle
                summary["turn_angle_maneuver_deg"] = float(np.rad2deg(turn_angle))
                summary["turn_angle_per_energy"] = float(
                    safe_divide(turn_angle, energy_input)
                )

            if "path_length_total" in kin.columns:
                path_length = float(
                    last["path_length_total"] - first["path_length_total"]
                )
                summary["path_length_total"] = path_length
                summary["energy_per_path_length"] = float(
                    safe_divide(energy_input, path_length)
                )

            if "path_length_horizontal" in kin.columns:
                path_length_h = float(
                    last["path_length_horizontal"] - first["path_length_horizontal"]
                )
                summary["path_length_horizontal"] = path_length_h
                summary["energy_per_horizontal_path_length"] = float(
                    safe_divide(energy_input, path_length_h)
                )

    # ------------------------------------------------------------
    # Force-based energy metrics
    # ------------------------------------------------------------

    if force_df is not None and not force_df.empty:
        force = _select_cycle_window(
            force_df,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
            cycle_col=cycle_col,
        )

        if not force.empty:
            if "thrust_total" not in force.columns:
                from stingray_pp.force_metrics import add_force_decomposition_metrics

                force = add_force_decomposition_metrics(
                    force,
                    lateral_direction_sign=lateral_direction_sign,
                    eps=eps,
                )

            f_time = force[time_col].to_numpy(dtype=float)

            if "thrust_total" in force.columns:
                thrust_mean = float(force["thrust_total"].mean())
                summary["mean_thrust"] = thrust_mean
                summary["thrust_per_power"] = float(
                    safe_divide(thrust_mean, mean_input_power)
                )

            if "drag_total" in force.columns:
                drag_mean = float(force["drag_total"].mean())
                summary["mean_drag"] = drag_mean
                summary["drag_per_power"] = float(
                    safe_divide(drag_mean, mean_input_power)
                )

            if "lateral_maneuver_total" in force.columns:
                lat_force_mean = float(force["lateral_maneuver_total"].mean())
                lat_impulse = _trapz(
                    force["lateral_maneuver_total"].to_numpy(dtype=float),
                    f_time,
                )

                summary["mean_lateral_maneuver_force"] = lat_force_mean
                summary["lateral_maneuver_impulse"] = lat_impulse

                summary["lateral_force_per_power"] = float(
                    safe_divide(lat_force_mean, mean_input_power)
                )
                summary["lateral_impulse_per_energy"] = float(
                    safe_divide(lat_impulse, energy_input)
                )

            if "net_lateral_force_signed" in force.columns:
                lat_net_impulse = _trapz(
                    force["net_lateral_force_signed"].to_numpy(dtype=float),
                    f_time,
                )

                summary["net_lateral_impulse_signed"] = lat_net_impulse
                summary["net_lateral_impulse_per_energy"] = float(
                    safe_divide(lat_net_impulse, energy_input)
                )

            # Propulsive efficiency proxies using kinematics interpolated
            # onto force times.
            if kin is not None and not kin.empty and "U_forward" in kin.columns:
                U_on_force = interpolate_column_to_time(
                    kin,
                    target_time=f_time,
                    value_col="U_forward",
                    time_col=time_col,
                )

                if "thrust_total" in force.columns:
                    useful_thrust_power = (
                        force["thrust_total"].to_numpy(dtype=float) * U_on_force
                    )

                    useful_thrust_work = _trapz(useful_thrust_power, f_time)

                    summary["useful_thrust_work_proxy"] = useful_thrust_work
                    summary["propulsive_efficiency_thrust_proxy"] = float(
                        safe_divide(useful_thrust_work, energy_input)
                    )

                if "Fx" in force.columns:
                    useful_net_power = (
                        force["Fx"].to_numpy(dtype=float) * U_on_force
                    )

                    useful_net_work = _trapz(useful_net_power, f_time)

                    summary["useful_net_streamwise_work_proxy"] = useful_net_work
                    summary["propulsive_efficiency_net_force_proxy"] = float(
                        safe_divide(useful_net_work, energy_input)
                    )

    # ------------------------------------------------------------
    # Moment-based energy metrics
    # ------------------------------------------------------------

    if moment_df is not None and not moment_df.empty:
        moment = _select_cycle_window(
            moment_df,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
            cycle_col=cycle_col,
        )

        if not moment.empty:
            if "yaw_moment_maneuver" not in moment.columns:
                from stingray_pp.moment_metrics import add_moment_metrics

                moment = add_moment_metrics(
                    moment,
                    yaw_direction_sign=yaw_direction_sign,
                    eps=eps,
                )

            m_time = moment[time_col].to_numpy(dtype=float)

            if "yaw_moment_signed" in moment.columns:
                yaw_moment_signed_mean = float(moment["yaw_moment_signed"].mean())
                yaw_moment_signed_rms = _rms(moment["yaw_moment_signed"])

                summary["yaw_moment_signed_mean"] = yaw_moment_signed_mean
                summary["yaw_moment_signed_rms"] = yaw_moment_signed_rms
                summary["yaw_moment_signed_per_power"] = float(
                    safe_divide(yaw_moment_signed_mean, mean_input_power)
                )

            if "yaw_moment_maneuver" in moment.columns:
                yaw_auth_mean = float(moment["yaw_moment_maneuver"].mean())
                yaw_auth_impulse = _trapz(
                    moment["yaw_moment_maneuver"].to_numpy(dtype=float),
                    m_time,
                )

                summary["mean_yaw_moment_authority"] = yaw_auth_mean
                summary["yaw_moment_authority_impulse"] = yaw_auth_impulse

                summary["yaw_moment_authority_per_power"] = float(
                    safe_divide(yaw_auth_mean, mean_input_power)
                )
                summary["yaw_moment_impulse_per_energy"] = float(
                    safe_divide(yaw_auth_impulse, energy_input)
                )

            if "yaw_moment_opposing" in moment.columns:
                yaw_opp_mean = float(moment["yaw_moment_opposing"].mean())
                summary["mean_opposing_yaw_moment"] = yaw_opp_mean
                summary["opposing_yaw_moment_per_power"] = float(
                    safe_divide(yaw_opp_mean, mean_input_power)
                )

    # ------------------------------------------------------------
    # Composite maneuvering-economy metrics
    # ------------------------------------------------------------

    if "yaw_rate_maneuver_rms" in summary:
        summary["maneuvering_effectiveness_index"] = float(
            safe_divide(summary["yaw_rate_maneuver_rms"], mean_input_power)
        )

    if (
        "yaw_rate_maneuver_rms" in summary
        and "mean_forward_speed" in summary
    ):
        summary["yaw_response_times_speed_per_power"] = float(
            safe_divide(
                summary["yaw_rate_maneuver_rms"] * summary["mean_forward_speed"],
                mean_input_power,
            )
        )

    if (
        "turn_angle_maneuver" in summary
        and "path_length_total" in summary
    ):
        summary["turning_compactness"] = float(
            safe_divide(
                summary["turn_angle_maneuver"],
                summary["path_length_total"],
            )
        )

    if (
        "turn_angle_maneuver" in summary
        and "path_length_total" in summary
        and energy_input is not None
    ):
        summary["turning_compactness_per_energy"] = float(
            safe_divide(
                summary["turn_angle_maneuver"],
                summary["path_length_total"] * energy_input,
            )
        )

    return pd.DataFrame([summary])


# ---------------------------------------------------------------------
# Study-level comparison helpers
# ---------------------------------------------------------------------


def add_energy_comparison_metrics(
    summary_df: pd.DataFrame,
    reference_case_id: str,
    case_col: str = "case_id",
    speed_col: str = "mean_forward_speed",
    power_col: str = "mean_input_power",
    yaw_response_col: str = "yaw_rate_maneuver_rms",
    yaw_moment_col: str = "mean_yaw_moment_authority",
    lateral_force_col: str = "mean_lateral_maneuver_force",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add study-level comparison metrics relative to a reference case.

    Parameters
    ----------
    summary_df:
        One-row-per-case summary dataframe.

    reference_case_id:
        Baseline case ID, such as asym_inline or ctrl_inline.

    Returns
    -------
    pandas.DataFrame
        Summary dataframe with additional normalized/comparison columns.
    """

    _require_columns(summary_df, [case_col])

    out = summary_df.copy()

    ref_rows = out.loc[out[case_col] == reference_case_id]

    if ref_rows.empty:
        raise ValueError(
            f"Reference case '{reference_case_id}' not found in summary dataframe."
        )

    ref = ref_rows.iloc[0]

    # Speed retention and speed loss.
    if speed_col in out.columns and speed_col in ref:
        ref_speed = float(ref[speed_col])

        out["speed_retention"] = safe_divide(
            out[speed_col].to_numpy(dtype=float),
            ref_speed,
            eps=eps,
        )
        out["speed_loss_fraction"] = 1.0 - out["speed_retention"]

    # Power-normalized quantities are already absolute, but normalized-to-baseline
    # versions are useful for plotting.
    for col in [
        power_col,
        yaw_response_col,
        yaw_moment_col,
        lateral_force_col,
        "energy_input",
        "yaw_rate_rms_per_power",
        "yaw_moment_authority_per_power",
        "lateral_force_per_power",
        "turn_angle_per_energy",
        "lateral_impulse_per_energy",
        "yaw_moment_impulse_per_energy",
        "maneuvering_effectiveness_index",
    ]:
        if col in out.columns and col in ref:
            ref_value = float(ref[col])
            out[f"{col}_normalized_to_reference"] = safe_divide(
                out[col].to_numpy(dtype=float),
                ref_value,
                eps=eps,
            )

    # Composite metrics with speed retention.
    if (
        "speed_retention" in out.columns
        and yaw_response_col in out.columns
        and power_col in out.columns
    ):
        out["yaw_response_with_speed_retention_per_power"] = safe_divide(
            out[yaw_response_col].to_numpy(dtype=float)
            * out["speed_retention"].to_numpy(dtype=float),
            out[power_col].to_numpy(dtype=float),
            eps=eps,
        )

    if (
        "speed_retention" in out.columns
        and yaw_moment_col in out.columns
        and power_col in out.columns
    ):
        out["yaw_authority_with_speed_retention_per_power"] = safe_divide(
            out[yaw_moment_col].to_numpy(dtype=float)
            * out["speed_retention"].to_numpy(dtype=float),
            out[power_col].to_numpy(dtype=float),
            eps=eps,
        )

    return out


# ---------------------------------------------------------------------
# Cycle and phase averaging
# ---------------------------------------------------------------------


def cycle_average_power_metrics(
    df: pd.DataFrame,
    cycle_index_col: str = "cycle_index",
) -> pd.DataFrame:
    """
    Compute cycle-averaged power metrics.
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


def phase_average_power_metrics(
    df: pd.DataFrame,
    phase_bin_col: str = "phase_bin",
    phase_bin_center_col: str = "phase_bin_center",
) -> pd.DataFrame:
    """
    Compute phase-averaged power metrics.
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
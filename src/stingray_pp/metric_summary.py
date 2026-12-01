"""
metric_summary.py

Case-level and study-level summary utilities for the stingray JFM
post-processing project.

This module aggregates outputs from:

    force_metrics.py
    moment_metrics.py
    kinematics_metrics.py
    turning_metrics.py
    energy_metrics.py

into one clean case-level summary table.

The goal is to produce files like:

    processed/post_steady_state_asymmetry_study/asym_amp/case_metric_summary.csv

and study-level files like:

    processed/post_steady_state_asymmetry_study/
        post_steady_state_asymmetry_study_metric_summary.csv

Each case becomes one row.

The columns are prefixed by metric group, for example:

    force_total_thrust_total_mean
    force_right_pec_lateral_maneuver_total_mean
    force_imbalance_lateral_maneuver_total_right_minus_left_mean
    moment_yaw_moment_maneuver_mean
    kinematics_yaw_rate_maneuver_rms
    turning_turn_angle_window_deg
    energy_yaw_rate_rms_per_power
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------


def sanitize_name(name: str) -> str:
    """
    Convert a string into a safe column-name component.

    Examples
    --------
    "right pec" -> "right_pec"
    "20.0 deg" -> "20p0_deg"
    """

    out = str(name).strip().lower()

    replacements = {
        " ": "_",
        "-": "_",
        "/": "_",
        "\\": "_",
        ".": "p",
        "(": "",
        ")": "",
        "[": "",
        "]": "",
        "{": "",
        "}": "",
        "%": "percent",
        "+": "plus",
    }

    for old, new in replacements.items():
        out = out.replace(old, new)

    while "__" in out:
        out = out.replace("__", "_")

    return out.strip("_")


def _to_scalar(value: Any) -> Any:
    """
    Convert NumPy scalar values to plain Python scalars when possible.
    """

    if isinstance(value, np.generic):
        return value.item()

    return value


def _is_missing_summary(summary: pd.DataFrame | None) -> bool:
    """
    Return True if a summary dataframe is None or empty.
    """

    return summary is None or summary.empty


def _check_one_row(summary: pd.DataFrame, name: str) -> None:
    """
    Require a summary dataframe to contain exactly one row.
    """

    if summary.empty:
        raise ValueError(f"{name} summary is empty.")

    if len(summary) != 1:
        raise ValueError(
            f"{name} summary must contain exactly one row. "
            f"Received {len(summary)} rows."
        )


# ---------------------------------------------------------------------
# Flattening helpers
# ---------------------------------------------------------------------


def flatten_one_row_summary(
    summary: pd.DataFrame,
    prefix: str,
    skip_cols: Iterable[str] = ("source",),
) -> dict[str, Any]:
    """
    Flatten a one-row summary dataframe into a dictionary with prefixed columns.

    Parameters
    ----------
    summary:
        One-row summary dataframe.

    prefix:
        Prefix added to every column.

    skip_cols:
        Columns that should not be copied.

    Returns
    -------
    dict
        Flattened summary dictionary.

    Example
    -------
    Input columns:
        source, thrust_total_mean, thrust_total_rms

    prefix:
        force_total

    Output keys:
        force_total_thrust_total_mean
        force_total_thrust_total_rms
    """

    _check_one_row(summary, prefix)

    row = summary.iloc[0]
    skip = set(skip_cols)

    out: dict[str, Any] = {}

    prefix_clean = sanitize_name(prefix)

    for col, value in row.items():
        if col in skip:
            continue

        out[f"{prefix_clean}_{sanitize_name(col)}"] = _to_scalar(value)

    return out


def flatten_summary_by_source(
    summary: pd.DataFrame,
    group_prefix: str,
    source_col: str = "source",
    skip_cols: Iterable[str] = ("source",),
) -> dict[str, Any]:
    """
    Flatten a multi-row summary dataframe using its source column.

    This is useful for force and power family summaries.

    Example
    -------
    force summary rows:

        source = total
        source = right_pec
        source = left_pec

    group_prefix = "force"

    Output columns:

        force_total_thrust_total_mean
        force_right_pec_thrust_total_mean
        force_left_pec_thrust_total_mean
    """

    if summary.empty:
        return {}

    if source_col not in summary.columns:
        raise KeyError(f"Summary dataframe is missing source column '{source_col}'.")

    out: dict[str, Any] = {}

    for _, row in summary.iterrows():
        source = sanitize_name(row[source_col])
        prefix = f"{sanitize_name(group_prefix)}_{source}"

        one_row = pd.DataFrame([row])
        out.update(
            flatten_one_row_summary(
                one_row,
                prefix=prefix,
                skip_cols=skip_cols,
            )
        )

    return out


def flatten_threshold_summary(
    threshold_summary: pd.DataFrame,
    group_prefix: str = "turning_threshold",
    threshold_col: str = "threshold_deg",
) -> dict[str, Any]:
    """
    Flatten a turning-threshold summary table.

    Example
    -------
    If threshold rows are 5, 10, 20, 30 degrees, output columns include:

        turning_threshold_5p0deg_reached
        turning_threshold_10p0deg_advance_at_threshold
        turning_threshold_20p0deg_transfer_at_threshold
    """

    if threshold_summary is None or threshold_summary.empty:
        return {}

    if threshold_col not in threshold_summary.columns:
        raise KeyError(
            f"Threshold summary is missing threshold column '{threshold_col}'."
        )

    out: dict[str, Any] = {}

    for _, row in threshold_summary.iterrows():
        threshold_value = row[threshold_col]
        threshold_name = f"{threshold_value:g}deg"
        prefix = f"{group_prefix}_{sanitize_name(threshold_name)}"

        for col, value in row.items():
            if col == threshold_col:
                continue

            out[f"{sanitize_name(prefix)}_{sanitize_name(col)}"] = _to_scalar(value)

    return out


# ---------------------------------------------------------------------
# Case-level combination from already-computed summaries
# ---------------------------------------------------------------------


def combine_case_summary_blocks(
    case_id: str,
    study_id: str | None = None,
    case_label: str | None = None,
    force_family_summary: pd.DataFrame | None = None,
    force_imbalance_summary: pd.DataFrame | None = None,
    power_family_summary: pd.DataFrame | None = None,
    power_imbalance_summary: pd.DataFrame | None = None,
    moment_summary: pd.DataFrame | None = None,
    kinematics_summary: pd.DataFrame | None = None,
    turning_summary: pd.DataFrame | None = None,
    turning_threshold_summary: pd.DataFrame | None = None,
    energy_summary: pd.DataFrame | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Combine precomputed metric-summary tables into one case-level row.

    Parameters
    ----------
    case_id:
        Case ID, such as 'asym_amp'.

    study_id:
        Study ID, such as 'post_steady_state_asymmetry_study'.

    case_label:
        Human-readable case label.

    force_family_summary:
        Output from summarize_force_family_metrics().

    force_imbalance_summary:
        Output from summarize_fin_imbalance_metrics().

    power_family_summary:
        Output from summarize_power_family_metrics().

    power_imbalance_summary:
        Output from summarize_fin_power_imbalance().

    moment_summary:
        Output from summarize_moment_metrics().

    kinematics_summary:
        Output from summarize_kinematic_metrics().

    turning_summary:
        Output from summarize_turning_metrics().

    turning_threshold_summary:
        Output from compute_turning_threshold_metrics().

    energy_summary:
        Output from compute_combined_energy_efficiency_metrics().

    extra_metadata:
        Optional additional metadata to include in the row.

    Returns
    -------
    pandas.DataFrame
        One-row case-level summary table.
    """

    row: dict[str, Any] = {
        "case_id": case_id,
    }

    if study_id is not None:
        row["study_id"] = study_id

    if case_label is not None:
        row["case_label"] = case_label

    if extra_metadata is not None:
        for key, value in extra_metadata.items():
            row[sanitize_name(key)] = _to_scalar(value)

    # Force-family summary: total, right_pec, left_pec.
    if not _is_missing_summary(force_family_summary):
        row.update(
            flatten_summary_by_source(
                force_family_summary,
                group_prefix="force",
                source_col="source",
            )
        )

    # Force imbalance summary: one row.
    if not _is_missing_summary(force_imbalance_summary):
        row.update(
            flatten_one_row_summary(
                force_imbalance_summary,
                prefix="force_imbalance",
            )
        )

    # Power-family summary: total, right_pec, left_pec.
    if not _is_missing_summary(power_family_summary):
        row.update(
            flatten_summary_by_source(
                power_family_summary,
                group_prefix="power",
                source_col="source",
            )
        )

    # Power imbalance summary: one row.
    if not _is_missing_summary(power_imbalance_summary):
        row.update(
            flatten_one_row_summary(
                power_imbalance_summary,
                prefix="power_imbalance",
            )
        )

    # Moment summary.
    if not _is_missing_summary(moment_summary):
        row.update(
            flatten_one_row_summary(
                moment_summary,
                prefix="moment",
            )
        )

    # Kinematics summary.
    if not _is_missing_summary(kinematics_summary):
        row.update(
            flatten_one_row_summary(
                kinematics_summary,
                prefix="kinematics",
            )
        )

    # Turning summary.
    if not _is_missing_summary(turning_summary):
        row.update(
            flatten_one_row_summary(
                turning_summary,
                prefix="turning",
            )
        )

    # Turning-threshold table.
    if not _is_missing_summary(turning_threshold_summary):
        row.update(
            flatten_threshold_summary(
                turning_threshold_summary,
                group_prefix="turning_threshold",
            )
        )

    # Combined energy summary.
    if not _is_missing_summary(energy_summary):
        row.update(
            flatten_one_row_summary(
                energy_summary,
                prefix="energy",
            )
        )

    return pd.DataFrame([row])


# ---------------------------------------------------------------------
# Case-level summary directly from metric-augmented dataframes
# ---------------------------------------------------------------------


def build_case_metric_summary(
    case_id: str,
    study_id: str | None = None,
    case_label: str | None = None,
    force_data: dict[str, pd.DataFrame] | None = None,
    force_imbalance_df: pd.DataFrame | None = None,
    power_data: dict[str, pd.DataFrame] | None = None,
    power_imbalance_df: pd.DataFrame | None = None,
    moment_df: pd.DataFrame | None = None,
    kinematics_df: pd.DataFrame | None = None,
    turning_df: pd.DataFrame | None = None,
    energy_summary: pd.DataFrame | None = None,
    turning_threshold_summary: pd.DataFrame | None = None,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    strict: bool = False,
    extra_metadata: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Build a one-row case-level metric summary from metric-augmented dataframes.

    This function calls the individual summary functions internally.

    Parameters
    ----------
    case_id:
        Case ID.

    study_id:
        Study ID.

    case_label:
        Human-readable case label.

    force_data:
        Dictionary containing force dataframes for sources such as:

            total
            right_pec
            left_pec

    force_imbalance_df:
        Output from compute_fin_force_imbalance().

    power_data:
        Dictionary containing power dataframes for sources such as:

            total
            right_pec
            left_pec

    power_imbalance_df:
        Output from compute_fin_power_imbalance().

    moment_df:
        Moment dataframe with moment metrics added.

    kinematics_df:
        Kinematics dataframe with kinematic metrics added.

    turning_df:
        Turning dataframe with AUV-style turning metrics added.

    energy_summary:
        Output from compute_combined_energy_efficiency_metrics().
        This is passed directly because it already combines several data sources.

    turning_threshold_summary:
        Output from compute_turning_threshold_metrics().

    start_cycle, end_cycle:
        Optional analysis cycle window.

    strict:
        If True, raise errors when an individual summary block fails.
        If False, skip failed blocks and record the error message in the row.

    extra_metadata:
        Optional metadata added to the row.

    Returns
    -------
    pandas.DataFrame
        One-row case-level metric summary.
    """

    errors: dict[str, str] = {}

    force_family_summary = None
    force_imbalance_summary = None
    power_family_summary = None
    power_imbalance_summary = None
    moment_summary = None
    kinematics_summary = None
    turning_summary = None

    # ------------------------------------------------------------
    # Force summaries
    # ------------------------------------------------------------

    if force_data is not None and len(force_data) > 0:
        try:
            from stingray_pp.force_metrics import summarize_force_family_metrics

            force_family_summary = summarize_force_family_metrics(
                force_data,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
        except Exception as exc:
            if strict:
                raise
            errors["force_family_summary_error"] = str(exc)

    if force_imbalance_df is not None and not force_imbalance_df.empty:
        try:
            from stingray_pp.force_metrics import summarize_fin_imbalance_metrics

            force_imbalance_summary = summarize_fin_imbalance_metrics(
                force_imbalance_df,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
        except Exception as exc:
            if strict:
                raise
            errors["force_imbalance_summary_error"] = str(exc)

    # ------------------------------------------------------------
    # Power summaries
    # ------------------------------------------------------------

    if power_data is not None and len(power_data) > 0:
        try:
            from stingray_pp.energy_metrics import summarize_power_family_metrics

            power_family_summary = summarize_power_family_metrics(
                power_data,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
        except Exception as exc:
            if strict:
                raise
            errors["power_family_summary_error"] = str(exc)

    if power_imbalance_df is not None and not power_imbalance_df.empty:
        try:
            from stingray_pp.energy_metrics import summarize_fin_power_imbalance

            power_imbalance_summary = summarize_fin_power_imbalance(
                power_imbalance_df,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
        except Exception as exc:
            if strict:
                raise
            errors["power_imbalance_summary_error"] = str(exc)

    # ------------------------------------------------------------
    # Moment summary
    # ------------------------------------------------------------

    if moment_df is not None and not moment_df.empty:
        try:
            from stingray_pp.moment_metrics import summarize_moment_metrics

            moment_summary = summarize_moment_metrics(
                moment_df,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
        except Exception as exc:
            if strict:
                raise
            errors["moment_summary_error"] = str(exc)

    # ------------------------------------------------------------
    # Kinematics summary
    # ------------------------------------------------------------

    if kinematics_df is not None and not kinematics_df.empty:
        try:
            from stingray_pp.kinematics_metrics import summarize_kinematic_metrics

            kinematics_summary = summarize_kinematic_metrics(
                kinematics_df,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
        except Exception as exc:
            if strict:
                raise
            errors["kinematics_summary_error"] = str(exc)

    # ------------------------------------------------------------
    # Turning summary
    # ------------------------------------------------------------

    if turning_df is not None and not turning_df.empty:
        try:
            from stingray_pp.turning_metrics import summarize_turning_metrics

            turning_summary = summarize_turning_metrics(
                turning_df,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
        except Exception as exc:
            if strict:
                raise
            errors["turning_summary_error"] = str(exc)

    metadata = dict(extra_metadata or {})
    metadata.update(errors)

    return combine_case_summary_blocks(
        case_id=case_id,
        study_id=study_id,
        case_label=case_label,
        force_family_summary=force_family_summary,
        force_imbalance_summary=force_imbalance_summary,
        power_family_summary=power_family_summary,
        power_imbalance_summary=power_imbalance_summary,
        moment_summary=moment_summary,
        kinematics_summary=kinematics_summary,
        turning_summary=turning_summary,
        turning_threshold_summary=turning_threshold_summary,
        energy_summary=energy_summary,
        extra_metadata=metadata,
    )


# ---------------------------------------------------------------------
# Study-level summary utilities
# ---------------------------------------------------------------------


def combine_case_metric_summaries(
    summaries: list[pd.DataFrame],
    sort_by: str | None = "plot_order",
) -> pd.DataFrame:
    """
    Combine multiple one-row case summaries into one study-level table.

    Parameters
    ----------
    summaries:
        List of one-row case summary dataframes.

    sort_by:
        Optional column used for sorting if available.

    Returns
    -------
    pandas.DataFrame
        Study-level summary table.
    """

    valid = [df for df in summaries if df is not None and not df.empty]

    if len(valid) == 0:
        raise ValueError("No valid case summaries provided.")

    out = pd.concat(valid, ignore_index=True)

    if sort_by is not None and sort_by in out.columns:
        out = out.sort_values(sort_by).reset_index(drop=True)

    return out


def add_reference_normalized_columns(
    summary_df: pd.DataFrame,
    reference_case_id: str,
    columns: list[str] | None = None,
    case_col: str = "case_id",
    suffix: str = "_norm_ref",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add columns normalized by a reference case.

    Parameters
    ----------
    summary_df:
        Study-level summary table.

    reference_case_id:
        Baseline case ID.

    columns:
        Columns to normalize. If None, normalize all numeric columns except
        obvious metadata columns.

    case_col:
        Column containing case IDs.

    suffix:
        Suffix added to normalized columns.

    eps:
        Small value used to avoid division by zero.

    Returns
    -------
    pandas.DataFrame
        Copy of summary_df with additional normalized columns.
    """

    if case_col not in summary_df.columns:
        raise KeyError(f"Summary dataframe is missing case column '{case_col}'.")

    out = summary_df.copy()

    ref_rows = out.loc[out[case_col] == reference_case_id]

    if ref_rows.empty:
        raise ValueError(
            f"Reference case '{reference_case_id}' not found in summary dataframe."
        )

    ref = ref_rows.iloc[0]

    if columns is None:
        metadata_cols = {
            "case_id",
            "study_id",
            "case_label",
            "plot_order",
        }

        columns = [
            col
            for col in out.select_dtypes(include=[np.number]).columns
            if col not in metadata_cols
        ]

    for col in columns:
        if col not in out.columns:
            continue

        ref_value = ref[col]

        if pd.isna(ref_value) or abs(float(ref_value)) <= eps:
            out[f"{col}{suffix}"] = np.nan
            continue

        out[f"{col}{suffix}"] = out[col] / float(ref_value)

    return out


def add_common_comparison_columns(
    summary_df: pd.DataFrame,
    reference_case_id: str,
    case_col: str = "case_id",
    eps: float = 1.0e-12,
) -> pd.DataFrame:
    """
    Add commonly useful comparison columns for paper figures.

    This function looks for known column names and adds normalized or composite
    metrics when possible.

    Examples of added columns:
        speed_retention
        speed_loss_fraction
        yaw_response_per_power
        yaw_authority_per_power
        lateral_force_per_power
    """

    out = summary_df.copy()

    if case_col not in out.columns:
        raise KeyError(f"Summary dataframe is missing case column '{case_col}'.")

    ref_rows = out.loc[out[case_col] == reference_case_id]

    if ref_rows.empty:
        raise ValueError(
            f"Reference case '{reference_case_id}' not found in summary dataframe."
        )

    ref = ref_rows.iloc[0]

    def maybe_ratio(new_col: str, num_col: str, den_col: str) -> None:
        if num_col in out.columns and den_col in out.columns:
            out[new_col] = np.where(
                np.abs(out[den_col].to_numpy(dtype=float)) > eps,
                out[num_col].to_numpy(dtype=float)
                / out[den_col].to_numpy(dtype=float),
                np.nan,
            )

    # Common speed retention columns.
    speed_candidates = [
        "energy_mean_forward_speed",
        "kinematics_u_forward_mean",
        "turning_u_forward_mean",
    ]

    for speed_col in speed_candidates:
        if speed_col in out.columns and speed_col in ref:
            ref_speed = float(ref[speed_col])

            if abs(ref_speed) > eps:
                out[f"{speed_col}_retention"] = out[speed_col] / ref_speed
                out[f"{speed_col}_loss_fraction"] = 1.0 - out[f"{speed_col}_retention"]

    # Useful aliases/composites if relevant columns exist.
    maybe_ratio(
        "summary_yaw_rate_rms_per_power",
        "kinematics_yaw_rate_maneuver_rms",
        "energy_mean_input_power",
    )

    maybe_ratio(
        "summary_yaw_authority_per_power",
        "moment_yaw_moment_maneuver_mean",
        "energy_mean_input_power",
    )

    maybe_ratio(
        "summary_lateral_force_per_power",
        "force_total_lateral_maneuver_total_mean",
        "energy_mean_input_power",
    )

    maybe_ratio(
        "summary_turn_angle_per_energy",
        "turning_turn_angle_window",
        "energy_energy_input",
    )

    maybe_ratio(
        "summary_lateral_impulse_per_energy",
        "force_total_lateral_maneuver_total_impulse",
        "energy_energy_input",
    )

    maybe_ratio(
        "summary_yaw_impulse_per_energy",
        "moment_yaw_moment_maneuver_impulse",
        "energy_energy_input",
    )

    if (
        "kinematics_yaw_rate_maneuver_rms" in out.columns
        and "energy_mean_input_power" in out.columns
    ):
        out["summary_maneuvering_effectiveness_index"] = np.where(
            np.abs(out["energy_mean_input_power"].to_numpy(dtype=float)) > eps,
            out["kinematics_yaw_rate_maneuver_rms"].to_numpy(dtype=float)
            / out["energy_mean_input_power"].to_numpy(dtype=float),
            np.nan,
        )

    return out


# ---------------------------------------------------------------------
# File I/O helpers
# ---------------------------------------------------------------------


def save_case_metric_summary(
    summary: pd.DataFrame,
    output_file: str | Path,
    index: bool = False,
) -> Path:
    """
    Save a case-level metric summary to CSV.

    Parameters
    ----------
    summary:
        One-row case summary.

    output_file:
        Output CSV path.

    index:
        Whether to save the pandas index.

    Returns
    -------
    pathlib.Path
        Resolved output path.
    """

    output_file = Path(output_file).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(output_file, index=index)

    return output_file


def save_study_metric_summary(
    summary: pd.DataFrame,
    output_file: str | Path,
    index: bool = False,
) -> Path:
    """
    Save a study-level metric summary to CSV.
    """

    return save_case_metric_summary(
        summary,
        output_file=output_file,
        index=index,
    )


def load_metric_summary(file_path: str | Path) -> pd.DataFrame:
    """
    Load a metric-summary CSV file.
    """

    file_path = Path(file_path).expanduser().resolve()

    if not file_path.exists():
        raise FileNotFoundError(f"Metric summary file not found: {file_path}")

    return pd.read_csv(file_path)


# ---------------------------------------------------------------------
# Column filtering helpers
# ---------------------------------------------------------------------


def select_metric_columns(
    summary_df: pd.DataFrame,
    contains: str | list[str],
    include_metadata: bool = True,
) -> pd.DataFrame:
    """
    Select columns whose names contain one or more substrings.

    Parameters
    ----------
    summary_df:
        Summary dataframe.

    contains:
        String or list of strings to search for.

    include_metadata:
        If True, include case_id, study_id, case_label, and plot_order when present.

    Returns
    -------
    pandas.DataFrame
        Filtered dataframe.
    """

    if isinstance(contains, str):
        terms = [contains]
    else:
        terms = contains

    terms = [term.lower() for term in terms]

    selected = [
        col
        for col in summary_df.columns
        if any(term in col.lower() for term in terms)
    ]

    metadata_cols = [
        col
        for col in ["case_id", "study_id", "case_label", "plot_order"]
        if col in summary_df.columns
    ]

    if include_metadata:
        selected = metadata_cols + [col for col in selected if col not in metadata_cols]

    return summary_df[selected]


def list_metric_groups(summary_df: pd.DataFrame) -> list[str]:
    """
    Return top-level metric groups based on column prefixes.

    Example groups:
        force
        power
        moment
        kinematics
        turning
        energy
    """

    groups = set()

    metadata_cols = {"case_id", "study_id", "case_label", "plot_order"}

    for col in summary_df.columns:
        if col in metadata_cols:
            continue

        groups.add(col.split("_")[0])

    return sorted(groups)

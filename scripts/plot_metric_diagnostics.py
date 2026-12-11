#!/usr/bin/env python3
"""
plot_metric_diagnostics.py

Generate diagnostic plots from processed TXT-based metrics.

This script is intended for metric validation, not final paper figure generation.
It helps check:

    - coordinate-transform signs
    - maneuver-direction signs
    - thrust/drag decomposition
    - lateral maneuvering force decomposition
    - yaw moment authority
    - kinematic response
    - turning metrics
    - energy/cost metrics
    - right-left fin imbalance trends

Example usage
-------------

Process one full study:

    PYTHONPATH=src python scripts/plot_metric_diagnostics.py \\
        --paths configs/paths.local.yaml \\
        --study post_steady_state_asymmetry_study

Process one case:

    PYTHONPATH=src python scripts/plot_metric_diagnostics.py \\
        --paths configs/paths.local.yaml \\
        --case asym_amp

Process a selected case subset inside one study:

    PYTHONPATH=src python scripts/plot_metric_diagnostics.py \\
        --paths configs/paths.local.yaml \\
        --study post_steady_state_asymmetry_study \\
        --cases asym_inline asym_amp

Limit to selected categories:

    PYTHONPATH=src python scripts/plot_metric_diagnostics.py \\
        --paths configs/paths.local.yaml \\
        --study control_surface_study \\
        --categories kinematics turning energy

Override cycle window:

    PYTHONPATH=src python scripts/plot_metric_diagnostics.py \\
        --paths configs/paths.local.yaml \\
        --study post_steady_state_asymmetry_study \\
        --start-cycle 1.0 \\
        --end-cycle 3.0

Audit case-configured temporary filters by disabling them:

    PYTHONPATH=src python scripts/plot_metric_diagnostics.py \\
        --paths configs/paths.local.yaml \\
        --case startup_freq \\
        --disable-temporary-filters
"""

from __future__ import annotations

import argparse
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.config import (
    get_case,
    get_reference_case_id,
    get_study_case_ids,
    get_studies,
    load_project_config,
    validate_config,
)
from stingray_pp.paths import get_study_figures_dir
from stingray_pp.phase_utils import (
    get_study_cycle_average_window,
    get_study_cycle_window,
    get_study_maneuver_signs,
)
from stingray_pp.processed_io import (
    load_processed_case,
    load_processed_for_cases,
    load_processed_for_study,
    load_study_metric_summary,
    load_case_summaries_for_study,
)
from stingray_pp.signal_filter import uniform_hampel_filter_dataframe
from stingray_pp.energy_metrics import compute_combined_energy_efficiency_metrics
from stingray_pp.legacy_diagnostics import (
    LEGACY_FRAME_STEP_TIME,
    LEGACY_TRAJECTORY_END_TIME,
    plot_legacy_frames,
    plot_legacy_static_diagnostics,
)
from stingray_pp.phase_diagnostics import (
    PHASE_FILTER_COLUMNS,
    plot_phase_diagnostics,
)
from stingray_pp.metric_summary import (
    add_common_comparison_columns,
    add_reference_normalized_columns,
    build_case_metric_summary,
    combine_case_metric_summaries,
    save_study_metric_summary,
)
from stingray_pp.plotting import (
    apply_plot_style,
    create_figure,
    format_axes,
    format_legend,
    get_case_color,
    get_case_label,
    get_case_plot_kwargs,
    label_for,
    plot_metric_bar,
    plot_overlay_time_history,
    plot_overlay_trajectory,
    save_figure,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------


ALL_CATEGORIES = [
    "force",
    "moment",
    "kinematics",
    "turning",
    "energy",
    "imbalance",
    "summary",
]

OPTIONAL_CATEGORIES = ["stability", "phase", "legacy", "frames"]


def expand_categories(categories: list[str]) -> list[str]:
    """Expand 'all' without dropping explicitly requested optional plots."""
    expanded = []
    for category in categories:
        for name in ALL_CATEGORIES if category == "all" else [category]:
            if name not in expanded:
                expanded.append(name)
    return expanded


DEFAULT_ZOOM_START_CYCLE = 8.0
DEFAULT_ZOOM_END_CYCLE = 14.0


DIAGNOSTIC_SPECS: dict[str, list[dict[str, str]]] = {
    "stability": [
        {
            "data_key": "kinematics",
            "y_col": "U_forward",
            "ylabel": r"$U~(L~\mathrm{s}^{-1})$",
            "filename": "forward_velocity",
        },
        {
            "data_key": "kinematics",
            "y_col": "U_lateral_maneuver",
            "ylabel": r"$W~(L~\mathrm{s}^{-1})$",
            "filename": "spanwise_velocity",
        },
        {
            "data_key": "kinematics",
            "y_col": "A_forward",
            "ylabel": r"$a_x~(L~\mathrm{s}^{-2})$",
            "filename": "forward_acceleration",
        },
        {
            "data_key": "kinematics",
            "y_col": "A_lateral_maneuver",
            "ylabel": r"$a_z~(L~\mathrm{s}^{-2})$",
            "filename": "spanwise_acceleration",
        },
        {
            "data_key": "kinematics",
            "y_col": "yaw_rate_maneuver",
            "ylabel": r"$\omega_y~(\mathrm{s}^{-1})$",
            "filename": "yaw_rate",
        },
        {
            "data_key": "force_total",
            "y_col": "Fx",
            "ylabel": r"$F_x$",
            "filename": "streamwise_force",
        },
        {
            "data_key": "force_total",
            "y_col": "Fz",
            "ylabel": r"$F_z$",
            "filename": "spanwise_force",
        },
        {
            "data_key": "moment",
            "y_col": "yaw_moment_maneuver",
            "ylabel": r"$M_{\mathrm{yaw}}$",
            "filename": "yaw_moment",
        },
        {
            "data_key": "power_total",
            "y_col": "P_input",
            "ylabel": r"$P_{\mathrm{in}}$",
            "filename": "input_power",
        },
    ],
    "force": [
        {
            "data_key": "force_total",
            "y_col": "Fx",
            "ylabel": r"$F_x$",
            "filename": "force_total_Fx",
        },
        {
            "data_key": "force_total",
            "y_col": "thrust_total",
            "ylabel": r"$T$",
            "filename": "force_total_thrust",
        },
        {
            "data_key": "force_total",
            "y_col": "drag_total",
            "ylabel": r"$D$",
            "filename": "force_total_drag",
        },
        {
            "data_key": "force_total",
            "y_col": "Fz",
            "ylabel": r"$F_z$",
            "filename": "force_total_Fz",
        },
        {
            "data_key": "force_total",
            "y_col": "lateral_maneuver_total",
            "ylabel": r"$F_{\mathrm{man}}$",
            "filename": "force_total_lateral_maneuver",
        },
        {
            "data_key": "force_total",
            "y_col": "lateral_opposing_total",
            "ylabel": r"$F_{\mathrm{opp}}$",
            "filename": "force_total_lateral_opposing",
        },
        {
            "data_key": "force_total",
            "y_col": "thrust_pressure",
            "ylabel": r"$T_p$",
            "filename": "force_total_pressure_thrust",
        },
        {
            "data_key": "force_total",
            "y_col": "thrust_viscous",
            "ylabel": r"$T_v$",
            "filename": "force_total_viscous_thrust",
        },
        {
            "data_key": "force_total",
            "y_col": "lateral_maneuver_pressure",
            "ylabel": r"$F_{\mathrm{man},p}$",
            "filename": "force_total_pressure_lateral_maneuver",
        },
        {
            "data_key": "force_total",
            "y_col": "lateral_maneuver_viscous",
            "ylabel": r"$F_{\mathrm{man},v}$",
            "filename": "force_total_viscous_lateral_maneuver",
        },
    ],
    "moment": [
        {
            "data_key": "moment",
            "y_col": "My",
            "ylabel": r"$M_y$",
            "filename": "moment_My",
        },
        {
            "data_key": "moment",
            "y_col": "yaw_moment_signed",
            "ylabel": r"$M_{\psi}$",
            "filename": "moment_yaw_signed",
        },
        {
            "data_key": "moment",
            "y_col": "yaw_moment_maneuver",
            "ylabel": r"$M_{\mathrm{yaw}}$",
            "filename": "moment_yaw_authority",
        },
        {
            "data_key": "moment",
            "y_col": "yaw_moment_opposing",
            "ylabel": r"$M_{\mathrm{opp}}$",
            "filename": "moment_yaw_opposing",
        },
        {
            "data_key": "moment",
            "y_col": "roll_to_yaw_moment_ratio",
            "ylabel": r"$M_x/M_y$",
            "filename": "moment_roll_to_yaw_ratio",
        },
        {
            "data_key": "moment",
            "y_col": "pitch_to_yaw_moment_ratio",
            "ylabel": r"$M_z/M_y$",
            "filename": "moment_pitch_to_yaw_ratio",
        },
    ],
    "kinematics": [
        {
            "data_key": "kinematics",
            "y_col": "U_forward",
            "ylabel": r"$U~(L~\mathrm{s}^{-1})$",
            "filename": "kinematics_forward_speed",
        },
        {
            "data_key": "kinematics",
            "y_col": "U_lateral_maneuver",
            "ylabel": r"$W~(L~\mathrm{s}^{-1})$",
            "filename": "kinematics_lateral_velocity",
        },
        {
            "data_key": "kinematics",
            "y_col": "yaw_rate_maneuver",
            "ylabel": r"$\omega_y~(\mathrm{s}^{-1})$",
            "filename": "kinematics_yaw_rate",
        },
        {
            "data_key": "kinematics",
            "y_col": "yaw_rate_maneuver_positive",
            "ylabel": r"$\omega_{y,+}~(\mathrm{s}^{-1})$",
            "filename": "kinematics_positive_yaw_rate",
        },
        {
            "data_key": "kinematics",
            "y_col": "yaw_angle_maneuver_deg",
            "ylabel": r"$\psi~({}^{\circ})$",
            "filename": "kinematics_yaw_angle",
        },
        {
            "data_key": "kinematics",
            "y_col": "lateral_displacement_maneuver",
            "ylabel": r"$z_{\mathrm{man}}/L$",
            "filename": "kinematics_lateral_displacement",
        },
        {
            "data_key": "kinematics",
            "y_col": "roll_to_yaw_rate_ratio",
            "ylabel": r"$\omega_x/\omega_y$",
            "filename": "kinematics_roll_to_yaw_ratio",
        },
        {
            "data_key": "kinematics",
            "y_col": "pitch_to_yaw_rate_ratio",
            "ylabel": r"$\omega_z/\omega_y$",
            "filename": "kinematics_pitch_to_yaw_ratio",
        },
    ],
    "turning": [
        {
            "data_key": "turning",
            "y_col": "advance",
            "ylabel": r"$A/L$",
            "filename": "turning_advance",
        },
        {
            "data_key": "turning",
            "y_col": "transfer",
            "ylabel": r"$T_r/L$",
            "filename": "turning_transfer",
        },
        {
            "data_key": "turning",
            "y_col": "turning_radius_yaw_rate",
            "ylabel": r"$R$",
            "filename": "turning_radius_yaw_rate",
        },
        {
            "data_key": "turning",
            "y_col": "turning_radius_yaw_rate_over_L",
            "ylabel": r"$R/L$",
            "filename": "turning_radius_yaw_rate_over_L",
        },
        {
            "data_key": "turning",
            "y_col": "drift_angle_maneuver_deg",
            "ylabel": r"$\beta~({}^{\circ})$",
            "filename": "turning_drift_angle",
        },
        {
            "data_key": "turning",
            "y_col": "path_efficiency_horizontal",
            "ylabel": r"$\eta_{\mathrm{path}}$",
            "filename": "turning_path_efficiency",
        },
        {
            "data_key": "turning",
            "y_col": "turn_angle_per_forward_distance",
            "ylabel": r"$\Delta\psi/A$",
            "filename": "turning_angle_per_advance",
        },
    ],
    "energy": [
        {
            "data_key": "power_total",
            "y_col": "P",
            "ylabel": r"$P$",
            "filename": "energy_power_signed",
        },
        {
            "data_key": "power_total",
            "y_col": "P_input",
            "ylabel": r"$P_{\mathrm{in}}$",
            "filename": "energy_input_power",
        },
        {
            "data_key": "power_total",
            "y_col": "cumulative_energy_input",
            "ylabel": r"$E_{\mathrm{in}}$",
            "filename": "energy_cumulative_input",
        },
        {
            "data_key": "power_total",
            "y_col": "Px_abs_fraction",
            "ylabel": r"$|P_x|$ fraction",
            "filename": "energy_Px_fraction",
        },
        {
            "data_key": "power_total",
            "y_col": "Py_abs_fraction",
            "ylabel": r"$|P_y|$ fraction",
            "filename": "energy_Py_fraction",
        },
        {
            "data_key": "power_total",
            "y_col": "Pz_abs_fraction",
            "ylabel": r"$|P_z|$ fraction",
            "filename": "energy_Pz_fraction",
        },
    ],
    "imbalance": [
        {
            "data_key": "force_fin_imbalance",
            "y_col": "thrust_total_right_minus_left",
            "ylabel": r"$\Delta T_{R-L}$",
            "filename": "imbalance_thrust_right_minus_left",
        },
        {
            "data_key": "force_fin_imbalance",
            "y_col": "lateral_maneuver_total_right_minus_left",
            "ylabel": r"$\Delta F_{\mathrm{man},R-L}$",
            "filename": "imbalance_lateral_maneuver_right_minus_left",
        },
        {
            "data_key": "force_fin_imbalance",
            "y_col": "Fz_imbalance_norm",
            "ylabel": r"$\Delta F_z/(|F_{z,R}|+|F_{z,L}|)$",
            "filename": "imbalance_Fz_norm",
        },
        {
            "data_key": "force_fin_imbalance",
            "y_col": "lateral_maneuver_total_imbalance_norm",
            "ylabel": r"$\Delta F_{\mathrm{man}}/(|F_{\mathrm{man},R}|+|F_{\mathrm{man},L}|)$",
            "filename": "imbalance_lateral_maneuver_norm",
        },
        {
            "data_key": "power_fin_imbalance",
            "y_col": "P_input_right_minus_left",
            "ylabel": r"$\Delta P_{\mathrm{in},R-L}$",
            "filename": "imbalance_power_input_right_minus_left",
        },
        {
            "data_key": "power_fin_imbalance",
            "y_col": "P_input_imbalance_norm",
            "ylabel": r"$\Delta P_{\mathrm{in}}/(|P_{\mathrm{in},R}|+|P_{\mathrm{in},L}|)$",
            "filename": "imbalance_power_input_norm",
        },
    ],
}


SUMMARY_BAR_METRICS = [
    {
        "metric_col": "kinematics_u_forward_mean",
        "ylabel": r"$\overline{U}~(L~\mathrm{s}^{-1})$",
        "filename": "summary_mean_forward_speed",
    },
    {
        "metric_col": "kinematics_yaw_rate_maneuver_rms",
        "ylabel": r"$\omega_{y,\mathrm{rms}}~(\mathrm{s}^{-1})$",
        "filename": "summary_yaw_rate_rms",
    },
    {
        "metric_col": "turning_turn_angle_window_deg",
        "ylabel": r"$\Delta\psi~({}^{\circ})$",
        "filename": "summary_turn_angle",
    },
    {
        "metric_col": "turning_transfer_window",
        "ylabel": r"$T_r/L$",
        "filename": "summary_transfer",
    },
    {
        "metric_col": "force_total_thrust_total_mean",
        "ylabel": r"$\overline{T}$",
        "filename": "summary_mean_thrust",
    },
    {
        "metric_col": "force_total_lateral_maneuver_total_mean",
        "ylabel": r"$\overline{F}_{\mathrm{man}}$",
        "filename": "summary_lateral_force",
    },
    {
        "metric_col": "moment_yaw_moment_maneuver_mean",
        "ylabel": r"$\overline{M}_{\mathrm{yaw}}$",
        "filename": "summary_yaw_moment_authority",
    },
    {
        "metric_col": "energy_mean_input_power",
        "ylabel": r"$\overline{P}_{\mathrm{in}}$",
        "filename": "summary_mean_input_power",
    },
    {
        "metric_col": "summary_yaw_rate_rms_per_power",
        "ylabel": r"$\omega_{y,\mathrm{rms}}/\overline{P}_{\mathrm{in}}$",
        "filename": "summary_yaw_rate_per_power",
    },
    {
        "metric_col": "summary_yaw_authority_per_power",
        "ylabel": r"$\overline{M}_{\mathrm{yaw}}/\overline{P}_{\mathrm{in}}$",
        "filename": "summary_yaw_authority_per_power",
    },
    {
        "metric_col": "summary_lateral_force_per_power",
        "ylabel": r"$\overline{F}_{\mathrm{man}}/\overline{P}_{\mathrm{in}}$",
        "filename": "summary_lateral_force_per_power",
    },
]


FINWISE_FORCE_BAR_METRICS = [
    {
        "y_col": "Fx",
        "ylabel": r"$\overline{F}_x$",
        "filename": "cycleavg_finwise_Fx",
    },
    {
        "y_col": "Fz",
        "ylabel": r"$\overline{F}_z$",
        "filename": "cycleavg_finwise_Fz",
    },
    {
        "y_col": "thrust_total",
        "ylabel": r"$\overline{T}$",
        "filename": "cycleavg_finwise_thrust",
    },
    {
        "y_col": "drag_total",
        "ylabel": r"$\overline{D}$",
        "filename": "cycleavg_finwise_drag",
    },
    {
        "y_col": "lateral_maneuver_total",
        "ylabel": r"$\overline{F}_{\mathrm{man}}$",
        "filename": "cycleavg_finwise_lateral_maneuver",
    },
    {
        "y_col": "lateral_opposing_total",
        "ylabel": r"$\overline{F}_{\mathrm{opp}}$",
        "filename": "cycleavg_finwise_lateral_opposing",
    },
    {
        "y_col": "net_lateral_force_signed",
        "ylabel": r"$\overline{F}_{z,\mathrm{signed}}$",
        "filename": "cycleavg_finwise_net_lateral_signed",
    },
]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def filter_cycle_window(
    df: pd.DataFrame,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    cycle_col: str = "cycle",
) -> pd.DataFrame:
    """
    Filter dataframe by cycle window if cycle column exists.
    """

    if df is None or df.empty:
        return pd.DataFrame()

    if start_cycle is None and end_cycle is None:
        return df.copy()

    if cycle_col not in df.columns:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    if start_cycle is not None:
        mask = mask & (df[cycle_col] >= start_cycle)

    if end_cycle is not None:
        mask = mask & (df[cycle_col] <= end_cycle)

    return df.loc[mask].copy().reset_index(drop=True)


def apply_case_approved_plot_window(
    config: dict[str, Any],
    case_id: str,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Restrict one case to the data interval approved for plotting."""

    if df is None or df.empty:
        return pd.DataFrame()

    if not config.get("_approved_plot_windows_enabled", True):
        return df.copy()

    settings = get_case(config, case_id).get("approved_plot_window", {})
    if not settings:
        return df.copy()

    start_cycle = settings.get("start_cycle")
    end_cycle = settings.get("end_cycle")
    if (
        start_cycle is not None
        and end_cycle is not None
        and float(end_cycle) <= float(start_cycle)
    ):
        raise ValueError(
            f"Invalid approved_plot_window for {case_id}: "
            f"start_cycle={start_cycle}, end_cycle={end_cycle}"
        )
    return filter_cycle_window(
        df,
        start_cycle=None if start_cycle is None else float(start_cycle),
        end_cycle=None if end_cycle is None else float(end_cycle),
    )


def cycle_window_suffix(
    start_cycle: float | None,
    end_cycle: float | None,
) -> str:
    """
    Return a compact filename suffix for a cycle window.
    """

    def fmt(value: float | None, fallback: str) -> str:
        if value is None:
            return fallback
        return f"{value:g}".replace(".", "p")

    return f"tT{fmt(start_cycle, 'start')}_{fmt(end_cycle, 'end')}"


def time_axis_xlim(
    x_col: str,
    start_cycle: float | None,
    end_cycle: float | None,
) -> tuple[float | None, float | None] | None:
    """
    Return nonnegative x-limits for time/cycle diagnostic plots.
    """

    if x_col == "cycle":
        left = 0.0 if start_cycle is None else max(0.0, start_cycle)
        return left, end_cycle

    if x_col == "time":
        return 0.0, None

    return None


def nonempty_data_dict(
    bundle: dict[str, pd.DataFrame],
    keys: list[str],
    prefix: str,
) -> dict[str, pd.DataFrame]:
    """
    Extract nonempty source dataframes from a processed case bundle.
    """

    out: dict[str, pd.DataFrame] = {}

    for key in keys:
        df = bundle.get(f"{prefix}_{key}", pd.DataFrame())
        if df is not None and not df.empty:
            out[key] = df

    return out


def compute_cycle_average_summary(
    config: dict[str, Any],
    study_id: str,
    case_ids: list[str],
    start_cycle: float | None,
    end_cycle: float | None,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Compute a study summary directly from processed histories.

    This keeps cycle-averaged diagnostic bars synchronized with the configured
    post-transient averaging window, even if older summary CSVs exist.
    """

    signs = get_study_maneuver_signs(config, study_id)
    reference_case = get_reference_case_id(config, study_id)
    summaries: list[pd.DataFrame] = []

    for case_id in case_ids:
        bundle = load_processed_case(config, case_id, required=False)
        bundle = {
            key: apply_case_approved_plot_window(config, case_id, df)
            for key, df in bundle.items()
        }
        case_info = get_case(config, case_id)

        force_data = nonempty_data_dict(
            bundle,
            keys=["total", "right_pec", "left_pec"],
            prefix="force",
        )
        power_data = nonempty_data_dict(
            bundle,
            keys=["total", "right_pec", "left_pec"],
            prefix="power",
        )

        energy_summary = None
        power_total = power_data.get("total")

        if power_total is not None and not power_total.empty:
            try:
                energy_summary = compute_combined_energy_efficiency_metrics(
                    power_df=power_total,
                    kinematics_df=bundle.get("kinematics", pd.DataFrame()),
                    force_df=force_data.get("total"),
                    moment_df=bundle.get("moment", pd.DataFrame()),
                    start_cycle=start_cycle,
                    end_cycle=end_cycle,
                    lateral_direction_sign=signs["lateral_direction_sign"],
                    yaw_direction_sign=signs["yaw_direction_sign"],
                )
            except Exception as exc:
                if strict:
                    raise
                print(f"  warning: post-8 energy summary failed for {case_id}: {exc}")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                summary = build_case_metric_summary(
                    case_id=case_id,
                    study_id=study_id,
                    case_label=case_info.get("label", case_id),
                    force_data=force_data,
                    force_imbalance_df=bundle.get(
                        "force_fin_imbalance",
                        pd.DataFrame(),
                    ),
                    power_data=power_data,
                    power_imbalance_df=bundle.get(
                        "power_fin_imbalance",
                        pd.DataFrame(),
                    ),
                    moment_df=bundle.get("moment", pd.DataFrame()),
                    kinematics_df=bundle.get("kinematics", pd.DataFrame()),
                    turning_df=bundle.get("turning", pd.DataFrame()),
                    energy_summary=energy_summary,
                    turning_threshold_summary=None,
                    start_cycle=start_cycle,
                    end_cycle=end_cycle,
                    strict=strict,
                    extra_metadata={
                        "plot_order": case_info.get("plot_order", 999),
                        "case_type": case_info.get("case_type", ""),
                        "analysis_start_cycle": start_cycle,
                        "analysis_end_cycle": end_cycle,
                        "summary_source": "diagnostic_cycle_average",
                    },
                )
            summaries.append(summary)
        except Exception as exc:
            if strict:
                raise
            print(f"  warning: post-8 summary failed for {case_id}: {exc}")

    if not summaries:
        return pd.DataFrame()

    out = combine_case_metric_summaries(summaries, sort_by="plot_order")

    if reference_case is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
                out = add_reference_normalized_columns(
                    out,
                    reference_case_id=reference_case,
                )
                out = add_common_comparison_columns(
                    out,
                    reference_case_id=reference_case,
                )
        except Exception as exc:
            if strict:
                raise
            print(f"  warning: post-8 reference metrics failed: {exc}")

    return out


def get_output_dir(
    config: dict[str, Any],
    study_id: str,
    output_subfolder: str,
    create: bool = True,
) -> Path:
    """
    Return output directory for diagnostic figures.
    """

    return get_study_figures_dir(
        config,
        study_id,
        subfolder=output_subfolder,
        create=create,
    )


def save_diag_figure(
    fig: plt.Figure,
    output_dir: Path,
    filename: str,
    config: dict[str, Any],
) -> None:
    """
    Save diagnostic figure using project save settings.
    """

    saved = save_figure(
        fig,
        output_dir / filename,
        config,
        close=True,
    )

    for path in saved:
        print(f"  saved: {path}")


def load_data_by_case(
    config: dict[str, Any],
    case_ids: list[str],
    data_key: str,
    required: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Load one processed-data type for multiple cases.
    """

    return load_processed_for_cases(
        config,
        case_ids=case_ids,
        data_key=data_key,
        required=required,
    )


def prepare_data_for_plot(
    data_by_case: dict[str, pd.DataFrame],
    start_cycle: float | None,
    end_cycle: float | None,
) -> dict[str, pd.DataFrame]:
    """
    Apply cycle-window filtering to all case dataframes.
    """

    return {
        case_id: filter_cycle_window(df, start_cycle=start_cycle, end_cycle=end_cycle)
        for case_id, df in data_by_case.items()
        if df is not None and not df.empty
    }


LEGACY_FILTER_COLUMNS: dict[str, list[str]] = {
    "force_total": ["iteration", "Fx", "Fy", "Fz", "thrust_total"],
    "force_right_pec": ["Fx", "Fy", "Fz", "thrust_total"],
    "force_left_pec": ["Fx", "Fy", "Fz", "thrust_total"],
    "moment": ["My"],
    "power_total": ["P", "P_input"],
    "power_right_pec": ["P", "P_input"],
    "power_left_pec": ["P", "P_input"],
    "kinematics": [
        "Ax",
        "Ay",
        "Az",
        "Ux",
        "Uy",
        "Uz",
        "A_forward",
        "A_vertical",
        "A_lateral_maneuver",
        "U_forward",
        "U_vertical",
        "U_lateral_maneuver",
        "roll_rate",
        "yaw_rate_maneuver",
        "curvature_signed_xz",
        "forward_displacement",
        "lateral_displacement_maneuver",
    ],
}


def prepare_legacy_bundles(
    config: dict[str, Any],
    case_ids: list[str],
    start_cycle: float | None,
    end_cycle: float | None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Load and filter the processed inputs used by legacy recreations."""

    bundles: dict[str, dict[str, pd.DataFrame]] = {}

    for case_id in case_ids:
        raw_bundle = load_processed_case(config, case_id, required=False)
        prepared: dict[str, pd.DataFrame] = {}

        for data_key, value_cols in LEGACY_FILTER_COLUMNS.items():
            df = raw_bundle.get(data_key, pd.DataFrame())
            if df is None or df.empty:
                prepared[data_key] = pd.DataFrame()
                continue

            available_cols = [col for col in value_cols if col in df.columns]
            filtered = apply_configured_temporary_filter(
                config,
                case_id=case_id,
                df=df,
                value_cols=available_cols,
                context=f"legacy.{data_key}",
            )
            prepared[data_key] = filter_cycle_window(
                filtered,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )

        bundles[case_id] = prepared

    return bundles


def prepare_phase_bundles(
    config: dict[str, Any],
    case_ids: list[str],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Load and temporarily filter the histories used by phase analysis."""

    bundles: dict[str, dict[str, pd.DataFrame]] = {}

    for case_id in case_ids:
        raw_bundle = load_processed_case(config, case_id, required=False)
        prepared: dict[str, pd.DataFrame] = {}

        for data_key, value_cols in PHASE_FILTER_COLUMNS.items():
            df = raw_bundle.get(data_key, pd.DataFrame())
            if df is None or df.empty:
                prepared[data_key] = pd.DataFrame()
                continue

            available_cols = [col for col in value_cols if col in df.columns]
            prepared[data_key] = apply_configured_temporary_filter(
                config,
                case_id=case_id,
                df=df,
                value_cols=available_cols,
                context=f"phase.{data_key}",
            )

        bundles[case_id] = prepared

    return bundles


def apply_configured_temporary_filter(
    config: dict[str, Any],
    case_id: str,
    df: pd.DataFrame,
    value_cols: list[str],
    context: str,
) -> pd.DataFrame:
    """
    Apply case-level validity and temporary filters without modifying saved data.
    """

    df = apply_case_approved_plot_window(config, case_id, df)

    if not config.get("_temporary_plot_filters_enabled", True):
        return df.copy()

    settings = get_case(config, case_id).get("temporary_plot_filter", {})

    if not settings or not settings.get("enabled", False):
        return df.copy()

    method = str(settings.get("method", "uniform_hampel"))

    if method != "uniform_hampel":
        raise ValueError(
            f"Unsupported temporary plot filter method for {case_id}: {method}"
        )

    filter_start_cycle = float(settings.get("start_cycle", 0.0))
    if (
        df.empty
        or "cycle" not in df.columns
        or float(pd.to_numeric(df["cycle"], errors="coerce").max())
        <= filter_start_cycle
    ):
        return df.copy()

    filtered, report = uniform_hampel_filter_dataframe(
        df,
        value_cols=value_cols,
        start_cycle=filter_start_cycle,
        samples_per_cycle=int(settings.get("samples_per_cycle", 500)),
        context_cycles=float(settings.get("context_cycles", 1.0)),
        window_cycles=float(settings.get("window_cycles", 0.1)),
        n_sigma=float(settings.get("n_sigma", 6.0)),
        min_deviation_fraction=float(
            settings.get("min_deviation_fraction", 0.2)
        ),
    )

    active_counts = {
        col: count
        for col, count in report.outliers_by_column.items()
        if count > 0
    }
    counts_text = ", ".join(
        f"{col}={count}" for col, count in active_counts.items()
    ) or "no residual outliers"
    print(
        f"  temporary filter: {case_id}.{context}; "
        f"post-start rows {report.original_post_rows} -> "
        f"{report.resampled_post_rows}; {counts_text}"
    )

    return filtered


def filter_summary_to_cases(
    summary: pd.DataFrame,
    case_ids: list[str],
    case_col: str = "case_id",
) -> pd.DataFrame:
    """
    Keep summary rows for the selected case IDs, preserving selected order.
    """

    if summary.empty or case_col not in summary.columns:
        return summary

    order = {case_id: i for i, case_id in enumerate(case_ids)}
    out = summary[summary[case_col].astype(str).isin(order)].copy()

    if out.empty:
        return out

    out["_selected_case_order"] = out[case_col].astype(str).map(order)
    out = out.sort_values("_selected_case_order").drop(
        columns="_selected_case_order"
    )

    return out.reset_index(drop=True)


def plot_diagnostic_overlay(
    config: dict[str, Any],
    case_ids: list[str],
    output_dir: Path,
    data_key: str,
    y_col: str,
    filename: str,
    ylabel: str | None = None,
    x_col: str = "cycle",
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    size_key: str = "single_column",
    title: str | None = None,
    required: bool = False,
) -> bool:
    """
    Make and save one overlay diagnostic plot.

    Returns True if a figure was saved, False otherwise.
    """

    data_by_case = load_data_by_case(
        config,
        case_ids=case_ids,
        data_key=data_key,
        required=required,
    )

    data_by_case = {
        case_id: apply_configured_temporary_filter(
            config,
            case_id=case_id,
            df=df,
            value_cols=[y_col],
            context=f"{data_key}.{y_col}",
        )
        for case_id, df in data_by_case.items()
        if df is not None and not df.empty
    }

    data_by_case = prepare_data_for_plot(
        data_by_case,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
    )

    usable = {
        case_id: df
        for case_id, df in data_by_case.items()
        if not df.empty and y_col in df.columns and x_col in df.columns
    }

    if len(usable) == 0:
        print(f"  skipped {filename}: no usable data for {data_key}.{y_col}")
        return False

    fig, ax = plot_overlay_time_history(
        usable,
        config,
        y_col=y_col,
        x_col=x_col,
        xlabel=label_for(x_col),
        ylabel=ylabel or label_for(y_col),
        title=title,
        size_key=size_key,
        xlim=time_axis_xlim(
            x_col=x_col,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
        ),
    )

    save_diag_figure(
        fig,
        output_dir,
        filename,
        config,
    )

    return True


# ---------------------------------------------------------------------
# Category plotters
# ---------------------------------------------------------------------


def plot_category(
    config: dict[str, Any],
    case_ids: list[str],
    output_dir: Path,
    category: str,
    start_cycle: float | None,
    end_cycle: float | None,
    x_col: str = "cycle",
    size_key: str = "single_column",
    zoom_start_cycle: float | None = DEFAULT_ZOOM_START_CYCLE,
    zoom_end_cycle: float | None = DEFAULT_ZOOM_END_CYCLE,
) -> None:
    """
    Plot all diagnostic overlays for one category.
    """

    specs = DIAGNOSTIC_SPECS.get(category, [])

    if not specs:
        print(f"  no diagnostic specs for category: {category}")
        return

    print("")
    print(f"Plotting category: {category}")

    category_dir = output_dir / category
    category_dir.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        plot_diagnostic_overlay(
            config=config,
            case_ids=case_ids,
            output_dir=category_dir,
            data_key=spec["data_key"],
            y_col=spec["y_col"],
            filename=spec["filename"],
            ylabel=spec.get("ylabel"),
            x_col=x_col,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
            size_key=size_key,
        )

        if zoom_start_cycle is not None:
            zoom_suffix = cycle_window_suffix(
                zoom_start_cycle,
                zoom_end_cycle,
            )
            plot_diagnostic_overlay(
                config=config,
                case_ids=case_ids,
                output_dir=category_dir,
                data_key=spec["data_key"],
                y_col=spec["y_col"],
                filename=f"{spec['filename']}_{zoom_suffix}",
                ylabel=spec.get("ylabel"),
                x_col=x_col,
                start_cycle=zoom_start_cycle,
                end_cycle=zoom_end_cycle,
                size_key=size_key,
            )


def plot_trajectory_diagnostics(
    config: dict[str, Any],
    case_ids: list[str],
    output_dir: Path,
    start_cycle: float | None,
    end_cycle: float | None,
) -> None:
    """
    Plot trajectory diagnostics.
    """

    print("")
    print("Plotting trajectory diagnostics")

    category_dir = output_dir / "trajectory"
    category_dir.mkdir(parents=True, exist_ok=True)

    data_by_case = load_data_by_case(
        config,
        case_ids=case_ids,
        data_key="turning",
        required=False,
    )

    trajectory_cols = ["advance", "transfer", "Cx", "Cz"]
    data_by_case = {
        case_id: apply_configured_temporary_filter(
            config,
            case_id=case_id,
            df=df,
            value_cols=trajectory_cols,
            context="turning.trajectory",
        )
        for case_id, df in data_by_case.items()
        if df is not None and not df.empty
    }

    data_by_case = prepare_data_for_plot(
        data_by_case,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
    )

    usable = {
        case_id: df
        for case_id, df in data_by_case.items()
        if not df.empty and "advance" in df.columns and "transfer" in df.columns
    }

    if usable:
        fig, ax = plot_overlay_trajectory(
            usable,
            config,
            x_col="advance",
            y_col="transfer",
            xlabel=r"$A/L$",
            ylabel=r"$T_r/L$",
            title=None,
            size_key="square",
        )

        save_diag_figure(
            fig,
            category_dir,
            "trajectory_advance_transfer",
            config,
        )
    else:
        print("  skipped trajectory_advance_transfer: no usable turning data")

    usable_cxcz = {
        case_id: df
        for case_id, df in data_by_case.items()
        if not df.empty and "Cx" in df.columns and "Cz" in df.columns
    }

    if usable_cxcz:
        fig, ax = plot_overlay_trajectory(
            usable_cxcz,
            config,
            x_col="Cx",
            y_col="Cz",
            xlabel=r"$C_x$",
            ylabel=r"$C_z$",
            title=None,
            size_key="square",
        )

        save_diag_figure(
            fig,
            category_dir,
            "trajectory_Cx_Cz",
            config,
        )
    else:
        print("  skipped trajectory_Cx_Cz: no usable turning data")


def plot_finwise_force_diagnostics(
    config: dict[str, Any],
    case_ids: list[str],
    output_dir: Path,
    start_cycle: float | None,
    end_cycle: float | None,
    average_start_cycle: float | None,
    average_end_cycle: float | None,
    x_col: str = "cycle",
) -> None:
    """
    Plot right-fin and left-fin contributions for each case.

    These are per-case plots rather than study overlays.
    """

    print("")
    print("Plotting fin-wise force diagnostics")

    category_dir = output_dir / "finwise_force"
    category_dir.mkdir(parents=True, exist_ok=True)

    y_cols = [
        ("thrust_total", r"$T$"),
        ("drag_total", r"$D$"),
        ("lateral_maneuver_total", r"$F_{\mathrm{man}}$"),
        ("lateral_opposing_total", r"$F_{\mathrm{opp}}$"),
    ]

    contribution_rows: list[dict[str, Any]] = []
    filter_cols = list(
        dict.fromkeys(
            [col for col, _ in y_cols]
            + [spec["y_col"] for spec in FINWISE_FORCE_BAR_METRICS]
        )
    )

    for case_id in case_ids:
        bundle = load_processed_case(config, case_id, required=False)

        right_source = apply_configured_temporary_filter(
            config,
            case_id=case_id,
            df=bundle.get("force_right_pec", pd.DataFrame()),
            value_cols=filter_cols,
            context="force_right_pec.finwise",
        )
        left_source = apply_configured_temporary_filter(
            config,
            case_id=case_id,
            df=bundle.get("force_left_pec", pd.DataFrame()),
            value_cols=filter_cols,
            context="force_left_pec.finwise",
        )

        right = filter_cycle_window(
            right_source,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
        )
        left = filter_cycle_window(
            left_source,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
        )

        if right.empty or left.empty:
            print(f"  skipped fin-wise force for {case_id}: missing right/left data")
            continue

        for y_col, ylabel in y_cols:
            if y_col not in right.columns or y_col not in left.columns:
                continue

            fig, ax = create_figure(config, size_key="single_column")

            ax.plot(
                right[x_col],
                right[y_col],
                color=get_case_color(config, case_id),
                linestyle="-",
                label=r"$\mathrm{right}$",
            )

            ax.plot(
                left[x_col],
                left[y_col],
                color=get_case_color(config, case_id),
                linestyle="--",
                label=r"$\mathrm{left}$",
            )

            format_axes(
                ax,
                config,
                xlabel=label_for(x_col),
                ylabel=ylabel,
                title=get_case_label(config, case_id),
                xlim=time_axis_xlim(
                    x_col=x_col,
                    start_cycle=start_cycle,
                    end_cycle=end_cycle,
                ),
            )
            format_legend(ax, config)

            save_diag_figure(
                fig,
                category_dir,
                f"{case_id}_finwise_{y_col}",
                config,
            )

        right_avg = filter_cycle_window(
            right_source,
            start_cycle=average_start_cycle,
            end_cycle=average_end_cycle,
        )
        left_avg = filter_cycle_window(
            left_source,
            start_cycle=average_start_cycle,
            end_cycle=average_end_cycle,
        )

        for spec in FINWISE_FORCE_BAR_METRICS:
            y_col = spec["y_col"]
            case_info = get_case(config, case_id)

            if (
                right_avg.empty
                or left_avg.empty
                or y_col not in right_avg.columns
                or y_col not in left_avg.columns
            ):
                continue

            right_mean = float(right_avg[y_col].mean())
            left_mean = float(left_avg[y_col].mean())
            denom = abs(right_mean) + abs(left_mean)

            contribution_rows.append(
                {
                    "case_id": case_id,
                    "case_label": get_case_label(config, case_id),
                    "plot_order": case_info.get("plot_order", 999),
                    "metric": y_col,
                    "average_start_cycle": average_start_cycle,
                    "average_end_cycle": average_end_cycle,
                    "right_fin_mean": right_mean,
                    "left_fin_mean": left_mean,
                    "right_plus_left_mean": right_mean + left_mean,
                    "right_fraction_abs": abs(right_mean) / denom if denom else np.nan,
                    "left_fraction_abs": abs(left_mean) / denom if denom else np.nan,
                }
            )

    if contribution_rows:
        contribution_df = pd.DataFrame(contribution_rows)
        contribution_path = category_dir / "cycleavg_finwise_contributions.csv"
        contribution_df.to_csv(contribution_path, index=False)
        print(f"  saved: {contribution_path}")

        for spec in FINWISE_FORCE_BAR_METRICS:
            metric = spec["y_col"]
            metric_df = contribution_df[
                contribution_df["metric"] == metric
            ].copy()

            if metric_df.empty:
                continue

            if "plot_order" in metric_df.columns:
                metric_df = metric_df.sort_values("plot_order").reset_index(drop=True)

            fig, ax = create_figure(config, size_key="one_and_half_column")

            x = np.arange(len(metric_df))
            width = 0.34
            case_colors = [
                get_case_color(config, case_id)
                for case_id in metric_df["case_id"].astype(str)
            ]

            ax.bar(
                x - width / 2.0,
                metric_df["right_fin_mean"].to_numpy(dtype=float),
                width=width,
                color=case_colors,
                edgecolor=case_colors,
                linewidth=0.4,
                label=r"$\mathrm{right}$",
            )
            ax.bar(
                x + width / 2.0,
                metric_df["left_fin_mean"].to_numpy(dtype=float),
                width=width,
                color="white",
                edgecolor=case_colors,
                linewidth=0.4,
                hatch="//",
                label=r"$\mathrm{left}$",
            )

            ax.axhline(0.0, color="black", linewidth=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(metric_df["case_label"].astype(str).tolist())

            for tick in ax.get_xticklabels():
                tick.set_rotation(30)
                tick.set_ha("right")

            format_axes(
                ax,
                config,
                xlabel=None,
                ylabel=spec["ylabel"],
                title=None,
            )
            format_legend(ax, config, loc="best", ncol=2)

            save_diag_figure(
                fig,
                category_dir,
                spec["filename"],
                config,
            )
    else:
        print("  skipped fin-wise cycle-average bars: no usable right/left data")


def plot_summary_bars(
    config: dict[str, Any],
    study_id: str,
    output_dir: Path,
    case_ids: list[str],
    average_start_cycle: float | None,
    average_end_cycle: float | None,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Plot bar charts from the study-level metric summary.
    """

    print("")
    print("Plotting summary bar diagnostics")

    category_dir = output_dir / "summary"
    category_dir.mkdir(parents=True, exist_ok=True)

    summary = compute_cycle_average_summary(
        config=config,
        study_id=study_id,
        case_ids=case_ids,
        start_cycle=average_start_cycle,
        end_cycle=average_end_cycle,
        strict=strict,
    )

    if summary.empty:
        print("  warning: using existing summary CSV; post-8 summary unavailable")
        summary = load_study_metric_summary(
            config,
            study_id,
            required=False,
        )
        summary = filter_summary_to_cases(summary, case_ids)

    if summary.empty:
        summary = load_case_summaries_for_study(
            config,
            study_id,
            required=False,
        )
        summary = filter_summary_to_cases(summary, case_ids)

    if summary.empty:
        print("  skipped summary bars: no study/case summary found")
        return pd.DataFrame()

    if "plot_order" in summary.columns:
        summary = summary.sort_values("plot_order").reset_index(drop=True)

    if not summary.empty:
        summary_suffix = cycle_window_suffix(
            average_start_cycle,
            average_end_cycle,
        )
        summary_path = save_study_metric_summary(
            summary,
            category_dir / f"cycleavg_metric_summary_{summary_suffix}.csv",
        )
        print(f"  saved: {summary_path}")

    for spec in SUMMARY_BAR_METRICS:
        metric_col = spec["metric_col"]

        if metric_col not in summary.columns:
            print(f"  skipped {spec['filename']}: missing {metric_col}")
            continue

        fig, ax = plot_metric_bar(
            summary,
            config,
            metric_col=metric_col,
            ylabel=spec["ylabel"],
            title=None,
            size_key="single_column",
            rotate_labels=True,
        )

        save_diag_figure(
            fig,
            category_dir,
            spec["filename"],
            config,
        )

    return summary


def plot_grouped_summary_diagnostics(
    config: dict[str, Any],
    study_id: str,
    output_dir: Path,
    case_ids: list[str],
    average_start_cycle: float | None,
    average_end_cycle: float | None,
    strict: bool = False,
    summary: pd.DataFrame | None = None,
) -> None:
    """
    Plot a few grouped summary figures if the required columns are available.
    """

    from stingray_pp.plotting import plot_grouped_metric_bars

    print("")
    print("Plotting grouped summary diagnostics")

    category_dir = output_dir / "summary"
    category_dir.mkdir(parents=True, exist_ok=True)

    if summary is None:
        summary = compute_cycle_average_summary(
            config=config,
            study_id=study_id,
            case_ids=case_ids,
            start_cycle=average_start_cycle,
            end_cycle=average_end_cycle,
            strict=strict,
        )

    if summary.empty:
        summary = load_study_metric_summary(
            config,
            study_id,
            required=False,
        )
        summary = filter_summary_to_cases(summary, case_ids)

    if summary.empty:
        print("  skipped grouped summary: no study summary found")
        return

    if "plot_order" in summary.columns:
        summary = summary.sort_values("plot_order").reset_index(drop=True)

    grouped_specs = [
        {
            "filename": "summary_group_kinematic_response",
            "metric_cols": [
                "kinematics_u_forward_mean",
                "kinematics_yaw_rate_maneuver_rms",
                "turning_turn_angle_window_deg",
            ],
            "labels": [
                r"$\overline{U}$",
                r"$\omega_{y,\mathrm{rms}}$",
                r"$\Delta\psi$",
            ],
            "ylabel": r"$\mathrm{metric}$",
        },
        {
            "filename": "summary_group_force_moment",
            "metric_cols": [
                "force_total_lateral_maneuver_total_mean",
                "moment_yaw_moment_maneuver_mean",
                "energy_mean_input_power",
            ],
            "labels": [
                r"$\overline{F}_{\mathrm{man}}$",
                r"$\overline{M}_{\mathrm{yaw}}$",
                r"$\overline{P}_{\mathrm{in}}$",
            ],
            "ylabel": r"$\mathrm{metric}$",
        },
        {
            "filename": "summary_group_efficiency",
            "metric_cols": [
                "summary_yaw_rate_rms_per_power",
                "summary_yaw_authority_per_power",
                "summary_lateral_force_per_power",
            ],
            "labels": [
                r"$\omega_{y,\mathrm{rms}}/\overline{P}_{\mathrm{in}}$",
                r"$\overline{M}_{\mathrm{yaw}}/\overline{P}_{\mathrm{in}}$",
                r"$\overline{F}_{\mathrm{man}}/\overline{P}_{\mathrm{in}}$",
            ],
            "ylabel": r"$\mathrm{metric}/\overline{P}_{\mathrm{in}}$",
        },
    ]

    for spec in grouped_specs:
        missing = [
            col for col in spec["metric_cols"]
            if col not in summary.columns
        ]

        if missing:
            print(f"  skipped {spec['filename']}: missing {missing}")
            continue

        fig, ax = plot_grouped_metric_bars(
            summary,
            config,
            metric_cols=spec["metric_cols"],
            ylabel=spec["ylabel"],
            title=None,
            size_key="double_column",
            group_labels=spec["labels"],
        )

        save_diag_figure(
            fig,
            category_dir,
            spec["filename"],
            config,
        )


# ---------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------


def get_target_cases_and_study(
    config: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[str, list[str]]:
    """
    Resolve target study ID and case IDs.
    """

    if args.case is not None:
        if args.cases is not None:
            raise ValueError("--cases can only be used together with --study.")

        case = get_case(config, args.case)
        study_id = case["study"]
        return study_id, [args.case]

    if args.study is not None:
        study_id = args.study
        study_case_ids = get_study_case_ids(
            config,
            study_id,
            sort_by_plot_order=True,
        )

        if args.include_temporarily_excluded:
            study = get_studies(config)[study_id]
            excluded = study.get("temporarily_excluded_cases", {})
            excluded_case_ids = (
                list(excluded)
                if isinstance(excluded, dict)
                else [str(case_id) for case_id in excluded]
            )
            study_case_ids = list(dict.fromkeys(study_case_ids + excluded_case_ids))
            study_case_ids.sort(
                key=lambda case_id: get_case(config, case_id).get(
                    "plot_order",
                    10**9,
                )
            )

        if args.cases is None:
            return study_id, study_case_ids

        selected_case_ids = [str(case_id) for case_id in args.cases]

        duplicates = sorted(
            {
                case_id
                for case_id in selected_case_ids
                if selected_case_ids.count(case_id) > 1
            }
        )

        if duplicates:
            raise ValueError(
                f"--cases contains duplicate case IDs: {duplicates}"
            )

        study_case_set = set(study_case_ids)
        invalid = [
            case_id
            for case_id in selected_case_ids
            if case_id not in study_case_set
        ]

        if invalid:
            raise ValueError(
                f"--cases contains cases outside study '{study_id}': {invalid}. "
                f"Available cases: {study_case_ids}"
            )

        return study_id, selected_case_ids

    raise RuntimeError("Either --case or --study must be provided.")


def get_analysis_window(
    config: dict[str, Any],
    study_id: str,
    args: argparse.Namespace,
) -> tuple[float | None, float | None]:
    """
    Resolve analysis cycle window.
    """

    window = get_study_cycle_window(config, study_id)

    start_cycle = args.start_cycle
    end_cycle = args.end_cycle

    if start_cycle is None:
        start_cycle = window.start

    if end_cycle is None:
        end_cycle = window.end

    return start_cycle, end_cycle


def get_cycle_average_window(
    config: dict[str, Any],
    study_id: str,
    args: argparse.Namespace,
) -> tuple[float | None, float | None]:
    """
    Resolve cycle-average window for post-transient comparisons.
    """

    window = get_study_cycle_average_window(config, study_id)

    start_cycle = args.cycle_average_start_cycle
    end_cycle = args.cycle_average_end_cycle

    if start_cycle is None:
        start_cycle = window.start

    if end_cycle is None:
        end_cycle = window.end

    return start_cycle, end_cycle


def run_diagnostics(
    config: dict[str, Any],
    study_id: str,
    case_ids: list[str],
    args: argparse.Namespace,
) -> None:
    """
    Run diagnostic plotting.
    """

    apply_plot_style(config)

    start_cycle, end_cycle = get_analysis_window(
        config,
        study_id,
        args,
    )
    average_start_cycle, average_end_cycle = get_cycle_average_window(
        config,
        study_id,
        args,
    )

    output_dir = get_output_dir(
        config,
        study_id=study_id,
        output_subfolder=args.output_subfolder,
        create=True,
    )

    if args.case is not None:
        output_dir = output_dir / args.case
        output_dir.mkdir(parents=True, exist_ok=True)

    print("")
    print("=" * 80)
    print("Diagnostic plotting")
    print("=" * 80)
    print(f"study:        {study_id}")
    print(f"cases:        {case_ids}")
    print(f"output_dir:   {output_dir}")
    print(f"cycle window: start={start_cycle}, end={end_cycle}")
    print(
        "cycle-average window: "
        f"start={average_start_cycle}, end={average_end_cycle}"
    )
    print(
        "zoom window: "
        f"start={args.zoom_start_cycle}, end={args.zoom_end_cycle}"
    )
    print(f"categories:   {args.categories}")

    categories = expand_categories(args.categories)

    legacy_bundles: dict[str, dict[str, pd.DataFrame]] | None = None
    phase_bundles: dict[str, dict[str, pd.DataFrame]] | None = None

    for category in categories:
        if category in {
            "stability",
            "force",
            "moment",
            "kinematics",
            "turning",
            "energy",
            "imbalance",
        }:
            plot_category(
                config=config,
                case_ids=case_ids,
                output_dir=output_dir,
                category=category,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
                x_col=args.x_col,
                size_key=args.size_key,
                zoom_start_cycle=args.zoom_start_cycle,
                zoom_end_cycle=args.zoom_end_cycle,
            )

        if category == "kinematics" or category == "turning":
            plot_trajectory_diagnostics(
                config=config,
                case_ids=case_ids,
                output_dir=output_dir,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )

        if category == "force" or category == "imbalance":
            plot_finwise_force_diagnostics(
                config=config,
                case_ids=case_ids,
                output_dir=output_dir,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
                average_start_cycle=average_start_cycle,
                average_end_cycle=average_end_cycle,
                x_col=args.x_col,
            )

        if category == "summary":
            if args.case is None:
                summary = plot_summary_bars(
                    config=config,
                    study_id=study_id,
                    output_dir=output_dir,
                    case_ids=case_ids,
                    average_start_cycle=average_start_cycle,
                    average_end_cycle=average_end_cycle,
                    strict=args.strict,
                )
                plot_grouped_summary_diagnostics(
                    config=config,
                    study_id=study_id,
                    output_dir=output_dir,
                    case_ids=case_ids,
                    average_start_cycle=average_start_cycle,
                    average_end_cycle=average_end_cycle,
                    strict=args.strict,
                    summary=summary,
                )
            else:
                print("  skipped summary bars: summary plots require --study")

        if category == "phase":
            print("")
            print("Plotting comparative phase diagnostics")
            if phase_bundles is None:
                phase_bundles = prepare_phase_bundles(
                    config,
                    case_ids=case_ids,
                )

            phase_start_cycle = (
                start_cycle
                if args.phase_start_cycle is None
                else args.phase_start_cycle
            )
            phase_end_cycle = (
                end_cycle
                if args.phase_end_cycle is None
                else args.phase_end_cycle
            )
            phase_settings = get_studies(config)[study_id].get(
                "phase_analysis",
                {},
            )
            phase_profile_start_cycle = args.phase_profile_start_cycle
            if phase_profile_start_cycle is None:
                phase_profile_start_cycle = phase_settings.get(
                    "profile_start_cycle",
                    phase_start_cycle,
                )
            plot_phase_diagnostics(
                config,
                phase_bundles,
                output_dir,
                study_id=study_id,
                case_ids=case_ids,
                start_cycle=phase_start_cycle,
                end_cycle=phase_end_cycle,
                profile_start_cycle=phase_profile_start_cycle,
                n_phase=args.phase_bins,
                frequency_ratio_override=args.frequency_ratio,
                gait_geometry=args.gait_geometry,
            )

        if category in {"legacy", "frames"}:
            if legacy_bundles is None:
                legacy_bundles = prepare_legacy_bundles(
                    config,
                    case_ids=case_ids,
                    start_cycle=start_cycle,
                    end_cycle=end_cycle,
                )

            reference_case_id = get_reference_case_id(config, study_id)
            if reference_case_id is None or reference_case_id not in case_ids:
                reference_case_id = case_ids[0]

            time_period = float(
                config.get("cases_data", {})
                .get("metadata", {})
                .get("time_period", 1.0)
            )

            if category == "legacy":
                plot_legacy_static_diagnostics(
                    config,
                    legacy_bundles,
                    output_dir,
                    reference_case_id=reference_case_id,
                    time_period=time_period,
                )
            else:
                plot_legacy_frames(
                    config,
                    legacy_bundles,
                    output_dir,
                    reference_case_id=reference_case_id,
                    time_period=time_period,
                    frame_step_time=args.frame_step_time,
                    frame_end_time=args.frame_end_time,
                )

    print("")
    print("Diagnostic plotting completed.")


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate diagnostic plots from processed stingray metrics."
    )

    parser.add_argument(
        "--config-dir",
        default="configs",
        help="Directory containing configuration YAML files.",
    )

    parser.add_argument(
        "--paths",
        required=True,
        help="Path to paths.local.yaml or paths.remote.yaml.",
    )

    target = parser.add_mutually_exclusive_group(required=True)

    target.add_argument(
        "--case",
        help="Case ID to plot, e.g. asym_amp.",
    )

    target.add_argument(
        "--study",
        help=(
            "Study ID to plot, e.g. "
            "post_steady_state_asymmetry_study."
        ),
    )

    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help=(
            "Optional subset of case IDs to plot when using --study, "
            "e.g. --cases asym_inline asym_amp."
        ),
    )

    parser.add_argument(
        "--include-temporarily-excluded",
        action="store_true",
        help=(
            "Include cases listed under temporarily_excluded_cases for the "
            "selected study. Their configured plot filters remain active."
        ),
    )

    parser.add_argument(
        "--categories",
        nargs="+",
        default=["all"],
        choices=["all"] + ALL_CATEGORIES + OPTIONAL_CATEGORIES,
        help=(
            "Diagnostic categories to plot. Comparative 'phase', recovered "
            "'legacy', and expensive 'frames' figures are opt-in and are not "
            "included by 'all'."
        ),
    )

    parser.add_argument(
        "--x-col",
        default="cycle",
        help="X-axis column for time-history plots. Usually 'cycle' or 'time'.",
    )

    parser.add_argument(
        "--start-cycle",
        type=float,
        default=None,
        help="Override analysis start cycle.",
    )

    parser.add_argument(
        "--end-cycle",
        type=float,
        default=None,
        help="Override analysis end cycle.",
    )

    parser.add_argument(
        "--zoom-start-cycle",
        type=float,
        default=DEFAULT_ZOOM_START_CYCLE,
        help="Start cycle for companion zoom plots.",
    )

    parser.add_argument(
        "--zoom-end-cycle",
        type=float,
        default=DEFAULT_ZOOM_END_CYCLE,
        help="End cycle for companion zoom plots.",
    )

    parser.add_argument(
        "--cycle-average-start-cycle",
        type=float,
        default=None,
        help="Override cycle-average start cycle for summary and fin bars.",
    )

    parser.add_argument(
        "--cycle-average-end-cycle",
        type=float,
        default=None,
        help="Override cycle-average end cycle for summary and fin bars.",
    )

    parser.add_argument(
        "--phase-start-cycle",
        type=float,
        default=None,
        help=(
            "First complete base cycle used by phase conditioning. Defaults "
            "to the diagnostic analysis start cycle."
        ),
    )

    parser.add_argument(
        "--phase-end-cycle",
        type=float,
        default=None,
        help=(
            "Final base-cycle boundary used by phase conditioning. Defaults "
            "to the diagnostic analysis end cycle or the last common complete "
            "cycle in the data."
        ),
    )

    parser.add_argument(
        "--phase-profile-start-cycle",
        type=float,
        default=None,
        help=(
            "First complete cycle used in aggregate phase profiles. Defaults "
            "to the study phase-analysis setting; cycle maps still retain the "
            "full phase analysis window."
        ),
    )

    parser.add_argument(
        "--phase-bins",
        type=int,
        default=None,
        help="Number of phase samples per completed cycle (default from cases.yaml).",
    )

    parser.add_argument(
        "--frequency-ratio",
        type=float,
        default=None,
        help=(
            "Override modified-fin/base frequency ratio for frequency-case "
            "local-phase and phase-slip diagnostics."
        ),
    )

    parser.add_argument(
        "--gait-geometry",
        default=None,
        help=(
            "Optional fish.UCD path. With --categories phase, add prescribed "
            "trailing-edge gait-to-load and gait-to-response diagnostics."
        ),
    )

    parser.add_argument(
        "--size-key",
        default="single_column",
        help="Figure size key from plot_style.yaml.",
    )

    parser.add_argument(
        "--output-subfolder",
        default="diagnostics",
        help="Subfolder inside figures/ where diagnostics will be saved.",
    )

    parser.add_argument(
        "--frame-step-time",
        type=float,
        default=LEGACY_FRAME_STEP_TIME,
        help="Physical-time spacing between legacy animation frames.",
    )

    parser.add_argument(
        "--frame-end-time",
        type=float,
        default=LEGACY_TRAJECTORY_END_TIME,
        help="Physical end time for legacy animation frame sequences.",
    )

    parser.add_argument(
        "--disable-temporary-filters",
        action="store_true",
        help=(
            "Disable case-configured temporary anomaly filters and plot the "
            "processed histories unchanged."
        ),
    )

    parser.add_argument(
        "--disable-approved-plot-windows",
        action="store_true",
        help=(
            "Plot complete processed records without applying case-level "
            "approved_plot_window limits. Intended only for numerical "
            "diagnostics, not manuscript figures."
        ),
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop immediately on plotting errors.",
    )

    parser.add_argument(
        "--show-traceback",
        action="store_true",
        help="Show full traceback for plotting errors.",
    )

    args = parser.parse_args()

    if args.case is not None and args.cases is not None:
        parser.error("--cases can only be used together with --study.")

    if args.phase_bins is not None and args.phase_bins <= 1:
        parser.error("--phase-bins must be greater than one.")

    if args.frequency_ratio is not None and args.frequency_ratio <= 0.0:
        parser.error("--frequency-ratio must be positive.")

    return args


def main() -> int:
    args = parse_args()

    config = load_project_config(
        config_dir=args.config_dir,
        paths_file=args.paths,
    )
    config["_temporary_plot_filters_enabled"] = (
        not args.disable_temporary_filters
    )
    config["_approved_plot_windows_enabled"] = (
        not args.disable_approved_plot_windows
    )

    validate_config(config)

    study_id, case_ids = get_target_cases_and_study(
        config,
        args,
    )

    try:
        run_diagnostics(
            config=config,
            study_id=study_id,
            case_ids=case_ids,
            args=args,
        )

    except Exception as exc:
        print(f"ERROR: {exc}")

        if args.show_traceback:
            traceback.print_exc()

        if args.strict:
            raise

        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

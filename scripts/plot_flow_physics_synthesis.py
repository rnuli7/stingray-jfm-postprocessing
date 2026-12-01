#!/usr/bin/env python3
"""Build corrected phase-resolved flow-physics synthesis figures and tables.

The script joins the rigid-pose surface-loading, fixed-Q component, local
circulation-section, gait-driver, and vehicle-response results.  Quantitative
pressure metrics are taken from ``surface_loading_regions.csv`` at the
metadata-recommended pressure-sampling offset rather than from the primary
surface VTK export.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.config import get_study, load_project_config
from stingray_pp.plotting import (
    apply_plot_style,
    format_axes,
    get_case_label,
    get_case_plot_kwargs,
    save_figure,
)


CASE_ORDER = ("startup_inline", "startup_phase", "startup_amp", "freq_v2")
PHASES = (0.0, 0.25, 0.5, 0.75)
PHASE_LABELS = (r"$0$", r"$1/4$", r"$1/2$", r"$3/4$")
CHAIN_STAGES = (
    ("gait_activity_asymmetry", r"A_{Q_{\mathrm{TE}}}"),
    ("q_asymmetry", r"A_Q"),
    ("gamma_top3_activity_asymmetry", r"A_{|\Gamma|}^{(1:3)\dagger}"),
    ("My_pressure_maneuver_signed_total", r"M^s_{y,p}"),
    ("yaw_angular_accel_maneuver", r"\alpha_y^+"),
    ("yaw_rate_maneuver", r"\omega_y'"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-results", type=Path, required=True)
    parser.add_argument("--phase-summary", type=Path, required=True)
    parser.add_argument("--section-metrics", type=Path, required=True)
    parser.add_argument("--section-bilateral", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument(
        "--pressure-offset",
        type=float,
        default=None,
        help="Override the metadata-recommended pressure offset in cells.",
    )
    return parser.parse_args()


def ordered_cases(data: pd.DataFrame) -> list[str]:
    available = set(data["case_id"].astype(str))
    ordered = [case for case in CASE_ORDER if case in available]
    return ordered + sorted(available.difference(ordered))


def normalized_difference(first: pd.Series, second: pd.Series) -> pd.Series:
    denominator = first + second
    return (first - second).div(denominator.where(denominator.abs() > 1.0e-14))


def phase_axis(ax: plt.Axes, config: dict[str, Any], **kwargs: Any) -> None:
    format_axes(ax, config, xlim=(-0.03, 0.78), minor_ticks=False, **kwargs)
    ax.set_xticks(PHASES, PHASE_LABELS)


def plot_case_metric(
    ax: plt.Axes,
    data: pd.DataFrame,
    column: str,
    config: dict[str, Any],
) -> None:
    for case_id in ordered_cases(data):
        case = data.loc[data["case_id"] == case_id].sort_values("phase_target")
        ax.plot(
            case["phase_target"],
            case[column],
            **get_case_plot_kwargs(config, case_id, include_marker=True),
        )


def load_inputs(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, float, dict[str, Any]]:
    phase_root = args.phase_results.expanduser().resolve()
    metadata = json.loads(
        (phase_root / "surface_loading_metadata.json").read_text(encoding="utf-8")
    )
    if metadata.get("pose_source") != "rigid":
        raise ValueError("Surface results do not use full rigid-restart poses.")
    pressure_offset = (
        float(args.pressure_offset)
        if args.pressure_offset is not None
        else float(metadata["recommended_pressure_offset_cells"])
    )

    selections = pd.read_csv(phase_root / "surface_loading_selections.csv")
    selections = selections.loc[
        (selections["match_type"] == "phase_matched")
        & (selections["analysis_status"] == "ok")
    ].copy()
    if len(selections) != 16 or not selections["flow_use_for_physics"].all():
        raise ValueError("Expected 16 successful, physics-approved phase selections.")
    if set(selections["pose_source"]) != {"rigid_restart"}:
        raise ValueError("One or more phase selections do not use rigid restarts.")
    selections = selections.rename(
        columns={"h5_frame_id": "frame_id", "base_phase": "phase_target"}
    )

    regions = pd.read_csv(phase_root / "surface_loading_regions.csv")
    if not np.isclose(regions["pressure_offset_cells"], pressure_offset).any():
        raise ValueError(f"Pressure offset {pressure_offset:g} is unavailable.")
    regions_at_offset = regions.loc[
        np.isclose(regions["pressure_offset_cells"], pressure_offset)
    ].copy()

    summary = pd.read_csv(args.phase_summary.expanduser().resolve())
    metrics = pd.read_csv(args.section_metrics.expanduser().resolve())
    bilateral = pd.read_csv(args.section_bilateral.expanduser().resolve())
    if set(metrics["section_status"]) != {"ok"}:
        raise ValueError("One or more vortex sections failed.")

    yaw_sign = float(
        get_study(config, "startup_asymmetry_study")["maneuver"][
            "yaw_direction_sign_paper"
        ]
    )
    return selections, regions_at_offset, summary, metrics, pressure_offset, {
        "surface_metadata": metadata,
        "yaw_sign": yaw_sign,
        "bilateral": bilateral,
        "all_regions": regions,
    }


def aggregate_sections(metrics: pd.DataFrame) -> pd.DataFrame:
    selected = metrics.loc[metrics["side_q_rank"] <= 3].copy()
    selected["pressure_area_weight"] = (
        selected["core_pressure_gauge_mean"] * selected["core_area"]
    )
    side = (
        selected.groupby(
            ["case_id", "frame_id", "phase_target", "side_label"], as_index=False
        )
        .agg(
            gamma_absolute=("gamma_absolute", "sum"),
            gamma_signed=("gamma_signed", "sum"),
            core_area=("core_area", "sum"),
            pressure_area_weight=("pressure_area_weight", "sum"),
            core_pressure_min=("core_pressure_gauge_min", "min"),
            section_count=("section_key", "count"),
        )
    )
    side["core_pressure_mean_area_weighted"] = side[
        "pressure_area_weight"
    ].div(side["core_area"].where(side["core_area"] > 0.0))
    values = [
        "gamma_absolute",
        "gamma_signed",
        "core_area",
        "core_pressure_mean_area_weighted",
        "core_pressure_min",
        "section_count",
    ]
    wide = side.pivot(
        index=["case_id", "frame_id", "phase_target"],
        columns="side_label",
        values=values,
    ).reset_index()
    wide.columns = [
        "_".join(str(value) for value in column if value != "").rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in wide.columns
    ]
    wide["gamma_top3_activity_asymmetry"] = normalized_difference(
        wide["gamma_absolute_turn"], wide["gamma_absolute_opposite"]
    )
    signed_sum = wide["gamma_signed_turn"] + wide["gamma_signed_opposite"]
    absolute_sum = wide["gamma_absolute_turn"] + wide["gamma_absolute_opposite"]
    wide["gamma_top3_signed_sum"] = signed_sum
    wide["gamma_top3_signed_sum_normalized"] = signed_sum.div(
        absolute_sum.where(absolute_sum > 1.0e-14)
    )
    return wide


def region_wide(
    regions: pd.DataFrame,
    selections: pd.DataFrame,
    yaw_sign: float,
) -> pd.DataFrame:
    values = [
        "Fx_pressure",
        "Fz_pressure",
        "My_pressure_from_Fx",
        "My_pressure_from_Fz",
        "My_pressure",
        "My_pressure_maneuver_signed",
        "pressure_area_mean",
        "pressure_min",
    ]
    wide = regions.pivot(
        index=["case_id", "h5_frame_id"], columns="region", values=values
    ).reset_index()
    wide.columns = [
        "_".join(str(value) for value in column if value != "").rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in wide.columns
    ]
    wide = wide.rename(columns={"h5_frame_id": "frame_id"})
    phase = selections[
        [
            "case_id",
            "frame_id",
            "phase_target",
            "time",
            "t_over_T",
            "q_te_left",
            "q_te_right",
            "yaw_angular_accel_maneuver",
            "yaw_rate_maneuver",
            "yaw_moment_maneuver",
            "net_lateral_force_signed",
            "Fpx_solver",
            "Fpz_solver",
        ]
    ]
    wide = wide.merge(phase, on=["case_id", "frame_id"], validate="one_to_one")
    wide["My_pressure_from_Fx_total_maneuver_signed"] = (
        yaw_sign * wide["My_pressure_from_Fx_total"]
    )
    wide["My_pressure_from_Fz_total_maneuver_signed"] = (
        yaw_sign * wide["My_pressure_from_Fz_total"]
    )
    wide["My_pressure_turn_fin"] = wide["My_pressure_maneuver_signed_right_fin"]
    wide["My_pressure_opposite_fin"] = wide[
        "My_pressure_maneuver_signed_left_fin"
    ]
    wide["My_pressure_fin_contrast"] = (
        wide["My_pressure_turn_fin"] - wide["My_pressure_opposite_fin"]
    )
    fin_magnitude_sum = (
        wide["My_pressure_turn_fin"].abs()
        + wide["My_pressure_opposite_fin"].abs()
    )
    wide["My_pressure_fin_magnitude_imbalance"] = (
        wide["My_pressure_opposite_fin"].abs()
        - wide["My_pressure_turn_fin"].abs()
    ).div(fin_magnitude_sum.where(fin_magnitude_sum > 1.0e-14))
    wide["gait_activity_asymmetry"] = normalized_difference(
        wide["q_te_right"], wide["q_te_left"]
    )
    return wide


def build_synthesis(
    summary: pd.DataFrame,
    section_aggregate: pd.DataFrame,
    pressure: pd.DataFrame,
) -> pd.DataFrame:
    vortex_columns = [
        "case_id",
        "frame_id",
        "q_total",
        "q_asymmetry",
        "enstrophy_total",
        "enstrophy_asymmetry",
        "component_count_turn",
        "component_count_opposite",
    ]
    data = pressure.merge(
        summary[vortex_columns], on=["case_id", "frame_id"], validate="one_to_one"
    ).merge(
        section_aggregate,
        on=["case_id", "frame_id", "phase_target"],
        validate="one_to_one",
    )
    order = {case: index for index, case in enumerate(CASE_ORDER)}
    data["_case_order"] = data["case_id"].map(order).fillna(len(order))
    return data.sort_values(["_case_order", "phase_target"]).drop(
        columns="_case_order"
    )


def build_chain_profiles(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    amplitudes: dict[tuple[str, str], float] = {}
    for case_id, case in data.groupby("case_id"):
        for stage_index, (column, symbol) in enumerate(CHAIN_STAGES):
            values = case.sort_values("phase_target")[column].to_numpy(dtype=float)
            center = float(np.nanmean(values))
            amplitude = float(np.nanmax(np.abs(values - center)))
            amplitudes[(case_id, column)] = amplitude
            normalized = (
                (values - center) / amplitude
                if amplitude > 1.0e-14
                else np.zeros_like(values)
            )
            for phase, value, scaled in zip(
                case.sort_values("phase_target")["phase_target"], values, normalized
            ):
                rows.append(
                    {
                        "case_id": case_id,
                        "phase_target": phase,
                        "stage_index": stage_index,
                        "quantity": column,
                        "symbol": symbol,
                        "value": value,
                        "case_mean": center,
                        "peak_centered_amplitude": amplitude,
                        "normalized_value": scaled,
                    }
                )
    profiles = pd.DataFrame(rows)
    for column, _ in CHAIN_STAGES:
        maximum = max(amplitudes[(case, column)] for case in data["case_id"].unique())
        mask = profiles["quantity"] == column
        profiles.loc[mask, "relative_amplitude"] = profiles.loc[
            mask, "peak_centered_amplitude"
        ] / max(maximum, 1.0e-14)
    profiles["normalization_valid"] = profiles["relative_amplitude"] >= 0.05
    profiles.loc[
        profiles["quantity"] == "gamma_top3_activity_asymmetry",
        "normalization_valid",
    ] = False
    profiles["normalized_display_value"] = profiles["normalized_value"].where(
        profiles["normalization_valid"], 0.0
    )
    return profiles


def plot_chain(
    profiles: pd.DataFrame,
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    apply_plot_style(config)
    cases = ordered_cases(profiles)
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 5.15), sharex=True, sharey=True)
    offsets = np.arange(len(CHAIN_STAGES) - 1, -1, -1, dtype=float) * 2.2
    for ax, case_id in zip(axes.flat, cases):
        case = profiles.loc[profiles["case_id"] == case_id]
        color = get_case_plot_kwargs(config, case_id)["color"]
        for offset, (column, _) in zip(offsets, CHAIN_STAGES):
            stage = case.loc[case["quantity"] == column].sort_values("phase_target")
            valid = bool(stage["normalization_valid"].iloc[0])
            ax.axhline(offset, color="0.82", linewidth=0.35, zorder=0)
            ax.plot(
                stage["phase_target"],
                offset + stage["normalized_display_value"],
                color=color if valid else "0.65",
                linestyle="-" if valid else ":",
                marker="o",
                markersize=2.8,
                linewidth=0.6,
            )
        phase_axis(
            ax,
            config,
            xlabel=r"$\phi_b$" if ax in axes[-1, :] else None,
            ylabel=None,
            title=get_case_label(config, case_id),
        )
        ax.set_ylim(-1.25, offsets[0] + 1.25)
        ax.set_yticks(offsets, [rf"${symbol}$" for _, symbol in CHAIN_STAGES])
    fig.subplots_adjust(
        top=0.95, bottom=0.12, left=0.16, right=0.98, wspace=0.18, hspace=0.28
    )
    fig.text(
        0.16,
        0.02,
        r"$\dagger$ unmatched component ranks; diagnostic only",
        fontsize=6,
    )
    save_figure(fig, output_dir / "flow_cause_response_phase_chain", config)


def plot_surface_pathways(
    data: pd.DataFrame,
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    apply_plot_style(config)
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.55), sharex=True)
    specs = (
        (
            "My_pressure_maneuver_signed_total",
            r"$M^s_{y,p}$",
            r"$(a)\ M^s_{y,p}$",
        ),
        (
            "My_pressure_from_Fx_total_maneuver_signed",
            r"$M^s_{y,p;F_x}$",
            r"$(b)\ M^s_{y,p;F_x}$",
        ),
        (
            "My_pressure_from_Fz_total_maneuver_signed",
            r"$M^s_{y,p;F_z}$",
            r"$(c)\ M^s_{y,p;F_z}$",
        ),
        (
            "My_pressure_fin_magnitude_imbalance",
            r"$A_{|M|,p}$",
            r"$(d)\ A_{|M|,p}$",
        ),
    )
    for ax, (column, ylabel, title) in zip(axes.flat, specs):
        plot_case_metric(ax, data, column, config)
        phase_axis(
            ax,
            config,
            xlabel=r"$\phi_b$" if ax in axes[-1, :] else None,
            ylabel=ylabel,
            title=title,
        )
        ax.axhline(0.0, color="0.35", linewidth=0.5, zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(
        top=0.87, bottom=0.11, left=0.12, right=0.98, wspace=0.34, hspace=0.35
    )
    save_figure(fig, output_dir / "surface_pressure_yaw_pathways", config)


def plot_regional_decomposition(
    data: pd.DataFrame,
    config: dict[str, Any],
    output_dir: Path,
    *,
    kind: str,
) -> None:
    apply_plot_style(config)
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.55), sharex=True, sharey=True)
    if kind == "fin":
        specs = (
            ("My_pressure_maneuver_signed_total", r"$M^s_{y,p}$", "black", "-"),
            ("My_pressure_turn_fin", r"$M^s_{y,p,\mathrm{turn}}$", "#0072B2", "-"),
            ("My_pressure_opposite_fin", r"$M^s_{y,p,\mathrm{opp}}$", "#009E73", "--"),
        )
        filename = "surface_pressure_yaw_fin_decomposition"
    else:
        specs = (
            ("My_pressure_maneuver_signed_total", r"$M^s_{y,p}$", "black", "-"),
            (
                "My_pressure_maneuver_signed_anterior",
                r"$M^s_{y,p,\mathrm{ant}}$",
                "#9A3030",
                "-",
            ),
            (
                "My_pressure_maneuver_signed_posterior",
                r"$M^s_{y,p,\mathrm{post}}$",
                "0.45",
                "--",
            ),
        )
        filename = "surface_pressure_yaw_fore_aft_decomposition"
    for ax, case_id in zip(axes.flat, ordered_cases(data)):
        case = data.loc[data["case_id"] == case_id].sort_values("phase_target")
        for column, label, color, linestyle in specs:
            ax.plot(
                case["phase_target"],
                case[column],
                color=color,
                linestyle=linestyle,
                marker="o",
                markersize=2.7,
                linewidth=0.6,
                label=label,
            )
        phase_axis(
            ax,
            config,
            xlabel=r"$\phi_b$" if ax in axes[-1, :] else None,
            ylabel=r"$M^s_{y,p}$" if ax in axes[:, 0] else None,
            title=get_case_label(config, case_id),
        )
        ax.axhline(0.0, color="0.35", linewidth=0.5, zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(
        top=0.87, bottom=0.11, left=0.11, right=0.98, wspace=0.22, hspace=0.35
    )
    save_figure(fig, output_dir / filename, config)


def plot_rank_robustness(
    data: pd.DataFrame,
    bilateral: pd.DataFrame,
    config: dict[str, Any],
    output_dir: Path,
) -> pd.DataFrame:
    rank_one = bilateral.loc[bilateral["side_q_rank"] == 1, [
        "case_id",
        "frame_id",
        "gamma_activity_asymmetry",
        "gamma_signed_pair_sum_normalized",
    ]].rename(
        columns={
            "gamma_activity_asymmetry": "gamma_rank1_activity_asymmetry",
            "gamma_signed_pair_sum_normalized": "gamma_rank1_signed_sum_normalized",
        }
    )
    comparison = data.merge(rank_one, on=["case_id", "frame_id"], validate="one_to_one")
    comparison["gamma_asymmetry_rank_change"] = (
        comparison["gamma_top3_activity_asymmetry"]
        - comparison["gamma_rank1_activity_asymmetry"]
    )
    apply_plot_style(config)
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.55), sharex=True)
    specs = (
        ("gamma_rank1_activity_asymmetry", r"$A_{|\Gamma|}^{(1)}$", r"$(a)\ A_{|\Gamma|}^{(1)}$"),
        ("gamma_top3_activity_asymmetry", r"$A_{|\Gamma|}^{(1:3)}$", r"$(b)\ A_{|\Gamma|}^{(1:3)}$"),
        ("gamma_top3_signed_sum_normalized", r"$S_{\Gamma}^{(1:3)}$", r"$(c)\ S_{\Gamma}^{(1:3)}$"),
        ("gamma_asymmetry_rank_change", r"$A_{|\Gamma|}^{(1:3)}-A_{|\Gamma|}^{(1)}$", r"$(d)\ \Delta A_{|\Gamma|}$"),
    )
    for ax, (column, ylabel, title) in zip(axes.flat, specs):
        plot_case_metric(ax, comparison, column, config)
        phase_axis(
            ax,
            config,
            xlabel=r"$\phi_b$" if ax in axes[-1, :] else None,
            ylabel=ylabel,
            title=title,
        )
        ax.axhline(0.0, color="0.35", linewidth=0.5, zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(
        top=0.87, bottom=0.11, left=0.12, right=0.98, wspace=0.34, hspace=0.35
    )
    save_figure(fig, output_dir / "circulation_rank_robustness", config)
    return comparison


def plot_state_matrix(
    data: pd.DataFrame,
    config: dict[str, Any],
    output_dir: Path,
) -> pd.DataFrame:
    metrics = (
        ("gait_activity_asymmetry", r"$A_{Q_{\mathrm{TE}}}$"),
        ("q_asymmetry", r"$A_Q$"),
        ("enstrophy_asymmetry", r"$A_{\mathcal{E}_{\omega}}$"),
        ("gamma_top3_activity_asymmetry", r"$A_{|\Gamma|}^{(1:3)\dagger}$"),
        ("My_pressure_maneuver_signed_total", r"$M^s_{y,p}$"),
        ("yaw_angular_accel_maneuver", r"$\alpha_y^+$"),
        ("yaw_rate_maneuver", r"$\omega_y'$"),
    )
    ordered = data.copy()
    order = {case: index for index, case in enumerate(CASE_ORDER)}
    ordered["_order"] = ordered["case_id"].map(order).fillna(len(order))
    ordered = ordered.sort_values(["_order", "phase_target"])
    matrix = []
    rows = []
    for column, symbol in metrics:
        values = ordered[column].to_numpy(dtype=float)
        scale = float(np.nanmax(np.abs(values)))
        normalized = values / max(scale, 1.0e-14)
        matrix.append(normalized)
        for (_, item), value in zip(ordered.iterrows(), normalized):
            rows.append(
                {
                    "quantity": column,
                    "symbol": symbol,
                    "case_id": item["case_id"],
                    "phase_target": item["phase_target"],
                    "value": item[column],
                    "normalization_scale": scale,
                    "normalized_value": value,
                }
            )
    labels = [
        f"{get_case_label(config, row.case_id)}\n{PHASE_LABELS[PHASES.index(float(row.phase_target))][1:-1]}"
        for row in ordered.itertuples()
    ]
    apply_plot_style(config)
    fig, ax = plt.subplots(figsize=(6.85, 3.15))
    image = ax.imshow(np.asarray(matrix), cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(labels)), labels, rotation=90)
    ax.set_yticks(np.arange(len(metrics)), [symbol for _, symbol in metrics])
    ax.tick_params(which="minor", bottom=False, left=False)
    for boundary in (3.5, 7.5, 11.5):
        ax.axvline(boundary, color="white", linewidth=1.0)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label(r"$q/\max|q|$")
    fig.text(
        0.15,
        0.015,
        r"$\dagger$ unmatched component ranks; diagnostic only",
        fontsize=6,
    )
    fig.subplots_adjust(bottom=0.29, left=0.15, right=0.96, top=0.98)
    save_figure(fig, output_dir / "flow_phase_state_matrix", config)
    return pd.DataFrame(rows)


def correlation_table(data: pd.DataFrame) -> pd.DataFrame:
    pairs = (
        ("gait_activity_asymmetry", "q_asymmetry"),
        ("gait_activity_asymmetry", "gamma_top3_activity_asymmetry"),
        ("q_asymmetry", "My_pressure_maneuver_signed_total"),
        ("gamma_top3_activity_asymmetry", "My_pressure_maneuver_signed_total"),
        ("My_pressure_maneuver_signed_total", "yaw_angular_accel_maneuver"),
        ("yaw_angular_accel_maneuver", "yaw_rate_maneuver"),
    )
    rows: list[dict[str, object]] = []
    groups = [("pooled", data)] + list(data.groupby("case_id"))
    for group, frame in groups:
        for first, second in pairs:
            subset = frame[[first, second]].dropna()
            pearson = subset[first].corr(subset[second])
            spearman = subset[first].rank().corr(subset[second].rank())
            rows.append(
                {
                    "group": group,
                    "first": first,
                    "second": second,
                    "sample_count": len(subset),
                    "pearson_r": pearson,
                    "spearman_rho": spearman,
                    "interpretation_limit": "descriptive only; four phases per case",
                }
            )
    return pd.DataFrame(rows)


def pressure_offset_sensitivity(
    all_regions: pd.DataFrame,
    selections: pd.DataFrame,
    recommended_offset: float,
    config: dict[str, Any],
    output_dir: Path,
) -> pd.DataFrame:
    total = all_regions.loc[all_regions["region"] == "total"].copy()
    solver = selections[
        ["case_id", "frame_id", "phase_target", "Fpx_solver", "Fpz_solver"]
    ].rename(columns={"frame_id": "h5_frame_id"})
    total = total.merge(solver, on=["case_id", "h5_frame_id"], validate="many_to_one")
    force_error = np.hypot(
        total["Fx_pressure"] - total["Fpx_solver"],
        total["Fz_pressure"] - total["Fpz_solver"],
    )
    force_scale = np.hypot(total["Fpx_solver"], total["Fpz_solver"])
    total["pressure_force_relative_error"] = force_error / force_scale.where(
        force_scale > 1.0e-14
    )
    reference = total.loc[
        np.isclose(total["pressure_offset_cells"], recommended_offset),
        ["case_id", "h5_frame_id", "My_pressure_maneuver_signed"],
    ].rename(columns={"My_pressure_maneuver_signed": "My_recommended"})
    total = total.merge(reference, on=["case_id", "h5_frame_id"], validate="many_to_one")
    scales = reference.groupby("case_id")["My_recommended"].apply(
        lambda values: max(float(values.abs().max()), 1.0e-14)
    )
    total["My_offset_delta_normalized"] = (
        total["My_pressure_maneuver_signed"] - total["My_recommended"]
    ).abs() / total["case_id"].map(scales)

    summary = (
        total.groupby(["case_id", "pressure_offset_cells"], as_index=False)
        .agg(
            median_force_relative_error=("pressure_force_relative_error", "median"),
            q25_force_relative_error=("pressure_force_relative_error", lambda x: x.quantile(0.25)),
            q75_force_relative_error=("pressure_force_relative_error", lambda x: x.quantile(0.75)),
            max_My_delta_normalized=("My_offset_delta_normalized", "max"),
            median_My_delta_normalized=("My_offset_delta_normalized", "median"),
        )
    )
    apply_plot_style(config)
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.75))
    for case_id in ordered_cases(summary):
        case = summary.loc[summary["case_id"] == case_id].sort_values(
            "pressure_offset_cells"
        )
        kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
        axes[0].plot(
            case["pressure_offset_cells"],
            case["median_force_relative_error"],
            **kwargs,
        )
        axes[1].plot(
            case["pressure_offset_cells"],
            case["max_My_delta_normalized"],
            **kwargs,
        )
    for ax, ylabel, title in (
        (axes[0], r"$\mathrm{median}\,\epsilon_{F_p}$", r"$(a)\ \epsilon_{F_p}$"),
        (axes[1], r"$\max_{\phi_b}|\Delta M^s_{y,p}|/\max_{\phi_b}|M^s_{y,p}|$", r"$(b)\ \Delta M^s_{y,p}$"),
    ):
        format_axes(
            ax,
            config,
            xlabel=r"$\delta_p/\Delta$",
            ylabel=ylabel,
            title=title,
            minor_ticks=False,
        )
        ax.axvline(recommended_offset, color="0.35", linewidth=0.5, linestyle=":")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(top=0.80, bottom=0.20, left=0.12, right=0.98, wspace=0.35)
    save_figure(fig, output_dir / "pressure_offset_sensitivity", config)
    return summary


def write_quality_audit(
    selections: pd.DataFrame,
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    synthesis: pd.DataFrame,
    pressure_offset: float,
    metadata: dict[str, Any],
) -> pd.DataFrame:
    inline = synthesis.loc[synthesis["case_id"] == "startup_inline"]
    inline_q_max = float(inline["q_asymmetry"].abs().max())
    inline_gamma_max = float(
        inline["gamma_top3_activity_asymmetry"].abs().max()
    )
    return pd.DataFrame(
        [
            {
                "check": "phase surface selections",
                "value": len(selections),
                "expected": 16,
                "status": "pass" if len(selections) == 16 else "fail",
            },
            {
                "check": "fixed-Q frames",
                "value": len(summary),
                "expected": 16,
                "status": "pass" if len(summary) == 16 else "fail",
            },
            {
                "check": "successful local sections",
                "value": int((metrics["section_status"] == "ok").sum()),
                "expected": 96,
                "status": "pass" if len(metrics) == 96 else "fail",
            },
            {
                "check": "inline global Q asymmetry maximum",
                "value": inline_q_max,
                "expected": "<=0.05",
                "status": "pass" if inline_q_max <= 0.05 else "fail",
            },
            {
                "check": "inline top-three circulation asymmetry maximum",
                "value": inline_gamma_max,
                "expected": "<=0.05",
                "status": "pass" if inline_gamma_max <= 0.05 else "fail",
            },
            {
                "check": "surface pose source",
                "value": metadata.get("pose_source"),
                "expected": "rigid",
                "status": "pass" if metadata.get("pose_source") == "rigid" else "fail",
            },
            {
                "check": "quantitative pressure offset cells",
                "value": pressure_offset,
                "expected": metadata.get("recommended_pressure_offset_cells"),
                "status": "pass"
                if np.isclose(
                    pressure_offset,
                    float(metadata.get("recommended_pressure_offset_cells")),
                )
                else "override",
            },
            {
                "check": "surface validity fraction minimum",
                "value": float(selections["valid_pressure_area_fraction"].min()),
                "expected": ">=0.98",
                "status": "pass"
                if selections["valid_pressure_area_fraction"].min() >= 0.98
                else "fail",
            },
            {
                "check": "maximum rotation orthogonality error",
                "value": float(selections["rotation_orthogonality_error"].max()),
                "expected": "<1e-3",
                "status": "pass"
                if selections["rotation_orthogonality_error"].max() < 1.0e-3
                else "fail",
            },
        ]
    )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_project_config(args.config_dir)
    selections, regions, summary, metrics, pressure_offset, extras = load_inputs(
        args, config
    )
    section_aggregate = aggregate_sections(metrics)
    pressure = region_wide(regions, selections, extras["yaw_sign"])
    synthesis = build_synthesis(summary, section_aggregate, pressure)
    profiles = build_chain_profiles(synthesis)

    synthesis.to_csv(output_dir / "flow_synthesis_phase.csv", index=False)
    profiles.to_csv(
        output_dir / "normalized_flow_cause_response_profiles.csv", index=False
    )
    correlations = correlation_table(synthesis)
    correlations.to_csv(output_dir / "flow_synthesis_correlations.csv", index=False)
    audit = write_quality_audit(
        selections,
        summary,
        metrics,
        synthesis,
        pressure_offset,
        extras["surface_metadata"],
    )
    audit.to_csv(output_dir / "flow_quality_audit.csv", index=False)

    plot_chain(profiles, config, output_dir)
    plot_surface_pathways(synthesis, config, output_dir)
    plot_regional_decomposition(synthesis, config, output_dir, kind="fin")
    plot_regional_decomposition(synthesis, config, output_dir, kind="fore_aft")
    rank = plot_rank_robustness(
        synthesis, extras["bilateral"], config, output_dir
    )
    rank.to_csv(output_dir / "circulation_rank_robustness.csv", index=False)
    state = plot_state_matrix(synthesis, config, output_dir)
    state.to_csv(output_dir / "flow_phase_state_matrix.csv", index=False)
    offset = pressure_offset_sensitivity(
        extras["all_regions"], selections, pressure_offset, config, output_dir
    )
    offset.to_csv(output_dir / "pressure_offset_sensitivity.csv", index=False)
    print(f"figures and tables: {output_dir}")


if __name__ == "__main__":
    main()

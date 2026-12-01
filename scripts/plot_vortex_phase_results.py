#!/usr/bin/env python3
"""Summarize and plot phase-resolved Q-component diagnostics.

The script combines vortex-component tables from ``analyze vortex-phase``
with the phase-matched pressure-loading results.  It writes a flat audit
table and three JFM-style figures that distinguish total vortex activity,
bilateral asymmetry, pressure-moment pathways, and dominant-core location.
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
PHASE_TICKS = (0.0, 0.25, 0.5, 0.75)
PHASE_TICK_LABELS = (r"$0$", r"$1/4$", r"$1/2$", r"$3/4$")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vortex-dir",
        type=Path,
        required=True,
        help="Directory containing one vortex-phase result directory per case.",
    )
    parser.add_argument(
        "--surface-results",
        type=Path,
        required=True,
        help="Phase surface_loading_selections.csv file or its parent directory.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument(
        "--allow-legacy-pose",
        action="store_true",
        help="Allow yaw-only legacy inputs; never use this for manuscript figures.",
    )
    return parser.parse_args()


def validate_pose_sources(vortex_dir: Path, surface_results: Path) -> None:
    failures: list[str] = []
    for case_dir in sorted(path for path in vortex_dir.iterdir() if path.is_dir()):
        component_path = case_dir / "q_components.csv"
        if not component_path.is_file():
            continue
        metadata_path = case_dir / "analysis_metadata.json"
        if not metadata_path.is_file():
            failures.append(f"{case_dir.name}: missing {metadata_path.name}")
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        source = metadata.get("method", {}).get("pose_source")
        if source != "rigid_restart":
            failures.append(f"{case_dir.name}: pose_source={source!r}")

    surface_root = surface_results if surface_results.is_dir() else surface_results.parent
    surface_metadata = surface_root / "surface_loading_metadata.json"
    if not surface_metadata.is_file():
        failures.append(f"surface loading: missing {surface_metadata.name}")
    else:
        metadata = json.loads(surface_metadata.read_text(encoding="utf-8"))
        if metadata.get("pose_source") != "rigid":
            failures.append(
                f"surface loading: pose_source={metadata.get('pose_source')!r}"
            )
    if failures:
        raise ValueError(
            "Body-frame inputs were not generated from ROT_MATX_S rigid restarts: "
            + "; ".join(failures)
        )


def _normalized_difference(turn: pd.Series, opposite: pd.Series) -> pd.Series:
    denominator = turn + opposite
    return (turn - opposite).div(denominator.where(denominator.abs() > 0.0))


def _surface_table_path(path: Path) -> Path:
    if path.is_dir():
        path = path / "surface_loading_selections.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Surface-loading table not found: {path}")
    return path


def _load_case_components(case_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    component_path = case_dir / "q_components.csv"
    frame_path = case_dir / "frame_metrics.csv"
    if not component_path.is_file() or not frame_path.is_file():
        raise FileNotFoundError(
            f"Expected q_components.csv and frame_metrics.csv in {case_dir}"
        )

    components = pd.read_csv(component_path)
    frames = pd.read_csv(frame_path)
    required = {
        "frame_id",
        "side_label",
        "q_volume_integral",
        "enstrophy_volume_integral",
        "centroid_x_body",
        "centroid_z_body",
    }
    missing = required.difference(components.columns)
    if missing:
        raise ValueError(f"{component_path} is missing columns: {sorted(missing)}")

    components["case_id"] = case_dir.name
    frames["case_id"] = case_dir.name
    return components, frames


def _side_totals(components: pd.DataFrame) -> pd.DataFrame:
    totals = (
        components.groupby(["case_id", "frame_id", "side_label"], as_index=False)
        .agg(
            q_volume_integral=("q_volume_integral", "sum"),
            enstrophy_volume_integral=("enstrophy_volume_integral", "sum"),
            component_count=("component_local_id", "count"),
        )
    )

    wide = totals.pivot(
        index=["case_id", "frame_id"], columns="side_label"
    ).reset_index()
    wide.columns = [
        "_".join(str(value) for value in column if value != "").rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in wide.columns
    ]

    rename = {
        "q_volume_integral_turn": "q_turn",
        "q_volume_integral_opposite": "q_opposite",
        "enstrophy_volume_integral_turn": "enstrophy_turn",
        "enstrophy_volume_integral_opposite": "enstrophy_opposite",
        "component_count_turn": "component_count_turn",
        "component_count_opposite": "component_count_opposite",
    }
    wide = wide.rename(columns=rename)
    for column in rename.values():
        if column not in wide:
            wide[column] = 0.0

    wide["q_total"] = wide["q_turn"] + wide["q_opposite"]
    wide["q_asymmetry"] = _normalized_difference(
        wide["q_turn"], wide["q_opposite"]
    )
    wide["enstrophy_total"] = (
        wide["enstrophy_turn"] + wide["enstrophy_opposite"]
    )
    wide["enstrophy_asymmetry"] = _normalized_difference(
        wide["enstrophy_turn"], wide["enstrophy_opposite"]
    )
    return wide


def _dominant_components(components: pd.DataFrame) -> pd.DataFrame:
    index = components.groupby(
        ["case_id", "frame_id", "side_label"]
    )["q_volume_integral"].idxmax()
    dominant = components.loc[index].copy()

    keep = [
        "component_local_id",
        "q_volume_integral",
        "enstrophy_volume_integral",
        "centroid_x_body",
        "centroid_y_body",
        "centroid_z_body",
        "extent_x_body",
        "extent_y_body",
        "extent_z_body",
        "streamwise_alignment",
        "spanwise_alignment",
        "principal_x_body",
        "principal_y_body",
        "principal_z_body",
        "omega_max",
        "pressure_min",
        "pressure_volume_mean",
    ]
    wide = dominant.pivot(
        index=["case_id", "frame_id"], columns="side_label", values=keep
    ).reset_index()
    wide.columns = [
        "_".join(str(value) for value in column if value != "").rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in wide.columns
    ]
    return wide.rename(
        columns={
            column: f"dominant_{column}"
            for column in wide.columns
            if column not in {"case_id", "frame_id"}
        }
    )


def build_summary(
    vortex_dir: Path,
    surface_results: Path,
    yaw_sign: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    component_tables: list[pd.DataFrame] = []
    frame_tables: list[pd.DataFrame] = []
    for case_dir in sorted(path for path in vortex_dir.iterdir() if path.is_dir()):
        component_path = case_dir / "q_components.csv"
        if not component_path.is_file():
            continue
        components, frames = _load_case_components(case_dir)
        component_tables.append(components)
        frame_tables.append(frames)

    if not component_tables:
        raise ValueError(f"No case q_components.csv files found below {vortex_dir}")

    components = pd.concat(component_tables, ignore_index=True)
    frames = pd.concat(frame_tables, ignore_index=True)
    frame_columns = [
        "case_id",
        "frame_id",
        "time",
        "t_over_T",
        "base_phase",
        "modified_fin_phase",
        "fin_phase_difference",
        "q_component_count",
        "all_divergence_abs_max",
        "all_relative_divergence_rms",
        "saved_dt_over_dt_last",
    ]
    summary = frames[frame_columns].merge(
        _side_totals(components), on=["case_id", "frame_id"], validate="one_to_one"
    )
    summary = summary.merge(
        _dominant_components(components),
        on=["case_id", "frame_id"],
        validate="one_to_one",
    )

    surface = pd.read_csv(_surface_table_path(surface_results))
    surface = surface.loc[
        (surface["match_type"] == "phase_matched")
        & (surface["analysis_status"] == "ok")
    ].copy()
    pressure_columns = [
        "case_id",
        "h5_frame_id",
        "base_phase",
        "My_pressure_surface",
        "My_pressure_surface_maneuver_signed",
        "My_pressure_surface_from_Fx",
        "My_pressure_surface_from_Fz",
        "My_pressure_left_minus_right",
        "pressure_mean_left_minus_right",
        "reference_pressure",
        "Fx_pressure_surface",
        "Fz_pressure_surface",
        "surface_vtk",
    ]
    surface = surface[pressure_columns].rename(
        columns={"h5_frame_id": "frame_id", "base_phase": "phase_target"}
    )
    surface["My_pressure_from_Fx_maneuver_signed"] = (
        yaw_sign * surface["My_pressure_surface_from_Fx"]
    )
    surface["My_pressure_from_Fz_maneuver_signed"] = (
        yaw_sign * surface["My_pressure_surface_from_Fz"]
    )
    summary = summary.merge(
        surface, on=["case_id", "frame_id"], how="left", validate="one_to_one"
    )
    summary["phase_target"] = summary["phase_target"].fillna(summary["base_phase"])

    order = {case: i for i, case in enumerate(CASE_ORDER)}
    summary["_case_order"] = summary["case_id"].map(order).fillna(len(order))
    summary = summary.sort_values(["_case_order", "phase_target"]).drop(
        columns="_case_order"
    )
    return summary.reset_index(drop=True), components


def build_component_review(
    summary: pd.DataFrame,
    components: pd.DataFrame,
    top_n: int = 3,
) -> pd.DataFrame:
    review = components.copy()
    review["side_q_rank"] = review.groupby(
        ["case_id", "frame_id", "side_label"]
    )["q_volume_integral"].rank(method="first", ascending=False)
    review = review.loc[review["side_q_rank"] <= top_n].copy()
    phase_lookup = summary[
        [
            "case_id",
            "frame_id",
            "phase_target",
            "base_phase",
            "time",
            "t_over_T",
            "reference_pressure",
        ]
    ]
    review = review.merge(
        phase_lookup,
        on=["case_id", "frame_id"],
        how="left",
        suffixes=("", "_frame"),
        validate="many_to_one",
    )
    columns = [
        "case_id",
        "frame_id",
        "phase_target",
        "base_phase_frame",
        "time_frame",
        "t_over_T_frame",
        "reference_pressure",
        "side_label",
        "side_q_rank",
        "component_local_id",
        "track_id",
        "q_volume_integral",
        "q_max",
        "enstrophy_volume_integral",
        "centroid_x_body",
        "centroid_y_body",
        "centroid_z_body",
        "principal_x_body",
        "principal_y_body",
        "principal_z_body",
        "streamwise_alignment",
        "spanwise_alignment",
        "extent_x_body",
        "extent_y_body",
        "extent_z_body",
        "omega_max",
        "pressure_min",
        "pressure_volume_mean",
    ]
    return review[columns].sort_values(
        ["case_id", "phase_target", "side_label", "side_q_rank"]
    )


def build_flow_visualization_plan(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for case_id, case in summary.groupby("case_id", sort=False):
        adverse_index = case["My_pressure_surface_maneuver_signed"].idxmin()
        favorable_index = case["My_pressure_surface_maneuver_signed"].idxmax()
        for index, frame in case.iterrows():
            if index == favorable_index:
                yaw_role = "maximum_favorable_pressure_yaw"
                manuscript_priority = "main"
            elif index == adverse_index:
                yaw_role = "maximum_adverse_pressure_yaw"
                manuscript_priority = "main"
            else:
                yaw_role = "phase_context"
                manuscript_priority = "appendix"
            for side in ("turn", "opposite"):
                component_id = int(frame[f"dominant_component_local_id_{side}"])
                section_key = (
                    f"{case_id}_frame_{int(frame['frame_id']):05d}_{side}_"
                    f"r01_c{component_id:04d}"
                )
                rows.append(
                    {
                        "case_id": case_id,
                        "frame_id": int(frame["frame_id"]),
                        "phase_target": float(frame["phase_target"]),
                        "yaw_role": yaw_role,
                        "yaw_classification": yaw_role,
                        "manuscript_priority": manuscript_priority,
                        "figure_role": manuscript_priority,
                        "side_label": side,
                        "side_q_rank": 1,
                        "component_local_id": component_id,
                        "section_key": section_key,
                        "expected_section_key": section_key,
                        "surface_vtk": frame.get("surface_vtk", ""),
                        "My_pressure_surface_maneuver_signed": frame[
                            "My_pressure_surface_maneuver_signed"
                        ],
                        "q_total": frame["q_total"],
                        "q_asymmetry": frame["q_asymmetry"],
                        "centroid_x_body": frame[
                            f"dominant_centroid_x_body_{side}"
                        ],
                        "centroid_y_body": frame[
                            f"dominant_centroid_y_body_{side}"
                        ],
                        "centroid_z_body": frame[
                            f"dominant_centroid_z_body_{side}"
                        ],
                        "principal_x_body": frame[
                            f"dominant_principal_x_body_{side}"
                        ],
                        "principal_y_body": frame[
                            f"dominant_principal_y_body_{side}"
                        ],
                        "principal_z_body": frame[
                            f"dominant_principal_z_body_{side}"
                        ],
                    }
                )
    return pd.DataFrame(rows)


def _phase_axis(ax: plt.Axes, config: dict[str, Any], **kwargs: Any) -> None:
    format_axes(ax, config, xlim=(-0.03, 0.78), minor_ticks=False, **kwargs)
    ax.set_xticks(PHASE_TICKS, PHASE_TICK_LABELS)


def _case_ids(summary: pd.DataFrame) -> list[str]:
    available = set(summary["case_id"])
    ordered = [case for case in CASE_ORDER if case in available]
    ordered.extend(sorted(available.difference(ordered)))
    return ordered


def _plot_case_metric(
    ax: plt.Axes,
    summary: pd.DataFrame,
    config: dict[str, Any],
    column: str,
) -> None:
    for case_id in _case_ids(summary):
        data = summary.loc[summary["case_id"] == case_id].sort_values("phase_target")
        ax.plot(
            data["phase_target"],
            data[column],
            **get_case_plot_kwargs(config, case_id, include_marker=True),
        )


def plot_activity(summary: pd.DataFrame, config: dict[str, Any], output_dir: Path) -> None:
    apply_plot_style(config)
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.55), sharex=True)
    specs = (
        ("q_total", r"$I_Q=\int_{Q>Q_0}Q\,\mathrm{d}V$", r"$(a)\ I_Q$"),
        ("q_asymmetry", r"$A_Q$", r"$(b)\ A_Q$"),
        (
            "enstrophy_total",
            r"$\mathcal{E}_{\omega}=\int_{Q>Q_0}\frac{1}{2}|\boldsymbol{\omega}|^2\,\mathrm{d}V$",
            r"$(c)\ \mathcal{E}_{\omega}$",
        ),
        ("enstrophy_asymmetry", r"$A_{\mathcal{E}_{\omega}}$", r"$(d)\ A_{\mathcal{E}_{\omega}}$"),
    )
    for ax, (column, ylabel, title) in zip(axes.flat, specs):
        _plot_case_metric(ax, summary, config, column)
        _phase_axis(
            ax,
            config,
            xlabel=r"$\phi_b$" if ax in axes[-1, :] else None,
            ylabel=ylabel,
            title=title,
        )
        if "asymmetry" in column:
            ax.axhline(0.0, color="0.35", linewidth=0.5, zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(top=0.87, bottom=0.11, left=0.11, right=0.98, wspace=0.32, hspace=0.35)
    save_figure(fig, output_dir / "vortex_phase_activity", config)


def plot_yaw_linkage(summary: pd.DataFrame, config: dict[str, Any], output_dir: Path) -> None:
    apply_plot_style(config)
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.55), sharex=True)
    specs = (
        ("q_asymmetry", r"$A_Q$", r"$(a)\ A_Q$"),
        (
            "enstrophy_asymmetry",
            r"$A_{\mathcal{E}_{\omega}}$",
            r"$(b)\ A_{\mathcal{E}_{\omega}}$",
        ),
        (
            "My_pressure_from_Fx_maneuver_signed",
            r"$M^{s}_{y,p;F_x}$",
            r"$(c)\ M^{s}_{y,p;F_x}$",
        ),
        (
            "My_pressure_from_Fz_maneuver_signed",
            r"$M^{s}_{y,p;F_z}$",
            r"$(d)\ M^{s}_{y,p;F_z}$",
        ),
    )
    for ax, (column, ylabel, title) in zip(axes.flat, specs):
        _plot_case_metric(ax, summary, config, column)
        _phase_axis(
            ax,
            config,
            xlabel=r"$\phi_b$" if ax in axes[-1, :] else None,
            ylabel=ylabel,
            title=title,
        )
        ax.axhline(0.0, color="0.35", linewidth=0.5, zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(top=0.87, bottom=0.11, left=0.11, right=0.98, wspace=0.30, hspace=0.35)
    save_figure(fig, output_dir / "vortex_pressure_yaw_linkage", config)


def plot_dominant_centroids(
    summary: pd.DataFrame,
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    apply_plot_style(config)
    case_ids = _case_ids(summary)
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 5.55), sharex=True, sharey=True)
    phase_labels = (r"$0$", r"$1/4$", r"$1/2$", r"$3/4$")
    for ax, case_id in zip(axes.flat, case_ids):
        data = summary.loc[summary["case_id"] == case_id].sort_values("phase_target")
        kwargs = get_case_plot_kwargs(config, case_id)
        color = kwargs["color"]
        for side, linestyle, facecolor in (
            ("turn", "-", color),
            ("opposite", "--", "white"),
        ):
            x = data[f"dominant_centroid_x_body_{side}"].to_numpy()
            z = data[f"dominant_centroid_z_body_{side}"].to_numpy()
            q = data[f"dominant_q_volume_integral_{side}"].to_numpy()
            size = 15.0 + 38.0 * q / max(float(summary["q_total"].max()), 1.0e-12)
            ax.plot(x, z, color=color, linestyle=linestyle, linewidth=0.6)
            ax.scatter(
                x,
                z,
                s=size,
                marker="o" if side == "turn" else "s",
                facecolor=facecolor,
                edgecolor=color,
                linewidth=0.6,
                label="Turn side" if side == "turn" else "Opposite side",
                zorder=3,
            )
            for x_value, z_value, label in zip(x, z, phase_labels):
                ax.annotate(
                    label,
                    (x_value, z_value),
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=6,
                    color=color,
                )

        ax.axhline(0.0, color="0.55", linewidth=0.45, zorder=0)
        format_axes(
            ax,
            config,
            xlabel=r"$x_b/L$" if ax in axes[-1, :] else None,
            ylabel=r"$z_b/L$" if ax in axes[:, 0] else None,
            title=get_case_label(config, case_id),
            xlim=(-0.12, 0.92),
            ylim=(-0.54, 0.54),
            minor_ticks=False,
        )
        ax.set_aspect("equal", adjustable="box")

    for ax in axes.flat[len(case_ids) :]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.subplots_adjust(top=0.90, bottom=0.09, left=0.12, right=0.98, wspace=0.20, hspace=0.28)
    save_figure(fig, output_dir / "dominant_vortex_centroid_phase_map", config)


def write_notes(summary: pd.DataFrame, output_dir: Path) -> None:
    inline = summary.loc[summary["case_id"] == "startup_inline"]
    max_inline_q = float(inline["q_asymmetry"].abs().max()) if not inline.empty else np.nan
    max_inline_e = (
        float(inline["enstrophy_asymmetry"].abs().max()) if not inline.empty else np.nan
    )
    text = f"""# Phase-resolved vortex analysis

## Definitions

- The fixed threshold is $Q_0=900$ for every case and phase.
- $\\Omega_Q^*$ is the union of retained connected components after the four-cell body exclusion, $Q>Q_0$, and the 128-voxel minimum-size filter.
- $I_Q=\\int_{{\\Omega_Q^*}}Q\\,\\mathrm{{d}}V$ measures thresholded vortex activity; it is not circulation.
- $\\mathcal{{E}}_\\omega=\\int_{{\\Omega_Q^*}}|\\boldsymbol{{\\omega}}|^2/2\\,\\mathrm{{d}}V$ is thresholded enstrophy.
- $A_q=(q_\\mathrm{{turn}}-q_\\mathrm{{opp}})/(q_\\mathrm{{turn}}+q_\\mathrm{{opp}})$; negative values identify stronger activity on the opposite side.
- Pressure-yaw components use the manuscript maneuver-positive sign convention and satisfy $M^s_{{y,p}}=M^s_{{y,p;F_x}}+M^s_{{y,p;F_z}}$.
- Dominant centroids are selected independently at each phase as the connected component with the largest $I_Q$ on that side. They are not temporal vortex tracks.

## Quality checks and interpretation

- The inline control remains balanced: $\\max|A_Q|={max_inline_q:.3f}$ and $\\max|A_{{\\mathcal{{E}}_\\omega}}|={max_inline_e:.3f}$.
- The modulated cases do not exhibit a universal correspondence between unsigned vortex-activity asymmetry and the sign of $M^s_{{y,p}}$.
- The pressure moment changes through competing streamwise-force and maneuver-force lever-arm pathways. Signed circulation and vortex position therefore need to be resolved before assigning a causal vortex mechanism.
- The centroid map is suitable for selecting local, component-normal circulation planes, but component identity should first be checked against phase-matched ParaView renderings.

## Next measurements

1. Classify the dominant connected structures as leading-edge, trailing-edge, tip, or detached wake vortices using the phase-matched surface and Q renderings.
2. Through each classified core centroid, construct a plane normal to its principal axis and compute $\\Gamma=\\int_A\\boldsymbol{{\\omega}}\\mathbin{{\\cdot}}\\boldsymbol{{n}}\\,\\mathrm{{d}}A$ using a connected $Q$ or $\\lambda_2$ core mask.
3. Report $\\Gamma_\\mathrm{{turn}}$, $\\Gamma_\\mathrm{{opp}}$, their signed difference, core area, centroid, and convection from one phase to the next.
4. Co-register the circulation with left/right pressure footprints and $M^s_{{y,p;F_x}}$, $M^s_{{y,p;F_z}}$ to test the full gait-to-vortex-to-load-to-yaw chain.
5. Use additional intermediate phases only after the core identities are stable; the current four-phase set is adequate for defining the measurement geometry.

## Draft captions

**Vortex phase activity.** Phase variation of thresholded vortex activity for the inline, phase-, amplitude-, and frequency-modulated swimmers: (a) integrated $Q$, $I_Q$; (b) bilateral $Q$ asymmetry, $A_Q$; (c) thresholded enstrophy, $\\mathcal{{E}}_\\omega$; and (d) bilateral enstrophy asymmetry, $A_{{\\mathcal{{E}}_\\omega}}$. The retained domain $\\Omega_Q^*$ contains connected components satisfying $Q>900$ after exclusion of the four-cell body neighborhood and removal of components smaller than 128 voxels. Asymmetry is defined as $(q_\\mathrm{{turn}}-q_\\mathrm{{opp}})/(q_\\mathrm{{turn}}+q_\\mathrm{{opp}})$, so negative values denote greater activity on the side opposite the intended turn.

**Vortex-pressure-yaw linkage.** Phase variation of (a) bilateral integrated-$Q$ asymmetry, (b) bilateral enstrophy asymmetry, (c) the streamwise pressure-force contribution to yaw moment, and (d) the maneuver-force contribution to yaw moment. Pressure moments use the maneuver-positive sign convention and satisfy $M^s_{{y,p}}=M^s_{{y,p;F_x}}+M^s_{{y,p;F_z}}$. The absence of a universal correspondence between unsigned vortex activity and either moment pathway motivates the subsequent signed-circulation and core-position analysis.

**Dominant vortex centroids.** Body-frame streamwise-spanwise locations of the retained connected component with the largest integrated $Q$ on the turn and opposite sides at $\\phi_b=0,1/4,1/2,$ and $3/4$. Marker area is proportional to component-integrated $Q$. Components are selected independently at each phase and therefore indicate dominant-structure locations rather than temporally tracked vortex trajectories.
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = _parse_args()
    vortex_dir = args.vortex_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.allow_legacy_pose:
        validate_pose_sources(vortex_dir, args.surface_results)

    config = load_project_config(args.config_dir)
    study = get_study(config, "startup_asymmetry_study")
    yaw_sign = float(study["maneuver"]["yaw_direction_sign_paper"])
    summary, components = build_summary(vortex_dir, args.surface_results, yaw_sign)
    summary.to_csv(output_dir / "vortex_phase_summary.csv", index=False)
    build_component_review(summary, components).to_csv(
        output_dir / "vortex_component_review.csv", index=False
    )
    build_flow_visualization_plan(summary).to_csv(
        output_dir / "flow_visualization_plan.csv", index=False
    )

    plot_activity(summary, config, output_dir)
    plot_yaw_linkage(summary, config, output_dir)
    plot_dominant_centroids(summary, config, output_dir)
    write_notes(summary, output_dir)

    print(f"summary: {output_dir / 'vortex_phase_summary.csv'}")
    print(f"figures: {output_dir}")


if __name__ == "__main__":
    main()

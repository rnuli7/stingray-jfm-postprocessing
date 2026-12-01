#!/usr/bin/env python3
"""Plot circulation metrics and plane-normal-vorticity section atlases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
PHASE_LABELS = (r"$0$", r"$1/4$", r"$1/2$", r"$3/4$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section-root", type=Path, required=True)
    parser.add_argument("--surface-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--side-rank", type=int, default=1)
    parser.add_argument("--quiver-stride", type=int, default=18)
    parser.add_argument(
        "--allow-legacy-pose",
        action="store_true",
        help="Allow yaw-only legacy inputs; never use this for manuscript figures.",
    )
    return parser.parse_args()


def collect_results(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    metrics: list[pd.DataFrame] = []
    bilateral: list[pd.DataFrame] = []
    case_dirs: dict[str, Path] = {}
    for path in sorted(root.glob("*/vortex_section_metrics.csv")):
        case_dir = path.parent
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        case_id = str(frame.iloc[0]["case_id"])
        case_dirs[case_id] = case_dir
        metrics.append(frame)
        bilateral_path = case_dir / "vortex_section_bilateral_metrics.csv"
        if bilateral_path.is_file():
            paired = pd.read_csv(bilateral_path)
            if not paired.empty:
                bilateral.append(paired)
    if not metrics:
        raise ValueError(f"No vortex_section_metrics.csv files found below {root}")
    return (
        pd.concat(metrics, ignore_index=True),
        pd.concat(bilateral, ignore_index=True) if bilateral else pd.DataFrame(),
        case_dirs,
    )


def validate_pose_sources(case_dirs: dict[str, Path], surface_results: Path) -> None:
    failures: list[str] = []
    for case_id, case_dir in case_dirs.items():
        metadata_path = case_dir / "vortex_section_metadata.json"
        if not metadata_path.is_file():
            failures.append(f"{case_id}: missing {metadata_path.name}")
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("pose_source") != "rigid_restart":
            failures.append(f"{case_id}: pose_source={metadata.get('pose_source')!r}")
    surface_root = surface_results if surface_results.is_dir() else surface_results.parent
    metadata_path = surface_root / "surface_loading_metadata.json"
    if not metadata_path.is_file():
        failures.append(f"surface loading: missing {metadata_path.name}")
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("pose_source") != "rigid":
            failures.append(
                f"surface loading: pose_source={metadata.get('pose_source')!r}"
            )
    if failures:
        raise ValueError(
            "Body-frame inputs were not generated from ROT_MATX_S rigid restarts: "
            + "; ".join(failures)
        )


def surface_table(path: Path) -> pd.DataFrame:
    if path.is_dir():
        path = path / "surface_loading_selections.csv"
    data = pd.read_csv(path)
    return data.loc[
        (data["match_type"] == "phase_matched") & (data["analysis_status"] == "ok")
    ].copy()


def case_ids(data: pd.DataFrame) -> list[str]:
    available = set(data["case_id"])
    ordered = [case for case in CASE_ORDER if case in available]
    return ordered + sorted(available.difference(ordered))


def phase_axis(ax: plt.Axes, config: dict, **kwargs: object) -> None:
    format_axes(ax, config, xlim=(-0.03, 0.78), minor_ticks=False, **kwargs)
    ax.set_xticks(PHASE_TICKS, PHASE_LABELS)


def plot_metric(
    ax: plt.Axes,
    data: pd.DataFrame,
    column: str,
    config: dict,
) -> None:
    for case_id in case_ids(data):
        case = data.loc[data["case_id"] == case_id].sort_values("phase_target")
        ax.plot(
            case["phase_target"],
            case[column],
            **get_case_plot_kwargs(config, case_id, include_marker=True),
        )


def plot_circulation_summary(
    metrics: pd.DataFrame,
    bilateral: pd.DataFrame,
    config: dict,
    output_dir: Path,
    side_rank: int,
) -> None:
    apply_plot_style(config)
    selected = metrics.loc[
        (metrics["side_q_rank"] == side_rank) & (metrics["section_status"] == "ok")
    ]
    paired = bilateral.loc[bilateral["side_q_rank"] == side_rank]
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.55), sharex=True)
    for ax, side, title in (
        (axes[0, 0], "turn", r"$(a)\ |\Gamma_{\mathrm{turn}}|$"),
        (axes[0, 1], "opposite", r"$(b)\ |\Gamma_{\mathrm{opp}}|$"),
    ):
        plot_metric(
            ax,
            selected.loc[selected["side_label"] == side].assign(
                gamma_magnitude=lambda data: data["gamma_signed"].abs()
            ),
            "gamma_magnitude",
            config,
        )
        phase_axis(ax, config, ylabel=r"$|\Gamma|$", title=title)

    for ax, column, ylabel, title in (
        (
            axes[1, 0],
            "gamma_activity_asymmetry",
            r"$A_{|\Gamma|}$",
            r"$(c)\ A_{|\Gamma|}$",
        ),
        (
            axes[1, 1],
            "gamma_signed_pair_sum_normalized",
            r"$S_{\Gamma}$",
            r"$(d)\ S_{\Gamma}$",
        ),
    ):
        plot_metric(ax, paired, column, config)
        phase_axis(
            ax,
            config,
            xlabel=r"$\phi_b$",
            ylabel=ylabel,
            title=title,
        )
        ax.axhline(0.0, color="0.35", linewidth=0.5, zorder=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(top=0.87, bottom=0.11, left=0.11, right=0.98, wspace=0.28, hspace=0.35)
    save_figure(fig, output_dir / "section_circulation_phase", config)


def plot_circulation_pressure_linkage(
    bilateral: pd.DataFrame,
    surface: pd.DataFrame,
    config: dict,
    output_dir: Path,
    side_rank: int,
) -> None:
    paired = bilateral.loc[bilateral["side_q_rank"] == side_rank].copy()
    pressure = surface[
        [
            "case_id",
            "h5_frame_id",
            "My_pressure_surface_maneuver_signed",
            "My_pressure_surface_from_Fx",
            "My_pressure_surface_from_Fz",
        ]
    ].rename(columns={"h5_frame_id": "frame_id"})
    yaw_sign = float(
        get_study(config, "startup_asymmetry_study")["maneuver"][
            "yaw_direction_sign_paper"
        ]
    )
    pressure["My_pressure_from_Fx_maneuver_signed"] = yaw_sign * pressure[
        "My_pressure_surface_from_Fx"
    ]
    pressure["My_pressure_from_Fz_maneuver_signed"] = yaw_sign * pressure[
        "My_pressure_surface_from_Fz"
    ]
    merged = paired.merge(pressure, on=["case_id", "frame_id"], validate="one_to_one")

    apply_plot_style(config)
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.55), sharex=True)
    specs = (
        (
            "gamma_activity_asymmetry",
            r"$A_{|\Gamma|}$",
            r"$(a)\ A_{|\Gamma|}$",
        ),
        (
            "My_pressure_surface_maneuver_signed",
            r"$M^s_{y,p}$",
            r"$(b)\ M^s_{y,p}$",
        ),
        (
            "My_pressure_from_Fx_maneuver_signed",
            r"$M^s_{y,p;F_x}$",
            r"$(c)\ M^s_{y,p;F_x}$",
        ),
        (
            "My_pressure_from_Fz_maneuver_signed",
            r"$M^s_{y,p;F_z}$",
            r"$(d)\ M^s_{y,p;F_z}$",
        ),
    )
    for ax, (column, ylabel, title) in zip(axes.flat, specs):
        plot_metric(ax, merged, column, config)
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
    fig.subplots_adjust(top=0.87, bottom=0.11, left=0.11, right=0.98, wspace=0.30, hspace=0.35)
    save_figure(fig, output_dir / "section_circulation_pressure_linkage", config)


def resolve_npz(row: pd.Series, case_dirs: dict[str, Path]) -> Path:
    recorded = Path(str(row["section_npz"]))
    if recorded.is_file():
        return recorded
    candidate = case_dirs[str(row["case_id"])] / "sections_npz" / recorded.name
    if not candidate.is_file():
        raise FileNotFoundError(f"Section NPZ not found: {candidate}")
    return candidate


def global_section_scales(
    selected: pd.DataFrame,
    case_dirs: dict[str, Path],
) -> tuple[float, float]:
    omega_values: list[np.ndarray] = []
    speed_values: list[np.ndarray] = []
    for _, row in selected.iterrows():
        with np.load(resolve_npz(row, case_dirs)) as data:
            fluid = data["fluid_indicator"] > 0.5
            omega_values.append(np.abs(data["omega_normal"][fluid]))
            speed = np.hypot(data["velocity_horizontal"], data["velocity_vertical"])
            speed_values.append(speed[fluid & np.isfinite(speed)])
    omega = np.concatenate([value[np.isfinite(value)] for value in omega_values])
    speed = np.concatenate([value[np.isfinite(value)] for value in speed_values])
    return float(np.percentile(omega, 99.0)), float(np.percentile(speed, 95.0))


def draw_section(
    ax: plt.Axes,
    row: pd.Series,
    case_dirs: dict[str, Path],
    config: dict,
    omega_limit: float,
    velocity_scale: float,
    quiver_stride: int,
) -> plt.cm.ScalarMappable:
    with np.load(resolve_npz(row, case_dirs)) as data:
        horizontal = data["horizontal"]
        vertical = data["vertical"]
        omega = np.ma.masked_where(data["fluid_indicator"] <= 0.5, data["omega_normal"])
        levels = np.linspace(-omega_limit, omega_limit, 25)
        image = ax.contourf(
            horizontal,
            vertical,
            omega,
            levels=levels,
            cmap="RdBu_r",
            extend="both",
        )
        if np.nanmin(data["q"]) <= 900.0 <= np.nanmax(data["q"]):
            ax.contour(
                horizontal,
                vertical,
                data["q"],
                levels=[900.0],
                colors="0.25",
                linewidths=0.35,
                linestyles="dotted",
            )
        core = data["core_indicator"].astype(float)
        if np.nanmin(core) < 0.5 < np.nanmax(core):
            ax.contour(
                horizontal,
                vertical,
                core,
                levels=[0.5],
                colors="black",
                linewidths=0.65,
            )
        stride = max(1, quiver_stride)
        sample = np.s_[::stride, ::stride]
        ax.quiver(
            horizontal[sample],
            vertical[sample],
            data["velocity_horizontal"][sample],
            data["velocity_vertical"][sample],
            color="0.15",
            alpha=0.45,
            width=0.002,
            angles="xy",
            scale_units="xy",
            scale=max(velocity_scale / 0.04, 1.0e-12),
        )
    format_axes(
        ax,
        config,
        minor_ticks=False,
    )
    ax.set_aspect("equal", adjustable="box")
    return image


def plot_section_grid(
    rows: pd.DataFrame,
    case_id: str,
    phases: list[float],
    filename: str,
    case_dirs: dict[str, Path],
    config: dict,
    output_dir: Path,
    omega_limit: float,
    velocity_scale: float,
    quiver_stride: int,
) -> None:
    apply_plot_style(config)
    fig, axes = plt.subplots(
        len(phases),
        2,
        figsize=(6.85, 2.75 * len(phases) + 0.6),
        squeeze=False,
        constrained_layout=True,
    )
    image = None
    for row_index, phase in enumerate(phases):
        phase_rows = rows.loc[np.isclose(rows["phase_target"], phase)]
        for column, side in enumerate(("turn", "opposite")):
            match = phase_rows.loc[phase_rows["side_label"] == side]
            if match.empty:
                axes[row_index, column].set_visible(False)
                continue
            image = draw_section(
                axes[row_index, column],
                match.iloc[0],
                case_dirs,
                config,
                omega_limit,
                velocity_scale,
                quiver_stride,
            )
            axes[row_index, column].set_title(
                rf"$\phi_b={PHASE_LABELS[PHASE_TICKS.index(phase)][1:-1]},\ "
                + (r"\mathrm{turn}$" if side == "turn" else r"\mathrm{opp}$")
            )
            if row_index == len(phases) - 1:
                axes[row_index, column].set_xlabel(r"$\xi/L$")
            if column == 0:
                axes[row_index, column].set_ylabel(r"$\eta/L$")
    if image is not None:
        colorbar = fig.colorbar(
            image,
            ax=axes,
            orientation="horizontal",
            fraction=0.025,
            pad=0.035,
            shrink=0.78,
        )
        colorbar.set_label(r"$\omega_n$")
    fig.suptitle(get_case_label(config, case_id))
    save_figure(fig, output_dir / filename, config)


def plot_section_atlases(
    metrics: pd.DataFrame,
    surface: pd.DataFrame,
    case_dirs: dict[str, Path],
    config: dict,
    output_dir: Path,
    side_rank: int,
    quiver_stride: int,
) -> None:
    selected = metrics.loc[
        (metrics["side_q_rank"] == side_rank) & (metrics["section_status"] == "ok")
    ].copy()
    omega_limit, velocity_scale = global_section_scales(selected, case_dirs)
    for case_id in case_ids(selected):
        case_rows = selected.loc[selected["case_id"] == case_id]
        plot_section_grid(
            case_rows,
            case_id,
            list(PHASE_TICKS),
            f"plane_normal_vorticity_atlas_{case_id}",
            case_dirs,
            config,
            output_dir,
            omega_limit,
            velocity_scale,
            quiver_stride,
        )
        case_surface = surface.loc[surface["case_id"] == case_id]
        extrema = case_surface.loc[
            [
                case_surface["My_pressure_surface_maneuver_signed"].idxmin(),
                case_surface["My_pressure_surface_maneuver_signed"].idxmax(),
            ]
        ]
        phases = sorted(extrema["base_phase"].round(2).unique().tolist())
        plot_section_grid(
            case_rows,
            case_id,
            phases,
            f"plane_normal_vorticity_yaw_contrast_{case_id}",
            case_dirs,
            config,
            output_dir,
            omega_limit,
            velocity_scale,
            quiver_stride,
        )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_project_config(args.config_dir)
    metrics, bilateral, case_dirs = collect_results(args.section_root)
    if not args.allow_legacy_pose:
        validate_pose_sources(case_dirs, args.surface_results)
    surface = surface_table(args.surface_results)
    metrics.to_csv(output_dir / "vortex_section_metrics_all_cases.csv", index=False)
    bilateral.to_csv(output_dir / "vortex_section_bilateral_all_cases.csv", index=False)
    plot_circulation_summary(metrics, bilateral, config, output_dir, args.side_rank)
    plot_circulation_pressure_linkage(
        bilateral, surface, config, output_dir, args.side_rank
    )
    plot_section_atlases(
        metrics,
        surface,
        case_dirs,
        config,
        output_dir,
        args.side_rank,
        args.quiver_stride,
    )
    print(f"figures: {output_dir}")


if __name__ == "__main__":
    main()

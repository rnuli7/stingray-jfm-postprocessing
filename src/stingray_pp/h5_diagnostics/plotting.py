"""Compact diagnostic figures for HDF5 instability analysis."""

from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import numpy as np


TURN_COLOR = "#9E2A2B"
OPPOSITE_COLOR = "#355C7D"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.linewidth": 0.7,
            "lines.linewidth": 0.8,
            "legend.frameon": False,
            "mathtext.fontset": "stix",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def _format_axis(axis: plt.Axes, *, minor: bool = True) -> None:
    axis.grid(False)
    axis.tick_params(which="major", direction="in", top=True, right=True, length=4.0, width=0.7)
    axis.tick_params(which="minor", direction="in", top=True, right=True, length=2.0, width=0.6)
    if minor:
        if axis.get_xscale() == "linear":
            axis.xaxis.set_minor_locator(AutoMinorLocator(2))
        if axis.get_yscale() == "linear":
            axis.yaxis.set_minor_locator(AutoMinorLocator(2))
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.7)


def _save(figure: plt.Figure, path: Path) -> None:
    figure.savefig(path.with_suffix(".pdf"))
    figure.savefig(path.with_suffix(".png"))
    plt.close(figure)


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for source in csv.DictReader(handle):
            row: dict[str, Any] = {}
            for key, value in source.items():
                if value is None or value == "":
                    row[key] = np.nan
                    continue
                try:
                    row[key] = float(value)
                except ValueError:
                    row[key] = value
            rows.append(row)
    return rows


def _numeric_columns(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not rows:
        return {}
    return {
        key: np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
        for key in rows[0]
        if all(isinstance(row.get(key, np.nan), (int, float, np.integer, np.floating)) for row in rows)
    }


def plot_frame_histories(metrics: dict[str, np.ndarray], output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True)
    x = metrics["t_over_T"]
    panels = (
        ("q_max", r"$Q_{\max}$"),
        ("omega_p99", r"$|\boldsymbol{\omega}|_{99}$"),
        ("pressure_gradient_max", r"$|\nabla p|_{\max}$"),
        ("relative_divergence_rms", r"$\|\nabla\!\cdot\!\boldsymbol{u}\|_2/\|\nabla\boldsymbol{u}\|_2$"),
    )
    for axis, (metric, ylabel) in zip(axes.ravel(), panels, strict=True):
        axis.plot(x, metrics[f"turn_{metric}"], color=TURN_COLOR, label="Turning side")
        axis.plot(x, metrics[f"opposite_{metric}"], color=OPPOSITE_COLOR, label="Opposite side")
        axis.set_ylabel(ylabel)
        _format_axis(axis)
    axes[0, 0].legend(loc="best")
    for axis in axes[-1, :]:
        axis.set_xlabel(r"$t/T$")
    figure.tight_layout()
    _save(figure, output_dir / "h5_instability_time_histories")


def plot_side_ratios(metrics: dict[str, np.ndarray], output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.0, 3.0))
    denominator_floor = np.finfo(float).eps
    definitions = (
        ("q_p99", r"$Q_{99}$"),
        ("omega_p99", r"$|\boldsymbol{\omega}|_{99}$"),
        ("pressure_gradient_max", r"$|\nabla p|_{\max}$"),
    )
    colors = (TURN_COLOR, "#C97920", "#4A6F3B")
    for (metric, label), color in zip(definitions, colors, strict=True):
        numerator = metrics[f"turn_{metric}"]
        denominator = np.abs(metrics[f"opposite_{metric}"])
        ratio = numerator / np.maximum(denominator, denominator_floor)
        axis.plot(metrics["t_over_T"], ratio, color=color, label=label)
    axis.axhline(1.0, color="0.25", linewidth=0.6)
    axis.set_xlabel(r"$t/T$")
    axis.set_ylabel(r"turning-side/opposite-side ratio")
    axis.legend(ncol=3, loc="best")
    _format_axis(axis)
    figure.tight_layout()
    _save(figure, output_dir / "turn_side_amplification")


def plot_phase_emergence(metrics: dict[str, np.ndarray], output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    active = metrics["turn_q_active_cells"]
    color = metrics["t_over_T"]
    first = axes[0].scatter(metrics["base_phase"], active, c=color, s=18, cmap="viridis")
    axes[0].set_xlabel(r"$\phi_b$")
    axes[0].set_ylabel(r"$N(Q\geq Q_{\mathrm{thr}})$, turning side")
    axes[1].scatter(metrics["fin_phase_difference"], active, c=color, s=18, cmap="viridis")
    axes[1].set_xlabel(r"$\Delta\phi_{L-R}$")
    for axis in axes:
        _format_axis(axis)
    colorbar = figure.colorbar(first, ax=axes, fraction=0.04, pad=0.03)
    colorbar.set_label(r"$t/T$")
    figure.subplots_adjust(left=0.10, right=0.91, bottom=0.20, top=0.96, wspace=0.24)
    _save(figure, output_dir / "phase_of_q_structure_emergence")


def plot_saved_timestep(metrics: dict[str, np.ndarray], output_dir: Path) -> None:
    if "saved_dt" not in metrics or not np.any(np.isfinite(metrics["saved_dt"])):
        return
    figure, axis = plt.subplots(figsize=(5.0, 3.0))
    axis.plot(metrics["t_over_T"], metrics["saved_dt"], color="black", label=r"$\Delta t$")
    if "saved_dt_last" in metrics:
        axis.plot(
            metrics["t_over_T"],
            metrics["saved_dt_last"],
            color="#C97920",
            label=r"$\Delta t_{\mathrm{last}}$",
        )
    axis.set_yscale("log")
    axis.set_xlabel(r"$t/T$")
    axis.set_ylabel(r"saved time step")
    axis.legend(loc="best")
    _format_axis(axis)
    figure.tight_layout()
    _save(figure, output_dir / "saved_timestep_history")


def plot_component_tracks(components: list[dict[str, Any]], output_dir: Path) -> None:
    if not components or "track_id" not in components[0]:
        return
    counts = Counter(int(row["track_id"]) for row in components)
    retained = {track_id for track_id, _ in counts.most_common(8)}
    subset = [row for row in components if int(row["track_id"]) in retained]
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    for track_id in sorted(retained):
        track = sorted(
            (row for row in subset if int(row["track_id"]) == track_id),
            key=lambda row: float(row["time"]),
        )
        if not track:
            continue
        values = lambda key: np.asarray([float(row[key]) for row in track], dtype=float)
        label = rf"${int(track_id)}$"
        time_key = "t_over_T" if "t_over_T" in track[0] else "time"
        axes[0].plot(values(time_key), values("volume"), label=label)
        axes[1].plot(
            values("centroid_x_body"),
            values("centroid_z_body"),
            marker="o",
            markersize=2.5,
            label=label,
        )
        axes[2].plot(values("time"), values("streamwise_alignment"), label=label)
    axes[0].set_xlabel(r"$t/T$" if "t_over_T" in subset[0] else r"$t$")
    axes[0].set_ylabel(r"$V_Q$")
    axes[1].set_xlabel(r"$x_b$")
    axes[1].set_ylabel(r"$z_b$")
    axes[1].axhline(0.0, color="0.35", linewidth=0.5)
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[2].set_xlabel(r"$t$")
    axes[2].set_ylabel(r"$|\boldsymbol{e}_1\!\cdot\!\boldsymbol{e}_{x_b}|$")
    axes[2].set_ylim(-0.02, 1.02)
    for axis in axes:
        _format_axis(axis)
    axes[0].legend(title="Track", ncol=2, fontsize=6, title_fontsize=6)
    figure.tight_layout()
    _save(figure, output_dir / "q_component_tracks")


def plot_slice_extract(path: Path, output_dir: Path) -> None:
    data = np.load(path)
    x = data["x_body_mid"]
    z = data["z_body_mid"]
    q_threshold = float(data["q_threshold"])
    panels = (
        (data["q_max_y"], r"$\max_y Q$", "magma", 0.0, None),
        (data["omega_max_y"], r"$\max_y |\boldsymbol{\omega}|$", "magma", 0.0, None),
        (data["pressure_gradient_max_y"], r"$\max_y |\nabla p|$", "magma", 0.0, None),
        (data["divergence_abs_max_y"], r"$\max_y |\nabla\!\cdot\!\boldsymbol{u}|$", "viridis", 0.0, None),
    )
    figure, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True, sharey=True)
    for axis, (values, title, cmap, lower, upper) in zip(axes.ravel(), panels, strict=True):
        finite = values[np.isfinite(values)]
        if upper is None and finite.size:
            upper = float(np.percentile(finite, 99.5))
        image = axis.pcolormesh(x, z, values, shading="auto", cmap=cmap, vmin=lower, vmax=upper)
        if title == r"$\max_y Q$":
            try:
                axis.contour(x, z, values, levels=[q_threshold], colors="white", linewidths=0.5)
            except ValueError:
                pass
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
        _format_axis(axis)
    for axis in axes[-1, :]:
        axis.set_xlabel(r"$x_b/L$")
    for axis in axes[:, 0]:
        axis.set_ylabel(r"$z_b/L$")
    figure.suptitle(rf"$t={float(data['time']):.4g}$", y=0.995)
    figure.tight_layout()
    _save(figure, output_dir / path.stem)


def plot_all(output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    slices_dir = plots_dir / "slices"
    plots_dir.mkdir(parents=True, exist_ok=True)
    slices_dir.mkdir(parents=True, exist_ok=True)
    _style()
    metric_rows = _read_rows(output_dir / "frame_metrics.csv")
    metrics = _numeric_columns(metric_rows)
    if not metrics:
        raise ValueError(f"No frame metrics found in {output_dir / 'frame_metrics.csv'}.")
    components_path = output_dir / "q_components.csv"
    components = _read_rows(components_path)
    if components and "t_over_T" not in components[0]:
        phase_lookup = {
            int(frame_id): float(t_over_t)
            for frame_id, t_over_t in zip(metrics["frame_id"], metrics["t_over_T"], strict=True)
        }
        for row in components:
            row["t_over_T"] = phase_lookup.get(int(row["frame_id"]), np.nan)
    plot_frame_histories(metrics, plots_dir)
    plot_side_ratios(metrics, plots_dir)
    plot_phase_emergence(metrics, plots_dir)
    plot_saved_timestep(metrics, plots_dir)
    plot_component_tracks(components, plots_dir)
    for path in sorted((output_dir / "extracts").glob("frame_*.npz")):
        plot_slice_extract(path, slices_dir)

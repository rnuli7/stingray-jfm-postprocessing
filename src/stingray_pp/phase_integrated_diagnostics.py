"""Integrated and waveform-shape diagnostics for phase-conditioned histories.

All integrations operate on the uniform, per-cycle phase samples created by
``phase_diagnostics``.  Consequently, each completed cycle has equal weight
even when the flow solver used a nonuniform time step.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.plotting import (
    format_axes,
    get_case_label,
    get_case_plot_kwargs,
    get_color,
    get_figure_size,
    get_style_section,
    save_figure,
)


@dataclass(frozen=True)
class IntegratedMetric:
    """Definition of one quantity used by the integrated diagnostics."""

    data_key: str
    column: str
    symbol: str
    integral_symbol: str
    integral_label: str
    signed: bool = True


NET_BUDGET_METRICS = [
    IntegratedMetric("force_total", "Fx", r"$F_x$", r"$J_x$", r"$J_x$"),
    IntegratedMetric(
        "force_total",
        "net_lateral_force_signed",
        r"$F_{\mathrm{man}}$",
        r"$J_{\mathrm{man}}$",
        r"$J_{\mathrm{man}}$",
    ),
    IntegratedMetric(
        "moment",
        "yaw_moment_signed",
        r"$M_{\mathrm{yaw}}$",
        r"$K_{\mathrm{yaw}}$",
        r"$K_{\mathrm{yaw}}$",
    ),
    IntegratedMetric(
        "power_total",
        "P_input",
        r"$P_{\mathrm{in}}$",
        r"$E_{\mathrm{in}}$",
        r"$E_{\mathrm{in}}$",
        False,
    ),
]


SHAPE_METRICS = [
    ("force_total", "Fx", r"$F_x'/F_{x,\mathrm{rms}}'$"),
    (
        "force_total",
        "net_lateral_force_signed",
        r"$F_{\mathrm{man}}'/F_{\mathrm{man},\mathrm{rms}}'$",
    ),
    (
        "moment",
        "yaw_moment_signed",
        r"$M_{\mathrm{yaw}}'/M_{\mathrm{yaw},\mathrm{rms}}'$",
    ),
    ("power_total", "P_input", r"$P_{\mathrm{in}}'/P_{\mathrm{in},\mathrm{rms}}'$"),
]

DIFFERENCE_LABELS = {
    "Fx": r"$F_x-F_{x,0}$",
    "net_lateral_force_signed": r"$F_{\mathrm{man}}-F_{\mathrm{man},0}$",
    "yaw_moment_signed": r"$M_{\mathrm{yaw}}-M_{\mathrm{yaw},0}$",
    "P_input": r"$P_{\mathrm{in}}-P_{\mathrm{in},0}$",
}

HARMONIC_TITLES = {
    "Fx": r"$F_x$",
    "net_lateral_force_signed": r"$F_{\mathrm{man}}$",
    "yaw_moment_signed": r"$M_{\mathrm{yaw}}$",
    "P_input": r"$P_{\mathrm{in}}$",
}


def _save(
    fig: plt.Figure,
    output_dir: Path,
    filename: str,
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in save_figure(fig, output_dir / filename, config, close=True):
        print(f"  saved: {path}")


def _format_phase_axis(
    ax: plt.Axes,
    config: dict[str, Any],
    *,
    ylabel: str,
    xlabel: bool = True,
) -> None:
    format_axes(
        ax,
        config,
        xlabel=r"$\phi_b$" if xlabel else None,
        ylabel=ylabel,
        xlim=(0.0, 1.0),
        grid=False,
        minor_ticks=False,
    )
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([r"$0$", r"$1/4$", r"$1/2$", r"$3/4$", r"$1$"])
    ymin, ymax = ax.get_ylim()
    if ymin < 0.0 < ymax:
        ax.axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)


def _figure_legend(
    fig: plt.Figure,
    axes: np.ndarray,
    config: dict[str, Any],
    ncol: int,
) -> None:
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if not handles:
        return
    legend = get_style_section(config, "legend")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=max(1, ncol),
        frameon=legend.get("frameon", False),
        handlelength=legend.get("handlelength", 2.0),
        columnspacing=legend.get("columnspacing", 0.8),
        bbox_to_anchor=(0.5, 1.0),
    )


def _samples(
    cache: dict[str, dict[str, Any]],
    case_id: str,
    data_key: str,
    column: str,
) -> pd.DataFrame:
    result = cache.get(case_id, {}).get(data_key)
    if result is None or column not in result.samples.columns:
        return pd.DataFrame(columns=["cycle_index", "phase", column])
    return result.samples[["cycle_index", "phase", column]].dropna().copy()


def cumulative_midpoint_integral(
    phase: np.ndarray,
    values: np.ndarray,
    *,
    period: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate phase-centred samples and return values at phase-bin edges."""

    phase = np.asarray(phase, dtype=float)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(phase) & np.isfinite(values)
    phase = phase[finite]
    values = values[finite]
    if phase.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    order = np.argsort(phase)
    values = values[order]
    n_phase = len(values)
    edges = np.linspace(0.0, 1.0, n_phase + 1)
    cumulative = np.concatenate(([0.0], np.cumsum(values) * period / n_phase))
    return edges, cumulative


def cycle_integrals(
    samples: pd.DataFrame,
    column: str,
    *,
    period: float,
) -> pd.DataFrame:
    """Return midpoint-rule integrals for every complete conditioned cycle."""

    rows: list[dict[str, float | int]] = []
    if samples.empty or column not in samples.columns:
        return pd.DataFrame(columns=["cycle_index", "cycle_center", column])
    for cycle_index, group in samples.groupby("cycle_index", sort=True):
        values = group[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        rows.append(
            {
                "cycle_index": int(cycle_index),
                "cycle_center": float(cycle_index) + 0.5,
                column: float(period * np.mean(finite)),
            }
        )
    return pd.DataFrame(rows)


def _plot_cumulative_budgets(
    config: dict[str, Any],
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    output_dir: Path,
    *,
    period: float,
) -> pd.DataFrame:
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    rows: list[pd.DataFrame] = []
    plotted = False

    for ax, metric in zip(axes.flat, NET_BUDGET_METRICS):
        for case_id in case_ids:
            samples = _samples(cache, case_id, metric.data_key, metric.column)
            profiles: list[np.ndarray] = []
            edges: np.ndarray | None = None
            for _, cycle in samples.groupby("cycle_index", sort=True):
                x, cumulative = cumulative_midpoint_integral(
                    cycle["phase"].to_numpy(dtype=float),
                    cycle[metric.column].to_numpy(dtype=float),
                    period=period,
                )
                if edges is None:
                    edges = x
                if edges is not None and len(cumulative) == len(edges):
                    profiles.append(cumulative)
            if edges is None or not profiles:
                continue

            values = np.vstack(profiles)
            mean = np.nanmean(values, axis=0)
            std = np.nanstd(values, axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
            kwargs = get_case_plot_kwargs(config, case_id)
            ax.plot(edges, mean, **kwargs)
            ax.fill_between(
                edges,
                mean - std,
                mean + std,
                color=kwargs["color"],
                alpha=0.10,
                linewidth=0.0,
            )
            rows.append(
                pd.DataFrame(
                    {
                        "case_id": case_id,
                        "quantity": metric.column,
                        "phase": edges,
                        "cumulative_mean": mean,
                        "cumulative_std": std,
                        "n_cycles": len(values),
                    }
                )
            )
            plotted = True
        _format_phase_axis(ax, config, ylabel=metric.integral_label)

    if plotted:
        _figure_legend(fig, axes, config, len(case_ids))
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), pad=0.55)
        _save(fig, output_dir, "phase_cumulative_impulse_work", config)
    else:
        plt.close(fig)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _build_cycle_budgets(
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    *,
    period: float,
) -> pd.DataFrame:
    definitions = [
        ("force_total", "Fx", "J_x"),
        ("force_total", "net_lateral_force_signed", "J_maneuver"),
        ("moment", "yaw_moment_signed", "K_yaw"),
        ("power_total", "P_input", "E_input"),
        ("power_total", "P_negative_magnitude", "W_input_positive"),
        ("power_total", "P_positive", "W_returned"),
        ("power_right_pec", "P_negative_magnitude", "W_input_positive_right"),
        ("power_right_pec", "P_positive", "W_returned_right"),
        ("power_left_pec", "P_negative_magnitude", "W_input_positive_left"),
        ("power_left_pec", "P_positive", "W_returned_left"),
    ]
    outputs: list[pd.DataFrame] = []
    for case_id in case_ids:
        merged: pd.DataFrame | None = None
        for data_key, column, output_column in definitions:
            integrals = cycle_integrals(
                _samples(cache, case_id, data_key, column),
                column,
                period=period,
            ).rename(columns={column: output_column})
            if integrals.empty:
                continue
            keys = ["cycle_index", "cycle_center"]
            merged = integrals if merged is None else merged.merge(integrals, on=keys, how="outer")
        if merged is None:
            continue
        merged.insert(0, "case_id", case_id)
        outputs.append(merged)

    if not outputs:
        return pd.DataFrame()
    budgets = pd.concat(outputs, ignore_index=True).sort_values(
        ["case_id", "cycle_index"]
    )
    energy = budgets.get("E_input", pd.Series(np.nan, index=budgets.index)).to_numpy(dtype=float)
    input_work = budgets.get(
        "W_input_positive", pd.Series(np.nan, index=budgets.index)
    ).to_numpy(dtype=float)
    returned_work = budgets.get(
        "W_returned", pd.Series(np.nan, index=budgets.index)
    ).to_numpy(dtype=float)
    safe_energy = np.where(np.abs(energy) > 1.0e-12, energy, np.nan)
    budgets["J_x_per_E_input"] = budgets.get("J_x", np.nan) / safe_energy
    budgets["abs_J_maneuver_per_E_input"] = np.abs(budgets.get("J_maneuver", np.nan)) / safe_energy
    budgets["abs_K_yaw_per_E_input"] = np.abs(budgets.get("K_yaw", np.nan)) / safe_energy
    maneuver = budgets.get("J_maneuver", pd.Series(np.nan, index=budgets.index)).to_numpy(dtype=float)
    safe_maneuver = np.where(np.abs(maneuver) > 1.0e-10, maneuver, np.nan)
    budgets["effective_yaw_moment_arm"] = budgets.get("K_yaw", np.nan) / safe_maneuver
    signed_work_sum = input_work + returned_work
    budgets["returned_work_fraction"] = np.divide(
        returned_work,
        signed_work_sum,
        out=np.full_like(returned_work, np.nan),
        where=np.abs(signed_work_sum) > 1.0e-12,
    )
    return budgets.reset_index(drop=True)


def _plot_cycle_table(
    config: dict[str, Any],
    budgets: pd.DataFrame,
    case_ids: list[str],
    output_dir: Path,
    specs: list[tuple[str, str]],
    filename: str,
) -> None:
    if budgets.empty:
        return
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    plotted = False
    for ax, (column, ylabel) in zip(axes.flat, specs):
        if column not in budgets.columns:
            ax.set_visible(False)
            continue
        for case_id in case_ids:
            rows = budgets[budgets["case_id"] == case_id]
            if rows.empty or rows[column].notna().sum() == 0:
                continue
            ax.plot(
                rows["cycle_center"],
                rows[column],
                **get_case_plot_kwargs(config, case_id, include_marker=True),
            )
            plotted = True
        format_axes(
            ax,
            config,
            xlabel=r"$n+1/2$",
            ylabel=ylabel,
            grid=False,
            minor_ticks=False,
        )
        ymin, ymax = ax.get_ylim()
        if ymin < 0.0 < ymax:
            ax.axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
    if plotted:
        _figure_legend(fig, axes, config, len(case_ids))
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), pad=0.55)
        _save(fig, output_dir, filename, config)
    else:
        plt.close(fig)


def _plot_work_decomposition(
    config: dict[str, Any],
    budgets: pd.DataFrame,
    case_ids: list[str],
    output_dir: Path,
) -> None:
    if budgets.empty:
        return
    right = get_color(config, "fin_right", "#0072B2")
    left = get_color(config, "fin_left", "#009E73")
    dark = get_color(config, "dark_gray", "#4D4D4D")
    fin_specs = [
        (
            "W_input_positive",
            "W_returned",
            r"$W_{\mathrm{in}}^+$",
            r"$W_{\mathrm{ret}}$",
            dark,
        ),
        (
            "W_input_positive_right",
            "W_returned_right",
            r"$W_{\mathrm{in},R}^+$",
            r"$W_{\mathrm{ret},R}$",
            right,
        ),
        (
            "W_input_positive_left",
            "W_returned_left",
            r"$W_{\mathrm{in},L}^+$",
            r"$W_{\mathrm{ret},L}$",
            left,
        ),
    ]
    width, _ = get_figure_size(config, "double_column")
    for case_id in case_ids:
        rows = budgets[budgets["case_id"] == case_id]
        if rows.empty:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(width, 2.25))
        plotted = False
        for ax, (positive, negative, positive_label, negative_label, color) in zip(axes, fin_specs):
            if positive not in rows.columns or negative not in rows.columns:
                ax.set_visible(False)
                continue
            ax.plot(
                rows["cycle_center"],
                rows[positive],
                color=color,
                marker="o",
                label=positive_label,
            )
            ax.plot(
                rows["cycle_center"],
                rows[negative],
                color=color,
                linestyle="--",
                marker="s",
                label=negative_label,
            )
            format_axes(
                ax,
                config,
                xlabel=r"$n+1/2$",
                ylabel=r"$W$",
                grid=False,
                minor_ticks=False,
            )
            ax.legend(loc="best", frameon=False)
            plotted = True
        if plotted:
            fig.suptitle(get_case_label(config, case_id), y=0.995)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), pad=0.55)
            _save(fig, output_dir, f"cycle_work_decomposition_{case_id}", config)
        else:
            plt.close(fig)


def normalize_cycle_waveforms(samples: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean-centre and RMS-normalize each cycle independently."""

    if samples.empty or column not in samples.columns:
        return samples.copy()
    out = samples.copy()
    for _, indices in out.groupby("cycle_index").groups.items():
        values = out.loc[indices, column].to_numpy(dtype=float)
        centered = values - np.nanmean(values)
        rms = float(np.sqrt(np.nanmean(centered**2)))
        out.loc[indices, column] = centered / rms if rms > 1.0e-12 else np.nan
    return out


def _periodic_profile(phase: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phase = np.asarray(phase, dtype=float)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(phase) & np.isfinite(values)
    phase = phase[finite]
    values = values[finite]
    if phase.size == 0:
        return np.array([]), np.array([])
    order = np.argsort(phase)
    phase = phase[order]
    values = values[order]
    extended_phase = np.concatenate(([phase[-1] - 1.0], phase, [phase[0] + 1.0]))
    extended_values = np.concatenate(([values[-1]], values, [values[0]]))
    plot_phase = np.concatenate(([0.0], phase, [1.0]))
    return plot_phase, np.interp(plot_phase, extended_phase, extended_values)


def _plot_normalized_waveforms(
    config: dict[str, Any],
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    output_dir: Path,
) -> pd.DataFrame:
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    output: list[pd.DataFrame] = []
    plotted = False
    for ax, (data_key, column, ylabel) in zip(axes.flat, SHAPE_METRICS):
        for case_id in case_ids:
            normalized = normalize_cycle_waveforms(
                _samples(cache, case_id, data_key, column), column
            )
            if normalized.empty:
                continue
            grouped = normalized.groupby("phase")[column]
            summary = grouped.agg(["mean", "std", "count"]).reset_index()
            summary["std"] = summary["std"].fillna(0.0)
            phase, mean = _periodic_profile(summary["phase"], summary["mean"])
            _, std = _periodic_profile(summary["phase"], summary["std"])
            kwargs = get_case_plot_kwargs(config, case_id)
            ax.plot(phase, mean, **kwargs)
            ax.fill_between(
                phase,
                mean - std,
                mean + std,
                color=kwargs["color"],
                alpha=0.10,
                linewidth=0.0,
            )
            saved = summary.rename(
                columns={"mean": "normalized_mean", "std": "normalized_std", "count": "n_cycles"}
            )
            saved.insert(0, "quantity", column)
            saved.insert(0, "case_id", case_id)
            output.append(saved)
            plotted = True
        _format_phase_axis(ax, config, ylabel=ylabel)
    if plotted:
        _figure_legend(fig, axes, config, len(case_ids))
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), pad=0.55)
        _save(fig, output_dir, "phase_shape_normalized_waveforms", config)
    else:
        plt.close(fig)
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame()


def harmonic_coefficients(
    phase: np.ndarray,
    values: np.ndarray,
    *,
    max_harmonic: int = 4,
    linear_detrend: bool = False,
) -> pd.DataFrame:
    """Return Fourier amplitude and phase using ``q=A cos(2 pi k phi+theta)``."""

    phase = np.asarray(phase, dtype=float)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(phase) & np.isfinite(values)
    phase = phase[finite]
    values = values[finite]
    if phase.size < 3:
        return pd.DataFrame()
    if linear_detrend:
        centered = values - np.polyval(np.polyfit(phase, values, 1), phase)
    else:
        centered = values - np.mean(values)
    rows: list[dict[str, float | int]] = []
    amplitudes: list[float] = []
    coefficients: list[complex] = []
    for harmonic in range(1, max_harmonic + 1):
        coefficient = np.mean(centered * np.exp(-2j * np.pi * harmonic * phase))
        coefficients.append(coefficient)
        amplitudes.append(2.0 * abs(coefficient))
    norm = float(np.linalg.norm(amplitudes))
    for harmonic, coefficient, amplitude in zip(
        range(1, max_harmonic + 1), coefficients, amplitudes
    ):
        rows.append(
            {
                "harmonic": harmonic,
                "amplitude": amplitude,
                "amplitude_fraction": amplitude / norm if norm > 1.0e-12 else np.nan,
                "phase_angle_cycles": float(np.angle(coefficient) / (2.0 * np.pi)),
            }
        )
    return pd.DataFrame(rows)


def _harmonic_table(
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    *,
    max_harmonic: int,
    linear_detrend: bool = False,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for case_id in case_ids:
        for data_key, column, _ in SHAPE_METRICS:
            samples = _samples(cache, case_id, data_key, column)
            for cycle_index, cycle in samples.groupby("cycle_index", sort=True):
                harmonics = harmonic_coefficients(
                    cycle["phase"].to_numpy(dtype=float),
                    cycle[column].to_numpy(dtype=float),
                    max_harmonic=max_harmonic,
                    linear_detrend=linear_detrend,
                )
                if harmonics.empty:
                    continue
                harmonics.insert(0, "cycle_index", int(cycle_index))
                harmonics.insert(0, "linear_detrended", linear_detrend)
                harmonics.insert(0, "quantity", column)
                harmonics.insert(0, "case_id", case_id)
                rows.append(harmonics)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _circular_mean_cycles(values: pd.Series) -> float:
    angles = 2.0 * np.pi * values.dropna().to_numpy(dtype=float)
    if angles.size == 0:
        return np.nan
    return float(np.angle(np.mean(np.exp(1j * angles))) / (2.0 * np.pi))


def _plot_harmonics(
    config: dict[str, Any],
    harmonics: pd.DataFrame,
    case_ids: list[str],
    output_dir: Path,
    *,
    max_harmonic: int,
) -> None:
    if harmonics.empty:
        return
    summary = (
        harmonics.groupby(["case_id", "quantity", "harmonic"], as_index=False)
        .agg(amplitude_fraction=("amplitude_fraction", "mean"))
    )
    phases = (
        harmonics.groupby(["case_id", "quantity", "harmonic"])["phase_angle_cycles"]
        .apply(_circular_mean_cycles)
        .rename("phase_angle_cycles")
        .reset_index()
    )
    width, height = get_figure_size(config, "double_column")
    for value_col, ylabel, filename in [
        ("amplitude_fraction", r"$A_k/(\sum_{j=1}^{4}A_j^2)^{1/2}$", "phase_harmonic_amplitudes"),
        ("phase_angle_cycles", r"$\theta_k/(2\pi)$", "phase_harmonic_angles"),
    ]:
        table = summary if value_col == "amplitude_fraction" else phases
        fig, axes = plt.subplots(2, 2, figsize=(width, height))
        plotted = False
        for ax, (_, quantity, _) in zip(axes.flat, SHAPE_METRICS):
            for case_id in case_ids:
                rows = table[(table["case_id"] == case_id) & (table["quantity"] == quantity)]
                if rows.empty:
                    continue
                kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
                if value_col == "phase_angle_cycles":
                    kwargs["linestyle"] = "none"
                ax.plot(rows["harmonic"], rows[value_col], **kwargs)
                plotted = True
            format_axes(
                ax,
                config,
                xlabel=r"$k$",
                ylabel=ylabel,
                title=HARMONIC_TITLES.get(quantity, quantity),
                grid=False,
                minor_ticks=False,
            )
            ax.set_xticks(np.arange(1, max_harmonic + 1))
            if value_col == "phase_angle_cycles":
                ax.set_ylim(-0.52, 0.52)
                ax.set_yticks([-0.5, -0.25, 0.0, 0.25, 0.5])
                ax.axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
        if plotted:
            _figure_legend(fig, axes, config, len(case_ids))
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), pad=0.55)
            _save(fig, output_dir, filename, config)
        else:
            plt.close(fig)


def paired_cycle_bootstrap_difference(
    case_samples: pd.DataFrame,
    reference_samples: pd.DataFrame,
    column: str,
    *,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 1729,
) -> pd.DataFrame:
    """Bootstrap paired complete-cycle differences at every phase bin."""

    keys = ["cycle_index", "phase"]
    paired = case_samples[keys + [column]].merge(
        reference_samples[keys + [column]],
        on=keys,
        suffixes=("_case", "_reference"),
        how="inner",
    )
    if paired.empty:
        return pd.DataFrame()
    paired["difference"] = paired[f"{column}_case"] - paired[f"{column}_reference"]
    matrix = paired.pivot(index="cycle_index", columns="phase", values="difference").dropna()
    if matrix.empty:
        return pd.DataFrame()
    values = matrix.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    boot = values[indices].mean(axis=1)
    alpha = 0.5 * (1.0 - confidence)
    return pd.DataFrame(
        {
            "phase": matrix.columns.to_numpy(dtype=float),
            "difference_mean": values.mean(axis=0),
            "ci_lower": np.quantile(boot, alpha, axis=0),
            "ci_upper": np.quantile(boot, 1.0 - alpha, axis=0),
            "n_paired_cycles": len(values),
            "n_bootstrap": n_bootstrap,
            "confidence": confidence,
        }
    )


def _plot_bootstrap_differences(
    config: dict[str, Any],
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    reference_case_id: str,
    output_dir: Path,
) -> pd.DataFrame:
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    outputs: list[pd.DataFrame] = []
    plotted = False
    for ax, (data_key, column, _) in zip(axes.flat, SHAPE_METRICS):
        reference = _samples(cache, reference_case_id, data_key, column)
        for case_id in case_ids:
            if case_id == reference_case_id:
                continue
            result = paired_cycle_bootstrap_difference(
                _samples(cache, case_id, data_key, column),
                reference,
                column,
            )
            if result.empty:
                continue
            kwargs = get_case_plot_kwargs(config, case_id)
            phase, mean = _periodic_profile(result["phase"], result["difference_mean"])
            _, lower = _periodic_profile(result["phase"], result["ci_lower"])
            _, upper = _periodic_profile(result["phase"], result["ci_upper"])
            ax.plot(phase, mean, **kwargs)
            ax.fill_between(
                phase,
                lower,
                upper,
                color=kwargs["color"],
                alpha=0.14,
                linewidth=0.0,
            )
            result.insert(0, "reference_case_id", reference_case_id)
            result.insert(0, "case_id", case_id)
            result.insert(0, "quantity", column)
            outputs.append(result)
            plotted = True
        _format_phase_axis(
            ax,
            config,
            ylabel=DIFFERENCE_LABELS.get(column, rf"$\Delta {column}$"),
        )
    if plotted:
        _figure_legend(fig, axes, config, max(1, len(case_ids) - 1))
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), pad=0.55)
        _save(fig, output_dir, "phase_reference_difference_bootstrap", config)
    else:
        plt.close(fig)
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


def plot_integrated_phase_diagnostics(
    config: dict[str, Any],
    cache: dict[str, dict[str, Any]],
    output_dir: str | Path,
    *,
    case_ids: list[str],
    reference_case_id: str,
    period: float,
) -> None:
    """Generate integrated budgets, waveform, harmonic, and uncertainty plots."""

    output_dir = Path(output_dir)
    budget_dir = output_dir / "budgets"
    shape_dir = output_dir / "waveform_shape"
    uncertainty_dir = output_dir / "uncertainty"
    for path in [budget_dir, shape_dir, uncertainty_dir]:
        path.mkdir(parents=True, exist_ok=True)

    cumulative = _plot_cumulative_budgets(
        config, cache, case_ids, budget_dir, period=period
    )
    if not cumulative.empty:
        path = budget_dir / "phase_cumulative_impulse_work.csv"
        cumulative.to_csv(path, index=False)
        print(f"  saved: {path}")

    budgets = _build_cycle_budgets(cache, case_ids, period=period)
    if not budgets.empty:
        path = budget_dir / "cycle_budget_effectiveness.csv"
        budgets.to_csv(path, index=False)
        print(f"  saved: {path}")
    _plot_cycle_table(
        config,
        budgets,
        case_ids,
        budget_dir,
        [
            ("J_x", r"$J_x$"),
            ("J_maneuver", r"$J_{\mathrm{man}}$"),
            ("K_yaw", r"$K_{\mathrm{yaw}}$"),
            ("E_input", r"$E_{\mathrm{in}}$"),
        ],
        "cycle_impulse_work_evolution",
    )
    _plot_cycle_table(
        config,
        budgets,
        case_ids,
        budget_dir,
        [
            ("J_x_per_E_input", r"$J_x/E_{\mathrm{in}}$"),
            ("abs_J_maneuver_per_E_input", r"$|J_{\mathrm{man}}|/E_{\mathrm{in}}$"),
            ("abs_K_yaw_per_E_input", r"$|K_{\mathrm{yaw}}|/E_{\mathrm{in}}$"),
            ("effective_yaw_moment_arm", r"$K_{\mathrm{yaw}}/J_{\mathrm{man}}$"),
        ],
        "cycle_effectiveness_evolution",
    )
    _plot_work_decomposition(config, budgets, case_ids, budget_dir)
    _plot_cycle_table(
        config,
        budgets,
        case_ids,
        budget_dir,
        [
            ("W_input_positive", r"$W_{\mathrm{in}}^+$"),
            ("W_returned", r"$W_{\mathrm{ret}}$"),
            ("returned_work_fraction", r"$W_{\mathrm{ret}}/E_{\mathrm{in}}$"),
            ("E_input", r"$E_{\mathrm{in}}$"),
        ],
        "cycle_signed_work_comparison",
    )

    normalized = _plot_normalized_waveforms(config, cache, case_ids, shape_dir)
    if not normalized.empty:
        path = shape_dir / "phase_shape_normalized_waveforms.csv"
        normalized.to_csv(path, index=False)
        print(f"  saved: {path}")

    harmonics = _harmonic_table(cache, case_ids, max_harmonic=4)
    if not harmonics.empty:
        path = shape_dir / "phase_harmonic_coefficients.csv"
        harmonics.to_csv(path, index=False)
        print(f"  saved: {path}")
    _plot_harmonics(
        config, harmonics, case_ids, shape_dir, max_harmonic=4
    )

    differences = _plot_bootstrap_differences(
        config,
        cache,
        case_ids,
        reference_case_id,
        uncertainty_dir,
    )
    if not differences.empty:
        path = uncertainty_dir / "phase_reference_difference_bootstrap.csv"
        differences.to_csv(path, index=False)
        print(f"  saved: {path}")


def plot_frequency_supercycle_harmonics(
    config: dict[str, Any],
    supercycle_cache: dict[str, dict[str, Any]],
    case_id: str,
    output_dir: str | Path,
    *,
    base_order: int,
    modified_order: int,
    max_harmonic: int = 12,
) -> None:
    """Plot the spectrum of a rational-frequency case over its joint repeat."""

    table = _harmonic_table(
        supercycle_cache,
        [case_id],
        max_harmonic=max_harmonic,
        linear_detrend=True,
    )
    if table.empty:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "frequency_supercycle_harmonics.csv"
    table.to_csv(path, index=False)
    print(f"  saved: {path}")

    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    for ax, (_, quantity, _) in zip(axes.flat, SHAPE_METRICS):
        rows = table[table["quantity"] == quantity]
        summary = rows.groupby("harmonic", as_index=False)["amplitude_fraction"].mean()
        ax.plot(
            summary["harmonic"],
            summary["amplitude_fraction"],
            **get_case_plot_kwargs(config, case_id, include_marker=True),
        )
        ax.axvline(base_order, color=get_color(config, "dark_gray"), linewidth=0.5, linestyle="--")
        ax.axvline(modified_order, color=get_color(config, "medium_gray"), linewidth=0.5, linestyle=":")
        ax.text(
            base_order,
            1.01,
            r"$f_b$",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="bottom",
        )
        ax.text(
            modified_order,
            1.01,
            r"$f_L$",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="bottom",
        )
        format_axes(
            ax,
            config,
            xlabel=r"$k_s$",
            ylabel=r"$A_{k_s}/(\sum_j A_j^2)^{1/2}$",
            title=HARMONIC_TITLES.get(quantity, quantity),
            grid=False,
            minor_ticks=False,
        )
        ax.set_xticks(np.arange(1, max_harmonic + 1))
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "frequency_supercycle_harmonics", config)


__all__ = [
    "cumulative_midpoint_integral",
    "cycle_integrals",
    "harmonic_coefficients",
    "normalize_cycle_waveforms",
    "paired_cycle_bootstrap_difference",
    "plot_frequency_supercycle_harmonics",
    "plot_integrated_phase_diagnostics",
]

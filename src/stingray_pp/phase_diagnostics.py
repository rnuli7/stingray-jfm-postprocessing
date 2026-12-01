"""Cycle-resolved phase diagnostics for comparative swimming studies.

The routines in this module condition every completed cycle onto a uniform
phase grid before averaging.  Each cycle therefore receives equal weight even
when the flow solver uses adaptive time steps.  Retaining the individual
cycles also makes startup evolution and frequency-asymmetry phase slip visible
instead of hiding them inside a single phase mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from stingray_pp.config import get_case, get_reference_case_id
from stingray_pp.phase_utils import (
    get_default_phase_bins,
    get_study_maneuver_signs,
    get_time_period,
)
from stingray_pp.plotting import (
    apply_plot_style,
    format_axes,
    get_case_color,
    get_case_label,
    get_case_plot_kwargs,
    get_color,
    get_figure_size,
    get_style_section,
    save_figure,
)
from stingray_pp.phase_integrated_diagnostics import (
    cycle_integrals,
    plot_frequency_supercycle_harmonics,
    plot_integrated_phase_diagnostics,
)


PHASE_COMPLETION_TOLERANCE = 0.02


@dataclass(frozen=True)
class PhaseMetric:
    """One processed quantity used in the phase-analysis figures."""

    data_key: str
    column: str
    symbol: str
    ylabel: str
    cycle_centered: bool = False


@dataclass(frozen=True)
class ConditionedPhaseData:
    """Uniform per-cycle samples and their equal-cycle phase statistics."""

    samples: pd.DataFrame
    summary: pd.DataFrame
    cycle_indices: tuple[int, ...]


FORCE_MOMENT_METRICS = [
    PhaseMetric("force_total", "Fx", r"$F_x$", r"$F_x$"),
    PhaseMetric("force_total", "thrust_total", r"$T$", r"$T$"),
    PhaseMetric(
        "force_total",
        "lateral_maneuver_total",
        r"$F_{\mathrm{man}}$",
        r"$F_{\mathrm{man}}$",
    ),
    PhaseMetric(
        "moment",
        "yaw_moment_maneuver",
        r"$M_{\mathrm{yaw}}$",
        r"$M_{\mathrm{yaw}}$",
    ),
]

POWER_METRICS = [
    PhaseMetric("power_total", "P", r"$P$", r"$P$"),
    PhaseMetric("power_total", "P_input", r"$P_{\mathrm{in}}$", r"$P_{\mathrm{in}}$"),
    PhaseMetric("power_total", "Px", r"$P_x$", r"$P_x$"),
    PhaseMetric("power_total", "Pz", r"$P_z$", r"$P_z$"),
]

LINEAR_VELOCITY_METRICS = [
    PhaseMetric(
        "kinematics",
        "U_forward",
        r"$U'$",
        r"$U'~(L~\mathrm{s}^{-1})$",
        True,
    ),
    PhaseMetric(
        "kinematics",
        "U_lateral_maneuver",
        r"$W'$",
        r"$W'~(L~\mathrm{s}^{-1})$",
        True,
    ),
    PhaseMetric(
        "kinematics",
        "U_vertical",
        r"$V'$",
        r"$V'~(L~\mathrm{s}^{-1})$",
        True,
    ),
]

ACCELERATION_METRICS = [
    PhaseMetric(
        "kinematics",
        "A_forward",
        r"$a_x$",
        r"$a_x~(L~\mathrm{s}^{-2})$",
    ),
    PhaseMetric(
        "kinematics",
        "A_lateral_maneuver",
        r"$a_z$",
        r"$a_z~(L~\mathrm{s}^{-2})$",
    ),
    PhaseMetric(
        "kinematics",
        "A_vertical",
        r"$a_y$",
        r"$a_y~(L~\mathrm{s}^{-2})$",
    ),
]

ANGULAR_VELOCITY_METRICS = [
    PhaseMetric(
        "kinematics",
        "roll_rate",
        r"$\omega_x'$",
        r"$\omega_x'~(\mathrm{s}^{-1})$",
        True,
    ),
    PhaseMetric(
        "kinematics",
        "yaw_rate_maneuver",
        r"$\omega_y'$",
        r"$\omega_y'~(\mathrm{s}^{-1})$",
        True,
    ),
    PhaseMetric(
        "kinematics",
        "pitch_rate",
        r"$\omega_z'$",
        r"$\omega_z'~(\mathrm{s}^{-1})$",
        True,
    ),
]

YAW_GENERATION_METRICS = [
    PhaseMetric(
        "moment",
        "yaw_moment_signed",
        r"$(a)\;M_y^s$",
        r"$M_y^s$",
    ),
    PhaseMetric(
        "kinematics",
        "yaw_angular_accel_maneuver",
        r"$(b)\;\alpha_y^+$",
        r"$\alpha_y^+~(\mathrm{s}^{-2})$",
    ),
    PhaseMetric(
        "kinematics",
        "yaw_rate_maneuver",
        r"$(c)\;\omega_y'$",
        r"$\omega_y'~(\mathrm{s}^{-1})$",
        True,
    ),
]

PROFILE_GROUPS = [
    ("phase_force_moment", FORCE_MOMENT_METRICS),
    ("phase_power", POWER_METRICS),
    ("phase_linear_velocity", LINEAR_VELOCITY_METRICS),
    ("phase_acceleration", ACCELERATION_METRICS),
    ("phase_angular_velocity", ANGULAR_VELOCITY_METRICS),
]

ALL_BASE_METRICS = list(
    dict.fromkeys(
        metric
        for _, metrics in PROFILE_GROUPS
        for metric in metrics
    )
)

PHASE_FILTER_COLUMNS: dict[str, list[str]] = {
    "force_total": [
        "Fx",
        "thrust_total",
        "lateral_maneuver_total",
        "net_lateral_force_signed",
    ],
    "force_right_pec": ["Fx", "Fz"],
    "force_left_pec": ["Fx", "Fz"],
    "power_total": [
        "P",
        "P_input",
        "P_positive",
        "P_negative_magnitude",
        "Px",
        "Pz",
    ],
    "power_right_pec": ["P_input", "P_positive", "P_negative_magnitude"],
    "power_left_pec": ["P_input", "P_positive", "P_negative_magnitude"],
    "moment": ["yaw_moment_maneuver", "yaw_moment_signed"],
    "kinematics": [
        "U_forward",
        "U_lateral_maneuver",
        "U_vertical",
        "A_forward",
        "A_lateral_maneuver",
        "A_vertical",
        "roll_rate",
        "yaw_rate_maneuver",
        "pitch_rate",
        "AAy",
        "yaw_angular_accel_maneuver",
    ],
}


def phase_cycle_samples(
    df: pd.DataFrame,
    value_cols: list[str],
    *,
    period: float,
    n_phase: int = 32,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    time_col: str = "time",
    completion_tolerance: float = PHASE_COMPLETION_TOLERANCE,
) -> pd.DataFrame:
    """Interpolate every completed cycle onto common phase-bin centers."""

    output_cols = ["cycle_index", "cycle_center", "phase", *value_cols]
    if df is None or df.empty:
        return pd.DataFrame(columns=output_cols)
    if period <= 0.0:
        raise ValueError("period must be positive.")
    if n_phase <= 1:
        raise ValueError("n_phase must be greater than one.")
    if completion_tolerance < 0.0:
        raise ValueError("completion_tolerance cannot be negative.")

    required = [time_col, *value_cols]
    if any(col not in df.columns for col in required):
        return pd.DataFrame(columns=output_cols)

    work = df[required].apply(pd.to_numeric, errors="coerce")
    work = work.dropna(subset=[time_col]).sort_values(time_col)
    work = work.groupby(time_col, as_index=False).mean(numeric_only=True)
    if len(work) < 2:
        return pd.DataFrame(columns=output_cols)

    time = work[time_col].to_numpy(dtype=float)
    continuous_cycle = time / period
    minimum_cycle = float(np.nanmin(continuous_cycle))
    maximum_cycle = float(np.nanmax(continuous_cycle))

    first_cycle = max(
        0,
        int(np.ceil(minimum_cycle - completion_tolerance)),
    )
    final_boundary = int(np.floor(maximum_cycle + completion_tolerance))

    if start_cycle is not None:
        first_cycle = max(first_cycle, int(np.ceil(start_cycle)))
    if end_cycle is not None:
        final_boundary = min(final_boundary, int(np.floor(end_cycle)))

    phase = (np.arange(n_phase, dtype=float) + 0.5) / n_phase
    rows: list[pd.DataFrame] = []

    for cycle_index in range(first_cycle, final_boundary):
        if minimum_cycle > cycle_index + completion_tolerance:
            continue
        if maximum_cycle < cycle_index + 1.0 - completion_tolerance:
            continue

        sample_cycle = cycle_index + phase
        sample = pd.DataFrame(
            {
                "cycle_index": cycle_index,
                "cycle_center": cycle_index + 0.5,
                "phase": phase,
            }
        )

        usable_cycle = False
        for value_col in value_cols:
            values = work[value_col].to_numpy(dtype=float)
            finite = np.isfinite(continuous_cycle) & np.isfinite(values)
            x = continuous_cycle[finite]
            y = values[finite]
            if x.size < 2:
                sample[value_col] = np.nan
                continue
            sample[value_col] = np.interp(sample_cycle, x, y)
            usable_cycle = True

        if usable_cycle:
            rows.append(sample)

    if not rows:
        return pd.DataFrame(columns=output_cols)

    return pd.concat(rows, ignore_index=True)[output_cols]


def summarize_phase_samples(
    samples: pd.DataFrame,
    value_cols: list[str],
) -> pd.DataFrame:
    """Return equal-cycle means and standard deviations at each phase."""

    if samples is None or samples.empty:
        return pd.DataFrame(columns=["phase"])

    available = [col for col in value_cols if col in samples.columns]
    if not available:
        return pd.DataFrame(columns=["phase"])

    grouped = samples.groupby("phase", as_index=False)
    mean = grouped[available].mean()
    std = grouped[available].std(ddof=1).fillna(0.0)
    std = std.rename(columns={col: f"{col}_std" for col in available})
    count = grouped[available].count()
    count = count.rename(columns={col: f"{col}_n" for col in available})
    return mean.merge(std, on="phase").merge(count, on="phase")


def circular_phase_lag(
    driver: np.ndarray,
    response: np.ndarray,
) -> tuple[float, float]:
    """Return response lag and maximum circular correlation.

    A positive lag means the response occurs later in phase than the driver.
    The lag is returned in the interval ``[-0.5, 0.5)``.
    """

    x = np.asarray(driver, dtype=float)
    y = np.asarray(response, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3:
        return np.nan, np.nan

    x = x[finite] - np.mean(x[finite])
    y = y[finite] - np.mean(y[finite])
    x_norm = float(np.linalg.norm(x))
    y_norm = float(np.linalg.norm(y))
    if x_norm == 0.0 or y_norm == 0.0:
        return np.nan, np.nan

    correlations: list[float] = []
    shifts = np.arange(len(x))
    for shift in shifts:
        aligned_response = np.roll(y, -int(shift))
        correlations.append(float(np.dot(x, aligned_response) / (x_norm * y_norm)))

    shift = int(shifts[int(np.nanargmax(correlations))])
    if shift >= len(x) / 2:
        shift -= len(x)
    return shift / len(x), float(np.nanmax(correlations))


def relative_phase_at_cycle_center(
    cycle_index: np.ndarray | pd.Series | list[int],
    frequency_ratio: float,
) -> np.ndarray:
    """Return modified-minus-base phase at each base-cycle center."""

    cycle = np.asarray(cycle_index, dtype=float) + 0.5
    return np.mod((frequency_ratio - 1.0) * cycle, 1.0)


def _periodic_profile(
    phase: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a phase-center profile onto a closed interval [0, 1]."""

    phase = np.asarray(phase, dtype=float)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(phase) & np.isfinite(values)
    phase = phase[finite]
    values = values[finite]
    if phase.size == 0:
        return np.array([]), np.array([])
    if phase.size == 1:
        return np.array([0.0, 1.0]), np.repeat(values, 2)

    order = np.argsort(phase)
    phase = phase[order]
    values = values[order]
    extended_phase = np.concatenate(([phase[-1] - 1.0], phase, [phase[0] + 1.0]))
    extended_values = np.concatenate(([values[-1]], values, [values[0]]))
    plot_phase = np.concatenate(([0.0], phase, [1.0]))
    plot_values = np.interp(plot_phase, extended_phase, extended_values)
    return plot_phase, plot_values


def _with_maneuver_yaw_acceleration(
    bundles: dict[str, dict[str, pd.DataFrame]],
    *,
    yaw_direction_sign: int,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Backfill maneuver-aligned yaw acceleration in older processed data."""

    if yaw_direction_sign not in (-1, 1):
        raise ValueError("yaw_direction_sign must be either +1 or -1.")

    prepared: dict[str, dict[str, pd.DataFrame]] = {}
    for case_id, bundle in bundles.items():
        case_bundle = dict(bundle)
        kinematics = case_bundle.get("kinematics", pd.DataFrame())
        if (
            kinematics is not None
            and not kinematics.empty
            and "yaw_angular_accel_maneuver" not in kinematics.columns
            and "AAy" in kinematics.columns
        ):
            kinematics = kinematics.copy()
            kinematics["yaw_angular_accel_maneuver"] = (
                yaw_direction_sign
                * pd.to_numeric(kinematics["AAy"], errors="coerce")
            )
            case_bundle["kinematics"] = kinematics
        prepared[case_id] = case_bundle
    return prepared


def _condition_bundle_data(
    bundles: dict[str, dict[str, pd.DataFrame]],
    case_ids: list[str],
    *,
    period: float,
    n_phase: int,
    start_cycle: float | None,
    end_cycle: float | None,
) -> dict[str, dict[str, ConditionedPhaseData]]:
    """Condition all required data keys using common cycles per data key."""

    cache: dict[str, dict[str, ConditionedPhaseData]] = {
        case_id: {} for case_id in case_ids
    }

    for data_key, value_cols in PHASE_FILTER_COLUMNS.items():
        raw_samples: dict[str, pd.DataFrame] = {}
        for case_id in case_ids:
            df = bundles.get(case_id, {}).get(data_key, pd.DataFrame())
            available = [col for col in value_cols if col in df.columns]
            if not available:
                continue
            samples = phase_cycle_samples(
                df,
                available,
                period=period,
                n_phase=n_phase,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
            if not samples.empty:
                raw_samples[case_id] = samples

        if not raw_samples:
            continue

        cycle_sets = [set(df["cycle_index"].astype(int)) for df in raw_samples.values()]
        common_cycles = set.intersection(*cycle_sets)
        if not common_cycles:
            continue

        ordered_cycles = tuple(sorted(common_cycles))
        for case_id, samples in raw_samples.items():
            samples = samples[
                samples["cycle_index"].astype(int).isin(common_cycles)
            ].copy()
            available = [col for col in value_cols if col in samples.columns]
            cache[case_id][data_key] = ConditionedPhaseData(
                samples=samples,
                summary=summarize_phase_samples(samples, available),
                cycle_indices=ordered_cycles,
            )

    return cache


def _get_conditioned(
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_id: str,
    metric: PhaseMetric,
) -> ConditionedPhaseData | None:
    result = cache.get(case_id, {}).get(metric.data_key)
    if result is None or metric.column not in result.summary.columns:
        return None
    return result


def _metric_summary(
    result: ConditionedPhaseData,
    metric: PhaseMetric,
) -> pd.DataFrame:
    """Return a raw or cycle-mean-centered phase summary for one metric."""

    if not metric.cycle_centered:
        return result.summary

    samples = result.samples[["cycle_index", "phase", metric.column]].copy()
    samples[metric.column] = samples[metric.column] - samples.groupby(
        "cycle_index"
    )[metric.column].transform("mean")
    return summarize_phase_samples(samples, [metric.column])


def _active_metrics(
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    metrics: list[PhaseMetric],
) -> list[PhaseMetric]:
    """Discard identically zero quantities that would create blank panels."""

    active: list[PhaseMetric] = []
    for metric in metrics:
        maximum = 0.0
        for case_id in case_ids:
            result = _get_conditioned(cache, case_id, metric)
            if result is None:
                continue
            summary = _metric_summary(result, metric)
            values = summary[metric.column].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size:
                maximum = max(maximum, float(np.max(np.abs(finite))))
        if maximum > 1.0e-12:
            active.append(metric)
    return active


def _set_phase_axis(
    ax: plt.Axes,
    config: dict[str, Any],
    *,
    xlabel: bool,
    ylabel: str,
    title: str,
    phase_symbol: str = r"$\phi_b$",
) -> None:
    format_axes(
        ax,
        config,
        xlabel=phase_symbol if xlabel else None,
        ylabel=ylabel,
        title=title,
        xlim=(0.0, 1.0),
        grid=False,
        minor_ticks=False,
    )
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([r"$0$", r"$1/4$", r"$1/2$", r"$3/4$", r"$1$"])


def _add_zero_line(ax: plt.Axes, config: dict[str, Any]) -> None:
    ymin, ymax = ax.get_ylim()
    if ymin < 0.0 < ymax:
        ax.axhline(
            0.0,
            color=get_color(config, "medium_gray", "#808080"),
            linewidth=0.4,
            zorder=0,
        )


def yaw_authority_components(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return favorable and opposing magnitudes of signed yaw moment."""

    signed = np.asarray(values, dtype=float)
    return np.maximum(signed, 0.0), np.maximum(-signed, 0.0)


def _yaw_authority_tables(
    cache: dict[str, dict[str, ConditionedPhaseData]],
    evolution_cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    *,
    period: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build phase-resolved and cycle-integrated yaw-authority tables."""

    phase_rows: list[pd.DataFrame] = []
    cycle_rows: list[pd.DataFrame] = []
    for case_id in case_ids:
        result = cache.get(case_id, {}).get("moment")
        if result is not None and "yaw_moment_signed" in result.samples.columns:
            samples = result.samples[
                ["cycle_index", "phase", "yaw_moment_signed"]
            ].copy()
            favorable, opposing = yaw_authority_components(
                samples["yaw_moment_signed"].to_numpy(dtype=float)
            )
            samples["yaw_moment_favorable"] = favorable
            samples["yaw_moment_opposing"] = opposing
            summary = samples.groupby("phase", as_index=False).agg(
                yaw_moment_signed=("yaw_moment_signed", "mean"),
                yaw_moment_signed_std=("yaw_moment_signed", "std"),
                yaw_moment_favorable=("yaw_moment_favorable", "mean"),
                yaw_moment_opposing=("yaw_moment_opposing", "mean"),
                n_cycles=("cycle_index", "nunique"),
            )
            summary.insert(0, "case_id", case_id)
            phase_rows.append(summary)

        evolution = evolution_cache.get(case_id, {}).get("moment")
        if evolution is None or "yaw_moment_signed" not in evolution.samples.columns:
            continue
        samples = evolution.samples[
            ["cycle_index", "cycle_center", "phase", "yaw_moment_signed"]
        ].copy()
        favorable, opposing = yaw_authority_components(
            samples["yaw_moment_signed"].to_numpy(dtype=float)
        )
        samples["yaw_moment_favorable"] = favorable
        samples["yaw_moment_opposing"] = opposing
        favorable_integral = cycle_integrals(
            samples,
            "yaw_moment_favorable",
            period=period,
        ).rename(columns={"yaw_moment_favorable": "yaw_impulse_favorable"})
        opposing_integral = cycle_integrals(
            samples,
            "yaw_moment_opposing",
            period=period,
        ).rename(columns={"yaw_moment_opposing": "yaw_impulse_opposing"})
        cycles = favorable_integral.merge(
            opposing_integral,
            on=["cycle_index", "cycle_center"],
            how="inner",
        )
        if cycles.empty:
            continue
        denominator = (
            cycles["yaw_impulse_favorable"] + cycles["yaw_impulse_opposing"]
        )
        cycles["yaw_directionality"] = np.divide(
            cycles["yaw_impulse_favorable"] - cycles["yaw_impulse_opposing"],
            denominator,
            out=np.full(len(cycles), np.nan),
            where=denominator.to_numpy(dtype=float) > 1.0e-14,
        )
        cycles.insert(0, "case_id", case_id)
        cycle_rows.append(cycles)

    return (
        pd.concat(phase_rows, ignore_index=True) if phase_rows else pd.DataFrame(),
        pd.concat(cycle_rows, ignore_index=True) if cycle_rows else pd.DataFrame(),
    )


def _plot_yaw_authority_decomposition(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    evolution_cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    output_dir: Path,
    *,
    period: float,
) -> None:
    """Plot phase lobes and cycle-integrated favorable/opposing yaw authority."""

    phase_table, cycle_table = _yaw_authority_tables(
        cache,
        evolution_cache,
        case_ids,
        period=period,
    )
    if phase_table.empty or cycle_table.empty:
        print("  skipped yaw-authority decomposition: signed yaw moment unavailable")
        return

    output_dir = output_dir / "yaw_authority"
    output_dir.mkdir(parents=True, exist_ok=True)
    for table, filename in [
        (phase_table, "yaw_authority_phase_decomposition.csv"),
        (cycle_table, "yaw_authority_cycle_decomposition.csv"),
    ]:
        path = output_dir / filename
        table.to_csv(path, index=False)
        print(f"  saved: {path}")

    width, height = get_figure_size(config, "double_column")
    ncols = 2
    nrows = int(np.ceil(len(case_ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    gray = get_color(config, "light_gray", "#BDBDBD")
    line_width = get_style_section(config, "lines").get("default_linewidth", 0.6)
    for index, case_id in enumerate(case_ids):
        ax = axes.flat[index]
        rows = phase_table[phase_table["case_id"] == case_id]
        if rows.empty:
            ax.set_visible(False)
            continue
        phase, signed = _periodic_profile(rows["phase"], rows["yaw_moment_signed"])
        _, favorable = _periodic_profile(rows["phase"], rows["yaw_moment_favorable"])
        _, opposing = _periodic_profile(rows["phase"], rows["yaw_moment_opposing"])
        color = get_case_color(config, case_id)
        ax.fill_between(
            phase,
            0.0,
            favorable,
            color=color,
            alpha=0.28,
            linewidth=0.0,
            label=r"$M_y^+$",
        )
        ax.fill_between(
            phase,
            0.0,
            -opposing,
            color=gray,
            alpha=0.55,
            linewidth=0.0,
            label=r"$-M_y^-$",
        )
        ax.plot(phase, signed, color=color, linewidth=line_width, label=r"$M_y^s$")
        _set_phase_axis(
            ax,
            config,
            xlabel=index >= (nrows - 1) * ncols,
            ylabel=r"$M_y^s$" if index % ncols == 0 else None,
            title=rf"$\mathrm{{{get_case_label(config, case_id)}}}$",
        )
        _add_zero_line(ax, config)
    for ax in axes.flat[len(case_ids):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), pad=0.55)
    _save(fig, output_dir, "yaw_authority_phase_decomposition", config)

    width, _ = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.45), squeeze=False)
    specs = [
        ("yaw_impulse_favorable", r"$K_y^+$", None),
        ("yaw_impulse_opposing", r"$K_y^-$", None),
        ("yaw_directionality", r"$\eta_{\mathrm{yaw,dir}}$", (-1.05, 1.05)),
    ]
    for ax, (column, ylabel, ylim) in zip(axes.flat, specs):
        for case_id in case_ids:
            rows = cycle_table[cycle_table["case_id"] == case_id].sort_values(
                "cycle_center"
            )
            if rows.empty:
                continue
            kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
            ax.plot(
                rows["cycle_center"],
                rows[column],
                color=kwargs["color"],
                linestyle=kwargs["linestyle"],
                linewidth=kwargs["linewidth"],
                marker=kwargs["marker"],
                markersize=kwargs["markersize"],
                markeredgewidth=kwargs["markeredgewidth"],
                label=kwargs["label"],
            )
        format_axes(
            ax,
            config,
            xlabel=r"$n+1/2$",
            ylabel=ylabel,
            ylim=ylim,
            grid=False,
            minor_ticks=False,
        )
        if column == "yaw_directionality":
            ax.axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
    _add_figure_legend(fig, axes, config, ncol=len(case_ids))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90), pad=0.55)
    _save(fig, output_dir, "yaw_authority_cycle_decomposition", config)


def _add_figure_legend(
    fig: plt.Figure,
    axes: np.ndarray,
    config: dict[str, Any],
    *,
    ncol: int,
) -> None:
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if not handles:
        return
    legend_cfg = get_style_section(config, "legend")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=max(1, ncol),
        frameon=legend_cfg.get("frameon", False),
        handlelength=legend_cfg.get("handlelength", 2.0),
        columnspacing=legend_cfg.get("columnspacing", 0.8),
        bbox_to_anchor=(0.5, 1.0),
    )


def _save(
    fig: plt.Figure,
    output_dir: Path,
    filename: str,
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in save_figure(fig, output_dir / filename, config, close=True):
        print(f"  saved: {path}")


def _plot_profile_group(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    metrics: list[PhaseMetric],
    output_dir: Path,
    filename: str,
) -> None:
    metrics = _active_metrics(cache, case_ids, metrics)
    n_metrics = len(metrics)
    if n_metrics == 0:
        print(f"  skipped {filename}: all quantities are identically zero")
        return
    if n_metrics == 4:
        nrows, ncols = 2, 2
        width, height = get_figure_size(config, "double_column")
    elif n_metrics == 2:
        nrows, ncols = 1, 2
        width, _ = get_figure_size(config, "one_and_half_column")
        height = 2.25
    elif n_metrics == 1:
        nrows, ncols = 1, 1
        width, height = get_figure_size(config, "single_column")
    else:
        nrows, ncols = 1, n_metrics
        width, _ = get_figure_size(config, "double_column")
        height = 2.25

    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    plotted = False

    for index, (ax, metric) in enumerate(zip(axes.flat, metrics)):
        for case_id in case_ids:
            result = _get_conditioned(cache, case_id, metric)
            if result is None:
                continue
            summary = _metric_summary(result, metric)
            phase = summary["phase"].to_numpy(dtype=float)
            mean = summary[metric.column].to_numpy(dtype=float)
            std_col = f"{metric.column}_std"
            std = summary.get(std_col, pd.Series(0.0, index=summary.index))
            std = std.to_numpy(dtype=float)
            x, y = _periodic_profile(phase, mean)
            _, spread = _periodic_profile(phase, std)
            kwargs = get_case_plot_kwargs(config, case_id)
            ax.plot(x, y, **kwargs)
            ax.fill_between(
                x,
                y - spread,
                y + spread,
                color=kwargs["color"],
                alpha=0.10,
                linewidth=0.0,
            )
            plotted = True

        is_bottom = index >= n_metrics - ncols
        _set_phase_axis(
            ax,
            config,
            xlabel=is_bottom,
            ylabel=metric.ylabel,
            title=metric.symbol,
        )
        _add_zero_line(ax, config)

    if not plotted:
        plt.close(fig)
        print(f"  skipped {filename}: no phase-conditioned data")
        return

    _add_figure_legend(fig, axes, config, ncol=len(case_ids))
    legend_bottom = 0.84 if nrows == 1 else 0.92
    fig.tight_layout(rect=(0.0, 0.0, 1.0, legend_bottom), pad=0.55)
    _save(fig, output_dir, filename, config)


def _plot_reference_differences(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    reference_case_id: str,
    output_dir: Path,
) -> None:
    metrics = [
        PhaseMetric("force_total", "Fx", r"$F_x-F_{x,0}$", r"$F_x-F_{x,0}$"),
        PhaseMetric(
            "force_total",
            "lateral_maneuver_total",
            r"$F_{\mathrm{man}}-F_{\mathrm{man},0}$",
            r"$F_{\mathrm{man}}-F_{\mathrm{man},0}$",
        ),
        PhaseMetric(
            "power_total",
            "P_input",
            r"$P_{\mathrm{in}}-P_{\mathrm{in},0}$",
            r"$P_{\mathrm{in}}-P_{\mathrm{in},0}$",
        ),
        PhaseMetric(
            "kinematics",
            "yaw_rate_maneuver",
            r"$\omega_y'-\omega_{y,0}'$",
            r"$(\omega_y'-\omega_{y,0}')~(\mathrm{s}^{-1})$",
            True,
        ),
    ]
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    plotted = False

    for index, (ax, metric) in enumerate(zip(axes.flat, metrics)):
        reference = _get_conditioned(cache, reference_case_id, metric)
        if reference is not None:
            reference_summary = _metric_summary(reference, metric)
            reference_values = reference_summary[metric.column].to_numpy(dtype=float)
            phase = reference_summary["phase"].to_numpy(dtype=float)
            for case_id in case_ids:
                if case_id == reference_case_id:
                    continue
                result = _get_conditioned(cache, case_id, metric)
                if result is None:
                    continue
                summary = _metric_summary(result, metric)
                if len(summary) != len(reference_summary):
                    continue
                difference = summary[metric.column].to_numpy(dtype=float) - reference_values
                x, y = _periodic_profile(phase, difference)
                ax.plot(x, y, **get_case_plot_kwargs(config, case_id))
                plotted = True

        _set_phase_axis(
            ax,
            config,
            xlabel=index >= 2,
            ylabel=metric.ylabel,
            title=metric.symbol,
        )
        _add_zero_line(ax, config)

    if not plotted:
        plt.close(fig)
        return
    _add_figure_legend(fig, axes, config, ncol=max(1, len(case_ids) - 1))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), pad=0.55)
    _save(fig, output_dir, "phase_case_minus_inline", config)


def _profile_statistics(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    reference_case_id: str,
    period_label: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for metric in ALL_BASE_METRICS:
        reference = _get_conditioned(cache, reference_case_id, metric)
        reference_values = None
        if reference is not None:
            reference_summary = _metric_summary(reference, metric)
            reference_values = reference_summary[metric.column].to_numpy(dtype=float)

        for case_id in case_ids:
            result = _get_conditioned(cache, case_id, metric)
            if result is None:
                continue
            summary = _metric_summary(result, metric)
            phase = summary["phase"].to_numpy(dtype=float)
            values = summary[metric.column].to_numpy(dtype=float)
            finite = np.isfinite(values)
            if not np.any(finite):
                continue
            use_phase = phase[finite]
            use_values = values[finite]
            peak_to_peak = float(np.ptp(use_values))
            row: dict[str, Any] = {
                "period_definition": period_label,
                "case_id": case_id,
                "case_label": get_case_label(config, case_id),
                "data_key": metric.data_key,
                "metric": metric.column,
                "symbol": metric.symbol,
                "n_cycles": len(result.cycle_indices),
                "first_cycle": min(result.cycle_indices),
                "last_cycle": max(result.cycle_indices),
                "phase_mean": float(np.mean(use_values)),
                "phase_rms_fluctuation": float(
                    np.sqrt(np.mean((use_values - np.mean(use_values)) ** 2))
                ),
                "minimum": float(np.min(use_values)),
                "maximum": float(np.max(use_values)),
                "peak_to_peak": peak_to_peak,
                "phase_of_minimum": float(use_phase[int(np.argmin(use_values))]),
                "phase_of_maximum": float(use_phase[int(np.argmax(use_values))]),
            }

            if reference_values is not None and len(reference_values) == len(values):
                lag, shifted_correlation = circular_phase_lag(reference_values, values)
                ref_centered = reference_values - np.nanmean(reference_values)
                values_centered = values - np.nanmean(values)
                denominator = float(
                    np.linalg.norm(ref_centered) * np.linalg.norm(values_centered)
                )
                zero_lag_corr = (
                    float(np.dot(ref_centered, values_centered) / denominator)
                    if denominator > 0.0
                    else np.nan
                )
                ref_range = float(np.ptp(reference_values))
                row.update(
                    {
                        "waveform_correlation_inline": zero_lag_corr,
                        "best_circular_lag_from_inline": lag,
                        "best_shifted_correlation_inline": shifted_correlation,
                        "peak_to_peak_ratio_inline": (
                            peak_to_peak / ref_range if ref_range > 0.0 else np.nan
                        ),
                        "rms_difference_inline": float(
                            np.sqrt(np.nanmean((values - reference_values) ** 2))
                        ),
                    }
                )
            rows.append(row)

    return pd.DataFrame(rows)


def _plot_peak_phase_summary(
    config: dict[str, Any],
    statistics: pd.DataFrame,
    case_ids: list[str],
    output_dir: Path,
) -> None:
    selected = [
        ("Fx", r"$F_x$"),
        ("thrust_total", r"$T$"),
        ("lateral_maneuver_total", r"$F_{\mathrm{man}}$"),
        ("yaw_moment_maneuver", r"$M_{\mathrm{yaw}}$"),
        ("P_input", r"$P_{\mathrm{in}}$"),
        ("A_lateral_maneuver", r"$a_z$"),
        ("U_lateral_maneuver", r"$W'$"),
        ("yaw_rate_maneuver", r"$\omega_y'$"),
    ]
    if statistics.empty:
        return

    width, _ = get_figure_size(config, "single_column")
    fig, ax = plt.subplots(figsize=(width, 3.9))
    y_base = np.arange(len(selected), dtype=float)
    offsets = np.linspace(-0.18, 0.18, max(1, len(case_ids)))
    plotted = False

    for case_offset, case_id in zip(offsets, case_ids):
        x_values: list[float] = []
        y_values: list[float] = []
        for metric_index, (column, _) in enumerate(selected):
            row = statistics[
                (statistics["case_id"] == case_id)
                & (statistics["metric"] == column)
            ]
            if row.empty:
                continue
            metric_rows = statistics[statistics["metric"] == column]
            maximum_range = float(metric_rows["peak_to_peak"].max())
            case_range = float(row.iloc[0]["peak_to_peak"])
            if case_range <= max(1.0e-12, 1.0e-3 * maximum_range):
                continue
            x_values.append(float(row.iloc[0]["phase_of_maximum"]))
            y_values.append(float(metric_index + case_offset))
        if x_values:
            kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
            ax.plot(
                x_values,
                y_values,
                linestyle="none",
                color=kwargs["color"],
                marker=kwargs["marker"],
                markersize=kwargs["markersize"],
                markeredgewidth=kwargs["markeredgewidth"],
                label=kwargs["label"],
            )
            plotted = True

    if not plotted:
        plt.close(fig)
        return
    format_axes(
        ax,
        config,
        xlabel=r"$\phi_b(F_{\max})$",
        ylabel=None,
        xlim=(0.0, 1.0),
        grid=False,
        minor_ticks=False,
    )
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([r"$0$", r"$1/4$", r"$1/2$", r"$3/4$", r"$1$"])
    ax.set_yticks(y_base)
    ax.set_yticklabels([label for _, label in selected])
    ax.set_ylim(len(selected) - 0.5, -0.5)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14), frameon=False)
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "phase_peak_timing", config)


def _phase_map_norm(values: np.ndarray, signed: bool) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    lower, upper = np.nanpercentile(finite, [1.0, 99.0])
    if signed and lower < 0.0 < upper:
        limit = max(abs(float(lower)), abs(float(upper)))
        return -limit, limit
    if np.isclose(lower, upper):
        padding = max(abs(float(lower)) * 0.05, 1.0e-12)
        return float(lower - padding), float(upper + padding)
    return float(lower), float(upper)


def _plot_phase_cycle_map(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    metric: PhaseMetric,
    output_dir: Path,
    filename: str,
    *,
    signed: bool,
) -> None:
    available = [
        (case_id, _get_conditioned(cache, case_id, metric))
        for case_id in case_ids
    ]
    available = [(case_id, result) for case_id, result in available if result is not None]
    if not available:
        return

    arrays = [result.samples[metric.column].to_numpy(dtype=float) for _, result in available]
    vmin, vmax = _phase_map_norm(np.concatenate(arrays), signed=signed)
    width, _ = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(1, len(available), figsize=(width, 2.25), squeeze=False)
    image = None

    for index, ((case_id, result), ax) in enumerate(zip(available, axes.flat)):
        pivot = result.samples.pivot(
            index="cycle_index",
            columns="phase",
            values=metric.column,
        ).sort_index()
        cycle_indices = pivot.index.to_numpy(dtype=float)
        phase = pivot.columns.to_numpy(dtype=float)
        if pivot.empty:
            continue
        image = ax.imshow(
            pivot.to_numpy(dtype=float),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(0.0, 1.0, cycle_indices.min(), cycle_indices.max() + 1.0),
            cmap="RdBu_r" if signed else "viridis",
            vmin=vmin,
            vmax=vmax,
        )
        format_axes(
            ax,
            config,
            xlabel=r"$\phi_b$",
            ylabel=r"$n$" if index == 0 else None,
            title=get_case_label(config, case_id),
            xlim=(0.0, 1.0),
            grid=False,
            minor_ticks=False,
        )
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels([r"$0$", r"$1/2$", r"$1$"])
        ax.set_yticks(cycle_indices + 0.5)
        ax.set_yticklabels([rf"${int(value)}$" for value in cycle_indices])

    fig.subplots_adjust(left=0.07, right=0.89, bottom=0.20, top=0.88, wspace=0.22)
    if image is not None:
        colorbar_ax = fig.add_axes([0.92, 0.20, 0.015, 0.68])
        colorbar = fig.colorbar(image, cax=colorbar_ax)
        colorbar.set_label(metric.ylabel)
        colorbar.ax.tick_params(direction="in")
    _save(fig, output_dir, filename, config)


def _build_fin_phase_data(
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_id: str,
) -> pd.DataFrame:
    required = [
        ("force_right_pec", ["Fx", "Fz"]),
        ("force_left_pec", ["Fx", "Fz"]),
        ("power_right_pec", ["P_input"]),
        ("power_left_pec", ["P_input"]),
    ]
    frames: list[pd.DataFrame] = []
    for data_key, columns in required:
        result = cache.get(case_id, {}).get(data_key)
        if result is None or any(col not in result.samples.columns for col in columns):
            return pd.DataFrame()
        suffix = {
            "force_right_pec": "R",
            "force_left_pec": "L",
            "power_right_pec": "R",
            "power_left_pec": "L",
        }[data_key]
        frame = result.samples[["cycle_index", "phase", *columns]].copy()
        frame = frame.rename(columns={col: f"{col}_{suffix}" for col in columns})
        frames.append(frame)

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=["cycle_index", "phase"], how="inner")
    if merged.empty:
        return merged
    merged["Fx_R_minus_L"] = merged["Fx_R"] - merged["Fx_L"]
    merged["abs_Fz_R_minus_L"] = np.abs(merged["Fz_R"]) - np.abs(merged["Fz_L"])
    merged["P_input_R_minus_L"] = merged["P_input_R"] - merged["P_input_L"]
    return merged


def _plot_fin_phase_diagnostics(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    output_dir: Path,
) -> None:
    right_color = get_color(config, "fin_right", "#0072B2")
    left_color = get_color(config, "fin_left", "#009E73")
    fin_summaries: dict[str, pd.DataFrame] = {}

    for case_id in case_ids:
        samples = _build_fin_phase_data(cache, case_id)
        if samples.empty:
            continue
        columns = [
            "Fx_R",
            "Fx_L",
            "Fz_R",
            "Fz_L",
            "P_input_R",
            "P_input_L",
            "Fx_R_minus_L",
            "abs_Fz_R_minus_L",
            "P_input_R_minus_L",
        ]
        summary = summarize_phase_samples(samples, columns)
        fin_summaries[case_id] = summary

        width, _ = get_figure_size(config, "double_column")
        fig, axes = plt.subplots(1, 3, figsize=(width, 2.25))
        pairs = [
            ("Fx_R", "Fx_L", r"$F_{x,R}$", r"$F_{x,L}$", r"$F_x$", 1.0),
            ("Fz_R", "Fz_L", r"$F_{z,R}$", r"$-F_{z,L}$", r"$F_z$", -1.0),
            (
                "P_input_R",
                "P_input_L",
                r"$P_{\mathrm{in},R}$",
                r"$P_{\mathrm{in},L}$",
                r"$P_{\mathrm{in}}$",
                1.0,
            ),
        ]
        for index, (ax, pair) in enumerate(zip(axes, pairs)):
            right_col, left_col, right_label, left_label, ylabel, left_sign = pair
            phase = summary["phase"].to_numpy(dtype=float)
            x, right = _periodic_profile(phase, summary[right_col].to_numpy(dtype=float))
            _, left = _periodic_profile(
                phase,
                left_sign * summary[left_col].to_numpy(dtype=float),
            )
            ax.plot(x, right, color=right_color, label=right_label)
            ax.plot(x, left, color=left_color, label=left_label)
            _set_phase_axis(
                ax,
                config,
                xlabel=True,
                ylabel=ylabel,
                title=ylabel,
            )
            _add_zero_line(ax, config)
            if index == 0:
                ax.legend(loc="best", frameon=False)
        fig.suptitle(get_case_label(config, case_id), y=0.995)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93), pad=0.55)
        _save(fig, output_dir, f"finwise_phase_{case_id}", config)

    if not fin_summaries:
        return

    width, _ = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.25))
    imbalance_specs = [
        ("Fx_R_minus_L", r"$F_{x,R}-F_{x,L}$"),
        ("abs_Fz_R_minus_L", r"$|F_{z,R}|-|F_{z,L}|$"),
        ("P_input_R_minus_L", r"$P_{\mathrm{in},R}-P_{\mathrm{in},L}$"),
    ]
    for index, (ax, (column, label)) in enumerate(zip(axes, imbalance_specs)):
        for case_id in case_ids:
            summary = fin_summaries.get(case_id)
            if summary is None or column not in summary.columns:
                continue
            x, y = _periodic_profile(
                summary["phase"].to_numpy(dtype=float),
                summary[column].to_numpy(dtype=float),
            )
            ax.plot(x, y, **get_case_plot_kwargs(config, case_id))
        _set_phase_axis(
            ax,
            config,
            xlabel=True,
            ylabel=label,
            title=label,
        )
        _add_zero_line(ax, config)
    _add_figure_legend(fig, axes.reshape(1, -1), config, ncol=len(case_ids))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88), pad=0.55)
    _save(fig, output_dir, "phase_fin_imbalance", config)


def _cause_response_lags(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    pairs = [
        (
            PhaseMetric("force_total", "thrust_total", r"$T$", r"$T$"),
            PhaseMetric("kinematics", "A_forward", r"$a_x$", r"$a_x$"),
            r"$T\rightarrow a_x$",
        ),
        (
            PhaseMetric("force_total", "lateral_maneuver_total", r"$F_{\mathrm{man}}$", r"$F_{\mathrm{man}}$"),
            PhaseMetric("kinematics", "A_lateral_maneuver", r"$a_z$", r"$a_z$"),
            r"$F_{\mathrm{man}}\rightarrow a_z$",
        ),
        (
            PhaseMetric("force_total", "lateral_maneuver_total", r"$F_{\mathrm{man}}$", r"$F_{\mathrm{man}}$"),
            PhaseMetric("kinematics", "U_lateral_maneuver", r"$W'$", r"$W'$", True),
            r"$F_{\mathrm{man}}\rightarrow W'$",
        ),
        (
            PhaseMetric("moment", "yaw_moment_maneuver", r"$M_{\mathrm{yaw}}$", r"$M_{\mathrm{yaw}}$"),
            PhaseMetric(
                "kinematics",
                "yaw_rate_maneuver",
                r"$\omega_y'$",
                r"$\omega_y'$",
                True,
            ),
            r"$M_{\mathrm{yaw}}\rightarrow\omega_y'$",
        ),
        (
            PhaseMetric("power_total", "P_input", r"$P_{\mathrm{in}}$", r"$P_{\mathrm{in}}$"),
            PhaseMetric("force_total", "thrust_total", r"$T$", r"$T$"),
            r"$P_{\mathrm{in}}\rightarrow T$",
        ),
    ]
    rows: list[dict[str, Any]] = []
    labels: list[tuple[str, str]] = []

    for pair_index, (driver_metric, response_metric, label) in enumerate(pairs):
        labels.append((str(pair_index), label))
        for case_id in case_ids:
            driver = _get_conditioned(cache, case_id, driver_metric)
            response = _get_conditioned(cache, case_id, response_metric)
            if driver is None or response is None:
                continue
            driver_summary = _metric_summary(driver, driver_metric)
            response_summary = _metric_summary(response, response_metric)
            x = driver_summary[driver_metric.column].to_numpy(dtype=float)
            y = response_summary[response_metric.column].to_numpy(dtype=float)
            if len(x) != len(y):
                continue
            lag, correlation = circular_phase_lag(x, y)
            rows.append(
                {
                    "case_id": case_id,
                    "driver": driver_metric.column,
                    "response": response_metric.column,
                    "pair_index": pair_index,
                    "phase_lag_response_from_driver": lag,
                    "maximum_circular_correlation": correlation,
                }
            )
    return pd.DataFrame(rows), labels


def _plot_cause_response_lags(
    config: dict[str, Any],
    lags: pd.DataFrame,
    labels: list[tuple[str, str]],
    case_ids: list[str],
    output_dir: Path,
) -> None:
    if lags.empty:
        return
    width, _ = get_figure_size(config, "single_column")
    fig, ax = plt.subplots(figsize=(width, 3.0))
    offsets = np.linspace(-0.16, 0.16, max(1, len(case_ids)))

    for offset, case_id in zip(offsets, case_ids):
        case_rows = lags[lags["case_id"] == case_id]
        if case_rows.empty:
            continue
        kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
        ax.plot(
            case_rows["phase_lag_response_from_driver"],
            case_rows["pair_index"] + offset,
            linestyle="none",
            color=kwargs["color"],
            marker=kwargs["marker"],
            markersize=kwargs["markersize"],
            markeredgewidth=kwargs["markeredgewidth"],
            label=kwargs["label"],
        )
    ax.axvline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
    format_axes(
        ax,
        config,
        xlabel=r"$\Delta\phi_{\mathrm{response-driver}}$",
        ylabel=None,
        xlim=(-0.5, 0.5),
        grid=False,
        minor_ticks=False,
    )
    ax.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels([label for _, label in labels])
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.18), frameon=False)
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "phase_cause_response_lags", config)


def _colored_phase_line(
    ax: plt.Axes,
    phase: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    cmap: str = "twilight",
    linewidth: float = 0.8,
) -> LineCollection | None:
    plot_phase, x_closed = _periodic_profile(phase, x)
    _, y_closed = _periodic_profile(phase, y)
    if len(plot_phase) < 2:
        return None
    points = np.column_stack([x_closed, y_closed]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    collection = LineCollection(
        segments,
        cmap=cmap,
        norm=Normalize(0.0, 1.0),
        linewidth=linewidth,
    )
    collection.set_array(0.5 * (plot_phase[:-1] + plot_phase[1:]))
    ax.add_collection(collection)
    ax.autoscale_view()
    return collection


def _plot_phase_portrait(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_ids: list[str],
    x_metric: PhaseMetric,
    y_metric: PhaseMetric,
    output_dir: Path,
    filename: str,
) -> None:
    available: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for case_id in case_ids:
        x_result = _get_conditioned(cache, case_id, x_metric)
        y_result = _get_conditioned(cache, case_id, y_metric)
        if x_result is None or y_result is None:
            continue
        x_summary = _metric_summary(x_result, x_metric)
        y_summary = _metric_summary(y_result, y_metric)
        x = x_summary[x_metric.column].to_numpy(dtype=float)
        y = y_summary[y_metric.column].to_numpy(dtype=float)
        if len(x) == len(y):
            phase = x_summary["phase"].to_numpy(dtype=float)
            available.append((case_id, phase, x, y))
    if not available:
        return

    ncols = 2 if len(available) > 1 else 1
    nrows = int(np.ceil(len(available) / ncols))
    width, _ = get_figure_size(config, "double_column" if ncols == 2 else "single_column")
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 2.35 * nrows), squeeze=False)
    collection = None
    for index, (case_id, phase, x, y) in enumerate(available):
        ax = axes.flat[index]
        collection = _colored_phase_line(ax, phase, x, y)
        format_axes(
            ax,
            config,
            xlabel=x_metric.ylabel,
            ylabel=y_metric.ylabel,
            title=get_case_label(config, case_id),
            grid=False,
            minor_ticks=False,
        )
        _add_zero_line(ax, config)
    for ax in axes.flat[len(available):]:
        ax.set_visible(False)
    fig.subplots_adjust(left=0.10, right=0.88, bottom=0.14, top=0.90, wspace=0.30, hspace=0.38)
    if collection is not None:
        colorbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.72])
        colorbar = fig.colorbar(collection, cax=colorbar_ax)
        colorbar.set_label(r"$\phi_b$")
        colorbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    _save(fig, output_dir, filename, config)


def _frequency_case_settings(
    config: dict[str, Any],
    case_id: str,
    ratio_override: float | None,
) -> dict[str, Any] | None:
    settings = get_case(config, case_id).get("phase_analysis", {})
    ratio = ratio_override if ratio_override is not None else settings.get("frequency_ratio_to_base")
    if ratio is None:
        return None
    ratio = float(ratio)
    if ratio <= 0.0 or np.isclose(ratio, 1.0):
        return None
    return {
        "modified_fin": str(settings.get("modified_fin", "left_pec")),
        "frequency_ratio_to_base": ratio,
        "phase_offset_cycles": float(settings.get("phase_offset_cycles", 0.0)),
    }


def _single_conditioned_result(
    df: pd.DataFrame,
    columns: list[str],
    *,
    period: float,
    n_phase: int,
    start_cycle: float | None,
    end_cycle: float | None,
) -> ConditionedPhaseData | None:
    samples = phase_cycle_samples(
        df,
        columns,
        period=period,
        n_phase=n_phase,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
    )
    if samples.empty:
        return None
    cycles = tuple(sorted(samples["cycle_index"].astype(int).unique()))
    return ConditionedPhaseData(
        samples=samples,
        summary=summarize_phase_samples(samples, columns),
        cycle_indices=cycles,
    )


def _plot_frequency_local_phase(
    config: dict[str, Any],
    case_id: str,
    bundle: dict[str, pd.DataFrame],
    base_cache: dict[str, dict[str, ConditionedPhaseData]],
    output_dir: Path,
    *,
    base_period: float,
    frequency_ratio: float,
    n_phase: int,
    start_cycle: float | None,
    end_cycle: float | None,
) -> dict[str, Any] | None:
    modified_period = base_period / frequency_ratio
    # Configured simulations modify the left fin and retain the base clock on the right.
    left_force = _single_conditioned_result(
        bundle.get("force_left_pec", pd.DataFrame()),
        ["Fx", "Fz"],
        period=modified_period,
        n_phase=n_phase,
        start_cycle=None if start_cycle is None else start_cycle * frequency_ratio,
        end_cycle=None if end_cycle is None else end_cycle * frequency_ratio,
    )
    left_power = _single_conditioned_result(
        bundle.get("power_left_pec", pd.DataFrame()),
        ["P_input"],
        period=modified_period,
        n_phase=n_phase,
        start_cycle=None if start_cycle is None else start_cycle * frequency_ratio,
        end_cycle=None if end_cycle is None else end_cycle * frequency_ratio,
    )
    right_force = base_cache.get(case_id, {}).get("force_right_pec")
    right_power = base_cache.get(case_id, {}).get("power_right_pec")
    base_left_force = base_cache.get(case_id, {}).get("force_left_pec")
    base_left_power = base_cache.get(case_id, {}).get("power_left_pec")
    if left_force is None or left_power is None or right_force is None or right_power is None:
        return None

    right_color = get_color(config, "fin_right", "#0072B2")
    left_color = get_color(config, "fin_left", "#009E73")
    width, _ = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.25))
    pairs = [
        (right_force, left_force, "Fx", 1.0, r"$F_x$"),
        (right_force, left_force, "Fz", -1.0, r"$F_z$"),
        (right_power, left_power, "P_input", 1.0, r"$P_{\mathrm{in}}$"),
    ]
    for ax, (right, left, column, left_sign, ylabel) in zip(axes, pairs):
        xr, yr = _periodic_profile(
            right.summary["phase"].to_numpy(dtype=float),
            right.summary[column].to_numpy(dtype=float),
        )
        xl, yl = _periodic_profile(
            left.summary["phase"].to_numpy(dtype=float),
            left_sign * left.summary[column].to_numpy(dtype=float),
        )
        ax.plot(xr, yr, color=right_color, label=r"$R:\ \phi_R=\phi_b$")
        ax.plot(xl, yl, color=left_color, label=r"$L:\ \phi_L$")
        _set_phase_axis(
            ax,
            config,
            xlabel=True,
            ylabel=ylabel,
            title=ylabel,
            phase_symbol=r"$\phi_{\mathrm{fin}}$",
        )
        _add_zero_line(ax, config)
    axes[0].legend(loc="best", frameon=False)
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "frequency_local_fin_phase", config)

    if base_left_force is not None and base_left_power is not None:
        fig, axes = plt.subplots(1, 3, figsize=(width, 2.25))
        comparisons = [
            (base_left_force, left_force, "Fx", 1.0, r"$F_{x,L}$"),
            (base_left_force, left_force, "Fz", -1.0, r"$-F_{z,L}$"),
            (base_left_power, left_power, "P_input", 1.0, r"$P_{\mathrm{in},L}$"),
        ]
        for ax, (base_result, local_result, column, sign, ylabel) in zip(axes, comparisons):
            xb, yb = _periodic_profile(
                base_result.summary["phase"].to_numpy(dtype=float),
                sign * base_result.summary[column].to_numpy(dtype=float),
            )
            xl, yl = _periodic_profile(
                local_result.summary["phase"].to_numpy(dtype=float),
                sign * local_result.summary[column].to_numpy(dtype=float),
            )
            ax.plot(
                xb,
                yb,
                color=get_color(config, "dark_gray", "#4D4D4D"),
                linestyle="--",
                label=r"$\phi_b$",
            )
            ax.plot(xl, yl, color=left_color, label=r"$\phi_L$")
            _set_phase_axis(
                ax,
                config,
                xlabel=True,
                ylabel=ylabel,
                title=ylabel,
                phase_symbol=r"$\phi$",
            )
            _add_zero_line(ax, config)
        axes[0].legend(loc="best", frameon=False)
        fig.tight_layout(pad=0.55)
        _save(fig, output_dir, "frequency_left_fin_base_vs_local_phase", config)

    return {
        "case_id": case_id,
        "base_period": base_period,
        "modified_fin": "left_pec",
        "frequency_ratio_to_base": frequency_ratio,
        "modified_fin_period": modified_period,
        "joint_repeat_base_cycles": 1.0 / abs(frequency_ratio - 1.0),
        "base_complete_cycles": len(right_force.cycle_indices),
        "modified_complete_cycles": len(left_force.cycle_indices),
    }


def _plot_frequency_phase_slip(
    config: dict[str, Any],
    cache: dict[str, dict[str, ConditionedPhaseData]],
    case_id: str,
    output_dir: Path,
    *,
    frequency_ratio: float,
) -> None:
    metrics = [
        FORCE_MOMENT_METRICS[0],
        POWER_METRICS[1],
        FORCE_MOMENT_METRICS[2],
        FORCE_MOMENT_METRICS[3],
    ]
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    cmap = plt.get_cmap("twilight")
    norm = Normalize(0.0, 1.0)
    plotted = False

    for index, (ax, metric) in enumerate(zip(axes.flat, metrics)):
        result = _get_conditioned(cache, case_id, metric)
        if result is None:
            continue
        for cycle_index, cycle_data in result.samples.groupby("cycle_index"):
            relative_phase = float(
                relative_phase_at_cycle_center([int(cycle_index)], frequency_ratio)[0]
            )
            x, y = _periodic_profile(
                cycle_data["phase"].to_numpy(dtype=float),
                cycle_data[metric.column].to_numpy(dtype=float),
            )
            ax.plot(x, y, color=cmap(norm(relative_phase)), linewidth=0.6)
            plotted = True
        _set_phase_axis(
            ax,
            config,
            xlabel=index >= 2,
            ylabel=metric.ylabel,
            title=metric.symbol,
        )
        _add_zero_line(ax, config)

    if not plotted:
        plt.close(fig)
        return
    scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.subplots_adjust(left=0.09, right=0.88, bottom=0.12, top=0.93, wspace=0.30, hspace=0.34)
    colorbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.72])
    colorbar = fig.colorbar(scalar, cax=colorbar_ax)
    colorbar.set_label(r"$\Delta\phi_{L-R}$")
    colorbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    _save(fig, output_dir, "frequency_phase_slip_profiles", config)

    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    for index, (ax, metric) in enumerate(zip(axes.flat, metrics)):
        result = _get_conditioned(cache, case_id, metric)
        if result is None:
            continue
        cycle_means = result.samples.groupby("cycle_index", as_index=False)[metric.column].mean()
        relative_phase = relative_phase_at_cycle_center(
            cycle_means["cycle_index"],
            frequency_ratio,
        )
        order = np.argsort(relative_phase)
        ax.plot(
            relative_phase[order],
            cycle_means[metric.column].to_numpy(dtype=float)[order],
            color=get_case_color(config, case_id),
            marker=get_case(config, case_id).get("marker", "D"),
            markersize=get_style_section(config, "lines").get("marker_size", 4.5),
        )
        annotation_size = get_style_section(config, "fonts").get(
            "sizes",
            {},
        ).get("annotation", 7)
        ordered_cycles = cycle_means["cycle_index"].to_numpy(dtype=int)[order]
        ordered_values = cycle_means[metric.column].to_numpy(dtype=float)[order]
        maximum_value = float(np.nanmax(ordered_values))
        for phase_value, metric_value, cycle_index in zip(
            relative_phase[order],
            ordered_values,
            ordered_cycles,
        ):
            horizontal_alignment = "right" if phase_value > 0.82 else "left"
            x_offset = -3 if horizontal_alignment == "right" else 3
            is_maximum = np.isclose(metric_value, maximum_value)
            ax.annotate(
                rf"$n={cycle_index}$",
                (phase_value, metric_value),
                xytext=(x_offset, -4 if is_maximum else 3),
                textcoords="offset points",
                fontsize=annotation_size,
                horizontalalignment=horizontal_alignment,
                verticalalignment="top" if is_maximum else "bottom",
            )
        format_axes(
            ax,
            config,
            xlabel=r"$\Delta\phi_{L-R}$" if index >= 2 else None,
            ylabel=rf"$\langle {metric.symbol.strip('$')}\rangle_n$",
            title=metric.symbol,
            xlim=(0.0, 1.0),
            grid=False,
            minor_ticks=False,
        )
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        _add_zero_line(ax, config)
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "frequency_beat_cycle_means", config)


def plot_phase_diagnostics(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: str | Path,
    *,
    study_id: str,
    case_ids: list[str],
    start_cycle: float | None = None,
    end_cycle: float | None = None,
    profile_start_cycle: float | None = None,
    n_phase: int | None = None,
    frequency_ratio_override: float | None = None,
    gait_geometry: str | Path | None = None,
) -> None:
    """Generate the complete comparative phase-analysis figure set."""

    apply_plot_style(config)
    output_dir = Path(output_dir) / "phase_analysis"
    base_dir = output_dir / "base_period"
    fin_dir = base_dir / "finwise"
    map_dir = base_dir / "cycle_maps"
    portrait_dir = base_dir / "phase_portraits"
    frequency_dir = output_dir / "frequency_case"
    for path in [base_dir, fin_dir, map_dir, portrait_dir, frequency_dir]:
        path.mkdir(parents=True, exist_ok=True)

    if n_phase is None:
        n_phase = get_default_phase_bins(config)
    base_period = get_time_period(config)
    maneuver_signs = get_study_maneuver_signs(config, study_id)
    bundles = _with_maneuver_yaw_acceleration(
        bundles,
        yaw_direction_sign=maneuver_signs["yaw_direction_sign"],
    )
    reference_case_id = get_reference_case_id(config, study_id)
    if reference_case_id is None or reference_case_id not in case_ids:
        reference_case_id = case_ids[0]

    evolution_cache = _condition_bundle_data(
        bundles,
        case_ids,
        period=base_period,
        n_phase=n_phase,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
    )
    if profile_start_cycle is None:
        profile_start_cycle = start_cycle
    if profile_start_cycle == start_cycle:
        cache = evolution_cache
    else:
        cache = _condition_bundle_data(
            bundles,
            case_ids,
            period=base_period,
            n_phase=n_phase,
            start_cycle=profile_start_cycle,
            end_cycle=end_cycle,
        )

    for filename, metrics in PROFILE_GROUPS:
        _plot_profile_group(
            config,
            cache,
            case_ids,
            metrics,
            base_dir,
            filename,
        )

    _plot_profile_group(
        config,
        cache,
        case_ids,
        YAW_GENERATION_METRICS,
        base_dir,
        "phase_yaw_generation",
    )
    _plot_yaw_authority_decomposition(
        config,
        cache,
        evolution_cache,
        case_ids,
        base_dir,
        period=base_period,
    )

    _plot_reference_differences(
        config,
        cache,
        case_ids,
        reference_case_id,
        base_dir,
    )

    statistics = _profile_statistics(
        config,
        cache,
        case_ids,
        reference_case_id,
        period_label="base_period",
    )
    if not statistics.empty:
        statistics_path = base_dir / "base_period_phase_statistics.csv"
        statistics.to_csv(statistics_path, index=False)
        print(f"  saved: {statistics_path}")
    _plot_peak_phase_summary(config, statistics, case_ids, base_dir)

    map_specs = [
        (FORCE_MOMENT_METRICS[1], "phase_cycle_thrust", False),
        (FORCE_MOMENT_METRICS[2], "phase_cycle_maneuvering_force", False),
        (POWER_METRICS[1], "phase_cycle_input_power", False),
        (
            PhaseMetric(
                "kinematics",
                "yaw_rate_maneuver",
                r"$\omega_y$",
                r"$\omega_y~(\mathrm{s}^{-1})$",
            ),
            "phase_cycle_yaw_rate",
            True,
        ),
    ]
    for metric, filename, signed in map_specs:
        _plot_phase_cycle_map(
            config,
            evolution_cache,
            case_ids,
            metric,
            map_dir,
            filename,
            signed=signed,
        )

    _plot_fin_phase_diagnostics(config, cache, case_ids, fin_dir)

    lags, lag_labels = _cause_response_lags(config, cache, case_ids)
    if not lags.empty:
        lag_path = base_dir / "base_period_cause_response_lags.csv"
        lags.to_csv(lag_path, index=False)
        print(f"  saved: {lag_path}")
    _plot_cause_response_lags(config, lags, lag_labels, case_ids, base_dir)

    if gait_geometry is not None:
        from stingray_pp.gait_response_diagnostics import (
            plot_gait_response_diagnostics,
        )

        plot_gait_response_diagnostics(
            config,
            cache,
            evolution_cache,
            gait_geometry,
            base_dir,
            case_ids=case_ids,
            base_period=base_period,
        )

    from stingray_pp.wake_diagnostics import plot_wake_diagnostics

    plot_wake_diagnostics(
        config,
        evolution_cache,
        base_dir,
        case_ids=case_ids,
        base_period=base_period,
    )

    portraits = [
        (
            FORCE_MOMENT_METRICS[2],
            ACCELERATION_METRICS[1],
            "phase_portrait_lateral_force_acceleration",
        ),
        (
            FORCE_MOMENT_METRICS[3],
            ANGULAR_VELOCITY_METRICS[1],
            "phase_portrait_yaw_moment_rate",
        ),
        (
            POWER_METRICS[1],
            FORCE_MOMENT_METRICS[1],
            "phase_portrait_input_power_thrust",
        ),
        (
            PhaseMetric("force_total", "Fx", r"$F_x$", r"$F_x$"),
            PhaseMetric(
                "force_total",
                "net_lateral_force_signed",
                r"$F_{\mathrm{man}}$",
                r"$F_{\mathrm{man}}$",
            ),
            "phase_portrait_force_vector",
        ),
        (
            PhaseMetric(
                "force_total",
                "net_lateral_force_signed",
                r"$F_{\mathrm{man}}$",
                r"$F_{\mathrm{man}}$",
            ),
            PhaseMetric(
                "moment",
                "yaw_moment_signed",
                r"$M_{\mathrm{yaw}}$",
                r"$M_{\mathrm{yaw}}$",
            ),
            "phase_portrait_force_yaw_moment",
        ),
        (
            ACCELERATION_METRICS[0],
            ACCELERATION_METRICS[1],
            "phase_portrait_acceleration_vector",
        ),
    ]
    for x_metric, y_metric, filename in portraits:
        _plot_phase_portrait(
            config,
            cache,
            case_ids,
            x_metric,
            y_metric,
            portrait_dir,
            filename,
        )

    plot_integrated_phase_diagnostics(
        config,
        cache,
        base_dir,
        case_ids=case_ids,
        reference_case_id=reference_case_id,
        period=base_period,
    )

    frequency_metadata: list[dict[str, Any]] = []
    for case_id in case_ids:
        settings = _frequency_case_settings(
            config,
            case_id,
            frequency_ratio_override,
        )
        if settings is None:
            continue
        ratio = float(settings["frequency_ratio_to_base"])
        case_dir = frequency_dir / case_id
        metadata = _plot_frequency_local_phase(
            config,
            case_id,
            bundles.get(case_id, {}),
            cache,
            case_dir,
            base_period=base_period,
            frequency_ratio=ratio,
            n_phase=n_phase,
            start_cycle=profile_start_cycle,
            end_cycle=end_cycle,
        )
        if metadata is not None:
            frequency_metadata.append(metadata)
        _plot_frequency_phase_slip(
            config,
            evolution_cache,
            case_id,
            case_dir,
            frequency_ratio=ratio,
        )

        rational_ratio = Fraction(ratio).limit_denominator(20)
        modified_order = int(rational_ratio.numerator)
        base_order = int(rational_ratio.denominator)
        if np.isclose(modified_order / base_order, ratio, rtol=1.0e-8, atol=1.0e-10):
            supercycle_cache = _condition_bundle_data(
                {case_id: bundles.get(case_id, {})},
                [case_id],
                period=base_period * base_order,
                n_phase=max(n_phase * base_order, 64),
                start_cycle=(
                    None
                    if profile_start_cycle is None
                    else profile_start_cycle / base_order
                ),
                end_cycle=None if end_cycle is None else end_cycle / base_order,
            )
            plot_frequency_supercycle_harmonics(
                config,
                supercycle_cache,
                case_id,
                case_dir,
                base_order=base_order,
                modified_order=modified_order,
                max_harmonic=max(12, 2 * modified_order),
            )

    if frequency_metadata:
        metadata_path = frequency_dir / "frequency_phase_metadata.csv"
        pd.DataFrame(frequency_metadata).to_csv(metadata_path, index=False)
        print(f"  saved: {metadata_path}")


__all__ = [
    "ACCELERATION_METRICS",
    "ANGULAR_VELOCITY_METRICS",
    "ConditionedPhaseData",
    "FORCE_MOMENT_METRICS",
    "LINEAR_VELOCITY_METRICS",
    "PHASE_FILTER_COLUMNS",
    "POWER_METRICS",
    "PhaseMetric",
    "circular_phase_lag",
    "phase_cycle_samples",
    "plot_phase_diagnostics",
    "relative_phase_at_cycle_center",
    "summarize_phase_samples",
    "yaw_authority_components",
]

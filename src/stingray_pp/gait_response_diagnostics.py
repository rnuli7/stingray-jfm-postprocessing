"""Link prescribed trailing-edge motion to phase-conditioned swimmer response."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from stingray_pp.config import get_case
from stingray_pp.gait_kinematics import (
    GaitParameters,
    SurfaceMesh,
    extract_trailing_edge,
    gait_displacement_velocity,
    read_fortran_ucd,
    trailing_edge_driver_signals,
)
from stingray_pp.plotting import (
    format_axes,
    get_case_color,
    get_case_label,
    get_case_plot_kwargs,
    get_color,
    get_figure_size,
    save_figure,
)


@dataclass(frozen=True)
class GaitResponsePair:
    """One prescribed gait driver and one measured swimmer response."""

    pair_id: str
    driver: str
    driver_symbol: str
    data_key: str
    response: str
    response_symbol: str
    response_ylabel: str
    cycle_centered: bool = False
    group: str = "kinematics"

    @property
    def title(self) -> str:
        return rf"${self.driver_symbol}\rightarrow {self.response_symbol}$"


KINEMATIC_PAIRS = [
    GaitResponsePair(
        "qplus_ax",
        "q_te_plus",
        r"Q_{\mathrm{TE}}^+",
        "kinematics",
        "A_forward",
        r"a_x",
        r"$a_x~(L~\mathrm{s}^{-2})$",
    ),
    GaitResponsePair(
        "qplus_u",
        "q_te_plus",
        r"Q_{\mathrm{TE}}^+",
        "kinematics",
        "U_forward",
        r"U'",
        r"$U'~(L~\mathrm{s}^{-1})$",
        True,
    ),
    GaitResponsePair(
        "vminus_az",
        "v_te_minus",
        r"v_{\mathrm{TE}}^-",
        "kinematics",
        "A_lateral_maneuver",
        r"a_z",
        r"$a_z~(L~\mathrm{s}^{-2})$",
    ),
    GaitResponsePair(
        "qminus_az",
        "q_te_minus",
        r"Q_{\mathrm{TE}}^-",
        "kinematics",
        "A_lateral_maneuver",
        r"a_z",
        r"$a_z~(L~\mathrm{s}^{-2})$",
    ),
    GaitResponsePair(
        "qminus_w",
        "q_te_minus",
        r"Q_{\mathrm{TE}}^-",
        "kinematics",
        "U_lateral_maneuver",
        r"W'",
        r"$W'~(L~\mathrm{s}^{-1})$",
        True,
    ),
    GaitResponsePair(
        "dminus_yaw",
        "d_te_minus",
        r"d_{\mathrm{TE}}^-",
        "kinematics",
        "yaw_rate_maneuver",
        r"\omega_y'",
        r"$\omega_y'~(\mathrm{s}^{-1})$",
        True,
    ),
]


LOADING_PAIRS = [
    GaitResponsePair(
        "qplus_thrust",
        "q_te_plus",
        r"Q_{\mathrm{TE}}^+",
        "force_total",
        "thrust_total",
        r"T",
        r"$T$",
        group="loading",
    ),
    GaitResponsePair(
        "qplus_power",
        "q_te_plus",
        r"Q_{\mathrm{TE}}^+",
        "power_total",
        "P_input",
        r"P_{\mathrm{in}}",
        r"$P_{\mathrm{in}}$",
        group="loading",
    ),
    GaitResponsePair(
        "qminus_force",
        "q_te_minus",
        r"Q_{\mathrm{TE}}^-",
        "force_total",
        "lateral_maneuver_total",
        r"F_{\mathrm{man}}",
        r"$F_{\mathrm{man}}$",
        group="loading",
    ),
    GaitResponsePair(
        "qminus_moment",
        "q_te_minus",
        r"Q_{\mathrm{TE}}^-",
        "moment",
        "yaw_moment_maneuver",
        r"M_{\mathrm{yaw}}",
        r"$M_{\mathrm{yaw}}$",
        group="loading",
    ),
]


ALL_PAIRS = KINEMATIC_PAIRS + LOADING_PAIRS
MINIMUM_RELATIVE_PHASE_AMPLITUDE = 0.05

CAUSE_RESPONSE_STAGES = [
    ("q_te_minus", r"\widehat{Q}_{\mathrm{TE}}^-"),
    ("net_lateral_force_signed", r"\widehat{F}_{\mathrm{man}}^s"),
    ("yaw_moment_signed", r"\widehat{M}_y^s"),
    ("yaw_angular_accel_maneuver", r"\widehat{\alpha}_y^+"),
    ("yaw_rate_maneuver", r"\widehat{\omega}_y'"),
]


def circular_absolute_phase_lag(
    driver: np.ndarray,
    response: np.ndarray,
) -> tuple[float, float, float]:
    """Return lag and signed correlation at maximum absolute correlation."""

    x = np.asarray(driver, dtype=float)
    y = np.asarray(response, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3:
        return np.nan, np.nan, np.nan
    x = x[finite] - np.mean(x[finite])
    y = y[finite] - np.mean(y[finite])
    norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    if norm <= 0.0:
        return np.nan, np.nan, np.nan
    correlations = np.asarray(
        [float(np.dot(x, np.roll(y, -shift)) / norm) for shift in range(len(x))]
    )
    shift = int(np.nanargmax(np.abs(correlations)))
    correlation = float(correlations[shift])
    if shift >= len(x) / 2:
        shift -= len(x)
    return shift / len(x), correlation, abs(correlation)


def center_and_peak_normalize(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Center one waveform and normalize it by its maximum absolute excursion."""

    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    normalized = np.full(values.shape, np.nan, dtype=float)
    if not np.any(finite):
        return normalized, np.nan, np.nan
    mean = float(np.mean(values[finite]))
    centered = values - mean
    amplitude = float(np.max(np.abs(centered[finite])))
    if amplitude <= 1.0e-14:
        normalized[finite] = 0.0
    else:
        normalized[finite] = centered[finite] / amplitude
    return normalized, mean, amplitude


def compute_gait_driver_samples(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    trailing_edge: pd.DataFrame,
    case_id: str,
    cycle_indices: list[int] | tuple[int, ...] | np.ndarray,
    phases: np.ndarray,
    *,
    base_period: float,
    params: GaitParameters | None = None,
) -> pd.DataFrame:
    """Evaluate source-faithful trailing-edge drivers on cycle/phase samples."""

    if params is None:
        params = GaitParameters()
    swim_mode = int(get_case(config, case_id)["prescribed_gait"]["swim_mode"])
    x = trailing_edge["x_te_relative"].to_numpy(dtype=float)
    z = trailing_edge["z_relative"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for cycle_index in sorted({int(value) for value in cycle_indices}):
        for phase in np.asarray(phases, dtype=float):
            time = (cycle_index + float(phase)) * base_period
            displacement, velocity = gait_displacement_velocity(
                x,
                z,
                time,
                swim_mode=swim_mode,
                half_width=mesh.half_width,
                x_geometry=x + params.amplitude_center_x_offset,
                x_geometry_min=float(mesh.vertices[:, 0].min()),
                disc_length=mesh.length,
                params=params,
                settled=False,
                startup_derivative_mode="fortran",
            )
            reduced = trailing_edge_driver_signals(
                trailing_edge,
                displacement,
                velocity,
                length=mesh.length,
            )
            rows.append(
                {
                    "case_id": case_id,
                    "swim_mode": swim_mode,
                    "cycle_index": cycle_index,
                    "cycle_center": cycle_index + 0.5,
                    "phase": float(phase),
                    "time": time,
                    **reduced,
                }
            )
    return pd.DataFrame(rows)


def _periodic_profile(
    phase: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    phase = np.asarray(phase, dtype=float)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(phase) & np.isfinite(values)
    phase, values = phase[finite], values[finite]
    if len(phase) == 0:
        return np.array([]), np.array([])
    order = np.argsort(phase)
    phase, values = phase[order], values[order]
    extended_phase = np.concatenate(([phase[-1] - 1.0], phase, [phase[0] + 1.0]))
    extended_values = np.concatenate(([values[-1]], values, [values[0]]))
    plot_phase = np.concatenate(([0.0], phase, [1.0]))
    return plot_phase, np.interp(plot_phase, extended_phase, extended_values)


def _save(
    fig: plt.Figure,
    output_dir: Path,
    filename: str,
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in save_figure(fig, output_dir / filename, config, close=True):
        print(f"  saved: {path}")


def _response_samples(
    cache: dict[str, dict[str, Any]],
    case_id: str,
    pair: GaitResponsePair,
) -> pd.DataFrame:
    result = cache.get(case_id, {}).get(pair.data_key)
    if result is None or pair.response not in result.samples.columns:
        return pd.DataFrame()
    samples = result.samples[
        ["cycle_index", "cycle_center", "phase", pair.response]
    ].copy()
    if pair.cycle_centered:
        samples[pair.response] -= samples.groupby("cycle_index")[
            pair.response
        ].transform("mean")
    return samples


def _paired_samples(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    trailing_edge: pd.DataFrame,
    cache: dict[str, dict[str, Any]],
    case_id: str,
    pair: GaitResponsePair,
    *,
    base_period: float,
    driver_cache: dict[tuple[str, tuple[int, ...], tuple[float, ...]], pd.DataFrame],
) -> pd.DataFrame:
    response = _response_samples(cache, case_id, pair)
    if response.empty:
        return pd.DataFrame()
    cycles = tuple(sorted(response["cycle_index"].astype(int).unique()))
    phases = tuple(sorted(response["phase"].astype(float).unique()))
    key = (case_id, cycles, phases)
    if key not in driver_cache:
        driver_cache[key] = compute_gait_driver_samples(
            config,
            mesh,
            trailing_edge,
            case_id,
            cycles,
            np.asarray(phases),
            base_period=base_period,
        )
    driver = driver_cache[key][["cycle_index", "phase", pair.driver]].copy()
    return response.merge(driver, on=["cycle_index", "phase"], how="inner")


def _profile_and_correlation_tables(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    trailing_edge: pd.DataFrame,
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    *,
    base_period: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    profile_rows: list[pd.DataFrame] = []
    correlation_rows: list[dict[str, Any]] = []
    cycle_rows: list[dict[str, Any]] = []
    driver_cache: dict[
        tuple[str, tuple[int, ...], tuple[float, ...]], pd.DataFrame
    ] = {}
    for pair_index, pair in enumerate(ALL_PAIRS):
        for case_id in case_ids:
            paired = _paired_samples(
                config,
                mesh,
                trailing_edge,
                cache,
                case_id,
                pair,
                base_period=base_period,
                driver_cache=driver_cache,
            )
            if paired.empty:
                continue
            summary = paired.groupby("phase", as_index=False)[
                [pair.driver, pair.response]
            ].mean()
            summary = summary.rename(
                columns={
                    pair.driver: "driver_mean",
                    pair.response: "response_mean",
                }
            )
            summary.insert(0, "case_id", case_id)
            summary.insert(1, "pair_index", pair_index)
            summary.insert(2, "pair_id", pair.pair_id)
            summary["driver"] = pair.driver
            summary["response"] = pair.response
            summary["driver_symbol"] = pair.driver_symbol
            summary["response_symbol"] = pair.response_symbol
            summary["n_cycles"] = paired["cycle_index"].nunique()
            profile_rows.append(summary)

            lag, correlation, absolute = circular_absolute_phase_lag(
                summary["driver_mean"],
                summary["response_mean"],
            )
            correlation_rows.append(
                {
                    "case_id": case_id,
                    "pair_index": pair_index,
                    "pair_id": pair.pair_id,
                    "driver": pair.driver,
                    "response": pair.response,
                    "phase_lag_response_from_driver": lag,
                    "correlation_at_reported_lag": correlation,
                    "maximum_absolute_correlation": absolute,
                    "n_cycles": paired["cycle_index"].nunique(),
                }
            )
            for cycle_index, cycle in paired.groupby("cycle_index"):
                lag, correlation, absolute = circular_absolute_phase_lag(
                    cycle[pair.driver],
                    cycle[pair.response],
                )
                cycle_rows.append(
                    {
                        "case_id": case_id,
                        "pair_index": pair_index,
                        "pair_id": pair.pair_id,
                        "driver": pair.driver,
                        "response": pair.response,
                        "cycle_index": int(cycle_index),
                        "cycle_center": int(cycle_index) + 0.5,
                        "phase_lag_response_from_driver": lag,
                        "correlation_at_reported_lag": correlation,
                        "maximum_absolute_correlation": absolute,
                    }
                )

    if not profile_rows:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    profiles = pd.concat(profile_rows, ignore_index=True)
    profiles["driver_centered"] = profiles["driver_mean"] - profiles.groupby(
        ["case_id", "pair_id"]
    )["driver_mean"].transform("mean")
    profiles["response_centered"] = profiles["response_mean"] - profiles.groupby(
        ["case_id", "pair_id"]
    )["response_mean"].transform("mean")
    driver_scale = profiles.groupby("pair_id")["driver_centered"].transform(
        lambda values: np.nanmax(np.abs(values))
    )
    response_scale = profiles.groupby("pair_id")["response_centered"].transform(
        lambda values: np.nanmax(np.abs(values))
    )
    profiles["driver_scale"] = driver_scale
    profiles["response_scale"] = response_scale
    profiles["driver_hat"] = np.divide(
        profiles["driver_centered"],
        driver_scale,
        out=np.full(len(profiles), np.nan),
        where=driver_scale > 1.0e-14,
    )
    profiles["response_hat"] = np.divide(
        profiles["response_centered"],
        response_scale,
        out=np.full(len(profiles), np.nan),
        where=response_scale > 1.0e-14,
    )
    driver_case_scale = profiles.groupby(["case_id", "pair_id"])[
        "driver_centered"
    ].transform(lambda values: np.nanmax(np.abs(values)))
    response_case_scale = profiles.groupby(["case_id", "pair_id"])[
        "response_centered"
    ].transform(lambda values: np.nanmax(np.abs(values)))
    profiles["driver_case_scale"] = driver_case_scale
    profiles["response_case_scale"] = response_case_scale
    profiles["driver_case_hat"] = np.divide(
        profiles["driver_centered"],
        driver_case_scale,
        out=np.full(len(profiles), np.nan),
        where=driver_case_scale > 1.0e-14,
    )
    profiles["response_case_hat"] = np.divide(
        profiles["response_centered"],
        response_case_scale,
        out=np.full(len(profiles), np.nan),
        where=response_case_scale > 1.0e-14,
    )
    profiles["driver_relative_amplitude"] = np.divide(
        driver_case_scale,
        driver_scale,
        out=np.zeros(len(profiles)),
        where=driver_scale > 1.0e-14,
    )
    profiles["response_relative_amplitude"] = np.divide(
        response_case_scale,
        response_scale,
        out=np.zeros(len(profiles)),
        where=response_scale > 1.0e-14,
    )
    amplitudes = profiles.groupby(["case_id", "pair_id"], as_index=False)[
        ["driver_relative_amplitude", "response_relative_amplitude"]
    ].first()
    correlations = pd.DataFrame(correlation_rows).merge(
        amplitudes,
        on=["case_id", "pair_id"],
        how="left",
    )
    correlations["correlation_valid"] = (
        correlations["driver_relative_amplitude"]
        >= MINIMUM_RELATIVE_PHASE_AMPLITUDE
    ) & (
        correlations["response_relative_amplitude"]
        >= MINIMUM_RELATIVE_PHASE_AMPLITUDE
    )
    return profiles, correlations, pd.DataFrame(cycle_rows)


def _set_phase_axis(
    ax: plt.Axes,
    config: dict[str, Any],
    *,
    title: str,
    xlabel: bool,
) -> None:
    format_axes(
        ax,
        config,
        xlabel=r"$\phi_b$" if xlabel else None,
        ylabel=r"$\widehat{(\cdot)}$",
        title=title,
        xlim=(0.0, 1.0),
        ylim=(-1.1, 1.1),
        grid=False,
        minor_ticks=False,
    )
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([r"$0$", r"$1/4$", r"$1/2$", r"$3/4$", r"$1$"])
    ax.axhline(0.0, color=get_color(config, "medium_gray", "#808080"), linewidth=0.4)


def _plot_profile_set(
    config: dict[str, Any],
    profiles: pd.DataFrame,
    case_id: str,
    pairs: list[GaitResponsePair],
    output_dir: Path,
    filename: str,
) -> None:
    available = [
        pair for pair in pairs
        if not profiles[
            (profiles["case_id"] == case_id) & (profiles["pair_id"] == pair.pair_id)
        ].empty
    ]
    if not available:
        return
    ncols = 3 if len(available) > 4 else 2
    nrows = int(np.ceil(len(available) / ncols))
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    case_color = get_case_color(config, case_id)
    for index, pair in enumerate(available):
        ax = axes.flat[index]
        rows = profiles[
            (profiles["case_id"] == case_id) & (profiles["pair_id"] == pair.pair_id)
        ]
        x, driver = _periodic_profile(rows["phase"], rows["driver_hat"])
        response_x, response = _periodic_profile(
            rows["phase"],
            rows["response_hat"],
        )
        ax.plot(
            x,
            driver,
            color=get_color(config, "black", "#000000"),
            linestyle="--",
            label=rf"${pair.driver_symbol}$",
        )
        if len(response_x):
            ax.plot(
                response_x,
                response,
                color=case_color,
                label=rf"${pair.response_symbol}$",
            )
        _set_phase_axis(
            ax,
            config,
            title=pair.title,
            xlabel=index >= len(available) - ncols,
        )
        ax.legend(loc="best", frameon=False)
    for ax in axes.flat[len(available):]:
        ax.set_visible(False)
    fig.suptitle(get_case_label(config, case_id), y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), pad=0.55)
    _save(fig, output_dir, f"{filename}_{case_id}", config)


def _phase_collection(
    ax: plt.Axes,
    phase: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> LineCollection | None:
    plot_phase, x_plot = _periodic_profile(phase, x)
    _, y_plot = _periodic_profile(phase, y)
    if len(plot_phase) < 2:
        return None
    points = np.column_stack([x_plot, y_plot]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    collection = LineCollection(
        segments,
        cmap="twilight",
        norm=Normalize(0.0, 1.0),
        linewidth=0.8,
    )
    collection.set_array(0.5 * (plot_phase[:-1] + plot_phase[1:]))
    ax.add_collection(collection)
    ax.autoscale_view()
    return collection


def _plot_phase_portraits(
    config: dict[str, Any],
    profiles: pd.DataFrame,
    case_id: str,
    output_dir: Path,
) -> None:
    pair_ids = ["qplus_ax", "qminus_az", "dminus_yaw", "qplus_thrust"]
    pair_map = {pair.pair_id: pair for pair in ALL_PAIRS}
    available: list[GaitResponsePair] = []
    for pair_id in pair_ids:
        rows = profiles[
            (profiles["case_id"] == case_id)
            & (profiles["pair_id"] == pair_id)
        ]
        if rows.empty:
            continue
        driver_amplitude = float(rows["driver_relative_amplitude"].iloc[0])
        response_amplitude = float(rows["response_relative_amplitude"].iloc[0])
        if (
            driver_amplitude >= MINIMUM_RELATIVE_PHASE_AMPLITUDE
            and response_amplitude >= MINIMUM_RELATIVE_PHASE_AMPLITUDE
        ):
            available.append(pair_map[pair_id])
    if not available:
        return
    width, height = get_figure_size(config, "double_column")
    ncols = min(2, len(available))
    nrows = int(np.ceil(len(available) / ncols))
    portrait_height = height if nrows == 2 else 0.58 * height
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width, portrait_height),
        squeeze=False,
    )
    collection = None
    for index, pair in enumerate(available):
        ax = axes.flat[index]
        rows = profiles[
            (profiles["case_id"] == case_id) & (profiles["pair_id"] == pair.pair_id)
        ]
        collection = _phase_collection(
            ax,
            rows["phase"].to_numpy(dtype=float),
            rows["driver_case_hat"].to_numpy(dtype=float),
            rows["response_case_hat"].to_numpy(dtype=float),
        )
        format_axes(
            ax,
            config,
            xlabel=rf"$\widehat{{{pair.driver_symbol}}}$"
            if index >= (nrows - 1) * ncols
            else None,
            ylabel=rf"$\widehat{{{pair.response_symbol}}}$",
            title=pair.title,
            xlim=(-1.1, 1.1),
            ylim=(-1.1, 1.1),
            grid=False,
            minor_ticks=False,
        )
        ax.axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
        ax.axvline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
    for ax in axes.flat[len(available):]:
        ax.set_visible(False)
    fig.suptitle(get_case_label(config, case_id), y=0.995)
    fig.subplots_adjust(
        left=0.09,
        right=0.88,
        bottom=0.18 if nrows == 1 else 0.12,
        top=0.84 if nrows == 1 else 0.91,
        wspace=0.28,
        hspace=0.36,
    )
    if collection is not None:
        colorbar_ax = fig.add_axes([0.92, 0.16, 0.015, 0.68])
        colorbar = fig.colorbar(collection, cax=colorbar_ax)
        colorbar.set_label(r"$\phi_b$")
        colorbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    _save(fig, output_dir, f"gait_response_phase_portraits_{case_id}", config)


def _plot_correlation_summary(
    config: dict[str, Any],
    correlations: pd.DataFrame,
    case_ids: list[str],
    output_dir: Path,
) -> None:
    if correlations.empty:
        return
    valid = correlations[correlations["correlation_valid"]].copy()
    if valid.empty:
        return
    active_pairs = [
        pair for pair in ALL_PAIRS if pair.pair_id in set(valid["pair_id"])
    ]
    pair_position = {
        pair.pair_id: index for index, pair in enumerate(active_pairs)
    }
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(1, 2, figsize=(width, max(height, 4.6)))
    offsets = np.linspace(-0.16, 0.16, max(1, len(case_ids)))
    for offset, case_id in zip(offsets, case_ids):
        rows = valid[valid["case_id"] == case_id].copy()
        if rows.empty:
            continue
        rows["plot_position"] = rows["pair_id"].map(pair_position)
        kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
        for ax, column in [
            (axes[0], "phase_lag_response_from_driver"),
            (axes[1], "maximum_absolute_correlation"),
        ]:
            ax.plot(
                rows[column],
                rows["plot_position"] + offset,
                linestyle="none",
                color=kwargs["color"],
                marker=kwargs["marker"],
                markersize=kwargs["markersize"],
                markeredgewidth=kwargs["markeredgewidth"],
                label=kwargs["label"],
            )
    axes[0].axvline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
    format_axes(
        axes[0],
        config,
        xlabel=r"$\Delta\phi_{\mathrm{response-driver}}$",
        ylabel=None,
        xlim=(-0.5, 0.5),
        grid=False,
        minor_ticks=False,
    )
    format_axes(
        axes[1],
        config,
        xlabel=r"$|R|_{\max}$",
        ylabel=None,
        xlim=(0.0, 1.0),
        grid=False,
        minor_ticks=False,
    )
    ticks = np.arange(len(active_pairs))
    labels = [pair.title for pair in active_pairs]
    for ax in axes:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.set_ylim(len(active_pairs) - 0.5, -0.5)
    axes[1].legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.13), frameon=False)
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "gait_response_lag_correlation_summary", config)


def _plot_frequency_cycle_correlations(
    config: dict[str, Any],
    cycle_correlations: pd.DataFrame,
    case_ids: list[str],
    output_dir: Path,
) -> None:
    pair_ids = ["qplus_ax", "qminus_az", "dminus_yaw", "qminus_force"]
    pair_map = {pair.pair_id: pair for pair in ALL_PAIRS}
    colors = ["#222222", "#3B6FB6", "#6F3C70", "#B24A3A"]
    for case_id in case_ids:
        if int(get_case(config, case_id).get("prescribed_gait", {}).get("swim_mode", -1)) != 4:
            continue
        rows = cycle_correlations[
            (cycle_correlations["case_id"] == case_id)
            & (cycle_correlations["pair_id"].isin(pair_ids))
        ]
        if rows.empty:
            continue
        width, _ = get_figure_size(config, "one_and_half_column")
        fig, axes = plt.subplots(2, 1, figsize=(width, 3.6), sharex=True)
        for pair_id, color in zip(pair_ids, colors):
            pair_rows = rows[rows["pair_id"] == pair_id].sort_values("cycle_center")
            if pair_rows.empty:
                continue
            label = pair_map[pair_id].title
            axes[0].plot(
                pair_rows["cycle_center"],
                pair_rows["phase_lag_response_from_driver"],
                color=color,
                marker="o",
                label=label,
            )
            axes[1].plot(
                pair_rows["cycle_center"],
                pair_rows["correlation_at_reported_lag"],
                color=color,
                marker="o",
            )
        format_axes(
            axes[0],
            config,
            xlabel=None,
            ylabel=r"$\Delta\phi$",
            ylim=(-0.5, 0.5),
            grid=False,
            minor_ticks=False,
        )
        format_axes(
            axes[1],
            config,
            xlabel=r"$n+1/2$",
            ylabel=r"$R(\Delta\phi)$",
            ylim=(-1.05, 1.05),
            grid=False,
            minor_ticks=False,
        )
        axes[0].axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
        axes[1].axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
        axes[0].legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.32), frameon=False)
        fig.tight_layout(pad=0.55)
        _save(fig, output_dir, f"gait_response_cycle_correlations_{case_id}", config)


def _driver_definition_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "quantity": r"d_te_plus/minus",
                "definition": "0.5*(arc_mean(d_left) +/- arc_mean(d_right))/L",
                "interpretation": "combined/imbalanced signed trailing-edge displacement",
            },
            {
                "quantity": r"v_te_plus/minus",
                "definition": "0.5*(arc_mean(v_left) +/- arc_mean(v_right))",
                "interpretation": "combined/imbalanced signed trailing-edge velocity",
            },
            {
                "quantity": r"q_te_plus/minus",
                "definition": "0.5*(arc_mean(v_left^2) +/- arc_mean(v_right^2))",
                "interpretation": "combined/imbalanced trailing-edge kinematic activity",
            },
        ]
    )


def _latest_shared_chain_cycle(
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
) -> int | None:
    required = [
        ("force_total", "net_lateral_force_signed"),
        ("moment", "yaw_moment_signed"),
        ("kinematics", "yaw_angular_accel_maneuver"),
        ("kinematics", "yaw_rate_maneuver"),
    ]
    cycle_sets: list[set[int]] = []
    for case_id in case_ids:
        for data_key, column in required:
            result = cache.get(case_id, {}).get(data_key)
            if result is None or column not in result.samples.columns:
                return None
            cycle_sets.append(set(result.samples["cycle_index"].astype(int)))
    if not cycle_sets:
        return None
    common = set.intersection(*cycle_sets)
    return max(common) if common else None


def _cause_response_chain_tables(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    trailing_edge: pd.DataFrame,
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    *,
    base_period: float,
) -> tuple[pd.DataFrame, pd.DataFrame, int | None]:
    """Build a normalized five-stage gait-to-yaw chain for one shared cycle."""

    cycle_index = _latest_shared_chain_cycle(cache, case_ids)
    if cycle_index is None:
        return pd.DataFrame(), pd.DataFrame(), None

    profile_rows: list[pd.DataFrame] = []
    lag_rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        force = cache[case_id]["force_total"].samples
        moment = cache[case_id]["moment"].samples
        kinematics = cache[case_id]["kinematics"].samples
        selected = kinematics.loc[
            kinematics["cycle_index"].astype(int) == cycle_index,
            [
                "phase",
                "yaw_angular_accel_maneuver",
                "yaw_rate_maneuver",
            ],
        ].copy()
        selected = selected.merge(
            force.loc[
                force["cycle_index"].astype(int) == cycle_index,
                ["phase", "net_lateral_force_signed"],
            ],
            on="phase",
            how="inner",
        ).merge(
            moment.loc[
                moment["cycle_index"].astype(int) == cycle_index,
                ["phase", "yaw_moment_signed"],
            ],
            on="phase",
            how="inner",
        )
        if selected.empty:
            continue
        selected = selected.sort_values("phase").reset_index(drop=True)
        drivers = compute_gait_driver_samples(
            config,
            mesh,
            trailing_edge,
            case_id,
            [cycle_index],
            selected["phase"].to_numpy(dtype=float),
            base_period=base_period,
        )
        selected = selected.merge(
            drivers[["phase", "q_te_minus"]],
            on="phase",
            how="inner",
        )
        normalized_by_stage: dict[str, np.ndarray] = {}
        for stage_index, (column, symbol) in enumerate(CAUSE_RESPONSE_STAGES):
            normalized, mean, amplitude = center_and_peak_normalize(
                selected[column].to_numpy(dtype=float)
            )
            normalized_by_stage[column] = normalized
            profile_rows.append(
                pd.DataFrame(
                    {
                        "case_id": case_id,
                        "cycle_index": cycle_index,
                        "cycle_center": cycle_index + 0.5,
                        "phase": selected["phase"].to_numpy(dtype=float),
                        "stage_index": stage_index,
                        "quantity": column,
                        "symbol": symbol,
                        "value": selected[column].to_numpy(dtype=float),
                        "cycle_mean": mean,
                        "peak_centered_amplitude": amplitude,
                        "normalized_value": normalized,
                    }
                )
            )

        for pair_index in range(len(CAUSE_RESPONSE_STAGES) - 1):
            driver, driver_symbol = CAUSE_RESPONSE_STAGES[pair_index]
            response, response_symbol = CAUSE_RESPONSE_STAGES[pair_index + 1]
            lag, correlation, absolute = circular_absolute_phase_lag(
                normalized_by_stage[driver],
                normalized_by_stage[response],
            )
            lag_rows.append(
                {
                    "case_id": case_id,
                    "cycle_index": cycle_index,
                    "driver": driver,
                    "driver_symbol": driver_symbol,
                    "response": response,
                    "response_symbol": response_symbol,
                    "phase_lag_response_from_driver": lag,
                    "correlation_at_reported_lag": correlation,
                    "maximum_absolute_correlation": absolute,
                }
            )

    profiles = (
        pd.concat(profile_rows, ignore_index=True)
        if profile_rows
        else pd.DataFrame()
    )
    if profiles.empty:
        return profiles, pd.DataFrame(), cycle_index
    study_scale = profiles.groupby("quantity")[
        "peak_centered_amplitude"
    ].transform("max")
    profiles["relative_amplitude"] = np.divide(
        profiles["peak_centered_amplitude"],
        study_scale,
        out=np.zeros(len(profiles)),
        where=study_scale.to_numpy(dtype=float) > 1.0e-14,
    )
    profiles["normalization_valid"] = (
        profiles["relative_amplitude"] >= MINIMUM_RELATIVE_PHASE_AMPLITUDE
    )
    profiles["normalized_display_value"] = profiles["normalized_value"].where(
        profiles["normalization_valid"],
        0.0,
    )

    lags = pd.DataFrame(lag_rows)
    validity = profiles.groupby(
        ["case_id", "quantity"],
        as_index=False,
    )[["relative_amplitude", "normalization_valid"]].first()
    lags = lags.merge(
        validity.rename(
            columns={
                "quantity": "driver",
                "relative_amplitude": "driver_relative_amplitude",
                "normalization_valid": "driver_valid",
            }
        ),
        on=["case_id", "driver"],
        how="left",
    ).merge(
        validity.rename(
            columns={
                "quantity": "response",
                "relative_amplitude": "response_relative_amplitude",
                "normalization_valid": "response_valid",
            }
        ),
        on=["case_id", "response"],
        how="left",
    )
    lags["correlation_valid"] = lags["driver_valid"] & lags["response_valid"]
    invalid = ~lags["correlation_valid"]
    lags.loc[
        invalid,
        [
            "phase_lag_response_from_driver",
            "correlation_at_reported_lag",
            "maximum_absolute_correlation",
        ],
    ] = np.nan
    return profiles, lags, cycle_index


def _plot_normalized_cause_response_chain(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    trailing_edge: pd.DataFrame,
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    output_dir: Path,
    *,
    base_period: float,
) -> None:
    profiles, lags, cycle_index = _cause_response_chain_tables(
        config,
        mesh,
        trailing_edge,
        cache,
        case_ids,
        base_period=base_period,
    )
    if profiles.empty or cycle_index is None:
        print("  skipped normalized cause-response chain: shared cycle unavailable")
        return

    for table, filename in [
        (profiles, "normalized_cause_response_chain_profiles.csv"),
        (lags, "normalized_cause_response_chain_lags.csv"),
    ]:
        path = output_dir / filename
        table.to_csv(path, index=False)
        print(f"  saved: {path}")

    width, height = get_figure_size(config, "double_column")
    ncols = 2
    nrows = int(np.ceil(len(case_ids) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False)
    offsets = np.arange(len(CAUSE_RESPONSE_STAGES) - 1, -1, -1, dtype=float)
    amplitude = 0.36
    guide_color = get_color(config, "light_gray", "#BDBDBD")
    for panel_index, case_id in enumerate(case_ids):
        ax = axes.flat[panel_index]
        case_rows = profiles[profiles["case_id"] == case_id]
        if case_rows.empty:
            ax.set_visible(False)
            continue
        color = get_case_color(config, case_id)
        kwargs = get_case_plot_kwargs(config, case_id, include_marker=False)
        for offset, (column, _) in zip(offsets, CAUSE_RESPONSE_STAGES):
            rows = case_rows[case_rows["quantity"] == column].sort_values("phase")
            phase, normalized = _periodic_profile(
                rows["phase"],
                rows["normalized_display_value"],
            )
            ax.axhline(offset, color=guide_color, linewidth=0.35, zorder=0)
            ax.plot(
                phase,
                offset + amplitude * normalized,
                color=color,
                linestyle=kwargs["linestyle"],
                linewidth=kwargs["linewidth"],
            )
        format_axes(
            ax,
            config,
            xlabel=r"$\phi_b$" if panel_index >= (nrows - 1) * ncols else None,
            ylabel=None,
            title=rf"$\mathrm{{{get_case_label(config, case_id)}}}$",
            xlim=(0.0, 1.0),
            ylim=(-0.55, offsets[0] + 0.55),
            grid=False,
            minor_ticks=False,
        )
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels([r"$0$", r"$1/4$", r"$1/2$", r"$3/4$", r"$1$"])
        ax.set_yticks(offsets)
        ax.set_yticklabels([rf"${symbol}$" for _, symbol in CAUSE_RESPONSE_STAGES])
    for ax in axes.flat[len(case_ids):]:
        ax.set_visible(False)
    fig.suptitle(rf"$n={cycle_index}$", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), pad=0.55)
    _save(fig, output_dir, "normalized_cause_response_chain", config)


def plot_gait_response_diagnostics(
    config: dict[str, Any],
    cache: dict[str, dict[str, Any]],
    evolution_cache: dict[str, dict[str, Any]],
    geometry_path: str | Path,
    output_dir: str | Path,
    *,
    case_ids: list[str],
    base_period: float,
) -> None:
    """Generate source-faithful gait-to-load and gait-to-response diagnostics."""

    output_dir = Path(output_dir) / "gait_response"
    output_dir.mkdir(parents=True, exist_ok=True)
    mesh = read_fortran_ucd(geometry_path)
    trailing_edge = extract_trailing_edge(mesh)
    profiles, correlations, _ = _profile_and_correlation_tables(
        config,
        mesh,
        trailing_edge,
        cache,
        case_ids,
        base_period=base_period,
    )
    if profiles.empty:
        print("  skipped gait-response diagnostics: no paired phase data")
        return

    _, _, cycle_correlations = _profile_and_correlation_tables(
        config,
        mesh,
        trailing_edge,
        evolution_cache,
        case_ids,
        base_period=base_period,
    )
    evolution_rows: list[pd.DataFrame] = []
    for case_id in case_ids:
        results = evolution_cache.get(case_id, {})
        if not results:
            continue
        all_cycles = sorted(
            {
                int(cycle)
                for result in results.values()
                for cycle in result.samples["cycle_index"].unique()
            }
        )
        phase_sets = [
            result.samples["phase"].to_numpy(dtype=float)
            for result in results.values()
            if not result.samples.empty
        ]
        if not all_cycles or not phase_sets:
            continue
        phases = np.unique(phase_sets[0])
        evolution_rows.append(
            compute_gait_driver_samples(
                config,
                mesh,
                trailing_edge,
                case_id,
                all_cycles,
                phases,
                base_period=base_period,
            )
        )

    for table, filename in [
        (profiles, "gait_response_phase_profiles.csv"),
        (correlations, "gait_response_correlations.csv"),
        (cycle_correlations, "gait_response_cycle_correlations.csv"),
        (_driver_definition_table(), "gait_response_driver_definitions.csv"),
    ]:
        path = output_dir / filename
        table.to_csv(path, index=False)
        print(f"  saved: {path}")
    if evolution_rows:
        driver_path = output_dir / "gait_trailing_edge_driver_samples.csv"
        pd.concat(evolution_rows, ignore_index=True).to_csv(driver_path, index=False)
        print(f"  saved: {driver_path}")

    for case_id in case_ids:
        _plot_profile_set(
            config,
            profiles,
            case_id,
            KINEMATIC_PAIRS,
            output_dir,
            "gait_response_kinematics",
        )
        _plot_profile_set(
            config,
            profiles,
            case_id,
            LOADING_PAIRS,
            output_dir,
            "gait_response_loading",
        )
        _plot_phase_portraits(config, profiles, case_id, output_dir)
    _plot_correlation_summary(config, correlations, case_ids, output_dir)
    _plot_frequency_cycle_correlations(
        config,
        cycle_correlations,
        case_ids,
        output_dir,
    )
    _plot_normalized_cause_response_chain(
        config,
        mesh,
        trailing_edge,
        evolution_cache,
        case_ids,
        output_dir,
        base_period=base_period,
    )


__all__ = [
    "ALL_PAIRS",
    "GaitResponsePair",
    "KINEMATIC_PAIRS",
    "LOADING_PAIRS",
    "CAUSE_RESPONSE_STAGES",
    "center_and_peak_normalize",
    "circular_absolute_phase_lag",
    "compute_gait_driver_samples",
    "plot_gait_response_diagnostics",
]

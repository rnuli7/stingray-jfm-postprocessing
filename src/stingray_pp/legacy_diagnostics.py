"""Publication-style recreations of figures from ``old_post_scripts``.

The legacy scripts are retained as provenance.  This module reproduces their
scientific intent using processed, paper-coordinate data and the shared plot
style.  Obvious legacy indexing errors are not preserved (for example, the
filtered linear-acceleration plots now use Ax, Ay, and Az).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.plotting import (
    apply_plot_style,
    create_figure,
    format_axes,
    format_legend,
    get_case_color,
    get_case_label,
    get_case_plot_kwargs,
    get_color,
    get_figure_size,
    get_style_section,
    save_figure,
)


LEGACY_TRAJECTORY_END_TIME = 1.0
LEGACY_FRAME_STEP_TIME = 0.005
LEGACY_TRAJECTORY_DISPLAY_ASPECT = 0.40
LEGACY_TRAJECTORY_BOX_ASPECT = 3.02
COMPLETED_CYCLE_TOLERANCE = 0.02


def bin_average(
    df: pd.DataFrame,
    y_col: str,
    *,
    x_col: str = "cycle",
    n_bins: int = 200,
    start: float | None = None,
    end: float | None = None,
) -> pd.DataFrame:
    """Return finite, nonempty-bin averages for one signal."""

    if n_bins <= 0:
        raise ValueError("n_bins must be positive.")
    if x_col not in df.columns or y_col not in df.columns or df.empty:
        return pd.DataFrame(columns=[x_col, y_col])

    x = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)

    if start is not None:
        finite &= x >= start
    if end is not None:
        finite &= x <= end

    x = x[finite]
    y = y[finite]

    if x.size == 0:
        return pd.DataFrame(columns=[x_col, y_col])

    lo = float(np.min(x)) if start is None else max(float(start), float(np.min(x)))
    hi = float(np.max(x)) if end is None else min(float(end), float(np.max(x)))

    if not hi > lo:
        return pd.DataFrame({x_col: [float(np.mean(x))], y_col: [float(np.mean(y))]})

    edges = np.linspace(lo, hi, n_bins + 1)
    indices = np.searchsorted(edges, x, side="right") - 1
    indices[x == hi] = n_bins - 1
    valid = (indices >= 0) & (indices < n_bins)

    rows: list[dict[str, float]] = []
    for index in range(n_bins):
        mask = valid & (indices == index)
        if np.any(mask):
            rows.append(
                {
                    x_col: float(np.mean(x[mask])),
                    y_col: float(np.mean(y[mask])),
                }
            )

    return pd.DataFrame(rows, columns=[x_col, y_col])


def completed_cycle_averages(
    df: pd.DataFrame,
    value_cols: list[str],
    *,
    cycle_col: str = "cycle",
    completion_tolerance: float = COMPLETED_CYCLE_TOLERANCE,
) -> pd.DataFrame:
    """Compute time-weighted averages for every completed swimming cycle.

    Values are interpolated to integer cycle boundaries and integrated with
    the trapezoidal rule.  This prevents adaptive time-step density from
    biasing the average.  A small tolerance accommodates output records that
    end just before an exact cycle boundary.
    """

    required = [cycle_col, *value_cols]
    if df.empty or any(col not in df.columns for col in required):
        return pd.DataFrame(
            columns=["cycle_index", "cycle_center", "cycle_start", "cycle_end", *value_cols]
        )
    if completion_tolerance < 0.0:
        raise ValueError("completion_tolerance cannot be negative.")

    work = df[required].apply(pd.to_numeric, errors="coerce")
    work = work.dropna(subset=[cycle_col]).sort_values(cycle_col)
    work = work.groupby(cycle_col, as_index=False).mean(numeric_only=True)
    if work.empty:
        return pd.DataFrame()

    cycle = work[cycle_col].to_numpy(dtype=float)
    first_cycle = max(0, int(np.ceil(float(cycle.min()) - completion_tolerance)))
    end_boundary = int(np.floor(float(cycle.max()) + completion_tolerance))
    if end_boundary <= first_cycle:
        return pd.DataFrame()

    rows: list[dict[str, float | int]] = []
    for cycle_index in range(first_cycle, end_boundary):
        start = float(cycle_index)
        end = start + 1.0
        row: dict[str, float | int] = {
            "cycle_index": cycle_index,
            "cycle_center": start + 0.5,
            "cycle_start": start,
            "cycle_end": end,
        }

        for value_col in value_cols:
            values = work[value_col].to_numpy(dtype=float)
            finite = np.isfinite(cycle) & np.isfinite(values)
            x = cycle[finite]
            y = values[finite]
            if (
                x.size < 2
                or x.min() > start + completion_tolerance
                or x.max() < end - completion_tolerance
            ):
                row[value_col] = np.nan
                continue

            interior = (x > start) & (x < end)
            sample_x = np.concatenate(([start], x[interior], [end]))
            sample_y = np.concatenate(
                (
                    [np.interp(start, x, y)],
                    y[interior],
                    [np.interp(end, x, y)],
                )
            )
            if hasattr(np, "trapezoid"):
                row[value_col] = float(np.trapezoid(sample_y, sample_x))
            else:
                row[value_col] = float(np.trapz(sample_y, sample_x))

        rows.append(row)

    return pd.DataFrame(rows)


def completed_cycle_yaw_metrics(
    df: pd.DataFrame,
    *,
    time_period: float,
    cycle_col: str = "cycle",
    yaw_rate_col: str = "yaw_rate_maneuver",
    completion_tolerance: float = COMPLETED_CYCLE_TOLERANCE,
) -> pd.DataFrame:
    """Return time-weighted yaw-rate statistics for completed cycles.

    The maneuver-aligned cycle mean measures net turning rate, while the RMS
    of the mean-removed rate measures the strength of within-cycle yaw
    oscillations.  Integrating the mean rate over each period gives the yaw
    increment, whose cumulative sum is the heading change relative to the
    first retained cycle boundary.
    """

    output_cols = [
        "cycle_index",
        "cycle_center",
        "cycle_start",
        "cycle_end",
        "yaw_rate_mean",
        "yaw_rate_fluctuation_rms",
        "yaw_increment",
        "yaw_increment_deg",
        "yaw_angle_cumulative",
        "yaw_angle_cumulative_deg",
    ]
    if time_period <= 0.0:
        raise ValueError("time_period must be positive.")
    if df.empty or cycle_col not in df.columns or yaw_rate_col not in df.columns:
        return pd.DataFrame(columns=output_cols)

    averages = completed_cycle_averages(
        df,
        [yaw_rate_col],
        cycle_col=cycle_col,
        completion_tolerance=completion_tolerance,
    )
    if averages.empty:
        return pd.DataFrame(columns=output_cols)

    work = df[[cycle_col, yaw_rate_col]].apply(pd.to_numeric, errors="coerce")
    work = work.dropna(subset=[cycle_col]).sort_values(cycle_col)
    work = work.groupby(cycle_col, as_index=False).mean(numeric_only=True)
    cycle = work[cycle_col].to_numpy(dtype=float)
    yaw_rate = work[yaw_rate_col].to_numpy(dtype=float)

    fluctuation_rms: list[float] = []
    for row in averages.itertuples(index=False):
        start = float(row.cycle_start)
        end = float(row.cycle_end)
        mean_rate = float(getattr(row, yaw_rate_col))
        finite = np.isfinite(cycle) & np.isfinite(yaw_rate)
        x = cycle[finite]
        y = yaw_rate[finite]
        if (
            x.size < 2
            or not np.isfinite(mean_rate)
            or x.min() > start + completion_tolerance
            or x.max() < end - completion_tolerance
        ):
            fluctuation_rms.append(np.nan)
            continue

        interior = (x > start) & (x < end)
        sample_x = np.concatenate(([start], x[interior], [end]))
        sample_y = np.concatenate(
            (
                [np.interp(start, x, y)],
                y[interior],
                [np.interp(end, x, y)],
            )
        )
        squared_fluctuation = (sample_y - mean_rate) ** 2
        if hasattr(np, "trapezoid"):
            variance = float(np.trapezoid(squared_fluctuation, sample_x))
        else:
            variance = float(np.trapz(squared_fluctuation, sample_x))
        fluctuation_rms.append(np.sqrt(max(0.0, variance)))

    result = averages.rename(columns={yaw_rate_col: "yaw_rate_mean"}).copy()
    result["yaw_rate_fluctuation_rms"] = fluctuation_rms
    result["yaw_increment"] = time_period * result["yaw_rate_mean"]
    result["yaw_increment_deg"] = np.rad2deg(result["yaw_increment"])
    result["yaw_angle_cumulative"] = result["yaw_increment"].cumsum()
    result["yaw_angle_cumulative_deg"] = np.rad2deg(
        result["yaw_angle_cumulative"]
    )
    return result[output_cols]


def last_common_completed_cycle(
    dataframes: Iterable[pd.DataFrame],
) -> int:
    """Return the final completed cycle index shared by all dataframes."""

    common: set[int] | None = None
    for df in dataframes:
        averages = completed_cycle_averages(df, [])
        available = set(averages.get("cycle_index", pd.Series(dtype=int)).astype(int))
        common = available if common is None else common & available

    if not common:
        raise ValueError("No completed cycle is common to all selected data.")

    return max(common)


def completed_cycle_magnitude_averages(
    df: pd.DataFrame,
    value_col: str,
    *,
    cycle_col: str = "cycle",
) -> pd.DataFrame:
    """Return completed-cycle averages of an instantaneous magnitude."""

    if df.empty or cycle_col not in df.columns or value_col not in df.columns:
        return pd.DataFrame()

    work = df[[cycle_col, value_col]].copy()
    work[value_col] = np.abs(pd.to_numeric(work[value_col], errors="coerce"))
    return completed_cycle_averages(
        work,
        [value_col],
        cycle_col=cycle_col,
    )


def normalized_window_means(
    data_by_case: dict[str, pd.DataFrame],
    value_col: str,
    reference_case_id: str,
    *,
    start_cycle: float,
    end_cycle: float,
) -> dict[str, float]:
    """Return case means as percentages of a reference-case mean."""

    means: dict[str, float] = {}
    for case_id, df in data_by_case.items():
        if df.empty or "cycle" not in df.columns or value_col not in df.columns:
            continue
        mask = (df["cycle"] >= start_cycle) & (df["cycle"] <= end_cycle)
        values = pd.to_numeric(df.loc[mask, value_col], errors="coerce")
        values = values[np.isfinite(values)]
        if not values.empty:
            means[case_id] = float(values.mean())

    if reference_case_id not in means:
        raise ValueError(
            f"Reference case '{reference_case_id}' has no data in the selected window."
        )

    reference = means[reference_case_id]
    if not np.isfinite(reference) or np.isclose(reference, 0.0):
        raise ValueError("Reference-case mean is zero or non-finite.")

    return {case_id: 100.0 * value / reference for case_id, value in means.items()}


def sample_trajectory(
    df: pd.DataFrame,
    sample_cycles: Iterable[float],
    *,
    lateral_col: str = "lateral_displacement_maneuver",
    forward_col: str = "forward_displacement",
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate lateral and forward displacement at requested cycles."""

    required = ["cycle", lateral_col, forward_col]
    if df.empty or any(col not in df.columns for col in required):
        return np.array([], dtype=float), np.array([], dtype=float)

    work = df[required].apply(pd.to_numeric, errors="coerce").dropna()
    work = work.sort_values("cycle").drop_duplicates("cycle", keep="last")
    if work.empty:
        return np.array([], dtype=float), np.array([], dtype=float)

    requested = np.asarray(list(sample_cycles), dtype=float)
    requested = requested[np.isfinite(requested)]
    requested = requested[requested <= float(work["cycle"].max())]
    if requested.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    # Legacy frame sequences begin at t/T=0 while the first saved simulation
    # record is usually at one time step. Hold that first state back to zero.
    requested = np.maximum(requested, float(work["cycle"].min()))

    cycles = work["cycle"].to_numpy(dtype=float)
    lateral = np.interp(requested, cycles, work[lateral_col].to_numpy(dtype=float))
    forward = np.interp(requested, cycles, work[forward_col].to_numpy(dtype=float))
    return lateral, forward


def _case_data(
    bundles: dict[str, dict[str, pd.DataFrame]],
    data_key: str,
    required_cols: Iterable[str],
) -> dict[str, pd.DataFrame]:
    required = list(required_cols)
    return {
        case_id: bundle[data_key]
        for case_id, bundle in bundles.items()
        if data_key in bundle
        and bundle[data_key] is not None
        and not bundle[data_key].empty
        and all(col in bundle[data_key].columns for col in required)
    }


def _save_static(
    fig: plt.Figure,
    output_path: Path,
    config: dict[str, Any],
) -> None:
    for path in save_figure(fig, output_path, config, close=True):
        print(f"  saved: {path}")


def _plot_overlay(
    config: dict[str, Any],
    data_by_case: dict[str, pd.DataFrame],
    *,
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    binned: bool = False,
    n_bins: int = 200,
    start: float | None = None,
    end: float | None = None,
    include_markers: bool = False,
) -> bool:
    fig, ax = create_figure(config, size_key="single_column")
    plotted = False

    for case_id, df in data_by_case.items():
        work = (
            bin_average(
                df,
                y_col,
                x_col=x_col,
                n_bins=n_bins,
                start=start,
                end=end,
            )
            if binned
            else df
        )
        if work.empty or x_col not in work.columns or y_col not in work.columns:
            continue

        if not binned and (start is not None or end is not None):
            mask = pd.Series(True, index=work.index)
            if start is not None:
                mask &= work[x_col] >= start
            if end is not None:
                mask &= work[x_col] <= end
            work = work.loc[mask]

        if work.empty:
            continue

        kwargs = get_case_plot_kwargs(
            config,
            case_id,
            include_marker=include_markers,
        )
        if include_markers:
            kwargs["markevery"] = max(1, len(work) // 12)
        ax.plot(work[x_col], work[y_col], **kwargs)
        plotted = True

    if not plotted:
        plt.close(fig)
        return False

    xlim = (0.0, end)
    format_axes(
        ax,
        config,
        xlabel=xlabel,
        ylabel=ylabel,
        xlim=xlim,
    )
    format_legend(ax, config, loc="best")
    _save_static(fig, output_path, config)
    return True


def _plot_force_contribution_bars(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
) -> None:
    specs = [
        ("Fx", r"$F_x$", "force_x_fin_contributions"),
        ("Fy", r"$F_y$", "force_y_fin_contributions"),
        ("Fz", r"$F_z$", "force_z_fin_contributions"),
    ]
    right_color = get_color(config, "fin_right", "#0072B2")
    left_color = get_color(config, "fin_left", "#009E73")

    force_frames = [
        bundle[key]
        for bundle in bundles.values()
        for key in ("force_total", "force_right_pec", "force_left_pec")
        if key in bundle and bundle[key] is not None and not bundle[key].empty
    ]
    try:
        common_cycle = last_common_completed_cycle(force_frames)
    except ValueError as exc:
        print(f"  skipped force contribution bars: {exc}")
        return

    for value_col, xlabel, filename in specs:
        rows = []
        for case_id, bundle in bundles.items():
            sources = {}
            for source, key in (
                ("total", "force_total"),
                ("right", "force_right_pec"),
                ("left", "force_left_pec"),
            ):
                df = bundle.get(key, pd.DataFrame())
                if not df.empty and value_col in df.columns:
                    averaged = completed_cycle_averages(df, [value_col])
                    selected = averaged[averaged["cycle_index"] == common_cycle]
                    if not selected.empty:
                        sources[source] = float(selected[value_col].iloc[0])
            if len(sources) == 3:
                rows.append(
                    (
                        case_id,
                        sources["total"],
                        sources["right"],
                        sources["left"],
                    )
                )

        if not rows:
            continue

        fig, ax = create_figure(config, size_key="one_and_half_column")
        y = np.arange(len(rows), dtype=float)
        height = 0.22
        totals = np.asarray([row[1] for row in rows])
        rights = np.asarray([row[2] for row in rows])
        lefts = np.asarray([row[3] for row in rows])

        ax.barh(
            y + height,
            totals,
            height=height,
            facecolor="none",
            edgecolor="black",
            linewidth=0.6,
            label=r"Total swimmer",
        )
        ax.barh(
            y,
            rights,
            height=height,
            color=right_color,
            label=r"Right pectoral fin",
        )
        ax.barh(
            y - height,
            lefts,
            height=height,
            color=left_color,
            label=r"Left pectoral fin",
        )
        ax.axvline(0.0, color="black", linewidth=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels([get_case_label(config, row[0]) for row in rows])
        ax.text(
            0.98,
            0.04,
            rf"${common_cycle}\leq t/T<{common_cycle + 1}$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
        )
        format_axes(ax, config, xlabel=xlabel, ylabel=None)
        format_legend(ax, config, loc="best")
        _save_static(fig, output_dir / filename, config)


def _plot_amplitude_fin_history(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
) -> None:
    amplitude_cases = [case_id for case_id in bundles if case_id.endswith("_amp")]
    if not amplitude_cases:
        return

    case_id = amplitude_cases[0]
    bundle = bundles[case_id]
    right = bundle.get("force_right_pec", pd.DataFrame())
    left = bundle.get("force_left_pec", pd.DataFrame())
    if right.empty or left.empty:
        return

    value_col = "thrust_total"
    if value_col not in right.columns or value_col not in left.columns:
        return

    try:
        last_cycle = last_common_completed_cycle([right, left])
    except ValueError as exc:
        print(f"  skipped amplitude fin thrust: {exc}")
        return

    start = float(last_cycle)
    end = start + 1.0
    fig, ax = create_figure(config, size_key="single_column")
    for df, label, color_key in (
        (right, r"$\mathrm{R}$", "fin_right"),
        (left, r"$\mathrm{L}$", "fin_left"),
    ):
        mask = (df["cycle"] >= start) & (df["cycle"] < end)
        ax.plot(
            df.loc[mask, "cycle"],
            df.loc[mask, value_col],
            color=get_color(config, color_key),
            linewidth=0.6,
            label=label,
        )

    format_axes(
        ax,
        config,
        xlabel=r"$t/T$",
        ylabel=r"$T_{\mathrm{pec}}$",
        xlim=(start, end),
    )
    format_legend(ax, config, loc="best")
    _save_static(fig, output_dir / "amplitude_fin_thrust_last_full_cycle", config)


def _plot_fin_cycle_evolution(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    *,
    data_keys: tuple[str, str, str],
    value_col: str,
    panel_labels: tuple[str, str, str, str],
    ylabel: str,
    output_path: Path,
    imbalance_mode: str = "signed_difference",
    imbalance_ylabel: str | None = None,
) -> None:
    """Plot fin-resolved cycle averages and a selected imbalance measure."""

    valid_imbalance_modes = {"signed_difference", "mean_absolute_difference"}
    if imbalance_mode not in valid_imbalance_modes:
        raise ValueError(
            f"Unknown imbalance_mode='{imbalance_mode}'. "
            f"Expected one of {sorted(valid_imbalance_modes)}."
        )

    apply_plot_style(config)
    width, height = get_figure_size(config, "double_column")
    fig, axes_array = plt.subplots(
        2,
        2,
        figsize=(width, 1.05 * height),
        sharex=True,
    )
    axes = list(axes_array.flat)
    plotted = False

    for case_id, bundle in bundles.items():
        source_frames = [bundle.get(key, pd.DataFrame()) for key in data_keys]
        source_averages: list[pd.DataFrame] = []
        for df in source_frames:
            source_averages.append(completed_cycle_averages(df, [value_col]))

        kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
        kwargs["markevery"] = 1
        for ax, averaged in zip(axes[:3], source_averages):
            if averaged.empty or value_col not in averaged.columns:
                continue
            ax.plot(averaged["cycle_center"], averaged[value_col], **kwargs)
            plotted = True

        if imbalance_mode == "mean_absolute_difference":
            right, left = [
                completed_cycle_magnitude_averages(df, value_col)
                for df in source_frames[1:3]
            ]
        else:
            right, left = source_averages[1:3]

        if not right.empty and not left.empty:
            imbalance = right[["cycle_index", "cycle_center", value_col]].merge(
                left[["cycle_index", value_col]],
                on="cycle_index",
                suffixes=("_right", "_left"),
            )
            if not imbalance.empty:
                no_label = dict(kwargs)
                no_label["label"] = "_nolegend_"
                axes[3].plot(
                    imbalance["cycle_center"],
                    imbalance[f"{value_col}_right"]
                    - imbalance[f"{value_col}_left"],
                    **no_label,
                )

    if not plotted:
        plt.close(fig)
        return

    for index, (ax, panel_label) in enumerate(zip(axes, panel_labels)):
        ax.axhline(0.0, color="black", linewidth=0.4)
        format_axes(
            ax,
            config,
            xlabel=r"$t/T$" if index >= 2 else None,
            ylabel=(imbalance_ylabel or ylabel) if index == 3 else ylabel,
            title=panel_label,
            xlim=(0.0, None),
        )
    handles, labels = axes[0].get_legend_handles_labels()
    legend_style = get_style_section(config, "legend")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=min(4, len(labels)),
        frameon=legend_style.get("frameon", False),
        handlelength=legend_style.get("handlelength", 2.0),
        columnspacing=legend_style.get("columnspacing", 0.8),
    )
    fig.subplots_adjust(top=0.85, hspace=0.32, wspace=0.27)
    _save_static(fig, output_path, config)


def _cycle_average_data_by_case(
    data_by_case: dict[str, pd.DataFrame],
    value_col: str,
) -> dict[str, pd.DataFrame]:
    """Return nonempty completed-cycle averages for each case."""

    averaged_by_case = {}
    for case_id, df in data_by_case.items():
        averaged = completed_cycle_averages(df, [value_col])
        if not averaged.empty and averaged[value_col].notna().any():
            averaged_by_case[case_id] = averaged
    return averaged_by_case


def _plot_filtered_kinematics(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
) -> None:
    kinematics = _case_data(bundles, "kinematics", ["cycle"])
    if not kinematics:
        return

    unique_specs = [
        ("U_vertical", r"$V~(L~\mathrm{s}^{-1})$", "velocity_vertical"),
        ("roll_rate", r"$\omega_x~(\mathrm{s}^{-1})$", "angular_velocity_roll"),
        ("curvature_signed_xz", r"$\kappa~(L^{-1})$", "curvature_filtered"),
    ]
    for col, ylabel, filename in unique_specs:
        _plot_overlay(
            config,
            kinematics,
            x_col="cycle",
            y_col=col,
            xlabel=r"$t/T$",
            ylabel=ylabel,
            output_path=output_dir / filename,
            binned=(col == "curvature_signed_xz"),
            n_bins=200,
        )

    acceleration_specs = [
        ("A_forward", r"$a_x~(L~\mathrm{s}^{-2})$", "filtered_acceleration_x"),
        ("A_vertical", r"$a_y~(L~\mathrm{s}^{-2})$", "filtered_acceleration_y"),
        (
            "A_lateral_maneuver",
            r"$a_z~(L~\mathrm{s}^{-2})$",
            "filtered_acceleration_z",
        ),
    ]
    for col, ylabel, filename in acceleration_specs:
        _plot_overlay(
            config,
            kinematics,
            x_col="cycle",
            y_col=col,
            xlabel=r"$t/T$",
            ylabel=ylabel,
            output_path=output_dir / filename,
            binned=True,
            n_bins=200,
        )


def _plot_yaw_cycle_variation(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
    time_period: float,
) -> None:
    """Plot net, oscillatory, and accumulated yaw over completed cycles."""

    kinematics = _case_data(
        bundles,
        "kinematics",
        ["cycle", "yaw_rate_maneuver"],
    )
    if not kinematics:
        return

    metrics_by_case: dict[str, pd.DataFrame] = {}
    table_rows: list[pd.DataFrame] = []
    for case_id, df in kinematics.items():
        metrics = completed_cycle_yaw_metrics(df, time_period=time_period)
        if metrics.empty:
            continue
        metrics_by_case[case_id] = metrics
        table = metrics.copy()
        table.insert(0, "case_id", case_id)
        table_rows.append(table)

    if not metrics_by_case:
        return

    apply_plot_style(config)
    width, _ = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.45))

    for case_id, metrics in metrics_by_case.items():
        kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
        kwargs["markevery"] = 1
        axes[0].plot(
            metrics["cycle_center"],
            metrics["yaw_rate_mean"],
            **kwargs,
        )

        no_label = dict(kwargs)
        no_label["label"] = "_nolegend_"
        axes[1].plot(
            metrics["cycle_center"],
            metrics["yaw_rate_fluctuation_rms"],
            **no_label,
        )

        boundary_cycle = np.concatenate(
            ([metrics["cycle_start"].iloc[0]], metrics["cycle_end"].to_numpy())
        )
        accumulated_angle = np.concatenate(
            ([0.0], metrics["yaw_angle_cumulative_deg"].to_numpy())
        )
        axes[2].plot(boundary_cycle, accumulated_angle, **no_label)

    specifications = [
        (
            r"$(a)\;\langle\omega_y^+\rangle_{T,n}$",
            r"$\langle\omega_y^+\rangle_{T,n}~(\mathrm{s}^{-1})$",
        ),
        (
            r"$(b)\;\omega_{y,\mathrm{rms},n}'$",
            r"$\omega_{y,\mathrm{rms},n}'~(\mathrm{s}^{-1})$",
        ),
        (
            r"$(c)\;\psi^+(nT)-\psi^+(n_0T)$",
            r"$\Delta\psi^+~(\mathrm{deg})$",
        ),
    ]
    for ax, (title, ylabel) in zip(axes, specifications):
        ax.axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
        format_axes(
            ax,
            config,
            xlabel=r"$t/T$",
            ylabel=ylabel,
            title=title,
            xlim=(0.0, None),
            grid=False,
            minor_ticks=False,
        )

    format_legend(axes[0], config, loc="best", ncol=2)
    fig.tight_layout(pad=0.55, w_pad=0.7)
    _save_static(fig, output_dir / "yaw_cycle_variation", config)

    if table_rows:
        table_path = output_dir / "yaw_cycle_metrics.csv"
        pd.concat(table_rows, ignore_index=True).to_csv(table_path, index=False)
        print(f"  saved: {table_path}")


def _plot_duplicate_histories(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
) -> None:
    specs = [
        ("force_total", "Fx", r"$F_x$", "force_total_Fx_legacy"),
        ("moment", "My", r"$M_y$", "moment_My_legacy"),
        (
            "kinematics",
            "U_forward",
            r"$U~(L~\mathrm{s}^{-1})$",
            "velocity_forward_legacy",
        ),
        (
            "kinematics",
            "U_lateral_maneuver",
            r"$W~(L~\mathrm{s}^{-1})$",
            "velocity_lateral_legacy",
        ),
        (
            "kinematics",
            "yaw_rate_maneuver",
            r"$\omega_y~(\mathrm{s}^{-1})$",
            "angular_velocity_yaw_legacy",
        ),
    ]
    for data_key, col, ylabel, filename in specs:
        data = _case_data(bundles, data_key, ["cycle", col])
        _plot_overlay(
            config,
            data,
            x_col="cycle",
            y_col=col,
            xlabel=r"$t/T$",
            ylabel=ylabel,
            output_path=output_dir / filename,
        )

    force = _case_data(bundles, "force_total", ["iteration", "time"])
    _plot_overlay(
        config,
        force,
        x_col="time",
        y_col="time",
        xlabel=r"$t$",
        ylabel=r"$t$",
        output_path=output_dir / "force_time_identity_legacy",
    )
    _plot_overlay(
        config,
        force,
        x_col="iteration",
        y_col="time",
        xlabel=r"$N$",
        ylabel=r"$t$",
        output_path=output_dir / "force_time_vs_iteration_legacy",
    )


def _trajectory_sample_cycles(
    data_by_case: dict[str, pd.DataFrame],
    time_period: float,
    sample_step_time: float = 0.02,
    end_time: float = LEGACY_TRAJECTORY_END_TIME,
) -> np.ndarray:
    maxima = [float(df["cycle"].max()) for df in data_by_case.values() if not df.empty]
    if not maxima:
        return np.array([], dtype=float)
    end_cycle = min(end_time / time_period, min(maxima))
    step_cycle = sample_step_time / time_period
    return np.arange(0.0, end_cycle + 0.5 * step_cycle, step_cycle)


def trajectory_sample_cycles_by_case(
    data_by_case: dict[str, pd.DataFrame],
    time_period: float,
    sample_step_time: float = 0.02,
) -> dict[str, np.ndarray]:
    """Return trajectory samples through each case's retained endpoint."""

    if time_period <= 0.0:
        raise ValueError("time_period must be positive.")
    if sample_step_time <= 0.0:
        raise ValueError("sample_step_time must be positive.")

    step_cycle = sample_step_time / time_period
    samples_by_case: dict[str, np.ndarray] = {}
    for case_id, df in data_by_case.items():
        if df.empty or "cycle" not in df.columns:
            continue
        cycles = pd.to_numeric(df["cycle"], errors="coerce").to_numpy(dtype=float)
        cycles = cycles[np.isfinite(cycles)]
        if cycles.size == 0:
            continue

        end_cycle = float(np.max(cycles))
        samples = np.arange(0.0, end_cycle, step_cycle)
        if samples.size == 0 or not np.isclose(samples[-1], end_cycle):
            samples = np.append(samples, end_cycle)
        samples_by_case[case_id] = samples

    return samples_by_case


def _draw_arrow_trajectory(
    ax: plt.Axes,
    config: dict[str, Any],
    kinematics: dict[str, pd.DataFrame],
    sample_cycles: np.ndarray | dict[str, np.ndarray],
    *,
    add_legend_handles: bool,
    box_aspect: float | None = None,
) -> bool:
    """Draw the shared sampled-arrow trajectory representation."""

    plotted = False
    for case_id, df in kinematics.items():
        case_sample_cycles = (
            sample_cycles.get(case_id, np.array([], dtype=float))
            if isinstance(sample_cycles, dict)
            else sample_cycles
        )
        lateral, forward = sample_trajectory(df, case_sample_cycles)
        if lateral.size < 2:
            continue

        color = get_case_color(config, case_id)
        ax.quiver(
            lateral[:-1],
            forward[:-1],
            0.9 * np.diff(lateral),
            0.9 * np.diff(forward),
            color=color,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            width=0.004,
            headwidth=4.0,
            headlength=5.0,
            headaxislength=4.0,
        )
        if add_legend_handles:
            ax.plot([], [], color=color, label=get_case_label(config, case_id))
        ax.plot(
            lateral[-1],
            forward[-1],
            marker="o",
            markersize=2.8,
            color=color,
            linestyle="none",
        )
        plotted = True

    if plotted:
        ax.plot(
            0.0,
            0.0,
            marker="^",
            markersize=4.0,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.6,
            linestyle="none",
        )
        if box_aspect is None:
            ax.set_aspect(LEGACY_TRAJECTORY_DISPLAY_ASPECT, adjustable="box")
        else:
            ax.set_aspect("auto")
            ax.set_box_aspect(box_aspect)

    return plotted


def _plot_arrow_trajectory(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
    time_period: float,
) -> None:
    kinematics = _case_data(
        bundles,
        "kinematics",
        ["cycle", "lateral_displacement_maneuver", "forward_displacement"],
    )
    sample_cycles = trajectory_sample_cycles_by_case(kinematics, time_period)
    if not sample_cycles:
        return

    fig, ax = create_figure(config, size_key="square")
    plotted = _draw_arrow_trajectory(
        ax,
        config,
        kinematics,
        sample_cycles,
        add_legend_handles=True,
    )
    if not plotted:
        plt.close(fig)
        return

    format_axes(
        ax,
        config,
        xlabel=r"$z-z_0$",
        ylabel=r"$x-x_0$",
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.03, 1.0),
        frameon=False,
        borderaxespad=0.0,
    )
    _save_static(fig, output_dir / "trajectory_displacement_arrows", config)


def _plot_combined_kinematics(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
    time_period: float,
) -> None:
    kinematics = _case_data(
        bundles,
        "kinematics",
        [
            "cycle",
            "lateral_displacement_maneuver",
            "forward_displacement",
            "U_forward",
            "U_lateral_maneuver",
        ],
    )
    sample_cycles = trajectory_sample_cycles_by_case(kinematics, time_period)
    if not sample_cycles:
        return

    apply_plot_style(config)
    width, height = get_figure_size(config, "double_column")
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(0.85, 1.15),
        hspace=0.28,
        wspace=0.30,
    )
    ax_trajectory = fig.add_subplot(grid[:, 0])
    ax_forward = fig.add_subplot(grid[0, 1])
    ax_lateral = fig.add_subplot(grid[1, 1], sharex=ax_forward)

    _draw_arrow_trajectory(
        ax_trajectory,
        config,
        kinematics,
        sample_cycles,
        add_legend_handles=False,
        box_aspect=LEGACY_TRAJECTORY_BOX_ASPECT,
    )
    for case_id, df in kinematics.items():
        kwargs = get_case_plot_kwargs(config, case_id)
        ax_forward.plot(df["cycle"], df["U_forward"], **kwargs)
        no_label = dict(kwargs)
        no_label["label"] = "_nolegend_"
        ax_lateral.plot(df["cycle"], df["U_lateral_maneuver"], **no_label)

    format_axes(
        ax_trajectory,
        config,
        xlabel=r"$z-z_0$",
        ylabel=r"$x-x_0$",
        title=r"$(a)\;(z-z_0,\;x-x_0)$",
    )
    format_axes(
        ax_forward,
        config,
        xlabel=None,
        ylabel=r"$U~(L~\mathrm{s}^{-1})$",
        title=r"$(b)\;U$",
        xlim=(0.0, None),
    )
    ax_forward.tick_params(axis="x", labelbottom=False)
    format_axes(
        ax_lateral,
        config,
        xlabel=r"$t/T$",
        ylabel=r"$W~(L~\mathrm{s}^{-1})$",
        title=r"$(c)\;W$",
        xlim=(0.0, None),
    )
    format_legend(ax_forward, config, loc="best")
    _save_static(fig, output_dir / "trajectory_velocity_comparison", config)


def _plot_power_figures(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
    reference_case_id: str,
) -> None:
    power = _case_data(bundles, "power_total", ["cycle", "P_input"])
    if not power:
        return

    _plot_overlay(
        config,
        power,
        x_col="cycle",
        y_col="P_input",
        xlabel=r"$t/T$",
        ylabel=r"$P_{\mathrm{in}}$",
        output_path=output_dir / "power_history_binned",
        binned=True,
        n_bins=200,
    )

    cycle_power = _cycle_average_data_by_case(power, "P_input")
    _plot_overlay(
        config,
        cycle_power,
        x_col="cycle_center",
        y_col="P_input",
        xlabel=r"$t/T$",
        ylabel=r"$\langle P_{\mathrm{in}}\rangle_T$",
        output_path=output_dir / "power_comp",
        include_markers=True,
    )

    _plot_fin_cycle_evolution(
        config,
        bundles,
        data_keys=("power_total", "power_right_pec", "power_left_pec"),
        value_col="P_input",
        panel_labels=(
            r"$(a)\;\langle P_{\mathrm{in}}\rangle_T$",
            r"$(b)\;\langle P_{\mathrm{in},\mathrm{R}}\rangle_T$",
            r"$(c)\;\langle P_{\mathrm{in},\mathrm{L}}\rangle_T$",
            r"$(d)\;\Delta\langle P_{\mathrm{in}}\rangle_T$",
        ),
        ylabel=r"$\langle P_{\mathrm{in}}\rangle_T$",
        imbalance_ylabel=r"$\Delta\langle P_{\mathrm{in}}\rangle_T$",
        output_path=output_dir / "power_fin_cycle_averages",
    )

    try:
        common_cycle = last_common_completed_cycle(power.values())
    except ValueError as exc:
        print(f"  skipped power comparison bar plot: {exc}")
        return

    means = {
        case_id: float(
            averaged.loc[
                averaged["cycle_index"] == common_cycle,
                "P_input",
            ].iloc[0]
        )
        for case_id, averaged in cycle_power.items()
        if np.any(averaged["cycle_index"] == common_cycle)
    }
    if reference_case_id not in means or np.isclose(means[reference_case_id], 0.0):
        print("  skipped power comparison bar plot: invalid reference-case power")
        return
    normalized = {
        case_id: 100.0 * value / means[reference_case_id]
        for case_id, value in means.items()
    }

    case_ids = [case_id for case_id in bundles if case_id in normalized]
    x = np.arange(len(case_ids))
    values = np.asarray([normalized[case_id] for case_id in case_ids])
    colors = [get_case_color(config, case_id) for case_id in case_ids]

    fig, ax = create_figure(config, size_key="single_column")
    bars = ax.bar(x, values, width=0.62, color=colors)
    ax.axhline(100.0, color="black", linewidth=0.5, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([get_case_label(config, case_id) for case_id in case_ids])
    dark_text_cases = {
        case_id
        for case_id in case_ids
        if case_id == reference_case_id or case_id.endswith("_amp")
    }
    for case_id, bar, value in zip(case_ids, bars, values):
        ax.annotate(
            rf"${value:.1f}\%$",
            (bar.get_x() + 0.5 * bar.get_width(), bar.get_height() - 2.0),
            ha="center",
            va="top",
            color="black" if case_id in dark_text_cases else "white",
            fontsize=6.5,
        )
    upper = max(110.0, 1.12 * float(np.max(values)))
    format_axes(
        ax,
        config,
        xlabel=None,
        ylabel=(
            r"$\langle P_{\mathrm{in}}\rangle_T/"
            r"\langle P_{\mathrm{in}}\rangle_{T,\mathrm{inline}}~(\%)$"
        ),
        ylim=(0.0, upper),
    )
    ax.text(
        0.02,
        0.96,
        rf"${common_cycle}\leq t/T<{common_cycle + 1}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )
    _save_static(fig, output_dir / "power_comp_last_common_cycle", config)


def plot_legacy_static_diagnostics(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
    *,
    reference_case_id: str,
    time_period: float,
) -> None:
    """Recreate the static figure set from ``old_post_scripts``."""

    root = output_dir / "legacy_recreated"
    force_dir = root / "force"
    kine_dir = root / "kinematics"
    trajectory_dir = root / "trajectory"
    power_dir = root / "power"
    duplicates_dir = root / "duplicates"
    for path in (force_dir, kine_dir, trajectory_dir, power_dir, duplicates_dir):
        path.mkdir(parents=True, exist_ok=True)

    print("")
    print("Plotting legacy-script recreations")
    _plot_force_contribution_bars(config, bundles, force_dir)
    for value_col, ylabel, imbalance_ylabel, filename in (
        (
            "Fx",
            r"$\langle F_x\rangle_T$",
            r"$\Delta\langle F_x\rangle_T$",
            "force_x_fin_cycle_averages",
        ),
        (
            "Fy",
            r"$\langle F_y\rangle_T$",
            r"$\Delta\langle F_y\rangle_T$",
            "force_y_fin_cycle_averages",
        ),
        (
            "Fz",
            r"$\langle F_z\rangle_T$",
            r"$\Delta\langle |F_z|\rangle_T$",
            "force_z_fin_cycle_averages",
        ),
    ):
        lateral_force = value_col == "Fz"
        axis_symbol = value_col[-1].lower()
        _plot_fin_cycle_evolution(
            config,
            bundles,
            data_keys=("force_total", "force_right_pec", "force_left_pec"),
            value_col=value_col,
            panel_labels=(
                rf"$(a)\;\langle F_{axis_symbol}\rangle_T$",
                rf"$(b)\;\langle F_{{{axis_symbol},\mathrm{{R}}}}\rangle_T$",
                rf"$(c)\;\langle F_{{{axis_symbol},\mathrm{{L}}}}\rangle_T$",
                (
                    r"$(d)\;\Delta\langle |F_z|\rangle_T$"
                    if lateral_force
                    else rf"$(d)\;\Delta\langle F_{axis_symbol}\rangle_T$"
                ),
            ),
            ylabel=ylabel,
            imbalance_mode=(
                "mean_absolute_difference"
                if lateral_force
                else "signed_difference"
            ),
            imbalance_ylabel=imbalance_ylabel,
            output_path=force_dir / filename,
        )
    _plot_amplitude_fin_history(config, bundles, force_dir)
    _plot_filtered_kinematics(config, bundles, kine_dir)
    _plot_yaw_cycle_variation(config, bundles, kine_dir, time_period)
    _plot_arrow_trajectory(config, bundles, trajectory_dir, time_period)
    _plot_combined_kinematics(config, bundles, trajectory_dir, time_period)
    _plot_power_figures(config, bundles, power_dir, reference_case_id)
    _plot_duplicate_histories(config, bundles, duplicates_dir)


def _frame_times(
    kinematics: dict[str, pd.DataFrame],
    *,
    time_period: float,
    frame_step_time: float,
    frame_end_time: float,
) -> np.ndarray:
    if frame_step_time <= 0.0:
        raise ValueError("frame_step_time must be positive.")
    maxima = [
        float(df["cycle"].max()) * time_period
        for df in kinematics.values()
        if not df.empty and "cycle" in df.columns
    ]
    if not maxima:
        return np.array([], dtype=float)
    end_time = min(frame_end_time, min(maxima))
    return np.arange(0.0, end_time + 0.5 * frame_step_time, frame_step_time)


def _save_frame(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
        transparent=False,
    )
    plt.close(fig)


def plot_legacy_frames(
    config: dict[str, Any],
    bundles: dict[str, dict[str, pd.DataFrame]],
    output_dir: Path,
    *,
    reference_case_id: str,
    time_period: float,
    frame_step_time: float = LEGACY_FRAME_STEP_TIME,
    frame_end_time: float = LEGACY_TRAJECTORY_END_TIME,
) -> None:
    """Generate progressive trajectory and displacement frame sequences."""

    kinematics = _case_data(
        bundles,
        "kinematics",
        ["cycle", "lateral_displacement_maneuver", "forward_displacement"],
    )
    times = _frame_times(
        kinematics,
        time_period=time_period,
        frame_step_time=frame_step_time,
        frame_end_time=frame_end_time,
    )
    if times.size == 0:
        print("  skipped frames: no usable kinematics data")
        return

    root = output_dir / "frames"
    trajectory_dir = root / "trajectory"
    displacement_dir = root / "forward_displacement"
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    displacement_dir.mkdir(parents=True, exist_ok=True)

    all_cycles = times / time_period
    trajectories = {
        case_id: sample_trajectory(df, all_cycles)
        for case_id, df in kinematics.items()
    }
    lateral_values = np.concatenate(
        [values[0] for values in trajectories.values() if values[0].size]
    )
    forward_values = np.concatenate(
        [values[1] for values in trajectories.values() if values[1].size]
    )
    lateral_pad = max(0.02, 0.05 * float(np.ptp(lateral_values)))
    forward_pad = max(0.02, 0.05 * float(np.ptp(forward_values)))
    lateral_limits = (
        float(np.min(lateral_values)) - lateral_pad,
        float(np.max(lateral_values)) + lateral_pad,
    )
    forward_limits = (
        float(np.min(forward_values)) - forward_pad,
        float(np.max(forward_values)) + forward_pad,
    )

    reference_df = kinematics.get(reference_case_id, pd.DataFrame())
    reference_forward = trajectories.get(reference_case_id, (np.array([]), np.array([])))[1]

    print("")
    print(f"Plotting legacy frames ({len(times)} frames per sequence)")
    for index, cycle_value in enumerate(all_cycles):
        fig, ax = create_figure(config, size_key="square")
        for case_id, (lateral, forward) in trajectories.items():
            if lateral.size <= index:
                continue
            kwargs = get_case_plot_kwargs(config, case_id)
            ax.plot(lateral[: index + 1], forward[: index + 1], **kwargs)
            ax.plot(
                lateral[index],
                forward[index],
                marker="o",
                markersize=3.5,
                color=get_case_color(config, case_id),
                linestyle="none",
            )
        ax.plot(
            0.0,
            0.0,
            marker="^",
            markersize=4.0,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.6,
            linestyle="none",
        )
        format_axes(
            ax,
            config,
            xlabel=r"$z-z_0$",
            ylabel=r"$x-x_0$",
            xlim=lateral_limits,
            ylim=forward_limits,
        )
        ax.set_aspect(LEGACY_TRAJECTORY_DISPLAY_ASPECT, adjustable="box")
        format_legend(ax, config, loc="best")
        ax.text(
            0.03,
            0.97,
            rf"$t/T={cycle_value:.3f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
        )
        _save_frame(fig, trajectory_dir / f"frame_{index:04d}.png")

        if not reference_df.empty and reference_forward.size > index:
            fig, ax = create_figure(config, size_key="single_column")
            color = get_case_color(config, reference_case_id)
            ax.plot(all_cycles, reference_forward, color="#808080", alpha=0.35)
            ax.plot(
                all_cycles[: index + 1],
                reference_forward[: index + 1],
                color=color,
                linewidth=0.6,
                label=get_case_label(config, reference_case_id),
            )
            ax.plot(
                cycle_value,
                reference_forward[index],
                marker="o",
                markersize=3.5,
                color=color,
                linestyle="none",
            )
            format_axes(
                ax,
                config,
                xlabel=r"$t/T$",
                ylabel=r"$x-x_0$",
                xlim=(0.0, float(all_cycles[-1])),
                ylim=forward_limits,
            )
            format_legend(ax, config, loc="best")
            _save_frame(fig, displacement_dir / f"frame_{index:04d}.png")

    manifest = pd.DataFrame(
        {
            "frame": np.arange(len(times), dtype=int),
            "time": times,
            "cycle": all_cycles,
        }
    )
    manifest.to_csv(root / "frames_manifest.csv", index=False)
    print(f"  saved: {trajectory_dir} ({len(times)} PNG files)")
    print(f"  saved: {displacement_dir} ({len(times)} PNG files)")
    print(f"  saved: {root / 'frames_manifest.csv'}")

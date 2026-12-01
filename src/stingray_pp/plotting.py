"""
plotting.py

Shared plotting utilities for the stingray JFM post-processing project.

This module centralizes:

    - Matplotlib style setup
    - case colors, labels, markers, and line styles
    - figure-size handling
    - axis formatting
    - legend formatting
    - consistent figure saving

The goal is to make all diagnostic and paper figures visually consistent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.config import get_case, get_case_style, get_plot_style


# ---------------------------------------------------------------------
# Style accessors
# ---------------------------------------------------------------------


def get_style_section(
    config: dict[str, Any],
    section: str,
    default: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Return one section from plot_style.yaml.

    Parameters
    ----------
    config:
        Loaded project configuration.

    section:
        Section name inside style, such as 'fonts', 'lines', 'axes'.

    default:
        Fallback dictionary.

    Returns
    -------
    dict
        Style section dictionary.
    """

    style = get_plot_style(config)
    return style.get(section, default or {})


def get_color(
    config: dict[str, Any],
    color_key: str,
    default: str = "#000000",
) -> str:
    """
    Return a color from style.colors.
    """

    style = get_plot_style(config)
    colors = style.get("colors", {})

    return colors.get(color_key, default)


def get_case_color(
    config: dict[str, Any],
    case_id: str,
    default: str = "#000000",
) -> str:
    """
    Return plotting color for a case.
    """

    case = get_case(config, case_id)
    color_key = case.get("color_key", case_id)

    case_style = get_case_style(config, case_id)

    if "color" in case_style:
        return case_style["color"]

    return get_color(config, color_key, default=default)


def get_case_label(
    config: dict[str, Any],
    case_id: str,
    short: bool = True,
) -> str:
    """
    Return display label for a case.
    """

    case_style = get_case_style(config, case_id)

    if "label" in case_style:
        return str(case_style["label"])

    case = get_case(config, case_id)

    if short:
        return str(case.get("short_label", case.get("label", case_id)))

    return str(case.get("label", case_id))


def get_case_plot_kwargs(
    config: dict[str, Any],
    case_id: str,
    include_marker: bool = False,
    **overrides,
) -> dict[str, Any]:
    """
    Return Matplotlib keyword arguments for plotting one case.

    Parameters
    ----------
    config:
        Loaded project config.

    case_id:
        Case ID.

    include_marker:
        If True, include marker in kwargs. For dense time histories, markers
        are often distracting, so default is False.

    overrides:
        Keyword values that override config defaults.

    Returns
    -------
    dict
        Matplotlib plot kwargs.
    """

    case = get_case(config, case_id)
    case_style = get_case_style(config, case_id)
    lines = get_style_section(config, "lines")

    kwargs = {
        "color": case_style.get("color", get_case_color(config, case_id)),
        "linestyle": case_style.get("linestyle", case.get("line_style", "-")),
        "linewidth": case_style.get(
            "linewidth",
            lines.get("default_linewidth", 1.5),
        ),
        "label": case_style.get("label", get_case_label(config, case_id)),
    }

    if include_marker:
        kwargs["marker"] = case_style.get("marker", case.get("marker", "o"))
        kwargs["markersize"] = lines.get("marker_size", 4.5)
        kwargs["markeredgewidth"] = lines.get("marker_edge_width", 0.8)

    kwargs.update(overrides)

    return kwargs


# ---------------------------------------------------------------------
# Matplotlib style setup
# ---------------------------------------------------------------------


def apply_plot_style(config: dict[str, Any]) -> None:
    """
    Apply project-wide Matplotlib style from plot_style.yaml.

    This should be called near the beginning of every plotting script.
    """

    style = get_plot_style(config)

    fonts = style.get("fonts", {})
    sizes = fonts.get("sizes", {})
    background = style.get("background", {})
    axes = style.get("axes", {})
    ticks = style.get("ticks", {})
    legend = style.get("legend", {})
    lines = style.get("lines", {})

    mpl.rcParams.update(
        {
            # Fonts
            "font.family": fonts.get("family", "serif"),
            "font.serif": fonts.get(
                "serif",
                ["Times New Roman", "Times", "DejaVu Serif", "STIXGeneral"],
            ),
            "mathtext.fontset": fonts.get("mathtext_fontset", "stix"),
            "axes.titlesize": sizes.get("title", 9),
            "axes.labelsize": sizes.get("axis_label", 8),
            "xtick.labelsize": sizes.get("tick_label", 7),
            "ytick.labelsize": sizes.get("tick_label", 7),
            "legend.fontsize": sizes.get("legend", 7),

            # Background
            "figure.facecolor": background.get("figure_facecolor", "white"),
            "axes.facecolor": background.get("axes_facecolor", "white"),
            "savefig.facecolor": background.get("savefig_facecolor", "white"),

            # Lines and axes
            "lines.linewidth": lines.get("default_linewidth", 1.5),
            "axes.linewidth": axes.get("linewidth", 0.8),
            "axes.grid": axes.get("grid", False),
            "grid.linewidth": axes.get("grid_linewidth", 0.4),
            "grid.alpha": axes.get("grid_alpha", 0.25),

            # Ticks
            "xtick.direction": ticks.get("direction", "in"),
            "ytick.direction": ticks.get("direction", "in"),
            "xtick.top": ticks.get("top", True),
            "ytick.right": ticks.get("right", True),
            "xtick.bottom": ticks.get("bottom", True),
            "ytick.left": ticks.get("left", True),
            "xtick.major.size": ticks.get("major_size", 3.5),
            "ytick.major.size": ticks.get("major_size", 3.5),
            "xtick.minor.size": ticks.get("minor_size", 2.0),
            "ytick.minor.size": ticks.get("minor_size", 2.0),
            "xtick.major.width": ticks.get("major_width", 0.8),
            "ytick.major.width": ticks.get("major_width", 0.8),
            "xtick.minor.width": ticks.get("minor_width", 0.6),
            "ytick.minor.width": ticks.get("minor_width", 0.6),
            "xtick.major.pad": ticks.get("pad", 2.0),
            "ytick.major.pad": ticks.get("pad", 2.0),
            "xtick.minor.visible": ticks.get("use_minor_ticks", False),
            "ytick.minor.visible": ticks.get("use_minor_ticks", False),

            # Legend
            "legend.frameon": legend.get("frameon", False),
            "legend.handlelength": legend.get("handlelength", 2.0),
            "legend.borderaxespad": legend.get("borderaxespad", 0.4),
            "legend.labelspacing": legend.get("labelspacing", 0.3),
            "legend.columnspacing": legend.get("columnspacing", 0.8),

            # Saving
            "savefig.dpi": style.get("export", {}).get("dpi", 600),
            "savefig.bbox": style.get("export", {}).get("bbox_inches", "tight"),
            "savefig.pad_inches": style.get("export", {}).get("pad_inches", 0.03),
        }
    )


# ---------------------------------------------------------------------
# Figure size and creation
# ---------------------------------------------------------------------


def get_figure_size(
    config: dict[str, Any],
    size_key: str = "single_column",
) -> tuple[float, float]:
    """
    Return figure size from plot_style.yaml.

    Common keys:
        single_column
        one_and_half_column
        double_column
        square
    """

    style = get_plot_style(config)
    figure_sizes = style.get("figure_sizes", {})

    if size_key not in figure_sizes:
        available = ", ".join(figure_sizes.keys())
        raise KeyError(
            f"Figure size '{size_key}' not found in plot_style.yaml. "
            f"Available sizes: {available}"
        )

    size = figure_sizes[size_key]

    return float(size["width"]), float(size["height"])


def create_figure(
    config: dict[str, Any],
    size_key: str = "single_column",
    width: float | None = None,
    height: float | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create a Matplotlib figure and axis using project style.
    """

    apply_plot_style(config)

    if width is None or height is None:
        width, height = get_figure_size(config, size_key=size_key)

    fig, ax = plt.subplots(figsize=(width, height))

    return fig, ax


# ---------------------------------------------------------------------
# Axis formatting
# ---------------------------------------------------------------------


def format_axes(
    ax: plt.Axes,
    config: dict[str, Any],
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    xlim: tuple[float | None, float | None] | None = None,
    ylim: tuple[float, float] | None = None,
    grid: bool | None = None,
    minor_ticks: bool | None = None,
) -> None:
    """
    Apply common axis formatting.
    """

    axes_cfg = get_style_section(config, "axes")
    ticks_cfg = get_style_section(config, "ticks")

    if xlabel is not None:
        ax.set_xlabel(xlabel)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    if title is not None:
        ax.set_title(title)

    if xlim is not None:
        ax.set_xlim(*xlim)

    if ylim is not None:
        ax.set_ylim(*ylim)

    spine_visibility = axes_cfg.get("spine_visibility", {})

    ax.spines["top"].set_visible(spine_visibility.get("top", False))
    ax.spines["right"].set_visible(spine_visibility.get("right", False))
    ax.spines["left"].set_visible(spine_visibility.get("left", True))
    ax.spines["bottom"].set_visible(spine_visibility.get("bottom", True))

    for spine in ax.spines.values():
        spine.set_linewidth(axes_cfg.get("linewidth", 0.8))

    ax.tick_params(
        axis="both",
        which="both",
        direction=ticks_cfg.get("direction", "in"),
        top=ticks_cfg.get("top", spine_visibility.get("top", False)),
        right=ticks_cfg.get("right", spine_visibility.get("right", False)),
        bottom=ticks_cfg.get("bottom", spine_visibility.get("bottom", True)),
        left=ticks_cfg.get("left", spine_visibility.get("left", True)),
    )
    ax.tick_params(
        axis="both",
        which="major",
        length=ticks_cfg.get("major_size", 3.5),
        width=ticks_cfg.get("major_width", 0.8),
        pad=ticks_cfg.get("pad", 2.0),
    )
    ax.tick_params(
        axis="both",
        which="minor",
        length=ticks_cfg.get("minor_size", 2.0),
        width=ticks_cfg.get("minor_width", 0.6),
    )

    if grid is None:
        grid = axes_cfg.get("grid", False)

    if grid:
        ax.grid(
            True,
            linewidth=axes_cfg.get("grid_linewidth", 0.4),
            alpha=axes_cfg.get("grid_alpha", 0.25),
        )
    else:
        ax.grid(False)

    if minor_ticks is None:
        minor_ticks = ticks_cfg.get("use_minor_ticks", True)

    if minor_ticks:
        ax.minorticks_on()
    else:
        ax.minorticks_off()
        ax.tick_params(
            axis="both",
            which="minor",
            top=False,
            right=False,
            bottom=False,
            left=False,
        )


def format_legend(
    ax: plt.Axes,
    config: dict[str, Any],
    loc: str = "best",
    ncol: int = 1,
    frameon: bool | None = None,
) -> None:
    """
    Apply project legend style.
    """

    legend_cfg = get_style_section(config, "legend")

    handles, labels = ax.get_legend_handles_labels()

    if len(handles) == 0:
        return

    if frameon is None:
        frameon = legend_cfg.get("frameon", False)

    ax.legend(
        loc=loc,
        ncol=ncol,
        frameon=frameon,
        handlelength=legend_cfg.get("handlelength", 2.0),
        borderaxespad=legend_cfg.get("borderaxespad", 0.4),
        labelspacing=legend_cfg.get("labelspacing", 0.3),
        columnspacing=legend_cfg.get("columnspacing", 0.8),
    )


# ---------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------


def save_figure(
    fig: plt.Figure,
    output_path: str | Path,
    config: dict[str, Any],
    close: bool = True,
    extra_formats: list[str] | None = None,
) -> list[Path]:
    """
    Save a figure.

    If output_path has a suffix, save only that file unless extra_formats is
    provided.

    If output_path has no suffix, save using formats from plot_style.yaml.

    Parameters
    ----------
    fig:
        Matplotlib figure.

    output_path:
        Output path. Can include suffix or be suffix-free.

    config:
        Loaded project config.

    close:
        If True, close the figure after saving.

    extra_formats:
        Optional list of additional formats.

    Returns
    -------
    list[pathlib.Path]
        Saved file paths.
    """

    style = get_plot_style(config)
    export = style.get("export", {})
    background = style.get("background", {})

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    default_formats = export.get("formats", ["pdf", "png"])
    dpi = export.get("dpi", 600)
    bbox_inches = export.get("bbox_inches", "tight")
    pad_inches = export.get("pad_inches", 0.03)
    transparent = background.get("transparent", False)

    paths: list[Path] = []

    if output_path.suffix:
        save_paths = [output_path]
    else:
        formats = list(default_formats)

        if extra_formats is not None:
            for fmt in extra_formats:
                if fmt not in formats:
                    formats.append(fmt)

        save_paths = [output_path.with_suffix(f".{fmt}") for fmt in formats]

    for path in save_paths:
        fig.savefig(
            path,
            dpi=dpi,
            bbox_inches=bbox_inches,
            pad_inches=pad_inches,
            transparent=transparent,
        )
        paths.append(path)

    if close:
        plt.close(fig)

    return paths


# ---------------------------------------------------------------------
# Common plotting helpers
# ---------------------------------------------------------------------


def plot_case_time_history(
    ax: plt.Axes,
    df: pd.DataFrame,
    config: dict[str, Any],
    case_id: str,
    y_col: str,
    x_col: str = "cycle",
    include_marker: bool = False,
    **kwargs,
) -> None:
    """
    Plot one case time/cycle history.
    """

    if df.empty:
        return

    if x_col not in df.columns:
        raise KeyError(f"Dataframe is missing x column '{x_col}'.")

    if y_col not in df.columns:
        raise KeyError(f"Dataframe is missing y column '{y_col}'.")

    plot_kwargs = get_case_plot_kwargs(
        config,
        case_id,
        include_marker=include_marker,
    )
    plot_kwargs.update(kwargs)

    ax.plot(
        df[x_col].to_numpy(),
        df[y_col].to_numpy(),
        **plot_kwargs,
    )


def plot_overlay_time_history(
    data_by_case: dict[str, pd.DataFrame],
    config: dict[str, Any],
    y_col: str,
    x_col: str = "cycle",
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    size_key: str = "single_column",
    legend_loc: str = "best",
    legend_ncol: int = 1,
    xlim: tuple[float | None, float | None] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot overlaid time/cycle histories for multiple cases.

    Parameters
    ----------
    data_by_case:
        Dictionary of case_id -> dataframe.

    y_col:
        Column to plot on y-axis.

    x_col:
        Column to plot on x-axis.

    Returns
    -------
    fig, ax
    """

    fig, ax = create_figure(config, size_key=size_key)

    for case_id, df in data_by_case.items():
        if df.empty:
            continue

        if y_col not in df.columns:
            continue

        plot_case_time_history(
            ax,
            df,
            config,
            case_id=case_id,
            x_col=x_col,
            y_col=y_col,
        )

    if xlim is None and x_col in {"cycle", "time"}:
        xlim = (0.0, None)

    format_axes(
        ax,
        config,
        xlabel=xlabel or x_col,
        ylabel=ylabel or y_col,
        title=title,
        xlim=xlim,
    )
    format_legend(ax, config, loc=legend_loc, ncol=legend_ncol)

    return fig, ax


def plot_case_xy_trajectory(
    ax: plt.Axes,
    df: pd.DataFrame,
    config: dict[str, Any],
    case_id: str,
    x_col: str = "Cx",
    y_col: str = "Cz",
    include_marker: bool = False,
    **kwargs,
) -> None:
    """
    Plot one trajectory, usually Cx vs Cz.
    """

    if df.empty:
        return

    if x_col not in df.columns:
        raise KeyError(f"Dataframe is missing x column '{x_col}'.")

    if y_col not in df.columns:
        raise KeyError(f"Dataframe is missing y column '{y_col}'.")

    plot_kwargs = get_case_plot_kwargs(
        config,
        case_id,
        include_marker=include_marker,
    )
    plot_kwargs.update(kwargs)

    ax.plot(
        df[x_col].to_numpy(),
        df[y_col].to_numpy(),
        **plot_kwargs,
    )


def plot_overlay_trajectory(
    data_by_case: dict[str, pd.DataFrame],
    config: dict[str, Any],
    x_col: str = "Cx",
    y_col: str = "Cz",
    xlabel: str = r"$x$",
    ylabel: str = r"$z$",
    title: str | None = None,
    size_key: str = "square",
    legend_loc: str = "best",
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot overlaid COM trajectories for multiple cases.
    """

    fig, ax = create_figure(config, size_key=size_key)

    for case_id, df in data_by_case.items():
        if df.empty:
            continue

        if x_col not in df.columns or y_col not in df.columns:
            continue

        plot_case_xy_trajectory(
            ax,
            df,
            config,
            case_id=case_id,
            x_col=x_col,
            y_col=y_col,
        )

    ax.set_aspect("equal", adjustable="box")

    format_axes(
        ax,
        config,
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
    )
    format_legend(ax, config, loc=legend_loc)

    return fig, ax


# ---------------------------------------------------------------------
# Summary/bar plotting helpers
# ---------------------------------------------------------------------


def plot_metric_bar(
    summary_df: pd.DataFrame,
    config: dict[str, Any],
    metric_col: str,
    case_col: str = "case_id",
    label_col: str = "case_label",
    ylabel: str | None = None,
    title: str | None = None,
    size_key: str = "single_column",
    rotate_labels: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot one summary metric as a bar chart.

    This is useful for comparing case-level metrics from the study summary.
    """

    if metric_col not in summary_df.columns:
        raise KeyError(f"Summary dataframe is missing metric column '{metric_col}'.")

    if case_col not in summary_df.columns:
        raise KeyError(f"Summary dataframe is missing case column '{case_col}'.")

    fig, ax = create_figure(config, size_key=size_key)

    x = np.arange(len(summary_df))
    values = summary_df[metric_col].to_numpy(dtype=float)

    colors = [
        get_case_color(config, case_id)
        for case_id in summary_df[case_col].astype(str)
    ]

    labels = (
        summary_df[label_col].astype(str).tolist()
        if label_col in summary_df.columns
        else summary_df[case_col].astype(str).tolist()
    )

    ax.bar(x, values, color=colors)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    if rotate_labels:
        for tick in ax.get_xticklabels():
            tick.set_rotation(30)
            tick.set_ha("right")

    format_axes(
        ax,
        config,
        xlabel=None,
        ylabel=ylabel or metric_col,
        title=title,
    )

    return fig, ax


def plot_grouped_metric_bars(
    summary_df: pd.DataFrame,
    config: dict[str, Any],
    metric_cols: list[str],
    case_col: str = "case_id",
    label_col: str = "case_label",
    ylabel: str | None = None,
    title: str | None = None,
    size_key: str = "double_column",
    group_labels: list[str] | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot multiple metrics as grouped bars for each case.

    Useful for comparing normalized metrics, e.g.:

        speed retention
        yaw response
        power
        yaw per power
    """

    for col in metric_cols:
        if col not in summary_df.columns:
            raise KeyError(f"Summary dataframe is missing metric column '{col}'.")

    if case_col not in summary_df.columns:
        raise KeyError(f"Summary dataframe is missing case column '{case_col}'.")

    fig, ax = create_figure(config, size_key=size_key)

    n_cases = len(summary_df)
    n_metrics = len(metric_cols)

    x = np.arange(n_cases)
    width = 0.8 / max(n_metrics, 1)

    labels = (
        summary_df[label_col].astype(str).tolist()
        if label_col in summary_df.columns
        else summary_df[case_col].astype(str).tolist()
    )

    if group_labels is None:
        group_labels = metric_cols

    for i, col in enumerate(metric_cols):
        offset = (i - (n_metrics - 1) / 2.0) * width
        ax.bar(
            x + offset,
            summary_df[col].to_numpy(dtype=float),
            width=width,
            label=group_labels[i],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    format_axes(
        ax,
        config,
        xlabel=None,
        ylabel=ylabel,
        title=title,
    )
    format_legend(ax, config, loc="best", ncol=min(n_metrics, 3))

    return fig, ax


# ---------------------------------------------------------------------
# Convenience labels
# ---------------------------------------------------------------------


DEFAULT_LABELS: dict[str, str] = {
    "cycle": r"$t/T$",
    "phase": r"$\phi$",
    "time": r"$t$",

    "U_forward": r"$U~(L~\mathrm{s}^{-1})$",
    "U_lateral_maneuver": r"$W~(L~\mathrm{s}^{-1})$",
    "yaw_rate_maneuver": r"$\omega_y~(\mathrm{s}^{-1})$",
    "yaw_angle_maneuver_deg": r"$\psi~({}^{\circ})$",
    "lateral_displacement_maneuver": r"$z/L$",
    "advance": r"$A/L$",
    "transfer": r"$T_r/L$",

    "Fx": r"$F_x$",
    "Fz": r"$F_z$",
    "thrust_total": r"$T$",
    "drag_total": r"$D$",
    "lateral_maneuver_total": r"$F_{\mathrm{man}}$",
    "lateral_opposing_total": r"$F_{\mathrm{opp}}$",

    "My": r"$M_y$",
    "yaw_moment_signed": r"$M_{\psi}$",
    "yaw_moment_maneuver": r"$M_{\mathrm{yaw}}$",
    "yaw_moment_opposing": r"$M_{\mathrm{opp}}$",

    "P": r"$P$",
    "P_input": r"$P_{\mathrm{in}}$",
    "cumulative_energy_input": r"$E_{\mathrm{in}}$",

    "turning_radius_yaw_rate": r"$R$",
    "turning_radius_yaw_rate_over_L": r"$R/L$",
    "drift_angle_maneuver_deg": r"$\beta~({}^{\circ})$",
}


def label_for(quantity: str, default: str | None = None) -> str:
    """
    Return a display label for a quantity.
    """

    return DEFAULT_LABELS.get(quantity, default or quantity)

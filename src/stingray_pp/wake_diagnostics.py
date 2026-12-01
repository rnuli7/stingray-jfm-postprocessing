"""Phase- and response-matched wake planes with circulation asymmetry metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd

from stingray_pp.config import get_case
from stingray_pp.paths import get_tecplot_case_export_dir
from stingray_pp.plotting import (
    format_axes,
    get_case_label,
    get_case_plot_kwargs,
    get_color,
    get_figure_size,
    save_figure,
)


WAKE_PHASES = [0.0, 0.25, 0.5, 0.75]
WAKE_EVENTS = [
    (
        "favorable_yaw_moment",
        "moment",
        "yaw_moment_signed",
        "max",
        r"$M_y^{s,+}$",
    ),
    (
        "opposing_yaw_moment",
        "moment",
        "yaw_moment_signed",
        "min",
        r"$M_y^{s,-}$",
    ),
    (
        "yaw_acceleration",
        "kinematics",
        "yaw_angular_accel_maneuver",
        "max",
        r"$\alpha_y^{+}$",
    ),
    (
        "yaw_rate",
        "kinematics",
        "yaw_rate_maneuver",
        "centered_max",
        r"$\omega_y'$",
    ),
]


def _save(
    fig: plt.Figure,
    output_dir: Path,
    filename: str,
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in save_figure(fig, output_dir / filename, config, close=True):
        print(f"  saved: {path}")


def _latest_shared_cycle(
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
) -> int | None:
    required = [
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


def relative_fin_phase(
    config: dict[str, Any],
    case_id: str,
    cycle: float,
) -> float:
    """Return modified-minus-base fin phase at one continuous base cycle."""

    settings = get_case(config, case_id).get("phase_analysis", {})
    ratio = float(settings.get("frequency_ratio_to_base", 1.0))
    offset = float(settings.get("phase_offset_cycles", 0.0))
    return float(np.mod((ratio - 1.0) * cycle + offset, 1.0))


def _event_row(
    cache: dict[str, dict[str, Any]],
    case_id: str,
    cycle_index: int,
    data_key: str,
    column: str,
    selector: str,
) -> tuple[float, float]:
    samples = cache[case_id][data_key].samples
    rows = samples.loc[
        samples["cycle_index"].astype(int) == cycle_index,
        ["phase", column],
    ].dropna().sort_values("phase")
    if rows.empty:
        return np.nan, np.nan
    values = rows[column].to_numpy(dtype=float)
    if selector == "centered_max":
        values = values - np.mean(values)
        index = int(np.argmax(values))
    elif selector == "min":
        index = int(np.argmin(values))
    else:
        index = int(np.argmax(values))
    return float(rows.iloc[index]["phase"]), float(values[index])


def build_wake_snapshot_manifest(
    config: dict[str, Any],
    cache: dict[str, dict[str, Any]],
    case_ids: list[str],
    *,
    base_period: float,
) -> pd.DataFrame:
    """Return requested phase- and response-matched wake-plane exports."""

    cycle_index = _latest_shared_cycle(cache, case_ids)
    if cycle_index is None:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for case_id in case_ids:
        export_root = get_tecplot_case_export_dir(config, case_id)
        requests: list[tuple[str, str, str, float, float]] = []
        for phase in WAKE_PHASES:
            phase_id = f"phi_{int(round(4.0 * phase)):02d}_over_4"
            requests.append(
                ("phase_matched", phase_id, rf"$\phi_b={phase:g}$", phase, np.nan)
            )
        for event_id, data_key, column, selector, symbol in WAKE_EVENTS:
            phase, source_value = _event_row(
                cache,
                case_id,
                cycle_index,
                data_key,
                column,
                selector,
            )
            requests.append(("response_matched", event_id, symbol, phase, source_value))

        for match_type, snapshot_id, symbol, phase, source_value in requests:
            if not np.isfinite(phase):
                continue
            cycle = cycle_index + phase
            fin_phase = relative_fin_phase(config, case_id, cycle)
            filename = (
                f"wake_{match_type}_{snapshot_id}_n{cycle_index:02d}_"
                f"phi{phase:.5f}.csv"
            )
            rows.append(
                {
                    "case_id": case_id,
                    "case_label": get_case_label(config, case_id),
                    "match_type": match_type,
                    "snapshot_id": snapshot_id,
                    "snapshot_symbol": symbol,
                    "cycle_index": cycle_index,
                    "cycle": cycle,
                    "phase": phase,
                    "time": cycle * base_period,
                    "modified_minus_base_phase": fin_phase,
                    "source_value": source_value,
                    "export_file": str(export_root / "wake_planes" / filename),
                }
            )
    return pd.DataFrame(rows)


def _canonical_name(name: str) -> str:
    return "".join(character for character in name.lower() if character.isalnum())


def _resolve_column(frame: pd.DataFrame, aliases: tuple[str, ...]) -> str:
    columns = {_canonical_name(column): column for column in frame.columns}
    for alias in aliases:
        if _canonical_name(alias) in columns:
            return columns[_canonical_name(alias)]
    raise KeyError(f"None of the columns {aliases} were found in {list(frame.columns)}")


def read_wake_plane(path: str | Path) -> pd.DataFrame:
    """Read one Tecplot CSV plane and return canonical ``y,z,omega_x`` columns."""

    frame = pd.read_csv(path)
    y_column = _resolve_column(
        frame,
        ("y", "coordinate_y", "y_coordinate", "coordinatey"),
    )
    z_column = _resolve_column(
        frame,
        ("z", "coordinate_z", "z_coordinate", "coordinatez"),
    )
    omega_column = _resolve_column(
        frame,
        (
            "omega_x",
            "vorticity_x",
            "x_vorticity",
            "vorticityx",
            "xvorticity",
            "wx",
        ),
    )
    canonical = frame[[y_column, z_column, omega_column]].rename(
        columns={y_column: "y", z_column: "z", omega_column: "omega_x"}
    )
    canonical = canonical.apply(pd.to_numeric, errors="coerce").dropna()
    return canonical.groupby(["y", "z"], as_index=False)["omega_x"].mean()


def circulation_metrics(plane: pd.DataFrame) -> dict[str, float]:
    """Integrate streamwise-vorticity circulation on the two wake half-planes."""

    required = {"y", "z", "omega_x"}
    if not required.issubset(plane.columns) or len(plane) < 3:
        raise ValueError("Wake plane requires at least three y,z,omega_x samples.")
    y = plane["y"].to_numpy(dtype=float)
    z = plane["z"].to_numpy(dtype=float)
    omega = plane["omega_x"].to_numpy(dtype=float)
    triangulation = mtri.Triangulation(z, y)
    triangles = triangulation.triangles
    z_tri = z[triangles]
    y_tri = y[triangles]
    area = 0.5 * np.abs(
        (z_tri[:, 1] - z_tri[:, 0]) * (y_tri[:, 2] - y_tri[:, 0])
        - (z_tri[:, 2] - z_tri[:, 0]) * (y_tri[:, 1] - y_tri[:, 0])
    )
    centroid_z = np.mean(z_tri, axis=1)
    omega_tri = omega[triangles]

    output: dict[str, float] = {}
    for side, side_mask in [
        ("left", centroid_z >= 0.0),
        ("right", centroid_z < 0.0),
    ]:
        positive = np.mean(np.maximum(omega_tri, 0.0), axis=1)
        negative = np.mean(np.maximum(-omega_tri, 0.0), axis=1)
        net = np.mean(omega_tri, axis=1)
        gamma_positive = float(np.sum(area[side_mask] * positive[side_mask]))
        gamma_negative = float(np.sum(area[side_mask] * negative[side_mask]))
        output[f"gamma_{side}_positive"] = gamma_positive
        output[f"gamma_{side}_negative"] = gamma_negative
        output[f"gamma_{side}_net"] = float(np.sum(area[side_mask] * net[side_mask]))
        output[f"gamma_{side}_absolute"] = gamma_positive + gamma_negative

    left = output["gamma_left_absolute"]
    right = output["gamma_right_absolute"]
    total = left + right
    output["gamma_absolute_total"] = total
    output["circulation_activity_asymmetry"] = (
        (right - left) / total if total > 1.0e-14 else np.nan
    )
    net_scale = abs(output["gamma_right_net"]) + abs(output["gamma_left_net"])
    output["circulation_net_asymmetry"] = (
        (output["gamma_right_net"] - output["gamma_left_net"]) / net_scale
        if net_scale > 1.0e-14
        else np.nan
    )
    return output


def _load_manifest_planes(
    manifest: pd.DataFrame,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    planes: dict[int, pd.DataFrame] = {}
    metric_rows: list[dict[str, Any]] = []
    for index, row in manifest.iterrows():
        path = Path(row["export_file"])
        if not path.exists():
            continue
        plane = read_wake_plane(path)
        metrics = circulation_metrics(plane)
        planes[int(index)] = plane
        metric_rows.append({**row.to_dict(), **metrics})
    return planes, pd.DataFrame(metric_rows)


def _plot_wake_matrix(
    config: dict[str, Any],
    rows: pd.DataFrame,
    planes: dict[int, pd.DataFrame],
    case_ids: list[str],
    output_dir: Path,
    *,
    match_type: str,
) -> None:
    requested = rows[rows["match_type"] == match_type]
    if requested.empty or not set(requested.index).issubset(planes):
        return
    snapshot_ids = list(dict.fromkeys(requested["snapshot_id"]))
    limit = max(
        float(np.nanmax(np.abs(planes[int(index)]["omega_x"])))
        for index in requested.index
    )
    if not np.isfinite(limit) or limit <= 0.0:
        return
    levels = np.linspace(-limit, limit, 25)
    width, _ = get_figure_size(config, "double_column")
    height = max(4.2, 1.36 * len(case_ids))
    fig, axes = plt.subplots(
        len(case_ids),
        len(snapshot_ids),
        figsize=(width, height),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    contour = None
    for row_index, case_id in enumerate(case_ids):
        for column_index, snapshot_id in enumerate(snapshot_ids):
            ax = axes[row_index, column_index]
            match = requested[
                (requested["case_id"] == case_id)
                & (requested["snapshot_id"] == snapshot_id)
            ]
            if match.empty:
                ax.set_visible(False)
                continue
            manifest_index = int(match.index[0])
            plane = planes[manifest_index]
            contour = ax.tricontourf(
                plane["z"],
                plane["y"],
                plane["omega_x"],
                levels=levels,
                cmap="RdBu_r",
                extend="both",
            )
            metric = circulation_metrics(plane)
            ax.text(
                0.03,
                0.96,
                rf"$A_\Gamma={metric['circulation_activity_asymmetry']:.2f}$",
                transform=ax.transAxes,
                ha="left",
                va="top",
            )
            title = str(match.iloc[0]["snapshot_symbol"]) if row_index == 0 else None
            ylabel = r"$y/L$" if column_index == 0 else None
            if column_index == 0:
                ylabel = rf"$\mathrm{{{get_case_label(config, case_id)}}}$" + "\n" + r"$y/L$"
            format_axes(
                ax,
                config,
                xlabel=r"$z/L$" if row_index == len(case_ids) - 1 else None,
                ylabel=ylabel,
                title=title,
                grid=False,
                minor_ticks=False,
            )
            ax.set_aspect("equal", adjustable="box")
    if contour is not None:
        fig.subplots_adjust(left=0.10, right=0.89, bottom=0.08, top=0.94, wspace=0.10, hspace=0.16)
        colorbar_axis = fig.add_axes([0.915, 0.16, 0.015, 0.68])
        colorbar = fig.colorbar(contour, cax=colorbar_axis)
        colorbar.set_label(r"$\omega_x~(\mathrm{s}^{-1})$")
    _save(fig, output_dir, f"wake_{match_type}_vorticity", config)


def _plot_circulation_summary(
    config: dict[str, Any],
    metrics: pd.DataFrame,
    case_ids: list[str],
    output_dir: Path,
    *,
    match_type: str,
) -> None:
    rows = metrics[metrics["match_type"] == match_type].copy()
    if rows.empty:
        return
    snapshot_ids = list(dict.fromkeys(rows["snapshot_id"]))
    positions = {snapshot_id: index for index, snapshot_id in enumerate(snapshot_ids)}
    normalizer = rows.groupby("snapshot_id")["gamma_absolute_total"].transform("max")
    rows["gamma_absolute_normalized"] = np.divide(
        rows["gamma_absolute_total"],
        normalizer,
        out=np.full(len(rows), np.nan),
        where=normalizer.to_numpy(dtype=float) > 1.0e-14,
    )
    width, _ = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.65))
    for case_id in case_ids:
        case_rows = rows[rows["case_id"] == case_id].copy()
        if case_rows.empty:
            continue
        case_rows["position"] = case_rows["snapshot_id"].map(positions)
        case_rows = case_rows.sort_values("position")
        kwargs = get_case_plot_kwargs(config, case_id, include_marker=True)
        for ax, column in [
            (axes[0], "circulation_activity_asymmetry"),
            (axes[1], "gamma_absolute_normalized"),
        ]:
            ax.plot(
                case_rows["position"],
                case_rows[column],
                color=kwargs["color"],
                linestyle=kwargs["linestyle"],
                linewidth=kwargs["linewidth"],
                marker=kwargs["marker"],
                markersize=kwargs["markersize"],
                markeredgewidth=kwargs["markeredgewidth"],
                label=kwargs["label"],
            )
    labels = []
    for snapshot_id in snapshot_ids:
        match = rows[rows["snapshot_id"] == snapshot_id]
        labels.append(str(match.iloc[0]["snapshot_symbol"]))
    for ax, ylabel, ylim in [
        (axes[0], r"$A_\Gamma$", (-1.05, 1.05)),
        (axes[1], r"$\Gamma^{\mathrm{abs}}/\Gamma^{\mathrm{abs}}_{\max}$", (0.0, 1.05)),
    ]:
        format_axes(
            ax,
            config,
            xlabel=None,
            ylabel=ylabel,
            xlim=(-0.25, len(snapshot_ids) - 0.75),
            ylim=ylim,
            grid=False,
            minor_ticks=False,
        )
        ax.set_xticks(np.arange(len(snapshot_ids)))
        ax.set_xticklabels(labels)
    axes[0].axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(case_ids), frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88), pad=0.55)
    _save(fig, output_dir, f"wake_{match_type}_circulation_asymmetry", config)


def _write_export_contract(output_dir: Path) -> Path:
    path = output_dir / "wake_export_contract.md"
    path.write_text(
        """# Wake-plane export contract

Export one comma-separated cross-stream plane for every row in
`wake_snapshot_manifest.csv`, using the exact path in `export_file`.

Required columns are `y`, `z`, and `omega_x` in paper coordinates. Accepted
aliases include `Coordinate Y`, `Coordinate Z`, and `Vorticity X`. The plane
must use one common streamwise station and include both wake halves. Coordinates
must use the same length normalization in every case.

The code integrates the streamwise vorticity over a Delaunay triangulation:

`Gamma+ = integral(max(omega_x,0) dA)`,
`Gamma- = integral(max(-omega_x,0) dA)`, and
`Gamma_abs = Gamma+ + Gamma-`.

The geometry convention is `z >= 0` for the left half and `z < 0` for the
right half. The reported activity asymmetry is

`A_Gamma = (Gamma_R_abs - Gamma_L_abs)/(Gamma_R_abs + Gamma_L_abs)`.

Positive `A_Gamma` therefore means stronger absolute streamwise-vorticity
activity on the right wake half. The response-matched rows identify extrema in
the latest complete base cycle common to all plotted cases. The
`modified_minus_base_phase` column records the frequency-case beat state.
""",
        encoding="utf-8",
    )
    return path


def plot_wake_diagnostics(
    config: dict[str, Any],
    cache: dict[str, dict[str, Any]],
    output_dir: str | Path,
    *,
    case_ids: list[str],
    base_period: float,
) -> None:
    """Write the export manifest and plot all wake planes that are available."""

    output_dir = Path(output_dir) / "wake_linkage"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_wake_snapshot_manifest(
        config,
        cache,
        case_ids,
        base_period=base_period,
    )
    if manifest.empty:
        print("  skipped wake diagnostics: no common complete response cycle")
        return
    manifest_path = output_dir / "wake_snapshot_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    contract_path = _write_export_contract(output_dir)
    print(f"  saved: {manifest_path}")
    print(f"  saved: {contract_path}")

    planes, metrics = _load_manifest_planes(manifest)
    if metrics.empty:
        print(
            "  wake planes pending: export the CSV files listed in "
            f"{manifest_path}"
        )
        return
    metrics_path = output_dir / "wake_circulation_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"  saved: {metrics_path}")
    for match_type in ["phase_matched", "response_matched"]:
        _plot_wake_matrix(
            config,
            manifest,
            planes,
            case_ids,
            output_dir,
            match_type=match_type,
        )
        _plot_circulation_summary(
            config,
            metrics,
            case_ids,
            output_dir,
            match_type=match_type,
        )


__all__ = [
    "WAKE_EVENTS",
    "WAKE_PHASES",
    "build_wake_snapshot_manifest",
    "circulation_metrics",
    "plot_wake_diagnostics",
    "read_wake_plane",
    "relative_fin_phase",
]

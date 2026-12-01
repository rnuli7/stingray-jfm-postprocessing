#!/usr/bin/env python3
"""Analyze the MPI cell and velocity component that sets the solver CFL limit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.h5_diagnostics.features import body_coordinates
from stingray_pp.h5_diagnostics.rigid import RigidRestartSeries


COMPONENT_LABELS = {1: r"$u$", 2: r"$v$", 3: r"$w$"}
KINEMATICS_COLUMNS = [
    "time",
    "Ax",
    "Ay",
    "Az",
    "AAx",
    "AAy",
    "AAz",
    "Ux",
    "Uy",
    "Uz",
    "OMGx",
    "OMGy",
    "OMGz",
    "Cx",
    "Cy",
    "Cz",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfl-history", type=Path, required=True)
    parser.add_argument("--kinematics", type=Path, required=True)
    parser.add_argument("--rigid-root", type=Path)
    parser.add_argument("--rigid-body-index", type=int, default=0)
    parser.add_argument("--frame-time-scale", type=float, default=0.01)
    parser.add_argument("--allow-yaw-only-pose", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--period", type=float, default=1.0 / 2.385)
    parser.add_argument("--initial-yaw", type=float, default=0.0)
    parser.add_argument("--baseline-window", type=float, nargs=2, default=(1.20, 1.35))
    parser.add_argument("--event-window", type=float, nargs=2, default=(1.35, 1.50))
    parser.add_argument("--turn-side-sign", type=int, choices=(-1, 1), default=-1)
    parser.add_argument("--modified-fin-side-sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--near-surface-cells", type=float, default=4.0)
    return parser.parse_args()


def cumulative_trapezoid(time: np.ndarray, values: np.ndarray) -> np.ndarray:
    if len(time) == 0:
        return np.array([], dtype=float)
    if len(time) == 1:
        return np.zeros(1, dtype=float)
    increments = 0.5 * (values[1:] + values[:-1]) * np.diff(time)
    return np.concatenate(([0.0], np.cumsum(increments)))


def load_kinematics(path: Path, initial_yaw: float = 0.0) -> pd.DataFrame:
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] < len(KINEMATICS_COLUMNS):
        raise ValueError(
            f"{path} has {values.shape[1]} columns; expected at least "
            f"{len(KINEMATICS_COLUMNS)}."
        )
    frame = pd.DataFrame(values[:, : len(KINEMATICS_COLUMNS)], columns=KINEMATICS_COLUMNS)
    frame = frame.sort_values("time").drop_duplicates("time", keep="last").reset_index(drop=True)
    frame["yaw"] = initial_yaw + cumulative_trapezoid(
        frame["time"].to_numpy(dtype=float),
        frame["OMGy"].to_numpy(dtype=float),
    )
    return frame


def enrich_cfl_history(
    cfl: pd.DataFrame,
    kinematics: pd.DataFrame,
    *,
    period: float,
    turn_side_sign: int,
    modified_fin_side_sign: int,
    near_surface_cells: float,
    rigid_series: RigidRestartSeries | None = None,
) -> pd.DataFrame:
    required = {
        "time",
        "dt_selected",
        "dt_constraint",
        "dt_cfl_limit",
        "component",
        "x",
        "y",
        "z",
        "psi_over_spacing",
    }
    missing = required.difference(cfl.columns)
    if missing:
        raise ValueError(f"CFL history is missing columns: {sorted(missing)}")

    result = cfl.copy().sort_values("time").reset_index(drop=True)
    t = result["time"].to_numpy(dtype=float)
    tk = kinematics["time"].to_numpy(dtype=float)
    for column in ("Cx", "Cy", "Cz", "yaw", "OMGy", "Ux", "Uz"):
        result[column] = np.interp(t, tk, kinematics[column].to_numpy(dtype=float))

    dx = result["x"].to_numpy(dtype=float) - result["Cx"].to_numpy(dtype=float)
    dy = result["y"].to_numpy(dtype=float) - result["Cy"].to_numpy(dtype=float)
    dz = result["z"].to_numpy(dtype=float) - result["Cz"].to_numpy(dtype=float)
    yaw = result["yaw"].to_numpy(dtype=float)

    if rigid_series is not None:
        body = np.empty((len(result), 3), dtype=float)
        centers = np.empty((len(result), 3), dtype=float)
        for index, (time, x_value, y_value, z_value) in enumerate(
            zip(t, result["x"], result["y"], result["z"], strict=True)
        ):
            pose = rigid_series.pose_at(float(time))
            centers[index] = pose.center
            body[index] = body_coordinates(
                np.asarray(x_value),
                np.asarray(y_value),
                np.asarray(z_value),
                pose,
            )
        result[["Cx", "Cy", "Cz"]] = centers
        result[["x_body", "y_body", "z_body"]] = body
        dx = result["x"].to_numpy(dtype=float) - centers[:, 0]
        dy = result["y"].to_numpy(dtype=float) - centers[:, 1]
        dz = result["z"].to_numpy(dtype=float) - centers[:, 2]
        result["pose_source"] = "rigid_restart_interpolated"
    else:
        result["x_body"] = np.cos(yaw) * dx - np.sin(yaw) * dz
        result["y_body"] = dy
        result["z_body"] = np.sin(yaw) * dx + np.cos(yaw) * dz
        result["pose_source"] = "kinematics_yaw_integration"
    result["radius_from_com"] = np.sqrt(dx * dx + dy * dy + dz * dz)
    result["t_over_T"] = result["time"] / period
    result["component_label"] = result["component"].map(COMPONENT_LABELS).fillna("unknown")
    result["cfl_is_active"] = np.isclose(
        result["dt_constraint"],
        result["dt_cfl_limit"],
        rtol=1.0e-8,
        atol=1.0e-14,
    )
    side = np.where(result["z_body"].to_numpy(dtype=float) >= 0.0, 1, -1)
    result["body_side_sign"] = side
    result["turn_side_sign"] = turn_side_sign
    result["modified_fin_side_sign"] = modified_fin_side_sign
    result["on_turn_side"] = side == turn_side_sign
    result["on_modified_fin_side"] = side == modified_fin_side_sign
    result["near_surface"] = (
        np.abs(result["psi_over_spacing"].to_numpy(dtype=float)) <= near_surface_cells
    )
    return result


def summarize(
    frame: pd.DataFrame,
    *,
    baseline_window: tuple[float, float],
    event_window: tuple[float, float],
) -> dict[str, object]:
    baseline = frame.loc[frame["time"].between(*baseline_window)]
    event = frame.loc[frame["time"].between(*event_window)]
    baseline_dt = float(baseline["dt_selected"].median()) if not baseline.empty else np.nan
    severe = event.loc[event["dt_selected"] < 0.5 * baseline_dt] if np.isfinite(baseline_dt) else event.iloc[0:0]

    def subset_summary(subset: pd.DataFrame) -> dict[str, object]:
        if subset.empty:
            return {"count": 0}
        min_row = subset.loc[subset["dt_selected"].idxmin()]
        component_counts = {
            COMPONENT_LABELS.get(int(key), str(int(key))): int(value)
            for key, value in subset["component"].value_counts().sort_index().items()
        }
        return {
            "count": int(len(subset)),
            "minimum_dt": float(min_row["dt_selected"]),
            "minimum_dt_time": float(min_row["time"]),
            "minimum_dt_t_over_T": float(min_row["t_over_T"]),
            "minimum_dt_component": COMPONENT_LABELS.get(
                int(min_row["component"]), str(int(min_row["component"]))
            ),
            "minimum_dt_body_location": {
                "x_body": float(min_row["x_body"]),
                "y_body": float(min_row["y_body"]),
                "z_body": float(min_row["z_body"]),
            },
            "turn_side_fraction": float(subset["on_turn_side"].mean()),
            "modified_fin_side_fraction": float(subset["on_modified_fin_side"].mean()),
            "near_surface_fraction": float(subset["near_surface"].mean()),
            "cfl_active_fraction": float(subset["cfl_is_active"].mean()),
            "component_counts": component_counts,
        }

    return {
        "side_convention": {
            "turn_side_sign": int(frame["turn_side_sign"].iloc[0]),
            "modified_fin_side_sign": int(frame["modified_fin_side_sign"].iloc[0]),
            "coordinates": str(frame["pose_source"].iloc[0]),
        },
        "baseline_window": list(baseline_window),
        "baseline_median_dt": baseline_dt,
        "event_window": list(event_window),
        "event": subset_summary(event),
        "severe_event_rows": subset_summary(severe),
        "all_rows": subset_summary(frame),
        "body_frame_note": (
            "Body coordinates use interpolated saved ROT_MATX_S rigid restarts."
            if str(frame["pose_source"].iloc[0]).startswith("rigid_restart")
            else "Legacy body coordinates use yaw integrated from OMGy."
        ),
    }


def configure_axes(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.tick_params(which="major", direction="in", top=True, right=True, length=4.0, width=0.7)
    ax.tick_params(which="minor", direction="in", top=True, right=True, length=2.0, width=0.6)
    ax.minorticks_on()
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)


def plot_diagnostics(
    frame: pd.DataFrame,
    output_dir: Path,
    *,
    event_window: tuple[float, float],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.linewidth": 0.7,
            "lines.linewidth": 0.8,
            "legend.frameon": False,
            "mathtext.fontset": "stix",
        }
    )
    component_colors = {1: "#2F6B8A", 2: "#B4433C", 3: "#4E7A51"}
    turn_colors = {True: "#B4433C", False: "#4C6380"}

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2))
    ax = axes[0, 0]
    ax.plot(frame["t_over_T"], frame["dt_selected"], color="black", label=r"$\Delta t$")
    ax.plot(
        frame["t_over_T"],
        frame["dt_cfl_limit"],
        color="#B4433C",
        alpha=0.85,
        label=r"$C_{\mathrm{CFL}}\Delta t_{\mathrm{CFL}}$",
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"$t/T$")
    ax.set_ylabel(r"time-step limit")
    ax.legend(loc="best")

    ax = axes[0, 1]
    for component, label in COMPONENT_LABELS.items():
        mask = frame["component"] == component
        ax.scatter(
            frame.loc[mask, "t_over_T"],
            np.full(mask.sum(), component),
            s=10,
            color=component_colors[component],
            label=label,
        )
    ax.set_yticks(list(COMPONENT_LABELS), list(COMPONENT_LABELS.values()))
    ax.set_xlabel(r"$t/T$")
    ax.set_ylabel(r"limiting component")
    ax.legend(loc="best", ncols=3)

    event = frame.loc[frame["time"].between(*event_window)]
    ax = axes[1, 0]
    for on_turn_side, label in ((True, "turn side"), (False, "opposite side")):
        mask = event["on_turn_side"] == on_turn_side
        ax.scatter(
            event.loc[mask, "x_body"],
            event.loc[mask, "z_body"],
            s=14,
            color=turn_colors[on_turn_side],
            label=label,
        )
    ax.axhline(0.0, color="0.25", linewidth=0.6)
    ax.set_xlabel(r"$x_b$")
    ax.set_ylabel(r"$z_b$")
    ax.legend(loc="best")

    ax = axes[1, 1]
    for on_turn_side, label in ((True, "turn side"), (False, "opposite side")):
        mask = frame["on_turn_side"] == on_turn_side
        ax.scatter(
            frame.loc[mask, "t_over_T"],
            frame.loc[mask, "psi_over_spacing"],
            s=9,
            color=turn_colors[on_turn_side],
            label=label,
        )
    ax.axhline(0.0, color="0.25", linewidth=0.6)
    ax.set_xlabel(r"$t/T$")
    ax.set_ylabel(r"$\psi/\Delta_{\mathrm{lim}}$")

    for ax in axes.flat:
        configure_axes(ax)
    fig.tight_layout(pad=0.6, w_pad=1.0, h_pad=0.9)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"cfl_limiter_diagnostics.{suffix}", dpi=300)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfl = pd.read_csv(args.cfl_history, skipinitialspace=True)
    kinematics = load_kinematics(args.kinematics, args.initial_yaw)
    rigid_root = args.rigid_root
    automatic_root = args.kinematics.parent / "RESTART_RIGID"
    if rigid_root is None and automatic_root.is_dir():
        rigid_root = automatic_root
    if rigid_root is None and not args.allow_yaw_only_pose:
        raise ValueError(
            "Provide --rigid-root for full swimmer-frame coordinates, or add "
            "--allow-yaw-only-pose for an explicitly legacy diagnostic."
        )
    rigid_series = (
        RigidRestartSeries(
            rigid_root,
            body_index=args.rigid_body_index,
            frame_time_scale=args.frame_time_scale,
        )
        if rigid_root is not None
        else None
    )
    enriched = enrich_cfl_history(
        cfl,
        kinematics,
        period=args.period,
        turn_side_sign=args.turn_side_sign,
        modified_fin_side_sign=args.modified_fin_side_sign,
        near_surface_cells=args.near_surface_cells,
        rigid_series=rigid_series,
    )
    summary = summarize(
        enriched,
        baseline_window=tuple(args.baseline_window),
        event_window=tuple(args.event_window),
    )
    enriched.to_csv(args.output_dir / "cfl_limiter_enriched.csv", index=False)
    with (args.output_dir / "cfl_limiter_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    plot_diagnostics(enriched, args.output_dir, event_window=tuple(args.event_window))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Review a downloaded event-context audit without reopening remote fields."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.config import load_project_config
from stingray_pp.motion_consistency import ROTATION_COLUMNS, rate_summary, rotation_interval_rates
from stingray_pp.plotting import apply_plot_style, save_figure


ORDER = ("inline", "amp", "phase", "freq_v2", "freq_original")
LABELS = {"inline": "Inline", "amp": "Amplitude", "phase": "Phase",
          "freq_v2": "Frequency", "freq_original": "Frequency (original run)"}
COLORS = {"inline": "#A7945A", "amp": "#E07A0A", "phase": "#9A3030",
          "freq_v2": "#5F5687", "freq_original": "#0072B2"}


def plot_review(histories, rates, output, config):
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.8), sharex=True)
    specifications = [
        ("heading_from_matrix_deg", r"$\psi_{\mathrm{matrix}}\;(\mathrm{deg})$"),
        ("com_to_nearest_spanwise_plane", r"$d_{\mathrm{COM},z}$ (not surface clearance)"),
        ("probe_grid_dz", r"$\Delta z_{\mathrm{nose\ probe}}$"),
        ("record_dt_ratio", r"$\widetilde{\Delta t}/\Delta t_{\mathrm{ref}}$"),
    ]
    for axis, (column, label) in zip(axes.flat, specifications, strict=True):
        for case, history in histories.items():
            axis.plot(history.time, history[column], color=COLORS[case],
                      ls="--" if case == "freq_original" else "-", label=LABELS[case])
        axis.axvline(1.4, ls="--", color="0.3", lw=.6)
        axis.set_xlim(.8, 1.55)
        axis.set_ylabel(label)
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_ylim(.07, 1.5)
    axes[0, 0].set_ylim(-5, 50)
    axes[1, 0].set_ylim(.0034, .0039)
    axes[1, 0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
    for axis in axes[-1]:
        axis.set_xlabel(r"$t\;(\mathrm{s})$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=.84, bottom=.11, hspace=.3, wspace=.4, left=.12, right=.98)
    save_figure(fig, output / "first_onset_pose_boundary_grid", config)

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.4))
    freq = histories["freq_v2"]
    axes[0].plot(freq.time, freq.heading_from_matrix_deg, color=COLORS["freq_v2"], label="Saved-matrix heading")
    axes[0].plot(freq.time, freq.yaw_integral_proxy_deg, color="0.35", ls="--", label=r"$-\int\Omega_y\,\mathrm{d}t$")
    axes[0].set_xlim(.1, 1.3)
    axes[0].set_ylim(0, 42)
    axes[0].set_xlabel(r"$t\;(\mathrm{s})$")
    axes[0].set_ylabel(r"$\mathrm{deg}$")
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.03), frameon=False)
    intervals = rates.loc[rates.case_id.eq("freq_v2")]
    axes[1].plot(intervals.time_mid, intervals.omega_geometric_y,
                 color=COLORS["freq_v2"], label=r"$\omega_{\mathrm{geom},y}$")
    axes[1].plot(intervals.time_mid, intervals.omega_reported_body_rotated_y,
                 color="0.4", ls="--", label=r"$(R^{\mathsf{T}}\boldsymbol{\Omega}_{\mathrm{reported}})_y$")
    axes[1].plot(intervals.time_mid, 3*intervals.omega_reported_body_rotated_y,
                 color="#E07A0A", ls=":", lw=.9,
                 label=r"$3(R^{\mathsf{T}}\boldsymbol{\Omega}_{\mathrm{reported}})_y$")
    axes[1].set_xlabel(r"$t\;(\mathrm{s})$")
    axes[1].set_ylabel(r"$\omega_y\;(\mathrm{s}^{-1})$")
    axes[1].set_xlim(.1, 1.3)
    axes[1].legend(loc="lower center", bbox_to_anchor=(.5, 1.03), frameon=False)
    fig.subplots_adjust(left=.08, right=.99, top=.74, bottom=.16, wspace=.25)
    save_figure(fig, output / "pre_onset_rotation_rate_consistency", config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.results.resolve(), args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((root / "audit_metadata.json").read_text())
    data = pd.read_csv(root / "context_histories.csv")
    histories = {case: data.loc[data.case_id.eq(case)].copy().reset_index(drop=True)
                 for case in ORDER if data.case_id.eq(case).any()}
    summary, fits, intervals, onset_rows = {}, [], [], []
    for case, history in histories.items():
        missing_pose = history[ROTATION_COLUMNS].isna().any(axis=1)
        valid = history.loc[~missing_pose]
        matrix = valid[ROTATION_COLUMNS].to_numpy().reshape(-1, 3, 3)
        for axis in "xyz":
            # Old audit output searched the grid with NaN positions, falsely
            # selecting its last (coarse) cell at the unsupported record tail.
            history.loc[missing_pose, [f"probe_grid_d{axis}", f"probe_grid_fraction_{axis}"]] = np.nan
        summary[case] = {
            "rigid_pose_unsupported_rows": int(missing_pose.sum()),
            "first_unsupported_time": float(history.loc[missing_pose, "time"].min()) if missing_pose.any() else None,
            "interpolated_rotation_orthogonality_error_max": float(np.max(np.linalg.norm(
                matrix @ matrix.transpose(0, 2, 1) - np.eye(3), axis=(1, 2)))),
            "pose_com_vs_kinematics_max_distance": float(np.max(np.linalg.norm(
                valid[["Cx", "Cy", "Cz"]].to_numpy() -
                valid[["pose_center_x", "pose_center_y", "pose_center_z"]].to_numpy(), axis=1))),
            "valid_pose_grid_spacing_ranges": {axis: [float(valid[f"probe_grid_d{axis}"].min()),
                                                       float(valid[f"probe_grid_d{axis}"].max())] for axis in "xyz"},
            "grid_bounds": metadata["cases"][case]["grid_bounds"],
        }
        for interval in (.01, .02, .04):
            rates = rotation_interval_rates(history, interval=interval)
            fits.append({"case_id": case, "nominal_interval": interval, **rate_summary(rates)})
            if interval == .01:
                rates.insert(0, "case_id", case)
                intervals.append(rates)
        target = history.iloc[np.argmin(abs(history.time-1.4))]
        columns = ["time", "heading_from_matrix_deg", "yaw_integral_proxy_deg", "vertical_axis_tilt_deg",
                   "orientation_change_deg", "Cx", "Cz", "nominal_nose_x", "nominal_nose_z",
                   "com_to_z_lower_plane", "com_to_z_upper_plane", "probe_grid_dx", "probe_grid_dy",
                   "probe_grid_dz", "record_dt_ratio"]
        onset_rows.append({"case_id": case, **target[columns].to_dict()})
    fits = pd.DataFrame(fits)
    intervals = pd.concat(intervals, ignore_index=True)
    fits.to_csv(output / "motion_consistency_fits.csv", index=False)
    intervals.to_csv(output / "rotation_interval_rates.csv", index=False)
    pd.DataFrame(onset_rows).to_csv(output / "onset_pose_boundary_grid.csv", index=False)
    pd.concat(histories.values(), ignore_index=True).to_csv(output / "context_histories_pose_guarded.csv", index=False)

    selections = [
        ("freq_v2", 1.30, "pre-onset reference"),
        ("freq_v2", 1.38, "last healthy bracket candidate"),
        ("freq_v2", 1.39, "onset bracket"),
        ("freq_v2", 1.40, "reported first disturbance"),
        ("freq_v2", 1.41, "first collapse vicinity"),
        ("freq_v2", 1.42, "first collapse growth"),
        ("freq_v2", 1.46, "first episode tail"),
        ("freq_v2", .98, "same base-clock phase approximately"),
        ("freq_v2", 1.05, "same fast-fin clock phase approximately"),
        ("inline", 1.40, "same-time symmetric control"),
        ("amp", 1.40, "same-time amplitude control"),
        ("amp", 1.60, "matched spanwise COM control approximately"),
        ("amp", 1.87, "closest full-orientation control approximately"),
        ("amp", 2.10, "matched-heading control approximately"),
        ("phase", 1.40, "same-time phase control"),
    ]
    plan = pd.DataFrame([{"case_id": case, "time_estimate": time,
                          "frame_id_estimate": round(time/.01), "purpose": purpose,
                          "timing_caveat": "Match H5 T and rigid T; filename frame is only a proposal."}
                         for case, time, purpose in selections])
    plan.to_csv(output / "targeted_frame_review_plan.csv", index=False)
    summary["provenance"] = {"input_directory": str(root),
        "history_sha256": hashlib.sha256((root / "context_histories.csv").read_bytes()).hexdigest(),
        "review_window": [.1, 1.3], "nominal_rotation_intervals": [.01, .02, .04],
        "boundary_condition": metadata["spanwise_boundary_condition"],
        "warning": "Frame/scale interpretation is an evidence-based hypothesis, not a solver correction."}
    (output / "review_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    config = load_project_config("configs")
    apply_plot_style(config)
    plot_review(histories, intervals, output, config)
    print(fits.loc[fits.nominal_interval.eq(.01), ["case_id", "omega_body_assumed_scale",
              "omega_body_assumed_relative_residual", "omega_lab_assumed_relative_residual", "translation_scale"]].to_string(index=False))
    print(f"Review artifacts: {output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Gather cross-case event context without loading three-dimensional fields."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.config import load_project_config
from stingray_pp.instability_context import (
    CASE_FOLDERS, detect_collapses, earlier_clock_visits, enrich_geometry_context, gait_phases,
    load_history, match_full_orientation, match_scalar_controls, uniform_history,
)
from stingray_pp.plotting import apply_plot_style, save_figure
from stingray_pp.io_txt import read_force_file


LABELS = {"inline": "Inline", "amp": "Amplitude", "phase": "Phase",
          "freq_v2": "Frequency", "freq_original": "Frequency (original domain)"}
COLORS = {"inline": "#A7945A", "amp": "#E07A0A", "phase": "#9A3030",
          "freq_v2": "#5F5687", "freq_original": "#0072B2"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frequency", type=float, default=2.385)
    parser.add_argument("--onset-time", type=float, default=1.40)
    parser.add_argument("--baseline", type=float, nargs=2, default=(0.8, 1.3))
    parser.add_argument("--collapse-ratio", type=float, default=0.35)
    parser.add_argument("--sample-step", type=float, default=0.001)
    parser.add_argument("--smooth-duration", type=float, default=0.021)
    parser.add_argument("--frame-time-scale", type=float, default=0.01)
    parser.add_argument("--grid-size", type=int, nargs=3)
    parser.add_argument("--nose-body-x", type=float, default=-0.30)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    return parser.parse_args()


def context_plots(histories, events, output_dir, config, onset):
    fig, axes = plt.subplots(3, 2, figsize=(7.15, 6.6), sharex=True)
    specs = [
        ("record_dt_ratio", r"$\widetilde{\Delta t}_{\mathrm{record}}/\Delta t_{\mathrm{ref}}$"),
        ("yaw_integral_proxy_deg", r"$-\int\Omega_y\,\mathrm{d}t\;(\mathrm{deg})$ (proxy)"),
        ("yaw_rate_maneuver", r"$-\Omega_y\;(\mathrm{s}^{-1})$"),
        ("spanwise_speed", r"$W\;(L\,\mathrm{s}^{-1})$"),
        ("Cx", r"$C_{x,\mathrm{lab}}$"),
        ("Cz", r"$C_{z,\mathrm{lab}}$"),
    ]
    for axis, (column, label) in zip(axes.flat, specs, strict=True):
        for case, history in histories.items():
            axis.plot(history.time, history[column], color=COLORS[case],
                      ls="--" if case == "freq_original" else "-", label=LABELS[case])
        axis.axvline(onset, color="0.3", ls="--", lw=0.6)
        if not events.empty:
            for _, event in events.loc[events.case_id.eq("freq_v2")].iterrows():
                axis.axvspan(event.start_time, event.end_time, color=COLORS["freq_v2"], alpha=0.09)
        axis.set_ylabel(label)
        axis.set_xlim(left=0)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylim(0.04, 4)
    for axis in axes[-1]:
        axis.set_xlabel(r"$t\;(\mathrm{s})$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=.90, bottom=.08, left=.1, right=.98, hspace=.30, wspace=.35)
    save_figure(fig, output_dir / "cross_case_event_context", config)

    freq_events = events.loc[events.case_id.eq("freq_v2")]
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.6), sharey=True)
    for axis, phase, label in zip(
        axes, ("base_phase", "modified_fin_phase", "relative_phase"),
        (r"$\phi_b$", r"$\phi_{\mathrm{fast}}$", r"$\Delta\phi$"), strict=True,
    ):
        history = histories["freq_v2"]
        axis.scatter(history[phase], history.time, c="0.85", s=1, rasterized=True)
        axis.scatter(freq_events[phase], freq_events.minimum_time, color=COLORS["freq_v2"], s=20)
        marker_phase = gait_phases(np.array([onset]), "freq_v2", config["audit_frequency"])[phase][0]
        axis.scatter([marker_phase], [onset], marker="x", color="black", s=30)
        axis.set_xlabel(label)
        axis.set_xlim(0, 1)
        axis.set_ylim(bottom=0)
    axes[0].set_ylabel(r"$t\;(\mathrm{s})$")
    fig.subplots_adjust(wspace=.12, bottom=.22, top=.97)
    save_figure(fig, output_dir / "collapse_phase_clocks", config)

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.8))
    for case, history in histories.items():
        for axis, column in zip(axes, ("yaw_integral_proxy_deg", "Cz"), strict=True):
            axis.plot(history[column], history.record_dt_ratio, color=COLORS[case],
                      ls="--" if case == "freq_original" else "-", label=LABELS[case])
            point = history.iloc[np.argmin(abs(history.time - onset))]
            axis.scatter([point[column]], [point.record_dt_ratio], color=COLORS[case], s=10)
    for axis in axes:
        axis.set_yscale("log")
        axis.set_ylim(.04, 4)
        axis.set_ylabel(r"$\widetilde{\Delta t}_{\mathrm{record}}/\Delta t_{\mathrm{ref}}$")
    axes[0].set_xlabel(r"$-\int\Omega_y\,\mathrm{d}t\;(\mathrm{deg})$ (proxy)")
    axes[1].set_xlabel(r"$C_{z,\mathrm{lab}}$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=.76, bottom=.20, wspace=.3)
    save_figure(fig, output_dir / "state_threshold_screen", config)

    columns = [
        ("heading_from_matrix_deg", r"$\psi_{\mathrm{matrix}}\;(\mathrm{deg})$"),
        ("vertical_axis_tilt_deg", r"$\theta_{y,\mathrm{tilt}}\;(\mathrm{deg})$"),
        ("com_to_nearest_spanwise_plane", r"$d_{\mathrm{COM},z}$ (not surface gap)"),
        ("probe_grid_dz", r"$\Delta z_{\mathrm{probe}}$"),
    ]
    if any(column in history for history in histories.values() for column, _ in columns):
        fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.6), sharex=True)
        for axis, (column, label) in zip(axes.flat, columns, strict=True):
            for case, history in histories.items():
                if column in history:
                    axis.plot(history.time, history[column], color=COLORS[case], label=LABELS[case])
            axis.axvline(onset, color="0.3", ls="--", lw=.6)
            axis.set_ylabel(label)
            axis.set_xlim(left=0)
        for axis in axes[-1]:
            axis.set_xlabel(r"$t\;(\mathrm{s})$")
        fig.subplots_adjust(top=.95, bottom=.11, hspace=.25, wspace=.35)
        save_figure(fig, output_dir / "rigid_and_boundary_context", config)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    histories, case_audits, event_tables = {}, {}, []
    for case_id, folders in CASE_FOLDERS.items():
        candidates = [args.case_root / folder for folder in folders]
        roots = [path for path in candidates if (path / "KINEMATICS.TXT").is_file()]
        if not roots:
            if case_id == "freq_original":
                continue
            raise FileNotFoundError(f"Missing {case_id}: expected one of {candidates}")
        if len(roots) > 1:
            raise ValueError(f"Ambiguous {case_id} inputs: {roots}")
        root = roots[0]
        raw, audit = load_history(root / "KINEMATICS.TXT")
        force_path = root / "FORCE1.TXT"
        if force_path.is_file():
            force = read_force_file(force_path, validate_totals=False)
            force_time = force.time.to_numpy()
            indices = np.searchsorted(force_time, raw.time)
            indices = np.clip(indices, 0, len(force_time)-1)
            previous = np.maximum(indices-1, 0)
            use_previous = abs(force_time[previous]-raw.time) < abs(force_time[indices]-raw.time)
            indices = np.where(use_previous, previous, indices)
            same_times = bool(np.allclose(force_time[indices], raw.time, rtol=0, atol=2.0e-8))
            unit_steps = bool(np.all(np.diff(force.iteration.to_numpy()[indices]) == 1))
            audit["cadence_check"] = {
                "force_times_match_kinematics": bool(same_times),
                "force_iterations_consecutive": unit_steps,
                "record_spacing_is_per_iteration": bool(same_times and unit_steps),
                "extra_force_records": len(force)-len(raw),
            }
        history = uniform_history(raw, case_id, frequency=args.frequency,
                                  sample_step=args.sample_step, smooth_duration=args.smooth_duration)
        history, geometry = enrich_geometry_context(
            history, root, frame_time_scale=args.frame_time_scale,
            nose_body_x=args.nose_body_x,
            grid_size=None if args.grid_size is None else tuple(args.grid_size),
        )
        events, baseline = detect_collapses(history, baseline=tuple(args.baseline),
                                           search_start=args.baseline[1], ratio=args.collapse_ratio)
        history["record_dt_ratio"] = history.record_dt_median / baseline
        histories[case_id] = history
        case_audits[case_id] = {**audit, **geometry, "baseline_record_dt": baseline,
                               "collapse_event_count": len(events)}
        event_tables.append(events)
        print(f"{case_id}: {len(raw)} records, {len(events)} collapse candidates; pose={geometry['rigid_pose']}", flush=True)

    nonempty_events = [table for table in event_tables if not table.empty]
    events = pd.concat(nonempty_events, ignore_index=True) if nonempty_events else event_tables[0]
    pd.concat(histories.values(), ignore_index=True).to_csv(args.output_dir / "context_histories.csv", index=False)
    events.to_csv(args.output_dir / "collapse_events.csv", index=False)
    matches = match_scalar_controls(histories, target_time=args.onset_time)
    matches.to_csv(args.output_dir / "onset_scalar_control_matches.csv", index=False)
    match_full_orientation(histories, args.onset_time).to_csv(
        args.output_dir / "full_orientation_control_matches.csv", index=False
    )
    earlier_clock_visits(histories["freq_v2"], args.onset_time, args.frequency).to_csv(
        args.output_dir / "same_clock_prior_visits.csv", index=False
    )
    sensitivity = []
    for case_id, history in histories.items():
        for threshold in (.25, .35, .50):
            selected, _ = detect_collapses(history, baseline=tuple(args.baseline),
                                            search_start=args.baseline[1], ratio=threshold)
            sensitivity.append({"case_id": case_id, "collapse_ratio": threshold,
                                "event_count": len(selected),
                                "first_start_time": None if selected.empty else float(selected.start_time.min())})
    pd.DataFrame(sensitivity).to_csv(args.output_dir / "detection_sensitivity.csv", index=False)
    # Suggested frame IDs are explicitly filename-time estimates, not H5/T matches.
    windows = [{"source": "reported_visual_onset", "start": args.onset_time-.04,
                "end": args.onset_time+.06}]
    for _, event in events.loc[events.case_id.eq("freq_v2")].iterrows():
        windows.append({"source": "spacing_collapse", "start": event.start_time-.02,
                        "end": event.end_time+.02})
    frames = []
    for window in windows:
        for frame_id in range(max(0, int(np.floor(window["start"] / args.frame_time_scale))),
                              int(np.ceil(window["end"] / args.frame_time_scale)) + 1):
            frames.append({"frame_id_estimate": frame_id,
                           "time_estimate": frame_id * args.frame_time_scale,
                           "selection_source": window["source"]})
    pd.DataFrame(frames).drop_duplicates().to_csv(args.output_dir / "candidate_dense_frames.csv", index=False)

    metadata = {
        "case_root": str(args.case_root.resolve()), "cases": case_audits,
        "base_frequency": args.frequency, "frequency_ratio": 1.2,
        "reported_visual_onset": args.onset_time, "baseline_window": args.baseline,
        "sample_step": args.sample_step, "smooth_duration": args.smooth_duration,
        "collapse_ratio": args.collapse_ratio, "minimum_event_duration": .005,
        "merge_gap": .012, "frame_time_scale": args.frame_time_scale,
        "spanwise_boundary_condition": "free-slip (confirmed by user)",
        "limitations": [
            "No filtering or approval-window clipping; diagnostics include suspect data.",
            "Record spacing is a time-step proxy, not an independent flow-onset measurement.",
            "Centered smoothing blurs event times by approximately half its window.",
            "Integrated OMGy is not a full 3D heading when pitch/roll occur.",
            "COM distance is not the deformed surface-to-wall clearance.",
            "Scalar matches cannot establish causality or match full multivariate states.",
            "No comparison of pressure/Q magnitudes from legacy yaw-only sparse ROIs.",
        ],
    }
    (args.output_dir / "audit_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    config = load_project_config(args.config_dir)
    config["audit_frequency"] = args.frequency
    apply_plot_style(config)
    context_plots(histories, events, args.output_dir, config, args.onset_time)
    print(f"Audit written to {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()

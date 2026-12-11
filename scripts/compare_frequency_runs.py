#!/usr/bin/env python3
"""Compare unfiltered frequency-run histories and numerical-warning indicators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from review_freq_v3 import ROOT, isolated_paths, run_step
from stingray_pp.config import load_project_config
from stingray_pp.instability_context import load_history, uniform_history, detect_collapses
from stingray_pp.legacy_diagnostics import completed_cycle_averages
from stingray_pp.paths import get_raw_case_dir
from stingray_pp.plotting import apply_plot_style, format_axes, save_figure
from stingray_pp.processed_io import load_processed_case


CASES = ["freq_v2", "freq_v3"]
STYLES = {"freq_v2": dict(color="#0072B2", linestyle="--", label="Previous (v2)"),
          "freq_v3": dict(color="#5F5687", linestyle="-", label="Corrected (v3)")}
METRICS = [
    ("kinematics", "U_forward", r"$U~(L~\mathrm{s}^{-1})$"),
    ("kinematics", "U_lateral_maneuver", r"$W~(L~\mathrm{s}^{-1})$"),
    ("kinematics", "yaw_rate_maneuver", r"$-\Omega_y~(\mathrm{s}^{-1})$"),
    ("force_total", "Fx", r"$F_x$"),
    ("force_total", "Fz", r"$F_z$"),
    ("power_total", "P_input", r"$P_{\mathrm{in}}$"),
    ("moment", "yaw_moment_signed", r"$M_{\mathrm{yaw}}$"),
]


def window_samples(df, column, start, end):
    work = df[["time", column]].dropna().sort_values("time").drop_duplicates("time", keep="last")
    x, y = work.time.to_numpy(), work[column].to_numpy()
    if end <= start or start < x[0] - 1.e-8 or end > x[-1] + 1.e-8:
        raise ValueError(f"Unsupported interval [{start}, {end}] for {column}")
    interior = (x > start) & (x < end)
    return (np.r_[start, x[interior], end],
            np.r_[np.interp(start, x, y), y[interior], np.interp(end, x, y)])


def signal_statistics(df, column, start, end):
    """Time-weighted moments and raw extrema, plus fixed-duration changes."""
    x, y = window_samples(df, column, start, end)
    mean = np.trapezoid(y, x) / (end - start)
    grid = np.arange(start, end + 1.e-12, 0.0001)
    signal = np.interp(grid, x, y)
    changes = np.abs(signal[50:] - signal[:-50])
    return dict(mean=float(mean), rms=float(np.sqrt(np.trapezoid(y*y, x)/(end-start))),
                min=float(y.min()), max=float(y.max()),
                max_abs=float(abs(y).max()), peak_time=float(x[np.argmax(abs(y))]),
                max_abs_change_5ms=float(changes.max()) if len(changes) else np.nan)


def finish_figure(fig, axes, config, output, name):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.subplots_adjust(top=.88, hspace=.42, wspace=.32)
    save_figure(fig, output / name, config)


def history_figure(config, bundles, metrics, output, name, period, start=0., cases=CASES):
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.65))
    for ax, (table, column, label) in zip(axes.flat, metrics):
        for case in cases:
            df = bundles[case][table]
            if start:
                df = df.loc[df.time >= start]
            ax.plot(df.time / period, df[column], linewidth=.6, **STYLES[case])
        ax.axvline(1.4 / period, color=".5", linewidth=.4, linestyle=":")
        format_axes(ax, config, xlabel=r"$t/T$", ylabel=label, xlim=(start/period, None))
    finish_figure(fig, axes, config, output, name)


def plot_comparison(config, bundles, contexts, output, period, common_end):
    apply_plot_style(config)
    response = [*METRICS[:3], ("kinematics", "yaw_angle_maneuver_deg",
                              r"$-\int\Omega_y\,\mathrm{d}t~(\mathrm{deg})$")]
    history_figure(config, bundles, response, output, "response_histories", period)
    loads = [METRICS[3], METRICS[4], METRICS[6], METRICS[5]]
    history_figure(config, bundles, loads, output, "raw_force_moment_power", period)
    history_figure(config, bundles, loads, output, "raw_force_moment_power_after_1p3s",
                   period, start=1.3)
    history_figure(config, bundles, loads, output, "corrected_raw_loads_closeup",
                   period, start=1.3, cases=["freq_v3"])

    fig, axes = plt.subplots(3, 2, figsize=(6.85, 6.4))
    for ax, (table, column, label) in zip(axes.flat, METRICS[:6]):
        for case in CASES:
            avg = completed_cycle_averages(bundles[case][table], [column])
            ax.plot(avg.cycle_center, avg[column], marker="o", markersize=3.,
                    linewidth=.6, **STYLES[case])
        ax.axvline(common_end/period, color=".6", linewidth=.4, linestyle=":")
        format_axes(ax, config, xlabel=r"$n+1/2$", ylabel=label, xlim=(0., None))
    finish_figure(fig, axes, config, output, "completed_cycle_comparison")

    specs = [("record_dt", r"$\Delta t~(\mathrm{ms})$", 1000.),
             ("record_dt_median", r"$\widetilde{\Delta t}/\Delta t_{\mathrm{ref}}$", None)]
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 4.65))
    for ax, (column, label, scale) in zip(axes[0], specs):
        for case in CASES:
            h, reference = contexts[case]
            ax.plot(h.cycle, h[column]*(scale if scale else 1./reference),
                    linewidth=.6, **STYLES[case])
        ax.set_yscale("log")
        format_axes(ax, config, xlabel=r"$t/T$", ylabel=label, xlim=(0., None))
        ax.axvline(1.4/period, color=".5", linewidth=.4, linestyle=":")
    axes[0, 1].axhline(.35, color=".5", linewidth=.4, linestyle=":")
    for ax, column, label in [(axes[1, 0], "A_forward", r"$a_x~(L~\mathrm{s}^{-2})$"),
                              (axes[1, 1], "A_lateral_maneuver", r"$a_z~(L~\mathrm{s}^{-2})$")]:
        for case in CASES:
            df = bundles[case]["kinematics"]
            df = df.loc[df.time >= 1.3]
            ax.plot(df.cycle, df[column], linewidth=.6, **STYLES[case])
        format_axes(ax, config, xlabel=r"$t/T$", ylabel=label, xlim=(1.3/period, None))
    finish_figure(fig, axes, config, output, "step_spacing_and_acceleration")


def markdown_table(frame):
    text = ["| " + " | ".join(frame.columns) + " |",
            "| " + " | ".join(["---"]*len(frame.columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        text.append("| " + " | ".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", default=str(ROOT / "configs/paths.local.yaml"))
    parser.add_argument("--output", type=Path, default=ROOT / "output/freq_v2_vs_v3")
    parser.add_argument("--skip-processing", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = load_project_config(ROOT / "configs", paths_file=args.paths)
    path_file = output / "paths.yaml"
    path_file.write_text(yaml.safe_dump(isolated_paths(config["paths_data"], output)))
    for case in CASES:
        if args.skip_processing:
            continue
        run_step("process_"+case, [sys.executable, "scripts/process_txt_metrics.py", "--paths", str(path_file),
                 "--case", case, "--start-cycle", "1", "--end-cycle", "4",
                 "--disable-power-cleaning", "--require-force", "--require-power",
                 "--require-moment", "--require-kinematics", "--strict", "--show-traceback"], output)
    config = load_project_config(ROOT / "configs", paths_file=path_file)
    period = float(config["cases_data"]["metadata"]["time_period"])
    bundles = {case: load_processed_case(config, case, required=True) for case in CASES}
    for case in CASES:
        if "P_is_outlier" in bundles[case]["power_total"]:
            raise ValueError(f"{case}: comparison requires power processed without despiking")
    common_end = min(b[table].time.max() for b in bundles.values()
                     for table in ["kinematics", "force_total", "power_total", "moment"])
    full_end = int(np.floor(common_end/period))
    windows = {"common_post_startup": (period, common_end), "pre_onset": (.8, 1.3),
               "post_onset_common": (1.4, common_end),
               "last_common_full_cycle": ((full_end-1)*period, full_end*period)}
    rows = []
    for case, bundle in bundles.items():
        for window, (start, end) in windows.items():
            for table, column, _ in METRICS:
                rows.append(dict(case=case, window=window, metric=column, start=start, end=end,
                                 **signal_statistics(bundle[table], column, start, end)))
    stats = pd.DataFrame(rows)
    stats.to_csv(output / "window_statistics.csv", index=False)
    endpoints, cycle_tables = [], []
    for case, bundle in bundles.items():
        endpoints.append(dict(case=case, time=common_end, cycle=common_end/period, **{
            column: float(np.interp(common_end, bundle["kinematics"].time, bundle["kinematics"][column]))
            for column in ["U_forward", "U_lateral_maneuver", "yaw_rate_maneuver",
                           "yaw_angle_maneuver_deg", "U_horizontal"]}))
        for table, column, _ in METRICS:
            means = completed_cycle_averages(bundle[table], [column]).rename(columns={column: "value"})
            cycle_tables.append(means.assign(case=case, metric=column))
    endpoints = pd.DataFrame(endpoints)
    endpoints.to_csv(output / "matched_endpoint.csv", index=False)
    pd.concat(cycle_tables, ignore_index=True).to_csv(output / "cycle_averages.csv", index=False)
    events, spacing, contexts = [], [], {}
    for case in CASES:
        raw = get_raw_case_dir(config, case)
        history, audit = load_history(raw / "KINEMATICS.TXT")
        context = uniform_history(history, case, frequency=1./period)
        episodes, reference = detect_collapses(context)
        contexts[case] = (context, reference)
        events.append(episodes)
        selected = history.loc[history.time.between(1.4, common_end), "record_dt"]
        spacing.append(dict(case=case, end_time=audit["last_time"], reference_dt=reference,
                            collapse_count=len(episodes),
                            common_post_onset_min_dt=selected.min(),
                            common_post_onset_median_dt=selected.median(),
                            min_smoothed_dt_ratio_after_1p3=float(
                                context.loc[context.time>=1.3, "record_dt_median"].min()/reference)))
        force = bundles[case]["force_total"]
        if not (np.diff(force.iteration) == 1).all() or len(force) != len(history):
            raise ValueError(f"{case}: record spacing cannot be assumed to be solver stepping")
        if not np.allclose(force.time, history.time, rtol=0., atol=1.e-7):
            raise ValueError(f"{case}: force and kinematics cadence mismatch")
    nonempty_events = [frame for frame in events if not frame.empty]
    (pd.concat(nonempty_events, ignore_index=True) if nonempty_events else events[0]).to_csv(
        output / "step_collapse_episodes.csv", index=False)
    spacing = pd.DataFrame(spacing)
    spacing.to_csv(output / "step_spacing_summary.csv", index=False)
    plot_comparison(config, bundles, contexts, output, period, common_end)
    comparison = stats.loc[stats.window == "post_onset_common"].pivot(
        index="metric", columns="case", values="mean").reset_index()
    comparison["change_percent"] = 100.*(comparison.freq_v3/comparison.freq_v2-1.)
    peaks = stats.loc[(stats.window == "post_onset_common") & stats.metric.isin(["Fx", "Fz", "P_input"])][
        ["case", "metric", "max_abs", "max_abs_change_5ms", "peak_time"]]
    report = (
        "# Previous vs Corrected Frequency Run\n\n"
        f"Common raw-data interval ends at t={common_end:.9f} s, t/T={common_end/period:.6f}. "
        "The current local v2 TXT copy is shorter than the later remote-context history "
        "reviewed previously; no unmatched late endpoint is used here. "
        "All force/power/moment values use the final coupling subiteration. "
        "Power components are NOT despiked: P_input=abs(Px+Py+Pz). "
        "All histories are plotted without anomaly removal or approved-window clipping.\n\n"
        "## Matched Endpoint\n\n" + markdown_table(endpoints) + "\n\n"
        "## Common Post-Onset Means\n\n"
        f"Time-integrated means over 1.4 <= t <= {common_end:.9f} s, not record-count means.\n\n"
        + markdown_table(comparison) + "\n\n## Raw Peak and Short-Time Change Checks\n\n"
        + markdown_table(peaks) + "\n\n## Step-Size Checks\n\n"
        + markdown_table(spacing) + "\n\n"
        "Force iterations are consecutive and their times match KINEMATICS, so saved "
        "record spacing represents solver steps in these copies. The existing collapse "
        "detector uses a 21-ms running median on a 1-ms physical-time grid; reference "
        "spacing is its median over 0.8--1.3 s. A collapse is below 0.35 reference "
        "after 1.3 s, lasting at least 5 ms; gaps up to 12 ms are merged. This smoothing "
        "is solely for event detection, not removal of signal values. See episode CSV.\n\n"
        "Short-time changes compare interpolated raw signals 5 ms apart on a 0.1-ms "
        "uniform grid; native extrema are retained separately. These statistics detect "
        "rapid variation, not its physical or numerical cause. The cycle-comparison "
        "dotted line marks the end of the common raw record; history dotted lines "
        "mark the old t=1.4-s onset. Cycle markers after the common record belong only to v3.\n\n"
        "## Interpretation Limits\n\n"
        "The solver changes alter rotation, frame handling, fin classification and power/moment "
        "accumulation. Differences are changes in the recorded simulation response, not a "
        "controlled measurement of one isolated fix or a validated efficiency gain. "
        "Reported -Omega_y is compared as saved; its time integral is a proxy, not the "
        "actual heading. The old orientation advanced inconsistently with its saved rates; "
        "do not scale v2 rates to compensate. No new H5 or rigid restarts are present, "
        "so smooth global histories alone cannot prove complete removal of a local jet.\n\n"
        "The earlier four-case review inadvertently retained the processor's default "
        "one-sided power despiking, despite disabling plot-level filters. That processing "
        "option has now been exposed and disabled in both review drivers; the review "
        "suite is regenerated with raw power.\n\n## Figures\n\n"
        + "\n".join(f"- [{p.stem.replace('_',' ')}]({p.name})" for p in sorted(output.glob("*.pdf")))
        + "\n"
    )
    (output / "README.md").write_text(report)
    (output / "metadata.json").write_text(json.dumps(dict(
        cases=CASES, common_end_time=common_end, base_period=period, windows=windows,
        power_despiking=False, case_filters=False, endpoint_is_matched=True), indent=2))
    print(report)


if __name__ == "__main__":
    main()

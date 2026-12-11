#!/usr/bin/env python3
"""Regenerate startup diagnostics with corrected frequency data in isolation."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from stingray_pp.config import load_project_config
from stingray_pp.io_txt import read_kinematics_file
from stingray_pp.paths import get_raw_case_dir
from stingray_pp.processed_io import load_processed_case


ROOT = Path(__file__).resolve().parents[1]
CASES = ["startup_inline", "startup_phase", "startup_amp", "freq_v3"]
STUDY = "startup_asymmetry_study"
GEOMETRY = ROOT / "output/simulation_setup_audit/archive_inputs/freq_v2/geom/fish.UCD"
FEATURED = {
    "Kinematics and full trajectory": "legacy_recreated/trajectory/trajectory_velocity_comparison",
    "Streamwise force cycle averages": "legacy_recreated/force/force_x_fin_cycle_averages",
    "Spanwise force cycle averages": "legacy_recreated/force/force_z_fin_cycle_averages",
    "Fin-wise power cycle averages": "legacy_recreated/power/power_fin_cycle_averages",
    "Yaw cycle response": "legacy_recreated/kinematics/yaw_cycle_variation",
    "Base-period force and moment phases": "phase_analysis/base_period/phase_force_moment",
    "Normalized cause-response chain": "phase_analysis/base_period/gait_response/normalized_cause_response_chain",
}


def isolated_paths(paths_data: dict, output: Path) -> dict:
    """Keep raw inputs unchanged and redirect every output root."""
    result = {**paths_data, "paths": dict(paths_data["paths"])}
    for key, directory in [
        ("data_root", "."), ("processed_root", "processed"),
        ("figures_root", "figures"), ("tecplot_exports_root", "tecplot_exports"),
    ]:
        result["paths"][key] = str((output / directory).resolve())
    # Resolve relative inputs before the run-local YAML changes directory.
    for key in ["raw_root", "sample_data_root"]:
        if key in result["paths"]:
            result["paths"][key] = str((ROOT / result["paths"][key]).resolve())
    return result


def run_step(name: str, command: list[str], output: Path) -> None:
    log = output / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running {name}; log: {log}", flush=True)
    env = dict(os.environ)
    env.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(output / ".mplconfig"),
               PYTHONDONTWRITEBYTECODE="1")
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        print(log.read_text()[-12000:], flush=True)
        raise RuntimeError(f"{name} failed ({result.returncode}); see {log}")


def write_catalog(config: dict, output: Path, last_cycle: int) -> None:
    figures = output / "figures/diagnostics" / STUDY
    pngs = sorted(path for path in figures.rglob("*.png") if "frames" not in path.parts)
    frames = sorted(path for path in figures.rglob("*.png") if "frames" in path.parts)
    audit, endpoints = [], []
    for case in CASES:
        bundle = load_processed_case(config, case, required=True)
        for source in ["power_total", "power_right_pec", "power_left_pec"]:
            if "P_is_outlier" in bundle[source]:
                raise ValueError("Review power was despiked; rerun without --skip-processing")
        for name, df in bundle.items():
            if "time" not in df or df.empty:
                continue
            dt = np.diff(df["time"].to_numpy())
            audit.append(dict(case=case, table=name, rows=len(df),
                              start_time=df["time"].min(), end_time=df["time"].max(),
                              start_cycle=df["cycle"].min(), end_cycle=df["cycle"].max(),
                              dt_min=dt.min() if len(dt) else np.nan,
                              dt_max=dt.max() if len(dt) else np.nan))
        kin = bundle["kinematics"]
        endpoints.append({"case": case, **{
            key: kin[key].iloc[-1] for key in [
                "time", "cycle", "U_forward", "U_lateral_maneuver",
                "yaw_rate_maneuver", "forward_displacement", "lateral_displacement_maneuver",
            ]
        }})
    pd.DataFrame(audit).to_csv(output / "record_audit.csv", index=False)
    pd.DataFrame(endpoints).to_csv(output / "endpoint_summary.csv", index=False)

    note = (
        "Frequency uses the corrected freq_v3 solver; Inline, Amplitude and Phase "
        "use the older solver. These overlays are diagnostic trend comparisons, "
        "not a like-for-like corrected manuscript dataset. No anomaly filtering "
        "or old frequency cutoff is applied. Histories retain each full record. "
        f"Primary aggregate comparisons use complete base cycles 1 through {last_cycle - 1} "
        f"(1 <= t/T <= {last_cycle}); legacy scalar bars use the last common "
        f"complete cycle ({last_cycle - 1} <= t/T <= {last_cycle}). "
        "Cycle-resolved plots also show the startup cycle. "
        "Phase conditioning uses the base period for all cases, with additional "
        "modified-fin and beat-phase diagnostics for Frequency."
    )
    methods = (
        "Paper axes reverse simulation x and z. Forward speed is -Ux; maneuver "
        "velocity is -Uz; maneuver-aligned yaw rate is -OMGy. Yaw angle is the "
        "time integral of yaw rate, not an independently recovered attitude. "
        "Repeated force/power/moment coupling records use the final subiteration. "
        "Input power follows the existing |Px+Py+Pz| convention; it is not a "
        "new metabolic or efficiency model. Cycle means integrate the signal "
        "over completed base cycles. Absolute force imbalance uses mean |Fz,R| "
        "minus mean |Fz,L|. Filtered acceleration figures are explicitly "
        "smoothed companion views; unfiltered histories remain in kinematics. "
        "Prescribed gait is reconstructed from the archived fish.UCD and existing "
        "gait model (including its documented startup-derivative limitation), "
        "assuming unchanged prescribed geometry/parameters. No freq_v3 H5 or "
        "rigid restart files were provided: these figures cannot certify removal "
        "of the spurious jet or provide new pressure/vortex visualizations."
    )
    body = ["<!doctype html><html lang='en'><meta charset='utf-8'>",
            "<title>Corrected frequency review</title><style>",
            "body{font:16px Georgia,serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#222}",
            "p{max-width:90ch;line-height:1.5}img{width:100%;height:auto}figure{margin:20px 0}",
            "nav{line-height:1.9}section{border-top:1px solid #bbb;margin-top:28px}",
            "a{color:#374b75}h1{font-size:28px}h2{font-size:22px}",
            "</style><h1>Corrected Frequency: Startup Review</h1>",
            f"<p>{html.escape(note)}</p><h2>Methods and Limits</h2>",
            f"<p>{html.escape(methods)}</p>",
            f"<p>{len(pngs)} static plots (PNG and PDF); {len(frames)} animation frames. "
            "<a href='record_audit.csv'>Record audit</a> | "
            "<a href='endpoint_summary.csv'>Endpoint values</a></p>"]
    prefix = "figures/diagnostics/" + STUDY + "/"
    body.append("<h2>Start Here</h2><ul>" + "".join(
        f"<li><a href='{prefix}{path}.pdf'>{title}</a></li>"
        for title, path in FEATURED.items()) + "</ul>")
    body.append(f"<img src='{prefix}{FEATURED['Kinematics and full trajectory']}.png' "
                "alt='Full trajectory, forward speed, and spanwise speed'>")
    if frames:
        frame_root = "figures/diagnostics/" + STUDY + "/frames"
        body.append(f"<p>Frames: <a href='{frame_root}/trajectory/'>trajectory</a> | "
                    f"<a href='{frame_root}/forward_displacement/'>forward displacement</a> | "
                    f"<a href='{frame_root}/frames_manifest.csv'>time manifest</a></p>")
    groups: dict[str, list[Path]] = {}
    for path in pngs:
        group = str(path.relative_to(figures).parent)
        groups.setdefault(group, []).append(path)
    body.append("<nav>" + " | ".join(
        f"<a href='#group-{i}'>{html.escape(group)}</a>"
        for i, group in enumerate(groups)) + "</nav>")
    for i, (group, paths) in enumerate(groups.items()):
        body.append(f"<section id='group-{i}'><h2>{html.escape(group)}</h2>")
        for path in paths:
            relative = path.relative_to(output).as_posix()
            title = html.escape(path.stem.replace("_", " "))
            body.append(f"<figure><figcaption>{title} "
                        f"(<a href='{relative[:-4]}.pdf'>PDF</a>)</figcaption>"
                        f"<img loading='lazy' src='{relative}' alt='{title}'></figure>")
        body.append("</section>")
    body.append("</html>")
    (output / "index.html").write_text("\n".join(body))
    (output / "README.md").write_text(
        "# Corrected Frequency Review\n\n" + note + "\n\n"
        "Open [the plot catalog](index.html) to browse all static figures.\n\n"
        "## Start Here\n\n" + "\n".join(
            f"- [{title}]({prefix}{path}.pdf)" for title, path in FEATURED.items()) + "\n\n"
        "## Methods and Limits\n\n" + methods + "\n\n"
        f"Static plots: {len(pngs)}. Animation frames: {len(frames)}.\n\n"
        "Reproduce from the repository root:\n\n```sh\n"
        "PYTHONPATH=src python3 scripts/review_freq_v3.py --paths configs/paths.local.yaml\n"
        "```\n\nAll outputs are isolated here; manuscript figures and processed data are unchanged.\n"
        "See `run_metadata.json`, `record_audit.csv`, `endpoint_summary.csv`, and `logs/`.\n"
    )
    print(f"Catalog: {output / 'index.html'} ({len(pngs)} plots, {len(frames)} frames)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", default=str(ROOT / "configs/paths.local.yaml"))
    parser.add_argument("--output", type=Path, default=ROOT / "output/freq_v3_review")
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    parser.add_argument("--frame-step-time", type=float, default=0.02)
    parser.add_argument("--skip-processing", action="store_true")
    parser.add_argument("--skip-frames", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    if args.frame_step_time <= 0:
        parser.error("--frame-step-time must be positive")
    config = load_project_config(ROOT / "configs", paths_file=args.paths)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    local_paths = output / "paths.yaml"
    local_paths.write_text(yaml.safe_dump(isolated_paths(config["paths_data"], output)))
    required = ["FORCE1.TXT", "RIGHT_PEC_F.TXT", "LEFT_PEC_F.TXT", "POWER1.TXT",
                "POWER1_LEFT.TXT", "POWER1_RIGHT.TXT", "MOMENT1.TXT", "KINEMATICS.TXT"]
    time_period = float(config["cases_data"]["metadata"]["time_period"])
    ends = []
    inputs = []
    for case in CASES:
        raw = get_raw_case_dir(config, case)
        for name in required:
            path = raw / name
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Required nonempty input: {path}")
            inputs.append({"case": case, "path": str(path), "size": path.stat().st_size,
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        kin = read_kinematics_file(raw / "KINEMATICS.TXT")
        if not np.isfinite(kin.to_numpy()).all() or not kin["time"].is_monotonic_increasing:
            raise ValueError(f"Nonfinite or nonmonotonic kinematics: {case}")
        ends.append(float(kin["time"].max()))
    last_cycle = int(np.floor(min(ends) / time_period + 1.e-8))
    if last_cycle <= 1:
        raise ValueError("Need at least two completed cycles for the common review window")
    if not args.geometry.is_file():
        raise FileNotFoundError(f"Prescribed-gait reference geometry: {args.geometry}")
    config = load_project_config(ROOT / "configs", paths_file=local_paths)
    if args.index_only:
        write_catalog(config, output, last_cycle)
        return
    common = ["--paths", str(local_paths), "--config-dir", str(ROOT / "configs")]
    if not args.skip_processing:
        for case in CASES:
            run_step(f"process_{case}", [sys.executable, "scripts/process_txt_metrics.py",
                     *common, "--case", case, "--start-cycle", "1", "--end-cycle", str(last_cycle),
                     "--require-force", "--require-power", "--require-moment", "--require-kinematics",
                     "--disable-power-cleaning",
                     "--strict", "--show-traceback"], output)
    categories = ["all", "stability", "legacy", "phase"]
    if not args.skip_frames:
        categories.append("frames")
    command = [sys.executable, "scripts/plot_metric_diagnostics.py", *common,
               "--study", STUDY, "--cases", *CASES, "--include-temporarily-excluded",
               "--categories", *categories, "--start-cycle", "0",
               "--cycle-average-start-cycle", "1", "--cycle-average-end-cycle", str(last_cycle),
               "--phase-start-cycle", "0", "--phase-end-cycle", str(last_cycle),
               "--phase-profile-start-cycle", "1", "--gait-geometry", str(args.geometry.resolve()),
               "--zoom-start-cycle", "3", "--zoom-end-cycle", str(last_cycle),
               "--frame-step-time", str(args.frame_step_time), "--frame-end-time", str(min(ends)),
               "--disable-temporary-filters", "--strict", "--show-traceback"]
    build_file = get_raw_case_dir(config, "freq_v3") / "BUILD.txt"
    (output / "run_metadata.json").write_text(json.dumps({
        "cases": CASES, "base_period": time_period, "common_completed_cycle_end": last_cycle,
        "history_end_times": dict(zip(CASES, ends)), "temporary_filters": False,
        "power_despiking": False,
        "old_frequency_cutoff_inherited": False, "plot_command": command,
        "geometry": str(args.geometry.resolve()), "geometry_is_archived_reference": True,
        "build_record": build_file.read_text() if build_file.exists() else None,
        "input_files": inputs,
    }, indent=2))
    run_step("diagnostics", command, output)
    run_step("gait", [sys.executable, "scripts/plot_gait_kinematics.py", *common,
             "--geometry", str(args.geometry.resolve()), "--study", STUDY,
             "--cases", *CASES, "--include-temporarily-excluded"], output)
    write_catalog(config, output, last_cycle)


if __name__ == "__main__":
    main()

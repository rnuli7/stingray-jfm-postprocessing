"""Remap a completed flow-event manifest onto exact solver HDF5 times."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stingray_pp.flow_event_manifest import (
    remap_manifest_h5_frames,
    write_flow_event_manifest,
)
from stingray_pp.h5_diagnostics.io import discover_frames


def _case_paths(values: list[str]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected CASE_ID=PATH, got {value!r}.")
        case_id, path = value.split("=", 1)
        paths[case_id] = Path(path).expanduser()
    return paths


def _infer_base_period(manifest: pd.DataFrame) -> float:
    cycle = pd.to_numeric(manifest["t_over_T"], errors="coerce")
    time = pd.to_numeric(manifest["time"], errors="coerce")
    valid = np.isfinite(cycle) & np.isfinite(time) & (np.abs(cycle) > 1.0e-12)
    if not valid.any():
        raise ValueError("Cannot infer the base period from manifest time and t_over_T.")
    period = float(np.median(time[valid] / cycle[valid]))
    if not np.isfinite(period) or period <= 0.0:
        raise ValueError(f"Invalid inferred base period: {period}")
    return period


def _infer_representative_cycle(manifest: pd.DataFrame) -> int:
    rows = manifest[manifest["match_type"] != "beat_matched"]
    cycles = pd.to_numeric(rows["cycle_index"], errors="coerce").dropna().astype(int)
    if cycles.empty:
        raise ValueError("Cannot infer the representative cycle from the manifest.")
    return int(cycles.mode().iloc[0])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stingray-flow-manifest-remap",
        description="Replace provisional manifest frame IDs using exact H5 T values.",
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--h5-dir",
        action="append",
        required=True,
        metavar="CASE_ID=PATH",
        help="H5 DATA directory; repeat once for every case in the manifest.",
    )
    parser.add_argument("--h5-pattern", default="V*.H5")
    parser.add_argument("--frame-time-scale", type=float, default=0.01)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frame_time_scale <= 0.0:
        raise ValueError("--frame-time-scale must be positive.")
    manifest_path = args.manifest.expanduser().resolve()
    manifest = pd.read_csv(manifest_path)
    case_ids = list(dict.fromkeys(manifest["case_id"].astype(str)))
    h5_dirs = _case_paths(args.h5_dir)
    missing = sorted(set(case_ids).difference(h5_dirs))
    extra = sorted(set(h5_dirs).difference(case_ids))
    if missing or extra:
        raise ValueError(f"H5 directory mismatch; missing={missing}, extra={extra}.")

    frames_by_case = {}
    for case_id in case_ids:
        directory = h5_dirs[case_id]
        if not directory.is_dir():
            raise FileNotFoundError(f"H5 directory does not exist: {directory}")
        frames = discover_frames(
            directory,
            pattern=args.h5_pattern,
            frame_time_scale=args.frame_time_scale,
        )
        if not frames:
            raise FileNotFoundError(
                f"No files matching {args.h5_pattern!r} in {directory}."
            )
        frames_by_case[case_id] = frames
        print(f"{case_id}: discovered {len(frames)} H5 frames", flush=True)

    remapped = remap_manifest_h5_frames(
        manifest,
        frames_by_case,
        frame_time_scale=args.frame_time_scale,
    )
    unresolved = remapped[
        (remapped["h5_match_status"] != "matched_h5_time")
        | ~remapped["h5_match_within_half_cadence"].astype(bool)
    ]
    if not unresolved.empty:
        summary = (
            unresolved.groupby(["case_id", "h5_match_status"])
            .size()
            .rename("count")
            .reset_index()
            .to_dict("records")
        )
        raise RuntimeError(
            "Exact H5 coverage is unavailable for one or more events: "
            f"{summary}. Supply a DATA directory covering the full manifest."
        )
    output_dir = args.output_dir or manifest_path.parent
    paths = write_flow_event_manifest(
        remapped,
        output_dir,
        study_id=args.study,
        representative_cycle=_infer_representative_cycle(remapped),
        base_period=_infer_base_period(remapped),
        frame_time_scale=args.frame_time_scale,
        h5_data_dirs={case_id: str(path) for case_id, path in h5_dirs.items()},
    )
    statuses = remapped["h5_match_status"].value_counts()
    print(
        "H5 status: "
        + ", ".join(f"{status}={int(count)}" for status, count in statuses.items())
    )
    for label, path in paths.items():
        print(f"{label.capitalize():20s} {path}")
    return 0


__all__ = ["build_parser", "main"]

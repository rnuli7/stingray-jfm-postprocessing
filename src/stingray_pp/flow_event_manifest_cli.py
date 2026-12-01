"""Command-line interface for the gait-response-flow event manifest."""

from __future__ import annotations

import argparse
from pathlib import Path

from stingray_pp.config import (
    get_case,
    get_study_case_ids,
    get_studies,
    load_project_config,
    validate_config,
)
from stingray_pp.flow_event_manifest import (
    build_flow_event_manifest,
    condition_manifest_bundles,
    discover_case_frames,
    latest_shared_flow_cycle,
    load_manifest_bundles,
    load_or_compute_gait_samples,
    write_flow_event_manifest,
)
from stingray_pp.paths import get_study_figures_dir, get_tecplot_case_export_dir
from stingray_pp.phase_utils import get_default_phase_bins, get_time_period


def _case_path_overrides(values: list[str] | None) -> dict[str, Path]:
    overrides: dict[str, Path] = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"Expected CASE_ID=PATH, got {value!r}.")
        case_id, path = value.split("=", 1)
        overrides[case_id] = Path(path).expanduser()
    return overrides


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stingray-flow-manifest",
        description="Build reproducible phase-, response-, gait-, and beat-matched flow events.",
    )
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--paths", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument(
        "--include-temporarily-excluded",
        action="store_true",
        help="Allow explicitly selected cases listed as temporarily excluded.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--output-subfolder", default="diagnostics")
    parser.add_argument("--gait-driver-csv", type=Path)
    parser.add_argument("--gait-geometry", type=Path)
    parser.add_argument(
        "--h5-dir",
        action="append",
        metavar="CASE_ID=PATH",
        help="Override an H5 DATA directory; repeat once per case.",
    )
    parser.add_argument("--h5-pattern", default="V*.H5")
    parser.add_argument("--frame-time-scale", type=float, default=0.01)
    parser.add_argument("--phase-bins", type=int)
    parser.add_argument("--representative-cycle", type=int)
    parser.add_argument("--start-cycle", type=float)
    parser.add_argument("--end-cycle", type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frame_time_scale <= 0.0:
        raise ValueError("--frame-time-scale must be positive.")

    config = load_project_config(args.config_dir, args.paths)
    validate_config(config)
    study_cases = get_study_case_ids(config, args.study, sort_by_plot_order=True)
    allowed_case_ids = list(study_cases)
    if args.include_temporarily_excluded:
        excluded = get_studies(config)[args.study].get(
            "temporarily_excluded_cases",
            {},
        )
        excluded_case_ids = (
            list(excluded)
            if isinstance(excluded, dict)
            else [str(case_id) for case_id in excluded]
        )
        allowed_case_ids.extend(excluded_case_ids)
    case_ids = study_cases if args.cases is None else list(args.cases)
    invalid = [case_id for case_id in case_ids if case_id not in allowed_case_ids]
    if invalid:
        raise ValueError(
            f"Cases {invalid} are not enabled for study {args.study!r}; "
            f"available: {allowed_case_ids}."
        )
    for case_id in case_ids:
        get_case(config, case_id)

    base_period = get_time_period(config)
    n_phase = get_default_phase_bins(config) if args.phase_bins is None else args.phase_bins
    if n_phase <= 1:
        raise ValueError("--phase-bins must be greater than one.")

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            get_study_figures_dir(
                config,
                args.study,
                subfolder=args.output_subfolder,
                create=True,
            )
            / "flow_event_manifest"
        )

    gait_driver_csv = args.gait_driver_csv
    if gait_driver_csv is None:
        candidate = (
            get_study_figures_dir(
                config,
                args.study,
                subfolder=args.output_subfolder,
            )
            / "phase_analysis"
            / "base_period"
            / "gait_response"
            / "gait_trailing_edge_driver_samples.csv"
        )
        if candidate.exists():
            gait_driver_csv = candidate

    bundles = load_manifest_bundles(config, case_ids, study_id=args.study)
    conditioned = condition_manifest_bundles(
        bundles,
        base_period=base_period,
        n_phase=n_phase,
        start_cycle=args.start_cycle,
        end_cycle=args.end_cycle,
    )
    gait_samples = load_or_compute_gait_samples(
        config,
        case_ids,
        conditioned,
        base_period=base_period,
        gait_driver_csv=gait_driver_csv,
        gait_geometry=args.gait_geometry,
    )
    representative_cycle = args.representative_cycle
    if representative_cycle is None:
        representative_cycle = latest_shared_flow_cycle(
            config,
            conditioned,
            case_ids,
            base_period=base_period,
            gait_samples=gait_samples if not gait_samples.empty else None,
        )
    if representative_cycle is None:
        raise ValueError("Could not identify a complete cycle shared by all requested data.")

    h5_overrides = _case_path_overrides(args.h5_dir)
    unknown_overrides = sorted(set(h5_overrides).difference(case_ids))
    if unknown_overrides:
        raise ValueError(f"--h5-dir specified unselected cases: {unknown_overrides}")
    frames_by_case, h5_data_dirs = discover_case_frames(
        config,
        case_ids,
        h5_dirs=h5_overrides,
        pattern=args.h5_pattern,
        frame_time_scale=args.frame_time_scale,
    )
    paraview_roots = {
        case_id: get_tecplot_case_export_dir(config, case_id) for case_id in case_ids
    }
    manifest = build_flow_event_manifest(
        config,
        conditioned,
        case_ids,
        base_period=base_period,
        gait_samples=gait_samples,
        frames_by_case=frames_by_case,
        paraview_roots=paraview_roots,
        representative_cycle=representative_cycle,
        frame_time_scale=args.frame_time_scale,
    )
    paths = write_flow_event_manifest(
        manifest,
        output_dir,
        study_id=args.study,
        representative_cycle=representative_cycle,
        base_period=base_period,
        frame_time_scale=args.frame_time_scale,
        h5_data_dirs=h5_data_dirs,
    )

    print(f"Study:                {args.study}")
    print(f"Cases:                {', '.join(case_ids)}")
    print(f"Representative cycle: {representative_cycle}")
    print(f"Selections:           {len(manifest)}")
    validity_counts = manifest["flow_validity"].value_counts()
    print(
        "Flow validity:       "
        + ", ".join(
            f"{status}={int(count)}" for status, count in validity_counts.items()
        )
    )
    print(f"Gait drivers:         {gait_driver_csv or args.gait_geometry or 'unavailable'}")
    for label, path in paths.items():
        print(f"{label.capitalize():20s} {path}")
    predicted = int((manifest["h5_match_status"] == "predicted_from_cadence").sum())
    if predicted:
        print(
            f"WARNING: {predicted} H5 selections are cadence predictions. "
            "Rerun where the case DATA directories are mounted."
        )
    return 0


__all__ = ["build_parser", "main"]

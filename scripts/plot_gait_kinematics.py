#!/usr/bin/env python3
"""Generate surface-resolved prescribed-gait diagnostics from ``fish.UCD``."""

from __future__ import annotations

import argparse
from pathlib import Path

from stingray_pp.config import (
    get_case,
    get_cases,
    get_studies,
    get_study_case_ids,
    load_project_config,
)
from stingray_pp.gait_kinematics import plot_gait_kinematics
from stingray_pp.paths import get_study_figures_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct the prescribed stingray surface kinematics."
    )
    parser.add_argument("--paths", required=True, help="Project paths YAML file.")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--geometry", required=True, help="Path to fish.UCD.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--study")
    target.add_argument("--case")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=None,
        help="Optional case subset when --study is used.",
    )
    parser.add_argument(
        "--include-temporarily-excluded",
        action="store_true",
        help="Include study cases currently excluded from flow-result plots.",
    )
    parser.add_argument("--phase-bins", type=int, default=64)
    parser.add_argument("--span-samples", type=int, default=161)
    parser.add_argument("--output-subfolder", default="diagnostics")
    args = parser.parse_args()
    if args.case and args.cases:
        parser.error("--cases can only be used with --study.")
    if args.phase_bins < 16:
        parser.error("--phase-bins must be at least 16.")
    if args.span_samples < 21:
        parser.error("--span-samples must be at least 21.")
    return args


def selected_cases(
    config: dict,
    args: argparse.Namespace,
) -> tuple[str, list[str]]:
    if args.case:
        case = get_case(config, args.case)
        return str(case["study"]), [args.case]

    study_id = str(args.study)
    case_ids = get_study_case_ids(config, study_id)
    study = get_studies(config)[study_id]
    excluded = study.get("temporarily_excluded_cases", {})
    if args.include_temporarily_excluded:
        for case_id in excluded:
            if case_id not in case_ids:
                case_ids.append(case_id)
    else:
        case_ids = [case_id for case_id in case_ids if case_id not in excluded]

    if args.cases:
        invalid = [case_id for case_id in args.cases if case_id not in case_ids]
        if invalid:
            raise ValueError(
                f"Selected cases are unavailable for {study_id}: {invalid}. "
                "Use --include-temporarily-excluded when appropriate."
            )
        case_ids = list(args.cases)

    case_config = get_cases(config)
    case_ids.sort(key=lambda case_id: case_config[case_id].get("plot_order", 999))
    return study_id, case_ids


def main() -> int:
    args = parse_args()
    config = load_project_config(args.config_dir, paths_file=args.paths)
    study_id, case_ids = selected_cases(config, args)
    output_dir = get_study_figures_dir(
        config,
        study_id,
        subfolder=args.output_subfolder,
        create=True,
    )
    print(f"study:      {study_id}")
    print(f"cases:      {case_ids}")
    print(f"geometry:   {Path(args.geometry).expanduser().resolve()}")
    print(f"output_dir: {output_dir / 'gait_kinematics'}")
    plot_gait_kinematics(
        config,
        args.geometry,
        output_dir,
        case_ids=case_ids,
        n_phase=args.phase_bins,
        n_span=args.span_samples,
    )
    print("Prescribed-gait plotting completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

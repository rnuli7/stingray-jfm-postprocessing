#!/usr/bin/env python3
"""
process_txt_metrics.py

Driver script for processing TXT files for the stingray JFM project.

For each case, this script reads:

    FORCE1.TXT
    RIGHT_PEC_F.TXT
    LEFT_PEC_F.TXT
    POWER1.TXT
    POWER1_RIGHT.TXT
    POWER1_LEFT.TXT
    MOMENT1.TXT
    KINEMATICS.TXT

Then it:

    1. transforms data to paper coordinates
    2. adds cycle/phase columns
    3. computes force, power, moment, kinematic, turning, and energy metrics
    4. saves processed CSVs per case
    5. saves one case-level metric summary
    6. optionally combines all cases into a study-level summary

Example usage:

    PYTHONPATH=src python scripts/process_txt_metrics.py \\
        --paths configs/paths.local.yaml \\
        --study post_steady_state_asymmetry_study

    PYTHONPATH=src python scripts/process_txt_metrics.py \\
        --paths configs/paths.local.yaml \\
        --case asym_amp
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Any

import pandas as pd

from stingray_pp.config import (
    get_case,
    get_cases,
    get_reference_case_id,
    get_study_case_ids,
    get_studies,
    load_project_config,
    validate_config,
)
from stingray_pp.paths import (
    ensure_case_output_dirs,
    get_processed_case_dir,
    get_study_processed_dir,
)

from stingray_pp.io_txt import (
    read_force_family_for_case,
    read_power_family_for_case,
    read_moment_for_case,
    read_kinematics_for_case,
)

from stingray_pp.coordinates import (
    transform_force_to_paper_coordinates,
    transform_power_to_paper_coordinates,
    transform_moment_to_paper_coordinates,
    transform_kinematics_to_paper_coordinates,
)

from stingray_pp.phase_utils import (
    add_cycle_phase_columns_from_config,
    assign_phase_bins_from_config,
    get_study_cycle_average_window,
    get_study_maneuver_signs,
    select_cycle_window,
)

from stingray_pp.force_metrics import (
    add_force_metrics_to_family,
    combine_force_family,
    compute_fin_force_imbalance,
)

from stingray_pp.energy_metrics import (
    add_power_metrics_to_family,
    compute_fin_power_imbalance,
    compute_combined_energy_efficiency_metrics,
)

from stingray_pp.moment_metrics import add_moment_metrics

from stingray_pp.kinematics_metrics import add_kinematic_maneuver_metrics

from stingray_pp.turning_metrics import (
    add_vehicle_turning_metrics,
    compute_turning_threshold_metrics,
)

from stingray_pp.metric_summary import (
    add_common_comparison_columns,
    add_reference_normalized_columns,
    build_case_metric_summary,
    combine_case_metric_summaries,
    save_case_metric_summary,
    save_study_metric_summary,
)


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------


def save_csv(df: pd.DataFrame | None, output_file: Path, index: bool = False) -> None:
    """
    Save dataframe if it is not None and not empty.
    """

    if df is None:
        return

    if df.empty:
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=index)
    print(f"  saved: {output_file}")


def add_time_metadata(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """
    Add cycle, phase, and phase-bin columns to a dataframe.
    """

    if df is None or df.empty:
        return df

    if "time" not in df.columns:
        return df

    df = add_cycle_phase_columns_from_config(df, config)
    df = assign_phase_bins_from_config(df, config)

    return df


def rebase_turning_window_for_thresholds(
    turn_df: pd.DataFrame,
    start_cycle: float | None,
    end_cycle: float | None,
) -> pd.DataFrame:
    """
    Select the analysis window and rebase cumulative turning quantities.

    This makes threshold metrics such as advance/transfer at 10 degrees relative
    to the beginning of the analysis window, rather than relative to t = 0.
    """

    if turn_df is None or turn_df.empty:
        return turn_df

    work = turn_df.copy()

    if start_cycle is not None or end_cycle is not None:
        work = select_cycle_window(
            work,
            start_cycle=0.0 if start_cycle is None else start_cycle,
            end_cycle=end_cycle,
            cycle_col="cycle",
        )

    if work.empty:
        return work

    rebase_cols = [
        "yaw_angle",
        "yaw_angle_maneuver",
        "yaw_angle_deg",
        "yaw_angle_maneuver_deg",
        "advance",
        "transfer",
        "vertical_excursion",
        "path_length_horizontal",
        "path_length_total",
    ]

    for col in rebase_cols:
        if col in work.columns:
            work[col] = work[col] - work[col].iloc[0]

    return work.reset_index(drop=True)


def process_force_data(
    config: dict[str, Any],
    case_id: str,
    processed_case_dir: Path,
    lateral_direction_sign: int,
    duplicate_policy: str,
    required: bool,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    """
    Read, transform, augment, and save force-family data.
    """

    force_data = read_force_family_for_case(
        config,
        case_id=case_id,
        duplicate_policy=duplicate_policy,
        required=required,
    )

    transformed: dict[str, pd.DataFrame] = {}

    for source, df in force_data.items():
        df = transform_force_to_paper_coordinates(df)
        df = add_time_metadata(df, config)
        transformed[source] = df

    transformed = add_force_metrics_to_family(
        transformed,
        lateral_direction_sign=lateral_direction_sign,
    )

    for source, df in transformed.items():
        save_csv(
            df,
            processed_case_dir / f"force_{source}_processed.csv",
        )

    combined = combine_force_family(transformed)
    save_csv(combined, processed_case_dir / "force_family_processed.csv")

    imbalance_df = None

    if "right_pec" in transformed and "left_pec" in transformed:
        imbalance_df = compute_fin_force_imbalance(
            transformed,
            lateral_direction_sign=lateral_direction_sign,
            merge_on=("iteration", "time", "cycle"),
        )
        save_csv(
            imbalance_df,
            processed_case_dir / "force_fin_imbalance_processed.csv",
        )

    return transformed, imbalance_df


def process_power_data(
    config: dict[str, Any],
    case_id: str,
    processed_case_dir: Path,
    duplicate_policy: str,
    input_power_mode: str,
    required: bool,
    clean_outliers: bool = True,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame | None]:
    """
    Read, transform, augment, and save power-family data.
    """

    power_data = read_power_family_for_case(
        config,
        case_id=case_id,
        duplicate_policy=duplicate_policy,
        required=required,
    )

    transformed: dict[str, pd.DataFrame] = {}

    for source, df in power_data.items():
        df = transform_power_to_paper_coordinates(df)
        df = add_time_metadata(df, config)
        transformed[source] = df

    transformed = add_power_metrics_to_family(
        transformed,
        input_power_mode=input_power_mode,
        clean_outliers=clean_outliers,
    )

    for source, df in transformed.items():
        save_csv(
            df,
            processed_case_dir / f"power_{source}_processed.csv",
        )

    combined = pd.concat(transformed.values(), ignore_index=True)
    save_csv(combined, processed_case_dir / "power_family_processed.csv")

    imbalance_df = None

    if "right_pec" in transformed and "left_pec" in transformed:
        imbalance_df = compute_fin_power_imbalance(
            transformed,
            merge_on=("iteration", "time", "cycle"),
        )
        save_csv(
            imbalance_df,
            processed_case_dir / "power_fin_imbalance_processed.csv",
        )

    return transformed, imbalance_df


def process_moment_data(
    config: dict[str, Any],
    case_id: str,
    processed_case_dir: Path,
    yaw_direction_sign: int,
    duplicate_policy: str,
    required: bool,
) -> pd.DataFrame:
    """
    Read, transform, augment, and save moment data.
    """

    moment_df = read_moment_for_case(
        config,
        case_id=case_id,
        duplicate_policy=duplicate_policy,
        required=required,
    )

    if moment_df.empty:
        return moment_df

    moment_df = transform_moment_to_paper_coordinates(moment_df)
    moment_df = add_time_metadata(moment_df, config)

    moment_df = add_moment_metrics(
        moment_df,
        yaw_direction_sign=yaw_direction_sign,
    )

    save_csv(moment_df, processed_case_dir / "moment_processed.csv")

    return moment_df


def process_kinematics_and_turning_data(
    config: dict[str, Any],
    case_id: str,
    processed_case_dir: Path,
    lateral_direction_sign: int,
    yaw_direction_sign: int,
    body_length: float | None,
    required: bool,
    thresholds_deg: list[float],
    start_cycle: float | None,
    end_cycle: float | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """
    Read, transform, augment, and save kinematics and turning metrics.
    """

    kin_df = read_kinematics_for_case(
        config,
        case_id=case_id,
        required=required,
        add_derived=True,
    )

    if kin_df.empty:
        return kin_df, pd.DataFrame(), None

    kin_df = transform_kinematics_to_paper_coordinates(
        kin_df,
        keep_original=False,
        add_displacements=True,
    )

    kin_df = add_time_metadata(kin_df, config)

    kin_df = add_kinematic_maneuver_metrics(
        kin_df,
        lateral_direction_sign=lateral_direction_sign,
        yaw_direction_sign=yaw_direction_sign,
        body_length=body_length,
    )

    save_csv(kin_df, processed_case_dir / "kinematics_processed.csv")

    turn_df = add_vehicle_turning_metrics(
        kin_df.copy(),
        lateral_direction_sign=lateral_direction_sign,
        yaw_direction_sign=yaw_direction_sign,
        body_length=body_length,
    )

    save_csv(turn_df, processed_case_dir / "turning_processed.csv")

    threshold_df = None

    if thresholds_deg:
        threshold_input = rebase_turning_window_for_thresholds(
            turn_df,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
        )

        if not threshold_input.empty:
            threshold_df = compute_turning_threshold_metrics(
                threshold_input,
                thresholds_deg=thresholds_deg,
            )
            save_csv(
                threshold_df,
                processed_case_dir / "turning_threshold_metrics.csv",
            )

    return kin_df, turn_df, threshold_df


def process_one_case(
    config: dict[str, Any],
    case_id: str,
    study_id: str,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """
    Process one case and return its one-row case metric summary.
    """

    case_info = get_case(config, case_id)

    print("")
    print("=" * 80)
    print(f"Processing case: {case_id}")
    print("=" * 80)

    processed_case_dir = get_processed_case_dir(
        config,
        case_id,
        create=True,
    )

    ensure_case_output_dirs(config, case_id)

    signs = get_study_maneuver_signs(config, study_id)
    lateral_direction_sign = signs["lateral_direction_sign"]
    yaw_direction_sign = signs["yaw_direction_sign"]

    if args.start_cycle is not None:
        start_cycle = args.start_cycle
    else:
        window = get_study_cycle_average_window(config, study_id)
        start_cycle = window.start

    if args.end_cycle is not None:
        end_cycle = args.end_cycle
    else:
        window = get_study_cycle_average_window(config, study_id)
        end_cycle = window.end

    print(f"  study: {study_id}")
    print(f"  output: {processed_case_dir}")
    print(f"  lateral_direction_sign: {lateral_direction_sign}")
    print(f"  yaw_direction_sign: {yaw_direction_sign}")
    print(f"  cycle-average window: start={start_cycle}, end={end_cycle}")

    force_data: dict[str, pd.DataFrame] | None = None
    force_imbalance_df: pd.DataFrame | None = None
    power_data: dict[str, pd.DataFrame] | None = None
    power_imbalance_df: pd.DataFrame | None = None
    moment_df: pd.DataFrame | None = None
    kin_df: pd.DataFrame | None = None
    turn_df: pd.DataFrame | None = None
    threshold_df: pd.DataFrame | None = None
    energy_summary: pd.DataFrame | None = None

    # ------------------------------------------------------------
    # Force
    # ------------------------------------------------------------

    try:
        force_data, force_imbalance_df = process_force_data(
            config=config,
            case_id=case_id,
            processed_case_dir=processed_case_dir,
            lateral_direction_sign=lateral_direction_sign,
            duplicate_policy=args.duplicate_policy,
            required=args.require_force,
        )
    except Exception as exc:
        if args.strict:
            raise
        print(f"  warning: force processing failed for {case_id}: {exc}")
        force_data = None
        force_imbalance_df = None

    # ------------------------------------------------------------
    # Power
    # ------------------------------------------------------------

    try:
        power_data, power_imbalance_df = process_power_data(
            config=config,
            case_id=case_id,
            processed_case_dir=processed_case_dir,
            duplicate_policy=args.duplicate_policy,
            input_power_mode=args.input_power_mode,
            required=args.require_power,
            clean_outliers=not args.disable_power_cleaning,
        )
    except Exception as exc:
        if args.strict:
            raise
        print(f"  warning: power processing failed for {case_id}: {exc}")
        power_data = None
        power_imbalance_df = None

    # ------------------------------------------------------------
    # Moment
    # ------------------------------------------------------------

    try:
        moment_df = process_moment_data(
            config=config,
            case_id=case_id,
            processed_case_dir=processed_case_dir,
            yaw_direction_sign=yaw_direction_sign,
            duplicate_policy=args.duplicate_policy,
            required=args.require_moment,
        )
    except Exception as exc:
        if args.strict:
            raise
        print(f"  warning: moment processing failed for {case_id}: {exc}")
        moment_df = None

    # ------------------------------------------------------------
    # Kinematics and turning
    # ------------------------------------------------------------

    try:
        kin_df, turn_df, threshold_df = process_kinematics_and_turning_data(
            config=config,
            case_id=case_id,
            processed_case_dir=processed_case_dir,
            lateral_direction_sign=lateral_direction_sign,
            yaw_direction_sign=yaw_direction_sign,
            body_length=args.body_length,
            required=args.require_kinematics,
            thresholds_deg=args.thresholds_deg,
            start_cycle=start_cycle,
            end_cycle=end_cycle,
        )
    except Exception as exc:
        if args.strict:
            raise
        print(f"  warning: kinematics/turning processing failed for {case_id}: {exc}")
        kin_df = None
        turn_df = None
        threshold_df = None

    # ------------------------------------------------------------
    # Combined energy summary
    # ------------------------------------------------------------

    try:
        if power_data is not None and "total" in power_data:
            force_total = None
            if force_data is not None and "total" in force_data:
                force_total = force_data["total"]

            energy_summary = compute_combined_energy_efficiency_metrics(
                power_df=power_data["total"],
                kinematics_df=kin_df,
                force_df=force_total,
                moment_df=moment_df,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
                lateral_direction_sign=lateral_direction_sign,
                yaw_direction_sign=yaw_direction_sign,
                input_power_mode=args.input_power_mode,
            )

            save_csv(
                energy_summary,
                processed_case_dir / "energy_summary.csv",
            )
    except Exception as exc:
        if args.strict:
            raise
        print(f"  warning: energy-summary processing failed for {case_id}: {exc}")
        energy_summary = None

    # ------------------------------------------------------------
    # Case-level summary
    # ------------------------------------------------------------

    case_summary = build_case_metric_summary(
        case_id=case_id,
        study_id=study_id,
        case_label=case_info.get("label", case_id),
        force_data=force_data,
        force_imbalance_df=force_imbalance_df,
        power_data=power_data,
        power_imbalance_df=power_imbalance_df,
        moment_df=moment_df,
        kinematics_df=kin_df,
        turning_df=turn_df,
        energy_summary=energy_summary,
        turning_threshold_summary=threshold_df,
        start_cycle=start_cycle,
        end_cycle=end_cycle,
        strict=args.strict,
        extra_metadata={
            "plot_order": case_info.get("plot_order", 999),
            "case_type": case_info.get("case_type", ""),
            "analysis_start_cycle": start_cycle,
            "analysis_end_cycle": end_cycle,
            "lateral_direction_sign": lateral_direction_sign,
            "yaw_direction_sign": yaw_direction_sign,
            "body_length": args.body_length,
        },
    )

    save_case_metric_summary(
        case_summary,
        processed_case_dir / "case_metric_summary.csv",
    )

    print(f"  completed case: {case_id}")

    return case_summary


def process_study(
    config: dict[str, Any],
    study_id: str,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """
    Process all cases in one study and save the study-level summary.
    """

    print("")
    print("#" * 80)
    print(f"Processing study: {study_id}")
    print("#" * 80)

    case_ids = get_study_case_ids(
        config,
        study_id,
        sort_by_plot_order=True,
    )

    study_summaries: list[pd.DataFrame] = []

    for case_id in case_ids:
        try:
            summary = process_one_case(
                config=config,
                case_id=case_id,
                study_id=study_id,
                args=args,
            )
            study_summaries.append(summary)

        except Exception as exc:
            print(f"ERROR processing case {case_id}: {exc}")

            if args.show_traceback:
                traceback.print_exc()

            if args.strict:
                raise

    if len(study_summaries) == 0:
        raise RuntimeError(f"No cases were successfully processed for study {study_id}.")

    study_summary = combine_case_metric_summaries(
        study_summaries,
        sort_by="plot_order",
    )

    reference_case = get_reference_case_id(config, study_id)

    if reference_case is not None:
        try:
            study_summary = add_reference_normalized_columns(
                study_summary,
                reference_case_id=reference_case,
            )
            study_summary = add_common_comparison_columns(
                study_summary,
                reference_case_id=reference_case,
            )
        except Exception as exc:
            print(f"  warning: could not add reference-normalized columns: {exc}")

    processed_study_dir = get_study_processed_dir(
        config,
        study_id,
        create=True,
    )

    output_file = processed_study_dir / f"{study_id}_metric_summary.csv"

    save_study_metric_summary(
        study_summary,
        output_file,
    )

    print("")
    print(f"Saved study-level summary: {output_file}")

    return study_summary


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process TXT-based metrics for stingray JFM cases."
    )

    parser.add_argument(
        "--config-dir",
        default="configs",
        help="Directory containing configuration YAML files.",
    )

    parser.add_argument(
        "--paths",
        required=True,
        help="Path to paths.local.yaml or paths.remote.yaml.",
    )

    group = parser.add_mutually_exclusive_group(required=True)

    group.add_argument(
        "--case",
        help="Process one case ID, e.g. asym_amp.",
    )

    group.add_argument(
        "--study",
        help=(
            "Process all cases in one study, e.g. "
            "post_steady_state_asymmetry_study."
        ),
    )

    group.add_argument(
        "--all-studies",
        action="store_true",
        help="Process all studies defined in studies.yaml.",
    )

    parser.add_argument(
        "--duplicate-policy",
        default="last",
        choices=["all", "first", "last", "mean"],
        help="How to handle repeated strong-coupling sub-iterations.",
    )

    parser.add_argument(
        "--input-power-mode",
        default="abs",
        choices=["abs", "positive", "negative_magnitude", "signed"],
        help="Definition of input power used for energy/cost metrics.",
    )

    parser.add_argument(
        "--disable-power-cleaning",
        action="store_true",
        help="Retain raw power components without the default one-sided Hampel despiking.",
    )

    parser.add_argument(
        "--start-cycle",
        type=float,
        default=None,
        help="Override cycle-average start cycle. Defaults to studies.yaml.",
    )

    parser.add_argument(
        "--end-cycle",
        type=float,
        default=None,
        help="Override cycle-average end cycle. Defaults to studies.yaml.",
    )

    parser.add_argument(
        "--body-length",
        type=float,
        default=1.0,
        help="Body length used for nondimensional turning metrics.",
    )

    parser.add_argument(
        "--thresholds-deg",
        type=float,
        nargs="*",
        default=[5.0, 10.0, 20.0, 30.0],
        help="Yaw-angle thresholds for advance/transfer metrics.",
    )

    parser.add_argument(
        "--require-force",
        action="store_true",
        help="Fail if force-family files are missing.",
    )

    parser.add_argument(
        "--require-power",
        action="store_true",
        help="Fail if power-family files are missing.",
    )

    parser.add_argument(
        "--require-moment",
        action="store_true",
        help="Fail if MOMENT1.TXT is missing.",
    )

    parser.add_argument(
        "--require-kinematics",
        action="store_true",
        help="Fail if KINEMATICS.TXT is missing.",
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop immediately if a case fails.",
    )

    parser.add_argument(
        "--show-traceback",
        action="store_true",
        help="Show full traceback for failed cases.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    config = load_project_config(
        config_dir=args.config_dir,
        paths_file=args.paths,
    )

    validate_config(config)

    if args.case is not None:
        cases = get_cases(config)

        if args.case not in cases:
            available = ", ".join(cases.keys())
            raise KeyError(
                f"Case '{args.case}' not found. Available cases: {available}"
            )

        case_info = get_case(config, args.case)
        study_id = case_info["study"]

        process_one_case(
            config=config,
            case_id=args.case,
            study_id=study_id,
            args=args,
        )

    elif args.study is not None:
        studies = get_studies(config)

        if args.study not in studies:
            available = ", ".join(studies.keys())
            raise KeyError(
                f"Study '{args.study}' not found. Available studies: {available}"
            )

        process_study(
            config=config,
            study_id=args.study,
            args=args,
        )

    elif args.all_studies:
        studies = get_studies(config)

        for study_id in studies:
            process_study(
                config=config,
                study_id=study_id,
                args=args,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())

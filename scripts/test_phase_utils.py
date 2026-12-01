#!/usr/bin/env python3

from stingray_pp.config import load_project_config, validate_config
from stingray_pp.io_txt import read_kinematics_for_case
from stingray_pp.phase_utils import (
    add_cycle_phase_columns_from_config,
    assign_phase_bins_from_config,
    get_study_cycle_window,
    select_study_cycle_window,
    summarize_phase_timing,
)


def main() -> None:
    config = load_project_config(
        config_dir="configs",
        paths_file="configs/paths.local.yaml",
    )

    validate_config(config)

    case_id = "asym_inline"
    study_id = "post_steady_state_asymmetry_study"

    df = read_kinematics_for_case(
        config,
        case_id=case_id,
        required=True,
        add_derived=True,
    )

    df = add_cycle_phase_columns_from_config(df, config)
    df = assign_phase_bins_from_config(df, config)

    print("Full timing summary:")
    print(summarize_phase_timing(df))

    window = get_study_cycle_window(config, study_id)
    print(f"\nStudy cycle window: start={window.start}, end={window.end}")

    df_window = select_study_cycle_window(df, config, study_id)

    print("\nWindowed timing summary:")
    print(summarize_phase_timing(df_window))

    print("\nData preview:")
    print(df_window[["time", "cycle", "phase", "phase_bin", "Ux", "Uz", "OMGy"]].head())


if __name__ == "__main__":
    main()

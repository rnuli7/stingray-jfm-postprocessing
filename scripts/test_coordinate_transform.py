#!/usr/bin/env python3

from stingray_pp.config import load_project_config, validate_config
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


def main() -> None:
    config = load_project_config(
        config_dir="configs",
        paths_file="configs/paths.local.yaml",
    )

    validate_config(config)

    case_id = "asym_inline"

    print(f"Testing coordinate transform for case: {case_id}")

    force_data = read_force_family_for_case(
        config,
        case_id,
        duplicate_policy="last",
        required=False,
    )

    for source, df in force_data.items():
        df_t = transform_force_to_paper_coordinates(df, keep_original=True)
        print(f"\nForce source: {source}")
        print(df_t[["time", "Fx_sim", "Fx", "Fz_sim", "Fz"]].head())

    power_data = read_power_family_for_case(
        config,
        case_id,
        duplicate_policy="last",
        required=False,
    )

    for source, df in power_data.items():
        df_t = transform_power_to_paper_coordinates(df, keep_original=True)
        print(f"\nPower source: {source}")
        print(df_t[["time", "Px_sim", "Px", "Pz_sim", "Pz", "P_sim", "P"]].head())

    moment_df = read_moment_for_case(
        config,
        case_id,
        duplicate_policy="last",
        required=False,
    )

    if not moment_df.empty:
        moment_t = transform_moment_to_paper_coordinates(
            moment_df,
            keep_original=True,
        )
        print("\nMoment")
        print(moment_t[["time", "Mx_sim", "Mx", "My", "Mz_sim", "Mz"]].head())

    kin_df = read_kinematics_for_case(
        config,
        case_id,
        required=False,
        add_derived=True,
    )

    if not kin_df.empty:
        kin_t = transform_kinematics_to_paper_coordinates(
            kin_df,
            keep_original=True,
            add_displacements=True,
        )
        print("\nKinematics")
        print(
            kin_t[
                [
                    "time",
                    "Ux_sim",
                    "Ux",
                    "Uz_sim",
                    "Uz",
                    "Cx_sim",
                    "Cx",
                    "dCx",
                    "Cz_sim",
                    "Cz",
                    "dCz",
                ]
            ].head()
        )


if __name__ == "__main__":
    main()
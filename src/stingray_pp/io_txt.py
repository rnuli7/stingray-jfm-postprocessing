"""
io_txt.py

Input/output utilities for text-based simulation outputs.

This module will eventually read several categories of TXT files, including:

    - Force files
    - Power files
    - Kinematics files
    - Other diagnostic output files

For now, this file supports force-type files:

    FORCE1.TXT
    RIGHT_PEC_F.TXT
    LEFT_PEC_F.TXT

Each force file has 11 columns:

    N, t,
    Fpx, Fvx, Fx,
    Fpy, Fvy, Fy,
    Fpz, Fvz, Fz

where:

    N   = iteration number
    t   = physical time in seconds
    Fp* = pressure-force contribution
    Fv* = viscous-force contribution
    F*  = total force contribution

Because the swimmer uses strong coupling, the same iteration may appear multiple
times. Usually, the final repeat is the converged value for that timestep.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Force-file definitions
# ---------------------------------------------------------------------


FORCE_COLUMNS: list[str] = [
    "iteration",
    "time",
    "Fpx",
    "Fvx",
    "Fx",
    "Fpy",
    "Fvy",
    "Fy",
    "Fpz",
    "Fvz",
    "Fz",
]


FORCE_FILE_NAMES: dict[str, str] = {
    "total": "FORCE1.TXT",
    "right_pec": "RIGHT_PEC_F.TXT",
    "left_pec": "LEFT_PEC_F.TXT",
}


DuplicatePolicy = Literal["all", "first", "last", "mean"]


# ---------------------------------------------------------------------
# Generic numeric reader
# ---------------------------------------------------------------------


def _read_numeric_table_from_text_file(
    file_path: str | Path,
    n_columns: int,
    columns: list[str],
) -> pd.DataFrame:
    """
    Read a whitespace-separated numeric text file.

    This reader is designed for files where one logical record may be split
    across multiple physical lines.

    Instead of reading line-by-line, it reads all numeric tokens and reshapes
    them into rows of n_columns.

    Parameters
    ----------
    file_path:
        Path to the text file.

    n_columns:
        Number of columns in one logical record.

    columns:
        Column names.

    Returns
    -------
    pandas.DataFrame
        Parsed numeric table.

    Raises
    ------
    FileNotFoundError
        If the input file does not exist.

    ValueError
        If the total number of numeric tokens is not divisible by n_columns.
    """

    file_path = Path(file_path).expanduser().resolve()

    if not file_path.exists():
        raise FileNotFoundError(f"Text file not found: {file_path}")

    text = file_path.read_text(encoding="utf-8", errors="replace")

    tokens = text.split()

    if len(tokens) == 0:
        raise ValueError(f"Text file is empty: {file_path}")

    if len(tokens) % n_columns != 0:
        raise ValueError(
            f"Could not reshape file into {n_columns}-column records.\n"
            f"File: {file_path}\n"
            f"Number of numeric tokens found: {len(tokens)}\n"
            f"Remainder after division by {n_columns}: {len(tokens) % n_columns}\n"
            "This usually means the file is incomplete, corrupted, or has a "
            "different column format than expected."
        )

    data = np.array(tokens, dtype=float).reshape((-1, n_columns))

    df = pd.DataFrame(data, columns=columns)

    return df


# ---------------------------------------------------------------------
# Force-file readers
# ---------------------------------------------------------------------


def read_force_file(
    file_path: str | Path,
    source: str = "total",
    duplicate_policy: DuplicatePolicy = "last",
    validate_totals: bool = True,
    total_tolerance: float = 1.0e-8,
) -> pd.DataFrame:
    """
    Read a force-type TXT file.

    Supported files:

        FORCE1.TXT
        RIGHT_PEC_F.TXT
        LEFT_PEC_F.TXT

    Parameters
    ----------
    file_path:
        Path to the force file.

    source:
        Name describing the source of the force data.
        Recommended values:

            "total"
            "right_pec"
            "left_pec"

    duplicate_policy:
        How to handle repeated iterations caused by strong coupling.

        Options:

            "all"
                Keep every strong-coupling sub-iteration.

            "last"
                Keep only the last occurrence of each iteration.
                This is the recommended default because the last repeat is
                normally the converged rigid-body-coupling result.

            "first"
                Keep only the first occurrence of each iteration.

            "mean"
                Average repeated entries for each iteration.

    validate_totals:
        If True, check that:

            Fx = Fpx + Fvx
            Fy = Fpy + Fvy
            Fz = Fpz + Fvz

    total_tolerance:
        Absolute tolerance used for the force-decomposition check.

    Returns
    -------
    pandas.DataFrame
        Force data.

    Output columns include:

        iteration
        time
        coupling_subiter
        n_coupling_subiters
        source
        Fpx, Fvx, Fx
        Fpy, Fvy, Fy
        Fpz, Fvz, Fz
    """

    df = _read_numeric_table_from_text_file(
        file_path=file_path,
        n_columns=len(FORCE_COLUMNS),
        columns=FORCE_COLUMNS,
    )

    # Iteration should be integer, even though it is read through a float array.
    df["iteration"] = df["iteration"].round().astype(int)

    # Record the source of the force data.
    df["source"] = source

    # Add strong-coupling sub-iteration index.
    # For each repeated iteration:
    #   coupling_subiter = 1, 2, 3, ...
    df["coupling_subiter"] = df.groupby("iteration").cumcount() + 1

    # Add number of coupling repeats for each timestep.
    df["n_coupling_subiters"] = df.groupby("iteration")["iteration"].transform("size")

    if validate_totals:
        _validate_force_decomposition(
            df,
            file_path=Path(file_path),
            tolerance=total_tolerance,
        )

    df = _apply_duplicate_policy(df, duplicate_policy=duplicate_policy)

    # Put bookkeeping columns near the front.
    front_cols = [
        "iteration",
        "time",
        "source",
        "coupling_subiter",
        "n_coupling_subiters",
    ]

    force_cols = [
        "Fpx",
        "Fvx",
        "Fx",
        "Fpy",
        "Fvy",
        "Fy",
        "Fpz",
        "Fvz",
        "Fz",
    ]

    df = df[front_cols + force_cols]

    return df.reset_index(drop=True)


def _apply_duplicate_policy(
    df: pd.DataFrame,
    duplicate_policy: DuplicatePolicy,
) -> pd.DataFrame:
    """
    Apply duplicate handling for repeated strong-coupling iterations.

    Parameters
    ----------
    df:
        Raw force dataframe with repeated iterations.

    duplicate_policy:
        One of:

            "all"
            "first"
            "last"
            "mean"

    Returns
    -------
    pandas.DataFrame
        Dataframe after duplicate handling.
    """

    valid_policies = {"all", "first", "last", "mean"}

    if duplicate_policy not in valid_policies:
        raise ValueError(
            f"Invalid duplicate_policy='{duplicate_policy}'. "
            f"Valid options are: {sorted(valid_policies)}"
        )

    if duplicate_policy == "all":
        return df.copy()

    if duplicate_policy == "first":
        return (
            df.sort_values(["iteration", "coupling_subiter"])
            .groupby("iteration", as_index=False)
            .first()
        )

    if duplicate_policy == "last":
        return (
            df.sort_values(["iteration", "coupling_subiter"])
            .groupby("iteration", as_index=False)
            .last()
        )

    if duplicate_policy == "mean":
        # For mean, average physical quantities over coupling sub-iterations.
        # Keep metadata in a sensible way.
        grouped = df.groupby("iteration", as_index=False)

        mean_df = grouped[
            [
                "time",
                "Fpx",
                "Fvx",
                "Fx",
                "Fpy",
                "Fvy",
                "Fy",
                "Fpz",
                "Fvz",
                "Fz",
            ]
        ].mean()

        meta_df = grouped[
            [
                "source",
                "n_coupling_subiters",
            ]
        ].first()

        mean_df["coupling_subiter"] = -1

        merged = mean_df.merge(meta_df, on="iteration", how="left")

        return merged

    # This line should never be reached because invalid policies are caught above.
    raise RuntimeError("Unexpected duplicate policy handling failure.")


def _validate_force_decomposition(
    df: pd.DataFrame,
    file_path: Path,
    tolerance: float = 1.0e-8,
) -> None:
    """
    Check whether total forces match pressure + viscous components.

    The expected relationships are:

        Fx = Fpx + Fvx
        Fy = Fpy + Fvy
        Fz = Fpz + Fvz

    If the maximum error is larger than the tolerance, this function raises
    a warning, not an error. This avoids stopping the workflow due to tiny
    roundoff differences.
    """

    err_x = np.max(np.abs(df["Fx"] - (df["Fpx"] + df["Fvx"])))
    err_y = np.max(np.abs(df["Fy"] - (df["Fpy"] + df["Fvy"])))
    err_z = np.max(np.abs(df["Fz"] - (df["Fpz"] + df["Fvz"])))

    max_err = max(err_x, err_y, err_z)

    if max_err > tolerance:
        warnings.warn(
            f"Force decomposition check exceeded tolerance for file:\n"
            f"{file_path}\n"
            f"Max errors:\n"
            f"  |Fx - (Fpx + Fvx)| = {err_x:.6e}\n"
            f"  |Fy - (Fpy + Fvy)| = {err_y:.6e}\n"
            f"  |Fz - (Fpz + Fvz)| = {err_z:.6e}\n"
            f"Tolerance = {tolerance:.6e}",
            RuntimeWarning,
        )


# ---------------------------------------------------------------------
# Force-family reader
# ---------------------------------------------------------------------


def read_force_family(
    case_raw_dir: str | Path,
    duplicate_policy: DuplicatePolicy = "last",
    required: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Read all force-type files available in a case directory.

    The force family is:

        FORCE1.TXT
        RIGHT_PEC_F.TXT
        LEFT_PEC_F.TXT

    Parameters
    ----------
    case_raw_dir:
        Raw-data directory for one simulation case.

    duplicate_policy:
        How to handle repeated strong-coupling iterations.

    required:
        If True, raise an error if any of the three force files is missing.
        If False, skip missing files and return only the ones found.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Dictionary of source name to force dataframe.

        Keys can include:

            "total"
            "right_pec"
            "left_pec"
    """

    case_raw_dir = Path(case_raw_dir).expanduser().resolve()

    if not case_raw_dir.exists():
        raise FileNotFoundError(f"Case raw directory not found: {case_raw_dir}")

    force_data: dict[str, pd.DataFrame] = {}

    for source, filename in FORCE_FILE_NAMES.items():
        file_path = case_raw_dir / filename

        if not file_path.exists():
            if required:
                raise FileNotFoundError(
                    f"Required force file missing for source '{source}': {file_path}"
                )

            warnings.warn(
                f"Skipping missing force file for source '{source}': {file_path}",
                RuntimeWarning,
            )
            continue

        force_data[source] = read_force_file(
            file_path=file_path,
            source=source,
            duplicate_policy=duplicate_policy,
            validate_totals=True,
        )

    return force_data


def read_force_family_combined(
    case_raw_dir: str | Path,
    duplicate_policy: DuplicatePolicy = "last",
    required: bool = False,
) -> pd.DataFrame:
    """
    Read available force-family files and combine them into one dataframe.

    Parameters
    ----------
    case_raw_dir:
        Raw-data directory for one case.

    duplicate_policy:
        How to handle repeated strong-coupling iterations.

    required:
        If True, require all force-family files to exist.

    Returns
    -------
    pandas.DataFrame
        Combined dataframe with a `source` column identifying:

            total
            right_pec
            left_pec
    """

    force_data = read_force_family(
        case_raw_dir=case_raw_dir,
        duplicate_policy=duplicate_policy,
        required=required,
    )

    if len(force_data) == 0:
        raise FileNotFoundError(
            f"No force-family files found in case directory: {case_raw_dir}"
        )

    combined = pd.concat(force_data.values(), ignore_index=True)

    return combined


# ---------------------------------------------------------------------
# Summary utilities
# ---------------------------------------------------------------------


def summarize_force_file(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a compact summary of a force dataframe.

    This is useful for checking whether the reader worked correctly.

    Parameters
    ----------
    df:
        Force dataframe returned by read_force_file().

    Returns
    -------
    pandas.DataFrame
        One-row summary containing record counts, time range, and force ranges.
    """

    if df.empty:
        raise ValueError("Cannot summarize an empty force dataframe.")

    summary = {
        "source": df["source"].iloc[0],
        "n_rows": len(df),
        "iteration_min": int(df["iteration"].min()),
        "iteration_max": int(df["iteration"].max()),
        "time_min": float(df["time"].min()),
        "time_max": float(df["time"].max()),
        "max_coupling_subiters": int(df["n_coupling_subiters"].max()),
        "Fx_min": float(df["Fx"].min()),
        "Fx_max": float(df["Fx"].max()),
        "Fy_min": float(df["Fy"].min()),
        "Fy_max": float(df["Fy"].max()),
        "Fz_min": float(df["Fz"].min()),
        "Fz_max": float(df["Fz"].max()),
    }

    return pd.DataFrame([summary])


def summarize_force_family(force_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Summarize all force-family dataframes.

    Parameters
    ----------
    force_data:
        Dictionary returned by read_force_family().

    Returns
    -------
    pandas.DataFrame
        Summary table with one row per force source.
    """

    if len(force_data) == 0:
        raise ValueError("No force data provided.")

    summaries = [
        summarize_force_file(df)
        for df in force_data.values()
    ]

    return pd.concat(summaries, ignore_index=True)

def read_force_family_for_case(
    config: dict,
    case_id: str,
    duplicate_policy: DuplicatePolicy = "last",
    required: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Read force-family files for one configured case.

    This uses paths.py to locate:

        FORCE1.TXT
        RIGHT_PEC_F.TXT
        LEFT_PEC_F.TXT

    Parameters
    ----------
    config:
        Loaded project configuration.

    case_id:
        Case ID such as 'asym_inline' or 'ctrl_combined'.

    duplicate_policy:
        How to handle repeated strong-coupling iterations.

    required:
        If True, require all three force-family files to exist.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Dictionary with keys:

            total
            right_pec
            left_pec
    """

    from stingray_pp.paths import get_force_family_files

    file_paths = get_force_family_files(config, case_id)

    force_data: dict[str, pd.DataFrame] = {}

    for source, file_path in file_paths.items():
        if not file_path.exists():
            if required:
                raise FileNotFoundError(
                    f"Required force file missing for case '{case_id}', "
                    f"source '{source}': {file_path}"
                )

            warnings.warn(
                f"Skipping missing force file for case '{case_id}', "
                f"source '{source}': {file_path}",
                RuntimeWarning,
            )
            continue

        force_data[source] = read_force_file(
            file_path=file_path,
            source=source,
            duplicate_policy=duplicate_policy,
            validate_totals=True,
        )

    if len(force_data) == 0:
        raise FileNotFoundError(
            f"No force-family files found for case '{case_id}'. "
            f"Expected files: {file_paths}"
        )

    return force_data

# ---------------------------------------------------------------------
# Power-file definitions
# ---------------------------------------------------------------------


POWER_COLUMNS: list[str] = [
    "iteration",
    "time",
    "Px",
    "Py",
    "Pz",
    "P",
]


POWER_FILE_NAMES: dict[str, str] = {
    "total": "POWER1.TXT",
    "right_pec": "POWER1_RIGHT.TXT",
    "left_pec": "POWER1_LEFT.TXT",
}


# ---------------------------------------------------------------------
# Power-file readers
# ---------------------------------------------------------------------


def read_power_file(
    file_path: str | Path,
    source: str = "total",
    duplicate_policy: DuplicatePolicy = "last",
    validate_total: bool = True,
    total_tolerance: float = 1.0e-8,
) -> pd.DataFrame:
    """
    Read a power-type TXT file.

    Supported files:

        POWER1.TXT
        POWER1_RIGHT.TXT
        POWER1_LEFT.TXT

    Parameters
    ----------
    file_path:
        Path to the power file.

    source:
        Name describing the source of the power data.
        Recommended values:

            "total"
            "right_pec"
            "left_pec"

    duplicate_policy:
        How to handle repeated iterations caused by strong coupling.

        Options:

            "all"
                Keep every strong-coupling sub-iteration.

            "last"
                Keep only the last occurrence of each iteration.
                This is the recommended default because the last repeat is
                normally the converged rigid-body-coupling result.

            "first"
                Keep only the first occurrence of each iteration.

            "mean"
                Average repeated entries for each iteration.

    validate_total:
        If True, check that:

            P = Px + Py + Pz

        If your solver defines P differently, set this to False.

    total_tolerance:
        Absolute tolerance used for the power-total check.

    Returns
    -------
    pandas.DataFrame
        Power data.

    Output columns include:

        iteration
        time
        source
        coupling_subiter
        n_coupling_subiters
        Px
        Py
        Pz
        P
    """

    df = _read_numeric_table_from_text_file(
        file_path=file_path,
        n_columns=len(POWER_COLUMNS),
        columns=POWER_COLUMNS,
    )

    # Iteration should be integer, even though it is read through a float array.
    df["iteration"] = df["iteration"].round().astype(int)

    # Record the source of the power data.
    df["source"] = source

    # Add strong-coupling sub-iteration index.
    df["coupling_subiter"] = df.groupby("iteration").cumcount() + 1

    # Add number of coupling repeats for each timestep.
    df["n_coupling_subiters"] = df.groupby("iteration")["iteration"].transform("size")

    if validate_total:
        _validate_power_total(
            df,
            file_path=Path(file_path),
            tolerance=total_tolerance,
        )

    df = _apply_power_duplicate_policy(df, duplicate_policy=duplicate_policy)

    front_cols = [
        "iteration",
        "time",
        "source",
        "coupling_subiter",
        "n_coupling_subiters",
    ]

    power_cols = [
        "Px",
        "Py",
        "Pz",
        "P",
    ]

    df = df[front_cols + power_cols]

    return df.reset_index(drop=True)


def _apply_power_duplicate_policy(
    df: pd.DataFrame,
    duplicate_policy: DuplicatePolicy,
) -> pd.DataFrame:
    """
    Apply duplicate handling for repeated strong-coupling iterations
    in a power dataframe.
    """

    valid_policies = {"all", "first", "last", "mean"}

    if duplicate_policy not in valid_policies:
        raise ValueError(
            f"Invalid duplicate_policy='{duplicate_policy}'. "
            f"Valid options are: {sorted(valid_policies)}"
        )

    if duplicate_policy == "all":
        return df.copy()

    if duplicate_policy == "first":
        return (
            df.sort_values(["iteration", "coupling_subiter"])
            .groupby("iteration", as_index=False)
            .first()
        )

    if duplicate_policy == "last":
        return (
            df.sort_values(["iteration", "coupling_subiter"])
            .groupby("iteration", as_index=False)
            .last()
        )

    if duplicate_policy == "mean":
        grouped = df.groupby("iteration", as_index=False)

        mean_df = grouped[
            [
                "time",
                "Px",
                "Py",
                "Pz",
                "P",
            ]
        ].mean()

        meta_df = grouped[
            [
                "source",
                "n_coupling_subiters",
            ]
        ].first()

        mean_df["coupling_subiter"] = -1

        merged = mean_df.merge(meta_df, on="iteration", how="left")

        return merged

    raise RuntimeError("Unexpected duplicate policy handling failure.")


def _validate_power_total(
    df: pd.DataFrame,
    file_path: Path,
    tolerance: float = 1.0e-8,
) -> None:
    """
    Check whether total power matches directional power components.

    The expected relationship is:

        P = Px + Py + Pz

    If the maximum error is larger than the tolerance, this function raises
    a warning, not an error.
    """

    err_p = np.max(np.abs(df["P"] - (df["Px"] + df["Py"] + df["Pz"])))

    if err_p > tolerance:
        warnings.warn(
            f"Power-total check exceeded tolerance for file:\n"
            f"{file_path}\n"
            f"Max error:\n"
            f"  |P - (Px + Py + Pz)| = {err_p:.6e}\n"
            f"Tolerance = {tolerance:.6e}\n"
            "If the solver defines total power differently, call "
            "read_power_file(..., validate_total=False).",
            RuntimeWarning,
        )


# ---------------------------------------------------------------------
# Power-family reader
# ---------------------------------------------------------------------


def read_power_family(
    case_raw_dir: str | Path,
    duplicate_policy: DuplicatePolicy = "last",
    required: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Read all power-type files available in a case directory.

    The power family is:

        POWER1.TXT
        POWER1_RIGHT.TXT
        POWER1_LEFT.TXT

    Parameters
    ----------
    case_raw_dir:
        Raw-data directory for one simulation case.

    duplicate_policy:
        How to handle repeated strong-coupling iterations.

    required:
        If True, raise an error if any of the three power files is missing.
        If False, skip missing files and return only the ones found.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Dictionary of source name to power dataframe.

        Keys can include:

            "total"
            "right_pec"
            "left_pec"
    """

    case_raw_dir = Path(case_raw_dir).expanduser().resolve()

    if not case_raw_dir.exists():
        raise FileNotFoundError(f"Case raw directory not found: {case_raw_dir}")

    power_data: dict[str, pd.DataFrame] = {}

    for source, filename in POWER_FILE_NAMES.items():
        file_path = case_raw_dir / filename

        if not file_path.exists():
            if required:
                raise FileNotFoundError(
                    f"Required power file missing for source '{source}': {file_path}"
                )

            warnings.warn(
                f"Skipping missing power file for source '{source}': {file_path}",
                RuntimeWarning,
            )
            continue

        power_data[source] = read_power_file(
            file_path=file_path,
            source=source,
            duplicate_policy=duplicate_policy,
            validate_total=True,
        )

    return power_data


def read_power_family_for_case(
    config: dict,
    case_id: str,
    duplicate_policy: DuplicatePolicy = "last",
    required: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Read power-family files for one configured case.

    This uses paths.py to locate:

        POWER1.TXT
        POWER1_RIGHT.TXT
        POWER1_LEFT.TXT

    Parameters
    ----------
    config:
        Loaded project configuration.

    case_id:
        Case ID such as 'asym_inline' or 'ctrl_combined'.

    duplicate_policy:
        How to handle repeated strong-coupling iterations.

    required:
        If True, require all three power-family files to exist.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Dictionary with keys:

            total
            right_pec
            left_pec
    """

    from stingray_pp.paths import get_power_family_files

    file_paths = get_power_family_files(config, case_id)

    power_data: dict[str, pd.DataFrame] = {}

    for source, file_path in file_paths.items():
        if not file_path.exists():
            if required:
                raise FileNotFoundError(
                    f"Required power file missing for case '{case_id}', "
                    f"source '{source}': {file_path}"
                )

            warnings.warn(
                f"Skipping missing power file for case '{case_id}', "
                f"source '{source}': {file_path}",
                RuntimeWarning,
            )
            continue

        power_data[source] = read_power_file(
            file_path=file_path,
            source=source,
            duplicate_policy=duplicate_policy,
            validate_total=True,
        )

    if len(power_data) == 0:
        raise FileNotFoundError(
            f"No power-family files found for case '{case_id}'. "
            f"Expected files: {file_paths}"
        )

    return power_data


def read_power_family_combined(
    case_raw_dir: str | Path,
    duplicate_policy: DuplicatePolicy = "last",
    required: bool = False,
) -> pd.DataFrame:
    """
    Read available power-family files and combine them into one dataframe.

    Parameters
    ----------
    case_raw_dir:
        Raw-data directory for one case.

    duplicate_policy:
        How to handle repeated strong-coupling iterations.

    required:
        If True, require all three power-family files to exist.

    Returns
    -------
    pandas.DataFrame
        Combined dataframe with a `source` column identifying:

            total
            right_pec
            left_pec
    """

    power_data = read_power_family(
        case_raw_dir=case_raw_dir,
        duplicate_policy=duplicate_policy,
        required=required,
    )

    if len(power_data) == 0:
        raise FileNotFoundError(
            f"No power-family files found in case directory: {case_raw_dir}"
        )

    combined = pd.concat(power_data.values(), ignore_index=True)

    return combined


def read_power_family_combined_for_case(
    config: dict,
    case_id: str,
    duplicate_policy: DuplicatePolicy = "last",
    required: bool = False,
) -> pd.DataFrame:
    """
    Read available power-family files for one configured case and combine them.
    """

    power_data = read_power_family_for_case(
        config=config,
        case_id=case_id,
        duplicate_policy=duplicate_policy,
        required=required,
    )

    return pd.concat(power_data.values(), ignore_index=True)


# ---------------------------------------------------------------------
# Power summary utilities
# ---------------------------------------------------------------------


def summarize_power_file(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a compact summary of a power dataframe.

    This is useful for checking whether the reader worked correctly.

    Parameters
    ----------
    df:
        Power dataframe returned by read_power_file().

    Returns
    -------
    pandas.DataFrame
        One-row summary containing record counts, time range, and power ranges.
    """

    if df.empty:
        raise ValueError("Cannot summarize an empty power dataframe.")

    summary = {
        "source": df["source"].iloc[0],
        "n_rows": len(df),
        "iteration_min": int(df["iteration"].min()),
        "iteration_max": int(df["iteration"].max()),
        "time_min": float(df["time"].min()),
        "time_max": float(df["time"].max()),
        "max_coupling_subiters": int(df["n_coupling_subiters"].max()),
        "Px_min": float(df["Px"].min()),
        "Px_max": float(df["Px"].max()),
        "Py_min": float(df["Py"].min()),
        "Py_max": float(df["Py"].max()),
        "Pz_min": float(df["Pz"].min()),
        "Pz_max": float(df["Pz"].max()),
        "P_min": float(df["P"].min()),
        "P_max": float(df["P"].max()),
        "P_mean": float(df["P"].mean()),
        "P_mean_abs": float(df["P"].abs().mean()),
    }

    return pd.DataFrame([summary])


def summarize_power_family(power_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Summarize all power-family dataframes.

    Parameters
    ----------
    power_data:
        Dictionary returned by read_power_family().

    Returns
    -------
    pandas.DataFrame
        Summary table with one row per power source.
    """

    if len(power_data) == 0:
        raise ValueError("No power data provided.")

    summaries = [
        summarize_power_file(df)
        for df in power_data.values()
    ]

    return pd.concat(summaries, ignore_index=True)

# ---------------------------------------------------------------------
# Moment-file definitions
# ---------------------------------------------------------------------


MOMENT_COLUMNS: list[str] = [
    "iteration",
    "time",
    "Mx",
    "My",
    "Mz",
]


# ---------------------------------------------------------------------
# Moment-file reader
# ---------------------------------------------------------------------


def read_moment_file(
    file_path: str | Path,
    duplicate_policy: DuplicatePolicy = "last",
) -> pd.DataFrame:
    """
    Read a MOMENT1.TXT file.

    The file has 5 columns:

        iteration
        time
        Mx
        My
        Mz

    where:

        Mx = moment about x axis
        My = moment about y axis
        Mz = moment about z axis

    Parameters
    ----------
    file_path:
        Path to MOMENT1.TXT.

    duplicate_policy:
        How to handle repeated iterations caused by strong coupling.

        Options:

            "all"
                Keep every strong-coupling sub-iteration.

            "last"
                Keep only the last occurrence of each iteration.
                This is the recommended default for paper-level processing.

            "first"
                Keep only the first occurrence of each iteration.

            "mean"
                Average repeated entries for each iteration.

    Returns
    -------
    pandas.DataFrame
        Moment data with columns:

            iteration
            time
            coupling_subiter
            n_coupling_subiters
            Mx
            My
            Mz
    """

    df = _read_numeric_table_from_text_file(
        file_path=file_path,
        n_columns=len(MOMENT_COLUMNS),
        columns=MOMENT_COLUMNS,
    )

    # Iteration should be integer, even though it is read through a float array.
    df["iteration"] = df["iteration"].round().astype(int)

    # Add strong-coupling sub-iteration index.
    df["coupling_subiter"] = df.groupby("iteration").cumcount() + 1

    # Add number of coupling repeats for each timestep.
    df["n_coupling_subiters"] = df.groupby("iteration")["iteration"].transform("size")

    df = _apply_moment_duplicate_policy(df, duplicate_policy=duplicate_policy)

    front_cols = [
        "iteration",
        "time",
        "coupling_subiter",
        "n_coupling_subiters",
    ]

    moment_cols = [
        "Mx",
        "My",
        "Mz",
    ]

    df = df[front_cols + moment_cols]

    return df.reset_index(drop=True)

def read_moment_for_case(
    config: dict,
    case_id: str,
    duplicate_policy: DuplicatePolicy = "last",
    required: bool = True,
) -> pd.DataFrame:
    """
    Read MOMENT1.TXT for one configured case.

    This uses paths.py to locate:

        MOMENT1.TXT

    Parameters
    ----------
    config:
        Loaded project configuration.

    case_id:
        Case ID such as 'asym_inline' or 'ctrl_combined'.

    duplicate_policy:
        How to handle repeated strong-coupling iterations.

    required:
        If True, raise an error if MOMENT1.TXT is missing.
        If False, return an empty dataframe if the file is missing.

    Returns
    -------
    pandas.DataFrame
        Moment dataframe.
    """

    from stingray_pp.paths import get_moment_file

    file_path = get_moment_file(config, case_id)

    if not file_path.exists():
        if required:
            raise FileNotFoundError(
                f"Required moment file missing for case '{case_id}': {file_path}"
            )

        warnings.warn(
            f"Skipping missing moment file for case '{case_id}': {file_path}",
            RuntimeWarning,
        )

        return pd.DataFrame(
            columns=[
                "iteration",
                "time",
                "coupling_subiter",
                "n_coupling_subiters",
                "Mx",
                "My",
                "Mz",
            ]
        )

    return read_moment_file(
        file_path=file_path,
        duplicate_policy=duplicate_policy,
    )

def _apply_moment_duplicate_policy(
    df: pd.DataFrame,
    duplicate_policy: DuplicatePolicy,
) -> pd.DataFrame:
    """
    Apply duplicate handling for repeated strong-coupling iterations
    in a moment dataframe.
    """

    valid_policies = {"all", "first", "last", "mean"}

    if duplicate_policy not in valid_policies:
        raise ValueError(
            f"Invalid duplicate_policy='{duplicate_policy}'. "
            f"Valid options are: {sorted(valid_policies)}"
        )

    if duplicate_policy == "all":
        return df.copy()

    if duplicate_policy == "first":
        return (
            df.sort_values(["iteration", "coupling_subiter"])
            .groupby("iteration", as_index=False)
            .first()
        )

    if duplicate_policy == "last":
        return (
            df.sort_values(["iteration", "coupling_subiter"])
            .groupby("iteration", as_index=False)
            .last()
        )

    if duplicate_policy == "mean":
        grouped = df.groupby("iteration", as_index=False)

        mean_df = grouped[
            [
                "time",
                "Mx",
                "My",
                "Mz",
            ]
        ].mean()

        meta_df = grouped[
            [
                "n_coupling_subiters",
            ]
        ].first()

        mean_df["coupling_subiter"] = -1

        merged = mean_df.merge(meta_df, on="iteration", how="left")

        return merged

    raise RuntimeError("Unexpected duplicate policy handling failure.")

def summarize_moment_file(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a compact summary of a moment dataframe.

    Parameters
    ----------
    df:
        Moment dataframe returned by read_moment_file().

    Returns
    -------
    pandas.DataFrame
        One-row summary containing record counts, time range, and moment ranges.
    """

    if df.empty:
        raise ValueError("Cannot summarize an empty moment dataframe.")

    summary = {
        "n_rows": len(df),
        "iteration_min": int(df["iteration"].min()),
        "iteration_max": int(df["iteration"].max()),
        "time_min": float(df["time"].min()),
        "time_max": float(df["time"].max()),
        "max_coupling_subiters": int(df["n_coupling_subiters"].max()),
        "Mx_min": float(df["Mx"].min()),
        "Mx_max": float(df["Mx"].max()),
        "My_min": float(df["My"].min()),
        "My_max": float(df["My"].max()),
        "Mz_min": float(df["Mz"].min()),
        "Mz_max": float(df["Mz"].max()),
        "Mx_mean": float(df["Mx"].mean()),
        "My_mean": float(df["My"].mean()),
        "Mz_mean": float(df["Mz"].mean()),
        "Mx_rms": float(np.sqrt(np.mean(df["Mx"] ** 2))),
        "My_rms": float(np.sqrt(np.mean(df["My"] ** 2))),
        "Mz_rms": float(np.sqrt(np.mean(df["Mz"] ** 2))),
    }

    return pd.DataFrame([summary])

# ---------------------------------------------------------------------
# Kinematics-file definitions
# ---------------------------------------------------------------------


KINEMATICS_COLUMNS: list[str] = [
    "time",
    "Ax",
    "Ay",
    "Az",
    "AAx",
    "AAy",
    "AAz",
    "Ux",
    "Uy",
    "Uz",
    "OMGx",
    "OMGy",
    "OMGz",
    "Cx",
    "Cy",
    "Cz",
]


# ---------------------------------------------------------------------
# Kinematics-file reader
# ---------------------------------------------------------------------


def read_kinematics_file(
    file_path: str | Path,
    add_derived: bool = True,
    check_monotonic_time: bool = True,
) -> pd.DataFrame:
    """
    Read a KINEMATICS.TXT file.

    The file has 16 columns:

        time
        Ax, Ay, Az
        AAx, AAy, AAz
        Ux, Uy, Uz
        OMGx, OMGy, OMGz
        Cx, Cy, Cz

    where:

        Ax, Ay, Az
            Linear acceleration components.

        AAx, AAy, AAz
            Angular acceleration components.

        Ux, Uy, Uz
            Translational velocity components.

        OMGx, OMGy, OMGz
            Angular velocity components.

        Cx, Cy, Cz
            Center-of-mass coordinates.

    Unlike FORCE1.TXT, POWER1.TXT, and MOMENT1.TXT, this file does not
    contain repeated strong-coupling sub-iterations.

    Parameters
    ----------
    file_path:
        Path to KINEMATICS.TXT.

    add_derived:
        If True, add useful derived quantities:

            U_mag
            A_mag
            OMG_mag
            AA_mag

    check_monotonic_time:
        If True, warn if the time column is not strictly increasing.

    Returns
    -------
    pandas.DataFrame
        Kinematics dataframe.
    """

    df = _read_numeric_table_from_text_file(
        file_path=file_path,
        n_columns=len(KINEMATICS_COLUMNS),
        columns=KINEMATICS_COLUMNS,
    )

    if check_monotonic_time:
        _check_kinematics_time_monotonic(df, file_path=Path(file_path))

    if add_derived:
        df = add_kinematics_derived_quantities(df)

    return df.reset_index(drop=True)

def read_kinematics_for_case(
    config: dict,
    case_id: str,
    required: bool = True,
    add_derived: bool = True,
) -> pd.DataFrame:
    """
    Read KINEMATICS.TXT for one configured case.

    This uses paths.py to locate:

        KINEMATICS.TXT

    Parameters
    ----------
    config:
        Loaded project configuration.

    case_id:
        Case ID such as 'asym_inline' or 'ctrl_combined'.

    required:
        If True, raise an error if KINEMATICS.TXT is missing.
        If False, return an empty dataframe if the file is missing.

    add_derived:
        If True, add derived quantities such as U_mag and OMG_mag.

    Returns
    -------
    pandas.DataFrame
        Kinematics dataframe.
    """

    from stingray_pp.paths import get_kinematics_file

    file_path = get_kinematics_file(config, case_id)

    if not file_path.exists():
        if required:
            raise FileNotFoundError(
                f"Required kinematics file missing for case '{case_id}': {file_path}"
            )

        warnings.warn(
            f"Skipping missing kinematics file for case '{case_id}': {file_path}",
            RuntimeWarning,
        )

        columns = list(KINEMATICS_COLUMNS)

        if add_derived:
            columns += [
                "U_mag",
                "A_mag",
                "OMG_mag",
                "AA_mag",
            ]

        return pd.DataFrame(columns=columns)

    return read_kinematics_file(
        file_path=file_path,
        add_derived=add_derived,
        check_monotonic_time=True,
    )

def _check_kinematics_time_monotonic(
    df: pd.DataFrame,
    file_path: Path,
) -> None:
    """
    Check whether the kinematics time column is strictly increasing.

    This raises a warning, not an error, because some files may contain
    repeated or restarted data depending on how the solver was run.
    """

    if df.empty:
        raise ValueError(f"Kinematics file is empty: {file_path}")

    dt = np.diff(df["time"].to_numpy())

    if np.any(dt <= 0.0):
        warnings.warn(
            f"Kinematics time column is not strictly increasing for file:\n"
            f"{file_path}\n"
            f"Minimum dt found: {dt.min():.6e}",
            RuntimeWarning,
        )


def add_kinematics_derived_quantities(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add common derived kinematic quantities.

    Added columns:

        U_mag
            Magnitude of translational velocity.

        A_mag
            Magnitude of translational acceleration.

        OMG_mag
            Magnitude of angular velocity.

        AA_mag
            Magnitude of angular acceleration.

    Parameters
    ----------
    df:
        Kinematics dataframe.

    Returns
    -------
    pandas.DataFrame
        Copy of the dataframe with derived quantities added.
    """

    df = df.copy()

    df["U_mag"] = np.sqrt(df["Ux"] ** 2 + df["Uy"] ** 2 + df["Uz"] ** 2)
    df["A_mag"] = np.sqrt(df["Ax"] ** 2 + df["Ay"] ** 2 + df["Az"] ** 2)

    df["OMG_mag"] = np.sqrt(
        df["OMGx"] ** 2 + df["OMGy"] ** 2 + df["OMGz"] ** 2
    )

    df["AA_mag"] = np.sqrt(
        df["AAx"] ** 2 + df["AAy"] ** 2 + df["AAz"] ** 2
    )

    return df

def summarize_kinematics_file(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a compact summary of a kinematics dataframe.

    Parameters
    ----------
    df:
        Kinematics dataframe returned by read_kinematics_file().

    Returns
    -------
    pandas.DataFrame
        One-row summary containing record counts, time range, velocity range,
        angular velocity range, and COM displacement.
    """

    if df.empty:
        raise ValueError("Cannot summarize an empty kinematics dataframe.")

    # Ensure derived quantities exist.
    if "U_mag" not in df.columns:
        df = add_kinematics_derived_quantities(df)

    summary = {
        "n_rows": len(df),
        "time_min": float(df["time"].min()),
        "time_max": float(df["time"].max()),
        "dt_min": float(np.diff(df["time"]).min()) if len(df) > 1 else np.nan,
        "dt_max": float(np.diff(df["time"]).max()) if len(df) > 1 else np.nan,
        "dt_mean": float(np.diff(df["time"]).mean()) if len(df) > 1 else np.nan,

        "Ux_min": float(df["Ux"].min()),
        "Ux_max": float(df["Ux"].max()),
        "Uy_min": float(df["Uy"].min()),
        "Uy_max": float(df["Uy"].max()),
        "Uz_min": float(df["Uz"].min()),
        "Uz_max": float(df["Uz"].max()),

        "U_mag_min": float(df["U_mag"].min()),
        "U_mag_max": float(df["U_mag"].max()),
        "U_mag_mean": float(df["U_mag"].mean()),

        "OMGx_min": float(df["OMGx"].min()),
        "OMGx_max": float(df["OMGx"].max()),
        "OMGy_min": float(df["OMGy"].min()),
        "OMGy_max": float(df["OMGy"].max()),
        "OMGz_min": float(df["OMGz"].min()),
        "OMGz_max": float(df["OMGz"].max()),

        "OMG_mag_mean": float(df["OMG_mag"].mean()),
        "OMGx_rms": float(np.sqrt(np.mean(df["OMGx"] ** 2))),
        "OMGy_rms": float(np.sqrt(np.mean(df["OMGy"] ** 2))),
        "OMGz_rms": float(np.sqrt(np.mean(df["OMGz"] ** 2))),

        "Cx_initial": float(df["Cx"].iloc[0]),
        "Cy_initial": float(df["Cy"].iloc[0]),
        "Cz_initial": float(df["Cz"].iloc[0]),

        "Cx_final": float(df["Cx"].iloc[-1]),
        "Cy_final": float(df["Cy"].iloc[-1]),
        "Cz_final": float(df["Cz"].iloc[-1]),

        "dCx": float(df["Cx"].iloc[-1] - df["Cx"].iloc[0]),
        "dCy": float(df["Cy"].iloc[-1] - df["Cy"].iloc[0]),
        "dCz": float(df["Cz"].iloc[-1] - df["Cz"].iloc[0]),
    }

    return pd.DataFrame([summary])
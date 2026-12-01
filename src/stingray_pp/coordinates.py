"""
coordinates.py

Coordinate-transform utilities for the stingray JFM post-processing project.

Raw simulation convention:
    - swimmer swims in the negative x direction
    - y is vertical
    - z is lateral

Paper/post-processing convention:
    - swimmer swims in the positive x direction
    - y is unchanged
    - z is flipped to preserve the right-hand rule

Transform:
    x_paper = -x_sim
    y_paper =  y_sim
    z_paper = -z_sim
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd


# ---------------------------------------------------------------------
# Coordinate transform definition
# ---------------------------------------------------------------------


SIM_TO_PAPER_SIGNS: dict[str, int] = {
    "x": -1,
    "y": 1,
    "z": -1,
}


def get_axis_sign(axis: str) -> int:
    """
    Return the sign used to transform a coordinate component.

    Parameters
    ----------
    axis:
        Axis name: "x", "y", or "z".

    Returns
    -------
    int
        Sign multiplier.
    """

    axis = axis.lower()

    if axis not in SIM_TO_PAPER_SIGNS:
        raise ValueError(f"Unknown axis '{axis}'. Expected 'x', 'y', or 'z'.")

    return SIM_TO_PAPER_SIGNS[axis]


def _maybe_keep_original(
    df: pd.DataFrame,
    columns: Iterable[str],
    suffix: str = "_sim",
) -> pd.DataFrame:
    """
    Store original columns before transformation.

    For example:
        Fx -> Fx_sim
        Ux -> Ux_sim
    """

    df = df.copy()

    for col in columns:
        if col in df.columns and f"{col}{suffix}" not in df.columns:
            df[f"{col}{suffix}"] = df[col]

    return df


def _flip_existing_columns(
    df: pd.DataFrame,
    columns: Iterable[str],
    sign: int,
) -> pd.DataFrame:
    """
    Multiply existing columns by a sign.
    """

    df = df.copy()

    for col in columns:
        if col in df.columns:
            df[col] = sign * df[col]

    return df


# ---------------------------------------------------------------------
# Force transform
# ---------------------------------------------------------------------


def transform_force_to_paper_coordinates(
    df: pd.DataFrame,
    keep_original: bool = False,
) -> pd.DataFrame:
    """
    Transform force dataframe from simulation coordinates to paper coordinates.

    Affected columns:

        x-direction:
            Fpx, Fvx, Fx

        z-direction:
            Fpz, Fvz, Fz

        y-direction:
            unchanged

    Parameters
    ----------
    df:
        Force dataframe from io_txt.read_force_file() or force-family reader.

    keep_original:
        If True, keep original simulation-coordinate columns with '_sim' suffix.

    Returns
    -------
    pandas.DataFrame
        Transformed force dataframe.
    """

    df = df.copy()

    x_cols = ["Fpx", "Fvx", "Fx"]
    z_cols = ["Fpz", "Fvz", "Fz"]

    if keep_original:
        df = _maybe_keep_original(df, x_cols + z_cols)

    df = _flip_existing_columns(df, x_cols, sign=-1)
    df = _flip_existing_columns(df, z_cols, sign=-1)

    df["coordinate_system"] = "paper_forward_positive"

    return df


# ---------------------------------------------------------------------
# Moment transform
# ---------------------------------------------------------------------


def transform_moment_to_paper_coordinates(
    df: pd.DataFrame,
    keep_original: bool = False,
) -> pd.DataFrame:
    """
    Transform moment dataframe from simulation coordinates to paper coordinates.

    Since the transform flips both x and z, the coordinate system remains
    right-handed. Moments therefore transform using the same signs:

        Mx_paper = -Mx_sim
        My_paper =  My_sim
        Mz_paper = -Mz_sim

    Parameters
    ----------
    df:
        Moment dataframe from io_txt.read_moment_file().

    keep_original:
        If True, keep original simulation-coordinate columns with '_sim' suffix.

    Returns
    -------
    pandas.DataFrame
        Transformed moment dataframe.
    """

    df = df.copy()

    x_cols = ["Mx"]
    z_cols = ["Mz"]

    if keep_original:
        df = _maybe_keep_original(df, x_cols + z_cols)

    df = _flip_existing_columns(df, x_cols, sign=-1)
    df = _flip_existing_columns(df, z_cols, sign=-1)

    df["coordinate_system"] = "paper_forward_positive"

    return df


# ---------------------------------------------------------------------
# Kinematics transform
# ---------------------------------------------------------------------


def transform_kinematics_to_paper_coordinates(
    df: pd.DataFrame,
    keep_original: bool = False,
    add_displacements: bool = True,
) -> pd.DataFrame:
    """
    Transform kinematics dataframe from simulation coordinates to paper coordinates.

    Affected vector quantities:

        Linear acceleration:
            Ax -> -Ax
            Ay ->  Ay
            Az -> -Az

        Angular acceleration:
            AAx -> -AAx
            AAy ->  AAy
            AAz -> -AAz

        Translational velocity:
            Ux -> -Ux
            Uy ->  Uy
            Uz -> -Uz

        Angular velocity:
            OMGx -> -OMGx
            OMGy ->  OMGy
            OMGz -> -OMGz

        Center of mass:
            Cx -> -Cx
            Cy ->  Cy
            Cz -> -Cz

    Notes
    -----
    Absolute COM coordinates are transformed directly. However, for plotting
    trajectories, displacement from the initial COM is usually more useful.
    If add_displacements=True, the following columns are added:

        dCx, dCy, dCz

    These are computed after the coordinate transform.

    Parameters
    ----------
    df:
        Kinematics dataframe from io_txt.read_kinematics_file().

    keep_original:
        If True, keep original simulation-coordinate columns with '_sim' suffix.

    add_displacements:
        If True, add transformed COM displacement columns.

    Returns
    -------
    pandas.DataFrame
        Transformed kinematics dataframe.
    """

    df = df.copy()

    x_cols = ["Ax", "AAx", "Ux", "OMGx", "Cx"]
    z_cols = ["Az", "AAz", "Uz", "OMGz", "Cz"]

    if keep_original:
        df = _maybe_keep_original(df, x_cols + z_cols)

    df = _flip_existing_columns(df, x_cols, sign=-1)
    df = _flip_existing_columns(df, z_cols, sign=-1)

    if add_displacements and not df.empty:
        df["dCx"] = df["Cx"] - df["Cx"].iloc[0]
        df["dCy"] = df["Cy"] - df["Cy"].iloc[0]
        df["dCz"] = df["Cz"] - df["Cz"].iloc[0]

    df["coordinate_system"] = "paper_forward_positive"

    return df


# ---------------------------------------------------------------------
# Power transform
# ---------------------------------------------------------------------


def transform_power_to_paper_coordinates(
    df: pd.DataFrame,
    keep_original: bool = False,
) -> pd.DataFrame:
    """
    Transform power dataframe from simulation coordinates to paper coordinates.

    Important:
    ----------
    Total power P is a scalar and is unchanged by coordinate transformation.

    Directional power components Px, Py, and Pz are also kept unchanged here.
    In most solvers, these are scalar power contributions associated with
    directional work rates, for example F_x U_x. Since both F_x and U_x flip
    sign under the x transform, their product is unchanged.

    If later we confirm that Px, Py, Pz are stored as vector-like signed
    quantities instead of scalar work-rate contributions, this function can be
    modified.

    Parameters
    ----------
    df:
        Power dataframe from io_txt.read_power_file().

    keep_original:
        If True, keep original columns with '_sim' suffix. This is usually not
        necessary for power because values are unchanged.

    Returns
    -------
    pandas.DataFrame
        Power dataframe with coordinate_system metadata column.
    """

    df = df.copy()

    if keep_original:
        cols = ["Px", "Py", "Pz", "P"]
        df = _maybe_keep_original(df, cols)

    df["coordinate_system"] = "paper_forward_positive"

    return df


# ---------------------------------------------------------------------
# Convenience dispatcher
# ---------------------------------------------------------------------


def transform_to_paper_coordinates(
    df: pd.DataFrame,
    data_type: str,
    keep_original: bool = False,
) -> pd.DataFrame:
    """
    Dispatch coordinate transform based on data type.

    Parameters
    ----------
    df:
        Input dataframe.

    data_type:
        One of:

            "force"
            "power"
            "moment"
            "kinematics"

    keep_original:
        If True, keep original simulation-coordinate values with '_sim' suffix.

    Returns
    -------
    pandas.DataFrame
        Transformed dataframe.
    """

    data_type = data_type.lower()

    if data_type == "force":
        return transform_force_to_paper_coordinates(
            df,
            keep_original=keep_original,
        )

    if data_type == "power":
        return transform_power_to_paper_coordinates(
            df,
            keep_original=keep_original,
        )

    if data_type == "moment":
        return transform_moment_to_paper_coordinates(
            df,
            keep_original=keep_original,
        )

    if data_type == "kinematics":
        return transform_kinematics_to_paper_coordinates(
            df,
            keep_original=keep_original,
        )

    raise ValueError(
        f"Unknown data_type='{data_type}'. "
        "Expected 'force', 'power', 'moment', or 'kinematics'."
    )
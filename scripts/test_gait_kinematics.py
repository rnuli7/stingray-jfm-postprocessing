#!/usr/bin/env python3
"""Numerical checks for the prescribed-gait reconstruction."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stingray_pp.gait_kinematics import (
    GaitParameters,
    extract_trailing_edge,
    gait_displacement_velocity,
    mesh_topology_summary,
    midline_blend,
    read_fortran_ucd,
    startup_ramp,
    trailing_edge_driver_signals,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--geometry",
        help="Optional fish.UCD path for parser and topology checks.",
    )
    return parser.parse_args()


def check_com_cancellation() -> None:
    raw = np.array([321.4, -17.2, 209.3])
    initial = np.array([1.7, 2.3, 3.1])
    rigid_com = np.array([1.92, 2.28, 3.06])
    transformed = np.array(
        [
            0.4433 - raw[0] / 1100.0,
            0.022727 + raw[1] / 1100.0,
            -raw[2] / 1100.0,
        ]
    )
    point_solver_frame = transformed + initial - rigid_com
    amplitude_center = initial + np.array([0.2385, 0.0, 0.0]) - rigid_com
    relative = point_solver_frame - amplitude_center
    expected = transformed - np.array([0.2385, 0.0, 0.0])
    np.testing.assert_allclose(relative, expected, rtol=0.0, atol=2.0e-15)


def check_blend_and_ramp() -> None:
    blend = midline_blend(np.array([-0.1, 0.0, 0.1]), 0.1)
    np.testing.assert_allclose(blend, [0.0, 0.5, 1.0])

    params = GaitParameters()
    time = 0.37 * params.startup_time
    dt = 1.0e-8
    plus = startup_ramp(time + dt, params, derivative_mode="analytic")[0]
    minus = startup_ramp(time - dt, params, derivative_mode="analytic")[0]
    numerical = (plus - minus) / (2.0 * dt)
    analytic = startup_ramp(time, params, derivative_mode="analytic")[1]
    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-7, atol=1.0e-8)

    active_fortran = startup_ramp(time, params, derivative_mode="fortran")[1]
    assert not np.isclose(active_fortran, numerical, rtol=1.0e-2)


def check_gait_derivatives() -> None:
    params = GaitParameters()
    x = np.array([-0.21, 0.03, 0.31, 0.67])
    z = np.array([-0.42, -0.01, 0.01, 0.39])
    x_geometry = x + params.amplitude_center_x_offset
    time = 0.173
    dt = 1.0e-7
    for swim_mode in [0, 1, 2, 3, 4, 5]:
        kwargs = {
            "swim_mode": swim_mode,
            "half_width": 0.5,
            "x_geometry": x_geometry,
            "x_geometry_min": 0.0,
            "disc_length": 1.0,
            "params": params,
            "settled": True,
        }
        displacement_plus, _ = gait_displacement_velocity(
            x,
            z,
            time + dt,
            **kwargs,
        )
        displacement_minus, _ = gait_displacement_velocity(
            x,
            z,
            time - dt,
            **kwargs,
        )
        _, velocity = gait_displacement_velocity(x, z, time, **kwargs)
        numerical = (displacement_plus - displacement_minus) / (2.0 * dt)
        np.testing.assert_allclose(velocity, numerical, rtol=3.0e-9, atol=3.0e-9)


def check_trailing_edge_reduction() -> None:
    trailing_edge = pd.DataFrame(
        {
            "x_te_relative": [0.2, 0.4, 0.4, 0.2],
            "z_relative": [-0.5, -0.1, 0.1, 0.5],
        }
    )
    displacement = np.array([1.0, 1.0, 2.0, 2.0])
    velocity = np.array([2.0, 2.0, 4.0, 4.0])
    reduced = trailing_edge_driver_signals(
        trailing_edge,
        displacement,
        velocity,
        length=1.0,
    )
    assert np.isclose(reduced["d_te_plus"], 1.5)
    assert np.isclose(reduced["d_te_minus"], 0.5)
    assert np.isclose(reduced["v_te_plus"], 3.0)
    assert np.isclose(reduced["v_te_minus"], 1.0)
    assert np.isclose(reduced["q_te_plus"], 10.0)
    assert np.isclose(reduced["q_te_minus"], 6.0)


def check_geometry(path: str | Path) -> None:
    mesh = read_fortran_ucd(path)
    summary = mesh_topology_summary(mesh)
    assert summary["raw_nodes"] == 22769
    assert summary["welded_nodes"] == 4062
    assert summary["faces"] == 8120
    assert summary["boundary_edges"] == 0
    assert summary["nonmanifold_edges"] == 0
    assert summary["euler_characteristic"] == 2
    assert 0.99 < summary["length"] < 1.01

    trailing_edge = extract_trailing_edge(mesh)
    assert len(trailing_edge) == 161
    assert trailing_edge["x_te_relative"].max() > 0.75
    assert trailing_edge["x_te_relative"].min() < 0.21
    assert set(trailing_edge["fin"]) == {"left", "right"}


def main() -> None:
    args = parse_args()
    check_com_cancellation()
    check_blend_and_ramp()
    check_gait_derivatives()
    check_trailing_edge_reduction()
    if args.geometry:
        check_geometry(args.geometry)
    print("Prescribed-gait checks passed.")


if __name__ == "__main__":
    main()

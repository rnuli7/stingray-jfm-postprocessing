from __future__ import annotations

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd

from stingray_pp.h5_diagnostics.features import BodyPose, body_coordinates
from stingray_pp.surface_loading import (
    SurfaceMesh,
    SurfaceLoadingConfig,
    build_offset_calibration,
    integrate_surface_regions,
    select_surface_loading_events,
    write_surface_vtk,
    extract_surface_mesh,
)


def cube_mesh(center_x: float = 0.0) -> SurfaceMesh:
    vertices = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=float,
    )
    vertices[:, 0] += center_x
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [3, 7, 6], [3, 6, 2],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=int,
    )
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    return SurfaceMesh(
        vertices=vertices,
        faces=faces,
        triangle_centroids=np.mean(triangles, axis=1),
        outward_normals=cross / double_area[:, None],
        triangle_areas=0.5 * double_area,
        boundary_edge_count=0,
        nonmanifold_edge_count=0,
    )


def test_default_roi_contains_full_source_geometry_and_gait_excursion() -> None:
    config = SurfaceLoadingConfig()
    x0, x1, y0, y1, z0, z1 = config.body_bounds
    assert x0 < -0.492 and x1 > 0.506
    assert y0 < -0.30 and y1 > 0.30
    assert z0 < -0.50 and z1 > 0.50
    assert config.pressure_offset_cells == (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
    assert config.primary_offset_cells == 0.75


def test_uniform_pressure_on_closed_surface_has_zero_force_and_moment() -> None:
    mesh = cube_mesh(center_x=2.0)
    samples = np.full(mesh.faces.shape[0], 7.5)
    x_body = -mesh.triangle_centroids[:, 0]
    z_body = -mesh.triangle_centroids[:, 2]
    rows, _ = integrate_surface_regions(
        mesh,
        samples,
        reference_pressure=0.0,
        pose=BodyPose(2.0, 0.0, 0.0),
        x_body_paper=x_body,
        z_body_paper=z_body,
    )
    total = next(row for row in rows if row["region"] == "total")
    assert np.isclose(total["Fx_pressure"], 0.0, atol=1.0e-12)
    assert np.isclose(total["Fz_pressure"], 0.0, atol=1.0e-12)
    assert np.isclose(total["My_pressure"], 0.0, atol=1.0e-12)
    assert np.isclose(
        total["My_pressure"],
        total["My_pressure_from_Fx"] + total["My_pressure_from_Fz"],
    )


def test_yaw_decomposition_uses_paper_coordinate_signs() -> None:
    mesh = cube_mesh()
    pressure = np.zeros(mesh.faces.shape[0])
    positive_z_face = mesh.outward_normals[:, 2] > 0.9
    pressure[positive_z_face] = 2.0
    x_body = -mesh.triangle_centroids[:, 0]
    z_body = -mesh.triangle_centroids[:, 2]
    rows, fields = integrate_surface_regions(
        mesh,
        pressure,
        reference_pressure=0.0,
        pose=BodyPose(0.0, 0.0, 0.0),
        x_body_paper=x_body,
        z_body_paper=z_body,
    )
    total = next(row for row in rows if row["region"] == "total")
    assert np.isclose(total["Fz_pressure"], 8.0)
    assert np.isclose(total["My_pressure_from_Fx"], 0.0)
    assert np.isclose(total["My_pressure"], total["My_pressure_from_Fz"])
    assert np.allclose(
        fields["My_pressure"],
        fields["My_pressure_from_Fx"] + fields["My_pressure_from_Fz"],
    )


def test_surface_regions_follow_saved_swimmer_rotation() -> None:
    mesh = cube_mesh()
    angle = np.deg2rad(35.0)
    body_to_world = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    ) @ np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    pose = BodyPose(
        0.0,
        0.0,
        0.0,
        rotation_matrix=body_to_world.T,
        pose_source="rigid_restart",
    )
    x_body, y_body, z_body = body_coordinates(
        mesh.triangle_centroids[:, 0],
        mesh.triangle_centroids[:, 1],
        mesh.triangle_centroids[:, 2],
        pose,
    )
    _, fields = integrate_surface_regions(
        mesh,
        np.ones(mesh.faces.shape[0]),
        reference_pressure=0.0,
        pose=pose,
        x_body_paper=-x_body,
        x_body_sim=x_body,
        y_body_sim=y_body,
        z_body_paper=-z_body,
        z_body_sim=z_body,
    )
    assert np.array_equal(fields["left_fin_indicator"], (z_body >= 0.0))
    assert np.array_equal(fields["anterior_indicator"], (x_body <= 0.0))
    assert not np.array_equal(
        fields["left_fin_indicator"],
        (mesh.triangle_centroids[:, 2] >= 0.0),
    )


def test_pilot_manifest_selection_keeps_clean_cause_response_events() -> None:
    rows = []
    event_rows = [
        ("phase_matched", "base_phase_00_over_4"),
        ("response_matched", "favorable_yaw_moment"),
        ("response_matched", "input_power"),
        ("gait_matched", "positive_te_velocity_asymmetry"),
        ("beat_matched", "relative_phase_00_over_4"),
    ]
    for index, (match_type, event_id) in enumerate(event_rows):
        rows.append(
            {
                "selection_id": f"s{index}",
                "case_id": "startup_inline",
                "match_type": match_type,
                "event_id": event_id,
                "h5_file": f"V{index:05d}.H5",
                "time": float(index),
                "flow_use_for_physics": True,
            }
        )
    rows.append({**rows[0], "selection_id": "withheld", "flow_use_for_physics": False})
    selected = select_surface_loading_events(pd.DataFrame(rows), selection_set="pilot")
    assert set(selected["event_id"]) == {
        "base_phase_00_over_4",
        "favorable_yaw_moment",
        "positive_te_velocity_asymmetry",
    }

    events = select_surface_loading_events(pd.DataFrame(rows), selection_set="events")
    assert set(events["event_id"]) == {
        "favorable_yaw_moment",
        "positive_te_velocity_asymmetry",
    }


def test_calibration_selection_uses_two_amplitude_extrema_and_inline_phase() -> None:
    rows = []
    requested = [
        ("startup_amp", "response_matched", "favorable_yaw_moment"),
        ("startup_amp", "response_matched", "opposing_yaw_moment"),
        ("startup_inline", "phase_matched", "base_phase_00_over_4"),
        ("startup_phase", "response_matched", "favorable_yaw_moment"),
    ]
    for index, (case_id, match_type, event_id) in enumerate(requested):
        rows.append(
            {
                "selection_id": f"c{index}",
                "case_id": case_id,
                "match_type": match_type,
                "event_id": event_id,
                "h5_file": f"V{index:05d}.H5",
                "time": float(index),
                "flow_use_for_physics": True,
            }
        )
    selected = select_surface_loading_events(
        pd.DataFrame(rows), selection_set="calibration"
    )
    assert set(zip(selected["case_id"], selected["event_id"], strict=True)) == {
        ("startup_amp", "favorable_yaw_moment"),
        ("startup_amp", "opposing_yaw_moment"),
        ("startup_inline", "base_phase_00_over_4"),
    }


def test_offset_calibration_chooses_lowest_median_force_vector_error() -> None:
    frames = [
        {
            "surface_frame_key": "a",
            "case_id": "startup_amp",
            "h5_frame_id": 1,
            "h5_frame_time": 1.0,
            "analysis_status": "ok",
            "Fpx_solver": 1.0,
            "Fpz_solver": 0.5,
            "My_solver_total": -0.2,
        },
        {
            "surface_frame_key": "b",
            "case_id": "startup_inline",
            "h5_frame_id": 2,
            "h5_frame_time": 2.0,
            "analysis_status": "ok",
            "Fpx_solver": 0.8,
            "Fpz_solver": 0.1,
            "My_solver_total": 0.01,
        },
    ]
    regions = []
    for frame, solver_x, solver_z in (("a", 1.0, 0.5), ("b", 0.8, 0.1)):
        regions.extend(
            [
                {
                    "surface_frame_key": frame,
                    "region": "total",
                    "pressure_offset_cells": 0.5,
                    "Fx_pressure": 1.25 * solver_x,
                    "Fz_pressure": 1.25 * solver_z,
                    "My_pressure": 0.0,
                    "valid_area_fraction": 1.0,
                },
                {
                    "surface_frame_key": frame,
                    "region": "total",
                    "pressure_offset_cells": 1.0,
                    "Fx_pressure": 1.02 * solver_x,
                    "Fz_pressure": 1.02 * solver_z,
                    "My_pressure": 0.0,
                    "valid_area_fraction": 1.0,
                },
            ]
        )
    validation, summary, recommended = build_offset_calibration(frames, regions)
    assert len(validation) == 4
    assert recommended == 1.0
    recommended_rows = [row for row in summary if row["is_recommended"]]
    assert len(recommended_rows) == 1
    assert recommended_rows[0]["pressure_offset_cells"] == 1.0


def test_vtk_writer_exports_cell_resolved_fields(tmp_path: Path) -> None:
    mesh = cube_mesh()
    count = mesh.faces.shape[0]
    fields = {
        "pressure": np.ones(count),
        "pressure_gauge": np.ones(count),
        "pressure_sample_valid": np.ones(count),
        "pressure_force_paper": np.zeros((count, 3)),
        "My_pressure_from_Fx": np.zeros(count),
        "My_pressure_from_Fz": np.zeros(count),
        "My_pressure": np.zeros(count),
        "x_body_paper": np.zeros(count),
        "y_body_paper": np.zeros(count),
        "z_body_paper": np.zeros(count),
        "x_body_sim": np.zeros(count),
        "y_body_sim": np.zeros(count),
        "z_body_sim": np.zeros(count),
        "left_fin_indicator": np.ones(count),
        "right_fin_indicator": np.zeros(count),
        "anterior_indicator": np.ones(count),
        "posterior_indicator": np.zeros(count),
    }
    path = write_surface_vtk(tmp_path / "surface_binary.vtk", mesh, fields)
    content = path.read_bytes()
    assert b"\nBINARY\n" in content[:160]
    point_header = f"POINTS {mesh.vertices.shape[0]} float\n".encode("ascii")
    point_start = content.index(point_header) + len(point_header)
    points = np.frombuffer(
        content,
        dtype=">f4",
        count=mesh.vertices.size,
        offset=point_start,
    ).reshape(mesh.vertices.shape)
    assert np.allclose(points, mesh.vertices)
    assert b"SCALARS pressure_gauge float 1\n" in content
    assert b"VECTORS pressure_force_paper float\n" in content

    ascii_path = write_surface_vtk(
        tmp_path / "surface_ascii.vtk", mesh, fields, binary=False
    )
    text = ascii_path.read_text(encoding="ascii")
    assert f"POLYGONS {count} {4 * count}" in text
    assert "SCALARS pressure_gauge double 1" in text
    assert "VECTORS pressure_force_paper double" in text
    assert path.stat().st_size < ascii_path.stat().st_size


def test_nonuniform_grid_sphere_surface_is_closed_and_outward() -> None:
    if importlib.util.find_spec("skimage") is None:
        return
    parameter = np.linspace(-1.0, 1.0, 41)
    x = 0.65 * np.sign(parameter) * np.abs(parameter) ** 1.25
    y = 0.55 * np.sign(parameter) * np.abs(parameter) ** 1.15
    z = 0.70 * np.sign(parameter) * np.abs(parameter) ** 1.35
    world_x, world_y, world_z = np.meshgrid(x, y, z, indexing="ij")
    radius = 0.32
    psi = np.sqrt(world_x**2 + world_y**2 + world_z**2) - radius
    mesh = extract_surface_mesh(psi, x, y, z)
    radial_alignment = np.einsum(
        "ij,ij->i", mesh.triangle_centroids, mesh.outward_normals
    )
    assert mesh.closed
    assert np.all(radial_alignment > 0.0)
    assert np.isclose(
        np.sum(mesh.triangle_areas), 4.0 * np.pi * radius**2, rtol=0.08
    )

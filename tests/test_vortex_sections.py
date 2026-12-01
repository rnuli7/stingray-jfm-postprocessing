from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stingray_pp.h5_diagnostics.features import BodyPose
from stingray_pp.vortex_sections import (
    VortexSectionConfig,
    bilateral_section_metrics,
    canonical_plane_geometry,
    extract_q_isosurface,
    sample_component_section,
    section_metrics,
    write_q_isosurface_vtk,
    write_section_npz,
    write_section_vtk,
)


def component_row(side: str = "turn") -> pd.Series:
    return pd.Series(
        {
            "centroid_x_body": 0.0,
            "centroid_y_body": 0.0,
            "centroid_z_body": -0.2 if side == "turn" else 0.2,
            "principal_x_body": 0.0,
            "principal_y_body": -1.0,
            "principal_z_body": 0.0,
            "extent_x_body": 0.4,
            "extent_y_body": 0.2,
            "extent_z_body": 0.4,
        }
    )


def uniform_fields(size: int = 41) -> dict[str, object]:
    coordinate = np.linspace(-0.6, 0.6, size)
    x, y, z = np.meshgrid(coordinate, coordinate, coordinate, indexing="ij")
    q = np.where(x**2 + y**2 + z**2 <= 0.28**2, 1200.0, 0.0)
    shape = q.shape
    return {
        "coordinates": (coordinate, coordinate, coordinate),
        "q": q,
        "lambda2": np.full(shape, -1.0),
        "pressure": x,
        "psi": np.ones(shape),
        "fluid_indicator": np.ones(shape),
        "omega_x": np.zeros(shape),
        "omega_y": np.full(shape, 2.0),
        "omega_z": np.zeros(shape),
        "u": np.zeros(shape),
        "v": np.zeros(shape),
        "w": np.zeros(shape),
    }


def test_component_normal_section_integrates_signed_vorticity(tmp_path: Path) -> None:
    config = VortexSectionConfig(
        q_threshold=900.0,
        resolution=101,
        plane_scale=1.0,
        minimum_half_width=0.2,
        maximum_half_width=0.2,
        minimum_component_voxels=8,
    )
    pose = BodyPose(0.0, 0.0, 0.0)
    geometry = canonical_plane_geometry(component_row(), pose, config)
    assert geometry.normal_axis_body == "y_b"
    assert np.allclose(geometry.normal_body, [0.0, 1.0, 0.0])

    sampled = sample_component_section(
        uniform_fields(), geometry, pose, config, reference_pressure=0.1
    )
    metrics = section_metrics(sampled, geometry)
    assert metrics["section_status"] == "ok"
    assert float(metrics["gamma_signed"]) > 0.0
    assert np.isclose(
        float(metrics["gamma_signed"]),
        2.0 * float(metrics["core_area"]),
        rtol=1.0e-12,
    )
    assert np.isclose(float(metrics["gamma_negative"]), 0.0)

    assert write_section_npz(tmp_path / "section.npz", sampled).is_file()
    assert write_section_vtk(tmp_path / "section.vtk", sampled).is_file()


def test_q_surface_and_bilateral_metrics(tmp_path: Path) -> None:
    config = VortexSectionConfig(
        q_threshold=900.0,
        minimum_component_voxels=8,
    )
    try:
        import skimage  # noqa: F401
    except ImportError:
        surface = None
    else:
        surface = extract_q_isosurface(
            uniform_fields(), BodyPose(0.0, 0.0, 0.0), config
        )
        assert len(surface["vertices"]) > 0
        assert len(surface["faces"]) > 0
        assert write_q_isosurface_vtk(tmp_path / "q.vtk", surface).is_file()

    metrics = pd.DataFrame(
        [
            {
                "case_id": "test",
                "frame_id": 1,
                "phase_target": 0.0,
                "side_q_rank": 1,
                "side_label": "turn",
                "section_status": "ok",
                "gamma_signed": 2.0,
                "gamma_positive": 2.0,
                "gamma_negative": 0.0,
                "gamma_absolute": 2.0,
                "core_area": 0.1,
                "core_pressure_gauge_mean": -1.0,
                "core_pressure_gauge_min": -2.0,
            },
            {
                "case_id": "test",
                "frame_id": 1,
                "phase_target": 0.0,
                "side_q_rank": 1,
                "side_label": "opposite",
                "section_status": "ok",
                "gamma_signed": -1.0,
                "gamma_positive": 0.0,
                "gamma_negative": -1.0,
                "gamma_absolute": 1.0,
                "core_area": 0.1,
                "core_pressure_gauge_mean": -0.5,
                "core_pressure_gauge_min": -1.5,
            },
        ]
    )
    paired = bilateral_section_metrics(metrics)
    assert np.isclose(float(paired.iloc[0]["gamma_activity_asymmetry"]), 1.0 / 3.0)
    assert np.isclose(
        float(paired.iloc[0]["gamma_signed_pair_sum_normalized"]), 1.0 / 3.0
    )

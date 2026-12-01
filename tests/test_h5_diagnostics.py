from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from stingray_pp.h5_diagnostics.calculus import compute_mac_fields, lambda2_from_gradients
from stingray_pp.h5_diagnostics.features import BodyPose
from stingray_pp.h5_diagnostics.grid import make_grid, read_grid_in
from stingray_pp.h5_diagnostics.io import discover_frames, preflight_report
from stingray_pp.h5_diagnostics.pipeline import AnalysisConfig, run_analysis


def uniform_grid(nx: int = 18, ny: int = 14, nz: int = 16):
    x_faces = np.linspace(-1.0, 1.0, nx + 1)
    y_faces = np.linspace(-0.7, 0.7, ny + 1)
    z_faces = np.linspace(-0.9, 0.9, nz + 1)
    x = 0.5 * (x_faces[:-1] + x_faces[1:])
    y = 0.5 * (y_faces[:-1] + y_faces[1:])
    z = 0.5 * (z_faces[:-1] + z_faces[1:])
    return make_grid(x, x_faces, y, y_faces, z, z_faces)


def solid_body_rotation(grid, rotation: float = 2.0):
    x, y, z = grid.x, grid.y, grid.z
    u = -rotation * np.broadcast_to(z[None, None, :], (grid.nx + 1, grid.ny, grid.nz))
    v = np.zeros((grid.nx, grid.ny, grid.nz), dtype=float)
    w = rotation * np.broadcast_to(x[:, None, None], (grid.nx, grid.ny, grid.nz))
    return u, v, w


def write_grid_in(path: Path, grid) -> None:
    values = np.concatenate((grid.x_faces, grid.y_faces, grid.z_faces))
    path.write_text("\n".join(f"{value:.16e}" for value in values), encoding="utf-8")


def write_frame(path: Path, grid, time: float, rotation: float = 2.0) -> None:
    u, v, w = solid_body_rotation(grid, rotation)
    world_x, world_y, world_z = np.meshgrid(grid.x, grid.y, grid.z, indexing="ij")
    pressure = world_x**2 + world_z**2
    psi = np.sqrt(world_x**2 + world_y**2 + world_z**2) - 0.18
    block = (psi < 0.0).astype(np.int32)

    def h5_order(array: np.ndarray) -> np.ndarray:
        return array.transpose(2, 1, 0)

    def pad_x(array: np.ndarray) -> np.ndarray:
        padded = np.empty((grid.nx + 1, grid.ny, grid.nz), dtype=float)
        padded[: grid.nx] = array
        padded[grid.nx] = array[-1]
        return padded

    with h5py.File(path, "w") as handle:
        handle.create_dataset("T", data=np.asarray([time]))
        handle.create_dataset("U", data=h5_order(u))
        handle.create_dataset("V", data=h5_order(pad_x(v)))
        handle.create_dataset("W", data=h5_order(pad_x(w)))
        handle.create_dataset("P", data=h5_order(pad_x(pressure)))
        handle.create_dataset("PSI", data=h5_order(pad_x(psi)))
        handle.create_dataset("BLOCK", data=h5_order(block))
        handle.create_dataset("DT", data=np.asarray([2.0e-4]))
        handle.create_dataset("DTLAST", data=np.asarray([1.9e-4]))


def test_mac_rotation_has_positive_q_negative_lambda2_and_zero_divergence() -> None:
    grid = uniform_grid()
    rotation = 2.0
    u, v, w = solid_body_rotation(grid, rotation)
    fields = compute_mac_fields(
        u,
        v,
        w,
        grid.x,
        grid.x_faces,
        grid.y,
        grid.y_faces[:-1],
        grid.z,
        grid.z_faces[:-1],
    )
    interior = (slice(2, -2), slice(2, -2), slice(2, -2))
    assert np.allclose(fields["divergence"][interior], 0.0, atol=1.0e-12)
    assert np.allclose(fields["q"][interior], rotation**2, rtol=1.0e-12)
    assert np.allclose(fields["lambda2"][interior], -(rotation**2), rtol=1.0e-7)


def test_lambda2_for_pure_extension_is_not_a_vortex() -> None:
    shape = (3, 4, 5)
    zero = np.zeros(shape)
    one = np.ones(shape)
    gradient = {
        "ux": one,
        "uy": zero,
        "uz": zero,
        "vx": zero,
        "vy": -one,
        "vz": zero,
        "wx": zero,
        "wy": zero,
        "wz": zero,
    }
    assert np.all(lambda2_from_gradients(gradient) >= 0.0)


def test_preflight_and_pipeline_on_synthetic_h5(tmp_path: Path) -> None:
    grid = uniform_grid()
    grid_path = tmp_path / "GRID.IN"
    write_grid_in(grid_path, grid)
    write_frame(tmp_path / "V00140.H5", grid, 1.40)
    write_frame(tmp_path / "V00141.H5", grid, 1.41)

    parsed = read_grid_in(grid_path, grid.shape)
    frames = discover_frames(tmp_path, frame_time_scale=0.01)
    report = preflight_report(tmp_path, parsed, frame_time_scale=0.01)
    assert len(frames) == 2
    assert report["time_is_strictly_increasing"]
    assert report["validated_field_shapes"]["U"] == [grid.nz, grid.ny, grid.nx + 1]

    output_dir = tmp_path / "analysis"
    config = AnalysisConfig(
        body_bounds=(-0.8, 0.8, -0.6, 0.6, -0.8, 0.8),
        nose_body_x=-0.6,
        q_threshold=2.0,
        min_component_voxels=4,
        split_components_by_side=True,
        save_slice_extracts=True,
    )
    metrics, components = run_analysis(
        frames,
        parsed,
        output_dir,
        config,
        fixed_pose=BodyPose(0.0, 0.0, 0.0),
    )
    assert len(metrics) == 2
    assert float(metrics[0]["all_relative_divergence_rms"]) < 1.0e-12
    assert np.isclose(float(metrics[0]["saved_dt"]), 2.0e-4)
    assert int(metrics[0]["block_fluid_psi_solid_count"]) == 0
    assert components
    assert {int(component["side_sign"]) for component in components} == {-1, 1}
    assert all(
        float(component["centroid_z_body"]) * int(component["side_sign"]) >= 0.0
        for component in components
    )
    assert all("track_id" in component for component in components)
    assert (output_dir / "frame_metrics.csv").exists()
    assert (output_dir / "q_components.csv").exists()
    assert len(list((output_dir / "extracts").glob("*.npz"))) == 2

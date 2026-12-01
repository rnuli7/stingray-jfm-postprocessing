from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from stingray_pp.h5_diagnostics.features import (
    body_coordinates,
    body_vectors_to_world,
    world_vectors_to_body,
)
from stingray_pp.h5_diagnostics.rigid import (
    RIGID_PAYLOAD_BYTES,
    RigidRestartCatalog,
    RigidRestartSeries,
    read_rigid_restart,
)


def _write_restart(
    path: Path, matrix: np.ndarray, center: tuple[float, float, float] = (1.0, 2.0, 3.0)
) -> None:
    values = np.zeros(24, dtype="<f8")
    values[0:3] = [0.1, 0.2, 0.3]
    values[3:6] = center
    values[6:9] = [0.4, 0.5, 0.6]
    values[15:24] = matrix.reshape(-1, order="F")
    payload = values.tobytes()
    marker = struct.pack("<i", RIGID_PAYLOAD_BYTES)
    path.write_bytes(marker + payload + marker)


def test_rigid_restart_reproduces_solver_coordinate_transform(tmp_path: Path) -> None:
    angle_y = np.deg2rad(31.0)
    angle_x = np.deg2rad(-17.0)
    body_to_world = np.array(
        [
            [np.cos(angle_y), 0.0, np.sin(angle_y)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle_y), 0.0, np.cos(angle_y)],
        ]
    ) @ np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(angle_x), -np.sin(angle_x)],
            [0.0, np.sin(angle_x), np.cos(angle_x)],
        ]
    )
    world_to_body = body_to_world.T
    restart = tmp_path / "RIGID00000084_POSITION.DAT"
    _write_restart(restart, world_to_body)

    state = read_rigid_restart(restart)
    pose = state.to_pose()
    body_point = np.array([0.25, -0.1, 0.4])
    world_point = body_vectors_to_world(body_point, pose) + pose.center
    recovered = np.array(body_coordinates(*world_point, pose))

    assert np.allclose(state.rotation_world_to_body, world_to_body)
    assert np.allclose(recovered, body_point)
    assert np.allclose(
        world_vectors_to_body(body_vectors_to_world(body_point, pose), pose),
        body_point,
    )
    assert np.allclose(pose.angular_velocity_world, [0.4, 0.5, 0.6])

    catalog = RigidRestartCatalog(tmp_path)
    assert catalog.path_for_frame(84).name == restart.name


def test_rigid_restart_series_interpolates_full_orientation(tmp_path: Path) -> None:
    matrix_0 = np.eye(3)
    angle = np.deg2rad(90.0)
    body_to_world_1 = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    _write_restart(
        tmp_path / "RIGID00000000_POSITION.DAT", matrix_0, (0.0, 0.0, 0.0)
    )
    _write_restart(
        tmp_path / "RIGID00000100_POSITION.DAT",
        body_to_world_1.T,
        (2.0, 0.0, 0.0),
    )
    pose = RigidRestartSeries(tmp_path, frame_time_scale=0.01).pose_at(0.5)
    assert np.allclose(pose.center, [1.0, 0.0, 0.0])
    assert np.isclose(pose.rotation_determinant, 1.0)
    assert pose.rotation_orthogonality_error < 1.0e-12
    assert np.isclose(pose.yaw, np.deg2rad(45.0))

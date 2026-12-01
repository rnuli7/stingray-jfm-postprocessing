"""Read the solver's Fortran rigid-body position restart records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .features import BodyPose
from .io import FrameInfo


RIGID_VALUE_COUNT = 24
RIGID_PAYLOAD_BYTES = RIGID_VALUE_COUNT * np.dtype("f8").itemsize


@dataclass(frozen=True)
class RigidState:
    velocity_world: np.ndarray
    center_world: np.ndarray
    angular_velocity_world: np.ndarray
    angular_acceleration_world: np.ndarray
    acceleration_world: np.ndarray
    rotation_world_to_body: np.ndarray
    source_path: Path

    def to_pose(self) -> BodyPose:
        matrix = self.rotation_world_to_body
        yaw = float(np.arctan2(matrix[2, 0], matrix[0, 0]))
        return BodyPose(
            center_x=float(self.center_world[0]),
            center_y=float(self.center_world[1]),
            center_z=float(self.center_world[2]),
            yaw=yaw,
            yaw_rate=float(self.angular_velocity_world[1]),
            omega_x=float(self.angular_velocity_world[0]),
            omega_z=float(self.angular_velocity_world[2]),
            rotation_matrix=matrix,
            pose_source="rigid_restart",
            source_path=str(self.source_path),
        )


def _decode_payload(payload: bytes, dtype: np.dtype, path: Path) -> RigidState | None:
    if len(payload) != RIGID_PAYLOAD_BYTES:
        return None
    values = np.frombuffer(payload, dtype=dtype).astype(float)
    matrix = values[15:24].reshape((3, 3), order="F")
    orthogonality_error = float(
        np.linalg.norm(matrix @ matrix.T - np.eye(3), ord="fro")
    )
    determinant = float(np.linalg.det(matrix))
    if orthogonality_error > 5.0e-3 or not np.isclose(
        determinant, 1.0, atol=5.0e-3
    ):
        return None
    return RigidState(
        velocity_world=values[0:3].copy(),
        center_world=values[3:6].copy(),
        angular_velocity_world=values[6:9].copy(),
        angular_acceleration_world=values[9:12].copy(),
        acceleration_world=values[12:15].copy(),
        rotation_world_to_body=matrix.copy(),
        source_path=path,
    )


def read_rigid_restart(path: str | Path, *, body_index: int = 0) -> RigidState:
    """Decode one body from ``RIGID########_POSITION.DAT``.

    The solver writes one Fortran unformatted sequential record per body. The
    record-marker width and endianness are detected from the payload length and
    the proper-rotation constraint on ``ROT_MATX_S``.
    """
    path = Path(path)
    raw = path.read_bytes()
    if body_index < 0:
        raise ValueError("body_index must be nonnegative.")

    for endian in ("<", ">"):
        float_dtype = np.dtype(f"{endian}f8")
        for marker_code in ("i4", "i8"):
            marker_dtype = np.dtype(f"{endian}{marker_code}")
            marker_bytes = marker_dtype.itemsize
            record_bytes = marker_bytes + RIGID_PAYLOAD_BYTES + marker_bytes
            offset = body_index * record_bytes
            if offset + record_bytes > len(raw):
                continue
            leading = int(
                np.frombuffer(
                    raw[offset : offset + marker_bytes], dtype=marker_dtype
                )[0]
            )
            trailing_start = offset + marker_bytes + RIGID_PAYLOAD_BYTES
            trailing = int(
                np.frombuffer(
                    raw[trailing_start : trailing_start + marker_bytes],
                    dtype=marker_dtype,
                )[0]
            )
            if leading != RIGID_PAYLOAD_BYTES or trailing != leading:
                continue
            payload = raw[
                offset + marker_bytes : offset + marker_bytes + RIGID_PAYLOAD_BYTES
            ]
            state = _decode_payload(payload, float_dtype, path)
            if state is not None:
                return state

    # Some compilers can emit an unwrapped stream; retain a validated fallback.
    offset = body_index * RIGID_PAYLOAD_BYTES
    for endian in ("<", ">"):
        payload = raw[offset : offset + RIGID_PAYLOAD_BYTES]
        state = _decode_payload(payload, np.dtype(f"{endian}f8"), path)
        if state is not None:
            return state

    raise ValueError(
        f"Could not decode a valid rigid-body record from {path}; "
        f"file size={len(raw)} bytes, body_index={body_index}."
    )


def _numeric_token(path: Path) -> tuple[str, int]:
    matches = re.findall(r"(\d+)", path.stem)
    if not matches:
        raise ValueError(f"No numeric frame token in {path.name}.")
    token = matches[-1]
    return token, int(token)


class RigidRestartCatalog:
    """Map H5 frame identifiers to their exact saved rigid-body states."""

    def __init__(self, root: str | Path, *, body_index: int = 0):
        self.root = Path(root).expanduser().resolve()
        self.body_index = int(body_index)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Rigid restart directory does not exist: {self.root}")
        self._by_id: dict[int, Path] = {}
        for path in sorted(self.root.glob("RIGID*_POSITION.DAT")):
            try:
                _, frame_id = _numeric_token(path)
            except ValueError:
                continue
            if frame_id in self._by_id:
                raise ValueError(
                    f"Multiple rigid restart files map to frame {frame_id}: "
                    f"{self._by_id[frame_id]} and {path}."
                )
            self._by_id[frame_id] = path
        if not self._by_id:
            raise FileNotFoundError(
                f"No RIGID*_POSITION.DAT files were found in {self.root}."
            )

    def path_for_frame(
        self, frame_id: int, *, h5_path: str | Path | None = None
    ) -> Path:
        if h5_path is not None:
            token, numeric_id = _numeric_token(Path(h5_path))
            direct = self.root / f"RIGID{token}_POSITION.DAT"
            if direct.is_file():
                return direct
            if numeric_id in self._by_id:
                return self._by_id[numeric_id]
        if int(frame_id) in self._by_id:
            return self._by_id[int(frame_id)]
        expected = self.root / f"RIGID{int(frame_id):08d}_POSITION.DAT"
        raise FileNotFoundError(
            f"Rigid restart for frame {frame_id} was not found; expected {expected}."
        )

    def state_for_frame(
        self, frame_id: int, *, h5_path: str | Path | None = None
    ) -> RigidState:
        return read_rigid_restart(
            self.path_for_frame(frame_id, h5_path=h5_path),
            body_index=self.body_index,
        )

    def pose_for_frame(
        self, frame_id: int, *, h5_path: str | Path | None = None
    ) -> BodyPose:
        return self.state_for_frame(frame_id, h5_path=h5_path).to_pose()

    def pose_for_info(self, frame: FrameInfo) -> BodyPose:
        return self.pose_for_frame(frame.frame_id, h5_path=frame.path)


class RigidRestartSeries:
    """Interpolate saved rigid states for diagnostics sampled between frames."""

    def __init__(
        self,
        root: str | Path,
        *,
        body_index: int = 0,
        frame_time_scale: float = 0.01,
    ):
        catalog = RigidRestartCatalog(root, body_index=body_index)
        samples: list[tuple[float, RigidState]] = []
        for frame_id, path in sorted(catalog._by_id.items()):
            token, _ = _numeric_token(path)
            time = float(frame_id) * float(frame_time_scale)
            h5_path = catalog.root / f"RIGID{token}.H5"
            if h5_path.is_file():
                try:
                    import h5py

                    with h5py.File(h5_path, "r") as handle:
                        if "T" in handle:
                            values = np.asarray(handle["T"][...], dtype=float).ravel()
                            if values.size and np.isfinite(values[0]):
                                time = float(values[0])
                except OSError:
                    pass
            samples.append(
                (time, read_rigid_restart(path, body_index=body_index))
            )
        samples.sort(key=lambda item: item[0])
        times = np.asarray([item[0] for item in samples], dtype=float)
        unique = np.concatenate(([True], np.diff(times) > 0.0))
        self.times = times[unique]
        self.states = [state for keep, (_, state) in zip(unique, samples) if keep]
        if len(self.states) < 2:
            raise ValueError("Rigid restart interpolation requires at least two times.")
        body_to_world = np.stack(
            [state.rotation_world_to_body.T for state in self.states]
        )
        self._slerp = Slerp(self.times, Rotation.from_matrix(body_to_world))
        self.root = catalog.root

    def pose_at(self, time: float) -> BodyPose:
        sample_time = float(np.clip(time, self.times[0], self.times[-1]))

        def interpolate(attribute: str) -> np.ndarray:
            values = np.stack([getattr(state, attribute) for state in self.states])
            return np.array(
                [np.interp(sample_time, self.times, values[:, axis]) for axis in range(3)]
            )

        center = interpolate("center_world")
        omega = interpolate("angular_velocity_world")
        matrix = self._slerp(sample_time).as_matrix().T
        yaw = float(np.arctan2(matrix[2, 0], matrix[0, 0]))
        return BodyPose(
            center_x=float(center[0]),
            center_y=float(center[1]),
            center_z=float(center[2]),
            yaw=yaw,
            yaw_rate=float(omega[1]),
            omega_x=float(omega[0]),
            omega_z=float(omega[2]),
            rotation_matrix=matrix,
            pose_source="rigid_restart_interpolated",
            source_path=str(self.root),
        )

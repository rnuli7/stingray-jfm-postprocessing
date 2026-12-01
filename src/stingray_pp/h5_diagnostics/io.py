"""Memory-bounded reads and preflight inspection of solver HDF5 frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    hdf5plugin = None

import h5py
import numpy as np

from .grid import Grid


@dataclass(frozen=True)
class FrameInfo:
    path: Path
    frame_id: int
    time: float | None = None


@dataclass(frozen=True)
class IndexBox:
    """Half-open cell-index box in solver x, y, z order."""

    i0: int
    i1: int
    j0: int
    j1: int
    k0: int
    k1: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.i1 - self.i0, self.j1 - self.j0, self.k1 - self.k0

    def expanded(self, halo: int, grid: Grid) -> "IndexBox":
        return IndexBox(
            max(0, self.i0 - halo),
            min(grid.nx, self.i1 + halo),
            max(0, self.j0 - halo),
            min(grid.ny, self.j1 + halo),
            max(0, self.k0 - halo),
            min(grid.nz, self.k1 + halo),
        )


def _dataset_scalar(dataset: h5py.Dataset) -> float | None:
    values = np.asarray(dataset[...]).ravel()
    if values.size == 0:
        return None
    value = float(values[0])
    return value if np.isfinite(value) else None


def discover_frames(
    data_dir: str | Path,
    *,
    pattern: str = "V*.H5",
    frame_time_scale: float | None = None,
) -> list[FrameInfo]:
    """Discover frames and obtain time from T, falling back to filename scaling."""
    data_dir = Path(data_dir)
    paths = sorted(data_dir.glob(pattern))
    frames: list[FrameInfo] = []
    for path in paths:
        matches = re.findall(r"(\d+)", path.stem)
        if not matches:
            continue
        frame_id = int(matches[-1])
        time: float | None = None
        try:
            with h5py.File(path, "r") as handle:
                if "T" in handle:
                    time = _dataset_scalar(handle["T"])
        except OSError:
            pass
        if time is None and frame_time_scale is not None:
            time = frame_time_scale * frame_id
        frames.append(FrameInfo(path=path, frame_id=frame_id, time=time))
    return sorted(frames, key=lambda frame: frame.frame_id)


def inspect_frame(path: str | Path) -> dict[str, Any]:
    """Return dataset metadata without loading three-dimensional arrays."""
    path = Path(path)
    result: dict[str, Any] = {"path": str(path), "datasets": {}}
    with h5py.File(path, "r") as handle:
        for name, item in handle.items():
            if not isinstance(item, h5py.Dataset):
                continue
            result["datasets"][name] = {
                "shape": list(item.shape),
                "dtype": str(item.dtype),
                "compression": item.compression,
                "chunks": list(item.chunks) if item.chunks else None,
            }
        if "T" in handle:
            result["time"] = _dataset_scalar(handle["T"])
    return result


def validate_frame_layout(
    path: str | Path,
    grid: Grid,
    *,
    required: tuple[str, ...] = ("U", "V", "W", "P", "PSI"),
) -> dict[str, list[int]]:
    """Validate expected datasets and the solver's (NZ, NY, NX or NX+1) layout."""
    shapes: dict[str, list[int]] = {}
    missing: list[str] = []
    with h5py.File(path, "r") as handle:
        for name in required:
            if name not in handle:
                missing.append(name)
                continue
            shape = tuple(int(value) for value in handle[name].shape)
            shapes[name] = list(shape)
            if len(shape) != 3:
                raise ValueError(f"Dataset {name} has shape {shape}; expected a 3-D field.")
            if shape[0] != grid.nz or shape[1] != grid.ny or shape[2] not in {
                grid.nx,
                grid.nx + 1,
            }:
                raise ValueError(
                    f"Dataset {name} has shape {shape}; expected "
                    f"({grid.nz}, {grid.ny}, {grid.nx}) or "
                    f"({grid.nz}, {grid.ny}, {grid.nx + 1})."
                )
    if missing:
        raise ValueError(f"Missing required datasets in {path}: {', '.join(missing)}")
    return shapes


def _read_xyz(
    dataset: h5py.Dataset,
    *,
    k: slice,
    j: slice,
    i: slice,
) -> np.ndarray:
    """Read H5 (z,y,x), return NumPy (x,y,z) as float64."""
    return np.asarray(dataset[k, j, i], dtype=np.float64).transpose(2, 1, 0)


def read_cell_field(handle: h5py.File, name: str, box: IndexBox, grid: Grid) -> np.ndarray:
    """Read one cell-centered field, cropping the saved extra x plane if present."""
    if name not in handle:
        raise KeyError(f"Dataset {name!r} is not present in {handle.filename}.")
    dataset = handle[name]
    if dataset.ndim != 3:
        raise ValueError(f"Dataset {name} is not a 3-D field.")
    if dataset.shape[2] < grid.nx:
        raise ValueError(f"Dataset {name} has too few x planes for NX={grid.nx}.")
    return _read_xyz(
        dataset,
        k=slice(box.k0, box.k1),
        j=slice(box.j0, box.j1),
        i=slice(box.i0, box.i1),
    )


def read_mac_velocity(
    handle: h5py.File,
    box: IndexBox,
    grid: Grid,
    *,
    names: tuple[str, str, str] = ("U", "V", "W"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read lower-face-indexed MAC velocity arrays over an index box.

    U retains NX+1 x-faces. V and W use the first NX x planes and the stored
    lower y- and z-face indexing used by this solver.
    """
    u_name, v_name, w_name = names
    for name in names:
        if name not in handle:
            raise KeyError(f"Dataset {name!r} is not present in {handle.filename}.")
    u = _read_xyz(
        handle[u_name],
        k=slice(box.k0, box.k1),
        j=slice(box.j0, box.j1),
        i=slice(box.i0, box.i1 + 1),
    )
    v = _read_xyz(
        handle[v_name],
        k=slice(box.k0, box.k1),
        j=slice(box.j0, box.j1),
        i=slice(box.i0, box.i1),
    )
    w = _read_xyz(
        handle[w_name],
        k=slice(box.k0, box.k1),
        j=slice(box.j0, box.j1),
        i=slice(box.i0, box.i1),
    )
    expected = box.shape
    if u.shape != (expected[0] + 1, expected[1], expected[2]):
        raise ValueError(f"U ROI shape {u.shape} is inconsistent with box {expected}.")
    if v.shape != expected or w.shape != expected:
        raise ValueError(f"V/W ROI shapes {v.shape}/{w.shape} are inconsistent with {expected}.")
    return u, v, w


def preflight_report(
    data_dir: str | Path,
    grid: Grid,
    *,
    pattern: str = "V*.H5",
    frame_time_scale: float | None = None,
) -> dict[str, Any]:
    frames = discover_frames(data_dir, pattern=pattern, frame_time_scale=frame_time_scale)
    if not frames:
        raise FileNotFoundError(f"No files matching {pattern!r} in {data_dir}.")
    first = inspect_frame(frames[0].path)
    last = inspect_frame(frames[-1].path)
    shapes = validate_frame_layout(frames[0].path, grid)
    frame_ids = np.asarray([frame.frame_id for frame in frames], dtype=int)
    times = np.asarray(
        [frame.time if frame.time is not None else np.nan for frame in frames], dtype=float
    )
    missing_ids: list[int] = []
    if frame_ids.size > 1:
        unique_steps, counts = np.unique(np.diff(frame_ids), return_counts=True)
        common_step = int(unique_steps[np.argmax(counts)])
        if common_step > 0:
            expected_ids = set(range(int(frame_ids[0]), int(frame_ids[-1]) + 1, common_step))
            missing_ids = sorted(expected_ids.difference(frame_ids.tolist()))
    monotonic_time = bool(np.all(np.diff(times[np.isfinite(times)]) > 0.0))
    return {
        "data_dir": str(Path(data_dir)),
        "pattern": pattern,
        "frame_count": len(frames),
        "first_frame": frames[0].frame_id,
        "last_frame": frames[-1].frame_id,
        "first_time": frames[0].time,
        "last_time": frames[-1].time,
        "time_is_strictly_increasing": monotonic_time,
        "missing_frame_ids": missing_ids,
        "grid": {
            "shape_xyz": list(grid.shape),
            "source": grid.source,
            "source_layout": grid.source_layout,
        },
        "validated_field_shapes": shapes,
        "first_file": first,
        "last_file": last,
    }

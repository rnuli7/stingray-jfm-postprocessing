"""Structured-grid parsing and spatial indexing for solver HDF5 output."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class Grid:
    """Cell-center and face coordinates in simulation axes."""

    x: np.ndarray
    x_faces: np.ndarray
    y: np.ndarray
    y_faces: np.ndarray
    z: np.ndarray
    z_faces: np.ndarray
    source: str = "generated"
    source_layout: str = "faces"

    @property
    def nx(self) -> int:
        return int(self.x.size)

    @property
    def ny(self) -> int:
        return int(self.y.size)

    @property
    def nz(self) -> int:
        return int(self.z.size)

    @property
    def dx(self) -> np.ndarray:
        return np.diff(self.x_faces)

    @property
    def dy(self) -> np.ndarray:
        return np.diff(self.y_faces)

    @property
    def dz(self) -> np.ndarray:
        return np.diff(self.z_faces)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.nx, self.ny, self.nz

    def bounds_to_indices(
        self,
        bounds: tuple[float, float, float, float, float, float],
        *,
        halo: int = 0,
    ) -> tuple[int, int, int, int, int, int]:
        """Return clipped half-open indices containing a physical box."""
        x0, x1, y0, y1, z0, z1 = bounds

        def axis_indices(values: np.ndarray, lower: float, upper: float) -> tuple[int, int]:
            if lower > upper:
                lower, upper = upper, lower
            i0 = int(np.searchsorted(values, lower, side="left")) - halo
            i1 = int(np.searchsorted(values, upper, side="right")) + halo
            return max(0, i0), min(values.size, i1)

        i0, i1 = axis_indices(self.x, x0, x1)
        j0, j1 = axis_indices(self.y, y0, y1)
        k0, k1 = axis_indices(self.z, z0, z1)
        if min(i1 - i0, j1 - j0, k1 - k0) < 3:
            raise ValueError(
                "The requested HDF5 region contains fewer than three cells on an axis. "
                "Check the ROI, body pose, and GRID.IN dimensions."
            )
        return i0, i1, j0, j1, k0, k1


def make_grid(
    x: np.ndarray,
    x_faces: np.ndarray,
    y: np.ndarray,
    y_faces: np.ndarray,
    z: np.ndarray,
    z_faces: np.ndarray,
    *,
    source: str = "generated",
    source_layout: str = "faces",
) -> Grid:
    grid = Grid(
        x=np.asarray(x, dtype=float),
        x_faces=np.asarray(x_faces, dtype=float),
        y=np.asarray(y, dtype=float),
        y_faces=np.asarray(y_faces, dtype=float),
        z=np.asarray(z, dtype=float),
        z_faces=np.asarray(z_faces, dtype=float),
        source=source,
        source_layout=source_layout,
    )
    if (
        grid.x_faces.size != grid.nx + 1
        or grid.y_faces.size != grid.ny + 1
        or grid.z_faces.size != grid.nz + 1
    ):
        raise ValueError("Each face-coordinate array must have one more entry than its centers.")
    if min(np.min(grid.dx), np.min(grid.dy), np.min(grid.dz)) <= 0.0:
        raise ValueError("Grid coordinates must increase and all cell widths must be positive.")
    return grid


_NUMBER_RE = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_LAYOUTS = (
    ("centers", 0),
    ("faces", 1),
    ("centers_1ghost", 2),
    ("faces_1ghost", 3),
    ("centers_2ghost", 4),
    ("solver_faces_2ghost", 5),
)
_LAYOUT_BONUS = {
    "faces": 2.0,
    "centers_1ghost": 3.0,
    "faces_1ghost": 4.0,
    "centers_2ghost": 5.0,
    "solver_faces_2ghost": 6.0,
}


def _strip_comment(line: str) -> str:
    cut = len(line)
    for marker in ("//", "!", "#", "%"):
        position = line.find(marker)
        if position >= 0:
            cut = min(cut, position)
    return line[:cut]


def _is_monotone(values: np.ndarray) -> bool:
    if values.size < 2 or not np.all(np.isfinite(values)):
        return False
    difference = np.diff(values)
    return bool(np.all(difference > 0.0) or np.all(difference < 0.0))


def _faces_from_centers(centers: np.ndarray) -> np.ndarray:
    faces = np.empty(centers.size + 1, dtype=float)
    faces[1:-1] = 0.5 * (centers[:-1] + centers[1:])
    faces[0] = centers[0] - 0.5 * (centers[1] - centers[0])
    faces[-1] = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return faces


def _physical_axis(values: np.ndarray, layout: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    if layout == "centers":
        centers, faces = values, _faces_from_centers(values)
    elif layout == "faces":
        faces = values
        centers = 0.5 * (faces[:-1] + faces[1:])
    elif layout == "centers_1ghost":
        centers = values[1:-1]
        faces = _faces_from_centers(centers)
    elif layout == "faces_1ghost":
        faces = values[1:-1]
        centers = 0.5 * (faces[:-1] + faces[1:])
    elif layout == "centers_2ghost":
        centers = values[2:-2]
        faces = _faces_from_centers(centers)
    elif layout == "solver_faces_2ghost":
        faces = values[2:-2]
        centers = 0.5 * (faces[:-1] + faces[1:])
    else:
        raise ValueError(f"Unsupported GRID.IN layout: {layout}")
    return centers, faces


def _same_vectors(first: list[np.ndarray], second: list[np.ndarray]) -> bool:
    for left, right in zip(first, second, strict=True):
        if left.size != right.size:
            return False
        scale = max(1.0, float(np.max(np.abs(left))))
        if np.any(np.abs(left - right) > 1.0e-11 * scale):
            return False
    return True


def read_grid_in(path: str | Path, expected_size: tuple[int, int, int]) -> Grid:
    """Parse the solver GRID.IN flat coordinate block.

    The solver has used several layouts over time. This searches N through N+5
    entries per axis, handles one or two ghost layers, and permits any axis order.
    The algorithm is adapted from the validated Surface_Features grid reader.
    """
    path = Path(path)
    expected = tuple(int(value) for value in expected_size)
    if len(expected) != 3 or min(expected) < 2:
        raise ValueError("expected_size must be (NX, NY, NZ) with each value at least 2.")

    text = path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"([0-9.])[dD]([+-]?[0-9]+)", r"\1E\2", text)
    numbers: list[float] = []
    for line in text.splitlines():
        numbers.extend(float(token) for token in re.findall(_NUMBER_RE, _strip_comment(line)))
    values = np.asarray(numbers, dtype=float)
    if values.size == 0:
        raise ValueError(f"GRID.IN contains no readable numeric values: {path}")

    candidates: list[tuple[float, list[np.ndarray], str, int]] = []
    for layout, extra in _LAYOUTS:
        lengths_xyz = np.asarray(expected, dtype=int) + extra
        for permutation in itertools.permutations(range(3)):
            file_lengths = [int(lengths_xyz[permutation[index]]) for index in range(3)]
            block_length = sum(file_lengths)
            if block_length > values.size:
                continue
            for offset in range(values.size - block_length + 1):
                block = values[offset : offset + block_length]
                pieces: list[np.ndarray] = []
                cursor = 0
                for length in file_lengths:
                    pieces.append(block[cursor : cursor + length])
                    cursor += length
                if not all(_is_monotone(piece) for piece in pieces):
                    continue
                vectors: list[np.ndarray] = [np.empty(0), np.empty(0), np.empty(0)]
                for file_axis in range(3):
                    vectors[permutation[file_axis]] = pieces[file_axis]
                center_count = _physical_axis(vectors[0], layout)[0].size
                if center_count != expected[0]:
                    continue
                score = _LAYOUT_BONUS.get(layout, 0.0) - 1.0e-3 * offset
                for vector in vectors:
                    spacing = np.abs(np.diff(vector))
                    ratio = spacing.max() / max(spacing.min(), np.finfo(float).eps)
                    score -= max(0.0, np.log10(ratio) - 8.0)
                candidates.append((score, vectors, layout, offset))

    if not candidates:
        raise ValueError(
            f"Could not identify coordinate arrays in {path} for grid {expected}. "
            "Confirm the global NX, NY, and NZ values."
        )
    best = max(candidates, key=lambda candidate: candidate[0])
    for score, vectors, _, _ in candidates:
        if abs(score - best[0]) <= 1.0e-10 and not _same_vectors(vectors, best[1]):
            raise ValueError("GRID.IN parsing is ambiguous; multiple coordinate blocks tie.")

    _, vectors, layout, _ = best
    vectors = [vector[::-1] if vector[-1] < vector[0] else vector for vector in vectors]
    x, x_faces = _physical_axis(vectors[0], layout)
    y, y_faces = _physical_axis(vectors[1], layout)
    z, z_faces = _physical_axis(vectors[2], layout)
    grid = make_grid(
        x,
        x_faces,
        y,
        y_faces,
        z,
        z_faces,
        source=str(path),
        source_layout=layout,
    )
    if grid.shape != expected:
        raise ValueError(f"Parsed grid {grid.shape} does not match expected {expected}.")
    return grid

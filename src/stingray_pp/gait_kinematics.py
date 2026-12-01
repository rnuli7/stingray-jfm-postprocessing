"""Surface-resolved reconstruction of the prescribed stingray gait.

The geometry transform and gait equations mirror ``IBM_GEO_READ_COMPLEXGRID``,
``STINGRAY_APPLY_UNDULATION``, ``STINGRAY_VELOCITY``, and ``FIND_COM_RIGID``.
The Eulerian-grid centre of mass cancels from the relative coordinates used by
the gait, so the prescribed field can be evaluated exactly from ``fish.UCD``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd

from stingray_pp.config import get_case
from stingray_pp.plotting import (
    apply_plot_style,
    format_axes,
    get_case_label,
    get_case_plot_kwargs,
    get_color,
    get_figure_size,
    save_figure,
)


@dataclass(frozen=True)
class SurfaceMesh:
    """Welded triangular surface in the initial-placement coordinate frame."""

    vertices: np.ndarray
    faces: np.ndarray
    raw_node_count: int
    raw_face_count: int
    source_path: Path

    @property
    def relative_vertices(self) -> np.ndarray:
        vertices = self.vertices.copy()
        vertices[:, 0] -= GaitParameters().amplitude_center_x_offset
        return vertices

    @property
    def length(self) -> float:
        return float(np.ptp(self.vertices[:, 0]))

    @property
    def half_width(self) -> float:
        return float(np.ptp(self.vertices[:, 2]) / 2.0)


@dataclass(frozen=True)
class GaitParameters:
    """Constants in the supplied Fortran gait implementation."""

    amplitude_coefficients: tuple[float, ...] = (
        0.006987,
        0.007396,
        0.090721,
        0.254352,
        -0.438664,
        0.998176,
        0.568174,
        0.717056,
        0.002863,
    )
    pi: float = 3.1415926
    wave_number: float = 7.565
    base_frequency: float = 2.385
    fast_frequency: float = 2.862
    startup_time: float = 0.02
    amplitude_center_x_offset: float = 0.2385
    midline_blend_fraction: float = 0.05
    distal_gain: float = 0.15
    distal_start: float = 0.60
    posterior_gain: float = 0.12
    posterior_start: float = 0.30
    posterior_full: float = 0.50


def read_fortran_ucd(path: str | Path, *, weld_decimals: int = 10) -> SurfaceMesh:
    """Read the AVS UCD subset consumed by ``IBM_GEO_READ_COMPLEXGRID``.

    Node-data records following the face block are intentionally ignored, as
    they are in the Fortran reader. Exact duplicate coordinates are welded for
    topological and surface-integration operations.
    """

    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as stream:
        header: list[str] | None = None
        for line in stream:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) >= 5:
                try:
                    [int(value) for value in fields[:5]]
                except ValueError:
                    continue
                header = fields
                break
        if header is None:
            raise ValueError(f"Could not find a UCD size header in {path}.")

        n_nodes, n_faces = int(header[0]), int(header[1])
        raw_vertices = np.empty((n_nodes, 3), dtype=float)
        node_tags = np.empty(n_nodes, dtype=int)
        for index in range(n_nodes):
            fields = next(stream).split()
            if len(fields) < 4:
                raise ValueError(f"Malformed UCD node record {index + 1}.")
            node_tags[index] = int(fields[0])
            raw_vertices[index] = [float(value) for value in fields[1:4]]

        tag_to_index = {int(tag): index for index, tag in enumerate(node_tags)}
        raw_faces = np.empty((n_faces, 3), dtype=int)
        for index in range(n_faces):
            fields = next(stream).split()
            if len(fields) < 6 or fields[2].lower() != "tri":
                raise ValueError(
                    f"UCD face {index + 1} is not a three-node triangle."
                )
            try:
                raw_faces[index] = [tag_to_index[int(tag)] for tag in fields[3:6]]
            except KeyError as exc:
                raise ValueError(f"UCD face {index + 1} references an unknown node.") from exc

    # Exact transform from IBM_GEO_READ_COMPLEXGRID with X/Y/Z_INI set to zero.
    vertices = np.column_stack(
        [
            0.4433 - raw_vertices[:, 0] / 1100.0,
            0.022727 + raw_vertices[:, 1] / 1100.0,
            -raw_vertices[:, 2] / 1100.0,
        ]
    )

    rounded = np.round(vertices, weld_decimals)
    _, first_indices, inverse = np.unique(
        rounded,
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    order = np.argsort(first_indices)
    first_indices = first_indices[order]
    old_unique_to_new = np.empty(len(order), dtype=int)
    old_unique_to_new[order] = np.arange(len(order))
    faces = old_unique_to_new[inverse[raw_faces]]
    vertices = vertices[first_indices]

    if np.any(
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 2] == faces[:, 0])
    ):
        raise ValueError("Welding created a degenerate triangle.")

    return SurfaceMesh(
        vertices=vertices,
        faces=faces,
        raw_node_count=n_nodes,
        raw_face_count=n_faces,
        source_path=path,
    )


def mesh_topology_summary(mesh: SurfaceMesh) -> dict[str, Any]:
    """Return closure, area, volume, and volume-centroid diagnostics."""

    triangles = mesh.vertices[mesh.faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    face_area = 0.5 * np.linalg.norm(cross, axis=1)
    edges = np.sort(
        np.vstack(
            [
                mesh.faces[:, [0, 1]],
                mesh.faces[:, [1, 2]],
                mesh.faces[:, [2, 0]],
            ]
        ),
        axis=1,
    )
    _, edge_counts = np.unique(edges, axis=0, return_counts=True)
    volume_six = np.einsum(
        "ij,ij->i",
        triangles[:, 0],
        np.cross(triangles[:, 1], triangles[:, 2]),
    )
    volume = float(np.sum(volume_six) / 6.0)
    centroid = np.sum(
        volume_six[:, None]
        * (triangles[:, 0] + triangles[:, 1] + triangles[:, 2])
        / 24.0,
        axis=0,
    ) / volume
    params = GaitParameters()
    amp_center_rel = np.array(
        [params.amplitude_center_x_offset, 0.0, 0.0]
    ) - centroid
    return {
        "source_path": str(mesh.source_path),
        "raw_nodes": mesh.raw_node_count,
        "welded_nodes": len(mesh.vertices),
        "faces": len(mesh.faces),
        "unique_edges": len(edge_counts),
        "boundary_edges": int(np.count_nonzero(edge_counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(edge_counts != 2)),
        "euler_characteristic": int(len(mesh.vertices) - len(edge_counts) + len(mesh.faces)),
        "surface_area": float(np.sum(face_area)),
        "signed_volume": volume,
        "centroid_x_mesh": float(centroid[0]),
        "centroid_y_mesh": float(centroid[1]),
        "centroid_z_mesh": float(centroid[2]),
        "amp_center_rel_x_mesh": float(amp_center_rel[0]),
        "amp_center_rel_y_mesh": float(amp_center_rel[1]),
        "amp_center_rel_z_mesh": float(amp_center_rel[2]),
        "length": mesh.length,
        "half_width": mesh.half_width,
        "x_relative_min": float(mesh.relative_vertices[:, 0].min()),
        "x_relative_max": float(mesh.relative_vertices[:, 0].max()),
        "z_relative_min": float(mesh.relative_vertices[:, 2].min()),
        "z_relative_max": float(mesh.relative_vertices[:, 2].max()),
    }


def amplitude_envelope(
    x_relative: np.ndarray,
    z_relative: np.ndarray,
    params: GaitParameters | None = None,
) -> np.ndarray:
    """Evaluate the exact polynomial amplitude envelope from the Fortran."""

    if params is None:
        params = GaitParameters()
    a2, b2, c2, d2, e2, f2, g2, h2, i2 = params.amplitude_coefficients
    x = np.asarray(x_relative, dtype=float)
    z = np.abs(np.asarray(z_relative, dtype=float))
    return np.abs(
        a2
        + b2 * x
        + c2 * x**2
        + d2 * z**2
        + e2 * x**3
        + f2 * x * z**2
        + g2 * x**4
        + h2 * x**2 * z**2
        + i2 * z**4
    )


def midline_blend(z_relative: np.ndarray, blend_half_width: float) -> np.ndarray:
    """Quintic weight of the left-fin gait rule."""

    scaled = np.asarray(z_relative, dtype=float) / max(blend_half_width, 1.0e-12)
    return np.where(
        scaled <= -1.0,
        0.0,
        np.where(
            scaled >= 1.0,
            1.0,
            0.5 + 1.25 * scaled**3 - 0.75 * scaled**5,
        ),
    )


def startup_ramp(
    time: float,
    params: GaitParameters | None = None,
    *,
    derivative_mode: str = "fortran",
) -> tuple[float, float]:
    """Return the startup factor and derivative.

    ``derivative_mode='fortran'`` reproduces the active source line. The
    ``'analytic'`` option uses the derivative of the stated ramp function and
    therefore has the additional squared denominator.
    """

    if params is None:
        params = GaitParameters()
    if derivative_mode not in {"fortran", "analytic"}:
        raise ValueError("derivative_mode must be 'fortran' or 'analytic'.")
    if time <= 0.0:
        return 0.0, 0.0
    if time > params.startup_time:
        return 1.0, 0.0
    denominator = (
        params.startup_time**2
        - 2.0 * params.startup_time * time
        + 2.0 * time**2
    )
    ramp = time**2 / denominator
    numerator = 2.0 * params.startup_time * time * (params.startup_time - time)
    derivative = numerator / denominator
    if derivative_mode == "analytic":
        derivative /= denominator
    return ramp, derivative


def _distal_amplitude_scale(
    x_geometry: np.ndarray,
    z_relative: np.ndarray,
    *,
    x_min: float,
    disc_length: float,
    half_width: float,
    params: GaitParameters,
) -> np.ndarray:
    z_norm = np.clip(np.abs(z_relative) / max(half_width, 1.0e-12), 0.0, 1.0)
    zeta = (z_norm - params.distal_start) / (1.0 - params.distal_start)
    zeta = np.clip(zeta, 0.0, 1.0)
    mask_z = zeta**2 * (3.0 - 2.0 * zeta)
    x_norm = np.clip((x_geometry - x_min) / max(disc_length, 1.0e-12), 0.0, 1.0)
    xi = np.clip(
        (x_norm - params.posterior_start)
        / (params.posterior_full - params.posterior_start),
        0.0,
        1.0,
    )
    mask_x = xi**2 * (3.0 - 2.0 * xi)
    return 1.0 + mask_x * (params.posterior_gain + params.distal_gain * mask_z)


def gait_displacement_velocity(
    x_relative: np.ndarray,
    z_relative: np.ndarray,
    time: float,
    *,
    swim_mode: int,
    half_width: float,
    x_geometry: np.ndarray | None = None,
    x_geometry_min: float | None = None,
    disc_length: float | None = None,
    params: GaitParameters | None = None,
    settled: bool = True,
    startup_derivative_mode: str = "fortran",
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate body-frame vertical displacement and velocity."""

    if params is None:
        params = GaitParameters()
    x = np.asarray(x_relative, dtype=float)
    z = np.asarray(z_relative, dtype=float)
    amp = amplitude_envelope(x, z, params)
    if settled:
        ramp, ramp_derivative = 1.0, 0.0
    else:
        ramp, ramp_derivative = startup_ramp(
            time,
            params,
            derivative_mode=startup_derivative_mode,
        )
    blend = midline_blend(
        z,
        params.midline_blend_fraction * max(half_width, 1.0e-12),
    )

    def component(
        frequency: float,
        *,
        phase_offset: float = 0.0,
        amplitude_scale: np.ndarray | float = 1.0,
        displacement_sign: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        argument = params.wave_number * x - 2.0 * params.pi * frequency * time + phase_offset
        scale = amp * amplitude_scale * displacement_sign
        displacement = scale * ramp * np.cos(argument)
        velocity = scale * (
            ramp_derivative * np.cos(argument)
            + 2.0 * params.pi * frequency * ramp * np.sin(argument)
        )
        return displacement, velocity

    if swim_mode == 0:
        return component(params.base_frequency)
    if swim_mode == 3:
        return component(params.base_frequency, displacement_sign=-1.0)

    right_displacement, right_velocity = component(params.base_frequency)
    if swim_mode == 1:
        left_displacement, left_velocity = component(
            params.base_frequency,
            phase_offset=params.pi / 2.0,
        )
    elif swim_mode == 2:
        left_displacement, left_velocity = component(
            params.base_frequency,
            amplitude_scale=1.2,
        )
    elif swim_mode == 4:
        left_displacement, left_velocity = component(params.fast_frequency)
    elif swim_mode == 5:
        if x_geometry is None or x_geometry_min is None or disc_length is None:
            raise ValueError("Swim mode 5 requires geometry-range information.")
        left_scale = _distal_amplitude_scale(
            np.asarray(x_geometry, dtype=float),
            z,
            x_min=x_geometry_min,
            disc_length=disc_length,
            half_width=half_width,
            params=params,
        )
        left_displacement, left_velocity = component(
            params.base_frequency,
            amplitude_scale=left_scale,
        )
    else:
        raise ValueError(f"Unsupported STINGRAY_SWIM_MOD={swim_mode}.")
    displacement = blend * left_displacement + (1.0 - blend) * right_displacement
    velocity = blend * left_velocity + (1.0 - blend) * right_velocity
    return displacement, velocity


def extract_trailing_edge(
    mesh: SurfaceMesh,
    *,
    n_span: int = 161,
) -> pd.DataFrame:
    """Extract the posterior planform envelope ``x_TE(z)`` from mesh edges."""

    if n_span < 21:
        raise ValueError("n_span must be at least 21.")
    relative = mesh.relative_vertices
    x, z = relative[:, 0], relative[:, 2]
    edge_nodes = np.sort(
        np.vstack(
            [
                mesh.faces[:, [0, 1]],
                mesh.faces[:, [1, 2]],
                mesh.faces[:, [2, 0]],
            ]
        ),
        axis=1,
    )
    edge_nodes = np.unique(edge_nodes, axis=0)
    x0, x1 = x[edge_nodes[:, 0]], x[edge_nodes[:, 1]]
    z0, z1 = z[edge_nodes[:, 0]], z[edge_nodes[:, 1]]
    z_min, z_max = np.minimum(z0, z1), np.maximum(z0, z1)
    stations = np.linspace(float(z.min()), float(z.max()), n_span + 2)[1:-1]
    x_te = np.full(n_span, np.nan)
    for index, station in enumerate(stations):
        crossing = (z_min <= station) & (station <= z_max) & (z0 != z1)
        fraction = (station - z0[crossing]) / (z1[crossing] - z0[crossing])
        intersections = x0[crossing] + fraction * (x1[crossing] - x0[crossing])
        if intersections.size:
            x_te[index] = np.max(intersections)
    if not np.all(np.isfinite(x_te)):
        raise ValueError("Could not intersect the full span of the surface mesh.")
    return pd.DataFrame(
        {
            "z_relative": stations,
            "x_te_relative": x_te,
            "fin": np.where(stations >= 0.0, "left", "right"),
        }
    )


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(finite):
        return np.nan
    values = values[finite]
    weights = weights[finite]
    order = np.argsort(values)
    values = values[order]
    cumulative = np.cumsum(weights[order])
    return float(np.interp(quantile * cumulative[-1], cumulative, values))


def _line_vertex_weights(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    segment = np.hypot(np.diff(x), np.diff(z))
    weights = np.zeros_like(x)
    weights[:-1] += 0.5 * segment
    weights[1:] += 0.5 * segment
    return weights


def surface_kinematic_metrics(
    mesh: SurfaceMesh,
    displacement: np.ndarray,
    velocity: np.ndarray,
) -> list[dict[str, float | str]]:
    """Calculate metrics for the surface halves governed by each fin rule."""

    deformed = mesh.vertices.copy()
    deformed[:, 1] += displacement
    triangles = deformed[mesh.faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    norm = np.linalg.norm(cross, axis=1)
    area = 0.5 * norm
    normal_y = np.divide(
        cross[:, 1],
        norm,
        out=np.zeros_like(norm),
        where=norm > 1.0e-14,
    )
    face_displacement = displacement[mesh.faces].mean(axis=1)
    face_velocity = velocity[mesh.faces].mean(axis=1)
    face_normal_velocity = face_velocity * normal_y
    face_z = mesh.relative_vertices[mesh.faces, 2].mean(axis=1)
    vertex_z = mesh.relative_vertices[:, 2]
    output: list[dict[str, float | str]] = []
    for fin, face_mask, vertex_mask in [
        ("left", face_z >= 0.0, vertex_z >= 0.0),
        ("right", face_z < 0.0, vertex_z < 0.0),
    ]:
        weights = area[face_mask]
        total = float(np.sum(weights))
        if total <= 0.0:
            continue
        d = face_displacement[face_mask]
        v = face_velocity[face_mask]
        vn = face_normal_velocity[face_mask]
        output.append(
            {
                "fin": fin,
                "surface_area": total,
                "displacement_rms": float(np.sqrt(np.sum(weights * d**2) / total)),
                "vertical_velocity_rms": float(np.sqrt(np.sum(weights * v**2) / total)),
                "normal_velocity_rms": float(np.sqrt(np.sum(weights * vn**2) / total)),
                "vertical_velocity_abs_p95": _weighted_quantile(np.abs(v), weights, 0.95),
                "vertical_velocity_max_abs": float(np.max(np.abs(velocity[vertex_mask]))),
            }
        )
    return output


def trailing_edge_kinematic_metrics(
    trailing_edge: pd.DataFrame,
    displacement: np.ndarray,
    velocity: np.ndarray,
) -> list[dict[str, float | str]]:
    """Calculate arc-length-weighted metrics along each curved trailing edge."""

    x = trailing_edge["x_te_relative"].to_numpy(dtype=float)
    z = trailing_edge["z_relative"].to_numpy(dtype=float)
    output: list[dict[str, float | str]] = []
    for fin, mask in [("left", z >= 0.0), ("right", z < 0.0)]:
        x_fin, z_fin = x[mask], z[mask]
        d_fin, v_fin = displacement[mask], velocity[mask]
        weights = _line_vertex_weights(x_fin, z_fin)
        total = float(np.sum(weights))
        output.append(
            {
                "fin": fin,
                "trailing_edge_arc_length": total,
                "te_displacement_rms": float(np.sqrt(np.sum(weights * d_fin**2) / total)),
                "te_velocity_rms": float(np.sqrt(np.sum(weights * v_fin**2) / total)),
                "te_velocity_abs_p95": _weighted_quantile(np.abs(v_fin), weights, 0.95),
                "te_velocity_max_abs": float(np.max(np.abs(v_fin))),
            }
        )
    return output


def trailing_edge_driver_signals(
    trailing_edge: pd.DataFrame,
    displacement: np.ndarray,
    velocity: np.ndarray,
    *,
    length: float = 1.0,
) -> dict[str, float]:
    """Reduce the two pectoral-fin trailing edges into signed gait drivers."""

    if length <= 0.0:
        raise ValueError("length must be positive.")
    x = trailing_edge["x_te_relative"].to_numpy(dtype=float)
    z = trailing_edge["z_relative"].to_numpy(dtype=float)
    reduced: dict[str, float] = {}
    for fin, mask in [("left", z >= 0.0), ("right", z < 0.0)]:
        weights = _line_vertex_weights(x[mask], z[mask])
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0.0:
            raise ValueError(f"Trailing-edge arc length is zero for the {fin} fin.")
        d_fin = np.asarray(displacement, dtype=float)[mask]
        v_fin = np.asarray(velocity, dtype=float)[mask]
        reduced[f"d_te_{fin}"] = float(np.sum(weights * d_fin) / weight_sum) / length
        reduced[f"v_te_{fin}"] = float(np.sum(weights * v_fin) / weight_sum)
        reduced[f"q_te_{fin}"] = float(np.sum(weights * v_fin**2) / weight_sum)

    for stem in ["d_te", "v_te", "q_te"]:
        left = reduced[f"{stem}_left"]
        right = reduced[f"{stem}_right"]
        reduced[f"{stem}_plus"] = 0.5 * (left + right)
        reduced[f"{stem}_minus"] = 0.5 * (left - right)
    return reduced


def compute_gait_phase_data(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    trailing_edge: pd.DataFrame,
    case_ids: list[str],
    *,
    n_phase: int = 64,
    params: GaitParameters | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return surface metrics, TE metrics, and the full TE phase field."""

    if params is None:
        params = GaitParameters()
    if n_phase < 16:
        raise ValueError("n_phase must be at least 16.")
    # Include the true endpoint. It equals phase zero for single-frequency
    # cases, but not for the left fin in mode 4 after one base period.
    phases = np.linspace(0.0, 1.0, n_phase + 1)
    relative = mesh.relative_vertices
    te_x = trailing_edge["x_te_relative"].to_numpy(dtype=float)
    te_z = trailing_edge["z_relative"].to_numpy(dtype=float)
    surface_rows: list[dict[str, Any]] = []
    te_metric_rows: list[dict[str, Any]] = []
    te_field_rows: list[pd.DataFrame] = []

    for case_id in case_ids:
        gait = get_case(config, case_id).get("prescribed_gait", {})
        if "swim_mode" not in gait:
            raise KeyError(f"Case '{case_id}' has no prescribed_gait.swim_mode.")
        swim_mode = int(gait["swim_mode"])
        for phase in phases:
            time = phase / params.base_frequency
            displacement, velocity = gait_displacement_velocity(
                relative[:, 0],
                relative[:, 2],
                time,
                swim_mode=swim_mode,
                half_width=mesh.half_width,
                x_geometry=mesh.vertices[:, 0],
                x_geometry_min=float(mesh.vertices[:, 0].min()),
                disc_length=mesh.length,
                params=params,
                settled=True,
            )
            te_displacement, te_velocity = gait_displacement_velocity(
                te_x,
                te_z,
                time,
                swim_mode=swim_mode,
                half_width=mesh.half_width,
                x_geometry=te_x + params.amplitude_center_x_offset,
                x_geometry_min=float(mesh.vertices[:, 0].min()),
                disc_length=mesh.length,
                params=params,
                settled=True,
            )
            for row in surface_kinematic_metrics(mesh, displacement, velocity):
                surface_rows.append(
                    {"case_id": case_id, "swim_mode": swim_mode, "phase": phase, **row}
                )
            for row in trailing_edge_kinematic_metrics(
                trailing_edge, te_displacement, te_velocity
            ):
                te_metric_rows.append(
                    {"case_id": case_id, "swim_mode": swim_mode, "phase": phase, **row}
                )
            te_field_rows.append(
                pd.DataFrame(
                    {
                        "case_id": case_id,
                        "swim_mode": swim_mode,
                        "phase": phase,
                        "z_relative": te_z,
                        "x_te_relative": te_x,
                        "fin": trailing_edge["fin"].to_numpy(),
                        "displacement": te_displacement,
                        "velocity": te_velocity,
                    }
                )
            )

    return (
        pd.DataFrame(surface_rows),
        pd.DataFrame(te_metric_rows),
        pd.concat(te_field_rows, ignore_index=True),
    )


def _save(
    fig: plt.Figure,
    output_dir: Path,
    filename: str,
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in save_figure(fig, output_dir / filename, config, close=True):
        print(f"  saved: {path}")


def _projected_polygons(mesh: SurfaceMesh) -> list[np.ndarray]:
    relative = mesh.relative_vertices
    return [relative[face][:, [0, 2]] / mesh.length for face in mesh.faces]


def _planform_axis(ax: plt.Axes, config: dict[str, Any], mesh: SurfaceMesh) -> None:
    relative = mesh.relative_vertices
    format_axes(
        ax,
        config,
        xlabel=r"$x_{\mathrm{rel}}/L$",
        ylabel=r"$z_{\mathrm{rel}}/L$",
        xlim=(
            float(relative[:, 0].min() / mesh.length),
            float(relative[:, 0].max() / mesh.length),
        ),
        ylim=(
            float(relative[:, 2].min() / mesh.length),
            float(relative[:, 2].max() / mesh.length),
        ),
        grid=False,
        minor_ticks=False,
    )
    ax.set_aspect("equal", adjustable="box")


def _plot_geometry(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    trailing_edge: pd.DataFrame,
    output_dir: Path,
    params: GaitParameters,
) -> None:
    polygons = _projected_polygons(mesh)
    relative = mesh.relative_vertices
    amplitude = amplitude_envelope(relative[:, 0], relative[:, 2], params)
    face_amplitude = amplitude[mesh.faces].mean(axis=1) / mesh.length
    width, _ = get_figure_size(config, "one_and_half_column")
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.45))

    collection = PolyCollection(
        polygons,
        array=face_amplitude,
        cmap="viridis",
        edgecolors="none",
        rasterized=True,
    )
    axes[0].add_collection(collection)
    axes[0].plot(
        trailing_edge["x_te_relative"] / mesh.length,
        trailing_edge["z_relative"] / mesh.length,
        color=get_color(config, "black", "#000000"),
        linewidth=0.6,
    )
    _planform_axis(axes[0], config, mesh)
    axes[0].set_title(r"$A(x,z)/L$")
    colorbar = fig.colorbar(collection, ax=axes[0], pad=0.02)
    colorbar.set_label(r"$A/L$")

    geometry = PolyCollection(
        polygons,
        facecolors=get_color(config, "light_gray", "#BDBDBD"),
        edgecolors="none",
        rasterized=True,
    )
    axes[1].add_collection(geometry)
    axes[1].plot(
        trailing_edge["x_te_relative"] / mesh.length,
        trailing_edge["z_relative"] / mesh.length,
        color=get_color(config, "asym_phase", "#9A3030"),
        linewidth=0.8,
    )
    _planform_axis(axes[1], config, mesh)
    axes[1].set_title(r"$x_{\mathrm{TE}}(z)/L$")
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "gait_geometry_amplitude_envelope", config)


def _plot_surface_fields(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    case_id: str,
    output_dir: Path,
    params: GaitParameters,
) -> None:
    swim_mode = int(get_case(config, case_id)["prescribed_gait"]["swim_mode"])
    phases = np.array([0.0, 0.25, 0.5, 0.75])
    phase_labels = [r"0", r"1/4", r"1/2", r"3/4"]
    relative = mesh.relative_vertices
    values: list[tuple[np.ndarray, np.ndarray]] = []
    for phase in phases:
        values.append(
            gait_displacement_velocity(
                relative[:, 0],
                relative[:, 2],
                phase / params.base_frequency,
                swim_mode=swim_mode,
                half_width=mesh.half_width,
                x_geometry=mesh.vertices[:, 0],
                x_geometry_min=float(mesh.vertices[:, 0].min()),
                disc_length=mesh.length,
                params=params,
                settled=True,
            )
        )
    d_limit = max(float(np.max(np.abs(item[0]))) for item in values) / mesh.length
    v_limit = max(float(np.max(np.abs(item[1]))) for item in values)
    polygons = _projected_polygons(mesh)
    width, height = get_figure_size(config, "double_column")
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(
        2,
        5,
        width_ratios=[1.0, 1.0, 1.0, 1.0, 0.045],
        left=0.08,
        right=0.96,
        bottom=0.10,
        top=0.91,
        wspace=0.13,
        hspace=0.08,
    )
    axes = np.asarray(
        [[fig.add_subplot(grid[row, column]) for column in range(4)] for row in range(2)]
    )
    colorbar_axes = [fig.add_subplot(grid[row, 4]) for row in range(2)]
    d_norm = Normalize(-d_limit, d_limit)
    v_norm = Normalize(-v_limit, v_limit)
    for column, (phase, phase_label, (displacement, velocity)) in enumerate(
        zip(phases, phase_labels, values)
    ):
        for row, field, norm in [
            (0, displacement / mesh.length, d_norm),
            (1, velocity, v_norm),
        ]:
            face_values = field[mesh.faces].mean(axis=1)
            collection = PolyCollection(
                polygons,
                array=face_values,
                cmap="RdBu_r",
                norm=norm,
                edgecolors="none",
                rasterized=True,
            )
            axes[row, column].add_collection(collection)
            _planform_axis(axes[row, column], config, mesh)
            if column > 0:
                axes[row, column].set_ylabel(None)
                axes[row, column].set_yticklabels([])
            if row == 0:
                axes[row, column].set_xlabel(None)
                axes[row, column].set_xticklabels([])
                axes[row, column].set_title(rf"$\phi_b={phase_label}$")
    cbar_d = fig.colorbar(
        ScalarMappable(norm=d_norm, cmap="RdBu_r"),
        cax=colorbar_axes[0],
    )
    cbar_d.set_label(r"$d/L$")
    cbar_v = fig.colorbar(
        ScalarMappable(norm=v_norm, cmap="RdBu_r"),
        cax=colorbar_axes[1],
    )
    cbar_v.set_label(r"$v_y~(L~\mathrm{s}^{-1})$")
    fig.suptitle(get_case_label(config, case_id), y=0.995)
    _save(fig, output_dir, f"gait_surface_fields_{case_id}", config)


def _periodic_xy(phase: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(phase)
    phase = np.asarray(phase)[order]
    values = np.asarray(values)[order]
    if phase[-1] < 1.0 - 1.0e-12:
        phase = np.concatenate([phase, [1.0]])
        values = np.concatenate([values, [values[0]]])
    return phase, values


def _plot_metric_table(
    config: dict[str, Any],
    table: pd.DataFrame,
    case_ids: list[str],
    output_dir: Path,
    *,
    specs: list[tuple[str, str, str, float]],
    filename: str,
) -> None:
    width, height = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(2, 2, figsize=(width, height))
    for ax, (fin, column, ylabel, scale) in zip(axes.flat, specs):
        for case_id in case_ids:
            rows = table[(table["case_id"] == case_id) & (table["fin"] == fin)]
            if rows.empty:
                continue
            x, y = _periodic_xy(
                rows["phase"].to_numpy(dtype=float),
                rows[column].to_numpy(dtype=float) / scale,
            )
            ax.plot(x, y, **get_case_plot_kwargs(config, case_id))
        format_axes(
            ax,
            config,
            xlabel=r"$\phi_b$",
            ylabel=ylabel,
            xlim=(0.0, 1.0),
            grid=False,
            minor_ticks=False,
        )
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels([r"$0$", r"$1/4$", r"$1/2$", r"$3/4$", r"$1$"])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(case_ids), frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92), pad=0.55)
    _save(fig, output_dir, filename, config)


def _plot_trailing_edge_profiles(
    config: dict[str, Any],
    te_field: pd.DataFrame,
    case_id: str,
    output_dir: Path,
    mesh: SurfaceMesh,
) -> None:
    phases = [0.0, 0.25, 0.5, 0.75]
    phase_labels = [r"0", r"1/4", r"1/2", r"3/4"]
    colors = ["#222222", "#3B6FB6", "#6F3C70", "#B24A3A"]
    rows = te_field[te_field["case_id"] == case_id]
    width, _ = get_figure_size(config, "one_and_half_column")
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.45))
    for phase, phase_label, color in zip(phases, phase_labels, colors):
        phase_rows = rows[np.isclose(rows["phase"], phase)]
        label = rf"$\phi_b={phase_label}$"
        axes[0].plot(
            phase_rows["z_relative"] / mesh.length,
            phase_rows["displacement"] / mesh.length,
            color=color,
            label=label,
        )
        axes[1].plot(
            phase_rows["z_relative"] / mesh.length,
            phase_rows["velocity"],
            color=color,
            label=label,
        )
    for ax, ylabel in zip(
        axes,
        [r"$d_{\mathrm{TE}}/L$", r"$v_{\mathrm{TE}}~(L~\mathrm{s}^{-1})$"],
    ):
        format_axes(
            ax,
            config,
            xlabel=r"$z_{\mathrm{rel}}/L$",
            ylabel=ylabel,
            grid=False,
            minor_ticks=False,
        )
        ax.axhline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
        ax.axvline(0.0, color=get_color(config, "medium_gray"), linewidth=0.4)
    axes[0].set_title(r"$d_{\mathrm{TE}}(z,\phi_b)$")
    axes[1].set_title(r"$v_{\mathrm{TE}}(z,\phi_b)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.86), pad=0.55)
    _save(fig, output_dir, f"gait_trailing_edge_profiles_{case_id}", config)


def _startup_ramp_diagnostics(
    config: dict[str, Any],
    output_dir: Path,
    params: GaitParameters,
) -> None:
    time = np.linspace(0.0, params.startup_time, 201)
    ramp = np.empty_like(time)
    derivative_source = np.empty_like(time)
    derivative_analytic = np.empty_like(time)
    for index, value in enumerate(time):
        ramp[index], derivative_source[index] = startup_ramp(
            float(value),
            params,
            derivative_mode="fortran",
        )
        _, derivative_analytic[index] = startup_ramp(
            float(value),
            params,
            derivative_mode="analytic",
        )
    table = pd.DataFrame(
        {
            "time": time,
            "base_cycle": time * params.base_frequency,
            "startup_fraction": ramp,
            "startup_fraction_derivative_source": derivative_source,
            "startup_fraction_derivative_analytic": derivative_analytic,
        }
    )
    path = output_dir / "gait_startup_ramp.csv"
    table.to_csv(path, index=False)
    print(f"  saved: {path}")

    width, _ = get_figure_size(config, "single_column")
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.15))
    x = table["base_cycle"]
    for ax, values, ylabel in [
        (axes[0], ramp, r"$S$"),
        (axes[1], derivative_source, r"$S'_{\mathrm{src}}$"),
    ]:
        ax.plot(x, values, color=get_color(config, "black", "#000000"))
        format_axes(
            ax,
            config,
            xlabel=r"$t/T_b$",
            ylabel=ylabel,
            xlim=(0.0, params.startup_time * params.base_frequency),
            grid=False,
            minor_ticks=False,
        )
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "gait_startup_ramp", config)


def _phase_landmarks(
    surface_metrics: pd.DataFrame,
    te_metrics: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for table, columns, region in [
        (
            surface_metrics,
            ["displacement_rms", "vertical_velocity_rms", "normal_velocity_rms"],
            "surface",
        ),
        (
            te_metrics,
            ["te_displacement_rms", "te_velocity_rms", "te_velocity_abs_p95"],
            "trailing_edge",
        ),
    ]:
        for (case_id, fin), group in table.groupby(["case_id", "fin"]):
            for column in columns:
                index = group[column].idxmax()
                rows.append(
                    {
                        "case_id": case_id,
                        "fin": fin,
                        "region": region,
                        "quantity": column,
                        "phase_at_max": float(group.loc[index, "phase"]),
                        "maximum": float(group.loc[index, column]),
                    }
                )
    return pd.DataFrame(rows)


def _frequency_supercycle(
    config: dict[str, Any],
    mesh: SurfaceMesh,
    trailing_edge: pd.DataFrame,
    case_id: str,
    output_dir: Path,
    params: GaitParameters,
    *,
    n_time: int = 321,
) -> None:
    gait = get_case(config, case_id).get("prescribed_gait", {})
    if int(gait.get("swim_mode", -1)) != 4:
        return
    base_cycles = np.linspace(0.0, 5.0, n_time)
    x = trailing_edge["x_te_relative"].to_numpy(dtype=float)
    z = trailing_edge["z_relative"].to_numpy(dtype=float)
    displacement = np.empty((len(z), n_time))
    velocity = np.empty_like(displacement)
    metric_rows: list[dict[str, Any]] = []
    for column, cycle in enumerate(base_cycles):
        d, v = gait_displacement_velocity(
            x,
            z,
            cycle / params.base_frequency,
            swim_mode=4,
            half_width=mesh.half_width,
            params=params,
            settled=True,
        )
        displacement[:, column] = d
        velocity[:, column] = v
        for row in trailing_edge_kinematic_metrics(trailing_edge, d, v):
            metric_rows.append({"case_id": case_id, "base_cycle": cycle, **row})

    field_rows = []
    for column, cycle in enumerate(base_cycles):
        field_rows.append(
            pd.DataFrame(
                {
                    "case_id": case_id,
                    "base_cycle": cycle,
                    "z_relative": z,
                    "x_te_relative": x,
                    "displacement": displacement[:, column],
                    "velocity": velocity[:, column],
                }
            )
        )
    field_path = output_dir / "frequency_supercycle_trailing_edge_field.csv"
    pd.concat(field_rows, ignore_index=True).to_csv(field_path, index=False)
    print(f"  saved: {field_path}")
    metric_path = output_dir / "frequency_supercycle_trailing_edge_metrics.csv"
    pd.DataFrame(metric_rows).to_csv(metric_path, index=False)
    print(f"  saved: {metric_path}")

    width, _ = get_figure_size(config, "double_column")
    fig, axes = plt.subplots(1, 2, figsize=(width, 2.55))
    for ax, values, label in [
        (axes[0], displacement / mesh.length, r"$d_{\mathrm{TE}}/L$"),
        (axes[1], velocity, r"$v_{\mathrm{TE}}~(L~\mathrm{s}^{-1})$"),
    ]:
        limit = float(np.nanmax(np.abs(values)))
        image = ax.pcolormesh(
            base_cycles,
            z / mesh.length,
            values,
            shading="auto",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            rasterized=True,
        )
        format_axes(
            ax,
            config,
            xlabel=r"$t/T_b$",
            ylabel=r"$z_{\mathrm{rel}}/L$",
            xlim=(0.0, 5.0),
            grid=False,
            minor_ticks=False,
        )
        colorbar = fig.colorbar(image, ax=ax, pad=0.02)
        colorbar.set_label(label)
    fig.tight_layout(pad=0.55)
    _save(fig, output_dir, "frequency_supercycle_trailing_edge", config)


def plot_gait_kinematics(
    config: dict[str, Any],
    geometry_path: str | Path,
    output_dir: str | Path,
    *,
    case_ids: list[str],
    n_phase: int = 64,
    n_span: int = 161,
) -> None:
    """Generate the complete surface-resolved prescribed-kinematics set."""

    apply_plot_style(config)
    output_dir = Path(output_dir) / "gait_kinematics"
    output_dir.mkdir(parents=True, exist_ok=True)
    params = GaitParameters()
    mesh = read_fortran_ucd(geometry_path)
    trailing_edge = extract_trailing_edge(mesh, n_span=n_span)

    summary = mesh_topology_summary(mesh)
    summary.update(
        {
            "fortran_pi": params.pi,
            "base_frequency_hz": params.base_frequency,
            "base_period_source_s": 1.0 / params.base_frequency,
            "fast_frequency_hz": params.fast_frequency,
            "fast_period_source_s": 1.0 / params.fast_frequency,
            "configured_period_s": float(
                config.get("cases_data", {}).get("metadata", {}).get("time_period", np.nan)
            ),
            "amp_center_x_offset_from_rigid_cs": params.amplitude_center_x_offset,
            "rigid_com_cancels_from_gait_coordinates": True,
            "x_relative_formula": "0.2048 - x_ucd/1100",
            "y_relative_formula": "0.022727 + y_ucd/1100",
            "z_relative_formula": "-z_ucd/1100",
            "startup_derivative_source_matches_ramp": False,
        }
    )
    summary_path = output_dir / "gait_geometry_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    print(f"  saved: {summary_path}")
    trailing_path = output_dir / "gait_trailing_edge_geometry.csv"
    trailing_edge.to_csv(trailing_path, index=False)
    print(f"  saved: {trailing_path}")

    surface_metrics, te_metrics, te_field = compute_gait_phase_data(
        config,
        mesh,
        trailing_edge,
        case_ids,
        n_phase=n_phase,
        params=params,
    )
    for table, filename in [
        (surface_metrics, "gait_surface_phase_metrics.csv"),
        (te_metrics, "gait_trailing_edge_phase_metrics.csv"),
        (te_field, "gait_trailing_edge_phase_field.csv"),
    ]:
        path = output_dir / filename
        table.to_csv(path, index=False)
        print(f"  saved: {path}")
    landmarks = _phase_landmarks(surface_metrics, te_metrics)
    landmark_path = output_dir / "gait_phase_landmarks.csv"
    landmarks.to_csv(landmark_path, index=False)
    print(f"  saved: {landmark_path}")

    _startup_ramp_diagnostics(config, output_dir, params)
    _plot_geometry(config, mesh, trailing_edge, output_dir, params)
    _plot_metric_table(
        config,
        surface_metrics,
        case_ids,
        output_dir,
        specs=[
            ("left", "displacement_rms", r"$d_{\mathrm{rms},L}/L$", mesh.length),
            ("right", "displacement_rms", r"$d_{\mathrm{rms},R}/L$", mesh.length),
            ("left", "normal_velocity_rms", r"$v_{n,\mathrm{rms},L}~(L~\mathrm{s}^{-1})$", 1.0),
            ("right", "normal_velocity_rms", r"$v_{n,\mathrm{rms},R}~(L~\mathrm{s}^{-1})$", 1.0),
        ],
        filename="gait_surface_phase_metrics",
    )
    _plot_metric_table(
        config,
        te_metrics,
        case_ids,
        output_dir,
        specs=[
            ("left", "te_displacement_rms", r"$d_{\mathrm{TE,rms},L}/L$", mesh.length),
            ("right", "te_displacement_rms", r"$d_{\mathrm{TE,rms},R}/L$", mesh.length),
            ("left", "te_velocity_rms", r"$v_{\mathrm{TE,rms},L}~(L~\mathrm{s}^{-1})$", 1.0),
            ("right", "te_velocity_rms", r"$v_{\mathrm{TE,rms},R}~(L~\mathrm{s}^{-1})$", 1.0),
        ],
        filename="gait_trailing_edge_phase_metrics",
    )
    for case_id in case_ids:
        _plot_surface_fields(config, mesh, case_id, output_dir, params)
        _plot_trailing_edge_profiles(config, te_field, case_id, output_dir, mesh)
        _frequency_supercycle(
            config,
            mesh,
            trailing_edge,
            case_id,
            output_dir,
            params,
        )


__all__ = [
    "GaitParameters",
    "SurfaceMesh",
    "amplitude_envelope",
    "compute_gait_phase_data",
    "extract_trailing_edge",
    "gait_displacement_velocity",
    "mesh_topology_summary",
    "plot_gait_kinematics",
    "read_fortran_ucd",
    "startup_ramp",
    "surface_kinematic_metrics",
    "trailing_edge_driver_signals",
    "trailing_edge_kinematic_metrics",
]

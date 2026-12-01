"""Component-normal vortex sections and signed circulation diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

from stingray_pp.h5_diagnostics.calculus import compute_mac_fields
from stingray_pp.h5_diagnostics.features import (
    BodyPose,
    body_vectors_to_world,
    body_box_world_bounds,
    body_coordinates,
    world_vectors_to_body,
)
from stingray_pp.h5_diagnostics.grid import Grid
from stingray_pp.h5_diagnostics.io import IndexBox, read_cell_field, read_mac_velocity


@dataclass(frozen=True)
class VortexSectionConfig:
    body_bounds: tuple[float, float, float, float, float, float] = (
        -0.65,
        0.85,
        -0.45,
        0.45,
        -0.70,
        0.70,
    )
    body_exclusion_cells: float = 4.0
    q_threshold: float = 900.0
    minimum_component_voxels: int = 128
    require_negative_lambda2: bool = True
    halo_cells: int = 2
    resolution: int = 181
    plane_scale: float = 1.25
    minimum_half_width: float = 0.06
    maximum_half_width: float = 0.35
    binary_vtk: bool = True


@dataclass(frozen=True)
class PlaneGeometry:
    center_body: np.ndarray
    center_world: np.ndarray
    normal_body: np.ndarray
    normal_world: np.ndarray
    horizontal_body: np.ndarray
    horizontal_world: np.ndarray
    vertical_body: np.ndarray
    vertical_world: np.ndarray
    normal_axis_body: str
    half_width: float
    half_height: float


def body_vector_to_world(vector: np.ndarray, pose: BodyPose) -> np.ndarray:
    """Rotate a body-frame vector with the solver's saved orientation."""
    return body_vectors_to_world(np.asarray(vector, dtype=float), pose)


def body_point_to_world(point: np.ndarray, pose: BodyPose) -> np.ndarray:
    return body_vector_to_world(point, pose) + pose.center


def canonical_plane_geometry(row: pd.Series, pose: BodyPose, config: VortexSectionConfig) -> PlaneGeometry:
    """Build a reproducibly oriented plane from one component-catalog row."""
    center = np.array(
        [row["centroid_x_body"], row["centroid_y_body"], row["centroid_z_body"]],
        dtype=float,
    )
    normal = np.array(
        [row["principal_x_body"], row["principal_y_body"], row["principal_z_body"]],
        dtype=float,
    )
    norm = np.linalg.norm(normal)
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("Component principal axis is not a finite nonzero vector.")
    normal /= norm
    dominant_axis = int(np.argmax(np.abs(normal)))
    if normal[dominant_axis] < 0.0:
        normal *= -1.0
    axis_name = ("x_b", "y_b", "z_b")[dominant_axis]

    preferred = np.array([0.0, 1.0, 0.0])
    vertical = preferred - np.dot(preferred, normal) * normal
    if np.linalg.norm(vertical) < 0.2:
        preferred = np.array([0.0, 0.0, 1.0])
        vertical = preferred - np.dot(preferred, normal) * normal
    vertical /= np.linalg.norm(vertical)
    horizontal = np.cross(vertical, normal)
    horizontal /= np.linalg.norm(horizontal)

    extent = np.array(
        [row["extent_x_body"], row["extent_y_body"], row["extent_z_body"]],
        dtype=float,
    )
    half_width = 0.5 * config.plane_scale * float(np.dot(np.abs(horizontal), extent))
    half_height = 0.5 * config.plane_scale * float(np.dot(np.abs(vertical), extent))
    half_width = float(
        np.clip(half_width, config.minimum_half_width, config.maximum_half_width)
    )
    half_height = float(
        np.clip(half_height, config.minimum_half_width, config.maximum_half_width)
    )

    return PlaneGeometry(
        center_body=center,
        center_world=body_point_to_world(center, pose),
        normal_body=normal,
        normal_world=body_vector_to_world(normal, pose),
        horizontal_body=horizontal,
        horizontal_world=body_vector_to_world(horizontal, pose),
        vertical_body=vertical,
        vertical_world=body_vector_to_world(vertical, pose),
        normal_axis_body=axis_name,
        half_width=half_width,
        half_height=half_height,
    )


def _coordinate_fields(
    grid: Grid, box: IndexBox
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = grid.x[box.i0 : box.i1]
    y = grid.y[box.j0 : box.j1]
    z = grid.z[box.k0 : box.k1]
    minimum_spacing = np.minimum(
        np.minimum(
            grid.dx[box.i0 : box.i1, None, None],
            grid.dy[None, box.j0 : box.j1, None],
        ),
        grid.dz[None, None, box.k0 : box.k1],
    )
    return x, y, z, minimum_spacing


def read_frame_fields(
    h5_path: str | Path,
    grid: Grid,
    pose: BodyPose,
    config: VortexSectionConfig,
) -> dict[str, Any]:
    """Read one body ROI and calculate the fields required by all its sections."""
    indices = grid.bounds_to_indices(
        body_box_world_bounds(config.body_bounds, pose), halo=0
    )
    target_box = IndexBox(*indices)
    read_box = target_box.expanded(config.halo_cells, grid)
    with h5py.File(h5_path, "r") as handle:
        u, v, w = read_mac_velocity(handle, read_box, grid)
        pressure = read_cell_field(handle, "P", read_box, grid)
        psi = read_cell_field(handle, "PSI", read_box, grid)
        block = (
            read_cell_field(handle, "BLOCK", read_box, grid)
            if "BLOCK" in handle
            else np.zeros(read_box.shape, dtype=float)
        )

    x, y, z, minimum_spacing = _coordinate_fields(grid, read_box)
    fields = compute_mac_fields(
        u,
        v,
        w,
        x,
        grid.x_faces[read_box.i0 : read_box.i1 + 1],
        y,
        grid.y_faces[read_box.j0 : read_box.j1],
        z,
        grid.z_faces[read_box.k0 : read_box.k1],
    )
    fields["pressure"] = pressure
    fields["psi"] = psi
    world_x, world_y, world_z = np.meshgrid(x, y, z, indexing="ij")
    x_body, y_body, z_body = body_coordinates(
        world_x, world_y, world_z, pose
    )
    x0, x1, y0, y1, z0, z1 = config.body_bounds
    roi = (
        (x_body >= x0)
        & (x_body <= x1)
        & (y_body >= y0)
        & (y_body <= y1)
        & (z_body >= z0)
        & (z_body <= z1)
    )
    fields["fluid_indicator"] = (
        (block == 0)
        & (psi > config.body_exclusion_cells * minimum_spacing)
        & roi
    ).astype(float)
    fields["coordinates"] = (x, y, z)
    return fields


def _interpolate(
    coordinates: tuple[np.ndarray, np.ndarray, np.ndarray],
    values: np.ndarray,
    points: np.ndarray,
    *,
    method: str = "linear",
) -> np.ndarray:
    interpolator = RegularGridInterpolator(
        coordinates,
        np.asarray(values, dtype=float),
        method=method,
        bounds_error=False,
        fill_value=np.nan,
    )
    return interpolator(points)


def _nearest_connected_core(mask: np.ndarray, horizontal: np.ndarray, vertical: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    distance_square = horizontal**2 + vertical**2
    best_label = min(
        range(1, count + 1),
        key=lambda label: float(np.nanmin(distance_square[labels == label])),
    )
    return labels == best_label


def sample_component_section(
    fields: dict[str, Any],
    geometry: PlaneGeometry,
    pose: BodyPose,
    config: VortexSectionConfig,
    *,
    center_velocity_world: np.ndarray | None = None,
    reference_pressure: float = 0.0,
) -> dict[str, np.ndarray]:
    """Interpolate flow fields onto a component-normal regular plane."""
    coordinate = (
        2.0 * (np.arange(config.resolution, dtype=float) + 0.5) / config.resolution
        - 1.0
    )
    horizontal_1d = coordinate * geometry.half_width
    vertical_1d = coordinate * geometry.half_height
    horizontal, vertical = np.meshgrid(horizontal_1d, vertical_1d, indexing="xy")
    world_points = (
        geometry.center_world
        + horizontal[..., None] * geometry.horizontal_world
        + vertical[..., None] * geometry.vertical_world
    )
    flat_points = world_points.reshape(-1, 3)
    coordinates = fields["coordinates"]

    sampled: dict[str, np.ndarray] = {
        "horizontal": horizontal,
        "vertical": vertical,
        "world_x": world_points[..., 0],
        "world_y": world_points[..., 1],
        "world_z": world_points[..., 2],
    }
    for name in ("q", "lambda2", "pressure", "psi", "omega_x", "omega_y", "omega_z", "u", "v", "w"):
        sampled[name] = _interpolate(coordinates, fields[name], flat_points).reshape(
            horizontal.shape
        )
    sampled["fluid_indicator"] = _interpolate(
        coordinates,
        fields["fluid_indicator"],
        flat_points,
        method="nearest",
    ).reshape(horizontal.shape)

    omega = np.stack(
        (sampled["omega_x"], sampled["omega_y"], sampled["omega_z"]), axis=-1
    )
    sampled["omega_normal"] = omega @ geometry.normal_world
    sampled["pressure_gauge"] = sampled["pressure"] - float(reference_pressure)

    velocity = np.stack((sampled["u"], sampled["v"], sampled["w"]), axis=-1)
    if center_velocity_world is not None:
        relative_position = world_points - pose.center
        rigid_velocity = np.asarray(center_velocity_world, dtype=float) + np.cross(
            pose.angular_velocity_world, relative_position
        )
        velocity = velocity - rigid_velocity
    normal_velocity = velocity @ geometry.normal_world
    in_plane_velocity = velocity - normal_velocity[..., None] * geometry.normal_world
    sampled["velocity_normal"] = normal_velocity
    sampled["velocity_horizontal"] = in_plane_velocity @ geometry.horizontal_world
    sampled["velocity_vertical"] = in_plane_velocity @ geometry.vertical_world
    sampled["velocity_in_plane_world"] = in_plane_velocity

    candidate = (
        (sampled["fluid_indicator"] > 0.5)
        & np.isfinite(sampled["q"])
        & (sampled["q"] >= config.q_threshold)
    )
    if config.require_negative_lambda2:
        candidate &= sampled["lambda2"] < 0.0
    sampled["core_candidate"] = candidate
    sampled["core_indicator"] = _nearest_connected_core(
        candidate, horizontal, vertical
    )

    center = np.array([pose.center_x, pose.center_y, pose.center_z])
    body_x, body_y, body_z = body_coordinates(
        sampled["world_x"], sampled["world_y"], sampled["world_z"], pose
    )
    sampled["x_body"] = body_x
    sampled["y_body"] = body_y
    sampled["z_body"] = body_z
    sampled["relative_distance_world"] = np.linalg.norm(world_points - center, axis=-1)
    return sampled


def section_metrics(
    sampled: dict[str, np.ndarray],
    geometry: PlaneGeometry,
) -> dict[str, float | int | str]:
    """Integrate signed plane-normal vorticity over the selected connected core."""
    core = sampled["core_indicator"]
    horizontal = sampled["horizontal"]
    vertical = sampled["vertical"]
    if horizontal.shape[1] < 2 or vertical.shape[0] < 2:
        raise ValueError("Section grid needs at least two samples per direction.")
    area_element = float(
        abs(horizontal[0, 1] - horizontal[0, 0])
        * abs(vertical[1, 0] - vertical[0, 0])
    )
    values = sampled["omega_normal"]
    finite_core = core & np.isfinite(values)
    if not np.any(finite_core):
        return {
            "section_status": "no_connected_core",
            "core_point_count": 0,
            "core_area": 0.0,
            "gamma_signed": float("nan"),
            "gamma_positive": float("nan"),
            "gamma_negative": float("nan"),
            "gamma_absolute": float("nan"),
        }

    core_values = values[finite_core]
    weights = np.abs(core_values)
    if float(np.sum(weights)) == 0.0:
        weights = np.ones_like(weights)
    result: dict[str, float | int | str] = {
        "section_status": "ok",
        "core_point_count": int(np.count_nonzero(finite_core)),
        "core_area": float(np.count_nonzero(finite_core) * area_element),
        "gamma_signed": float(np.sum(core_values) * area_element),
        "gamma_positive": float(np.sum(np.maximum(core_values, 0.0)) * area_element),
        "gamma_negative": float(np.sum(np.minimum(core_values, 0.0)) * area_element),
        "gamma_absolute": float(np.sum(np.abs(core_values)) * area_element),
        "omega_normal_min": float(np.min(core_values)),
        "omega_normal_max": float(np.max(core_values)),
        "omega_normal_abs_max": float(np.max(np.abs(core_values))),
        "core_centroid_horizontal": float(
            np.average(horizontal[finite_core], weights=weights)
        ),
        "core_centroid_vertical": float(
            np.average(vertical[finite_core], weights=weights)
        ),
        "core_q_max": float(np.nanmax(sampled["q"][finite_core])),
        "core_lambda2_min": float(np.nanmin(sampled["lambda2"][finite_core])),
        "core_pressure_gauge_mean": float(
            np.nanmean(sampled["pressure_gauge"][finite_core])
        ),
        "core_pressure_gauge_min": float(
            np.nanmin(sampled["pressure_gauge"][finite_core])
        ),
        "plane_half_width": geometry.half_width,
        "plane_half_height": geometry.half_height,
        "plane_normal_axis_body": geometry.normal_axis_body,
    }
    for label, vector in (
        ("normal_body", geometry.normal_body),
        ("normal_world", geometry.normal_world),
        ("horizontal_body", geometry.horizontal_body),
        ("horizontal_world", geometry.horizontal_world),
        ("vertical_body", geometry.vertical_body),
        ("vertical_world", geometry.vertical_world),
    ):
        for axis, value in zip(("x", "y", "z"), vector, strict=True):
            result[f"plane_{label}_{axis}"] = float(value)
    return result


def write_section_npz(path: str | Path, sampled: dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: value for key, value in sampled.items() if isinstance(value, np.ndarray)}
    np.savez_compressed(path, **arrays)
    return path


def write_section_vtk(
    path: str | Path,
    sampled: dict[str, np.ndarray],
    *,
    binary: bool = True,
) -> Path:
    """Write one sampled plane as legacy VTK StructuredGrid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = sampled["horizontal"].shape
    nv, nu = shape
    points = np.column_stack(
        (
            sampled["world_x"].ravel(),
            sampled["world_y"].ravel(),
            sampled["world_z"].ravel(),
        )
    )
    scalar_names = (
        "horizontal",
        "vertical",
        "x_body",
        "y_body",
        "z_body",
        "q",
        "lambda2",
        "omega_normal",
        "pressure",
        "pressure_gauge",
        "psi",
        "fluid_indicator",
        "core_candidate",
        "core_indicator",
        "velocity_normal",
        "velocity_horizontal",
        "velocity_vertical",
    )
    vector_names = ("velocity_in_plane_world",)

    if binary:
        with path.open("wb") as stream:
            def line(value: str) -> None:
                stream.write(value.encode("ascii") + b"\n")

            def values(array: np.ndarray, dtype: str = ">f4") -> None:
                stream.write(np.asarray(array, dtype=dtype).tobytes(order="C"))
                stream.write(b"\n")

            line("# vtk DataFile Version 3.0")
            line("Stingray component-normal vortex section")
            line("BINARY")
            line("DATASET STRUCTURED_GRID")
            line(f"DIMENSIONS {nu} {nv} 1")
            line(f"POINTS {nu * nv} float")
            values(points)
            line(f"POINT_DATA {nu * nv}")
            for name in scalar_names:
                line(f"SCALARS {name} float 1")
                line("LOOKUP_TABLE default")
                values(np.asarray(sampled[name], dtype=float).ravel())
            for name in vector_names:
                line(f"VECTORS {name} float")
                values(np.asarray(sampled[name], dtype=float).reshape(-1, 3))
        return path

    lines = [
        "# vtk DataFile Version 3.0",
        "Stingray component-normal vortex section",
        "ASCII",
        "DATASET STRUCTURED_GRID",
        f"DIMENSIONS {nu} {nv} 1",
        f"POINTS {nu * nv} double",
    ]
    lines.extend("{:.16e} {:.16e} {:.16e}".format(*point) for point in points)
    lines.append(f"POINT_DATA {nu * nv}")
    for name in scalar_names:
        lines.extend((f"SCALARS {name} double 1", "LOOKUP_TABLE default"))
        lines.extend(f"{value:.16e}" for value in np.asarray(sampled[name]).ravel())
    for name in vector_names:
        lines.append(f"VECTORS {name} double")
        lines.extend(
            "{:.16e} {:.16e} {:.16e}".format(*value)
            for value in np.asarray(sampled[name]).reshape(-1, 3)
        )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def extract_q_isosurface(
    fields: dict[str, Any],
    pose: BodyPose,
    config: VortexSectionConfig,
    *,
    reference_pressure: float = 0.0,
) -> dict[str, np.ndarray]:
    """Extract retained three-dimensional Q structures for ParaView."""
    from skimage.measure import marching_cubes

    q = np.asarray(fields["q"], dtype=float)
    fluid = np.asarray(fields["fluid_indicator"]) > 0.5
    candidate = fluid & np.isfinite(q) & (q >= config.q_threshold)
    if config.require_negative_lambda2:
        candidate &= np.asarray(fields["lambda2"]) < 0.0
    labels, count = ndimage.label(candidate, structure=np.ones((3, 3, 3), dtype=int))
    retained = np.zeros_like(candidate)
    for label in range(1, count + 1):
        component = labels == label
        if int(np.count_nonzero(component)) >= config.minimum_component_voxels:
            retained |= component
    if not np.any(retained):
        raise ValueError("No retained Q components are available for isosurface export.")

    below = np.nextafter(config.q_threshold, -np.inf)
    volume = np.where(retained & np.isfinite(q), q, below)
    vertices_index, faces, _, _ = marching_cubes(
        volume,
        level=config.q_threshold,
        allow_degenerate=False,
    )
    x, y, z = fields["coordinates"]
    vertices = np.column_stack(
        (
            np.interp(vertices_index[:, 0], np.arange(len(x)), x),
            np.interp(vertices_index[:, 1], np.arange(len(y)), y),
            np.interp(vertices_index[:, 2], np.arange(len(z)), z),
        )
    )

    def sample(name: str, order: int = 1) -> np.ndarray:
        values = np.asarray(fields[name], dtype=float)
        finite = np.isfinite(values)
        fill = float(np.nanmedian(values[finite])) if np.any(finite) else 0.0
        return ndimage.map_coordinates(
            np.where(finite, values, fill),
            vertices_index.T,
            order=order,
            mode="nearest",
        )

    omega_world = np.column_stack(
        (sample("omega_x"), sample("omega_y"), sample("omega_z"))
    )
    omega_body = world_vectors_to_body(omega_world, pose)
    x_body, y_body, z_body = body_coordinates(
        vertices[:, 0], vertices[:, 1], vertices[:, 2], pose
    )
    pressure = sample("pressure")
    return {
        "vertices": vertices,
        "faces": np.asarray(faces, dtype=np.int32),
        "omega_world": omega_world,
        "omega_x_body": omega_body[:, 0],
        "omega_y_body": omega_body[:, 1],
        "omega_z_body": omega_body[:, 2],
        "omega_magnitude": np.linalg.norm(omega_world, axis=1),
        "pressure": pressure,
        "pressure_gauge": pressure - float(reference_pressure),
        "x_body": x_body,
        "y_body": y_body,
        "z_body": z_body,
    }


def write_q_isosurface_vtk(
    path: str | Path,
    surface: dict[str, np.ndarray],
    *,
    binary: bool = True,
) -> Path:
    """Write retained Q structures as legacy VTK PolyData."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(surface["vertices"], dtype=float)
    faces = np.asarray(surface["faces"], dtype=np.int32)
    scalar_names = (
        "omega_x_body",
        "omega_y_body",
        "omega_z_body",
        "omega_magnitude",
        "pressure",
        "pressure_gauge",
        "x_body",
        "y_body",
        "z_body",
    )
    if binary:
        with path.open("wb") as stream:
            def line(value: str) -> None:
                stream.write(value.encode("ascii") + b"\n")

            def values(array: np.ndarray, dtype: str) -> None:
                stream.write(np.asarray(array, dtype=dtype).tobytes(order="C"))
                stream.write(b"\n")

            line("# vtk DataFile Version 3.0")
            line("Stingray retained Q isosurface")
            line("BINARY")
            line("DATASET POLYDATA")
            line(f"POINTS {len(vertices)} float")
            values(vertices, ">f4")
            line(f"POLYGONS {len(faces)} {4 * len(faces)}")
            polygons = np.empty((len(faces), 4), dtype=">i4")
            polygons[:, 0] = 3
            polygons[:, 1:] = faces
            values(polygons, ">i4")
            line(f"POINT_DATA {len(vertices)}")
            for name in scalar_names:
                line(f"SCALARS {name} float 1")
                line("LOOKUP_TABLE default")
                values(surface[name], ">f4")
            line("VECTORS omega_world float")
            values(surface["omega_world"], ">f4")
        return path

    lines = [
        "# vtk DataFile Version 3.0",
        "Stingray retained Q isosurface",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {len(vertices)} double",
    ]
    lines.extend("{:.16e} {:.16e} {:.16e}".format(*point) for point in vertices)
    lines.append(f"POLYGONS {len(faces)} {4 * len(faces)}")
    lines.extend(f"3 {face[0]} {face[1]} {face[2]}" for face in faces)
    lines.append(f"POINT_DATA {len(vertices)}")
    for name in scalar_names:
        lines.extend((f"SCALARS {name} double 1", "LOOKUP_TABLE default"))
        lines.extend(f"{value:.16e}" for value in surface[name])
    lines.append("VECTORS omega_world double")
    lines.extend(
        "{:.16e} {:.16e} {:.16e}".format(*value)
        for value in surface["omega_world"]
    )
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def write_section_outputs(
    output_dir: str | Path,
    metrics: list[dict[str, Any]],
    *,
    config: VortexSectionConfig,
    metadata: dict[str, Any],
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "vortex_section_metrics.csv"
    metadata_path = output_dir / "vortex_section_metadata.json"
    readme_path = output_dir / "README.md"
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)
    metadata_path.write_text(
        json.dumps({**metadata, "config": asdict(config)}, indent=2) + "\n",
        encoding="utf-8",
    )
    readme_path.write_text(
        """# Component-normal vortex sections

Each plane passes through a selected connected-Q component centroid and is
normal to its principal axis. The principal-axis sign is canonicalized along
its dominant body coordinate. The retained two-dimensional core is the
connected region nearest the selected centroid that satisfies the configured
Q threshold, negative lambda2 criterion, and body/fluid exclusion.

`gamma_signed` is the area integral of plane-normal vorticity over that core.
Positive, negative, and absolute integrals are retained separately. These
sectional values are circulation diagnostics; the earlier three-dimensional
integrated Q and enstrophy quantities are vortex-activity diagnostics.

`sections/*.vtk` contains co-registered plane fields for ParaView. Load these
beside the corresponding `phase/surfaces/*.vtk` pressure surface. Colour the
plane by `omega_normal`, contour `core_indicator=0.5`, and colour the body by
`pressure_gauge` or `My_pressure`. Use fixed colour ranges across cases.
`sections_npz/*.npz` contains the same arrays for reproducible Python figures.
""",
        encoding="utf-8",
    )
    return {"metrics": metrics_path, "metadata": metadata_path, "readme": readme_path}


def bilateral_section_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Pair turn/opposite sections and calculate circulation asymmetries."""
    successful = metrics.loc[metrics["section_status"] == "ok"].copy()
    if successful.empty:
        return pd.DataFrame()
    index = ["case_id", "frame_id", "phase_target", "side_q_rank"]
    values = [
        "gamma_signed",
        "gamma_positive",
        "gamma_negative",
        "gamma_absolute",
        "core_area",
        "core_pressure_gauge_mean",
        "core_pressure_gauge_min",
    ]
    wide = successful.pivot(index=index, columns="side_label", values=values)
    wide = wide.dropna(subset=[("gamma_absolute", "turn"), ("gamma_absolute", "opposite")])
    wide.columns = [f"{metric}_{side}" for metric, side in wide.columns]
    wide = wide.reset_index()

    denominator = wide["gamma_absolute_turn"] + wide["gamma_absolute_opposite"]
    wide["gamma_activity_asymmetry"] = (
        wide["gamma_absolute_turn"] - wide["gamma_absolute_opposite"]
    ) / denominator.where(denominator > 0.0)
    signed_denominator = (
        wide["gamma_signed_turn"].abs() + wide["gamma_signed_opposite"].abs()
    )
    wide["gamma_signed_pair_sum_normalized"] = (
        wide["gamma_signed_turn"] + wide["gamma_signed_opposite"]
    ) / signed_denominator.where(signed_denominator > 0.0)
    wide["gamma_signed_pair_sum"] = (
        wide["gamma_signed_turn"] + wide["gamma_signed_opposite"]
    )
    return wide


__all__ = [
    "PlaneGeometry",
    "VortexSectionConfig",
    "body_point_to_world",
    "body_vector_to_world",
    "bilateral_section_metrics",
    "canonical_plane_geometry",
    "read_frame_fields",
    "extract_q_isosurface",
    "sample_component_section",
    "section_metrics",
    "write_section_npz",
    "write_section_outputs",
    "write_section_vtk",
    "write_q_isosurface_vtk",
]

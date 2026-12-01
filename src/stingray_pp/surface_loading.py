"""Pressure loading and yaw-moment decomposition on the immersed surface."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from stingray_pp.coordinates import (
    transform_force_to_paper_coordinates,
    transform_moment_to_paper_coordinates,
)
from stingray_pp.h5_diagnostics.features import (
    BodyPose,
    body_box_world_bounds,
    body_coordinates,
)
from stingray_pp.h5_diagnostics.grid import Grid
from stingray_pp.h5_diagnostics.io import IndexBox, read_cell_field
from stingray_pp.io_txt import read_force_file, read_moment_file


PILOT_RESPONSE_EVENTS = frozenset(
    {
        "favorable_yaw_moment",
        "opposing_yaw_moment",
        "favorable_lateral_force",
        "opposing_lateral_force",
    }
)
PILOT_GAIT_EVENTS = frozenset(
    {"positive_te_velocity_asymmetry", "negative_te_velocity_asymmetry"}
)
CALIBRATION_CASE_EVENTS = frozenset(
    {
        ("startup_amp", "favorable_yaw_moment"),
        ("startup_amp", "opposing_yaw_moment"),
        ("startup_inline", "base_phase_00_over_4"),
    }
)


@dataclass(frozen=True)
class SurfaceLoadingConfig:
    """Numerical choices for one immersed-surface pressure integration."""

    # Full Fortran-transformed UCD bounds about the volume COM, with room for
    # the 1.2-amplitude vertical gait. These are intentionally larger than the
    # nose-region box used by the instability diagnostics.
    body_bounds: tuple[float, float, float, float, float, float] = (
        -0.56,
        0.58,
        -0.32,
        0.34,
        -0.57,
        0.57,
    )
    psi_level: float = 0.0
    fluid_psi_sign: int = 1
    halo_cells: int = 4
    roi_expansion_cells: int = 8
    max_roi_expansions: int = 3
    pressure_offset_cells: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
    primary_offset_cells: float = 0.75
    fore_aft_split: float = 0.0
    yaw_direction_sign: int = -1
    minimum_valid_pressure_fraction: float = 0.98
    require_closed_surface: bool = True

    def __post_init__(self) -> None:
        if self.fluid_psi_sign not in (-1, 1):
            raise ValueError("fluid_psi_sign must be -1 or +1.")
        if self.yaw_direction_sign not in (-1, 1):
            raise ValueError("yaw_direction_sign must be -1 or +1.")
        if self.halo_cells < 2:
            raise ValueError("halo_cells must be at least 2 for offset pressure sampling.")
        if self.roi_expansion_cells < 1 or self.max_roi_expansions < 0:
            raise ValueError(
                "roi_expansion_cells must be positive and max_roi_expansions nonnegative."
            )
        offsets = tuple(float(value) for value in self.pressure_offset_cells)
        if not offsets or min(offsets) <= 0.0:
            raise ValueError("pressure_offset_cells must contain positive values.")
        if not any(np.isclose(self.primary_offset_cells, value) for value in offsets):
            raise ValueError("primary_offset_cells must occur in pressure_offset_cells.")


@dataclass(frozen=True)
class SurfaceMesh:
    """Triangulated physical-space isosurface and geometric diagnostics."""

    vertices: np.ndarray
    faces: np.ndarray
    triangle_centroids: np.ndarray
    outward_normals: np.ndarray
    triangle_areas: np.ndarray
    boundary_edge_count: int
    nonmanifold_edge_count: int

    @property
    def closed(self) -> bool:
        return self.boundary_edge_count == 0 and self.nonmanifold_edge_count == 0


@dataclass(frozen=True)
class SurfaceFrameResult:
    """Tables and surface arrays generated for one unique H5 frame."""

    summary: dict[str, object]
    regions: list[dict[str, object]]
    mesh: SurfaceMesh
    surface_fields: dict[str, np.ndarray]


def select_surface_loading_events(
    manifest: pd.DataFrame,
    *,
    selection_set: str = "pilot",
    cases: Iterable[str] | None = None,
    event_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Select clean manifest rows for the pressure-loading run."""

    required = {"selection_id", "case_id", "match_type", "event_id", "h5_file"}
    missing = sorted(required.difference(manifest.columns))
    if missing:
        raise KeyError(f"Manifest is missing required columns: {missing}")
    selected = manifest.copy()
    if "flow_use_for_physics" in selected.columns:
        values = selected["flow_use_for_physics"]
        if values.dtype == bool:
            mask = values
        else:
            mask = values.astype(str).str.lower().isin({"true", "1", "yes"})
        selected = selected.loc[mask].copy()

    if selection_set == "calibration":
        mask = np.zeros(len(selected), dtype=bool)
        for case_id, event_id in CALIBRATION_CASE_EVENTS:
            mask |= selected["case_id"].eq(case_id) & selected["event_id"].eq(event_id)
        selected = selected.loc[mask].copy()
    elif selection_set in {"pilot", "events"}:
        mask = selected["match_type"].eq("response_matched") & selected[
            "event_id"
        ].isin(PILOT_RESPONSE_EVENTS)
        mask |= selected["match_type"].eq("gait_matched") & selected["event_id"].isin(
            PILOT_GAIT_EVENTS
        )
        if selection_set == "pilot":
            mask |= selected["match_type"].eq("phase_matched")
        selected = selected.loc[mask].copy()
    elif selection_set == "phase":
        selected = selected.loc[selected["match_type"].eq("phase_matched")].copy()
    elif selection_set != "all":
        raise ValueError(
            "selection_set must be one of: calibration, pilot, events, phase, all."
        )

    if cases is not None:
        requested = set(cases)
        selected = selected.loc[selected["case_id"].isin(requested)].copy()
        missing_cases = requested.difference(selected["case_id"].unique())
        if missing_cases:
            raise ValueError(f"No selected manifest rows for cases: {sorted(missing_cases)}")
    if event_ids is not None:
        selected = selected.loc[selected["event_id"].isin(set(event_ids))].copy()
    if selected.empty:
        raise ValueError("The surface-loading event selection is empty.")
    if selected["selection_id"].duplicated().any():
        raise ValueError("selection_id must be unique in the selected manifest.")
    missing_h5 = selected["h5_file"].isna() | selected["h5_file"].astype(str).str.strip().eq("")
    if missing_h5.any():
        raise ValueError("Every selected event must have a concrete H5 file path.")
    if "h5_match_status" in selected.columns:
        bad_status = ~selected["h5_match_status"].eq("matched_h5_time")
        if bad_status.any():
            statuses = sorted(selected.loc[bad_status, "h5_match_status"].astype(str).unique())
            raise ValueError(
                "Surface loading requires exact H5-time remapping; found statuses: "
                f"{statuses}"
            )
    if "h5_match_within_half_cadence" in selected.columns:
        within = selected["h5_match_within_half_cadence"]
        if within.dtype != bool:
            within = within.astype(str).str.lower().isin({"true", "1", "yes"})
        if not bool(within.all()):
            raise ValueError("At least one selected H5 match exceeds half a saved cadence.")
    return selected.sort_values(
        ["case_id", "time", "match_type", "event_id"], kind="stable"
    ).reset_index(drop=True)


def _physical_vertices(index_vertices: np.ndarray, axes: tuple[np.ndarray, ...]) -> np.ndarray:
    vertices = np.empty_like(index_vertices, dtype=float)
    for axis_index, values in enumerate(axes):
        vertices[:, axis_index] = np.interp(
            index_vertices[:, axis_index], np.arange(values.size, dtype=float), values
        )
    return vertices


def _mesh_edge_counts(faces: np.ndarray) -> tuple[int, int]:
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.count_nonzero(counts == 1)), int(np.count_nonzero(counts > 2))


def _interpolator(
    axes: tuple[np.ndarray, np.ndarray, np.ndarray], field: np.ndarray
) -> RegularGridInterpolator:
    return RegularGridInterpolator(
        axes,
        np.asarray(field, dtype=float),
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )


def extract_surface_mesh(
    psi: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    level: float = 0.0,
    fluid_psi_sign: int = 1,
) -> SurfaceMesh:
    """Extract ``psi=level`` and orient physical normals toward the fluid."""

    if fluid_psi_sign not in (-1, 1):
        raise ValueError("fluid_psi_sign must be -1 or +1.")
    if psi.shape != (x.size, y.size, z.size):
        raise ValueError("psi shape must match the supplied x, y, z center arrays.")
    finite = psi[np.isfinite(psi)]
    if finite.size == 0 or not (float(finite.min()) <= level <= float(finite.max())):
        raise ValueError("The requested PSI level does not cross the H5 read region.")
    try:
        from skimage.measure import marching_cubes
    except ImportError as error:
        raise ImportError(
            "Surface extraction requires scikit-image. Run hpc/h5_analysis/setup_env.sh."
        ) from error

    index_vertices, faces, _, _ = marching_cubes(
        np.asarray(psi, dtype=np.float32),
        level=float(level),
        allow_degenerate=False,
    )
    vertices = _physical_vertices(index_vertices, (x, y, z))
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid = np.isfinite(double_area) & (double_area > np.finfo(float).eps)
    faces = faces[valid]
    cross = cross[valid]
    double_area = double_area[valid]
    triangles = vertices[faces]
    centroids = np.mean(triangles, axis=1)
    normals = cross / double_area[:, None]

    edge_order = 2 if min(psi.shape) >= 3 else 1
    gradient = np.gradient(psi, x, y, z, edge_order=edge_order)
    gradient_at_surface = np.column_stack(
        [_interpolator((x, y, z), component)(centroids) for component in gradient]
    )
    orientation = np.einsum("ij,ij->i", normals, fluid_psi_sign * gradient_at_surface)
    flip = orientation < 0.0
    normals[flip] *= -1.0
    flipped_faces = faces[flip].copy()
    flipped_faces[:, [1, 2]] = flipped_faces[:, [2, 1]]
    faces[flip] = flipped_faces
    boundary_edges, nonmanifold_edges = _mesh_edge_counts(faces)
    return SurfaceMesh(
        vertices=vertices,
        faces=faces.astype(np.int64, copy=False),
        triangle_centroids=centroids,
        outward_normals=normals,
        triangle_areas=0.5 * double_area,
        boundary_edge_count=boundary_edges,
        nonmanifold_edge_count=nonmanifold_edges,
    )


def _nearest_cell_widths(
    points: np.ndarray,
    axes: tuple[np.ndarray, np.ndarray, np.ndarray],
    widths: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    local = []
    for axis_index, (centers, cell_widths) in enumerate(zip(axes, widths, strict=True)):
        indices = np.searchsorted(centers, points[:, axis_index], side="left")
        indices = np.clip(indices, 0, centers.size - 1)
        previous = np.maximum(indices - 1, 0)
        use_previous = np.abs(points[:, axis_index] - centers[previous]) < np.abs(
            points[:, axis_index] - centers[indices]
        )
        indices = np.where(use_previous, previous, indices)
        local.append(cell_widths[indices])
    return np.minimum(np.minimum(local[0], local[1]), local[2])


def _reference_pressure(
    pressure: np.ndarray,
    psi: np.ndarray,
    widths: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    fluid_psi_sign: int,
) -> tuple[float, int]:
    local_h = np.minimum(
        np.minimum(widths[0][:, None, None], widths[1][None, :, None]),
        widths[2][None, None, :],
    )
    shell = np.zeros(pressure.shape, dtype=bool)
    shell[:2, :, :] = True
    shell[-2:, :, :] = True
    shell[:, :2, :] = True
    shell[:, -2:, :] = True
    shell[:, :, :2] = True
    shell[:, :, -2:] = True
    fluid = fluid_psi_sign * psi > 2.0 * local_h
    valid = shell & fluid & np.isfinite(pressure)
    if not np.any(valid):
        valid = fluid & np.isfinite(pressure)
    if not np.any(valid):
        raise ValueError("No finite fluid pressure cells are available for gauge reference.")
    return float(np.median(pressure[valid])), int(np.count_nonzero(valid))


def _region_masks(
    x_body_sim: np.ndarray,
    z_body_sim: np.ndarray,
    fore_aft_split: float,
) -> dict[str, np.ndarray]:
    # gait.F90 defines the modified left fin by positive swimmer-frame z.
    # The nose is at negative swimmer-frame x.
    left = z_body_sim >= 0.0
    anterior = x_body_sim <= fore_aft_split
    return {
        "total": np.ones(x_body_sim.size, dtype=bool),
        "left_fin": left,
        "right_fin": ~left,
        "anterior": anterior,
        "posterior": ~anterior,
        "left_anterior": left & anterior,
        "left_posterior": left & ~anterior,
        "right_anterior": ~left & anterior,
        "right_posterior": ~left & ~anterior,
    }


def integrate_surface_regions(
    mesh: SurfaceMesh,
    pressure_samples: np.ndarray,
    *,
    reference_pressure: float,
    pose: BodyPose,
    x_body_paper: np.ndarray,
    z_body_paper: np.ndarray,
    x_body_sim: np.ndarray | None = None,
    y_body_sim: np.ndarray | None = None,
    z_body_sim: np.ndarray | None = None,
    fore_aft_split: float = 0.0,
    yaw_direction_sign: int = -1,
) -> tuple[list[dict[str, float | int | str]], dict[str, np.ndarray]]:
    """Integrate pressure force and yaw-moment terms in paper coordinates."""

    pressure_samples = np.asarray(pressure_samples, dtype=float)
    if pressure_samples.shape != mesh.triangle_areas.shape:
        raise ValueError("pressure_samples must contain one value per surface triangle.")
    pressure_gauge = pressure_samples - reference_pressure
    valid = np.isfinite(pressure_gauge)
    dforce_sim = (
        -pressure_gauge[:, None]
        * mesh.outward_normals
        * mesh.triangle_areas[:, None]
    )
    dforce_paper = dforce_sim.copy()
    dforce_paper[:, 0] *= -1.0
    dforce_paper[:, 2] *= -1.0

    center = np.array([pose.center_x, pose.center_y, pose.center_z], dtype=float)
    radius_paper = mesh.triangle_centroids - center
    radius_paper[:, 0] *= -1.0
    radius_paper[:, 2] *= -1.0
    dmy_from_fx = radius_paper[:, 2] * dforce_paper[:, 0]
    dmy_from_fz = -radius_paper[:, 0] * dforce_paper[:, 2]
    dmy = dmy_from_fx + dmy_from_fz

    x_body_solver = (
        np.asarray(x_body_sim, dtype=float)
        if x_body_sim is not None
        else -np.asarray(x_body_paper, dtype=float)
    )
    z_body_solver = (
        np.asarray(z_body_sim, dtype=float)
        if z_body_sim is not None
        else -np.asarray(z_body_paper, dtype=float)
    )
    rows: list[dict[str, float | int | str]] = []
    for region, region_mask in _region_masks(
        x_body_solver, z_body_solver, fore_aft_split
    ).items():
        use = region_mask & valid
        area = float(np.sum(mesh.triangle_areas[region_mask]))
        sampled_area = float(np.sum(mesh.triangle_areas[use]))
        force = np.sum(dforce_paper[use], axis=0)
        my_fx = float(np.sum(dmy_from_fx[use]))
        my_fz = float(np.sum(dmy_from_fz[use]))
        my = my_fx + my_fz
        p_area_mean = (
            float(
                np.sum(pressure_gauge[use] * mesh.triangle_areas[use])
                / sampled_area
            )
            if sampled_area > 0.0
            else float("nan")
        )
        rows.append(
            {
                "region": region,
                "triangle_count": int(np.count_nonzero(region_mask)),
                "valid_triangle_count": int(np.count_nonzero(use)),
                "surface_area": area,
                "sampled_surface_area": sampled_area,
                "valid_area_fraction": sampled_area / area if area > 0.0 else np.nan,
                "pressure_area_mean": p_area_mean,
                "pressure_min": float(np.min(pressure_gauge[use])) if np.any(use) else np.nan,
                "pressure_max": float(np.max(pressure_gauge[use])) if np.any(use) else np.nan,
                "Fx_pressure": float(force[0]),
                "Fy_pressure": float(force[1]),
                "Fz_pressure": float(force[2]),
                "My_pressure_from_Fx": my_fx,
                "My_pressure_from_Fz": my_fz,
                "My_pressure": my,
                "My_pressure_maneuver_signed": float(yaw_direction_sign * my),
                "z_lever_from_Fx": my_fx / force[0] if abs(force[0]) > 1.0e-15 else np.nan,
                "x_lever_from_Fz": -my_fz / force[2] if abs(force[2]) > 1.0e-15 else np.nan,
            }
        )
    y_body = (
        np.asarray(y_body_sim, dtype=float)
        if y_body_sim is not None
        else np.full_like(np.asarray(x_body_paper, dtype=float), np.nan)
    )
    left_indicator = (z_body_solver >= 0.0).astype(np.int8)
    anterior_indicator = (x_body_solver <= fore_aft_split).astype(np.int8)
    fields = {
        "pressure": pressure_samples,
        "pressure_gauge": pressure_gauge,
        "pressure_sample_valid": valid.astype(np.int8),
        "pressure_force_paper": dforce_paper,
        "My_pressure_from_Fx": dmy_from_fx,
        "My_pressure_from_Fz": dmy_from_fz,
        "My_pressure": dmy,
        "x_body_paper": np.asarray(x_body_paper, dtype=float),
        "y_body_paper": y_body,
        "z_body_paper": np.asarray(z_body_paper, dtype=float),
        "x_body_sim": x_body_solver,
        "y_body_sim": y_body,
        "z_body_sim": z_body_solver,
        "left_fin_indicator": left_indicator,
        "right_fin_indicator": 1 - left_indicator,
        "anterior_indicator": anterior_indicator,
        "posterior_indicator": 1 - anterior_indicator,
    }
    return rows, fields


def _interpolate_history(
    history: pd.DataFrame | None, time: float, columns: Iterable[str]
) -> dict[str, float]:
    if history is None or history.empty:
        return {column: np.nan for column in columns}
    source_time = pd.to_numeric(history["time"], errors="coerce").to_numpy(dtype=float)
    order = np.argsort(source_time)
    source_time = source_time[order]
    result: dict[str, float] = {}
    for column in columns:
        if column not in history.columns:
            result[column] = np.nan
            continue
        values = pd.to_numeric(history[column], errors="coerce").to_numpy(dtype=float)[order]
        finite = np.isfinite(source_time) & np.isfinite(values)
        if not np.any(finite):
            result[column] = np.nan
            continue
        valid_time = source_time[finite]
        if time < valid_time.min() or time > valid_time.max():
            result[column] = np.nan
            continue
        result[column] = float(np.interp(time, valid_time, values[finite]))
    return result


def load_validation_histories(
    force_path: str | Path | None,
    moment_path: str | Path | None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Load raw solver histories and convert them to paper coordinates."""

    force = None
    moment = None
    if force_path is not None and Path(force_path).is_file():
        force = transform_force_to_paper_coordinates(
            read_force_file(force_path, duplicate_policy="last")
        )
    if moment_path is not None and Path(moment_path).is_file():
        moment = transform_moment_to_paper_coordinates(
            read_moment_file(moment_path, duplicate_policy="last")
        )
    return force, moment


def analyze_surface_frame(
    h5_path: str | Path,
    grid: Grid,
    pose: BodyPose,
    config: SurfaceLoadingConfig,
    *,
    frame_time: float,
    force_history: pd.DataFrame | None = None,
    moment_history: pd.DataFrame | None = None,
) -> SurfaceFrameResult:
    """Compute pressure loading for one H5 frame using a memory-bounded ROI."""

    world_bounds = body_box_world_bounds(config.body_bounds, pose)
    target_box = IndexBox(*grid.bounds_to_indices(world_bounds))
    mesh: SurfaceMesh | None = None
    read_box: IndexBox | None = None
    psi: np.ndarray | None = None
    roi_expansion_count = 0
    with h5py.File(h5_path, "r") as handle:
        for roi_expansion_count in range(config.max_roi_expansions + 1):
            expansion = config.halo_cells + roi_expansion_count * config.roi_expansion_cells
            candidate_box = target_box.expanded(expansion, grid)
            candidate_psi = read_cell_field(handle, "PSI", candidate_box, grid)
            candidate_x = grid.x[candidate_box.i0 : candidate_box.i1]
            candidate_y = grid.y[candidate_box.j0 : candidate_box.j1]
            candidate_z = grid.z[candidate_box.k0 : candidate_box.k1]
            candidate_mesh = extract_surface_mesh(
                candidate_psi,
                candidate_x,
                candidate_y,
                candidate_z,
                level=config.psi_level,
                fluid_psi_sign=config.fluid_psi_sign,
            )
            read_box = candidate_box
            psi = candidate_psi
            mesh = candidate_mesh
            if mesh.closed:
                break
        if read_box is None or psi is None or mesh is None:
            raise RuntimeError("Surface ROI construction produced no candidate mesh.")
        pressure = read_cell_field(handle, "P", read_box, grid)

    x = grid.x[read_box.i0 : read_box.i1]
    y = grid.y[read_box.j0 : read_box.j1]
    z = grid.z[read_box.k0 : read_box.k1]
    if config.require_closed_surface and not mesh.closed:
        physical_read_bounds = (
            float(x[0]),
            float(x[-1]),
            float(y[0]),
            float(y[-1]),
            float(z[0]),
            float(z[-1]),
        )
        raise ValueError(
            "PSI isosurface remains open after automatic ROI expansion: "
            f"{mesh.boundary_edge_count} boundary edges, "
            f"{mesh.nonmanifold_edge_count} nonmanifold edges; "
            f"read bounds={physical_read_bounds}."
        )

    widths = (
        grid.dx[read_box.i0 : read_box.i1],
        grid.dy[read_box.j0 : read_box.j1],
        grid.dz[read_box.k0 : read_box.k1],
    )
    reference_pressure, reference_cell_count = _reference_pressure(
        pressure,
        psi,
        widths,
        fluid_psi_sign=config.fluid_psi_sign,
    )
    x_body_sim, y_body_sim, z_body_sim = body_coordinates(
        mesh.triangle_centroids[:, 0],
        mesh.triangle_centroids[:, 1],
        mesh.triangle_centroids[:, 2],
        pose,
    )
    x_body_paper = -x_body_sim
    z_body_paper = -z_body_sim
    local_h = _nearest_cell_widths(
        mesh.triangle_centroids, (x, y, z), widths
    )
    pressure_interpolator = _interpolator((x, y, z), pressure)

    rows_by_offset: dict[float, list[dict[str, float | int | str]]] = {}
    fields_by_offset: dict[float, dict[str, np.ndarray]] = {}
    for offset_cells in config.pressure_offset_cells:
        sample_points = mesh.triangle_centroids + (
            float(offset_cells) * local_h
        )[:, None] * mesh.outward_normals
        pressure_samples = pressure_interpolator(sample_points)
        rows, fields = integrate_surface_regions(
            mesh,
            pressure_samples,
            reference_pressure=reference_pressure,
            pose=pose,
            x_body_paper=x_body_paper,
            z_body_paper=z_body_paper,
            x_body_sim=x_body_sim,
            y_body_sim=y_body_sim,
            z_body_sim=z_body_sim,
            fore_aft_split=config.fore_aft_split,
            yaw_direction_sign=config.yaw_direction_sign,
        )
        for row in rows:
            row["pressure_offset_cells"] = float(offset_cells)
        rows_by_offset[float(offset_cells)] = rows
        fields_by_offset[float(offset_cells)] = fields

    primary = min(
        rows_by_offset,
        key=lambda value: abs(value - config.primary_offset_cells),
    )
    primary_rows = rows_by_offset[primary]
    primary_fields = fields_by_offset[primary]
    total = next(row for row in primary_rows if row["region"] == "total")
    left = next(row for row in primary_rows if row["region"] == "left_fin")
    right = next(row for row in primary_rows if row["region"] == "right_fin")
    anterior = next(row for row in primary_rows if row["region"] == "anterior")
    posterior = next(row for row in primary_rows if row["region"] == "posterior")
    if float(total["valid_area_fraction"]) < config.minimum_valid_pressure_fraction:
        raise ValueError(
            "Insufficient valid offset-pressure coverage: "
            f"{float(total['valid_area_fraction']):.3f} < "
            f"{config.minimum_valid_pressure_fraction:.3f}."
        )

    force_validation = _interpolate_history(
        force_history, frame_time, ("Fpx", "Fpz")
    )
    moment_validation = _interpolate_history(moment_history, frame_time, ("My",))
    fx_offsets = np.asarray(
        [next(row for row in rows if row["region"] == "total")["Fx_pressure"] for rows in rows_by_offset.values()],
        dtype=float,
    )
    fz_offsets = np.asarray(
        [next(row for row in rows if row["region"] == "total")["Fz_pressure"] for rows in rows_by_offset.values()],
        dtype=float,
    )
    my_offsets = np.asarray(
        [next(row for row in rows if row["region"] == "total")["My_pressure"] for rows in rows_by_offset.values()],
        dtype=float,
    )

    summary: dict[str, object] = {
        "h5_file": str(Path(h5_path)),
        "h5_frame_time": float(frame_time),
        "surface_triangle_count": int(mesh.faces.shape[0]),
        "surface_vertex_count": int(mesh.vertices.shape[0]),
        "surface_area": float(np.sum(mesh.triangle_areas)),
        "surface_closed": bool(mesh.closed),
        "surface_boundary_edge_count": mesh.boundary_edge_count,
        "surface_nonmanifold_edge_count": mesh.nonmanifold_edge_count,
        "roi_expansion_count": roi_expansion_count,
        "roi_i0": read_box.i0,
        "roi_i1": read_box.i1,
        "roi_j0": read_box.j0,
        "roi_j1": read_box.j1,
        "roi_k0": read_box.k0,
        "roi_k1": read_box.k1,
        "roi_x_min": float(x[0]),
        "roi_x_max": float(x[-1]),
        "roi_y_min": float(y[0]),
        "roi_y_max": float(y[-1]),
        "roi_z_min": float(z[0]),
        "roi_z_max": float(z[-1]),
        "reference_pressure": reference_pressure,
        "reference_pressure_cell_count": reference_cell_count,
        "primary_pressure_offset_cells": primary,
        "valid_pressure_area_fraction": total["valid_area_fraction"],
        "Fx_pressure_surface": total["Fx_pressure"],
        "Fz_pressure_surface": total["Fz_pressure"],
        "My_pressure_surface_from_Fx": total["My_pressure_from_Fx"],
        "My_pressure_surface_from_Fz": total["My_pressure_from_Fz"],
        "My_pressure_surface": total["My_pressure"],
        "My_pressure_surface_maneuver_signed": total["My_pressure_maneuver_signed"],
        "Fx_pressure_left": left["Fx_pressure"],
        "Fx_pressure_right": right["Fx_pressure"],
        "Fz_pressure_left": left["Fz_pressure"],
        "Fz_pressure_right": right["Fz_pressure"],
        "My_pressure_left": left["My_pressure"],
        "My_pressure_right": right["My_pressure"],
        "My_pressure_anterior": anterior["My_pressure"],
        "My_pressure_posterior": posterior["My_pressure"],
        "Fz_pressure_left_minus_right": float(left["Fz_pressure"])
        - float(right["Fz_pressure"]),
        "My_pressure_left_minus_right": float(left["My_pressure"])
        - float(right["My_pressure"]),
        "pressure_mean_left_minus_right": float(left["pressure_area_mean"])
        - float(right["pressure_area_mean"]),
        "Fpx_solver": force_validation["Fpx"],
        "Fpz_solver": force_validation["Fpz"],
        "My_solver_total": moment_validation["My"],
        "Fx_pressure_validation_error": float(total["Fx_pressure"]) - force_validation["Fpx"],
        "Fz_pressure_validation_error": float(total["Fz_pressure"]) - force_validation["Fpz"],
        "My_surface_minus_solver_total": float(total["My_pressure"])
        - moment_validation["My"],
        "Fx_offset_range": float(np.nanmax(fx_offsets) - np.nanmin(fx_offsets)),
        "Fz_offset_range": float(np.nanmax(fz_offsets) - np.nanmin(fz_offsets)),
        "My_offset_range": float(np.nanmax(my_offsets) - np.nanmin(my_offsets)),
        "pose_source": pose.pose_source,
        "rigid_restart_file": pose.source_path,
        "center_x": pose.center_x,
        "center_y": pose.center_y,
        "center_z": pose.center_z,
        "yaw_from_saved_rotation": pose.yaw,
        "omega_x": pose.omega_x,
        "omega_y": pose.yaw_rate,
        "omega_z": pose.omega_z,
        "rotation_determinant": pose.rotation_determinant,
        "rotation_orthogonality_error": pose.rotation_orthogonality_error,
    }
    for row_index in range(3):
        for column_index in range(3):
            summary[
                f"rotation_world_to_body_{row_index + 1}{column_index + 1}"
            ] = float(pose.world_to_body[row_index, column_index])
    all_rows = [row for rows in rows_by_offset.values() for row in rows]
    return SurfaceFrameResult(summary, all_rows, mesh, primary_fields)


def build_offset_calibration(
    frame_rows: list[dict[str, object]],
    region_rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], float | None]:
    """Compare every offset with solver pressure force and rank a common offset."""

    frames = pd.DataFrame(frame_rows)
    regions = pd.DataFrame(region_rows)
    if frames.empty or regions.empty:
        return [], [], None
    required_frame = {
        "surface_frame_key",
        "case_id",
        "h5_frame_id",
        "h5_frame_time",
        "analysis_status",
        "Fpx_solver",
        "Fpz_solver",
        "My_solver_total",
    }
    required_region = {
        "surface_frame_key",
        "region",
        "pressure_offset_cells",
        "Fx_pressure",
        "Fz_pressure",
        "My_pressure",
        "valid_area_fraction",
    }
    if not required_frame.issubset(frames.columns) or not required_region.issubset(
        regions.columns
    ):
        return [], [], None

    solver = frames.loc[
        frames["analysis_status"].eq("ok"),
        [
            "surface_frame_key",
            "case_id",
            "h5_frame_id",
            "h5_frame_time",
            "Fpx_solver",
            "Fpz_solver",
            "My_solver_total",
        ],
    ].copy()
    totals = regions.loc[
        regions["region"].eq("total"),
        [
            "surface_frame_key",
            "pressure_offset_cells",
            "Fx_pressure",
            "Fz_pressure",
            "My_pressure",
            "valid_area_fraction",
        ],
    ].copy()
    validation = totals.merge(
        solver,
        on="surface_frame_key",
        how="inner",
        validate="many_to_one",
    )
    if validation.empty:
        return [], [], None

    validation["Fx_error"] = validation["Fx_pressure"] - validation["Fpx_solver"]
    validation["Fz_error"] = validation["Fz_pressure"] - validation["Fpz_solver"]
    validation["My_error_vs_solver_total"] = (
        validation["My_pressure"] - validation["My_solver_total"]
    )
    validation["solver_pressure_force_magnitude"] = np.hypot(
        validation["Fpx_solver"], validation["Fpz_solver"]
    )
    validation["pressure_force_vector_error"] = np.hypot(
        validation["Fx_error"], validation["Fz_error"]
    )
    force_scale = validation["solver_pressure_force_magnitude"].to_numpy(dtype=float)
    validation["force_vector_relative_error"] = np.divide(
        validation["pressure_force_vector_error"],
        force_scale,
        out=np.full(len(validation), np.nan),
        where=np.isfinite(force_scale) & (force_scale > 1.0e-12),
    )
    for component, solver_column in (("Fx", "Fpx_solver"), ("Fz", "Fpz_solver")):
        denominator = np.abs(validation[solver_column].to_numpy(dtype=float))
        validation[f"{component}_relative_error"] = np.divide(
            validation[f"{component}_error"],
            denominator,
            out=np.full(len(validation), np.nan),
            where=np.isfinite(denominator) & (denominator > 1.0e-12),
        )
    moment_scale = np.abs(validation["My_solver_total"].to_numpy(dtype=float))
    validation["My_relative_error_vs_solver_total"] = np.divide(
        validation["My_error_vs_solver_total"],
        moment_scale,
        out=np.full(len(validation), np.nan),
        where=np.isfinite(moment_scale) & (moment_scale > 1.0e-12),
    )

    summary_rows: list[dict[str, object]] = []
    for offset, group in validation.groupby("pressure_offset_cells", sort=True):
        force_error = pd.to_numeric(
            group["force_vector_relative_error"], errors="coerce"
        ).to_numpy(dtype=float)
        fx_error = np.abs(
            pd.to_numeric(group["Fx_relative_error"], errors="coerce").to_numpy(
                dtype=float
            )
        )
        fz_error = np.abs(
            pd.to_numeric(group["Fz_relative_error"], errors="coerce").to_numpy(
                dtype=float
            )
        )
        my_error = np.abs(
            pd.to_numeric(
                group["My_error_vs_solver_total"], errors="coerce"
            ).to_numpy(dtype=float)
        )

        def finite_stat(values: np.ndarray, operation: str) -> float:
            values = values[np.isfinite(values)]
            if values.size == 0:
                return float("nan")
            if operation == "mean":
                return float(np.mean(values))
            if operation == "median":
                return float(np.median(values))
            if operation == "max":
                return float(np.max(values))
            raise ValueError(operation)

        summary_rows.append(
            {
                "pressure_offset_cells": float(offset),
                "frame_count": int(group["surface_frame_key"].nunique()),
                "force_vector_relative_error_mean": finite_stat(force_error, "mean"),
                "force_vector_relative_error_median": finite_stat(
                    force_error, "median"
                ),
                "force_vector_relative_error_max": finite_stat(force_error, "max"),
                "Fx_absolute_relative_error_median": finite_stat(fx_error, "median"),
                "Fz_absolute_relative_error_median": finite_stat(fz_error, "median"),
                "My_absolute_error_vs_solver_total_median": finite_stat(
                    my_error, "median"
                ),
                "minimum_valid_area_fraction": float(
                    pd.to_numeric(group["valid_area_fraction"], errors="coerce").min()
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)
    finite = summary[np.isfinite(summary["force_vector_relative_error_median"])].copy()
    recommended: float | None = None
    if not finite.empty:
        ranked = finite.sort_values(
            [
                "force_vector_relative_error_median",
                "force_vector_relative_error_max",
                "pressure_offset_cells",
            ],
            kind="stable",
        )
        recommended = float(ranked.iloc[0]["pressure_offset_cells"])
    summary["is_recommended"] = (
        np.isclose(summary["pressure_offset_cells"], recommended)
        if recommended is not None
        else False
    )
    validation = validation.sort_values(
        ["surface_frame_key", "pressure_offset_cells"], kind="stable"
    )
    return (
        validation.to_dict(orient="records"),
        summary.to_dict(orient="records"),
        recommended,
    )


def write_surface_vtk(
    path: str | Path,
    mesh: SurfaceMesh,
    fields: dict[str, np.ndarray],
    *,
    binary: bool = True,
) -> Path:
    """Write legacy VTK PolyData; binary float32 is the compact default."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cell_count = mesh.faces.shape[0]
    scalar_fields = (
        ("surface_area", mesh.triangle_areas),
        ("pressure", fields["pressure"]),
        ("pressure_gauge", fields["pressure_gauge"]),
        ("pressure_sample_valid", fields["pressure_sample_valid"]),
        ("My_pressure_from_Fx", fields["My_pressure_from_Fx"]),
        ("My_pressure_from_Fz", fields["My_pressure_from_Fz"]),
        ("My_pressure", fields["My_pressure"]),
        ("x_body_sim", fields["x_body_sim"]),
        ("y_body_sim", fields["y_body_sim"]),
        ("z_body_sim", fields["z_body_sim"]),
        ("x_body_paper", fields["x_body_paper"]),
        ("y_body_paper", fields["y_body_paper"]),
        ("z_body_paper", fields["z_body_paper"]),
        ("left_fin_indicator", fields["left_fin_indicator"]),
        ("right_fin_indicator", fields["right_fin_indicator"]),
        ("anterior_indicator", fields["anterior_indicator"]),
        ("posterior_indicator", fields["posterior_indicator"]),
    )
    vector_fields = (
        ("outward_normal_sim", mesh.outward_normals),
        ("pressure_force_paper", fields["pressure_force_paper"]),
    )

    if binary:
        with path.open("wb") as stream:
            def line(value: str) -> None:
                stream.write(value.encode("ascii") + b"\n")

            def binary_values(values: np.ndarray, dtype: str) -> None:
                stream.write(np.asarray(values, dtype=dtype).tobytes(order="C"))
                stream.write(b"\n")

            line("# vtk DataFile Version 3.0")
            line("Stingray immersed-surface pressure loading")
            line("BINARY")
            line("DATASET POLYDATA")
            line(f"POINTS {mesh.vertices.shape[0]} float")
            binary_values(mesh.vertices, ">f4")
            line(f"POLYGONS {cell_count} {4 * cell_count}")
            polygons = np.empty((cell_count, 4), dtype=">i4")
            polygons[:, 0] = 3
            polygons[:, 1:] = mesh.faces
            binary_values(polygons, ">i4")
            line(f"CELL_DATA {cell_count}")
            for name, values in scalar_fields:
                line(f"SCALARS {name} float 1")
                line("LOOKUP_TABLE default")
                binary_values(np.asarray(values).ravel(), ">f4")
            for name, values in vector_fields:
                line(f"VECTORS {name} float")
                binary_values(values, ">f4")
        return path

    lines = [
        "# vtk DataFile Version 3.0",
        "Stingray immersed-surface pressure loading",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {mesh.vertices.shape[0]} double",
    ]
    lines.extend("{:.16e} {:.16e} {:.16e}".format(*row) for row in mesh.vertices)
    lines.append(f"POLYGONS {cell_count} {4 * cell_count}")
    lines.extend(f"3 {face[0]} {face[1]} {face[2]}" for face in mesh.faces)
    lines.append(f"CELL_DATA {cell_count}")
    for name, values in scalar_fields:
        lines.extend((f"SCALARS {name} double 1", "LOOKUP_TABLE default"))
        lines.extend(f"{float(value):.16e}" for value in np.asarray(values).ravel())
    for name, values in vector_fields:
        lines.append(f"VECTORS {name} double")
        lines.extend("{:.16e} {:.16e} {:.16e}".format(*row) for row in values)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def write_surface_loading_outputs(
    output_dir: str | Path,
    selection_rows: list[dict[str, object]],
    frame_rows: list[dict[str, object]],
    region_rows: list[dict[str, object]],
    *,
    metadata: dict[str, object],
    offset_validation_rows: list[dict[str, object]] | None = None,
    offset_calibration_rows: list[dict[str, object]] | None = None,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "selections": output_dir / "surface_loading_selections.csv",
        "frames": output_dir / "surface_loading_frames.csv",
        "regions": output_dir / "surface_loading_regions.csv",
        "offset_validation": output_dir / "surface_loading_offset_validation.csv",
        "offset_calibration": output_dir / "surface_loading_offset_calibration.csv",
        "metadata": output_dir / "surface_loading_metadata.json",
        "readme": output_dir / "README.md",
    }
    pd.DataFrame(selection_rows).to_csv(paths["selections"], index=False)
    pd.DataFrame(frame_rows).to_csv(paths["frames"], index=False)
    pd.DataFrame(region_rows).to_csv(paths["regions"], index=False)
    pd.DataFrame(offset_validation_rows or []).to_csv(
        paths["offset_validation"], index=False
    )
    pd.DataFrame(offset_calibration_rows or []).to_csv(
        paths["offset_calibration"], index=False
    )
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    paths["readme"].write_text(
        """# Surface pressure loading

The immersed surface is the triangulated `PSI = 0` isosurface. Pressure is
sampled along the outward normal at the configured offsets and referenced by a
constant outer-ROI gauge pressure. For a closed surface, subtracting a constant
does not change the integrated force or moment.

The pressure force on each triangle is

`dF_p = -(p - p_ref) n dA`.

The yaw moment about the instantaneous center of mass is separated into

`dM_y^(Fx) = r_z dF_x`, `dM_y^(Fz) = -r_x dF_z`, and
`dM_y = dM_y^(Fx) + dM_y^(Fz)`.

All reported force and moment components use the paper convention
`x_paper=-x_sim`, `y_paper=y_sim`, `z_paper=-z_sim`. Regions use the full
saved rigid-body frame,
`x_body = ROT_MATX_S (x_lab - COM)`. Consistent with `gait.F90`, the left fin
has `z_body_sim >= 0`; the right fin has `z_body_sim < 0`; anterior points have
`x_body_sim <= fore_aft_split`. These are moving, rotating material-frame
partitions rather than lab-fixed coordinate cuts.

`surface_loading_frames.csv` contains one row per unique H5 frame and the
mesh/validation audit. `surface_loading_regions.csv` contains the regional
integrals for every pressure offset. `surface_loading_selections.csv` maps the
manifest events to the unique frame results. The offset-validation table
compares each frame and offset with `(Fpx,Fpz)` from `FORCE1.TXT`; the
offset-calibration table ranks one common offset by median pressure-force-vector
error. `surfaces/*.vtk` contains binary float32 cell-resolved fields for
ParaView by default, including `x_body_sim`, `y_body_sim`, `z_body_sim`, and
complementary left/right and anterior/posterior indicators. The `MOMENT1.TXT`
comparison is diagnostic: that history
contains the total hydrodynamic moment, whereas this tool integrates pressure
loading only.
""",
        encoding="utf-8",
    )
    return paths


__all__ = [
    "CALIBRATION_CASE_EVENTS",
    "PILOT_GAIT_EVENTS",
    "PILOT_RESPONSE_EVENTS",
    "SurfaceFrameResult",
    "SurfaceLoadingConfig",
    "SurfaceMesh",
    "analyze_surface_frame",
    "build_offset_calibration",
    "extract_surface_mesh",
    "integrate_surface_regions",
    "load_validation_histories",
    "select_surface_loading_events",
    "write_surface_loading_outputs",
    "write_surface_vtk",
]

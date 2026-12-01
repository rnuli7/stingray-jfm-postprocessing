"""End-to-end HDF5 instability analysis over selected simulation frames."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time as wall_time
from typing import Iterable

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

from .calculus import compute_mac_fields, pressure_gradient_magnitude
from .features import (
    BodyPose,
    body_vectors_to_world,
    body_box_mask,
    body_box_world_bounds,
    body_coordinates,
    extract_q_components,
    summarize_frame,
    world_vectors_to_body,
)
from .grid import Grid
from .io import FrameInfo, IndexBox, read_cell_field, read_mac_velocity, validate_frame_layout


KINEMATICS_COLUMNS = (
    "time",
    "Ax",
    "Ay",
    "Az",
    "AAx",
    "AAy",
    "AAz",
    "Ux",
    "Uy",
    "Uz",
    "OMGx",
    "OMGy",
    "OMGz",
    "Cx",
    "Cy",
    "Cz",
)


@dataclass(frozen=True)
class AnalysisConfig:
    period: float = 1.0 / 2.385
    frequency_ratio: float = 1.2
    body_bounds: tuple[float, float, float, float, float, float] = (
        -0.45,
        0.05,
        -0.15,
        0.15,
        -0.40,
        0.40,
    )
    nose_body_x: float = -0.30
    turn_side_sign: int = -1
    modified_fin_side_sign: int = 1
    body_exclusion_cells: float = 0.0
    q_percentile: float = 99.5
    q_threshold: float | None = None
    require_negative_lambda2: bool = True
    min_component_voxels: int = 8
    split_components_by_side: bool = False
    halo_cells: int = 2
    max_tracking_distance: float = 0.08
    save_slice_extracts: bool = True


class PoseSeries:
    """Interpolate center, yaw rate, and integrated yaw from KINEMATICS.TXT."""

    def __init__(self, values: np.ndarray, initial_yaw: float = 0.0):
        if values.ndim != 2 or values.shape[1] < len(KINEMATICS_COLUMNS):
            raise ValueError(
                f"KINEMATICS data needs at least {len(KINEMATICS_COLUMNS)} columns."
            )
        order = np.argsort(values[:, 0])
        values = values[order, : len(KINEMATICS_COLUMNS)]
        _, unique_index = np.unique(values[:, 0], return_index=True)
        self.values = values[np.sort(unique_index)]
        time = self.values[:, 0]
        yaw_rate = self.values[:, KINEMATICS_COLUMNS.index("OMGy")]
        yaw = np.empty_like(time)
        yaw[0] = initial_yaw
        if time.size > 1:
            increments = 0.5 * (yaw_rate[1:] + yaw_rate[:-1]) * np.diff(time)
            yaw[1:] = initial_yaw + np.cumsum(increments)
        self.yaw = yaw

    @classmethod
    def from_file(cls, path: str | Path, initial_yaw: float = 0.0) -> "PoseSeries":
        return cls(np.loadtxt(path, ndmin=2), initial_yaw=initial_yaw)

    def at(self, time: float) -> BodyPose:
        source_time = self.values[:, 0]

        def value(name: str) -> float:
            column = KINEMATICS_COLUMNS.index(name)
            return float(np.interp(time, source_time, self.values[:, column]))

        return BodyPose(
            center_x=value("Cx"),
            center_y=value("Cy"),
            center_z=value("Cz"),
            yaw=float(np.interp(time, source_time, self.yaw)),
            yaw_rate=value("OMGy"),
            omega_x=value("OMGx"),
            omega_z=value("OMGz"),
            pose_source="kinematics_yaw_integration",
            source_path="KINEMATICS.TXT",
        )


def _safe_percentile(values: np.ndarray, mask: np.ndarray, percentile: float) -> float:
    selected = values[mask & np.isfinite(values)]
    if selected.size == 0:
        raise ValueError("No finite fluid cells remain in the requested body-frame ROI.")
    return float(np.percentile(selected, percentile))


def _coordinate_fields(
    grid: Grid, box: IndexBox
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = grid.x[box.i0 : box.i1]
    y = grid.y[box.j0 : box.j1]
    z = grid.z[box.k0 : box.k1]
    world_x, world_y, world_z = np.meshgrid(x, y, z, indexing="ij")
    cell_volume = (
        grid.dx[box.i0 : box.i1, None, None]
        * grid.dy[None, box.j0 : box.j1, None]
        * grid.dz[None, None, box.k0 : box.k1]
    )
    minimum_spacing = np.minimum(
        np.minimum(
            grid.dx[box.i0 : box.i1, None, None],
            grid.dy[None, box.j0 : box.j1, None],
        ),
        grid.dz[None, None, box.k0 : box.k1],
    )
    return world_x, world_y, world_z, cell_volume, minimum_spacing


def analyze_frame(
    frame: FrameInfo,
    grid: Grid,
    pose: BodyPose,
    config: AnalysisConfig,
    *,
    q_threshold: float | None,
) -> tuple[dict[str, float | int], list[dict[str, float | int | str]], dict[str, np.ndarray]]:
    if frame.time is None:
        raise ValueError(f"No physical time is available for frame {frame.path}.")
    world_bounds = body_box_world_bounds(config.body_bounds, pose)
    indices = grid.bounds_to_indices(world_bounds, halo=0)
    target_box = IndexBox(*indices)
    read_box = target_box.expanded(config.halo_cells, grid)
    with h5py.File(frame.path, "r") as handle:
        u, v, w = read_mac_velocity(handle, read_box, grid)
        pressure = read_cell_field(handle, "P", read_box, grid)
        psi = read_cell_field(handle, "PSI", read_box, grid)
        block = (
            read_cell_field(handle, "BLOCK", read_box, grid)
            if "BLOCK" in handle
            else np.zeros(read_box.shape, dtype=float)
        )

        def scalar(name: str) -> float:
            if name not in handle:
                return float("nan")
            values = np.asarray(handle[name][...], dtype=float).ravel()
            return float(values[0]) if values.size else float("nan")

        saved_dt = scalar("DT")
        saved_dt_last = scalar("DTLAST")

    x = grid.x[read_box.i0 : read_box.i1]
    y = grid.y[read_box.j0 : read_box.j1]
    z = grid.z[read_box.k0 : read_box.k1]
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
    fields["pressure_gradient"] = pressure_gradient_magnitude(pressure, x, y, z)
    omega_world = np.stack(
        (fields["omega_x"], fields["omega_y"], fields["omega_z"]), axis=-1
    )
    omega_body = world_vectors_to_body(omega_world, pose)
    fields["omega_x_body"] = omega_body[..., 0]
    fields["omega_y_body"] = omega_body[..., 1]
    fields["omega_z_body"] = omega_body[..., 2]
    world_x, world_y, world_z, cell_volume, minimum_spacing = _coordinate_fields(
        grid, read_box
    )
    x_body, y_body, z_body = body_coordinates(world_x, world_y, world_z, pose)
    roi_mask = body_box_mask(x_body, y_body, z_body, config.body_bounds)
    block_fluid = block == 0
    psi_fluid = psi > config.body_exclusion_cells * minimum_spacing
    fluid_mask = block_fluid & psi_fluid
    valid = fluid_mask & roi_mask & np.isfinite(np.asarray(fields["q"]))
    if q_threshold is None:
        q_threshold = _safe_percentile(
            np.asarray(fields["q"]), valid, config.q_percentile
        )

    summary = summarize_frame(
        fields,
        fluid_mask=fluid_mask,
        roi_mask=roi_mask,
        x_body=x_body,
        z_body=z_body,
        turn_side_sign=config.turn_side_sign,
        modified_fin_side_sign=config.modified_fin_side_sign,
        q_threshold=q_threshold,
        nose_body_x=config.nose_body_x,
    )
    nose_radius_world = body_vectors_to_world(
        np.array([config.nose_body_x, 0.0, 0.0]), pose
    )
    nose_rotation_velocity_body = world_vectors_to_body(
        np.cross(pose.angular_velocity_world, nose_radius_world), pose
    )
    summary.update(
        {
            "frame_id": frame.frame_id,
            "time": frame.time,
            "t_over_T": frame.time / config.period,
            "base_phase": (frame.time / config.period) % 1.0,
            "modified_fin_phase": (
                config.frequency_ratio * frame.time / config.period
            )
            % 1.0,
            "fin_phase_difference": (
                (config.frequency_ratio - 1.0) * frame.time / config.period
            )
            % 1.0,
            "center_x": pose.center_x,
            "center_y": pose.center_y,
            "center_z": pose.center_z,
            "yaw": pose.yaw,
            "yaw_rate": pose.yaw_rate,
            "omega_x": pose.omega_x,
            "omega_z": pose.omega_z,
            "nose_yaw_velocity_z": float(nose_rotation_velocity_body[2]),
            "pose_source": pose.pose_source,
            "rigid_restart_file": pose.source_path,
            "rotation_determinant": pose.rotation_determinant,
            "rotation_orthogonality_error": pose.rotation_orthogonality_error,
            "saved_dt": saved_dt,
            "saved_dt_last": saved_dt_last,
            "saved_dt_over_dt_last": (
                saved_dt / saved_dt_last
                if np.isfinite(saved_dt_last) and saved_dt_last != 0.0
                else float("nan")
            ),
            "block_solid_cell_count": int(np.count_nonzero(roi_mask & ~block_fluid)),
            "psi_solid_cell_count": int(np.count_nonzero(roi_mask & (psi < 0.0))),
            "block_solid_psi_fluid_count": int(
                np.count_nonzero(roi_mask & ~block_fluid & (psi >= 0.0))
            ),
            "block_fluid_psi_solid_count": int(
                np.count_nonzero(roi_mask & block_fluid & (psi < 0.0))
            ),
        }
    )
    for row_index in range(3):
        for column_index in range(3):
            summary[
                f"rotation_world_to_body_{row_index + 1}{column_index + 1}"
            ] = float(pose.world_to_body[row_index, column_index])
    components = extract_q_components(
        fields,
        x=world_x,
        y=world_y,
        z=world_z,
        x_body=x_body,
        y_body=y_body,
        z_body=z_body,
        cell_volume=cell_volume,
        fluid_mask=fluid_mask,
        roi_mask=roi_mask,
        psi=psi,
        q_threshold=q_threshold,
        require_negative_lambda2=config.require_negative_lambda2,
        min_voxels=config.min_component_voxels,
        frame_id=frame.frame_id,
        time=frame.time,
        turn_side_sign=config.turn_side_sign,
        modified_fin_side_sign=config.modified_fin_side_sign,
        nose_body_x=config.nose_body_x,
        split_by_side=config.split_components_by_side,
    )
    summary["q_component_count"] = len(components)
    summary["turn_side_component_count"] = sum(
        row["side_label"] == "turn" for row in components
    )

    def masked_max_y(values: np.ndarray) -> np.ndarray:
        valid_values = roi_mask & np.isfinite(values)
        maximum = np.max(np.where(valid_values, values, -np.inf), axis=1)
        maximum[~np.isfinite(maximum)] = np.nan
        return maximum

    body_mid_indices = np.argmin(np.abs(y_body), axis=1)[:, None, :]

    def body_midplane(values: np.ndarray) -> np.ndarray:
        return np.take_along_axis(values, body_mid_indices, axis=1)[:, 0, :]

    extracts = {
        "x_body_mid": body_midplane(x_body),
        "z_body_mid": body_midplane(z_body),
        "q_mid": body_midplane(np.asarray(fields["q"])),
        "q_max_y": masked_max_y(np.asarray(fields["q"])),
        "omega_max_y": masked_max_y(np.asarray(fields["omega_magnitude"])),
        "divergence_abs_max_y": masked_max_y(np.abs(np.asarray(fields["divergence"]))),
        "pressure_gradient_max_y": masked_max_y(np.asarray(fields["pressure_gradient"])),
        "psi_mid": body_midplane(psi),
        "q_threshold": np.asarray(q_threshold),
        "time": np.asarray(frame.time),
        "frame_id": np.asarray(frame.frame_id),
    }
    return summary, components, extracts


def assign_component_tracks(
    rows: list[dict[str, float | int | str]], *, max_distance: float
) -> None:
    """Assign nearest-neighbor track IDs between consecutive saved frames."""
    if not rows:
        return
    by_frame: dict[int, list[dict[str, float | int | str]]] = {}
    for row in rows:
        by_frame.setdefault(int(row["frame_id"]), []).append(row)
    next_track = 1
    previous: list[dict[str, float | int | str]] = []
    previous_frame: int | None = None
    for frame_id in sorted(by_frame):
        current = by_frame[frame_id]
        if previous_frame is None or not previous:
            for row in current:
                row["track_id"] = next_track
                next_track += 1
        else:
            previous_points = np.asarray(
                [
                    [row["centroid_x_body"], row["centroid_y_body"], row["centroid_z_body"]]
                    for row in previous
                ],
                dtype=float,
            )
            current_points = np.asarray(
                [
                    [row["centroid_x_body"], row["centroid_y_body"], row["centroid_z_body"]]
                    for row in current
                ],
                dtype=float,
            )
            distance = np.linalg.norm(
                previous_points[:, None, :] - current_points[None, :, :], axis=2
            )
            old_index, new_index = linear_sum_assignment(distance)
            assigned: set[int] = set()
            for old, new in zip(old_index, new_index, strict=True):
                if distance[old, new] <= max_distance:
                    current[new]["track_id"] = int(previous[old]["track_id"])
                    assigned.add(int(new))
            for index, row in enumerate(current):
                if index not in assigned:
                    row["track_id"] = next_track
                    next_track += 1
        previous = current
        previous_frame = frame_id


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _diagnostic_summary(
    frame_rows: list[dict[str, object]], component_rows: list[dict[str, object]]
) -> dict[str, object]:
    def peak(metric: str) -> dict[str, object] | None:
        finite = [
            row
            for row in frame_rows
            if np.isfinite(float(row.get(metric, float("nan"))))
        ]
        if not finite:
            return None
        row = max(finite, key=lambda item: float(item[metric]))
        return {
            "metric": metric,
            "value": float(row[metric]),
            "frame_id": int(row["frame_id"]),
            "time": float(row["time"]),
            "t_over_T": float(row["t_over_T"]),
            "base_phase": float(row["base_phase"]),
            "fin_phase_difference": float(row["fin_phase_difference"]),
        }

    ahead = [row for row in component_rows if int(row.get("ahead_of_nose", 0)) == 1]
    first_ahead = min(ahead, key=lambda row: float(row["time"])) if ahead else None
    return {
        "peaks": {
            "turn_q": peak("turn_q_max"),
            "opposite_q": peak("opposite_q_max"),
            "turn_vorticity": peak("turn_omega_max"),
            "turn_pressure_gradient": peak("turn_pressure_gradient_max"),
            "normalized_divergence": peak("all_relative_divergence_rms"),
        },
        "first_ahead_of_nose_component": (
            {
                "frame_id": int(first_ahead["frame_id"]),
                "time": float(first_ahead["time"]),
                "t_over_T": float(first_ahead["t_over_T"]),
                "base_phase": float(first_ahead["base_phase"]),
                "fin_phase_difference": float(first_ahead["fin_phase_difference"]),
                "side_label": str(first_ahead["side_label"]),
                "track_id": int(first_ahead["track_id"]),
            }
            if first_ahead is not None
            else None
        ),
        "note": (
            "These are event locations, not automatic physical/numerical classifications. "
            "Use the divergence, lambda2, pressure-gradient, PSI-distance, and persistence "
            "checks together."
        ),
    }


def run_analysis(
    frames: Iterable[FrameInfo],
    grid: Grid,
    output_dir: str | Path,
    config: AnalysisConfig,
    *,
    pose_series: PoseSeries | None = None,
    rigid_catalog: Any | None = None,
    fixed_pose: BodyPose | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Analyze frames, write restartable tables/extracts, and return all rows."""
    frames = list(frames)
    if not frames:
        raise ValueError("No HDF5 frames were selected for analysis.")
    if rigid_catalog is None and pose_series is None and fixed_pose is None:
        raise ValueError("Provide rigid restarts, KINEMATICS.TXT, or a fixed body pose.")
    output_dir = Path(output_dir)
    extracts_dir = output_dir / "extracts"
    output_dir.mkdir(parents=True, exist_ok=True)
    if config.save_slice_extracts:
        extracts_dir.mkdir(parents=True, exist_ok=True)

    validate_frame_layout(frames[0].path, grid)
    frame_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    fixed_q_threshold = config.q_threshold
    analysis_start = wall_time.perf_counter()
    for frame_number, frame in enumerate(frames, start=1):
        if frame.time is None:
            raise ValueError(f"Frame {frame.path.name} has no time or filename time mapping.")
        frame_start = wall_time.perf_counter()
        print(
            f"[{frame_number}/{len(frames)}] analyzing {frame.path.name} "
            f"at t={frame.time:.8g}",
            flush=True,
        )
        if rigid_catalog is not None:
            pose = rigid_catalog.pose_for_info(frame)
        elif pose_series is not None:
            pose = pose_series.at(frame.time)
        else:
            pose = fixed_pose
        assert pose is not None
        summary, components, extracts = analyze_frame(
            frame,
            grid,
            pose,
            config,
            q_threshold=fixed_q_threshold,
        )
        if fixed_q_threshold is None:
            fixed_q_threshold = float(summary["q_threshold"])
        frame_rows.append(summary)
        for component in components:
            component["t_over_T"] = summary["t_over_T"]
            component["base_phase"] = summary["base_phase"]
            component["modified_fin_phase"] = summary["modified_fin_phase"]
            component["fin_phase_difference"] = summary["fin_phase_difference"]
        component_rows.extend(components)
        if config.save_slice_extracts:
            np.savez_compressed(extracts_dir / f"frame_{frame.frame_id:08d}.npz", **extracts)
        _write_csv(output_dir / "frame_metrics.partial.csv", frame_rows)
        _write_csv(output_dir / "q_components.partial.csv", component_rows)
        print(
            f"[{frame_number}/{len(frames)}] completed frame {frame.frame_id}: "
            f"{len(components)} components in "
            f"{wall_time.perf_counter() - frame_start:.1f} s",
            flush=True,
        )

    assign_component_tracks(component_rows, max_distance=config.max_tracking_distance)
    _write_csv(output_dir / "frame_metrics.csv", frame_rows)
    _write_csv(output_dir / "q_components.csv", component_rows)
    metadata = {
        "config": asdict(config),
        "fixed_q_threshold": fixed_q_threshold,
        "frame_count": len(frame_rows),
        "component_count": len(component_rows),
        "grid": {
            "shape": list(grid.shape),
            "source": grid.source,
            "source_layout": grid.source_layout,
        },
        "method": {
            "velocity_derivatives": "direct lower-face-indexed MAC operators",
            "solid_convention": "PSI < 0",
            "q_threshold": (
                "explicit" if config.q_threshold is not None else "first-frame percentile, then fixed"
            ),
            "component_connectivity": 26,
            "pose_source": (
                "rigid_restart"
                if rigid_catalog is not None
                else "kinematics_yaw_integration"
                if pose_series is not None
                else "fixed"
            ),
            "body_coordinate_transform": "x_body = ROT_MATX_S @ (x_lab - COM)",
        },
    }
    (output_dir / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (output_dir / "diagnostic_summary.json").write_text(
        json.dumps(_diagnostic_summary(frame_rows, component_rows), indent=2),
        encoding="utf-8",
    )
    print(
        f"Completed {len(frame_rows)} frames in "
        f"{(wall_time.perf_counter() - analysis_start) / 60.0:.1f} min; "
        f"results: {output_dir}",
        flush=True,
    )
    return frame_rows, component_rows

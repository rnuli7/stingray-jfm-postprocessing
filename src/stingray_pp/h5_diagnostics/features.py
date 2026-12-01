"""Frame summaries and connected-component tracking for suspect Q structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class BodyPose:
    center_x: float
    center_y: float
    center_z: float
    yaw: float = 0.0
    yaw_rate: float = 0.0
    omega_x: float = 0.0
    omega_z: float = 0.0
    rotation_matrix: np.ndarray | None = None
    pose_source: str = "fixed_or_kinematics"
    source_path: str = ""

    def __post_init__(self) -> None:
        if self.rotation_matrix is None:
            cosine = np.cos(self.yaw)
            sine = np.sin(self.yaw)
            matrix = np.array(
                [
                    [cosine, 0.0, -sine],
                    [0.0, 1.0, 0.0],
                    [sine, 0.0, cosine],
                ],
                dtype=float,
            )
        else:
            matrix = np.asarray(self.rotation_matrix, dtype=float)
            if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
                raise ValueError("rotation_matrix must be a finite 3-by-3 array.")
            orthogonality_error = float(
                np.linalg.norm(matrix @ matrix.T - np.eye(3), ord="fro")
            )
            determinant = float(np.linalg.det(matrix))
            if orthogonality_error > 5.0e-3 or not np.isclose(
                determinant, 1.0, atol=5.0e-3
            ):
                raise ValueError(
                    "rotation_matrix is not a proper world-to-body rotation: "
                    f"orthogonality error={orthogonality_error:.3e}, "
                    f"determinant={determinant:.8g}."
                )
        object.__setattr__(self, "rotation_matrix", matrix.copy())

    @property
    def center(self) -> np.ndarray:
        return np.array([self.center_x, self.center_y, self.center_z], dtype=float)

    @property
    def world_to_body(self) -> np.ndarray:
        assert self.rotation_matrix is not None
        return self.rotation_matrix

    @property
    def body_to_world(self) -> np.ndarray:
        # This transpose is the solver's body-to-lab convention.
        return self.world_to_body.T

    @property
    def angular_velocity_world(self) -> np.ndarray:
        return np.array([self.omega_x, self.yaw_rate, self.omega_z], dtype=float)

    @property
    def rotation_determinant(self) -> float:
        return float(np.linalg.det(self.world_to_body))

    @property
    def rotation_orthogonality_error(self) -> float:
        return float(
            np.linalg.norm(
                self.world_to_body @ self.world_to_body.T - np.eye(3), ord="fro"
            )
        )


def world_vectors_to_body(vectors: np.ndarray, pose: BodyPose) -> np.ndarray:
    """Rotate world-frame vectors into the saved swimmer frame."""
    return np.einsum("ij,...j->...i", pose.world_to_body, np.asarray(vectors))


def body_vectors_to_world(vectors: np.ndarray, pose: BodyPose) -> np.ndarray:
    """Rotate swimmer-frame vectors using the solver's body-to-lab map."""
    return np.einsum("ij,...j->...i", pose.body_to_world, np.asarray(vectors))


def body_coordinates(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    pose: BodyPose,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform world coordinates with the saved full rigid-body rotation."""
    dx = x - pose.center_x
    dy = y - pose.center_y
    dz = z - pose.center_z
    matrix = pose.world_to_body
    x_body = matrix[0, 0] * dx + matrix[0, 1] * dy + matrix[0, 2] * dz
    y_body = matrix[1, 0] * dx + matrix[1, 1] * dy + matrix[1, 2] * dz
    z_body = matrix[2, 0] * dx + matrix[2, 1] * dy + matrix[2, 2] * dz
    return x_body, y_body, z_body


def body_box_world_bounds(
    body_bounds: tuple[float, float, float, float, float, float], pose: BodyPose
) -> tuple[float, float, float, float, float, float]:
    """Axis-aligned world bounds containing the fully rotated body-frame box."""
    x0, x1, y0, y1, z0, z1 = body_bounds
    corners = np.array(
        [
            [x_value, y_value, z_value]
            for x_value in (x0, x1)
            for y_value in (y0, y1)
            for z_value in (z0, z1)
        ],
        dtype=float,
    )
    world = body_vectors_to_world(corners, pose) + pose.center
    return (
        float(world[:, 0].min()),
        float(world[:, 0].max()),
        float(world[:, 1].min()),
        float(world[:, 1].max()),
        float(world[:, 2].min()),
        float(world[:, 2].max()),
    )


def body_box_mask(
    x_body: np.ndarray,
    y_body: np.ndarray,
    z_body: np.ndarray,
    bounds: tuple[float, float, float, float, float, float],
) -> np.ndarray:
    x0, x1, y0, y1, z0, z1 = bounds
    return (
        (x_body >= x0)
        & (x_body <= x1)
        & (y_body >= y0)
        & (y_body <= y1)
        & (z_body >= z0)
        & (z_body <= z1)
    )


def _finite_values(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return values[mask & np.isfinite(values)]


def _stat(values: np.ndarray, mask: np.ndarray, operation: str, percentile: float = 99.0) -> float:
    selected = _finite_values(values, mask)
    if selected.size == 0:
        return float("nan")
    if operation == "max":
        return float(np.max(selected))
    if operation == "abs_max":
        return float(np.max(np.abs(selected)))
    if operation == "rms":
        return float(np.sqrt(np.mean(selected**2)))
    if operation == "percentile":
        return float(np.percentile(selected, percentile))
    if operation == "abs_percentile":
        return float(np.percentile(np.abs(selected), percentile))
    raise ValueError(f"Unknown operation {operation!r}.")


def summarize_frame(
    fields: dict[str, Any],
    *,
    fluid_mask: np.ndarray,
    roi_mask: np.ndarray,
    x_body: np.ndarray,
    z_body: np.ndarray,
    turn_side_sign: int,
    modified_fin_side_sign: int,
    q_threshold: float,
    nose_body_x: float,
) -> dict[str, float | int]:
    """Summarize total, turn-side, and opposite-side instability indicators."""
    valid = fluid_mask & roi_mask & np.isfinite(fields["q"])
    gradient = np.asarray(fields["gradient_magnitude"])
    divergence = np.asarray(fields["divergence"])
    result: dict[str, float | int] = {
        "fluid_cell_count": int(np.count_nonzero(valid)),
        "q_threshold": float(q_threshold),
    }
    regions = {
        "all": valid,
        "turn": valid & (turn_side_sign * z_body > 0.0),
        "opposite": valid & (turn_side_sign * z_body < 0.0),
        "modified_fin": valid & (modified_fin_side_sign * z_body > 0.0),
        "ahead_of_nose": valid & (x_body < nose_body_x),
    }
    for label, mask in regions.items():
        result[f"{label}_cell_count"] = int(np.count_nonzero(mask))
        result[f"{label}_speed_max"] = _stat(fields["speed"], mask, "max")
        result[f"{label}_omega_max"] = _stat(fields["omega_magnitude"], mask, "max")
        result[f"{label}_omega_p99"] = _stat(
            fields["omega_magnitude"], mask, "percentile", 99.0
        )
        result[f"{label}_q_max"] = _stat(fields["q"], mask, "max")
        result[f"{label}_q_p99"] = _stat(fields["q"], mask, "percentile", 99.0)
        result[f"{label}_lambda2_min"] = -_stat(-np.asarray(fields["lambda2"]), mask, "max")
        result[f"{label}_pressure_gradient_max"] = _stat(
            fields["pressure_gradient"], mask, "max"
        )
        result[f"{label}_divergence_abs_max"] = _stat(divergence, mask, "abs_max")
        result[f"{label}_divergence_rms"] = _stat(divergence, mask, "rms")
        result[f"{label}_gradient_rms"] = _stat(gradient, mask, "rms")
        denominator = result[f"{label}_gradient_rms"]
        result[f"{label}_relative_divergence_rms"] = (
            float(result[f"{label}_divergence_rms"]) / float(denominator)
            if np.isfinite(denominator) and denominator > 0.0
            else float("nan")
        )
        result[f"{label}_q_active_cells"] = int(
            np.count_nonzero(mask & (np.asarray(fields["q"]) >= q_threshold))
        )
    return result


def extract_q_components(
    fields: dict[str, Any],
    *,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    x_body: np.ndarray,
    y_body: np.ndarray,
    z_body: np.ndarray,
    cell_volume: np.ndarray,
    fluid_mask: np.ndarray,
    roi_mask: np.ndarray,
    psi: np.ndarray,
    q_threshold: float,
    require_negative_lambda2: bool,
    min_voxels: int,
    frame_id: int,
    time: float,
    turn_side_sign: int,
    modified_fin_side_sign: int,
    nose_body_x: float,
    split_by_side: bool = False,
) -> list[dict[str, float | int | str]]:
    """Catalog connected Q structures with geometry and field-strength metrics."""
    q = np.asarray(fields["q"])
    vortex_mask = fluid_mask & roi_mask & np.isfinite(q) & (q >= q_threshold)
    if require_negative_lambda2:
        vortex_mask &= np.asarray(fields["lambda2"]) < 0.0
    rows: list[dict[str, float | int | str]] = []
    if split_by_side:
        labeling_masks = (
            (1, vortex_mask & (z_body >= 0.0)),
            (-1, vortex_mask & (z_body < 0.0)),
        )
    else:
        labeling_masks = ((None, vortex_mask),)

    component_local_id = 0
    for forced_side_sign, labeling_mask in labeling_masks:
        labels, count = ndimage.label(
            labeling_mask,
            structure=np.ones((3, 3, 3), dtype=int),
        )
        for label in range(1, count + 1):
            component = labels == label
            voxel_count = int(np.count_nonzero(component))
            if voxel_count < min_voxels:
                continue
            component_local_id += 1
            volume_weights = cell_volume[component]
            q_weights = np.maximum(q[component], 0.0) * volume_weights
            weights = q_weights if np.sum(q_weights) > 0.0 else volume_weights

            world_points = np.column_stack((x[component], y[component], z[component]))
            body_points = np.column_stack(
                (x_body[component], y_body[component], z_body[component])
            )
            centroid = np.average(world_points, axis=0, weights=weights)
            body_centroid = np.average(body_points, axis=0, weights=weights)
            centered = body_points - body_centroid
            covariance = (centered * weights[:, None]).T @ centered / np.sum(weights)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            principal = eigenvectors[:, int(np.argmax(eigenvalues))]
            principal *= 1.0 if principal[0] >= 0.0 else -1.0
            extent = np.ptp(body_points, axis=0)
            side_sign = (
                int(forced_side_sign)
                if forced_side_sign is not None
                else (1 if body_centroid[2] >= 0.0 else -1)
            )
            row: dict[str, float | int | str] = {
                "frame_id": frame_id,
                "time": time,
                "component_local_id": component_local_id,
                "voxel_count": voxel_count,
                "volume": float(np.sum(volume_weights)),
                "centroid_x": float(centroid[0]),
                "centroid_y": float(centroid[1]),
                "centroid_z": float(centroid[2]),
                "centroid_x_body": float(body_centroid[0]),
                "centroid_y_body": float(body_centroid[1]),
                "centroid_z_body": float(body_centroid[2]),
                "extent_x_body": float(extent[0]),
                "extent_y_body": float(extent[1]),
                "extent_z_body": float(extent[2]),
                "principal_x_body": float(principal[0]),
                "principal_y_body": float(principal[1]),
                "principal_z_body": float(principal[2]),
                "streamwise_alignment": float(abs(principal[0])),
                "spanwise_alignment": float(abs(principal[2])),
                "side_sign": side_sign,
                "side_label": "turn" if side_sign == turn_side_sign else "opposite",
                "on_modified_fin_side": int(side_sign == modified_fin_side_sign),
                "ahead_of_nose": int(body_centroid[0] < nose_body_x),
                "distance_from_nose": float(
                    np.linalg.norm(body_centroid - np.array([nose_body_x, 0.0, 0.0]))
                ),
                "q_max": float(np.nanmax(q[component])),
                "q_volume_integral": float(np.nansum(q[component] * volume_weights)),
                "lambda2_min": float(
                    np.nanmin(np.asarray(fields["lambda2"])[component])
                ),
                "omega_max": float(
                    np.nanmax(np.asarray(fields["omega_magnitude"])[component])
                ),
                "speed_max": float(np.nanmax(np.asarray(fields["speed"])[component])),
                "divergence_abs_max": float(
                    np.nanmax(np.abs(np.asarray(fields["divergence"])[component]))
                ),
                "pressure_gradient_max": float(
                    np.nanmax(np.asarray(fields["pressure_gradient"])[component])
                ),
                "min_abs_psi": float(np.nanmin(np.abs(psi[component]))),
            }
            for name in (
                "omega_x",
                "omega_y",
                "omega_z",
                "omega_x_body",
                "omega_y_body",
                "omega_z_body",
            ):
                if name not in fields:
                    continue
                values = np.asarray(fields[name])[component]
                row[f"{name}_volume_integral"] = float(
                    np.nansum(values * volume_weights)
                )
                row[f"{name}_q_weighted_mean"] = float(
                    np.average(values, weights=weights)
                )
            omega_square = np.asarray(fields["omega_magnitude"])[component] ** 2
            row["enstrophy_volume_integral"] = float(
                np.nansum(omega_square * volume_weights)
            )
            helicity = sum(
                np.asarray(fields[velocity])[component]
                * np.asarray(fields[vorticity])[component]
                for velocity, vorticity in (
                    ("u", "omega_x"),
                    ("v", "omega_y"),
                    ("w", "omega_z"),
                )
            )
            row["helicity_volume_integral"] = float(
                np.nansum(helicity * volume_weights)
            )
            speed = np.asarray(fields["speed"])[component]
            row["kinetic_energy_volume_integral"] = float(
                0.5 * np.nansum(speed**2 * volume_weights)
            )
            pressure_values = np.asarray(fields["pressure"])[component]
            row["pressure_min"] = float(np.nanmin(pressure_values))
            row["pressure_max"] = float(np.nanmax(pressure_values))
            row["pressure_volume_mean"] = float(
                np.average(pressure_values, weights=volume_weights)
            )
            rows.append(row)
    rows.sort(key=lambda row: float(row["q_volume_integral"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["component_rank"] = rank
    return rows

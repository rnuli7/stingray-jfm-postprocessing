#!/usr/bin/env python3
"""Diagnose nose-local kinematics associated with frequency modulation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
import pandas as pd

from stingray_pp.gait_kinematics import (
    GaitParameters,
    amplitude_envelope,
    gait_displacement_velocity,
    read_fortran_ucd,
)


MODE_LABELS = {
    0: "Inline",
    1: "Phase",
    2: "Amplitude",
    4: "Frequency",
}
MODE_COLORS = {
    0: "#A7945A",
    1: "#802626",
    2: "#E68318",
    4: "#5E597D",
}
OBSERVED_TIMES = (1.41, 1.46, 1.64, 1.82, 1.88, 1.96)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", required=True, type=Path)
    parser.add_argument("--kinematics", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--time-start", type=float, default=1.20)
    parser.add_argument("--time-end", type=float, default=2.02)
    parser.add_argument("--samples", type=int, default=821)
    parser.add_argument("--nose-fraction", type=float, default=0.12)
    return parser.parse_args()


def unique_edges(faces: np.ndarray) -> np.ndarray:
    edges = np.sort(
        np.vstack(
            [
                faces[:, [0, 1]],
                faces[:, [1, 2]],
                faces[:, [2, 0]],
            ]
        ),
        axis=1,
    )
    return np.unique(edges, axis=0)


def face_state(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    edge_01 = triangles[:, 1] - triangles[:, 0]
    edge_12 = triangles[:, 2] - triangles[:, 1]
    edge_20 = triangles[:, 0] - triangles[:, 2]
    cross = np.cross(edge_01, -edge_20)
    twice_area = np.linalg.norm(cross, axis=1)
    denominator = (
        np.einsum("ij,ij->i", edge_01, edge_01)
        + np.einsum("ij,ij->i", edge_12, edge_12)
        + np.einsum("ij,ij->i", edge_20, edge_20)
    )
    quality = np.divide(
        2.0 * np.sqrt(3.0) * twice_area,
        denominator,
        out=np.zeros_like(twice_area),
        where=denominator > 0.0,
    )
    return quality, 0.5 * twice_area


def evaluate_mode(
    mesh,
    times: np.ndarray,
    mode: int,
    params: GaitParameters,
    nose_vertices: np.ndarray,
    nose_faces: np.ndarray,
    nose_edges: np.ndarray,
    edge_length: np.ndarray,
    reference_area: np.ndarray,
) -> pd.DataFrame:
    x_relative = mesh.relative_vertices[:, 0]
    z_relative = mesh.relative_vertices[:, 2]
    step = 1.0e-5
    rows: list[dict[str, float | int]] = []
    for time in times:
        displacement, velocity = gait_displacement_velocity(
            x_relative,
            z_relative,
            float(time),
            swim_mode=mode,
            half_width=mesh.half_width,
            params=params,
            settled=True,
        )
        _, velocity_plus = gait_displacement_velocity(
            x_relative,
            z_relative,
            float(time + step),
            swim_mode=mode,
            half_width=mesh.half_width,
            params=params,
            settled=True,
        )
        _, velocity_minus = gait_displacement_velocity(
            x_relative,
            z_relative,
            float(time - step),
            swim_mode=mode,
            half_width=mesh.half_width,
            params=params,
            settled=True,
        )
        acceleration = (velocity_plus - velocity_minus) / (2.0 * step)

        deformed = mesh.vertices.copy()
        deformed[:, 1] += displacement
        quality, area = face_state(deformed, mesh.faces)

        edge_velocity_gradient = np.abs(
            velocity[nose_edges[:, 1]] - velocity[nose_edges[:, 0]]
        ) / edge_length
        edge_displacement_gradient = np.abs(
            displacement[nose_edges[:, 1]] - displacement[nose_edges[:, 0]]
        ) / edge_length

        rows.append(
            {
                "time": float(time),
                "t_over_T": float(time * params.base_frequency),
                "mode": mode,
                "max_nose_abs_displacement": float(
                    np.max(np.abs(displacement[nose_vertices]))
                ),
                "max_nose_abs_velocity": float(
                    np.max(np.abs(velocity[nose_vertices]))
                ),
                "max_nose_abs_acceleration": float(
                    np.max(np.abs(acceleration[nose_vertices]))
                ),
                "max_nose_edge_displacement_gradient": float(
                    np.max(edge_displacement_gradient)
                ),
                "max_nose_edge_velocity_gradient": float(
                    np.max(edge_velocity_gradient)
                ),
                "minimum_nose_face_quality": float(np.min(quality[nose_faces])),
                "minimum_nose_face_area_ratio": float(
                    np.min(area[nose_faces] / reference_area[nose_faces])
                ),
            }
        )
    return pd.DataFrame(rows)


def velocity_consistency(
    mesh,
    times: np.ndarray,
    nose_vertices: np.ndarray,
    params: GaitParameters,
) -> pd.DataFrame:
    x_relative = mesh.relative_vertices[:, 0]
    z_relative = mesh.relative_vertices[:, 2]
    step = 1.0e-6
    rows = []
    for time in times:
        _, analytical = gait_displacement_velocity(
            x_relative,
            z_relative,
            float(time),
            swim_mode=4,
            half_width=mesh.half_width,
            params=params,
            settled=True,
        )
        displacement_plus, _ = gait_displacement_velocity(
            x_relative,
            z_relative,
            float(time + step),
            swim_mode=4,
            half_width=mesh.half_width,
            params=params,
            settled=True,
        )
        displacement_minus, _ = gait_displacement_velocity(
            x_relative,
            z_relative,
            float(time - step),
            swim_mode=4,
            half_width=mesh.half_width,
            params=params,
            settled=True,
        )
        numerical = (displacement_plus - displacement_minus) / (2.0 * step)
        error = np.abs(numerical - analytical)
        scale = max(float(np.max(np.abs(analytical[nose_vertices]))), 1.0e-15)
        rows.append(
            {
                "time": float(time),
                "maximum_nose_absolute_error": float(np.max(error[nose_vertices])),
                "maximum_nose_relative_error": float(
                    np.max(error[nose_vertices]) / scale
                ),
            }
        )
    return pd.DataFrame(rows)


def blend_sensitivity(
    mesh,
    times: np.ndarray,
    nose_vertices: np.ndarray,
    nose_edges: np.ndarray,
    edge_length: np.ndarray,
) -> pd.DataFrame:
    x_relative = mesh.relative_vertices[:, 0]
    z_relative = mesh.relative_vertices[:, 2]
    rows: list[dict[str, float]] = []
    for blend_fraction in (0.05, 0.10, 0.15, 0.25):
        params = replace(GaitParameters(), midline_blend_fraction=blend_fraction)
        for time in times:
            _, velocity = gait_displacement_velocity(
                x_relative,
                z_relative,
                float(time),
                swim_mode=4,
                half_width=mesh.half_width,
                params=params,
                settled=True,
            )
            gradient = np.abs(
                velocity[nose_edges[:, 1]] - velocity[nose_edges[:, 0]]
            ) / edge_length
            rows.append(
                {
                    "time": float(time),
                    "blend_fraction": blend_fraction,
                    "max_nose_abs_velocity": float(
                        np.max(np.abs(velocity[nose_vertices]))
                    ),
                    "max_nose_edge_velocity_gradient": float(np.max(gradient)),
                }
            )
    return pd.DataFrame(rows)


def solver_history(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    values = np.loadtxt(path, dtype=float)
    time = values[:, 0]
    dt = np.r_[np.nan, np.diff(time)]
    positive = np.isfinite(dt) & (dt > 0.0)
    acceleration = np.linalg.norm(values[:, 1:4], axis=1)
    angular_acceleration = np.linalg.norm(values[:, 4:7], axis=1)
    return pd.DataFrame(
        {
            "time": time[positive],
            "dt": dt[positive],
            "rigid_acceleration_magnitude": acceleration[positive],
            "rigid_angular_acceleration_magnitude": angular_acceleration[positive],
        }
    )


def format_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.minorticks_on()
    ax.tick_params(direction="in", which="both", top=True, right=True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)


def add_event_markers(ax: plt.Axes) -> None:
    for time in OBSERVED_TIMES:
        ax.axvline(time, color="0.82", linewidth=0.45, zorder=-10)


def plot_combined(
    metrics: pd.DataFrame,
    solver: pd.DataFrame,
    output_dir: Path,
    time_start: float,
    time_end: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.3), constrained_layout=True)
    if not solver.empty:
        axes[0, 0].semilogy(solver["time"], solver["dt"], color="#333333", linewidth=0.7)
        axes[0, 0].set_ylabel(r"$\Delta t$")
        axes[0, 0].set_title(r"$(a)\quad \Delta t$")
        axes[0, 1].plot(
            solver["time"],
            solver["rigid_acceleration_magnitude"],
            color="#187A86",
            linewidth=0.7,
            label=r"$|\boldsymbol{a}_c|$",
        )
        axes[0, 1].plot(
            solver["time"],
            solver["rigid_angular_acceleration_magnitude"],
            color="#802626",
            linewidth=0.7,
            label=r"$|\boldsymbol{\alpha}_c|$",
        )
        axes[0, 1].set_ylabel("Acceleration magnitude")
        axes[0, 1].set_title(r"$(b)\quad |\boldsymbol{a}_c|,\ |\boldsymbol{\alpha}_c|$")
        axes[0, 1].legend(frameon=False, ncol=2, fontsize=7)
    for mode, group in metrics.groupby("mode"):
        axes[1, 0].plot(
            group["time"],
            group["max_nose_edge_velocity_gradient"],
            color=MODE_COLORS[int(mode)],
            label=MODE_LABELS[int(mode)],
        )
        axes[1, 1].plot(
            group["time"],
            group["minimum_nose_face_quality"],
            color=MODE_COLORS[int(mode)],
            label=MODE_LABELS[int(mode)],
        )
    axes[1, 0].set_ylabel(r"$\max_{\mathcal{N}} |\Delta v_y|/\ell_e$")
    axes[1, 0].set_title(r"$(c)\quad \max_{\mathcal{N}} |\nabla_s v_y|$")
    axes[1, 1].set_ylabel(r"$\min_{\mathcal{N}} q_f$")
    axes[1, 1].set_title(r"$(d)\quad \min_{\mathcal{N}}q_f$")
    axes[1, 1].legend(frameon=False, ncol=2, fontsize=7)
    for ax in axes.ravel():
        format_axis(ax)
        add_event_markers(ax)
        ax.set_xlim(time_start, time_end)
        ax.set_xlabel(r"$t$")
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"frequency_nose_combined_diagnostics.{suffix}", dpi=400)
    plt.close(fig)


def plot_blend_sensitivity(
    sensitivity: pd.DataFrame,
    output_dir: Path,
    time_start: float,
    time_end: float,
) -> None:
    colors = ["#5E597D", "#187A86", "#E68318", "#802626"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2), constrained_layout=True)
    for color, (fraction, group) in zip(colors, sensitivity.groupby("blend_fraction")):
        ax.plot(
            group["time"],
            group["max_nose_edge_velocity_gradient"],
            color=color,
            label=rf"$\delta_z/b={fraction:.2f}$",
        )
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\max_{\mathcal{N}} |\Delta v_y|/\ell_e$")
    ax.set_xlim(time_start, time_end)
    ax.legend(frameon=False, ncol=2)
    add_event_markers(ax)
    format_axis(ax)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"frequency_nose_blend_sensitivity.{suffix}", dpi=400)
    plt.close(fig)


def plot_nose_region(mesh, nose_vertices: np.ndarray, output_dir: Path) -> None:
    params = GaitParameters()
    blend_half_width = params.midline_blend_fraction * mesh.half_width
    x_body = (mesh.vertices[:, 0] - mesh.vertices[:, 0].min()) / mesh.length
    z_body = mesh.vertices[:, 2] / mesh.length
    polygons = [np.column_stack([x_body[face], z_body[face]]) for face in mesh.faces]
    fig, ax = plt.subplots(figsize=(6.2, 4.1), constrained_layout=True)
    ax.add_collection(
        PolyCollection(
            polygons,
            facecolors="#EFEFEF",
            edgecolors="#C8C8C8",
            linewidths=0.08,
            rasterized=True,
        )
    )
    ax.scatter(
        x_body[nose_vertices],
        z_body[nose_vertices],
        s=3.0,
        color="#802626",
        label=r"Nose region $\mathcal{N}$",
        zorder=5,
    )
    band = np.abs(mesh.relative_vertices[:, 2]) <= blend_half_width
    overlap = nose_vertices & band
    ax.scatter(
        x_body[overlap],
        z_body[overlap],
        s=8.0,
        marker="s",
        color="#5E597D",
        label=r"$\mathcal{N}\cap\{|z|\leq\delta_z\}$",
        zorder=6,
    )
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x_b/L$")
    ax.set_ylabel(r"$z/L$")
    ax.legend(frameon=False, loc="upper right")
    format_axis(ax)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"frequency_nose_region.{suffix}", dpi=400)
    plt.close(fig)


def critical_locations(
    mesh,
    nose_faces: np.ndarray,
    nose_edges: np.ndarray,
    edge_length: np.ndarray,
    params: GaitParameters,
) -> pd.DataFrame:
    x_body = (mesh.vertices[:, 0] - mesh.vertices[:, 0].min()) / mesh.length
    z_body = mesh.vertices[:, 2] / mesh.length
    rows: list[dict[str, float | int]] = []
    for time in OBSERVED_TIMES:
        displacement, velocity = gait_displacement_velocity(
            mesh.relative_vertices[:, 0],
            mesh.relative_vertices[:, 2],
            time,
            swim_mode=4,
            half_width=mesh.half_width,
            params=params,
            settled=True,
        )
        deformed = mesh.vertices.copy()
        deformed[:, 1] += displacement
        quality, area = face_state(deformed, mesh.faces)
        face_candidates = np.flatnonzero(nose_faces)
        face_index = int(face_candidates[np.argmin(quality[nose_faces])])
        gradient = np.abs(
            velocity[nose_edges[:, 1]] - velocity[nose_edges[:, 0]]
        ) / edge_length
        edge_local_index = int(np.argmax(gradient))
        edge = nose_edges[edge_local_index]
        edge_vector = (mesh.vertices[edge[1]] - mesh.vertices[edge[0]]) / mesh.length
        edge_angle = np.degrees(
            np.arctan2(abs(edge_vector[2]), abs(edge_vector[0]))
        )
        rows.append(
            {
                "time": time,
                "t_over_T": time * params.base_frequency,
                "minimum_quality_face_id": face_index + 1,
                "minimum_face_quality": float(quality[face_index]),
                "minimum_face_area": float(area[face_index]),
                "minimum_face_x_b_over_L": float(np.mean(x_body[mesh.faces[face_index]])),
                "minimum_face_z_over_L": float(np.mean(z_body[mesh.faces[face_index]])),
                "maximum_gradient_edge_vertex_1": int(edge[0]),
                "maximum_gradient_edge_vertex_2": int(edge[1]),
                "maximum_edge_velocity_gradient": float(gradient[edge_local_index]),
                "maximum_gradient_x_b_over_L": float(np.mean(x_body[edge])),
                "maximum_gradient_z_over_L": float(np.mean(z_body[edge])),
                "maximum_gradient_edge_dx_over_L": float(edge_vector[0]),
                "maximum_gradient_edge_dz_over_L": float(edge_vector[2]),
                "maximum_gradient_edge_angle_from_streamwise_deg": float(edge_angle),
            }
        )
    return pd.DataFrame(rows)


def plot_critical_locations(
    mesh,
    locations: pd.DataFrame,
    output_dir: Path,
) -> None:
    x_body = (mesh.vertices[:, 0] - mesh.vertices[:, 0].min()) / mesh.length
    z_body = mesh.vertices[:, 2] / mesh.length
    nose_faces = np.flatnonzero(np.mean(x_body[mesh.faces], axis=1) <= 0.16)
    polygons = [
        np.column_stack([x_body[mesh.faces[index]], z_body[mesh.faces[index]]])
        for index in nose_faces
    ]
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(locations)))
    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    ax.add_collection(
        PolyCollection(
            polygons,
            facecolors="#F3F3F3",
            edgecolors="#C8C8C8",
            linewidths=0.18,
            zorder=1,
        )
    )
    for color, row in zip(colors, locations.itertuples(index=False), strict=True):
        edge = np.array(
            [row.maximum_gradient_edge_vertex_1, row.maximum_gradient_edge_vertex_2],
            dtype=int,
        )
        face = mesh.faces[int(row.minimum_quality_face_id) - 1]
        ax.plot(
            x_body[edge],
            z_body[edge],
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=2.5,
            label=rf"$t={row.time:.2f}$",
            zorder=5,
        )
        ax.scatter(
            np.mean(x_body[face]),
            np.mean(z_body[face]),
            marker="x",
            s=20,
            linewidth=0.9,
            color=color,
            zorder=6,
        )
    ax.set_xlim(-0.01, 0.16)
    selected_z = z_body[x_body <= 0.16]
    ax.set_ylim(float(selected_z.min()) - 0.015, float(selected_z.max()) + 0.015)
    # Expand the short streamwise interval so coincident critical edges remain visible.
    ax.set_aspect("auto")
    ax.set_xlabel(r"$x_b/L$")
    ax.set_ylabel(r"$z/L$")
    ax.legend(frameon=False, ncol=2, fontsize=7, loc="upper right")
    format_axis(ax)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"frequency_nose_critical_locations.{suffix}", dpi=400)
    plt.close(fig)


def extrema_by_group(frame: pd.DataFrame, group_column: str) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for key, group in frame.groupby(group_column):
        result[str(key)] = {
            "maximum_nose_velocity_gradient": float(
                group["max_nose_edge_velocity_gradient"].max()
            ),
            "time_of_maximum_nose_velocity_gradient": float(
                group.loc[group["max_nose_edge_velocity_gradient"].idxmax(), "time"]
            ),
        }
        if "minimum_nose_face_quality" in group:
            result[str(key)]["minimum_nose_face_quality"] = float(
                group["minimum_nose_face_quality"].min()
            )
            result[str(key)]["time_of_minimum_nose_face_quality"] = float(
                group.loc[group["minimum_nose_face_quality"].idxmin(), "time"]
            )
            result[str(key)]["minimum_nose_face_area_ratio"] = float(
                group["minimum_nose_face_area_ratio"].min()
            )
    return result


def main() -> None:
    args = parse_args()
    if args.samples < 101:
        raise ValueError("Use at least 101 temporal samples.")
    if not 0.01 <= args.nose_fraction <= 0.5:
        raise ValueError("--nose-fraction must lie between 0.01 and 0.5.")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    mesh = read_fortran_ucd(args.geometry)
    params = GaitParameters()
    times = np.linspace(args.time_start, args.time_end, args.samples)
    x_body = (mesh.vertices[:, 0] - mesh.vertices[:, 0].min()) / mesh.length
    nose_vertices = x_body <= args.nose_fraction
    nose_faces = np.mean(x_body[mesh.faces], axis=1) <= args.nose_fraction
    edges = unique_edges(mesh.faces)
    nose_edge_mask = np.mean(x_body[edges], axis=1) <= args.nose_fraction
    nose_edges = edges[nose_edge_mask]
    edge_length = np.linalg.norm(
        mesh.vertices[nose_edges[:, 1]] - mesh.vertices[nose_edges[:, 0]],
        axis=1,
    )
    _, reference_area = face_state(mesh.vertices, mesh.faces)

    metrics = pd.concat(
        [
            evaluate_mode(
                mesh,
                times,
                mode,
                params,
                nose_vertices,
                nose_faces,
                nose_edges,
                edge_length,
                reference_area,
            )
            for mode in MODE_LABELS
        ],
        ignore_index=True,
    )
    consistency_times = np.linspace(args.time_start, args.time_end, 101)
    consistency = velocity_consistency(
        mesh,
        consistency_times,
        nose_vertices,
        params,
    )
    sensitivity = blend_sensitivity(
        mesh,
        times,
        nose_vertices,
        nose_edges,
        edge_length,
    )
    solver = solver_history(args.kinematics)
    locations = critical_locations(
        mesh,
        nose_faces,
        nose_edges,
        edge_length,
        params,
    )

    metrics.to_csv(output_dir / "frequency_nose_mode_history.csv", index=False)
    consistency.to_csv(output_dir / "frequency_nose_velocity_consistency.csv", index=False)
    sensitivity.to_csv(output_dir / "frequency_nose_blend_sensitivity.csv", index=False)
    locations.to_csv(output_dir / "frequency_nose_critical_locations.csv", index=False)
    if not solver.empty:
        solver.to_csv(output_dir / "frequency_solver_timestep_history.csv", index=False)

    plot_combined(metrics, solver, output_dir, args.time_start, args.time_end)
    plot_blend_sensitivity(sensitivity, output_dir, args.time_start, args.time_end)
    plot_nose_region(mesh, nose_vertices, output_dir)
    plot_critical_locations(mesh, locations, output_dir)

    summary: dict[str, object] = {
        "geometry": str(Path(args.geometry).expanduser().resolve()),
        "time_window": [args.time_start, args.time_end],
        "nose_fraction_of_length": args.nose_fraction,
        "nose_vertex_count": int(np.count_nonzero(nose_vertices)),
        "nose_face_count": int(np.count_nonzero(nose_faces)),
        "nose_edge_count": int(len(nose_edges)),
        "blend_half_width": params.midline_blend_fraction * mesh.half_width,
        "maximum_velocity_consistency_absolute_error": float(
            consistency["maximum_nose_absolute_error"].max()
        ),
        "maximum_velocity_consistency_relative_error": float(
            consistency["maximum_nose_relative_error"].max()
        ),
        "mode_extrema": extrema_by_group(metrics, "mode"),
        "blend_extrema": extrema_by_group(sensitivity, "blend_fraction"),
        "critical_locations": locations.to_dict(orient="records"),
    }
    if not solver.empty:
        first_window = solver.loc[solver["time"].between(1.35, 1.50)]
        global_index = solver["dt"].idxmin()
        first_index = first_window["dt"].idxmin()
        summary["solver_timestep"] = {
            "global_minimum": float(solver.loc[global_index, "dt"]),
            "global_minimum_time": float(solver.loc[global_index, "time"]),
            "first_event_minimum": float(solver.loc[first_index, "dt"]),
            "first_event_minimum_time": float(solver.loc[first_index, "time"]),
            "median_before_first_event": float(
                solver.loc[solver["time"].between(1.20, 1.35), "dt"].median()
            ),
        }
    (output_dir / "frequency_nose_diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

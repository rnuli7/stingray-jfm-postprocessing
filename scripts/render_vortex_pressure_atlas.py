#!/usr/bin/env python3
"""Render body-frame pressure/Q atlases from corrected legacy VTK exports.

VTK reads the binary datasets, while Matplotlib renders deterministic top-view
projections to avoid platform-dependent off-screen OpenGL failures.  Every
surface vertex is transformed with the saved full rigid-body matrix, and
Q-surface points use their exported body-frame coordinates.  Three fixed-range
views are produced for every phase frame:
surface pressure with translucent Q topology, maneuver-signed surface yaw
moment density with Q topology, and Q topology coloured by streamwise body
vorticity.  Matplotlib then composes phase and favorable/adverse atlases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.cm as cm
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import vtk
from scipy.ndimage import distance_transform_edt, gaussian_filter
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from stingray_pp.config import load_project_config
from stingray_pp.plotting import apply_plot_style, get_case_label, save_figure


CASE_ORDER = ("startup_inline", "startup_phase", "startup_amp", "freq_v2")
PHASES = (0.0, 0.25, 0.5, 0.75)
PHASE_LABELS = (r"$0$", r"$1/4$", r"$1/2$", r"$3/4$")
VIEW_SPECS = {
    "pressure_q": ("pressure_gauge", "cell", "RdBu_r"),
    "moment_q": ("moment_density_maneuver", "cell", "RdBu_r"),
    "omega_q": ("omega_x_paper", "point", "RdBu_r"),
}


def display_case_label(config: dict[str, Any], case_id: str) -> str:
    """Return the publication label used by the flow-physics figures."""

    if case_id == "freq_v2":
        return "Frequency"
    return get_case_label(config, case_id)


def add_bottom_colorbar(
    fig: plt.Figure,
    scalar: cm.ScalarMappable,
    label: str,
    *,
    bounds: tuple[float, float, float, float],
) -> None:
    """Place a shared colorbar in a reserved band below the image panels."""

    colorbar_axis = fig.add_axes(bounds)
    colorbar = fig.colorbar(scalar, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label(label)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-results", type=Path, required=True)
    parser.add_argument("--section-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--height", type=int, default=700)
    parser.add_argument("--robust-percentile", type=float, default=99.0)
    return parser.parse_args()


def read_polydata(path: Path) -> vtk.vtkPolyData:
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.ReadAllVectorsOn()
    reader.Update()
    output = vtk.vtkPolyData()
    output.DeepCopy(reader.GetOutput())
    if output.GetNumberOfPoints() == 0:
        raise ValueError(f"VTK file is empty: {path}")
    return output


def array_values(data: vtk.vtkDataSetAttributes, name: str) -> np.ndarray:
    array = data.GetArray(name)
    if array is None:
        raise KeyError(f"VTK array {name!r} is unavailable.")
    return np.asarray(vtk_to_numpy(array), dtype=float)


def set_points(polydata: vtk.vtkPolyData, coordinates: np.ndarray) -> None:
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(coordinates, dtype=np.float32), deep=1))
    polydata.SetPoints(points)
    polydata.Modified()


def transform_surface_to_body_paper(
    surface: vtk.vtkPolyData,
    selection: pd.Series,
) -> None:
    world = np.asarray(vtk_to_numpy(surface.GetPoints().GetData()), dtype=float)
    center = np.array(
        [selection["center_x"], selection["center_y"], selection["center_z"]],
        dtype=float,
    )
    rotation = np.array(
        [
            [selection[f"rotation_world_to_body_{row}{column}"] for column in range(1, 4)]
            for row in range(1, 4)
        ],
        dtype=float,
    )
    body = (world - center) @ rotation.T
    body[:, 0] *= -1.0
    body[:, 2] *= -1.0
    set_points(surface, body)


def transform_q_to_body_paper(q_surface: vtk.vtkPolyData) -> None:
    point_data = q_surface.GetPointData()
    body = np.column_stack(
        [
            array_values(point_data, "x_body"),
            array_values(point_data, "y_body"),
            array_values(point_data, "z_body"),
        ]
    )
    body[:, 0] *= -1.0
    body[:, 2] *= -1.0
    set_points(q_surface, body)
    omega = -array_values(point_data, "omega_x_body")
    omega_array = numpy_to_vtk(omega.astype(np.float32), deep=1)
    omega_array.SetName("omega_x_paper")
    point_data.AddArray(omega_array)


def add_moment_density(surface: vtk.vtkPolyData, yaw_sign: float) -> None:
    cell_data = surface.GetCellData()
    area = array_values(cell_data, "surface_area")
    moment = array_values(cell_data, "My_pressure")
    density = yaw_sign * moment / np.where(area > 1.0e-16, area, np.nan)
    output = numpy_to_vtk(np.nan_to_num(density).astype(np.float32), deep=1)
    output.SetName("moment_density_maneuver")
    cell_data.AddArray(output)


def resolve_surface(path_text: str, phase_root: Path) -> Path:
    recorded = Path(path_text)
    if recorded.is_file():
        return recorded
    candidate = phase_root / "surfaces" / recorded.name
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def resolve_q_surface(case_id: str, frame_id: int, section_root: Path) -> Path:
    candidate = (
        section_root
        / case_id
        / "q_surfaces"
        / f"{case_id}_frame_{frame_id:05d}_q900.vtk"
    )
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def sample_for_limit(values: np.ndarray, maximum: int = 200_000) -> np.ndarray:
    finite = np.abs(values[np.isfinite(values)])
    if finite.size <= maximum:
        return finite
    indices = np.linspace(0, finite.size - 1, maximum, dtype=int)
    return finite[indices]


def sample_values(values: np.ndarray, maximum: int = 200_000) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size <= maximum:
        return finite
    indices = np.linspace(0, finite.size - 1, maximum, dtype=int)
    return finite[indices]


def load_frame(
    row: pd.Series,
    phase_root: Path,
    section_root: Path,
    yaw_sign: float,
) -> tuple[vtk.vtkPolyData, vtk.vtkPolyData]:
    surface = read_polydata(resolve_surface(str(row["surface_vtk"]), phase_root))
    q_surface = read_polydata(
        resolve_q_surface(str(row["case_id"]), int(row["frame_id"]), section_root)
    )
    transform_surface_to_body_paper(surface, row)
    transform_q_to_body_paper(q_surface)
    add_moment_density(surface, yaw_sign)
    return surface, q_surface


def compute_limits_and_bounds(
    selections: pd.DataFrame,
    phase_root: Path,
    section_root: Path,
    yaw_sign: float,
    percentile: float,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    samples: dict[str, list[np.ndarray]] = {
        "pressure_gauge": [],
        "moment_density_maneuver": [],
        "omega_x_paper": [],
    }
    coordinate_samples: dict[str, list[np.ndarray]] = {"x": [], "z": []}
    for _, row in selections.iterrows():
        surface, q_surface = load_frame(
            row, phase_root, section_root, yaw_sign
        )
        samples["pressure_gauge"].append(
            sample_for_limit(array_values(surface.GetCellData(), "pressure_gauge"))
        )
        samples["moment_density_maneuver"].append(
            sample_for_limit(
                array_values(surface.GetCellData(), "moment_density_maneuver")
            )
        )
        samples["omega_x_paper"].append(
            sample_for_limit(array_values(q_surface.GetPointData(), "omega_x_paper"))
        )
        for polydata in (surface, q_surface):
            coordinates = np.asarray(
                vtk_to_numpy(polydata.GetPoints().GetData()), dtype=float
            )
            coordinate_samples["x"].append(sample_values(coordinates[:, 0]))
            coordinate_samples["z"].append(sample_values(coordinates[:, 2]))
    limits = {
        name: float(np.percentile(np.concatenate(values), percentile))
        for name, values in samples.items()
    }
    bounds: dict[str, tuple[float, float]] = {}
    for name, values in coordinate_samples.items():
        combined = np.concatenate(values)
        lower, upper = np.percentile(combined, [0.05, 99.95])
        padding = 0.035 * max(upper - lower, 1.0e-6)
        bounds[name] = (float(lower - padding), float(upper + padding))
    return limits, bounds


def cell_centers(polydata: vtk.vtkPolyData) -> np.ndarray:
    center_filter = vtk.vtkCellCenters()
    center_filter.SetInputData(polydata)
    center_filter.Update()
    return np.asarray(
        vtk_to_numpy(center_filter.GetOutput().GetPoints().GetData()), dtype=float
    )


def grid_indices(
    x: np.ndarray,
    z: np.ndarray,
    bounds: dict[str, tuple[float, float]],
    nx: int,
    ny: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_min, x_max = bounds["x"]
    z_min, z_max = bounds["z"]
    ix = np.floor((z - z_min) / (z_max - z_min) * nx).astype(int)
    iy = np.floor((x - x_min) / (x_max - x_min) * ny).astype(int)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return ix, iy, valid


def project_top_cells(
    coordinates: np.ndarray,
    values: np.ndarray,
    bounds: dict[str, tuple[float, float]],
    nx: int,
    ny: int,
) -> np.ndarray:
    """Project the upper surface by retaining the largest body-normal y per bin."""

    ix, iy, valid = grid_indices(
        coordinates[:, 0], coordinates[:, 2], bounds, nx, ny
    )
    source = np.flatnonzero(valid)
    flat = iy[valid] * nx + ix[valid]
    order = np.argsort(coordinates[valid, 1])[::-1]
    _, first = np.unique(flat[order], return_index=True)
    chosen = source[order[first]]
    raster = np.full((ny, nx), np.nan)
    raster[iy[chosen], ix[chosen]] = values[chosen]

    missing = ~np.isfinite(raster)
    distance, nearest = distance_transform_edt(missing, return_indices=True)
    fill = missing & (distance <= 2.0)
    raster[fill] = raster[tuple(index[fill] for index in nearest)]
    return raster


def project_max_abs_points(
    coordinates: np.ndarray,
    values: np.ndarray,
    bounds: dict[str, tuple[float, float]],
    nx: int,
    ny: int,
) -> np.ndarray:
    ix, iy, valid = grid_indices(
        coordinates[:, 0], coordinates[:, 2], bounds, nx, ny
    )
    source = np.flatnonzero(valid)
    flat = iy[valid] * nx + ix[valid]
    order = np.argsort(np.abs(values[valid]))[::-1]
    _, first = np.unique(flat[order], return_index=True)
    chosen = source[order[first]]
    raster = np.full((ny, nx), np.nan)
    raster[iy[chosen], ix[chosen]] = values[chosen]
    return raster


def q_density(
    coordinates: np.ndarray,
    bounds: dict[str, tuple[float, float]],
    nx: int,
    ny: int,
) -> np.ndarray:
    density, _, _ = np.histogram2d(
        coordinates[:, 0],
        coordinates[:, 2],
        bins=(ny, nx),
        range=(bounds["x"], bounds["z"]),
    )
    return gaussian_filter(density, sigma=1.1)


def render_view(
    surface: vtk.vtkPolyData,
    q_surface: vtk.vtkPolyData,
    view: str,
    limits: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    output: Path,
    width: int,
    height: int,
) -> None:
    array_name, _association, cmap_name = VIEW_SPECS[view]
    nx = max(320, width // 2)
    ny = max(260, height // 2)
    surface_coordinates = cell_centers(surface)
    q_coordinates = np.asarray(
        vtk_to_numpy(q_surface.GetPoints().GetData()), dtype=float
    )
    extent = (*bounds["z"], *bounds["x"])
    fig, ax = plt.subplots(figsize=(width / 150, height / 150), dpi=150)

    if view in {"pressure_q", "moment_q"}:
        raster = project_top_cells(
            surface_coordinates,
            array_values(surface.GetCellData(), array_name),
            bounds,
            nx,
            ny,
        )
        ax.imshow(
            raster,
            origin="lower",
            extent=extent,
            cmap=cmap_name,
            vmin=-limits[array_name],
            vmax=limits[array_name],
            interpolation="bilinear",
        )
        density = q_density(q_coordinates, bounds, nx, ny)
        if np.nanmax(density) > 0:
            ax.contour(
                density,
                levels=np.nanmax(density) * np.array([0.09, 0.25, 0.5]),
                origin="lower",
                extent=extent,
                colors=("0.30", "0.16", "0.02"),
                linewidths=(0.35, 0.45, 0.55),
                alpha=0.72,
            )
    else:
        silhouette = project_top_cells(
            surface_coordinates,
            np.ones(surface_coordinates.shape[0]),
            bounds,
            nx,
            ny,
        )
        ax.imshow(
            silhouette,
            origin="lower",
            extent=extent,
            cmap=colors.ListedColormap(["0.84"]),
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
        raster = project_max_abs_points(
            q_coordinates,
            array_values(q_surface.GetPointData(), array_name),
            bounds,
            nx,
            ny,
        )
        ax.imshow(
            raster,
            origin="lower",
            extent=extent,
            cmap=cmap_name,
            vmin=-limits[array_name],
            vmax=limits[array_name],
            interpolation="nearest",
            alpha=0.88,
        )

    ax.axvline(0.0, color="0.2", linewidth=0.35, alpha=0.35)
    ax.set_xlim(bounds["z"])
    ax.set_ylim(bounds["x"])
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(output, dpi=150, facecolor="white")
    plt.close(fig)


def compose_atlas(
    selections: pd.DataFrame,
    image_dir: Path,
    view: str,
    limits: dict[str, float],
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    apply_plot_style(config)
    fig, axes = plt.subplots(4, 4, figsize=(7.15, 7.55))
    for row_index, case_id in enumerate(CASE_ORDER):
        case = selections.loc[selections["case_id"] == case_id]
        for column_index, phase in enumerate(PHASES):
            ax = axes[row_index, column_index]
            match = case.loc[np.isclose(case["phase_target"], phase)]
            if match.empty:
                ax.set_visible(False)
                continue
            frame_id = int(match.iloc[0]["frame_id"])
            image = plt.imread(
                image_dir / f"{case_id}_frame_{frame_id:05d}_{view}.png"
            )
            ax.imshow(image)
            ax.set_axis_off()
            if row_index == 0:
                ax.set_title(rf"$\phi_b={PHASE_LABELS[column_index][1:-1]}$")
            if column_index == 0:
                ax.text(
                    -0.05,
                    0.5,
                    display_case_label(config, case_id),
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=8,
                )
    array_name, _, cmap_name = VIEW_SPECS[view]
    scalar = cm.ScalarMappable(
        norm=colors.Normalize(-limits[array_name], limits[array_name]),
        cmap=cmap_name,
    )
    label = {
        "pressure_q": r"$p-p_{\mathrm{ref}}$",
        "moment_q": r"$\mathrm{d}M^s_{y,p}/\mathrm{d}A$",
        "omega_q": r"$\omega_{x,b}$",
    }[view]
    fig.subplots_adjust(
        top=0.96,
        bottom=0.12,
        left=0.08,
        right=0.995,
        wspace=0.01,
        hspace=0.035,
    )
    add_bottom_colorbar(
        fig,
        scalar,
        label,
        bounds=(0.24, 0.045, 0.56, 0.016),
    )
    save_figure(fig, output_dir / f"phase_atlas_{view}", config)


def compose_yaw_contrast(
    selections: pd.DataFrame,
    image_dir: Path,
    view: str,
    limits: dict[str, float],
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    apply_plot_style(config)
    fig, axes = plt.subplots(4, 2, figsize=(5.1, 8.0))
    fig.text(0.30, 0.975, "Adverse yaw", ha="center", va="top", fontsize=8)
    fig.text(0.76, 0.975, "Favorable yaw", ha="center", va="top", fontsize=8)
    for row_index, case_id in enumerate(CASE_ORDER):
        case = selections.loc[selections["case_id"] == case_id]
        selected = [
            ("adverse", case.loc[case["My_pressure_maneuver_signed_calibrated"].idxmin()]),
            ("favorable", case.loc[case["My_pressure_maneuver_signed_calibrated"].idxmax()]),
        ]
        for column_index, (_role, item) in enumerate(selected):
            ax = axes[row_index, column_index]
            frame_id = int(item["frame_id"])
            image = plt.imread(
                image_dir / f"{case_id}_frame_{frame_id:05d}_{view}.png"
            )
            ax.imshow(image)
            ax.set_axis_off()
            phase_label = PHASE_LABELS[PHASES.index(float(item["phase_target"]))]
            ax.set_title(rf"$\phi_b={phase_label[1:-1]}$", fontsize=7, pad=2)
            if column_index == 0:
                ax.text(
                    -0.05,
                    0.5,
                    display_case_label(config, case_id),
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=8,
                )
    array_name, _, cmap_name = VIEW_SPECS[view]
    scalar = cm.ScalarMappable(
        norm=colors.Normalize(-limits[array_name], limits[array_name]), cmap=cmap_name
    )
    label = {
        "pressure_q": r"$p-p_{\mathrm{ref}}$",
        "moment_q": r"$\mathrm{d}M^s_{y,p}/\mathrm{d}A$",
        "omega_q": r"$\omega_{x,b}$",
    }[view]
    fig.subplots_adjust(
        top=0.92,
        bottom=0.105,
        left=0.12,
        right=0.995,
        wspace=0.035,
        hspace=0.16,
    )
    add_bottom_colorbar(
        fig,
        scalar,
        label,
        bounds=(0.22, 0.035, 0.62, 0.015),
    )
    save_figure(fig, output_dir / f"yaw_contrast_{view}", config)


def main() -> None:
    args = parse_args()
    phase_root = args.phase_results.expanduser().resolve()
    section_root = args.section_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    image_dir = output_dir / "frames"
    image_dir.mkdir(parents=True, exist_ok=True)
    config = load_project_config(args.config_dir)

    metadata = json.loads(
        (phase_root / "surface_loading_metadata.json").read_text(encoding="utf-8")
    )
    if metadata.get("pose_source") != "rigid":
        raise ValueError("Surface results do not use full rigid poses.")
    yaw_sign = float(metadata["config"]["yaw_direction_sign"])
    selections = pd.read_csv(phase_root / "surface_loading_selections.csv")
    selections = selections.loc[
        (selections["match_type"] == "phase_matched")
        & (selections["analysis_status"] == "ok")
    ].rename(columns={"h5_frame_id": "frame_id", "base_phase": "phase_target"})
    regions = pd.read_csv(phase_root / "surface_loading_regions.csv")
    recommended = float(metadata["recommended_pressure_offset_cells"])
    calibrated = regions.loc[
        (regions["region"] == "total")
        & np.isclose(regions["pressure_offset_cells"], recommended),
        ["case_id", "h5_frame_id", "My_pressure_maneuver_signed"],
    ].rename(
        columns={
            "h5_frame_id": "frame_id",
            "My_pressure_maneuver_signed": "My_pressure_maneuver_signed_calibrated",
        }
    )
    selections = selections.merge(
        calibrated, on=["case_id", "frame_id"], validate="one_to_one"
    )
    if len(selections) != 16:
        raise ValueError("Expected 16 corrected phase frames.")

    limits, bounds = compute_limits_and_bounds(
        selections,
        phase_root,
        section_root,
        yaw_sign,
        args.robust_percentile,
    )
    for _, row in selections.iterrows():
        surface, q_surface = load_frame(row, phase_root, section_root, yaw_sign)
        for view in VIEW_SPECS:
            output = image_dir / (
                f"{row['case_id']}_frame_{int(row['frame_id']):05d}_{view}.png"
            )
            render_view(
                surface,
                q_surface,
                view,
                limits,
                bounds,
                output,
                args.width,
                args.height,
            )

    for view in VIEW_SPECS:
        compose_atlas(selections, image_dir, view, limits, config, output_dir)
        compose_yaw_contrast(
            selections, image_dir, view, limits, config, output_dir
        )

    render_metadata = {
        "phase_results": str(phase_root),
        "section_root": str(section_root),
        "frame_count": len(selections),
        "pose_source": metadata.get("pose_source"),
        "q_threshold": 900.0,
        "surface_vtk_pressure_offset_cells": float(
            selections["primary_pressure_offset_cells"].iloc[0]
        ),
        "quantitative_pressure_offset_cells": recommended,
        "robust_percentile": args.robust_percentile,
        "fixed_limits": limits,
        "fixed_projection_bounds": bounds,
        "render_backend": "matplotlib_top_projection",
        "coordinate_system": "paper body frame: x=-x_body_sim, y=y_body_sim, z=-z_body_sim",
    }
    (output_dir / "render_metadata.json").write_text(
        json.dumps(render_metadata, indent=2), encoding="utf-8"
    )
    rendered_manifest = selections.copy()
    if "case_label" in rendered_manifest:
        rendered_manifest.loc[
            rendered_manifest["case_id"] == "freq_v2", "case_label"
        ] = "Frequency"
    rendered_manifest.to_csv(
        output_dir / "rendered_frame_manifest.csv", index=False
    )
    print(f"rendered atlases: {output_dir}")


if __name__ == "__main__":
    main()

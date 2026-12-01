#!/usr/bin/env pvpython
"""Render co-registered pressure, Q-isosurface, and vortex-section VTK files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--q-surface", type=Path, required=True)
    parser.add_argument("--section", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--section-key", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pressure-limit", type=float, required=True)
    parser.add_argument("--moment-limit", type=float, required=True)
    parser.add_argument("--vorticity-limit", type=float, required=True)
    parser.add_argument(
        "--q-color",
        choices=("omega_x_body", "omega_y_body", "omega_z_body"),
        default="omega_x_body",
    )
    parser.add_argument("--width", type=int, default=2400)
    parser.add_argument("--height", type=int, default=1800)
    return parser.parse_args()


def _row(args: argparse.Namespace) -> pd.Series:
    data = pd.read_csv(args.metrics)
    selected = data.loc[data["section_key"] == args.section_key]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one metrics row for {args.section_key!r}; found {len(selected)}."
        )
    return selected.iloc[0]


def _camera_top(view, bounds: tuple[float, ...]) -> None:
    center = np.array(
        [
            0.5 * (bounds[0] + bounds[1]),
            0.5 * (bounds[2] + bounds[3]),
            0.5 * (bounds[4] + bounds[5]),
        ]
    )
    span = max(bounds[1] - bounds[0], bounds[5] - bounds[4])
    view.CameraFocalPoint = center.tolist()
    view.CameraPosition = (center + np.array([0.0, 3.0 * span, 0.0])).tolist()
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraParallelProjection = 1
    view.CameraParallelScale = 0.58 * span


def _camera_section(view, bounds: tuple[float, ...], row: pd.Series) -> None:
    center = np.array(
        [
            0.5 * (bounds[0] + bounds[1]),
            0.5 * (bounds[2] + bounds[3]),
            0.5 * (bounds[4] + bounds[5]),
        ]
    )
    normal = np.array(
        [row[f"plane_normal_world_{axis}"] for axis in ("x", "y", "z")],
        dtype=float,
    )
    vertical = np.array(
        [row[f"plane_vertical_world_{axis}"] for axis in ("x", "y", "z")],
        dtype=float,
    )
    span = max(
        float(row["plane_half_width"]), float(row["plane_half_height"])
    )
    view.CameraFocalPoint = center.tolist()
    view.CameraPosition = (center + 4.0 * span * normal).tolist()
    view.CameraViewUp = vertical.tolist()
    view.CameraParallelProjection = 1
    view.CameraParallelScale = 1.12 * span


def main() -> None:
    args = parse_args()
    row = _row(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from paraview.simple import (  # type: ignore[import-not-found]
        ColorBy,
        Calculator,
        Contour,
        CreateView,
        Delete,
        GetColorTransferFunction,
        GetOpacityTransferFunction,
        LegacyVTKReader,
        Render,
        ResetSession,
        SaveScreenshot,
        Show,
    )

    ResetSession()
    surface = LegacyVTKReader(FileNames=[str(args.surface)])
    q_surface = LegacyVTKReader(FileNames=[str(args.q_surface)])
    section = LegacyVTKReader(FileNames=[str(args.section)])
    view = CreateView("RenderView")
    view.Background = [1.0, 1.0, 1.0]
    view.OrientationAxesVisibility = 0
    view.UseColorPaletteForBackground = 0

    surface_display = Show(surface, view)
    surface_display.Representation = "Surface"
    ColorBy(surface_display, ("CELLS", "pressure_gauge"))
    pressure_lut = GetColorTransferFunction("pressure_gauge")
    pressure_lut.ApplyPreset("Cool to Warm", True)
    pressure_lut.RescaleTransferFunction(-args.pressure_limit, args.pressure_limit)
    GetOpacityTransferFunction("pressure_gauge").RescaleTransferFunction(
        -args.pressure_limit, args.pressure_limit
    )
    surface_display.SetScalarBarVisibility(view, True)
    _camera_top(view, surface.GetDataInformation().GetBounds())
    Render(view)
    SaveScreenshot(
        str(args.output_dir / f"{args.section_key}_surface_pressure.png"),
        view,
        ImageResolution=[args.width, args.height],
    )

    moment_surface = Calculator(Input=surface)
    moment_surface.AttributeType = "Cell Data"
    moment_surface.ResultArrayName = "My_pressure_maneuver_density"
    moment_surface.Function = "-My_pressure/surface_area"
    moment_display = Show(moment_surface, view)
    moment_display.Representation = "Surface"
    surface_display.Visibility = 0
    ColorBy(moment_display, ("CELLS", "My_pressure_maneuver_density"))
    moment_lut = GetColorTransferFunction("My_pressure_maneuver_density")
    moment_lut.ApplyPreset("Cool to Warm", True)
    moment_lut.RescaleTransferFunction(-args.moment_limit, args.moment_limit)
    GetOpacityTransferFunction("My_pressure_maneuver_density").RescaleTransferFunction(
        -args.moment_limit, args.moment_limit
    )
    moment_display.SetScalarBarVisibility(view, True)
    Render(view)
    SaveScreenshot(
        str(args.output_dir / f"{args.section_key}_surface_yaw_moment.png"),
        view,
        ImageResolution=[args.width, args.height],
    )

    moment_display.Visibility = 0
    surface_display.Visibility = 1
    ColorBy(surface_display, ("CELLS", "pressure_gauge"))
    q_display = Show(q_surface, view)
    q_display.Representation = "Surface"
    q_display.Opacity = 0.68
    ColorBy(q_display, ("POINTS", args.q_color))
    q_lut = GetColorTransferFunction(args.q_color)
    q_lut.ApplyPreset("Cool to Warm", True)
    q_lut.RescaleTransferFunction(-args.vorticity_limit, args.vorticity_limit)
    GetOpacityTransferFunction(args.q_color).RescaleTransferFunction(
        -args.vorticity_limit, args.vorticity_limit
    )
    q_display.SetScalarBarVisibility(view, True)
    Render(view)
    SaveScreenshot(
        str(args.output_dir / f"{args.section_key}_pressure_q_overlay.png"),
        view,
        ImageResolution=[args.width, args.height],
    )

    q_display.Visibility = 0
    surface_display.Opacity = 0.20
    ColorBy(surface_display, None)
    surface_display.DiffuseColor = [0.65, 0.65, 0.65]
    section_display = Show(section, view)
    section_display.Representation = "Surface"
    ColorBy(section_display, ("POINTS", "omega_normal"))
    section_lut = GetColorTransferFunction("omega_normal")
    section_lut.ApplyPreset("Cool to Warm", True)
    section_lut.RescaleTransferFunction(-args.vorticity_limit, args.vorticity_limit)
    GetOpacityTransferFunction("omega_normal").RescaleTransferFunction(
        -args.vorticity_limit, args.vorticity_limit
    )
    section_display.SetScalarBarVisibility(view, True)
    core = Contour(Input=section)
    core.ContourBy = ["POINTS", "core_indicator"]
    core.Isosurfaces = [0.5]
    core_display = Show(core, view)
    core_display.Representation = "Surface"
    ColorBy(core_display, None)
    core_display.DiffuseColor = [0.0, 0.0, 0.0]
    core_display.LineWidth = 3.0
    _camera_section(view, section.GetDataInformation().GetBounds(), row)
    Render(view)
    SaveScreenshot(
        str(args.output_dir / f"{args.section_key}_normal_vorticity.png"),
        view,
        ImageResolution=[args.width, args.height],
    )

    Delete(core)
    Delete(section)
    Delete(q_surface)
    Delete(moment_surface)
    Delete(surface)


if __name__ == "__main__":
    main()

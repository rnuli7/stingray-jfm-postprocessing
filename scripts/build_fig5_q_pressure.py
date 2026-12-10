#!/usr/bin/env pvpython
"""Build the JFM Fig 5 state: phase-matched 3D Q=900 topology + pressure body,
four cases laid out as columns in the common paper body frame.

Portable: either point --root at a directory that contains both `phase/surfaces/`
and `component_sections_q900/` (the merged local download), or give the two
cluster locations separately with --surface-dir and --q-root. The script rebuilds
the identical state against whatever paths you give it, so on HPC you regenerate
the .pvsm with the cluster paths and open it in the GUI. Colour ranges are locked
(AutomaticRescaleRangeMode = Never) so GUI interaction cannot rescale them.

Paper body frame (matches render_metadata.json):
    x_paper = -x_body_sim,  y_paper = y_body_sim,  z_paper = -z_body_sim
The surface VTK already stores x_body_paper/y_body_paper/z_body_paper (cell
data). The Q isosurface stores x_body/y_body/z_body (= *_sim), so we form the
paper frame as (-x_body, y_body, -z_body).

Typical use:
    # local preview (offscreen PNG + portable state)
    pvpython build_fig5_q_pressure.py \
        --root /Users/rnuli95/Downloads/meeting_2026_11_02/Lauder/results \
        --screenshot fig5_preview.png --save-state fig5_local.pvsm

    # on HPC (inputs live under two different parents), then open fig5_hpc.pvsm in GUI
    pvpython build_fig5_q_pressure.py \
        --surface-dir /p/work/rnuli95/power_fix/flow_surface_loading/startup_asymmetry_study_freq_v2/phase/surfaces \
        --q-root /p/work/rnuli95/power_fix/flow_vortex_linkage/startup_asymmetry_study_freq_v2/component_sections_q900 \
        --save-state fig5_hpc.pvsm
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=None,
                   help="dir containing phase/surfaces/ and component_sections_q900/")
    p.add_argument("--surface-dir", type=Path, default=None,
                   help="dir with <case>_frame_NNNNN.vtk surfaces (default: ROOT/phase/surfaces)")
    p.add_argument("--q-root", type=Path, default=None,
                   help="dir with <case>/q_surfaces/*_q900.vtk (default: ROOT/component_sections_q900)")
    p.add_argument("--frame", type=int, default=84,
                   help="frame id = base phase (84=0, 94=1/4, 105=1/2, 115=3/4)")
    p.add_argument("--cases", default="startup_inline,startup_amp,startup_phase,freq_v2",
                   help="comma list, left-to-right column order")
    p.add_argument("--labels", default="Inline,Amplitude,Phase,Frequency",
                   help="comma list, column captions (same length as --cases)")
    p.add_argument("--pressure-limit", type=float, default=1.063,
                   help="symmetric gauge-pressure color limit")
    p.add_argument("--vorticity-limit", type=float, default=139.4,
                   help="symmetric signed-vorticity color limit (omega_x_body)")
    p.add_argument("--q-opacity", type=float, default=0.5,
                   help="translucency of the Q=900 isosurface")
    p.add_argument("--column-spacing", type=float, default=1.2,
                   help="spanwise (z_paper) spacing between case columns")
    p.add_argument("--q-color", default="omega_x_body",
                   choices=("omega_x_body", "omega_y_body", "omega_z_body", "omega_magnitude"))
    p.add_argument("--save-state", type=Path, default=None, help="write a .pvsm state")
    p.add_argument("--screenshot", type=Path, default=None, help="write a preview PNG")
    p.add_argument("--width", type=int, default=3000)
    p.add_argument("--height", type=int, default=1200)
    return p.parse_args()


def surface_path(surface_dir: Path, case: str, frame: int) -> Path:
    return surface_dir / f"{case}_frame_{frame:05d}.vtk"


def qsurface_path(q_root: Path, case: str, frame: int) -> Path:
    return q_root / case / "q_surfaces" / f"{case}_frame_{frame:05d}_q900.vtk"


def main() -> None:
    args = parse_args()
    if args.root is None and (args.surface_dir is None or args.q_root is None):
        raise SystemExit("Give --root, or both --surface-dir and --q-root.")
    surface_dir = args.surface_dir or args.root / "phase" / "surfaces"
    q_root = args.q_root or args.root / "component_sections_q900"
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    labels = [s.strip() for s in args.labels.split(",")]
    if len(labels) != len(cases):
        labels = cases

    # Validate inputs up front with a clear message.
    missing = []
    for c in cases:
        for pth in (surface_path(surface_dir, c, args.frame),
                    qsurface_path(q_root, c, args.frame)):
            if not pth.exists():
                missing.append(str(pth))
    if missing:
        raise SystemExit("Missing input VTK files:\n  " + "\n  ".join(missing))

    from paraview.simple import (  # type: ignore[import-not-found]
        Calculator, CellDatatoPointData, ColorBy, CreateView, GetColorTransferFunction,
        GetOpacityTransferFunction, GetScalarBar, LegacyVTKReader, Render, ResetCamera,
        ResetSession, SaveScreenshot, SaveState, Show, SetActiveView,
    )

    ResetSession()
    view = CreateView("RenderView")
    SetActiveView(view)
    view.Background = [1.0, 1.0, 1.0]
    view.OrientationAxesVisibility = 0
    view.UseColorPaletteForBackground = 0
    view.ViewSize = [args.width, args.height]

    P = args.pressure_limit
    W = args.vorticity_limit

    all_bounds = []  # (xmin,xmax,ymin,ymax,zmin,zmax) in the laid-out paper frame
    first_sdisp = first_qdisp = None

    for i, (case, label) in enumerate(zip(cases, labels)):
        dz = i * args.column_spacing

        # ---- pressure-coloured body surface, remapped to paper frame + column shift
        surf = LegacyVTKReader(FileNames=[str(surface_path(surface_dir, case, args.frame))])
        surf_pt = CellDatatoPointData(Input=surf)  # cell -> point for coord results + coloring
        surf_calc = Calculator(Input=surf_pt)
        surf_calc.AttributeType = "Point Data"
        surf_calc.CoordinateResults = 1
        surf_calc.ResultArrayName = "paper_coords"
        surf_calc.Function = (
            f"(x_body_paper)*iHat + (y_body_paper)*jHat + (z_body_paper + {dz})*kHat"
        )
        sdisp = Show(surf_calc, view)
        sdisp.Representation = "Surface"
        ColorBy(sdisp, ("POINTS", "pressure_gauge"))
        plut = GetColorTransferFunction("pressure_gauge")
        plut.ApplyPreset("Cool to Warm", True)
        plut.AutomaticRescaleRangeMode = "Never"   # keep the frozen limits in the GUI
        plut.RescaleTransferFunction(-P, P)
        GetOpacityTransferFunction("pressure_gauge").RescaleTransferFunction(-P, P)
        if i == 0:
            first_sdisp = sdisp

        # ---- translucent Q=900 isosurface, remapped to paper frame + same shift
        q = LegacyVTKReader(FileNames=[str(qsurface_path(q_root, case, args.frame))])
        q_calc = Calculator(Input=q)
        q_calc.AttributeType = "Point Data"
        q_calc.CoordinateResults = 1
        q_calc.ResultArrayName = "paper_coords"
        q_calc.Function = f"(-x_body)*iHat + (y_body)*jHat + (-z_body + {dz})*kHat"
        qdisp = Show(q_calc, view)
        qdisp.Representation = "Surface"
        qdisp.Opacity = args.q_opacity
        ColorBy(qdisp, ("POINTS", args.q_color))
        qlut = GetColorTransferFunction(args.q_color)
        qlut.ApplyPreset("Cool to Warm", True)
        qlut.AutomaticRescaleRangeMode = "Never"   # keep the frozen limits in the GUI
        if args.q_color == "omega_magnitude":
            qlut.RescaleTransferFunction(0.0, W)
        else:
            qlut.RescaleTransferFunction(-W, W)
        if i == 0:
            first_qdisp = qdisp

        b = surf_calc.GetDataInformation().GetBounds()
        all_bounds.append(b)
        all_bounds.append(q_calc.GetDataInformation().GetBounds())

    # Panel captions (Inline/Amplitude/...) are intentionally NOT baked into the
    # render; add them in the paper layout (LaTeX/Inkscape). Column order is the
    # --cases order, left to right.

    # ---- framing: top-down parallel camera (dorsal view), fit with ResetCamera
    xmin = min(b[0] for b in all_bounds); xmax = max(b[1] for b in all_bounds)
    ymin = min(b[2] for b in all_bounds); ymax = max(b[3] for b in all_bounds)
    zmin = min(b[4] for b in all_bounds); zmax = max(b[5] for b in all_bounds)
    cx, cy, cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
    Lx, Lz = (xmax - xmin), (zmax - zmin)            # vertical / horizontal screen extents
    print("union bounds: x[%.3f,%.3f] y[%.3f,%.3f] z[%.3f,%.3f]  Lx=%.3f Lz=%.3f aspect=%.2f"
          % (xmin, xmax, ymin, ymax, zmin, zmax, Lx, Lz, Lz / Lx))

    # Size the output strip to the content aspect, reserving a bottom band for the
    # colorbars, then set the parallel camera explicitly (predictable offscreen).
    band = 0.16                                        # bottom fraction reserved for colorbars
    margin = 1.04                                      # small padding around content
    eff_h = (Lx / (1.0 - band)) * margin               # world height incl. band + padding
    out_w = args.width
    out_h = int(round(out_w * eff_h / (Lz * margin)))  # match output aspect to content
    view.ViewSize = [out_w, out_h]
    Render(view)                                       # consume the one-time auto ResetCamera

    half_h = eff_h / 2.0                                # CameraParallelScale = half viewport height
    # Center content horizontally (z) and push it up so the bottom band stays clear.
    # Screen-up is +x, so shifting the focal point to smaller x raises the content.
    fx = cx - half_h * band
    view.CameraViewUp = [1.0, 0.0, 0.0]                # streamwise x_paper vertical
    view.CameraFocalPoint = [fx, cy, cz]
    view.CameraPosition = [fx, cy + 10.0, cz]          # look straight down +y (dorsal)
    view.CameraParallelProjection = 1
    view.CameraParallelScale = half_h

    # ---- two shared colorbars (one per LUT). Enable once via the first displays;
    # the four panels share each LUT, so a single bar represents all of them.
    first_sdisp.SetScalarBarVisibility(view, True)
    first_qdisp.SetScalarBarVisibility(view, True)

    plut = GetColorTransferFunction("pressure_gauge")
    sb_p = GetScalarBar(plut, view)
    sb_p.Visibility = 1
    sb_p.Title = "p - p_ref"; sb_p.ComponentTitle = ""
    sb_p.Orientation = "Vertical"; sb_p.WindowLocation = "Any Location"
    sb_p.Position = [0.955, 0.50]; sb_p.ScalarBarLength = 0.40
    sb_p.ScalarBarThickness = 18; sb_p.TitleFontSize = 18; sb_p.LabelFontSize = 15
    sb_p.TitleColor = [0, 0, 0]; sb_p.LabelColor = [0, 0, 0]

    qlut = GetColorTransferFunction(args.q_color)
    sb_q = GetScalarBar(qlut, view)
    sb_q.Visibility = 1
    sb_q.Title = args.q_color.replace("_", " "); sb_q.ComponentTitle = ""
    sb_q.Orientation = "Vertical"; sb_q.WindowLocation = "Any Location"
    sb_q.Position = [0.008, 0.50]; sb_q.ScalarBarLength = 0.40
    sb_q.ScalarBarThickness = 18; sb_q.TitleFontSize = 18; sb_q.LabelFontSize = 15
    sb_q.TitleColor = [0, 0, 0]; sb_q.LabelColor = [0, 0, 0]

    Render(view)
    print("render: ViewSize=%s ParallelScale=%.3f focal=%s"
          % (list(view.ViewSize), view.CameraParallelScale, list(view.CameraFocalPoint)))

    if args.screenshot is not None:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        # No ImageResolution: render exactly at ViewSize so the camera is not re-fit.
        SaveScreenshot(str(args.screenshot), view)
        print("wrote screenshot:", args.screenshot, "size", list(view.ViewSize))
    if args.save_state is not None:
        args.save_state.parent.mkdir(parents=True, exist_ok=True)
        SaveState(str(args.save_state))
        print("wrote state:", args.save_state)


if __name__ == "__main__":
    main()

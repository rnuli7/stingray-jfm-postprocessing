#!/usr/bin/env pvpython
"""Build a ParaView state that maps pressure-force and yaw-moment densities on the body.

Pressure alone does not say where force comes from: the force on a patch is the pressure
times the patch's orientation. This builder takes the psi=0 body surface from one P3D
volume and colours it by the local pressure traction and by its contribution to the yaw
moment, split into the F_x and F_z pathways, seen from the dorsal and the ventral side.

Physics (same definitions as src/stingray_pp/surface_loading.py):
  n        unit normal of psi=0 pointing into the fluid (psi > 0 in the fluid)
  p        pressure sampled OFFSET_CELLS*h along n, in the fluid; the interior pressure
           of the immersed boundary is not physical
  p_ref    gauge pressure: median fluid pressure (psi > 2h) on the 2-cell outer shell of
           the body box grown by 4 cells. A constant integrates to zero over a closed
           surface, so p_ref moves the maps but not the totals (the run prints the check)
  f = -(p - p_ref) n                  pressure traction on the body (force per area)
  r = x - COM                         lever arm about the instantaneous centre of mass
  paper axes:  x_p = -x_sim (forward), y_p = y_sim (up), z_p = -z_sim (swimmer's right)
  m_y = r_z f_x - r_x f_z             yaw-moment density
  m^s_y = s_yaw m_y = m^s_{y;F_x} + m^s_{y;F_z},  s_yaw = -1,
          m^s_{y;F_x} = s_yaw r_z f_x,  m^s_{y;F_z} = -s_yaw r_x f_z
          (maneuver-signed: positive turns the nose toward +z_p)
By default forces and lever arms use lab-aligned paper axes, which is what the paper's
surface-loading tables use. --axes body rotates them into the swimmer frame instead.
Left fin = z_body_sim >= 0, anterior = x_body_sim <= 0 (rigid frame ROT_MATX_S); the
dorsal side is where the outward normal has n_y,body > 0.

The state keeps everything in the base state (e.g. wake.pvsm) and adds:
  pipeline  Loading ROI -> Body psi=0 -> Outward normal -> Offset points
            -> Sample p in fluid -> Back to psi=0 -> Pressure loads -> Integrated loads
            Vortex ROI -> Velocity gradient -> Vortex Q=<q> -> Vortex in fluid
  layouts   "Loads forces"      dorsal row over ventral row: p - p_ref + vortices | f_x | f_z
            "Loads yaw moment"  dorsal row over ventral row: m^s_y | F_x path | F_z path
            "Loads totals"      spreadsheet of the surface integrals
Labels are MathText ($...$, ParaView's LaTeX subset). Each view prints the integral of
its quantity over the side it shows and over the whole body. The vortices (one solid,
translucent colour) are drawn in the pressure column only; the other columns use the same
camera, so the reader can refer back to it.

The physics lives in the "Pressure loads" Programmable Filter. Its parameters (COM,
rotation, p_ref, axes) sit at the top of its script, so you can read and edit them in the
GUI. The regions of interest and the sample offset are fixed for the frame the state was
built for: re-run this script for another frame instead of switching files in the GUI.

Solver check: the integrated pressure force is compared with (Fpx, Fpy, Fpz) from
<case>/FORCE1.TXT at the frame time (T in <case>/DATA/V<step>.H5), for each
--check-offsets value. MOMENT1.TXT holds the total (pressure + viscous) moment, so its
M_y is listed as a diagnostic only.

Figure workflow:
  1. build the state (renders nothing, so it runs anywhere) and check it in the GUI;
  2. add --render-dir where ParaView can render (offscreen is fine). It writes
       <stem>_key_forces.png, <stem>_key_yaw_moment.png   annotated reference images
       <stem>_<side>_<array>.png    clean panels: surface only, no text or colour bars,
                                    transparent background, fixed camera and pixel size
       <stem>_render_manifest.json  labels, limits, sampled colour maps, cameras, totals
  3. compose the paper figure with scripts/compose_surface_loading_figure.py, which adds
     vector LaTeX labels and colour bars around the clean panels.
For several frames, fix --pressure-limit, --force-limit, --moment-limit and --clean-scale
so that every frame shares colours and pixel size.

Cluster example (ParaView 5.13.3, interactive compute node):
  pvpython --force-offscreen-rendering scripts/build_surface_loading_state.py \\
      --base-state wake.pvsm \\
      --data /p/work2/rnuli95/rerun_fixed/freq_v2/INSTANTANEOUS/VTK_P3D/P3D00000100.vtk \\
      --save-state loads_P3D00000100.pvsm --summary-json loads_P3D00000100.json \\
      --render-dir renders
Batch (Slurm, one or more steps, state + renders + draft figure per step):
  STEPS="100 110" sbatch hpc/paraview/build_surface_loading.sbatch
The body pose is read from <case>/RESTART_RIGID/RIGID<step>_POSITION.DAT next to the
INSTANTANEOUS folder unless --rigid or --center is given.
"""

from __future__ import annotations

import argparse
import builtins
import functools
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import paraview.simple as pvs
from paraview import servermanager as sm
from vtkmodules.numpy_interface import dataset_adapter as dsa
from vtkmodules.util.numpy_support import vtk_to_numpy

print = functools.partial(builtins.print, flush=True)  # progress stays visible if ParaView aborts
T_START = time.perf_counter()

# src/stingray_pp/surface_loading.py SurfaceLoadingConfig defaults
BODY_BOUNDS = (-0.56, 0.58, -0.32, 0.34, -0.57, 0.57)
HALO_CELLS = 4
YAW_DIRECTION_SIGN = -1
FORE_AFT_SPLIT = 0.0
FRAME_TIME_SCALE = 0.01  # repo fallback when DATA/V<step>.H5 has no T: t = 0.01 * step
RIGID_VALUES = 24
RIGID_BYTES = RIGID_VALUES * 8
PAPER = np.array([-1.0, 1.0, -1.0])
FORCE_COLUMNS = ["iteration", "time", "Fpx", "Fvx", "Fx", "Fpy", "Fvy", "Fy", "Fpz", "Fvz", "Fz"]
MOMENT_COLUMNS = ["iteration", "time", "Mx", "My", "Mz"]

# symbol: short label for composed figures; title: colour-bar title in the key views;
# group: shared colour limit; total: symbol of the surface integral (None: not annotated)
PANELS = {
    "p_gauge": {"symbol": r"$p - p_{\mathrm{ref}}$", "title": r"$p - p_{\mathrm{ref}}$",
                "group": "pressure", "total": None},
    "f_x": {"symbol": r"$f_x$", "title": r"$f_x = -(p - p_{\mathrm{ref}})\,n_x$   (+ forward)",
            "group": "force", "total": "F_x"},
    "f_z": {"symbol": r"$f_z$", "title": r"$f_z = -(p - p_{\mathrm{ref}})\,n_z$   (+ right)",
            "group": "force", "total": "F_z"},
    "m_y_man": {"symbol": r"$m^s_y$", "title": r"$m^s_y = s_{\mathrm{yaw}}\,(r_z f_x - r_x f_z)$",
                "group": "moment", "total": "M^s_y"},
    "m_y_man_from_Fx": {"symbol": r"$m^s_{y;F_x}$", "title": r"$m^s_{y;F_x} = s_{\mathrm{yaw}}\,r_z f_x$",
                        "group": "moment", "total": "M^s_{y;F_x}"},
    "m_y_man_from_Fz": {"symbol": r"$m^s_{y;F_z}$", "title": r"$m^s_{y;F_z} = -s_{\mathrm{yaw}}\,r_x f_z$",
                        "group": "moment", "total": "M^s_{y;F_z}"},
}
FIGURES = {"Loads forces": ("p_gauge", "f_x", "f_z"),
           "Loads yaw moment": ("m_y_man", "m_y_man_from_Fx", "m_y_man_from_Fz")}
VORTEX_PANEL = "p_gauge"
SIDES = ("dorsal", "ventral")
ROW_CELLS = {"dorsal": (3, 9, 10), "ventral": (5, 13, 14)}  # 2x3 cells after make_layout's splits
# Python expression (for PythonAnnotation) that formats a number as LaTeX: +1.23\times10^{-2}
SCI = r"(lambda v: (lambda s: s[0] + '\\times10^{%d}' % int(s[1]))(('%+.2e' % v).split('e')))"


def progress(message: str) -> None:
    # Not named log: the Programmable Filter runs in __main__ and injects numpy names (log,
    # min, max, sum, abs, ...) into this module's globals, so use builtins.* after it runs.
    print(f"[{time.perf_counter() - T_START:7.1f} s] {message}")


# --------------------------------------------------------------------------- inputs
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=None, help="P3D*.vtk volume (default: the reader file in --base-state)")
    p.add_argument("--base-state", type=Path, default=None, help="state to extend, e.g. wake.pvsm (optional)")
    p.add_argument("--rigid", type=Path, default=None, help="RIGID<step>_POSITION.DAT (default: found from --data)")
    p.add_argument("--center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="COM in lab coordinates, if no rigid file")
    p.add_argument("--yaw-deg", type=float, default=0.0, help="yaw for --center (BodyPose convention)")
    p.add_argument("--p-ref", type=float, default=None, help="gauge reference pressure (default: shell median, as the repo)")
    p.add_argument("--offset-cells", type=float, default=0.5,
                   help="pressure sample offset in cells for the maps (pooled FORCE1 calibration: 0.5)")
    p.add_argument("--check-offsets", type=float, nargs="*", default=[0.5, 0.75, 1.0],
                   help="offsets (cells) compared with FORCE1.TXT; the map offset is always included")
    p.add_argument("--h", type=float, default=None, help="near-body cell size (default: from the grid)")
    p.add_argument("--axes", choices=("lab", "body"), default="lab", help="axes for f and r (lab = paper tables)")
    p.add_argument("--pressure-limit", type=float, default=None, help="colour limit for p - p_ref (default: 99th pct)")
    p.add_argument("--force-limit", type=float, default=None, help="shared colour limit for f_x and f_z")
    p.add_argument("--moment-limit", type=float, default=None, help="shared colour limit for the three m_y maps")
    p.add_argument("--roi-margin-cells", type=int, default=12, help="cells added around the body box for the loading ROI")
    p.add_argument("--force-file", type=Path, default=None, help="FORCE1.TXT (default: <case>/FORCE1.TXT)")
    p.add_argument("--moment-file", type=Path, default=None, help="MOMENT1.TXT (default: <case>/MOMENT1.TXT)")
    p.add_argument("--time", type=float, default=None, help="frame time (default: T in <case>/DATA/V<step>.H5)")
    p.add_argument("--q-level", type=float, default=None,
                   help="vortex Q level (default: the base state's Q contour, else 400)")
    p.add_argument("--vortex-margin", type=float, default=0.3,
                   help="vortex ROI: body box grown by this much, in sim length units")
    p.add_argument("--vortex-color", type=float, nargs=3, default=[0.30, 0.62, 0.40], metavar=("R", "G", "B"))
    p.add_argument("--vortex-opacity", type=float, default=0.35)
    p.add_argument("--no-vortex", action="store_true", help="leave the vortex overlay out")
    p.add_argument("--ventral-up", choices=("nose", "tail"), default="nose",
                   help="ventral row: nose up (left fin on the right) or tail up (left fin on the left, as dorsal)")
    p.add_argument("--save-state", type=Path, required=True)
    p.add_argument("--summary-json", type=Path, default=None, help="write totals, solver check and settings as JSON")
    p.add_argument("--render-dir", type=Path, default=None,
                   help="render key images, clean panels and the render manifest here (needs rendering)")
    p.add_argument("--panel-size", type=int, nargs=2, default=[1600, 1600], metavar=("W", "H"),
                   help="pixels of each clean panel")
    p.add_argument("--clean-scale", type=float, default=None,
                   help="parallel scale (half height, sim units) of the clean panels; fix it across frames")
    p.add_argument("--key-size", type=int, nargs=2, default=[1800, 1300], metavar=("W", "H"),
                   help="pixels of each key image")
    return p.parse_args()


def reader_from_state(state: Path) -> tuple[str, str, str]:
    """Return (id, registration name, file) of the LegacyVTKFileReader in a state."""
    root = ET.parse(state).getroot().find("ServerManagerState")
    readers = [px for px in root.findall("Proxy") if px.get("type") == "LegacyVTKFileReader"]
    if len(readers) != 1:
        raise SystemExit(f"{state}: expected one LegacyVTKFileReader, found {len(readers)}.")
    rid = readers[0].get("id")
    fname = ""
    for prop in readers[0].findall("Property"):
        if prop.get("name") == "FileNames":
            el = prop.find("Element")
            fname = el.get("value") if el is not None else ""
    name = ""
    for coll in root.findall("ProxyCollection"):
        if coll.get("name") == "sources":
            for item in coll.findall("Item"):
                if item.get("id") == rid:
                    name = item.get("name")
    return rid, name, fname


def read_rigid(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """COM and ROT_MATX_S (world->body) from a solver RIGID*_POSITION.DAT record."""
    raw = path.read_bytes()
    candidates = []
    for endian in ("<", ">"):
        for marker in ("i4", "i8"):
            m = np.dtype(f"{endian}{marker}").itemsize
            if len(raw) < 2 * m + RIGID_BYTES:
                continue
            lead = int(np.frombuffer(raw[:m], dtype=f"{endian}{marker}")[0])
            tail = int(np.frombuffer(raw[m + RIGID_BYTES:2 * m + RIGID_BYTES], dtype=f"{endian}{marker}")[0])
            if lead == RIGID_BYTES and tail == RIGID_BYTES:
                candidates.append(np.frombuffer(raw[m:m + RIGID_BYTES], dtype=f"{endian}f8"))
        candidates.append(np.frombuffer(raw[:RIGID_BYTES], dtype=f"{endian}f8"))
    for vals in candidates:
        vals = vals.astype(float)
        rot = vals[15:24].reshape((3, 3), order="F")
        if np.all(np.isfinite(rot)) and np.linalg.norm(rot @ rot.T - np.eye(3)) < 5e-3 \
                and builtins.abs(np.linalg.det(rot) - 1.0) < 5e-3:
            return vals[3:6].copy(), rot
    raise SystemExit(f"Could not decode a rigid-body record from {path}.")


def yaw_matrix(yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def frame_time(case_root: Path, step: str | None, override: float | None) -> tuple[float | None, str]:
    """Solver time of the frame: --time, else T in DATA/V<step>.H5 (the P3D's source), else 0.01*step."""
    if override is not None:
        return override, "--time"
    if step is None:
        return None, "unknown: pass --time"
    h5 = case_root / "DATA" / f"V{step}.H5"
    if h5.is_file():
        try:
            import h5py  # bundled with the ParaView binaries
            with h5py.File(h5, "r") as handle:
                if "T" in handle:
                    return float(np.ravel(handle["T"][...])[0]), f"T in {h5}"
        except Exception as exc:  # h5py missing or the file unreadable
            progress(f"could not read T from {h5}: {exc}")
    return int(step) * FRAME_TIME_SCALE, f"ASSUMED {FRAME_TIME_SCALE} x step (no T in {h5}; pass --time)"


def read_history(path: Path, columns: list[str]) -> np.ndarray:
    """Solver TXT history as rows sorted by time; the last row of a repeated iteration wins.

    Records may span several lines (FORCE1.TXT writes 8 + 3 values), so the file is read as
    a token stream, as in io_txt._read_numeric_table_from_text_file.
    """
    tokens = path.read_text(errors="replace").replace("D", "E").split()
    if not tokens or len(tokens) % len(columns):
        raise ValueError(f"{path}: {len(tokens)} values do not form {len(columns)}-column records")
    rows = np.asarray(tokens, dtype=float).reshape(-1, len(columns))
    iteration = np.rint(rows[:, 0]).astype(np.int64)
    _, first_from_end = np.unique(iteration[::-1], return_index=True)
    rows = rows[np.sort(len(iteration) - 1 - first_from_end)]
    return rows[np.argsort(rows[:, 1], kind="stable")]


def history_at(rows: np.ndarray, columns: list[str], t: float, names) -> dict | None:
    times = rows[:, 1]
    if not times[0] <= t <= times[-1]:
        return None
    out = {name: float(np.interp(t, times, rows[:, columns.index(name)])) for name in names}
    nearest = int(np.argmin(np.abs(times - t)))
    out["nearest_iteration"] = int(rows[nearest, 0])
    out["nearest_time"] = float(times[nearest])
    return out


# --------------------------------------------------------------------------- grid helpers
def fetch(proxy):
    proxy.UpdatePipeline()
    return dsa.WrapDataObject(sm.Fetch(proxy))


def grid_lines(reader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell-centre coordinates along each axis of the (tensor-product) P3D grid."""
    reader.UpdatePipeline()
    ext = reader.GetDataInformation().GetExtent()
    nx, ny, nz = ext[1] + 1, ext[3] + 1, ext[5] + 1
    out = []
    for comp, box in ((0, [0, nx - 1, 0, 0, 0, 0]), (1, [0, 0, 0, ny - 1, 0, 0]), (2, [0, 0, 0, 0, 0, nz - 1])):
        sub = pvs.ExtractSubset(Input=reader, VOI=box)
        out.append(np.asarray(fetch(sub).Points[:, comp], dtype=float))
        pvs.Delete(sub)
    return tuple(out)


def cell_widths(centres: np.ndarray) -> np.ndarray:
    if centres.size < 2:
        return np.ones_like(centres)
    faces = np.concatenate(([centres[0] - 0.5 * (centres[1] - centres[0])],
                            0.5 * (centres[1:] + centres[:-1]),
                            [centres[-1] + 0.5 * (centres[-1] - centres[-2])]))
    return np.diff(faces)


def index_box(lines, bounds, halo=0):
    """Half-open index box containing a physical box (repo Grid.bounds_to_indices)."""
    box = []
    for values, lo, hi in zip(lines, bounds[0::2], bounds[1::2]):
        i0 = int(np.searchsorted(values, builtins.min(lo, hi), side="left")) - halo
        i1 = int(np.searchsorted(values, builtins.max(lo, hi), side="right")) + halo
        box += [builtins.max(0, i0), builtins.min(values.size, i1)]
    return box


def voi(box):
    return [box[0], box[1] - 1, box[2], box[3] - 1, box[4], box[5] - 1]


def body_box_world_bounds(center, rot):
    corners = np.array([[x, y, z] for x in BODY_BOUNDS[0:2] for y in BODY_BOUNDS[2:4] for z in BODY_BOUNDS[4:6]])
    world = corners @ rot + center  # body -> world is rot.T, applied to row vectors
    return [world[:, 0].min(), world[:, 0].max(), world[:, 1].min(), world[:, 1].max(),
            world[:, 2].min(), world[:, 2].max()]


def grow(bounds, margin):
    return [b - margin if i % 2 == 0 else b + margin for i, b in enumerate(bounds)]


def local_h(points, lines, widths):
    hs = []
    for axis in range(3):
        c = lines[axis]
        idx = np.clip(np.searchsorted(c, points[:, axis]), 0, c.size - 1)
        prev = np.maximum(idx - 1, 0)
        use_prev = np.abs(points[:, axis] - c[prev]) < np.abs(points[:, axis] - c[idx])
        hs.append(widths[axis][np.where(use_prev, prev, idx)])
    return np.minimum(np.minimum(hs[0], hs[1]), hs[2])


def shell_reference_pressure(reader, lines, widths, box) -> tuple[float, int]:
    """Median fluid pressure on the 2-cell outer shell of an index box (repo _reference_pressure)."""
    i0, i1, j0, j1, k0, k1 = box
    slabs = [[i0, i0 + 2, j0, j1, k0, k1], [i1 - 2, i1, j0, j1, k0, k1],
             [i0, i1, j0, j0 + 2, k0, k1], [i0, i1, j1 - 2, j1, k0, k1],
             [i0, i1, j0, j1, k0, k0 + 2], [i0, i1, j0, j1, k1 - 2, k1]]
    values = []
    for slab in slabs:
        sub = pvs.ExtractSubset(Input=reader, VOI=voi(slab))
        pa = pvs.PassArrays(Input=sub, PointDataArrays=["pressure", "psi"], CellDataArrays=[])
        d = fetch(pa)
        pts = np.asarray(d.Points, dtype=float)
        psi = np.asarray(d.PointData["psi"], dtype=float)
        p = np.asarray(d.PointData["pressure"], dtype=float)
        keep = (psi > 2.0 * local_h(pts, lines, widths)) & np.isfinite(p)
        values.append(p[keep])
        pvs.Delete(pa)
        pvs.Delete(sub)
    values = np.concatenate(values)
    if values.size == 0:
        raise SystemExit("No fluid cells on the reference shell; pass --p-ref.")
    return float(np.median(values)), int(values.size)


# --------------------------------------------------------------------------- surface maths
def triangles(d) -> np.ndarray:
    polys = d.VTKObject.GetPolys()
    conn = vtk_to_numpy(polys.GetConnectivityArray())
    offs = vtk_to_numpy(polys.GetOffsetsArray())
    if not np.all(np.diff(offs) == 3):
        raise SystemExit("Body surface is not all triangles.")
    return conn.reshape(-1, 3)


def triangle_areas(pts, tris):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def surface_integrals(d, tris, names, center, rot):
    """Area integrals of point arrays (linear on each triangle) over the regions.

    Fins and fore/aft classify triangles by their centroid in the rigid frame (repo
    convention). The dorsal/ventral sides weight each vertex by the dorsal_side mask, as
    the per-view annotations integrate f_x_dorsal etc.
    """
    pts = np.asarray(d.Points, dtype=float)
    area = triangle_areas(pts, tris)
    body = (pts[tris].mean(axis=1) - center) @ rot.T
    dorsal = np.asarray(d.PointData["dorsal_side"], dtype=float)
    weights = {"total": np.ones(len(pts)), "dorsal_side": dorsal, "ventral_side": 1.0 - dorsal}
    masks = {"left_fin": body[:, 2] >= 0.0, "right_fin": body[:, 2] < 0.0,
             "anterior": body[:, 0] <= FORE_AFT_SPLIT, "posterior": body[:, 0] > FORE_AFT_SPLIT}
    values = {name: np.asarray(d.PointData[name], dtype=float) for name in names}
    out = {}
    for region, w in weights.items():
        row = {"area": float((area * w[tris].mean(axis=1)).sum())}
        for name, v in values.items():
            row[name] = float((area * (v * w)[tris].mean(axis=1)).sum())
        out[region] = row
    for region, mask in masks.items():
        row = {"area": float(area[mask].sum())}
        for name, v in values.items():
            row[name] = float((area[mask] * v[tris[mask]].mean(axis=1)).sum())
        out[region] = row
    return out


def lab_pressure_loads(pts, tris, area, n_sim, p, valid, p_ref, center):
    """Pressure force and yaw moment in lab-aligned paper axes (the FORCE1.TXT frame).

    Also returns the closure integrals S = sum A n and S_m = sum A (r_z n_x - r_x n_z):
    p_ref contributes -p_ref * S to F and -p_ref * S_m to M_y, zero on an exactly closed
    surface.
    """
    n_p = n_sim * PAPER
    r_p = (pts - center) * PAPER
    pg = np.where(valid, p - p_ref, 0.0)
    f = -pg[:, None] * n_p
    m = r_p[:, 2] * f[:, 0] - r_p[:, 0] * f[:, 2]
    nm = r_p[:, 2] * n_p[:, 0] - r_p[:, 0] * n_p[:, 2]

    def integral(v):
        return (area[:, None] * v[tris].mean(axis=1)).sum(axis=0) if v.ndim > 1 else float(
            (area * v[tris].mean(axis=1)).sum())

    return {"F": integral(f), "M_y": integral(m), "closure_S": integral(n_p), "closure_Sm": integral(nm),
            "valid_area_fraction": float(integral(valid.astype(float)) / area.sum())}


def boundary_edges(tris) -> tuple[int, int]:
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int(np.sum(counts == 1)), int(np.sum(counts > 2))


def nice_limit(values, pct=99.0) -> float:
    v = np.abs(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    if v.size == 0 or np.percentile(v, pct) == 0:
        return 1.0
    x = float(np.percentile(v, pct))
    mag = 10 ** math.floor(math.log10(x))
    return round(math.ceil(x / mag * 10) / 10 * mag, 12)


def solver_check(force_path, moment_path, t_frame, t_source, offsets, results, primary):
    """Compare surface pressure loads with the solver histories; print and return the table."""
    out = {"time": t_frame, "time_source": t_source, "force_file": str(force_path),
           "moment_file": str(moment_path), "rows": []}
    force = moment = None
    if t_frame is None:
        out["note"] = "frame time unknown"
    else:
        for path, cols, names, key in ((force_path, FORCE_COLUMNS,
                                        ["Fpx", "Fpy", "Fpz", "Fvx", "Fvy", "Fvz", "Fx", "Fy", "Fz"], "force"),
                                       (moment_path, MOMENT_COLUMNS, ["My"], "moment")):
            if not path.is_file():
                out[f"{key}_note"] = "file not found"
                continue
            try:
                value = history_at(read_history(path, cols), cols, t_frame, names)
            except ValueError as exc:
                out[f"{key}_note"] = str(exc)
                continue
            if value is None:
                out[f"{key}_note"] = f"t = {t_frame} outside the file's time range"
            if key == "force":
                force = value
            else:
                moment = value
    fp = fv = None
    if force is not None:
        fp = np.array([-force["Fpx"], force["Fpy"], -force["Fpz"]])  # paper axes
        fv = np.array([-force["Fvx"], force["Fvy"], -force["Fvz"]])
        out.update(nearest_iteration=force["nearest_iteration"], nearest_time=force["nearest_time"],
                   solver_pressure_force=fp.tolist(), solver_viscous_force=fv.tolist())
    if moment is not None:
        out["solver_total_M_y"] = moment["My"]
    print(f"\nsolver check at t = {t_frame} ({t_source})")
    print(f"  FORCE1.TXT: {force_path}"
          + (f"  (nearest record: iteration {force['nearest_iteration']}, t = {force['nearest_time']:.8g})"
             if force else f"  -- {out.get('force_note', 'not used')}"))
    print("  pressure force, lab-aligned paper axes (x forward, y up, z right):")
    print(f"    {'offset':>7s} {'valid':>7s} {'F_x surf':>11s} {'F_x FORCE1':>11s} {'F_y surf':>11s} "
          f"{'F_y FORCE1':>11s} {'F_z surf':>11s} {'F_z FORCE1':>11s} {'|dF_xz|/|F_xz|':>15s}")
    for off in offsets:
        res = results[off]
        f = res["F"]
        row = {"offset_cells": off, "valid_area_fraction": res["valid_area_fraction"],
               "surface_force": f.tolist(), "surface_M_y": res["M_y"]}
        err = ""
        if fp is not None:
            ref = np.hypot(fp[0], fp[2])
            rel = float(np.hypot(f[0] - fp[0], f[2] - fp[2]) / ref) if ref > 0 else float("nan")
            row["relative_error_xz"] = rel
            err = f"{100 * rel:14.2f}%"
        out["rows"].append(row)
        solver = (lambda i: f"{fp[i]:+11.4e}") if fp is not None else (lambda i: f"{'--':>11s}")
        mark = "*" if off == primary else " "
        print(f"  {mark} {off:7.2f} {100 * res['valid_area_fraction']:6.2f}% {f[0]:+11.4e} {solver(0)} "
              f"{f[1]:+11.4e} {solver(1)} {f[2]:+11.4e} {solver(2)} {err}")
    if fv is not None:
        print(f"    FORCE1 viscous force (paper axes): ({fv[0]:+.4e}, {fv[1]:+.4e}, {fv[2]:+.4e})")
    my = results[primary]["M_y"]
    total = f"{moment['My']:+.4e}" if moment else f"-- ({out.get('moment_note', 'not used')})"
    print(f"    M_y about the COM: surface pressure {my:+.4e} (offset {primary:g}); "
          f"MOMENT1.TXT total, pressure + viscous: {total}")
    print("    * = offset used for the maps")
    return out


# --------------------------------------------------------------------------- the state
LOADS_SCRIPT = r'''# Pressure loading on the psi=0 body (written by build_surface_loading_state.py).
# Edit the parameters below and press Apply to recompute every map and total.
import numpy as np

CENTER = np.array(%(center)s)         # instantaneous centre of mass, lab (sim) coordinates
R_WORLD_TO_BODY = np.array(%(rot)s)   # ROT_MATX_S: x_body_sim = R (x_lab - CENTER)
P_REF = %(p_ref)r                     # gauge pressure; moves the maps, not closed-surface totals
AXES = %(axes)r                       # 'lab': lab-aligned paper axes (paper tables); 'body': swimmer axes
YAW_DIRECTION_SIGN = %(yaw_sign)d     # s_yaw: maneuver-signed moment m^s_y = s_yaw * m_y
FORE_AFT_SPLIT = %(split)r            # anterior region: x_body_sim <= FORE_AFT_SPLIT

PAPER = np.array([-1.0, 1.0, -1.0])   # x_p = -x_sim (forward), y_p = y_sim, z_p = -z_sim (right)

src = inputs[0]
xyz = np.asarray(src.Points, dtype=float)
n_sim = np.asarray(src.PointData['n_out'], dtype=float)       # into the fluid
p = np.asarray(src.PointData['pressure'], dtype=float)       # sampled in the fluid
valid = np.asarray(src.PointData['vtkValidPointMask']) > 0

r_sim = xyz - CENTER
r_body = r_sim @ R_WORLD_TO_BODY.T
n_body = n_sim @ R_WORLD_TO_BODY.T
if AXES == 'body':
    r_use, n_use = r_body, n_body
else:
    r_use, n_use = r_sim, n_sim
r_p = r_use * PAPER
n_p = n_use * PAPER

p_gauge = np.where(valid, p - P_REF, 0.0)
f_p = -p_gauge[:, None] * n_p                  # traction on the body
m_fx = r_p[:, 2] * f_p[:, 0]                   # r_z f_x
m_fz = -r_p[:, 0] * f_p[:, 2]                  # -r_x f_z
m_y = m_fx + m_fz
dorsal = (n_body[:, 1] > 0.0).astype(float)    # outward normal points up the swimmer's back


def add(name, values):
    output.PointData.append(np.ascontiguousarray(values), name)


maps = {
    'f_x': f_p[:, 0], 'f_y': f_p[:, 1], 'f_z': f_p[:, 2],
    'm_y': m_y, 'm_y_from_Fx': m_fx, 'm_y_from_Fz': m_fz,
    'm_y_man': YAW_DIRECTION_SIGN * m_y,
    'm_y_man_from_Fx': YAW_DIRECTION_SIGN * m_fx,
    'm_y_man_from_Fz': YAW_DIRECTION_SIGN * m_fz,
}
add('p_gauge', p_gauge)
add('n_paper', n_p)
add('f_paper', f_p)
add('r_paper', r_p)
for name, values in maps.items():
    add(name, values)
for name in ('f_x', 'f_z', 'm_y_man', 'm_y_man_from_Fx', 'm_y_man_from_Fz'):
    add(name + '_dorsal', maps[name] * dorsal)  # ventral part = whole body - dorsal
add('x_body_paper', -r_body[:, 0])
add('y_body_paper', r_body[:, 1])
add('z_body_paper', -r_body[:, 2])
add('left_fin', (r_body[:, 2] >= 0.0).astype(np.int8))
add('anterior', (r_body[:, 0] <= FORE_AFT_SPLIT).astype(np.int8))
add('dorsal_side', dorsal.astype(np.int8))
add('p_sample_valid', valid.astype(np.int8))
'''


def create_view(xml_name):
    """simple.CreateView without its window interactor.

    simple.CreateView also builds an interactor, which opens an OpenGL window; on a node
    without a usable X/GLX display that aborts ParaView. A state needs no window: the GUI
    adds its own interactors when it loads the state.
    """
    view = sm._create_view(xml_name)
    controller = sm.ParaViewPipelineController()
    controller.PreInitializeProxy(view)
    controller.PostInitializeProxy(view)
    controller.RegisterViewProxy(view, None)
    return view


def set_camera(view, cam):
    view.CameraPosition = cam["position"]
    view.CameraFocalPoint = cam["focal"]
    view.CameraViewUp = cam["up"]
    view.CameraParallelProjection = 1
    view.CameraParallelScale = cam["scale"]


def cameras(center, rot, pts, scale, shift, ventral_up):
    """Dorsal and ventral parallel cameras; shift moves the body up the screen by shift*scale."""
    body_xyz = (pts - center) @ rot.T
    lo, hi = body_xyz.min(axis=0), body_xyz.max(axis=0)
    mid = center + 0.5 * (lo + hi) @ rot
    up_world, nose_world = rot[1], -rot[0]
    dist = 10.0 * float(np.max(hi - lo))
    out = {}
    for side, look_from, screen_up in (("dorsal", up_world, nose_world),
                                       ("ventral", -up_world, nose_world if ventral_up == "nose" else -nose_world)):
        focal = mid - shift * scale * screen_up
        out[side] = {"position": (focal + dist * look_from).tolist(), "focal": focal.tolist(),
                     "up": screen_up.tolist(), "scale": float(scale)}
    return out


def style_view(view):
    view.UseColorPaletteForBackground = 0
    view.Background = [1.0, 1.0, 1.0]
    view.OrientationAxesVisibility = 0
    view.UseFXAA = 1


def color_by(disp, array, limit):
    """Colour by a point array with a symmetric, fixed Cool to Warm range.

    ColorBy rescales the array's LUT to the data range whatever its rescale mode, so the
    fixed range is applied after every ColorBy.
    """
    pvs.ColorBy(disp, ("POINTS", array))
    lut = pvs.GetColorTransferFunction(array)
    lut.ApplyPreset("Cool to Warm", True)
    lut.AutomaticRescaleRangeMode = "Never"
    lut.RescaleTransferFunction(-limit, limit)
    pvs.GetOpacityTransferFunction(array).RescaleTransferFunction(-limit, limit)
    return lut


def style_vortex(disp, ctx):
    """One solid, translucent colour, so the surface loading stays readable underneath."""
    disp.Representation = "Surface"
    pvs.ColorBy(disp, None)
    disp.AmbientColor = disp.DiffuseColor = list(ctx["vortex_color"])
    disp.Opacity = ctx["vortex_opacity"]
    disp.Specular = 0.0
    return disp


def body_extent(center, rot, pts):
    body_xyz = (pts - center) @ rot.T
    ext = body_xyz.max(axis=0) - body_xyz.min(axis=0)
    return float(ext[0]), float(ext[2])  # length (nose-tail), span (fin tip to fin tip)


def show_text(source, view, location, justification="Left", size=13):
    disp = pvs.Show(source, view)
    disp.WindowLocation = location
    disp.Justification = justification
    disp.FontSize = size
    disp.Color = [0.0, 0.0, 0.0]
    return disp


def total_expression(array, symbol, side):
    """PythonAnnotation expression: integral over the shown side and over the whole body."""
    part = f"{array}_dorsal[0]" if side == "dorsal" else f"({array}[0] - {array}_dorsal[0])"
    text = f"{side} side   ${symbol} = %s$\nwhole body   ${symbol} = %s$"
    expression = f"{text!r} % ({SCI}({part}), {SCI}({array}[0]))"
    # ParaView runs the expression through its {}-formatter ({timevalue} etc.) before Python
    return expression.replace("{", "{{").replace("}", "}}")


def make_layout(name, arrays, ctx):
    """Two rows (dorsal over ventral) of three views; colour bars under the ventral row."""
    layout = pvs.CreateLayout(name=name)
    layout.SplitVertical(0, 0.5)
    layout.SplitHorizontal(1, 1.0 / 3.0)
    layout.SplitHorizontal(4, 0.5)
    layout.SplitHorizontal(2, 1.0 / 3.0)
    layout.SplitHorizontal(6, 0.5)
    records = {}
    for side in SIDES:
        row = []
        for cell, array in zip(ROW_CELLS[side], arrays):
            spec = PANELS[array]
            limit = ctx["limits"][spec["group"]]
            view = create_view("RenderView")
            layout.AssignView(cell, view)
            style_view(view)
            disp = pvs.Show(ctx["loads"], view)
            disp.Representation = "Surface"
            disp.Specular = 0.0
            lut = color_by(disp, array, limit)
            disp.SetScalarBarVisibility(view, side == "ventral")
            if side == "ventral":
                bar = pvs.GetScalarBar(lut, view)
                bar.Title = spec["title"]
                bar.ComponentTitle = ""
                bar.Orientation = "Horizontal"
                bar.WindowLocation = "Lower Center"
                bar.ScalarBarLength = 0.7
                bar.TextPosition = "Ticks left/bottom, annotations right/top"
                bar.TitleColor = bar.LabelColor = [0.0, 0.0, 0.0]
                bar.TitleFontSize = 15
                bar.LabelFontSize = 12
                bar.RangeLabelFormat = "%-#.3g"
            vortex_disp = None
            if ctx["vortex"] is not None and array == VORTEX_PANEL:
                vortex_disp = style_vortex(pvs.Show(ctx["vortex"], view), ctx)
            texts = []
            if spec["total"] is not None:
                note = pvs.PythonAnnotation(registrationName=f"{name}: {side} {array}", Input=ctx["integ"])
                note.ArrayAssociation = "Point Data"
                note.Expression = total_expression(array, spec["total"], side)
                texts.append(show_text(note, view, "Upper Left Corner", size=12))
            if array == arrays[0]:
                label = pvs.Text(registrationName=f"{name}: {side} note", Text=ctx["notes"][name][side])
                where, just = (("Upper Left Corner", "Left") if spec["total"] is None
                               else ("Upper Right Corner", "Right"))
                texts.append(show_text(label, view, where, just))
            set_camera(view, ctx["key_cams"][side])
            records[(side, array)] = {"view": view, "disp": disp, "texts": texts, "vortex": vortex_disp}
            row.append(view)
        for i, view in enumerate(row[1:], start=1):
            pvs.AddCameraLink(row[0], view, f"{name} {side} camera {i}")
    return layout, records


def lut_samples(array, limit, n=256):
    ctf = pvs.GetColorTransferFunction(array).GetClientSideObject()
    samples = []
    for x in np.linspace(-limit, limit, n):
        rgb = [0.0, 0.0, 0.0]
        ctf.GetColor(float(x), rgb)
        samples.append([round(c, 6) for c in rgb])
    return samples


def render_outputs(args, stem, layouts, ctx, clean_cams):
    """Key images of the layouts, then the clean panels (the state is already saved).

    The clean panels come from one extra view sized exactly to --panel-size: rendering a
    small layout view at a larger resolution makes ParaView tile the image, and tiles break
    the depth peeling of the translucent vortex surfaces.
    """
    out_dir = args.render_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"key": {}, "panels": {side: {} for side in SIDES}}
    for name, (layout, _) in layouts.items():
        layout.SetSize(*args.key_size)
        path = out_dir / f"{stem}_key_{name.split(' ', 1)[1].replace(' ', '_')}.png"
        pvs.SaveScreenshot(str(path), layout, ImageResolution=list(args.key_size))
        files["key"][name] = path.name
        progress(f"wrote key image {path}")
    view = create_view("RenderView")
    view.ViewSize = list(args.panel_size)
    style_view(view)
    disp = pvs.Show(ctx["loads"], view)
    disp.Representation = "Surface"
    disp.Specular = 0.0
    vortex_disp = None if ctx["vortex"] is None else style_vortex(pvs.Show(ctx["vortex"], view), ctx)
    for side in SIDES:
        set_camera(view, clean_cams[side])
        for array in PANELS:
            color_by(disp, array, ctx["limits"][PANELS[array]["group"]])  # same LUT as the key views
            disp.SetScalarBarVisibility(view, False)
            shots = [(array, False)]
            if vortex_disp is not None and array == VORTEX_PANEL:
                shots.insert(0, (f"{array}+vortex", True))
            for key, with_vortex in shots:
                if vortex_disp is not None:
                    vortex_disp.Visibility = int(with_vortex)
                path = out_dir / f"{stem}_{side}_{key}.png"
                pvs.SaveScreenshot(str(path), view, ImageResolution=list(args.panel_size), TransparentBackground=1)
                files["panels"][side][key] = path.name
    progress(f"wrote {builtins.sum(len(v) for v in files['panels'].values())} clean panels to {out_dir}")
    return files


def main() -> None:
    args = parse_args()
    pvs._DisableFirstRenderCameraReset()

    # ---- reader (from the base state, or new)
    if args.base_state is not None:
        rid, rname, rfile = reader_from_state(args.base_state)
        data = args.data or Path(rfile)
        pvs.LoadState(str(args.base_state),
                      filenames=[{"name": rname, "id": rid, "FileNames": [str(data)]}])
        reader = next(px for px in pvs.GetSources().values() if px.GetXMLName() == "LegacyVTKFileReader")
        if reader.FileNames[0] != str(data):
            raise SystemExit("Could not point the base-state reader at --data.")
        if rname != data.name:
            pvs.RenameSource(data.name, reader)
        progress(f"loaded base state {args.base_state}")
    else:
        if args.data is None:
            raise SystemExit("Give --data (and optionally --base-state).")
        data = args.data
        reader = pvs.LegacyVTKReader(registrationName=data.name, FileNames=[str(data)])
    if not data.is_file():
        raise SystemExit(f"Missing volume: {data}")
    progress(f"reading volume {data}")

    lines = grid_lines(reader)
    widths = tuple(cell_widths(c) for c in lines)
    progress(f"grid: {lines[0].size} x {lines[1].size} x {lines[2].size}")

    # ---- body pose and frame time
    step = re.findall(r"(\d+)", data.stem)
    step = step[-1] if step else None
    parents = data.resolve().parents
    case_root = parents[2] if len(parents) > 2 else data.resolve().parent
    rigid = args.rigid
    if rigid is None and args.center is None and step:
        guess = case_root / "RESTART_RIGID" / f"RIGID{step}_POSITION.DAT"
        rigid = guess if guess.is_file() else None
    if rigid is not None:
        center, rot = read_rigid(rigid)
        pose_source = str(rigid)
    elif args.center is not None:
        center, rot = np.array(args.center, float), yaw_matrix(args.yaw_deg)
        pose_source = f"--center, yaw {args.yaw_deg} deg"
    else:
        raise SystemExit("No RESTART_RIGID file found next to the data; pass --rigid or --center.")
    yaw = math.degrees(math.atan2(rot[2, 0], rot[0, 0]))
    progress(f"pose: {pose_source}\n  COM = {center.round(6).tolist()}  yaw = {yaw:+.3f} deg")
    t_frame, t_source = frame_time(case_root, step, args.time)
    progress(f"frame time: {t_frame} ({t_source})")

    # ---- reference pressure (repo: median on the 2-cell shell of the body box + 4-cell halo)
    if args.p_ref is None:
        ref_box = index_box(lines, body_box_world_bounds(center, rot), halo=HALO_CELLS)
        p_ref, n_ref = shell_reference_pressure(reader, lines, widths, ref_box)
        p_ref_source = f"median of {n_ref} fluid cells on the 2-cell shell of the body box + {HALO_CELLS} cells"
    else:
        p_ref, p_ref_source = args.p_ref, "--p-ref"
    progress(f"p_ref = {p_ref:.6g}  ({p_ref_source})")

    # ---- loading pipeline
    roi = pvs.ExtractSubset(registrationName="Loading ROI", Input=reader)
    roi.VOI = voi(index_box(lines, body_box_world_bounds(center, rot), halo=args.roi_margin_cells))
    body = pvs.Contour(registrationName="Body psi=0", Input=roi)
    body.ContourBy = ["POINTS", "psi"]
    body.Isosurfaces = [0.0]
    body.ComputeNormals = 1
    body.ComputeScalars = 0
    body.GenerateTriangles = 1
    surf = fetch(body)
    tris = triangles(surf)
    open_edges, nonmanifold = boundary_edges(tris)
    pts = np.asarray(surf.Points, dtype=float)
    area = triangle_areas(pts, tris)
    h_local = local_h(pts, lines, widths)
    h = args.h or float(np.median(h_local))
    d = args.offset_cells * h
    progress(f"body: {pts.shape[0]} points, {tris.shape[0]} triangles, area {area.sum():.5g}, "
        f"open edges {open_edges}, non-manifold edges {nonmanifold}")
    progress(f"h = {h:.6g} (local min width {h_local.min():.4g}..{h_local.max():.4g}); map offset d = {d:.6g}")
    if open_edges:
        print("WARNING: psi=0 surface is open; integrals are not closed-surface totals. "
              "Increase --roi-margin-cells or check the body box.")

    nout = pvs.Calculator(registrationName="Outward normal", Input=body)
    nout.ResultArrayName = "n_out"
    nout.ResultArrayType = "Double"
    offset = pvs.Calculator(registrationName="Offset points", Input=nout)
    offset.CoordinateResults = 1
    offset.Function = f"coords + {d!r}*n_out"
    probe = pvs.ResampleWithDataset(registrationName="Sample p in fluid", SourceDataArrays=roi,
                                    DestinationMesh=offset)
    probe.PassPointArrays = 1
    back = pvs.Calculator(registrationName="Back to psi=0", Input=probe)
    back.CoordinateResults = 1
    back.Function = f"coords - {d!r}*n_out"

    # The contour's normal sign depends on the filter: pick the sign that lands in the fluid.
    sign = 1
    for attempt in (1, -1):
        nout.Function = f"{attempt}*Normals"
        sampled = fetch(probe)
        psi_off = np.asarray(sampled.PointData["psi"], dtype=float)
        frac = float(np.mean(psi_off > 0.0))
        if frac > 0.5:
            sign = attempt
            break
    else:
        raise SystemExit("Neither normal sign samples the fluid; check psi (> 0 in the fluid).")
    progress(f"normal sign {sign:+d}: {100 * frac:.2f}% of samples in fluid, median psi/d = {np.median(psi_off) / d:.3f}")

    # ---- solver check: same surface, several sample offsets (lab-aligned paper axes)
    offsets = sorted(set(args.check_offsets) | {args.offset_cells})
    results = {}
    for off in offsets:
        offset.Function = f"coords + {off * h!r}*n_out"
        s = fetch(probe)
        results[off] = lab_pressure_loads(
            pts, tris, area, np.asarray(s.PointData["n_out"], dtype=float),
            np.asarray(s.PointData["pressure"], dtype=float),
            np.asarray(s.PointData["vtkValidPointMask"]) > 0, p_ref, center)
    offset.Function = f"coords + {d!r}*n_out"
    progress(f"sampled pressure at offsets {offsets} cells")
    check = solver_check(args.force_file or case_root / "FORCE1.TXT", args.moment_file or case_root / "MOMENT1.TXT",
                         t_frame, t_source, offsets, results, args.offset_cells)

    loads = pvs.ProgrammableFilter(registrationName="Pressure loads", Input=back)
    loads.OutputDataSetType = "Same as Input"
    loads.CopyArrays = 1
    loads.Script = LOADS_SCRIPT % {
        "center": repr(center.tolist()), "rot": repr(rot.tolist()), "p_ref": float(p_ref),
        "axes": args.axes, "yaw_sign": YAW_DIRECTION_SIGN, "split": FORE_AFT_SPLIT,
    }
    integ = pvs.IntegrateVariables(registrationName="Integrated loads", Input=loads)
    integ.DivideCellDataByVolume = 0

    res = fetch(loads)
    names = ["f_x", "f_y", "f_z", "m_y", "m_y_from_Fx", "m_y_from_Fz", "m_y_man",
             "m_y_man_from_Fx", "m_y_man_from_Fz", "p_gauge"]
    totals = surface_integrals(res, triangles(res), names, center, rot)
    axes_label = "lab-aligned paper axes" if args.axes == "lab" else "swimmer-frame paper axes"
    print(f"\nsurface integrals at offset {args.offset_cells:g} cells ({axes_label}, about the COM):")
    print(f"  {'region':12s} {'area':>9s} {'F_x':>11s} {'F_z':>11s} {'M_y':>11s} {'M_y<-Fx':>11s} "
          f"{'M_y<-Fz':>11s} {'M^s_y':>11s}")
    for region, row in totals.items():
        print(f"  {region:12s} {row['area']:9.4f} {row['f_x']:+11.4e} {row['f_z']:+11.4e} {row['m_y']:+11.4e} "
              f"{row['m_y_from_Fx']:+11.4e} {row['m_y_from_Fz']:+11.4e} {row['m_y_man']:+11.4e}")
    primary = results[args.offset_cells]
    leak_f, leak_m = -p_ref * primary["closure_S"], -p_ref * primary["closure_Sm"]
    print(f"  p_ref check: closure |sum A n| / area = {np.linalg.norm(primary['closure_S']) / area.sum():.2e}; "
          f"p_ref adds ({leak_f[0]:+.2e}, {leak_f[2]:+.2e}) to (F_x, F_z) and {leak_m:+.2e} to M_y")

    limits = {
        "pressure": args.pressure_limit or nice_limit(res.PointData["p_gauge"]),
        "force": args.force_limit or nice_limit(np.concatenate([res.PointData["f_x"], res.PointData["f_z"]])),
        "moment": args.moment_limit or nice_limit(np.concatenate(
            [res.PointData[a] for a in ("m_y_man", "m_y_man_from_Fx", "m_y_man_from_Fz")])),
    }
    print(f"\ncolour limits (+/-): {limits}")

    # ---- vortex overlay: Q on a near-body ROI, kept in the fluid
    vortex = q_level = None
    if not args.no_vortex:
        q_level = args.q_level
        if q_level is None:
            for px in pvs.GetSources().values():
                if px.GetXMLName() == "Contour" and "Q" in str(px.ContourBy[1]) and len(px.Isosurfaces):
                    q_level = float(px.Isosurfaces[0])
                    break
        q_level = 400.0 if q_level is None else q_level
        vroi = pvs.ExtractSubset(registrationName="Vortex ROI", Input=reader)
        vroi.VOI = voi(index_box(lines, grow(body_box_world_bounds(center, rot), args.vortex_margin)))
        grad = pvs.Gradient(registrationName="Velocity gradient", Input=vroi)
        grad.ScalarArray = ["POINTS", "velocity"]
        grad.ComputeGradient = 0
        grad.ComputeQCriterion = 1
        qsurf = pvs.Contour(registrationName=f"Vortex Q={q_level:g}", Input=grad)
        qsurf.ContourBy = ["POINTS", "Q Criterion"]
        qsurf.Isosurfaces = [q_level]
        qsurf.ComputeScalars = 0
        qsurf.ComputeNormals = 1
        vortex = pvs.Clip(registrationName="Vortex in fluid", Input=qsurf)
        vortex.ClipType = "Scalar"
        vortex.Scalars = ["POINTS", "psi"]
        vortex.Value = 0.0
        vortex.Invert = 0  # keep psi >= 0
        progress(f"vortex overlay: Q = {q_level:g} on the body box + {args.vortex_margin:g}")

    # ---- cameras: parallel, nose up (ventral: --ventral-up), body centred in the clean panels
    length, span = body_extent(center, rot, pts)
    key_aspect = (args.key_size[0] / 3.0) / (args.key_size[1] / 2.0)
    key_scale = 1.32 * builtins.max(0.5 * length, 0.5 * span / key_aspect)
    panel_aspect = args.panel_size[0] / args.panel_size[1]
    clean_scale = args.clean_scale or 0.56 * builtins.max(length, span / panel_aspect)
    key_cams = cameras(center, rot, pts, key_scale, 0.14, args.ventral_up)
    clean_cams = cameras(center, rot, pts, clean_scale, 0.0, args.ventral_up)
    fin_side = {"dorsal": "left (modified) fin on the left",
                "ventral": "left (modified) fin on the " + ("right" if args.ventral_up == "nose" else "left")}
    side_text = {"dorsal": "dorsal side, nose up",
                 "ventral": "ventral side, nose " + ("up" if args.ventral_up == "nose" else "down")}
    extra_forces = rf"$p_{{\mathrm{{ref}}}} = {p_ref:.4g}$" + (
        f"\nvortices: $Q = {q_level:g}$" if vortex is not None else "")
    notes = {
        "Loads forces": {s: f"{side_text[s]}\n{fin_side[s]}" + (f"\n{extra_forces}" if s == "dorsal" else "")
                         for s in SIDES},
        "Loads yaw moment": {s: f"{side_text[s]}\n{fin_side[s]}" + ("\n" + r"$s_{\mathrm{yaw}} = -1$"
                                                                       if s == "dorsal" else "") for s in SIDES},
    }
    ctx = {"loads": loads, "integ": integ, "vortex": vortex, "vortex_color": args.vortex_color,
           "vortex_opacity": args.vortex_opacity, "limits": limits, "key_cams": key_cams, "notes": notes}
    layouts, records = {}, {}
    for name, arrays in FIGURES.items():
        layouts[name] = make_layout(name, arrays, ctx)
        records.update(layouts[name][1])
    progress("built layouts: " + ", ".join(layouts))

    sheet_layout = pvs.CreateLayout(name="Loads totals")
    sheet = create_view("SpreadSheetView")
    sheet_layout.AssignView(0, sheet)
    pvs.Show(integ, sheet)
    sheet.FieldAssociation = "Point Data"
    pvs.SetActiveView(records[("dorsal", "p_gauge")]["view"])
    pvs.SetActiveSource(loads)

    args.save_state.parent.mkdir(parents=True, exist_ok=True)
    pvs.SaveState(str(args.save_state))
    progress(f"wrote state {args.save_state}")

    summary = {
        "volume": str(data), "step": step, "time": t_frame, "time_source": t_source,
        "pose_source": pose_source, "com": center.tolist(), "rot_world_to_body": rot.tolist(), "yaw_deg": yaw,
        "p_ref": p_ref, "p_ref_source": p_ref_source, "h": h, "offset_cells": args.offset_cells,
        "normal_sign": sign, "axes": args.axes, "open_edges": open_edges, "limits": limits,
        "p_ref_contribution": {"F": leak_f.tolist(), "M_y": leak_m}, "integrals": totals, "solver_check": check,
        "vortex": None if vortex is None else {"q_level": q_level, "color": args.vortex_color,
                                               "opacity": args.vortex_opacity, "margin": args.vortex_margin},
    }
    if args.summary_json is not None:
        args.summary_json.write_text(json.dumps(summary, indent=2))
        progress(f"wrote summary {args.summary_json}")

    if args.render_dir is not None:  # the only step that needs OpenGL
        stem = data.stem
        files = render_outputs(args, stem, layouts, ctx, clean_cams)
        manifest = dict(summary)
        manifest.update({
            "stem": stem, "files": files, "figures": {k: list(v) for k, v in FIGURES.items()},
            "sides": {s: {"camera": clean_cams[s], "orientation": f"{side_text[s]}, {fin_side[s]}"} for s in SIDES},
            "image": {"panel_size": list(args.panel_size), "parallel_scale": clean_scale,
                      "world_units_per_pixel": 2.0 * clean_scale / args.panel_size[1],
                      "body_length": length, "body_span": span},
            "panels": {a: {**PANELS[a], "limit": limits[PANELS[a]["group"]], "colormap": "Cool to Warm",
                           "lut_rgb": lut_samples(a, limits[PANELS[a]["group"]])} for a in PANELS},
        })
        path = args.render_dir / f"{stem}_render_manifest.json"
        path.write_text(json.dumps(manifest, indent=2))
        progress(f"wrote manifest {path}")


if __name__ == "__main__":
    main()

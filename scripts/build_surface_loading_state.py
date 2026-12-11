#!/usr/bin/env pvpython
"""Build a ParaView state that maps pressure-force and yaw-moment densities on the body.

Pressure alone does not say where force comes from: the force on a patch is the
pressure times the patch's orientation. This builder takes the psi=0 body surface
from one P3D volume and colours it by the local pressure traction and by its
contribution to the yaw moment, split into the F_x and F_z pathways.

Physics (same definitions as src/stingray_pp/surface_loading.py):
  n             unit normal of psi=0 pointing into the fluid (psi > 0 in the fluid)
  p             pressure sampled OFFSET_CELLS*h along n, in the fluid; the interior
                pressure of the immersed boundary is not physical
  f = -(p - p_ref) n                 pressure traction on the body (force per area)
  r = x - COM                        lever arm about the instantaneous centre of mass
  paper axes:   x_p = -x_sim (forward), y_p = y_sim (up), z_p = -z_sim (swimmer's right)
  m_y = r_z f_x - r_x f_z            yaw-moment density
      = m_y_from_Fx + m_y_from_Fz    with m_y_from_Fx = r_z f_x, m_y_from_Fz = -r_x f_z
  m_y_man = -m_y                     maneuver-signed; positive turns the nose toward +z_p
By default forces and lever arms use lab-aligned paper axes, which is what the paper's
surface-loading tables use. --axes body rotates them into the swimmer frame instead.
Left fin = z_body_sim >= 0, anterior = x_body_sim <= 0 (rigid frame ROT_MATX_S).

The state keeps everything in the base state (e.g. wake.pvsm) and adds:
  pipeline   Loading ROI -> Body psi=0 -> Outward normal -> Offset points
             -> Sample p in fluid -> Back to psi=0 -> Pressure loads -> Integrated loads
  layouts    "Loads dorsal" and "Loads ventral": 2x3 views with linked cameras
                 p - p_ref | f_x (streamwise)   | f_z (lateral)
                 m_y,man   | m_y,man from F_x   | m_y,man from F_z
             "Loads totals": spreadsheet of the surface integrals
Every view prints the surface integral of the quantity it shows.

The physics lives in the "Pressure loads" Programmable Filter. Its parameters (COM,
rotation, p_ref, axes) sit at the top of its script, so you can read and edit them in the
GUI. The region of interest and the sample offset are fixed for the frame the state was
built for: re-run this script for another frame instead of switching files in the GUI.

Cluster example (ParaView 5.13.3):
  pvpython --force-offscreen-rendering scripts/build_surface_loading_state.py \\
      --base-state wake.pvsm \\
      --data /p/work2/rnuli95/rerun_fixed/freq_v2/INSTANTANEOUS/VTK_P3D/P3D00000100.vtk \\
      --save-state loads_P3D00000100.pvsm
The body pose is read from <case>/RESTART_RIGID/RIGID<step>_POSITION.DAT next to the
INSTANTANEOUS folder unless --rigid or --center is given.

Building the state renders nothing and opens no window, so it runs on a login node
without a working OpenGL display. Only --screenshot-prefix renders; use it where
ParaView can render (the GUI desktop session, or a node with offscreen rendering).
"""

from __future__ import annotations

import argparse
import builtins
import functools
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import paraview.simple as pvs
from paraview import servermanager as sm
from vtkmodules.numpy_interface import dataset_adapter as dsa
from vtkmodules.util.numpy_support import vtk_to_numpy

print = functools.partial(builtins.print, flush=True)  # progress stays visible if ParaView aborts

# src/stingray_pp/surface_loading.py SurfaceLoadingConfig defaults
BODY_BOUNDS = (-0.56, 0.58, -0.32, 0.34, -0.57, 0.57)
HALO_CELLS = 4
YAW_DIRECTION_SIGN = -1
FORE_AFT_SPLIT = 0.0
RIGID_VALUES = 24
RIGID_BYTES = RIGID_VALUES * 8
PAPER = np.array([-1.0, 1.0, -1.0])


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
    p.add_argument("--offset-cells", type=float, default=0.75, help="pressure sample offset in cells (repo primary: 0.75)")
    p.add_argument("--h", type=float, default=None, help="near-body cell size (default: from the grid)")
    p.add_argument("--axes", choices=("lab", "body"), default="lab", help="axes for f and r (lab = paper tables)")
    p.add_argument("--pressure-limit", type=float, default=None, help="colour limit for p - p_ref (default: 99th pct)")
    p.add_argument("--force-limit", type=float, default=None, help="shared colour limit for f_x and f_z")
    p.add_argument("--moment-limit", type=float, default=None, help="shared colour limit for the three m_y maps")
    p.add_argument("--roi-margin-cells", type=int, default=12, help="cells added around the body box for the ROI")
    p.add_argument("--save-state", type=Path, required=True)
    p.add_argument("--screenshot-prefix", type=Path, default=None, help="also write <prefix>_dorsal.png/_ventral.png")
    p.add_argument("--summary-json", type=Path, default=None, help="write totals and settings as JSON")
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
                and abs(np.linalg.det(rot) - 1.0) < 5e-3:
            return vals[3:6].copy(), rot
    raise SystemExit(f"Could not decode a rigid-body record from {path}.")


def yaw_matrix(yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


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
    for comp, voi in ((0, [0, nx - 1, 0, 0, 0, 0]), (1, [0, 0, 0, ny - 1, 0, 0]), (2, [0, 0, 0, 0, 0, nz - 1])):
        sub = pvs.ExtractSubset(Input=reader, VOI=voi)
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
        i0 = int(np.searchsorted(values, min(lo, hi), side="left")) - halo
        i1 = int(np.searchsorted(values, max(lo, hi), side="right")) + halo
        box += [builtins.max(0, i0), builtins.min(values.size, i1)]
    return box


def voi(box):
    return [box[0], box[1] - 1, box[2], box[3] - 1, box[4], box[5] - 1]


def body_box_world_bounds(center, rot):
    corners = np.array([[x, y, z] for x in BODY_BOUNDS[0:2] for y in BODY_BOUNDS[2:4] for z in BODY_BOUNDS[4:6]])
    world = corners @ rot + center  # body -> world is rot.T, applied to row vectors
    return [world[:, 0].min(), world[:, 0].max(), world[:, 1].min(), world[:, 1].max(),
            world[:, 2].min(), world[:, 2].max()]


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


def surface_integrals(d, tris, names, center, rot):
    """Area integrals of point arrays (linear on each triangle) for the repo's regions."""
    pts = np.asarray(d.Points, dtype=float)
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    body = (pts[tris].mean(axis=1) - center) @ rot.T
    regions = {"total": np.ones(len(tris), bool), "left_fin": body[:, 2] >= 0.0,
               "right_fin": body[:, 2] < 0.0, "anterior": body[:, 0] <= FORE_AFT_SPLIT,
               "posterior": body[:, 0] > FORE_AFT_SPLIT}
    out = {}
    for region, mask in regions.items():
        row = {"area": float(area[mask].sum())}
        for name in names:
            v = np.asarray(d.PointData[name], dtype=float)
            row[name] = float((area[mask] * v[tris[mask]].mean(axis=1)).sum())
        out[region] = row
    return out


def boundary_edges(tris) -> int:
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


LOADS_SCRIPT = r'''# Pressure loading on the psi=0 body (written by build_surface_loading_state.py).
# Edit the parameters below and press Apply to recompute every map and total.
import numpy as np

CENTER = np.array(%(center)s)         # instantaneous centre of mass, lab (sim) coordinates
R_WORLD_TO_BODY = np.array(%(rot)s)   # ROT_MATX_S: x_body_sim = R (x_lab - CENTER)
P_REF = %(p_ref)r                     # gauge reference pressure
AXES = %(axes)r                       # 'lab': lab-aligned paper axes (paper tables); 'body': swimmer axes
YAW_DIRECTION_SIGN = %(yaw_sign)d     # maneuver-signed moment = YAW_DIRECTION_SIGN * m_y
FORE_AFT_SPLIT = %(split)r            # anterior region: x_body_sim <= FORE_AFT_SPLIT

PAPER = np.array([-1.0, 1.0, -1.0])   # x_p = -x_sim (forward), y_p = y_sim, z_p = -z_sim (right)

src = inputs[0]
xyz = np.asarray(src.Points, dtype=float)
n_sim = np.asarray(src.PointData['n_out'], dtype=float)       # into the fluid
p = np.asarray(src.PointData['pressure'], dtype=float)       # sampled in the fluid
valid = np.asarray(src.PointData['vtkValidPointMask']) > 0

r_sim = xyz - CENTER
r_body = r_sim @ R_WORLD_TO_BODY.T
if AXES == 'body':
    r_use, n_use = r_body, n_sim @ R_WORLD_TO_BODY.T
else:
    r_use, n_use = r_sim, n_sim
r_p = r_use * PAPER
n_p = n_use * PAPER

p_gauge = np.where(valid, p - P_REF, 0.0)
f_p = -p_gauge[:, None] * n_p                  # traction on the body
m_fx = r_p[:, 2] * f_p[:, 0]                   # r_z f_x
m_fz = -r_p[:, 0] * f_p[:, 2]                  # -r_x f_z
m_y = m_fx + m_fz


def add(name, values):
    output.PointData.append(np.ascontiguousarray(values), name)


add('p_gauge', p_gauge)
add('n_paper', n_p)
add('f_paper', f_p)
add('f_x', f_p[:, 0])
add('f_y', f_p[:, 1])
add('f_z', f_p[:, 2])
add('r_paper', r_p)
add('m_y', m_y)
add('m_y_from_Fx', m_fx)
add('m_y_from_Fz', m_fz)
add('m_y_man', YAW_DIRECTION_SIGN * m_y)
add('m_y_man_from_Fx', YAW_DIRECTION_SIGN * m_fx)
add('m_y_man_from_Fz', YAW_DIRECTION_SIGN * m_fz)
add('x_body_paper', -r_body[:, 0])
add('y_body_paper', r_body[:, 1])
add('z_body_paper', -r_body[:, 2])
add('left_fin', (r_body[:, 2] >= 0.0).astype(np.int8))
add('anterior', (r_body[:, 0] <= FORE_AFT_SPLIT).astype(np.int8))
add('p_sample_valid', valid.astype(np.int8))
'''

# (array, scalar-bar title, limit group, annotation label or None)
PANELS = [
    ("p_gauge", "p - p_ref", "pressure", None),
    ("f_x", "f_x = -(p - p_ref) n_x   (+ forward)", "force", "F_x"),
    ("f_z", "f_z = -(p - p_ref) n_z   (+ right)", "force", "F_z"),
    ("m_y_man", "m_y, maneuver-signed", "moment", "M_y,man"),
    ("m_y_man_from_Fx", "m_y,man from F_x  (-r_z f_x)", "moment", "M_y,man from F_x"),
    ("m_y_man_from_Fz", "m_y,man from F_z  (r_x f_z)", "moment", "M_y,man from F_z"),
]
CELLS = [3, 9, 10, 5, 13, 14]  # 2x3 layout cells after the splits in make_layout()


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


def make_layout(name, panels, loads, integ, limits, cam):
    layout = pvs.CreateLayout(name=name)
    layout.SplitVertical(0, 0.5)
    layout.SplitHorizontal(1, 1.0 / 3.0)
    layout.SplitHorizontal(4, 0.5)
    layout.SplitHorizontal(2, 1.0 / 3.0)
    layout.SplitHorizontal(6, 0.5)
    views = []
    for cell, (array, title, group, label) in zip(CELLS, panels):
        view = create_view("RenderView")
        layout.AssignView(cell, view)
        view.UseColorPaletteForBackground = 0
        view.Background = [1.0, 1.0, 1.0]
        view.OrientationAxesVisibility = 0
        disp = pvs.Show(loads, view)
        disp.Representation = "Surface"
        disp.Specular = 0.0
        pvs.ColorBy(disp, ("POINTS", array))
        lut = pvs.GetColorTransferFunction(array)
        lut.ApplyPreset("Cool to Warm", True)
        lut.AutomaticRescaleRangeMode = "Never"
        lut.RescaleTransferFunction(-limits[group], limits[group])
        pvs.GetOpacityTransferFunction(array).RescaleTransferFunction(-limits[group], limits[group])
        disp.SetScalarBarVisibility(view, True)
        bar = pvs.GetScalarBar(lut, view)
        bar.Title = title
        bar.ComponentTitle = ""
        bar.Orientation = "Horizontal"
        bar.WindowLocation = "Lower Center"
        bar.ScalarBarLength = 0.6
        bar.TextPosition = "Ticks left/bottom, annotations right/top"
        bar.TitleColor = bar.LabelColor = [0.0, 0.0, 0.0]
        bar.TitleFontSize = 14
        bar.LabelFontSize = 12
        bar.RangeLabelFormat = "%-#.3g"
        if label is not None:
            note = pvs.PythonAnnotation(registrationName=f"{name}: total {array}", Input=integ)
            note.ArrayAssociation = "Point Data"
            note.Expression = f"'surface total {label} = %+.4g' % {array}[0]"
        else:
            note = pvs.Text(registrationName=f"{name}: note", Text=cam["note"])
        ndisp = pvs.Show(note, view)
        ndisp.WindowLocation = "Upper Left Corner"
        ndisp.Justification = "Left"
        ndisp.FontSize = 14
        ndisp.Color = [0.0, 0.0, 0.0]
        view.CameraPosition = cam["position"]
        view.CameraFocalPoint = cam["focal"]
        view.CameraViewUp = cam["up"]
        view.CameraParallelProjection = 1
        view.CameraParallelScale = cam["scale"]
        views.append(view)
    for i, view in enumerate(views[1:], start=1):
        pvs.AddCameraLink(views[0], view, f"{name} camera {i}")
    return layout, views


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
    else:
        if args.data is None:
            raise SystemExit("Give --data (and optionally --base-state).")
        data = args.data
        reader = pvs.LegacyVTKReader(registrationName=data.name, FileNames=[str(data)])
    if not data.is_file():
        raise SystemExit(f"Missing volume: {data}")
    print(f"volume: {data}")

    lines = grid_lines(reader)
    widths = tuple(cell_widths(c) for c in lines)
    print(f"grid: {lines[0].size} x {lines[1].size} x {lines[2].size}")

    # ---- body pose
    step = re.findall(r"(\d+)", data.stem)
    rigid = args.rigid
    if rigid is None and args.center is None and step:
        guess = data.resolve().parents[2] / "RESTART_RIGID" / f"RIGID{step[-1]}_POSITION.DAT"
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
    print(f"pose: {pose_source}\n  COM = {center.round(6).tolist()}  yaw = {yaw:+.3f} deg")

    # ---- reference pressure (repo: median on the 2-cell shell of the body box + 4-cell halo)
    body_box = index_box(lines, body_box_world_bounds(center, rot))
    if args.p_ref is None:
        ref_box = index_box(lines, body_box_world_bounds(center, rot), halo=HALO_CELLS)
        p_ref, n_ref = shell_reference_pressure(reader, lines, widths, ref_box)
        print(f"p_ref = {p_ref:.6g}  (median of {n_ref} shell cells)")
    else:
        p_ref = args.p_ref
        print(f"p_ref = {p_ref:.6g}  (--p-ref)")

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
    h_local = local_h(pts, lines, widths)
    h = args.h or float(np.median(h_local))
    d = args.offset_cells * h
    print(f"body: {pts.shape[0]} points, {tris.shape[0]} triangles, open edges {open_edges}, "
          f"non-manifold edges {nonmanifold}")
    print(f"h = {h:.6g} (local min width {h_local.min():.4g}..{h_local.max():.4g}); sample offset d = {d:.6g}")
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
    valid = np.asarray(sampled.PointData["vtkValidPointMask"]) > 0
    print(f"normal sign {sign:+d}: {100 * frac:.2f}% of samples in fluid, "
          f"median psi/d = {np.median(psi_off) / d:.3f}, valid samples {100 * valid.mean():.2f}%")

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
    print(f"\nsurface integrals ({axes_label}, about the COM):")
    print(f"  {'region':10s} {'area':>9s} {'F_x':>11s} {'F_z':>11s} {'M_y':>11s} {'M_y<-Fx':>11s} "
          f"{'M_y<-Fz':>11s} {'M_y,man':>11s}")
    for region, row in totals.items():
        print(f"  {region:10s} {row['area']:9.4f} {row['f_x']:+11.4e} {row['f_z']:+11.4e} {row['m_y']:+11.4e} "
              f"{row['m_y_from_Fx']:+11.4e} {row['m_y_from_Fz']:+11.4e} {row['m_y_man']:+11.4e}")

    limits = {
        "pressure": args.pressure_limit or nice_limit(res.PointData["p_gauge"]),
        "force": args.force_limit or nice_limit(np.concatenate([res.PointData["f_x"], res.PointData["f_z"]])),
        "moment": args.moment_limit or nice_limit(np.concatenate(
            [res.PointData[a] for a in ("m_y_man", "m_y_man_from_Fx", "m_y_man_from_Fz")])),
    }
    print(f"\ncolour limits (+/-): {limits}")

    # ---- cameras: dorsal / ventral, nose up, parallel projection, room below the body for the bar
    body_xyz = (pts - center) @ rot.T
    lo, hi = body_xyz.min(axis=0), body_xyz.max(axis=0)
    up_world, nose_world = rot[1], -rot[0]
    length, span = hi[0] - lo[0], hi[2] - lo[2]
    scale = 1.24 * builtins.max(0.5 * length, 0.5 * span / 1.25)
    focal = center + 0.5 * (lo + hi) @ rot - 0.12 * scale * nose_world
    dist = 10.0 * builtins.max(length, span)
    cams = {
        "Loads dorsal": {"position": (focal + dist * up_world).tolist(), "focal": focal.tolist(),
                         "up": nose_world.tolist(), "scale": scale,
                         "note": f"p_ref = {p_ref:.4g}\ndorsal view, nose up\nleft (modified) fin on the left"},
        "Loads ventral": {"position": (focal - dist * up_world).tolist(), "focal": focal.tolist(),
                          "up": nose_world.tolist(), "scale": scale,
                          "note": f"p_ref = {p_ref:.4g}\nventral view, nose up\nleft (modified) fin on the right"},
    }
    layouts = {}
    for name, cam in cams.items():
        layouts[name] = make_layout(name, PANELS, loads, integ, limits, cam)

    sheet_layout = pvs.CreateLayout(name="Loads totals")
    sheet = create_view("SpreadSheetView")
    sheet_layout.AssignView(0, sheet)
    sdisp = pvs.Show(integ, sheet)
    sheet.FieldAssociation = "Point Data"
    pvs.SetActiveView(layouts["Loads dorsal"][1][0])
    pvs.SetActiveSource(loads)

    args.save_state.parent.mkdir(parents=True, exist_ok=True)
    pvs.SaveState(str(args.save_state))
    print(f"\nwrote state: {args.save_state}")

    if args.summary_json is not None:
        args.summary_json.write_text(json.dumps({
            "volume": str(data), "pose_source": pose_source, "com": center.tolist(), "rot_world_to_body": rot.tolist(),
            "yaw_deg": yaw, "p_ref": p_ref, "h": h, "offset_cells": args.offset_cells, "normal_sign": sign,
            "axes": args.axes, "open_edges": open_edges, "limits": limits, "integrals": totals,
        }, indent=2))
        print(f"wrote summary: {args.summary_json}")

    if args.screenshot_prefix is not None:  # the only step that needs OpenGL
        for name, (layout, views) in layouts.items():
            layout.SetSize(1800, 1000)
            out = Path(f"{args.screenshot_prefix}_{name.split()[-1]}.png")
            pvs.SaveScreenshot(str(out), layout)
            print(f"wrote screenshot: {out}")


if __name__ == "__main__":
    main()

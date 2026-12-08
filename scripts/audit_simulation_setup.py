#!/usr/bin/env python3
"""Audit archived case inputs, cycle coverage, and optional H5 surface resolution.

The H5 stress is sampled OUTSIDE the reconstructed surface, so wall-unit values
are screening estimates, not a validated solver wall-traction diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from stingray_pp.h5_diagnostics.grid import read_grid_in
from stingray_pp.h5_diagnostics.rigid import read_rigid_restart


FREQUENCY = 2.385
CASES = ("inline", "amp", "phase", "freq_v2")
BODY_BOUNDS = (-0.56, 0.58, -0.32, 0.34, -0.57, 0.57)


def parameter_sections(path):
    result = {}
    key = None
    for line in path.read_text().splitlines():
        if line.lstrip().startswith("#"):
            key = line.lstrip()[1:].strip()
        elif line.strip() and key is not None:
            result[key] = [float(x.replace("D", "e").replace("d", "e"))
                           for x in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[dDeE][+-]?\d+)?", line)]
            key = None
    return result


def section(sections, starts):
    return next(v for k, v in sections.items() if k.startswith(starts))


def packed_history(path, columns):
    # Solver records wrap across lines. Do not use line-wise loadtxt.
    values = np.fromstring(path.read_text().replace("D", "E"), sep=" ")
    if values.size % len(columns):
        raise ValueError(f"Incomplete record in {path}")
    frame = pd.DataFrame(values.reshape(-1, len(columns)), columns=columns)
    if np.any(np.diff(frame.time) < 0):
        raise ValueError(f"Nonmonotone history in {path}; resolve restart provenance")
    return frame.drop_duplicates("time", keep="last")


def time_average(t, y, lo, hi):
    if lo < t[0] - 1e-8 or hi > t[-1] + 1e-8:
        return np.nan
    inner = (t > lo) & (t < hi)
    tt = np.r_[lo, t[inner], hi]
    yy = np.r_[np.interp(lo, t, y), y[inner], np.interp(hi, t, y)]
    return float(np.trapezoid(yy, tt) / (hi - lo)) if hasattr(np, "trapezoid") else float(np.trapz(yy, tt) / (hi-lo))


def fine_intervals(faces, factor=1.01):
    width = np.diff(faces)
    chosen = width <= np.min(width) * factor
    edges = np.diff(np.r_[False, chosen, False].astype(int))
    return [[float(faces[a]), float(faces[b])]
            for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0])]


def widths_at(grid, points):
    columns = []
    for axis, faces in enumerate((grid.x_faces, grid.y_faces, grid.z_faces)):
        idx = np.clip(np.searchsorted(faces, points[:, axis], side="right") - 1, 0, len(faces)-2)
        columns.append(np.diff(faces)[idx])
    return np.column_stack(columns)


def metadata_audit(root, out):
    summaries, cycles, envelope, inputs = [], [], [], {}
    for case in CASES:
        d = root / case
        p = parameter_sections(d / "PARAM.IN")
        shape = tuple(map(int, section(p, "NX")[:3]))
        grid = read_grid_in(d / "GRID.IN", shape)
        k = packed_history(d / "KINEMATICS.TXT", ["time", "Ax", "Ay", "Az", "AAx", "AAy", "AAz", "Ux", "Uy", "Uz", "OMGx", "OMGy", "OMGz", "Cx", "Cy", "Cz"])
        f = packed_history(d / "FORCE1.TXT", ["iteration", "time", "Fpx", "Fvx", "Fx", "Fpy", "Fvy", "Fy", "Fpz", "Fvz", "Fz"])
        power = packed_history(d / "POWER1.TXT", ["iteration", "time", "Px", "Py", "Pz", "P"])
        m = packed_history(d / "MOMENT1.TXT", ["iteration", "time", "Mx", "My", "Mz"])
        end = min(k.time.iloc[-1], f.time.iloc[-1], power.time.iloc[-1], m.time.iloc[-1])
        complete = int(np.floor(end * FREQUENCY + 1e-8))
        row = dict(case=case, nx=shape[0], ny=shape[1], nz=shape[2], cells=int(np.prod(shape)),
                   history_start=float(k.time.iloc[0]), history_end=float(end), base_cycles=float(end*FREQUENCY),
                   completed_base_cycles=complete, full_beat_blocks=complete//5,
                   re=section(p, "RE,")[0], tmax=section(p, "NT,")[-1],
                   cfl=section(p, "ITFIX")[1], iles=section(p, "ILES")[0],
                   wall_model=section(p, "IBM,")[1], h5_dt=section(p, "NT,")[3])
        row["fully_recorded_base_intervals"] = complete - int(np.ceil(k.time.iloc[0]*FREQUENCY))
        row["cycles_needed_for_two_joint_repeats"] = 10
        row["base_frequency"] = FREQUENCY
        row["frequency_ratio"] = 1.2 if case == "freq_v2" else 1.0
        ibm = parameter_sections(d/"PARAM_IBM.IN")
        row["swim_mode"] = section(ibm, "IPBC")[2]
        row["nibm_capacity"] = section(ibm, "NIBM")[0]
        # Verify source transform and initial placement independently of the
        # deliberately generous body-frame ROI used by the field extraction.
        lines = [line for line in (d/"geom/fish.UCD").read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        count = int(lines[0].split()[0])
        raw = np.array([[float(v) for v in line.split()[1:4]] for line in lines[1:count+1]])
        vertices = np.column_stack((.4433-raw[:,0]/1100, .022727+raw[:,1]/1100, -raw[:,2]/1100))
        vertices += np.array(section(ibm,"X_INI"))
        row["body_length"] = float(np.ptp(vertices[:,0]))
        row["body_span"] = float(np.ptp(vertices[:,2]))
        for axis, faces, values in zip("xyz", (grid.x_faces,grid.y_faces,grid.z_faces), vertices.T):
            row[f"initial_{axis}_lower_surface_clearance"] = float(values.min()-faces[0])
            row[f"initial_{axis}_upper_surface_clearance"] = float(faces[-1]-values.max())
        for axis, faces in zip("xyz", (grid.x_faces, grid.y_faces, grid.z_faces)):
            w = np.diff(faces)
            row.update({f"{axis}_min":float(faces[0]), f"{axis}_max":float(faces[-1]),
                        f"d{axis}_min":float(w.min()), f"d{axis}_max":float(w.max()),
                        f"{axis}_adjacent_expansion_max":float(np.maximum(w[1:]/w[:-1],w[:-1]/w[1:]).max()),
                        f"{axis}_fine_intervals":json.dumps(fine_intervals(faces))})
        row["samples_per_base_cycle"] = 1 / (row["h5_dt"] * FREQUENCY)
        row["samples_per_fast_cycle"] = row["samples_per_base_cycle"] / (1.2 if case == "freq_v2" else 1.)
        summaries.append(row)
        inputs[case] = {file.name:hashlib.sha256(file.read_bytes()).hexdigest()
                        for file in sorted(d.glob("*.IN"))}
        inputs[case]["parsed_parameters"] = p
        inputs[case]["geometry_sha256"] = hashlib.sha256((d/"geom/fish.UCD").read_bytes()).hexdigest()
        for n in range(complete):
            lo, hi = n/FREQUENCY, (n+1)/FREQUENCY
            r = dict(case=case, cycle=n, start=lo, end=hi,
                     legacy_frequency_after_reported_onset=bool(case == "freq_v2" and hi >= 1.39))
            kt = k.time.to_numpy()
            for col in ["Ux", "Uz", "OMGy"]:
                r[col+"_mean"] = time_average(kt,k[col].to_numpy(),lo,hi)
            r["planar_speed_mean"] = time_average(kt,np.hypot(k.Ux,k.Uz).to_numpy(),lo,hi)
            r["forward_displacement"] = float(np.interp(lo,kt,k.Cx)-np.interp(hi,kt,k.Cx)) if lo >= kt[0] else np.nan
            r["lateral_displacement"] = float(np.interp(lo,kt,k.Cz)-np.interp(hi,kt,k.Cz)) if lo >= kt[0] else np.nan
            for col in ["Fx", "Fz", "Fvx", "Fvz"]:
                r[col+"_mean"] = time_average(f.time.to_numpy(), f[col].to_numpy(),lo,hi)
            r["My_mean"] = time_average(m.time.to_numpy(),m.My.to_numpy(),lo,hi)
            r["P_abs_mean"] = time_average(power.time.to_numpy(), np.abs(power.Px+power.Py+power.Pz).to_numpy(),lo,hi)
            cycles.append(r)
        corners = np.array(list(itertools.product(*[BODY_BOUNDS[i:i+2] for i in (0,2,4)])))
        for path in sorted((d/"RESTART_RIGID").glob("RIGID*_POSITION.DAT")):
            state = read_rigid_restart(path)
            fid = int(re.search(r"RIGID(\d+)",path.name)[1])
            pts = corners @ state.rotation_world_to_body + state.center_world
            r = dict(case=case, frame_id=fid, nominal_time=fid*row["h5_dt"],
                     source="conservative_rotated_body_box_not_deformed_surface")
            for i, (axis, faces) in enumerate(zip("xyz", (grid.x_faces,grid.y_faces,grid.z_faces))):
                r[f"{axis}_lower_clearance_bound"] = float(pts[:,i].min()-faces[0])
                r[f"{axis}_upper_clearance_bound"] = float(faces[-1]-pts[:,i].max())
            envelope.append(r)
    pd.DataFrame(summaries).to_csv(out/"case_setup_summary.csv",index=False)
    pd.DataFrame(cycles).to_csv(out/"cycle_metrics.csv",index=False)
    pd.DataFrame(envelope).to_csv(out/"conservative_body_envelope.csv",index=False)
    (out/"input_provenance.json").write_text(json.dumps(inputs,indent=2))
    print(pd.DataFrame(summaries).drop(columns=[c for c in summaries[0] if "intervals" in c]).to_string(index=False), flush=True)


def weighted_quantiles(values, weights, probs=(.5,.95,.99)):
    good = np.isfinite(values) & np.isfinite(weights) & (weights>0)
    v,w = values[good],weights[good]
    if not len(v):
        return np.full(len(probs),np.nan)
    order = np.argsort(v)
    return np.interp(probs,(np.cumsum(w[order])-.5*w[order])/sum(w),v[order])


def tangential_traction(gradient, normal, nu):
    traction = nu * np.einsum("nij,nj->ni",gradient+gradient.transpose(0,2,1),normal)
    return traction - np.einsum("ni,ni->n",traction,normal)[:,None]*normal


def surface_frame(case, d, path, grid, re_value):
    import h5py
    from stingray_pp.h5_diagnostics.io import IndexBox, read_cell_field, read_mac_velocity
    from stingray_pp.h5_diagnostics.features import body_box_world_bounds
    from stingray_pp.h5_diagnostics.calculus import mac_gradient_tensor_at_centers
    from stingray_pp.surface_loading import extract_surface_mesh

    fid = int(re.search(r"V(\d+)",path.name)[1])
    pose = read_rigid_restart(d/"RESTART_RIGID"/f"RIGID{fid:08d}_POSITION.DAT").to_pose()
    target = IndexBox(*grid.bounds_to_indices(body_box_world_bounds(BODY_BOUNDS,pose)))
    with h5py.File(path,"r") as h:
        for halo in (6,14,30):
            box = target.expanded(halo,grid)
            x,y,z = grid.x[box.i0:box.i1],grid.y[box.j0:box.j1],grid.z[box.k0:box.k1]
            psi = read_cell_field(h,"PSI",box,grid)
            mesh = extract_surface_mesh(psi,x,y,z)
            if mesh.closed:
                break
        if not mesh.closed:
            raise ValueError(f"Open surface: {case} frame {fid}")
        t = float(np.asarray(h["T"])[0])
        dt = float(np.asarray(h["DT"])[0])
        u,v,w = read_mac_velocity(h,box,grid)
    g = mac_gradient_tensor_at_centers(u,v,w,x,grid.x_faces[box.i0:box.i1+1],y,grid.y_faces[box.j0:box.j1],z,grid.z_faces[box.k0:box.k1])
    del u,v,w
    pts,normals,area = mesh.triangle_centroids,mesh.outward_normals,mesh.triangle_areas
    cellwidth = widths_at(grid,pts)
    # Width of the local Cartesian cell projected onto its surface normal.
    hn = np.sum(np.abs(normals)*cellwidth,axis=1)
    hmin = cellwidth.min(axis=1)
    nu = 1/re_value
    result = []
    common = dict(case=case,frame_id=fid,time=t,base_cycle=t*FREQUENCY,saved_dt=dt,
                  surface_closed=True,triangles=len(area),surface_area=float(sum(area)),
                  stress_method="offset_viscous_traction_screen_not_wall_extrapolation",
                  legacy_frequency_after_reported_onset=bool(case=="freq_v2" and t>=1.39))
    for i,axis in enumerate("xyz"):
        faces = (grid.x_faces,grid.y_faces,grid.z_faces)[i]
        common[axis+"_lower_clearance"] = float(mesh.vertices[:,i].min()-faces[0])
        common[axis+"_upper_clearance"] = float(faces[-1]-mesh.vertices[:,i].max())
        common["d"+axis+"_surface_max"] = float(cellwidth[:,i].max())
        common["d"+axis+"_surface_p95"] = float(weighted_quantiles(cellwidth[:,i],area,[.95])[0])
        common[axis+"_area_outside_fine_fraction"] = float(sum(area[cellwidth[:,i] > np.min(np.diff(faces))*1.01])/sum(area))
    for offset in (1.,1.5,2.):
        sample = pts + (offset*hmin)[:,None]*normals
        tensor = np.empty((len(pts),3,3))
        for i,a in enumerate("uvw"):
            for j,b in enumerate("xyz"):
                tensor[:,i,j] = RegularGridInterpolator((x,y,z),g[a+b],bounds_error=False,fill_value=np.nan)(sample)
        ps = RegularGridInterpolator((x,y,z),psi,bounds_error=False,fill_value=np.nan)(sample)
        good = (ps>0)&np.all(np.isfinite(tensor),axis=(1,2))
        tau = np.linalg.norm(tangential_traction(tensor,normals,nu),axis=1)
        tau[~good]=np.nan
        utau = np.sqrt(tau)
        r = dict(common,offset_min_cells=offset,valid_area_fraction=float(sum(area[good])/sum(area)))
        quantities = {"tau_kinematic":tau,"utau":utau,"offset_plus":offset*hmin*utau/nu,"normal_cell_plus":hn*utau/nu}
        for i,axis in enumerate("xyz"):
            quantities["d"+axis+"_plus"] = cellwidth[:,i]*utau/nu
        for key,value in quantities.items():
            for label,val in zip(("p50","p95","p99"),weighted_quantiles(value,area)):
                r[key+"_"+label]=float(val)
        result.append(r)
    return result


def surface_audit(root,out,case_filter,explicit_frames):
    import h5py
    rows=[]
    for case in case_filter:
        d=root/case
        p=parameter_sections(d/"PARAM.IN")
        grid=read_grid_in(d/"GRID.IN",tuple(map(int,section(p,"NX")[:3])))
        available=sorted((d/"DATA").glob("V*.H5"))
        if not available:
            raise ValueError(f"No saved fields for {case}")
        # Read actual H5 times, never infer the phase from filenames.
        frame_times=[]
        for path in available:
            with h5py.File(path,"r") as h:
                if (h["U"].shape[2]-1,h["U"].shape[1],h["U"].shape[0]) != grid.shape:
                    raise ValueError(f"PARAM grid does not match H5 U shape: {path}")
                frame_times.append(float(np.asarray(h["T"])[0]))
        if explicit_frames:
            ids=set(explicit_frames)
            selected=[p for p in available if int(re.search(r"V(\d+)",p.name)[1]) in ids]
            if len(selected)!=len(ids):
                raise ValueError("Requested frame missing")
        else:
            targets=np.array([2,2.25,2.5,2.75,5,5.25,5.5,5.75])/FREQUENCY
            chosen={int(np.argmin(np.abs(np.array(frame_times)-t))) for t in targets if t<=max(frame_times)}
            chosen.add(len(available)-1)
            selected=[available[i] for i in sorted(chosen)]
        for path in selected:
            start=time.monotonic()
            print(f"START {case} {path.name}",flush=True)
            rows.extend(surface_frame(case,d,path,grid,section(p,"RE,")[0]))
            pd.DataFrame(rows).to_csv(out/"surface_resolution.partial.csv",index=False)
            print(f"DONE {case} {path.name}: {time.monotonic()-start:.1f}s",flush=True)
    pd.DataFrame(rows).to_csv(out/"surface_resolution.csv",index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-root",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--surface",action="store_true")
    p.add_argument("--cases",nargs="+",default=list(CASES),choices=CASES)
    p.add_argument("--frames",nargs="+",type=int)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    if a.surface:
        surface_audit(a.case_root,a.output_dir,a.cases,a.frames)
    else:
        metadata_audit(a.case_root,a.output_dir)


if __name__=="__main__":
    main()

#!/usr/bin/env python3
"""Reconstruct the deformed material surface at every archived rigid pose.

This uses the repository's source-faithful gait law and nominal rigid output
clock. Compare its bounds with the independent H5 PSI-surface survey before
using it for clearance decisions. It is not a corrected-run prediction.
"""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from stingray_pp.gait_kinematics import read_fortran_ucd, gait_displacement_velocity
from stingray_pp.h5_diagnostics.grid import read_grid_in
from stingray_pp.h5_diagnostics.rigid import read_rigid_restart
from audit_simulation_setup import CASES, FREQUENCY, parameter_sections, section, widths_at


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case-root",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    common_par=parameter_sections(a.case_root/"amp/PARAM.IN")
    common_grid=read_grid_in(a.case_root/"amp/GRID.IN",tuple(map(int,section(common_par,"NX")[:3])))
    for case in CASES:
        d=a.case_root/case
        par=parameter_sections(d/"PARAM.IN")
        ibm=parameter_sections(d/"PARAM_IBM.IN")
        grid=read_grid_in(d/"GRID.IN",tuple(map(int,section(par,"NX")[:3])))
        mesh=read_fortran_ucd(d/"geom/fish.UCD")
        initial=read_rigid_restart(d/"RESTART_RIGID/RIGID00000000_POSITION.DAT")
        initial_vertices=mesh.vertices+np.array(section(ibm,"X_INI"))
        body=initial_vertices-initial.center_world
        mode=int(section(ibm,"IPBC")[2])
        for path in sorted((d/"RESTART_RIGID").glob("RIGID*_POSITION.DAT")):
            fid=int(re.search(r"RIGID(\d+)",path.name)[1])
            t=fid*section(par,"NT,")[3]
            state=read_rigid_restart(path)
            disp,_=gait_displacement_velocity(mesh.relative_vertices[:,0],mesh.relative_vertices[:,2],t,swim_mode=mode,half_width=mesh.half_width,settled=False)
            deformed=body.copy()
            deformed[:,1]+=disp
            world=deformed@state.rotation_world_to_body+state.center_world
            tri=world[mesh.faces]
            area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
            local=widths_at(grid,tri.mean(axis=1))
            common_local=widths_at(common_grid,tri.mean(axis=1))
            r=dict(case=case,frame_id=fid,nominal_time=t,base_cycle=t*FREQUENCY,
                   source="gait_reconstruction_with_full_rigid_matrix")
            for i,(axis,faces) in enumerate(zip("xyz",(grid.x_faces,grid.y_faces,grid.z_faces))):
                r[axis+"_lower_clearance"]=float(world[:,i].min()-faces[0])
                r[axis+"_upper_clearance"]=float(faces[-1]-world[:,i].max())
                r[axis+"_area_outside_fine_fraction"]=float(sum(area[local[:,i]>np.min(np.diff(faces))*1.01])/sum(area))
                common_faces=(common_grid.x_faces,common_grid.y_faces,common_grid.z_faces)[i]
                r["common_amp_grid_"+axis+"_area_outside_fine_fraction"]=float(sum(area[common_local[:,i]>np.min(np.diff(common_faces))*1.01])/sum(area))
            rows.append(r)
    df=pd.DataFrame(rows)
    df.to_csv(a.output_dir/"reconstructed_surface_envelope.csv",index=False)
    surface_path=a.output_dir/"surface_resolution.csv"
    if not surface_path.exists():
        surface_path=a.output_dir/"surface_resolution.partial.csv"
    if surface_path.exists():
        observed=pd.read_csv(surface_path).drop_duplicates(["case","frame_id"])
        merged=df.merge(observed,on=["case","frame_id"],suffixes=("_reconstructed","_psi"))
        checks=[]
        for axis in "xyz":
            for side in ("lower","upper"):
                key=axis+"_"+side+"_clearance"
                checks.append(pd.DataFrame(dict(case=merged.case,frame_id=merged.frame_id,quantity=key,
                                               absolute_difference=np.abs(merged[key+"_reconstructed"]-merged[key+"_psi"]))))
        check=pd.concat(checks)
        check.to_csv(a.output_dir/"reconstruction_vs_psi_bounds.csv",index=False)
        print(check.groupby("case").absolute_difference.agg(["median","max"]).to_string())
    for limit in (5,6,100):
        chosen=df[df.base_cycle<=limit+1e-7]
        print("\nEnvelope through base period",limit)
        print(chosen.groupby("case").agg(x_lower_clearance=("x_lower_clearance","min"),x_upper_clearance=("x_upper_clearance","min"),y_area_outside_fine_fraction=("y_area_outside_fine_fraction","max"),z_area_outside_fine_fraction=("z_area_outside_fine_fraction","max"),common_amp_grid_z_area_outside_fine_fraction=("common_amp_grid_z_area_outside_fine_fraction","max")).to_string())


if __name__=="__main__":
    main()

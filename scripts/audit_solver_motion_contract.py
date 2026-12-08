#!/usr/bin/env python3
"""Read-only source checks for prescribed ramp and coupling rotation advance.

These algebraic reproductions are evidence for a runtime verification test;
they do not execute the coupled flow solver or modify its source.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--solver-root",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    node=(a.solver_root/"FDM_102_IBM_NODE.F90").read_text()
    geo=(a.solver_root/"FDM_101_IBM_GEO.F90").read_text()
    ibm=(a.solver_root/"FDM_100_IBM.F90").read_text()
    assert "START_FRAC_DER = (2.D0*T_START*T*(T_START - T)) / ((T_START**2) - (2.D0*T_START*T) + (2.D0*(T**2)))" in node
    assert "CALL IBM_GEO_GET_MATX(DT)" in geo
    rows=[]
    ramp_time=.02
    for t in np.linspace(.001,.019,19):
        denom=ramp_time**2-2*ramp_time*t+2*t*t
        numer=2*ramp_time*t*(ramp_time-t)
        rows.append(dict(time=t,ramp=t*t/denom,active_derivative=numer/denom,
                         analytic_derivative=numer/denom**2,missing_factor=1/denom))
    pd.DataFrame(rows).to_csv(a.output_dir/"startup_ramp_derivative_check.csv",index=False)
    # Reproduce the exact signed row update in IBM_GEO_GET_MATX for constant
    # body-frame yaw. Each coupling evaluation advances the CURRENT matrix.
    rot=[]
    for evaluations in (1,2,3):
        r=np.eye(3)
        dt=1e-4
        omega=.2
        for _ in range(evaluations):
            old=r.copy()
            r[0]=old[0]-omega*dt*old[2]
            r[2]=old[2]+omega*dt*old[0]
        heading=np.arctan2(r[2,0],r[0,0])
        rot.append(dict(geometry_evaluations=evaluations,dt=dt,omega=omega,
                        angle_advanced=float(heading),angle_over_expected=float(heading/(dt*omega))))
    pd.DataFrame(rot).to_csv(a.output_dir/"coupling_rotation_algebra_check.csv",index=False)
    commit=subprocess.check_output(["git","-C",str(a.solver_root),"rev-parse","HEAD"],text=True).strip()
    details=dict(solver_root=str(a.solver_root),commit=commit,
                 source_tokens_verified=True,rot_matx_old_occurrences=ibm.count("ROT_MATX_OLD"),
                 method="source-checked algebra, not a coupled-solver runtime test",
                 fixes_present=["ac4dabd","743f2e3"],
                 runtime_checks_required=["surface position derivative versus enforced material-point velocity during ramp",
                                          "one physical time step advances orientation once, independent of coupling iteration count"])
    (a.output_dir/"solver_motion_contract.json").write_text(json.dumps(details,indent=2))
    print(pd.DataFrame(rows).iloc[[9]].to_string(index=False))
    print(pd.DataFrame(rot).to_string(index=False))


if __name__=="__main__":
    main()

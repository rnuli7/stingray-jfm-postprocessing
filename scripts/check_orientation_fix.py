#!/usr/bin/env python3
"""Compile actual fish rotation/FSI routines in a small no-flow test harness.

This is a local compiled unit check, not an MPI flow simulation. The originals
and fixed routines come from the supplied checkout; that checkout is read only.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from apply_orientation_fix import fix_sources,routine
from summarize_rotation_smoke import analyze


ROOT=Path(__file__).resolve().parents[1]
MODULE="""MODULE IBM_MODULE
IMPLICIT NONE
INTEGER, PARAMETER :: NRIGID=1
INTEGER :: FSI(1), IBODY_MENU
REAL*8 :: ROT_MATX(3,3,1),ROT_MATX_OLD(3,3,1),ROT_MATX_S(3,3)
REAL*8 :: UC(1),VC(1),WC(1),XC(1),YC(1),ZC(1),AXC(1),AYC(1),AZC(1)
REAL*8 :: OMGX(1),OMGY(1),OMGZ(1),AAXC(1),AAYC(1),AAZC(1)
REAL*8 :: UC_OLD(1),VC_OLD(1),WC_OLD(1),XC_OLD(1),YC_OLD(1),ZC_OLD(1)
REAL*8 :: AXC_OLD(1),AYC_OLD(1),AZC_OLD(1),OMGX_OLD(1),OMGY_OLD(1),OMGZ_OLD(1)
REAL*8 :: AAXC_OLD(1),AAYC_OLD(1),AAZC_OLD(1)
REAL*8 :: UC_S,VC_S,WC_S,XC_S,YC_S,ZC_S,AXC_S,AYC_S,AZC_S
REAL*8 :: OMGX_S,OMGY_S,OMGZ_S,AAXC_S,AAYC_S,AAZC_S
END MODULE
"""
DRIVER="""PROGRAM CHECK_ORIENTATION
USE IBM_MODULE
IMPLICIT NONE
INTEGER :: N,K,VISITS,I
CHARACTER(32) :: ARG
REAL*8 :: DT,T,INITIAL(3,3),PRESCRIBED_EXPECTED(3,3),INITIAL_GAP
LOGICAL :: VARY
CALL GET_COMMAND_ARGUMENT(1,ARG);READ(ARG,*) VISITS
CALL GET_COMMAND_ARGUMENT(2,ARG);READ(ARG,*) DT
CALL GET_COMMAND_ARGUMENT(3,ARG);READ(ARG,*) VARY
FSI=1
UC=-1.2D0;VC=0.D0;WC=-.4D0
XC=2.D0;YC=1.D0;ZC=2.D0
AXC=0.D0;AYC=0.D0;AZC=0.D0
OMGX=0.D0;OMGY=.2D0;OMGZ=0.D0
AAXC=0.D0;AAYC=0.D0;AAZC=0.D0
! Non-identity orientation: rotation about two different axes.
ROT_MATX(1,:,1)=(/COS(.6D0),SIN(.6D0)*SIN(.2D0),-SIN(.6D0)*COS(.2D0)/)
ROT_MATX(2,:,1)=(/0.D0,COS(.2D0),SIN(.2D0)/)
ROT_MATX(3,:,1)=(/SIN(.6D0),-COS(.6D0)*SIN(.2D0),COS(.6D0)*COS(.2D0)/)
INITIAL=ROT_MATX(:,:,1)
! Geometry initialization must not read an uninitialized old-step rotation.
ROT_MATX_OLD=-999.D0
CALL LOAD_GEOMETRY_STATE
CALL IBM_GEO_COMBINE_MOTION(DT)
INITIAL_GAP=MAXVAL(ABS(ROT_MATX(:,:,1)-INITIAL))
OPEN(UNIT=91,FILE='initialization_gap.txt',STATUS='NEW')
WRITE(91,*) INITIAL_GAP
CLOSE(91)
DO N=1,25
 T=N*DT
 CALL IBM_COUPLING_RECORD_OLD_VALUE
 CALL ROTATION_SMOKE_LOG(N,1,T,DT,0,0,0)
 DO K=1,VISITS
  AAYC=0.D0
  IF (VARY) AAYC=.1D0*(VISITS-K)
  IBODY_MENU=0
  CALL IBM_FSI_INTEGRATION(DT,0,0)
  IF (IBODY_MENU.NE.0) STOP 'FSI integration changed caller body selection'
  CALL ROTATION_SMOKE_LOG(N,1,T,DT,K,1,0)
  CALL LOAD_GEOMETRY_STATE
  CALL IBM_GEO_COMBINE_MOTION(DT)
  CALL ROTATION_SMOKE_LOG(N,1,T,DT,K,2,0)
 ENDDO
 CALL ROTATION_SMOKE_LOG(N,1,T,DT,VISITS,3,0)
ENDDO
! Prescribed/non-FSI geometry path must retain the old behaviour.
FSI=0
ROT_MATX(:,:,1)=INITIAL
ROT_MATX_OLD=-999.D0
OMGX=0.D0;OMGY=.2D0;OMGZ=0.D0
PRESCRIBED_EXPECTED=INITIAL
PRESCRIBED_EXPECTED(1,:)=INITIAL(1,:)-.2D0*DT*INITIAL(3,:)
PRESCRIBED_EXPECTED(3,:)=INITIAL(3,:)+.2D0*DT*INITIAL(1,:)
CALL LOAD_GEOMETRY_STATE
CALL IBM_GEO_COMBINE_MOTION(DT)
IF (MAXVAL(ABS(ROT_MATX(:,:,1)-PRESCRIBED_EXPECTED)).GT.1.D-14) STOP 'Prescribed path changed'
CONTAINS
SUBROUTINE LOAD_GEOMETRY_STATE
 IBODY_MENU=1
 ROT_MATX_S=ROT_MATX(:,:,1)
 UC_S=UC(1);VC_S=VC(1);WC_S=WC(1)
 XC_S=XC(1);YC_S=YC(1);ZC_S=ZC(1)
 AXC_S=AXC(1);AYC_S=AYC(1);AZC_S=AZC(1)
 OMGX_S=OMGX(1);OMGY_S=OMGY(1);OMGZ_S=OMGZ(1)
 AAXC_S=AAXC(1);AAYC_S=AAYC(1);AAZC_S=AAZC(1)
END SUBROUTINE
END PROGRAM
"""


def check(solver,out,compiler):
    out.mkdir(parents=True,exist_ok=True)
    ibm=(solver/"FDM_100_IBM.F90").read_text()
    geo=(solver/"FDM_101_IBM_GEO.F90").read_text()
    fixed_ibm,fixed_geo=fix_sources(ibm,geo)
    was_fixed=(ibm==fixed_ibm and geo==fixed_geo)
    diff="".join("".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                       fromfile="a/"+name,tofile="b/"+name))
                 for name,old,new in [("FDM_100_IBM.F90",ibm,fixed_ibm),("FDM_101_IBM_GEO.F90",geo,fixed_geo)])
    if diff:
        (out/"orientation_trial_from_old.patch").write_text(diff)
    results=[]
    variants=[("fixed",fixed_ibm,fixed_geo)] if was_fixed else [("original",ibm,geo),("fixed",fixed_ibm,fixed_geo)]
    matrices={}
    for label,source_ibm,source_geo in variants:
        build=out/(label+"_build");build.mkdir(exist_ok=True)
        native="\n\n".join([routine(source_ibm,n)[2] for n in ("IBM_COUPLING_RECORD_OLD_VALUE","IBM_FSI_INTEGRATION")]+
                             [routine(source_geo,n)[2] for n in ("IBM_GEO_COMBINE_MOTION","IBM_GEO_GET_MATX")])
        (build/"module.f90").write_text(MODULE)
        (build/"native.f90").write_text(native+"\n")
        (build/"driver.f90").write_text(DRIVER)
        command=[compiler,"-O0","-fcheck=all","-ffree-line-length-none","module.f90","native.f90",
                 str(ROOT/"hpc/rotation_smoke/rotation_smoke_log.f90"),"driver.f90","-o","check"]
        compiled=subprocess.run(command,cwd=build,text=True,capture_output=True)
        (build/"compiler.log").write_text(compiled.stdout+compiled.stderr)
        compiled.check_returncode()
        cases=[(1,1e-4,False),(3,1e-4,False)] if label=="original" else [(1,1e-4,False),(2,1e-4,False),(3,1e-4,False),(3,5e-5,False),(3,1e-4,True)]
        for visits,dt,vary in cases:
            folder=out/f"{label}_visits{visits}_dt{dt:g}_vary{int(vary)}"
            folder.mkdir()
            subprocess.run([str((build/"check").resolve()),str(visits),str(dt),"T" if vary else "F"],cwd=folder,check=True,capture_output=True,text=True)
            summary,steps=analyze(folder/"ROTATION_SMOKE.csv",25)
            init_gap=float((folder/"initialization_gap.txt").read_text())
            summary["initialization_matrix_max_change"]=init_gap
            (folder/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
            gain=summary["step_fit_body_assumed"]["gain"]
            if label=="fixed":
                assert abs(gain-1)<1e-6,(label,visits,dt,vary,gain)
                assert summary["geometry_to_saved_angle_max_rad"]<1e-12
                assert init_gap==0.
            else:
                assert abs(gain-visits)<1e-5
            rows=[]
            import csv
            with (folder/"ROTATION_SMOKE.csv").open() as stream:
                rows=list(csv.DictReader(stream))
            final=rows[-1]
            key=(label,dt)
            matrix=[float(final[f"r{i}{j}"]) for i in range(1,4) for j in range(1,4)]
            if label=="fixed" and key in matrices:
                assert max(abs(a-b) for a,b in zip(matrix,matrices[key]))<1e-14
            matrices[key]=matrix
            results.append(dict(variant=label,coupling_visits=visits,dt=dt,vary_trial_acceleration=vary,
                                step_rotation_gain=gain,translation_gain=summary["translation_fit"]["gain"],
                                initialization_matrix_max_change=init_gap,
                                geometry_saved_gap=summary["geometry_to_saved_angle_max_rad"]))
            print(label,visits,dt,"vary" if vary else "constant",f"gain={gain:.10f}",flush=True)
    report=dict(status="PASS",method="compiled actual extracted FSI/rotation routines; no flow solver run",
                solver_root=str(solver.resolve()),compiler=compiler,
                source_sha256={"FDM_100_IBM.F90":hashlib.sha256(ibm.encode()).hexdigest(),
                               "FDM_101_IBM_GEO.F90":hashlib.sha256(geo.encode()).hexdigest()},results=results)
    (out/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver-root",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--compiler",default=shutil.which("gfortran") or "gfortran")
    a=p.parse_args()
    check(a.solver_root,a.output_dir,a.compiler)


if __name__=="__main__":
    main()

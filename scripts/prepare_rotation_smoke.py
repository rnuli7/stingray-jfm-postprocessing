#!/usr/bin/env python3
"""Prepare one isolated 25-step restart check; never build, submit, or connect.

Run this on the machine holding the WORKING solver build and complete restart.
The source/build copy preserves existing compiler-compatible objects. Only
logging and suppression of full-field output are added to the diagnostic copy.
--orientation-fix also adds the production orientation correction to that copy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


PACKAGE = Path(__file__).resolve().parents[1] / "hpc/rotation_smoke"


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Source anchor must occur exactly once: {before[:90]!r}")
    return text.replace(before, after, 1)


def instrument_solver(text):
    start = text.index("SUBROUTINE FLUID_SOLID_TWO_WAY_COUPLING(")
    stop = re.search(r"(?im)^SUBROUTINE ", text[start+12:])
    end = start+12+stop.start() if stop else len(text)
    block = text[start:end]
    anchor = "                               PSI,PSI_OLD,P,P_OLD)"
    block = replace_once(block, anchor, anchor+"\n\nCALL ROTATION_SMOKE_LOG(N,NSTART,T,DT,0,0,MYID)")
    anchor = "        CALL IBM_GEO_UPDATE(ksp,pc,A,x,b, &"
    block = replace_once(block, anchor, "        CALL ROTATION_SMOKE_LOG(N,NSTART,T,DT,INSC,1,MYID)\n"+anchor)
    anchor = "        TIME_IBM_GEO_UPDATE = TIME_IBM_GEO_UPDATE + (MPI_WTIME() - STARTTIME7)"
    block = replace_once(block, anchor, "        CALL ROTATION_SMOKE_LOG(N,NSTART,T,DT,INSC,2,MYID)\n"+anchor)
    anchor = "ENDDO\n\n! Record old value for shell/filament solvers and diffused IB method."
    block = replace_once(block, anchor, "ENDDO\n\nCALL ROTATION_SMOKE_LOG(N,NSTART,T,DT,INSC,3,MYID)\n\n"+anchor.split("\n\n",1)[1])
    return text[:start]+block+text[end:]


def suppress_field_output(text):
    # IO_OUTPUT_T owns NOUT advancement. Keep IO_OUTPUT's normal time test
    # and this clock update even when expensive field writes are disabled.
    start=text.index("SUBROUTINE IO_OUTPUT_T(")
    stop=re.search(r"(?im)^SUBROUTINE ",text[start+12:])
    end=start+12+stop.start() if stop else len(text)
    block=text[start:end]
    anchor="FNFULL = NOUT*NOUTSKIP"
    block=replace_once(block,anchor,
                       "! Diagnostic only: skip field writes but preserve the next-output clock.\n"
                       "NOUT = NOUT + 1\nRETURN\n\n"+anchor)
    return text[:start]+block+text[end:]


def sections(text):
    result={}
    key=None
    for index,line in enumerate(text.splitlines()):
        if line.lstrip().startswith("#"):
            key=line.lstrip()[1:].strip()
        elif key is not None and line.strip():
            numbers=re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[dDeE][+-]?\d+)?",line)
            result[key]=(index,[float(v.replace("D","e").replace("d","e")) for v in numbers])
            key=None
    return result


def section(values, prefix):
    return next(v for k,v in values.items() if k.startswith(prefix))


def prepare(solver,case,out,steps,orientation_fix=False):
    solver,case,out=solver.resolve(),case.resolve(),out.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if out.is_relative_to(solver) or out.is_relative_to(case):
        raise ValueError("Output must be outside the source solver/restart directories")
    source={name:(solver/name).read_text() for name in ("FDM_000_MAIN.F90","FDM_001_SOLVER.F90","FDM_050_IO.F90","FDM_100_IBM.F90")}
    orientation_applied=False
    orientation_changed_source=False
    patched_geo=None
    if orientation_fix or "ORIENTATION_TRIAL_FROM_OLD_V1" in source["FDM_100_IBM.F90"]:
        from apply_orientation_fix import fix_sources
        source["FDM_101_IBM_GEO.F90"]=(solver/"FDM_101_IBM_GEO.F90").read_text()
        patched_ibm,patched_geo=fix_sources(source["FDM_100_IBM.F90"],source["FDM_101_IBM_GEO.F90"])
        orientation_applied=True
        orientation_changed_source=(patched_ibm!=source["FDM_100_IBM.F90"] or patched_geo!=source["FDM_101_IBM_GEO.F90"])
    else:
        patched_ibm=source["FDM_100_IBM.F90"]
    if "ROTATION_SMOKE_LOG" in source["FDM_100_IBM.F90"]:
        raise ValueError("Use an uninstrumented working solver build")
    patched_solver=instrument_solver(source["FDM_001_SOLVER.F90"])
    patched_io=suppress_field_output(source["FDM_050_IO.F90"])
    param=(case/"PARAM.IN").read_text()
    p=sections(param)
    shape=section(p,"NX")[1]
    nx,ny,nz,npx,npy,npz=map(int,shape[:6])
    if any(n % count for n,count in zip((nx,ny,nz),(npx,npy,npz))):
        raise ValueError("Grid dimensions are not divisible by MPI decomposition")
    if int(section(p,"IINPUT")[1][0])!=2 or int(section(p,"IINPUT")[1][2])!=1:
        raise ValueError("Use a working IINPUT=2, ISOLVER=1 frequency restart")
    if int(section(p,"NT,")[1][1])!=2 or int(section(p,"SPLINE")[1][1])!=0:
        raise ValueError("This small check supports time-based output and no relocation")
    if int(section(p,"THETAFLAG")[1][0]) or int(section(p,"IPARTICLE")[1][0]):
        raise ValueError("This check expects no temperature/particle subsystem")
    ibm=sections((case/"PARAM_IBM.IN").read_text())
    if section(ibm,"NRIGID")[1][0]!=1 or section(ibm,"NFLEX")[1][0]!=0 or section(ibm,"IPBC")[1][2]!=4:
        raise ValueError("Use the single-body frequency (swim mode 4), no-flexible-body case")
    coupling=sections((case/"PARAM_IBM_SC.IN").read_text())
    if int(section(coupling,"NSC")[1][0])<2:
        raise ValueError("Use the usual NSC>=2 settings so accumulation is observable")
    marker=(case/"MID/TIME.MID").read_text()
    tokens=marker.split()
    if len(tokens)!=2:
        raise ValueError("MID/TIME.MID must contain iteration and saved frame ID")
    frame=int(tokens[1]); tag=f"{frame:08d}"
    restart_paths=[Path(f"DATA/V{tag}.H5"),Path(f"RESTART_RIGID/RIGID{tag}.H5"),
                   Path(f"RESTART_RIGID/RIGID{tag}_POSITION.DAT"),Path(f"RESTART_COMPLEX/COMPLEX{tag}_TRI.DAT")]
    for name in [Path("GRID.IN"),Path("geom/fish.UCD"),*restart_paths]:
        if not (case/name).is_file():
            raise FileNotFoundError(f"Complete restart input missing: {case/name}")
    for name in restart_paths[:3]:
        if not (case/name).stat().st_size:
            raise ValueError(f"Empty restart input: {case/name}")

    # Validate all inputs and source anchors before creating the new tree.
    out.mkdir(parents=True)
    build=out/"solver"
    def ignored(directory,names):
        return [name for name in names if name in {".git","__pycache__",".DS_Store","DATA","MID","INSTANTANEOUS","TIME_SERIES","STATS"}
                or name.startswith("RESTART_")]
    shutil.copytree(solver,build,ignore=ignored)
    (build/"FDM_001_SOLVER.F90").write_text(patched_solver)
    (build/"FDM_050_IO.F90").write_text(patched_io)
    (build/"FDM_100_IBM.F90").write_text(patched_ibm+"\n"+(PACKAGE/"rotation_smoke_log.f90").read_text())
    if patched_geo is not None:
        (build/"FDM_101_IBM_GEO.F90").write_text(patched_geo)
    run=out/"run"
    run.mkdir()
    for file in case.glob("*.IN"):
        shutil.copy2(file,run/file.name)
    shutil.copy2(case/"GRID.IN",run/"GRID.IN")
    shutil.copytree(case/"geom",run/"geom")
    for name in ("MID","DATA","RESTART_RIGID","RESTART_COMPLEX","RESTART_FILAMENT","RESTART_SHELL","RESTART_DIFFUSED_IB","FILAMENT","STATS","INSTANTANEOUS","TIME_SERIES"):
        (run/name).mkdir(exist_ok=True)
    (run/"MID/TIME.MID").write_text(marker)
    # Link individual read inputs only. Output folders and marker are private;
    # diagnostic IO_OUTPUT_T suppresses writes while advancing NOUT normally.
    for name in restart_paths:
        (run/name).symlink_to(case/name)
    lines=param.splitlines()
    index,values=section(p,"NT,")
    values[0]=steps
    values[-1]=1.e9 # NT, not inherited TMAX, limits the test to exactly steps.
    lines[index]=f"{steps}, {int(values[1])}, {int(values[2])}, {values[3]:.17g}, {values[4]:.17g}, 1.D9"
    (run/"PARAM.IN").write_text("\n".join(lines)+"\n")
    try:
        commit=subprocess.check_output(["git","-C",str(solver),"rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except subprocess.CalledProcessError:
        commit="not_available"
    manifest=dict(diagnostic_version=3,source_solver=str(solver),source_case=str(case),source_commit=commit,steps=steps,frame_id=frame,
                  mpi_ranks=npx*npy*npz,grid=[nx,ny,nz],decomposition=[npx,npy,npz],
                  orientation_fix=orientation_applied,orientation_fix_id="ORIENTATION_TRIAL_FROM_OLD_V1" if orientation_applied else None,
                  orientation_fix_changed_source=orientation_changed_source,
                  unchanged_physics=not orientation_changed_source,full_field_output=False,output_clock_preserved=True,
                  original_source_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in source.items()},
                  original_param_sha256=hashlib.sha256(param.encode()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    shutil.copy2(Path(__file__).with_name("summarize_rotation_smoke.py"),out/"summarize_rotation_smoke.py")
    batch=(PACKAGE/"run_rotation_smoke.pbs.in").read_text()
    batch=batch.replace("@NODES@",str((npx*npy*npz+191)//192)).replace("@RANKS@",str(npx*npy*npz))
    (out/"run_rotation_smoke.pbs").write_text(batch)
    print(f"Prepared {out}\nRestart frame {frame}; {steps} steps; {npx*npy*npz} MPI ranks.")
    print(f"Build in {build} with your usual working compiler/modules, then submit from {out}.")
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver-root",type=Path)
    p.add_argument("--case-dir",type=Path,help="Existing complete working frequency restart case")
    p.add_argument("--from-test",type=Path,help="Reuse the original solver path and frozen restart inputs from a previous prepared test")
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--steps",type=int,default=25)
    p.add_argument("--orientation-fix",action="store_true",help="Apply the old-step-reference orientation correction to the diagnostic source copy")
    a=p.parse_args()
    if not 5<=a.steps<=100:
        p.error("Use 5--100 steps for this screening run")
    if a.from_test:
        if a.solver_root is not None or a.case_dir is not None:
            p.error("Use either --from-test or --solver-root/--case-dir")
        previous=json.loads((a.from_test/"manifest.json").read_text())
        a.solver_root=Path(previous["source_solver"])
        a.case_dir=a.from_test/"run"
    elif a.solver_root is None or a.case_dir is None:
        p.error("Specify --from-test or both --solver-root and --case-dir")
    prepare(a.solver_root,a.case_dir,a.output_dir,a.steps,a.orientation_fix)


if __name__=="__main__":
    main()

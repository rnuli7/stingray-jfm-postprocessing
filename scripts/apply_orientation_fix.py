#!/usr/bin/env python3
"""Apply only the verified old-step-reference correction to a fish checkout.

Default: validate and print a unified diff. --apply writes the two source
files. Diagnostic logging/output changes are deliberately separate.
"""
from __future__ import annotations

import argparse
import difflib
from pathlib import Path
import re


MARKER="ORIENTATION_TRIAL_FROM_OLD_V1"


def routine(text,name):
    match=re.search(rf"(?im)^SUBROUTINE {name}\b",text)
    if not match:
        raise ValueError(f"Subroutine missing: {name}")
    end=re.search(r"(?im)^END(?: SUBROUTINE(?: \w+)?)?\s*$",text[match.start():])
    if not end:
        raise ValueError(f"Subroutine end missing: {name}")
    stop=match.start()+end.end()
    return match.start(),stop,text[match.start():stop]


def once(text,before,after):
    if text.count(before)!=1:
        raise ValueError(f"Source anchor must occur once: {before[:100]!r}")
    return text.replace(before,after,1)


def fix_sources(ibm,geo):
    if MARKER in ibm or MARKER in geo:
        # Be idempotent only for a complete fix; never accept a partial edit.
        if (ibm.count(MARKER)==1 and geo.count(MARKER)==2
            and "ROT_MATX_TEMP = ROT_MATX_OLD(:,:,IBODY_MENU)" in geo
            and "IF (FSI(IBODY_MENU).NE.1) CALL IBM_GEO_GET_MATX(DT)" in geo):
            return ibm,geo
        raise ValueError("Partial orientation correction found; inspect source")
    a,b,block=routine(ibm,"IBM_FSI_INTEGRATION")
    block=once(block,"INTEGER TWOD","INTEGER TWOD, IRIGID, ROT_MENU_SAVED")
    pos=re.search(r"(?im)^END\s*$",block).start()
    addition="""! ORIENTATION_TRIAL_FROM_OLD_V1
! Every coupling trial targets the same physical end time. Advance the free
! body's orientation from the frozen old-step state BEFORE placing geometry.
! Preserve the existing explicit angular update and its frame convention.
ROT_MENU_SAVED = IBODY_MENU
DO IRIGID = 1, NRIGID
    IF (FSI(IRIGID).EQ.1) THEN
        IBODY_MENU = IRIGID
        CALL IBM_GEO_GET_MATX(DT)
    ENDIF
ENDDO
IBODY_MENU = ROT_MENU_SAVED

"""
    ibm=ibm[:a]+block[:pos]+addition+block[pos:]+ibm[b:]
    a,b,block=routine(geo,"IBM_GEO_COMBINE_MOTION")
    block=once(block,"CALL IBM_GEO_GET_MATX(DT)",
               "! ORIENTATION_TRIAL_FROM_OLD_V1: free-body trials were advanced before geometry.\n"
               "! Geometry evaluation/commit must not advance a second physical timestep.\n"
               "! Keep the existing prescribed-body (FSI /= 1) path unchanged.\n"
               "IF (FSI(IBODY_MENU).NE.1) CALL IBM_GEO_GET_MATX(DT)")
    geo=geo[:a]+block+geo[b:]
    a,b,block=routine(geo,"IBM_GEO_GET_MATX")
    block=once(block,"ROT_MATX_TEMP = ROT_MATX(:,:,IBODY_MENU)",
               "! ORIENTATION_TRIAL_FROM_OLD_V1: each free-body trial starts from R_n.\n"
               "IF (FSI(IBODY_MENU).EQ.1) THEN\n"
               "    ROT_MATX_TEMP = ROT_MATX_OLD(:,:,IBODY_MENU)\n"
               "ELSE\n"
               "    ROT_MATX_TEMP = ROT_MATX(:,:,IBODY_MENU)\n"
               "ENDIF")
    geo=geo[:a]+block+geo[b:]
    return ibm,geo


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver-root",required=True,type=Path)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    paths=[a.solver_root/"FDM_100_IBM.F90",a.solver_root/"FDM_101_IBM_GEO.F90"]
    originals=[path.read_text() for path in paths]
    fixed=fix_sources(*originals)
    if list(fixed)==originals:
        print("Orientation correction is already present.")
        return
    for path,old,new in zip(paths,originals,fixed):
        print("".join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                                        fromfile="a/"+path.name,tofile="b/"+path.name)),end="")
    if a.apply:
        for path,new in zip(paths,fixed):
            path.write_text(new)
        print("Applied orientation correction to two source files. Rebuild before use.")


if __name__=="__main__":
    main()

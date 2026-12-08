"""Compile the logger against a tiny rigid-body stub and test real CSV output."""
from pathlib import Path
import csv
import importlib.util
import shutil
import subprocess
import tempfile
import unittest
import sys

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))


def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class RotationSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepare=load("prepare_rotation_smoke")
        cls.summary=load("summarize_rotation_smoke")

    def test_source_instrumentation_is_local_to_coupling(self):
        text=(ROOT/"tests/rotation_smoke_solver_fixture.txt").read_text()
        changed=self.prepare.instrument_solver(text)
        self.assertEqual(changed.count("CALL ROTATION_SMOKE_LOG"),4)
        self.assertEqual(changed.split("SUBROUTINE FLUID_SOLID_TWO_WAY_COUPLING")[0],
                         text.split("SUBROUTINE FLUID_SOLID_TWO_WAY_COUPLING")[0])
        self.assertTrue(changed.endswith("SUBROUTINE NEXT_ROUTINE\nEND\n"))
        with self.assertRaises(ValueError):
            self.prepare.instrument_solver(changed)

    def test_suppressed_field_output_preserves_time_clock(self):
        source="SUBROUTINE IO_OUTPUT_T(NOUT,NOUTSKIP)\nINTEGER NOUT,NOUTSKIP,FNFULL\nFNFULL = NOUT*NOUTSKIP\nNOUT = NOUT + 1\nEND\nSUBROUTINE NEXT\nEND\n"
        patched=self.prepare.suppress_field_output(source)
        self.assertIn("NOUT = NOUT + 1\nRETURN\n\nFNFULL",patched)
        self.assertTrue(patched.endswith("SUBROUTINE NEXT\nEND\n"))
        # Reproduce the output-clipped adaptive clock. Suppressing the entire
        # output call stalls NOUT at 148 and makes the next DT negative.
        def clock(advance):
            t=1.47;nout=148;values=[]
            for _ in range(25):
                remaining=nout*.01-t
                dt=remaining*(1+1e-5) if .0005>=remaining else (.5*remaining if .0005>=remaining/2 else (remaining/3 if .0005>=remaining/3 else .0005))
                t+=dt;values.append(dt)
                if advance and t/.01>=nout:
                    nout+=1
            return values
        self.assertLess(min(clock(False)),0)
        self.assertGreater(min(clock(True)),0)

    @unittest.skipUnless(shutil.which("gfortran"),"gfortran is needed for the logger integration test")
    def test_native_logger_distinguishes_one_and_three_advances(self):
        stub="""MODULE IBM_MODULE
IMPLICIT NONE
INTEGER :: NRIGID=1
REAL*8 :: ROT_MATX(3,3,1), ROT_MATX_S(3,3)
REAL*8 :: OMGX(1), OMGY(1), OMGZ(1), XC(1), YC(1), ZC(1), UC(1), VC(1), WC(1)
END MODULE
PROGRAM CHECK
USE IBM_MODULE
IMPLICIT NONE
INTEGER :: I,N,K,VISITS,IOS
CHARACTER(8) :: ARG
REAL*8 :: BEFORE(3,3),DT,T
CALL GET_COMMAND_ARGUMENT(1,ARG)
READ(ARG,*) VISITS
ROT_MATX=0.D0
DO I=1,3
 ROT_MATX(I,I,1)=1.D0
ENDDO
OMGX=0.D0; OMGY=.2D0; OMGZ=0.D0
XC=0.D0; YC=0.D0; ZC=0.D0
UC=1.D0; VC=0.D0; WC=0.D0
DT=1.D-4
DO N=1,25
 T=N*DT
 CALL ROTATION_SMOKE_LOG(N,1,T,DT,0,0,0)
 DO K=1,3
  CALL ROTATION_SMOKE_LOG(N,1,T,DT,K,1,0)
  ROT_MATX_S=ROT_MATX(:,:,1)
  IF (VISITS.EQ.3.OR.K.EQ.1) THEN
   BEFORE=ROT_MATX(:,:,1)
   ROT_MATX(1,:,1)=BEFORE(1,:)-OMGY(1)*DT*BEFORE(3,:)
   ROT_MATX(3,:,1)=BEFORE(3,:)+OMGY(1)*DT*BEFORE(1,:)
  ENDIF
  CALL ROTATION_SMOKE_LOG(N,1,T,DT,K,2,0)
 ENDDO
 XC=XC+DT
 CALL ROTATION_SMOKE_LOG(N,1,T,DT,3,3,0)
ENDDO
END PROGRAM
"""
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"stub.f90").write_text(stub)
            # Compile module first, then logger; program is linked with the
            # unresolved external logger resolved in the second object.
            subprocess.run(["gfortran","-c","stub.f90"],cwd=d,check=True,capture_output=True)
            subprocess.run(["gfortran","-fcheck=all","-c",str(ROOT/"hpc/rotation_smoke/rotation_smoke_log.f90"),"-I",str(d)],cwd=d,check=True,capture_output=True)
            subprocess.run(["gfortran","stub.o","rotation_smoke_log.o","-o","check"],cwd=d,check=True,capture_output=True)
            for visits,expected,gain in [(1,"NO_MULTIPLE_ADVANCE_DETECTED",1.),(3,"MULTIPLE_ADVANCE_DETECTED",3.)]:
                run=d/f"visits{visits}";run.mkdir()
                subprocess.run([str(d/"check"),str(visits)],cwd=run,check=True,capture_output=True)
                summary,steps=self.summary.analyze(run/"ROTATION_SMOKE.csv",25)
                self.assertEqual(summary["status"],expected)
                self.assertAlmostEqual(summary["step_fit_body_assumed"]["gain"],gain,places=5)
                self.assertAlmostEqual(summary["translation_fit"]["gain"],1.,places=8)
                self.assertEqual(len(steps),25)
                short,_=self.summary.analyze(run/"ROTATION_SMOKE.csv",50)
                self.assertEqual(short["status"],"INCONCLUSIVE")
                with (run/"ROTATION_SMOKE.csv").open() as stream:
                    reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
                # Once a step goes backward, quarantine the whole tail even
                # if a subsequent DT becomes positive again.
                for row in rows:
                    if int(row["n"])>=22:
                        row["dt"]="-1e-9" if int(row["n"])==22 else "1e-4"
                invalid=run/"negative_dt.csv"
                with invalid.open("w",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
                clipped,_=self.summary.analyze(invalid,25)
                self.assertEqual(clipped["status"],expected)
                self.assertEqual(clipped["logged_physical_steps"],25)
                self.assertEqual(clipped["physical_steps"],21)
                self.assertEqual(clipped["excluded_physical_steps"],4)
                self.assertEqual(clipped["excluded_steps"][-1]["reason"],"after_first_nonpositive_dt")

    def test_prepare_isolates_restart_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);solver=d/"source";case=d/"case";solver.mkdir();case.mkdir()
            (solver/"FDM_001_SOLVER.F90").write_text((ROOT/"tests/rotation_smoke_solver_fixture.txt").read_text())
            (solver/"FDM_000_MAIN.F90").write_text("PROGRAM MAIN\n    CALL IO_OUTPUT(IBM,ILES,OUT_TYPE, x)\nEND\n")
            (solver/"FDM_100_IBM.F90").write_text("MODULE IBM_MODULE\nEND\n")
            (solver/"FDM_050_IO.F90").write_text("SUBROUTINE IO_OUTPUT_T(NOUT,NOUTSKIP)\nINTEGER NOUT,NOUTSKIP,FNFULL\nFNFULL = NOUT*NOUTSKIP\nNOUT = NOUT + 1\nEND\n")
            (case/"PARAM.IN").write_text("""#NX, NY, NZ, NPX, NPY, NPZ, EX
880,480,840,16,8,12,2
#NT, OUT_TYPE, NOUT, TOUT, TSUNIT, TMAX
1000000,2,2,0.01,0.01,4
#IINPUT,INITVELO,ISOLVER,NCYC
2,8,1,1
#SPLINE,RELOCATE_TAG,PX,PHI_OUT_TAG
0,0,4,0
#THETAFLAG,PR
0,0.71
#IPARTICLE
0
""")
            (case/"PARAM_IBM.IN").write_text("#NRIGID\n1\n#NFLEX\n0\n#IPBC,IFORCEMODE,STINGRAY_SWIM_MOD\n0,0,4\n")
            (case/"PARAM_IBM_SC.IN").write_text("#NSC,SC_ERR\n3,0.01\n")
            (case/"geom").mkdir();(case/"geom/fish.UCD").write_text("mesh")
            (case/"GRID.IN").write_text("grid")
            (case/"MID").mkdir();(case/"MID/TIME.MID").write_text("3000 120\n")
            for name in ("DATA/V00000120.H5","RESTART_RIGID/RIGID00000120.H5","RESTART_RIGID/RIGID00000120_POSITION.DAT","RESTART_COMPLEX/COMPLEX00000120_TRI.DAT"):
                p=case/name;p.parent.mkdir(exist_ok=True);p.write_bytes(b"restart")
            before=(case/"PARAM.IN").read_bytes()
            manifest=self.prepare.prepare(solver,case,d/"test",25)
            self.assertEqual((case/"PARAM.IN").read_bytes(),before)
            self.assertTrue((d/"test/run/DATA/V00000120.H5").is_symlink())
            self.assertFalse((d/"test/run/MID").is_symlink())
            changed=self.prepare.sections((d/"test/run/PARAM.IN").read_text())
            self.assertEqual(self.prepare.section(changed,"NT,")[1][0],25)
            self.assertEqual(manifest["mpi_ranks"],1536)
            self.assertNotIn("ROTATION_SMOKE_LOG",(solver/"FDM_100_IBM.F90").read_text())
            self.assertEqual((d/"test/solver/FDM_000_MAIN.F90").read_bytes(),(solver/"FDM_000_MAIN.F90").read_bytes())
            self.assertTrue(manifest["output_clock_preserved"])
            # The corrected verification run applies the fix only to the
            # isolated build copy; the user's working source stays intact.
            (solver/"FDM_100_IBM.F90").write_text("MODULE IBM_MODULE\nEND\nSUBROUTINE IBM_FSI_INTEGRATION(DT,TWOD,MYID)\nINTEGER TWOD\nREAL*8 DT\nIF (TWOD.EQ.0) THEN\nENDIF\nEND\n")
            (solver/"FDM_101_IBM_GEO.F90").write_text("SUBROUTINE IBM_GEO_COMBINE_MOTION(DT)\nCALL IBM_GEO_GET_MATX(DT)\nEND\nSUBROUTINE IBM_GEO_GET_MATX(DT)\nROT_MATX_TEMP = ROT_MATX(:,:,IBODY_MENU)\nEND\n")
            fixed=self.prepare.prepare(solver,case,d/"fixed",25,True)
            self.assertTrue(fixed["orientation_fix"])
            self.assertFalse(fixed["unchanged_physics"])
            self.assertNotIn("ORIENTATION_TRIAL_FROM_OLD_V1",(solver/"FDM_100_IBM.F90").read_text())
            self.assertIn("ROT_MATX_OLD",(d/"fixed/solver/FDM_101_IBM_GEO.F90").read_text())
            subprocess.run([sys.executable,str(ROOT/"scripts/prepare_rotation_smoke.py"),
                            "--from-test",str(d/"test"),"--orientation-fix",
                            "--output-dir",str(d/"from_previous")],check=True,capture_output=True,text=True)
            import json
            reused=json.loads((d/"from_previous/manifest.json").read_text())
            self.assertEqual(Path(reused["source_case"]),(d/"test/run").resolve())
            self.assertEqual(reused["frame_id"],120)
            self.assertTrue(reused["orientation_fix"])


if __name__=="__main__":
    unittest.main()

# Quick rotation check: one restart, 25 steps

The baseline check has now confirmed repeated advancement. For the corrected
verification run, follow [VERIFY_ORIENTATION_FIX.md](VERIFY_ORIENTATION_FIX.md).
The instructions below remain the original baseline-screen procedure.

This is the first screen only. There is no rotation fix, NSC sweep, ramp
change, mesh change or full three-dimensional post-processing. The user runs
the job. Nothing here connects to or submits work on Barfoot automatically.

Use a **complete working frequency restart case with nonzero rotation**,
preferably from the incident checks near t=1.20--1.35. `MID/TIME.MID` selects
its current restart. The setup checks that the selected fluid field, rigid
field, position file and complex-geometry placeholder exist. Do not point it
at a directory containing only downloaded TXT diagnostics.

The working solver source/build should contain the `ac4dabd`/`743f2e3` fixes.
Use the source/build and compiler environment that produced your working
check executable. No production inputs or source are changed: the helper
creates a separate solver/build copy and run directory. Input restart files
are individually linked for reading; directories and outputs are private.

## 1. Prepare on the machine with the source and restart

Unpack `rotation_smoke_check.tar.gz` if using the standalone package, or use
the updated post-processing repository. Set the first two paths to your
existing working directories; choose a NEW third directory.

```bash
SOLVER_DIR=/path/to/working/fish
CHECK_CASE=/path/to/working/frequency_restart_case
TEST_DIR=/p/work/rnuli95/rotation_smoke_01

$HOME/miniforge3/envs/stingray-h5/bin/python \
  rotation_smoke_check/scripts/prepare_rotation_smoke.py \
  --solver-root "$SOLVER_DIR" \
  --case-dir "$CHECK_CASE" \
  --output-dir "$TEST_DIR"
```

When using the repository directly, replace
`rotation_smoke_check/scripts/prepare_rotation_smoke.py` with
`scripts/prepare_rotation_smoke.py` from its root.

The default is **25 physical steps with the current adaptive timestep and
current coupling settings**. Only NT and the diagnostic TMAX guard change in
the copied PARAM.IN. The diagnostic `IO_OUTPUT_T` suppresses full-field and
restart writes while advancing `NOUT` normally. Native force,
moment, power and kinematics logs remain active.

Version 2 fixes an issue in the original package: suppressing the entire main
output call also froze `NOUT`, so the adaptive step could become negative
after reaching the next scheduled output time. The updated summarizer marks
and excludes the first nonpositive-DT step and its entire tail; earlier valid
steps can still establish the rotation result. To analyze an existing log,
replace only `summarize_rotation_smoke.py`; rebuilding/rerunning is not needed.
Use the updated preparation package for any future diagnostic run.

## 2. Build in the copy, then submit one job

Use the same modules/compiler environment and normal build command as the
working solver. For the supplied Makefile, the target is `wave`:

```bash
cd "$TEST_DIR/solver"
make wave

cd "$TEST_DIR"
qsub run_rotation_smoke.pbs
```

The source/build copy preserves existing objects/modules; the three edited
source files must rebuild and relink. The batch script checks that the new
logger is present in the executable before launching. It uses the usual
`standard_lg` queue/account and the MPI decomposition from PARAM.IN (1536
ranks / 8 nodes for the archived frequency setup), with a 30-minute limit.
This is a walltime cap, not a runtime prediction. Runtime includes loading
the full restart and initializing the solver.

## 3. Read one result

After completion:

```bash
cat "$TEST_DIR/results/summary.txt"
```

If automatic analysis could not find a numpy/scipy Python, run:

```bash
$HOME/miniforge3/envs/stingray-h5/bin/python \
  "$TEST_DIR/summarize_rotation_smoke.py" \
  --log "$TEST_DIR/run/ROTATION_SMOKE.csv" \
  --manifest "$TEST_DIR/manifest.json" \
  --output-dir "$TEST_DIR/results"
```

Interpretation:

| Result | Meaning / next action |
|---|---|
| `MULTIPLE_ADVANCE_DETECTED` | Step gain is near the coupling count while gain per geometry visit is near one. Review the short trace and implement an orientation-update correction. |
| `NO_MULTIPLE_ADVANCE_DETECTED` | This run has multiple coupling visits but approximately one physical rotation advance. Inspect geometry/output timing and proceed to a short regression if consistent. |
| `INCONCLUSIVE` | Insufficient rotation/iterations, incomplete run, invalid raw matrices, or a mismatch not explained by repeated advancement. Review the CSV and solver log before another run. |

The summary also reports COM translation consistency, angular-velocity
magnitude, raw determinant/orthogonality, and the separation between the
matrix used by geometry and the final saved matrix. It tests both body- and
lab-frame interpretations of the reported angular velocity; the best fit is
not by itself proof of the correct physical frame convention.

Send back `manifest.json`, `executable.sha256`, `run/ROTATION_SMOKE.csv`,
`results/summary.json`, and the end of `run/solver.log`. These are small;
there is no need to download the flow fields. This restart run is a numerical
diagnostic, not corrected production data for the paper.

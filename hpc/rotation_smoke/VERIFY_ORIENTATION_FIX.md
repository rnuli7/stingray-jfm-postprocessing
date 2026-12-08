# Verify the orientation correction with the same short restart

The baseline log established three rotation advances per physical step. The
production correction now does the following for freely moving bodies:

1. `IBM_FSI_INTEGRATION` computes each trial orientation before placing the
   geometry, using the current trial angular velocity and the frozen
   `ROT_MATX_OLD` from the physical start of the step.
2. Geometry evaluation/commit copies that same orientation without advancing
   another DT. Initialization and restart geometry evaluations also leave a
   free body's orientation unchanged.
3. The existing explicit angular formula, signs/frame convention and
   prescribed-body path are retained. The ramp, grid, domain, coupling count
   and relaxation parameters are unchanged.

This correction has been applied to the local `fish` checkout in
`FDM_100_IBM.F90` and `FDM_101_IBM_GEO.F90`. The cluster copy is separate;
the command below applies the same correction to an isolated diagnostic build.
No cluster job has been run by the agent.

## One short run for the user

Upload and unpack `rotation_orientation_fix.tar.gz`. Reuse the frozen restart
inputs and original working solver path recorded in the first prepared test:

```bash
tar -xzf rotation_orientation_fix.tar.gz

$HOME/miniforge3/envs/stingray-h5/bin/python \
  rotation_orientation_fix/scripts/prepare_rotation_smoke.py \
  --from-test /p/work/rnuli95/rotation_smoke_01 \
  --orientation-fix \
  --output-dir /p/work/rnuli95/rotation_smoke_02

cd /p/work/rnuli95/rotation_smoke_02/solver
make wave

cd ..
qsub run_rotation_smoke.pbs
```

Use the same working compiler/module environment as before. The preparation
checks the old source anchors and refuses a partial correction. It can also
recognize an already-corrected source without applying the change twice.
The previous run directory supplies its unchanged marker and linked restart
inputs, rather than a possibly advanced marker in the original case.

This is 25 physical steps with the usual adaptive timestep and NSC=3. The
fixed output suppression still advances NOUT; it avoids the negative-DT
diagnostic-wrapper error seen in the original run.

Read:

```bash
cat /p/work/rnuli95/rotation_smoke_02/results/summary.txt
```

Expected checks:

- All 25 steps have positive DT and none are excluded.
- Rotation gain per physical step is close to 1 rather than 3.
- COM translation gain remains close to 1.
- The geometry/saved orientation gap is zero to numerical precision.
- After moving the update before geometry, the rotation increment across
  geometry evaluation itself should be zero. A per-visit gain near zero is
  therefore expected; the physical-step gain is the primary test.

Return `run/ROTATION_SMOKE.csv`, `results/summary.json`, and `manifest.json`.
The restart keeps the heading already present in the old checkpoint. It
tests corrected increments, not recovery of an uncontaminated trajectory.

## Local compiled evidence already obtained

The actual native routines were extracted from the reference checkout and
compiled with a small rigid-body module, without the fluid solver:

| Configuration | Rotation gain per physical step |
|---|---:|
| Original, one coupling visit | 1.000000000 |
| Original, three visits | 3.000000000 |
| Corrected, one/two/three visits | 1.000000000 in each case |
| Corrected, half timestep | 1.000000000 |
| Corrected, changing intermediate trial acceleration | 1.000000000 |

The corrected final orientation is identical across coupling counts when the
final trial angular velocity is the same. The tests also verify no free-body
initialization advance, geometry/saved-matrix equality, preservation of the
prescribed-body behaviour, and restoration of the caller's body index.
These are compiled unit checks, not a completed coupled-flow verification.

## Applying the fix to the production cluster source after verification

The standalone helper changes only the two production source files:

```bash
# Preview the diff:
python3 rotation_orientation_fix/scripts/apply_orientation_fix.py \
  --solver-root /path/to/production/fish

# Apply after reviewing/accepting the verification result:
python3 rotation_orientation_fix/scripts/apply_orientation_fix.py \
  --solver-root /path/to/production/fish --apply
```

Rebuild the production executable. Do not use the diagnostic executable for
production: it intentionally disables full-field writes and runs in a
short-test directory. The production patch contains no logging or output
suppression. All manuscript cases, including inline, need the same accepted
source correction and fresh initial states.

## What this implies for yaw

At the same angular velocity and DT, removing three accumulated advances
reduces the small orientation increment to approximately one third. This
does not imply that every modulation case will have one third of its old
yaw, or that every case will move closer to inline. Roll also changes, the
swimmer presents a different orientation to the flow, forces/moments evolve,
and the angular velocities themselves can change. Recompute actual heading
from the full corrected rotation matrices; do not rescale old headings or
compare only the integral of the reported body-frame Omega_y.

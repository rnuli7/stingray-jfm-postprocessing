# Rotation-advance check and six-period startup study plan

**Orientation correction implemented locally:** trial orientation now starts
from the frozen old-step matrix before geometry, and geometry no longer
advances a free body again. Native-routine compiled checks pass. The remaining
coupled verification is the user's [25-step corrected run](../hpc/rotation_smoke/VERIFY_ORIENTATION_FIX.md).

**First screen completed:** the supplied log confirms repeated advancement
on 21 valid steps: rotation gain 2.9969 per physical step and 1.0000 per
geometry visit. See the [result and timing-wrapper correction](../output/rotation_smoke_results/README.md).
The original diagnostic package also produced four invalid tail steps by
freezing its output clock; those are excluded and the package is corrected.
The orientation-reference correction in step 5 is implemented locally;
the next action is its short coupled verification run.

Current agreed scope, 7 December 2026: leave the startup ramp unchanged and
outside this check. Retain the existing domain and each case's grid for the
rotation tests and initial production plan. The user builds and runs all
cluster jobs; the agent prepares and reviews local diagnostics and results.
This document records the completed local checks and the remaining user-run
verification/production plan. No cluster job has been submitted for this fix.

**Quick first screen now prepared:** use
[`hpc/rotation_smoke/README.md`](../hpc/rotation_smoke/README.md). It reduces
the initial check to one instrumented 25-step frequency restart with the
existing coupling settings. The broader coupled tests below are follow-ups
only if the corrected screen remains inconclusive. The local compiled checks
are already complete.

## 1. Freeze the test reference

Use branch `frequency-debug`, commit `743f2e3` (including `ac4dabd`) as the
reference. Record the actual source commit, executable hash, compiler options
and input copies with each test. Use separate diagnostic directories so the
`power_fix` archives and intended production inputs remain intact.

Start with `freq_v2`: its nonzero rotation gives a much stronger diagnostic
than inline. The existing grid, domain, gait, boundary conditions and coupling
relaxation settings remain unchanged. An old restart near t=1.20 is suitable
for a short incremental-motion test, provided the matching complete restart
is available. Its inherited orientation/flow are not corrected production
results, and it must not seed the final paper runs.

## 2. Add a small diagnostic log before changing the update

Add rank-zero logging for one body and only the first 20--50 physical steps.
Use at least 16 significant digits for matrices, angular velocity and time.
The log should contain:

```text
physical_step, time_start, time_end, dt, coupling_iteration, body_id, stage,
omega_x, omega_y, omega_z, R11, R12, ..., R33, det_R, orthogonality_error
```

Log these stages with the same physical-step identifier:

1. Start of the physical step, after saving the old state.
2. Before generating the body geometry, including the matrix actually used
   to place the surface and the matrix supplied to boundary velocities.
3. Immediately before and after `IBM_GEO_GET_MATX(DT)` on each coupling visit.
4. After the final accepted coupling iteration and at rigid-output writing.

Relevant source locations at the reference commit:

- `FDM_080_COUPLING.F90:13`: save old rigid state once per physical step.
- `FDM_001_SOLVER.F90:105`: strong-coupling loop.
- `FDM_100_IBM.F90:3140`: `IBM_GEO_FSI_LOAD_POSITION` loads the current matrix.
- `FDM_100_IBM.F90:4426`: velocity/position integration uses old-step values.
- `FDM_101_IBM_GEO.F90:3995`: combine motion and advance orientation.
- `FDM_101_IBM_GEO.F90:4026`: matrix update.

Track the actual number of visits, not just the configured NSC limit. Identify
initialization and restart calls explicitly: a geometry evaluation does not
necessarily represent a new physical time step. Verify the solver's time
labels instead of assuming the global T denotes the start of the step.

## 3. Establish the invariant with a cheap constant-rotation test

Build a standalone or diagnostic-only test around the actual rotation update.
Use constant body-frame angular velocity (0,0.2,0), DT=1e-4 and zero angular
acceleration. Reevaluate a trial state 1, 2 and 3 times within each physical
step. Keep the physical old-step reference fixed. In the unmodified test,
call the current routine as it is called by the solver; do not reset its
working matrix between visits, which would conceal accumulation. No
three-dimensional fluid calculation is needed for this isolated test.

The exact advance per physical step is 2e-5 radians for all three iteration
counts. A result close to 2e-5, 4e-5 and 6e-5 respectively confirms accumulation
with reevaluation. Repeat from a non-identity orientation to check the frame
convention, and repeat at half DT. A proposed relative angle error target
for this small-step test is 1e-6; iteration-count dependence should be absent
to numerical precision. Record raw matrix orthogonality/determinant drift
separately, allowing for the known error of the chosen integration scheme.

The existing `source_checks/coupling_rotation_algebra_check.csv` reproduces
the current formula and predicts the accumulation. It is a precursor to,
not a replacement for, checking the compiled routine and its call sites.

## 4. Verify the correction in the actual coupled call sequence

The baseline NSC=3 trace already confirms the defect. The user now runs one
corrected 25-step test from the same frozen frequency restart, retaining NSC=3
and the usual adaptive DT. Save the lightweight log every step; full-field
writes are suppressed while preserving the output clock. An NSC sweep or
fixed-DT repeat is needed only if this verification is inconclusive.

Compare each run's geometric rotation rate with its own reported angular
velocity. Different coupling limits can change the loads and hence angular
velocity, so different final headings alone do not establish the defect.

For R mapping lab to body, Q=R^T maps body to lab. Compare the interval rate

\[
\boldsymbol\omega_{geom}
=\operatorname{vee}\{\log(Q_{n+1}Q_n^T)\}/\Delta t
\]

with the time-consistent reported angular velocity in the same frame. If the
reported components are body-frame, transform them with Q before comparing;
confirm this convention against the boundary-velocity code. Use the full
rotation vector rather than a derivative of yaw or an integral of Omega_y.
Inspect raw matrix validity before any conversion that projects it onto SO(3).

Deliverables: the stage log, per-step orientation/rate comparison, gain and
residual versus actual coupling count, and the matrix used by the geometry
versus the matrix saved in the restart. This separates repeated advancement
from an output-time or frame-convention discrepancy.

## 5. Correct only what the trace confirms, then repeat the checks

The trace confirmed accumulation. The implemented correction computes every
trial orientation from the same physical start-of-step matrix and the current
trial motion, before placing the geometry. Conceptually,

```text
R_trial = advance(R_step_start, trial_angular_motion, dt)
```

Each coupling iteration refines the same target-time state. It does not
advance another DT. Keep geometry, enforced rigid velocity and saved motion
consistent at the intended time level. Commit the accepted state once at
the end of the physical step. The existing `ROT_MATX_OLD` provides the
reference; the record-old call occurs once before the coupling loop.

Do not merely move the update outside the loop if that leaves trial geometry
stale; do not divide angular velocity by NSC. Preserve the intended angular
integration/frame convention and quantify any remaining time-integration
error. Keep this fix separate from grid, domain, ramp and unrelated changes.

The compiled constant-rotation checks pass for one, two and three coupling
visits, a halved DT and changing intermediate trial acceleration. Complete
the one short coupled verification in step 4. A proposed
screening target for intervals with appreciable rotation is a fitted gain
within 1% of unity and small vector residual, improving under time-step
refinement. The expected integration error, not an arbitrary fixed tolerance,
sets the final acceptance. A gain near the coupling count is unacceptable.
Check that initial/restored states and the first restart step do not receive
an extra orientation advance.

## 6. Perform a short regression before the four long reruns

Run frequency and amplitude from suitable saved states with the accepted
rotation update, normal NSC and ordinary adaptive stepping. For frequency,
choose a verified pre-incident restart and cross the former onset, for example
t=1.30--1.50; use a comparable short interval for amplitude. Check
rotation-rate consistency, pose/PSI agreement, force/moment
continuity, time-step history and absence of the previously fixed jet. These
are numerical regression tests; inherited old flow is not publication data.

After the increment test passes, conduct an early checkpoint in each fresh
run, roughly 1--2 base periods, to ensure that rate consistency holds from
zero. The unchanged ramp is outside this rotation check. Use a small set of
surface/pose snapshots and scalar logs rather than a dense new full-field
survey solely for this purpose.

## 7. Run the corrected four-case startup comparison

The user starts **inline, phase, amplitude and freq_v2** from t=0, using the
accepted executable and the current domain/grids. Set IINPUT=1 for a fresh
start. Preserve the existing boundary conditions, minimum spacings, gait
parameters, active rigid-body degrees of freedom and ramp. Record all input
differences, including the existing 675/670/840 spanwise cell counts; the
cases have comparable minimum spacing, not identical full coordinate grids.

Target **six base periods**, 6T=2.51572327 for T=1/2.385. With full-field
output spaced by 0.01, TMAX about 2.52 provides a saved field just beyond the
six-period endpoint. Use exact cycle boundaries when integrating scalars.
The additional partial interval is not an extra completed cycle. Save initial
scalar state at t=0, native-cadence forces/moments/power and matching rigid
orientation/time records. Keep the existing full-field cadence provisionally.

Review clearance and fine-grid coverage at checkpoints near 2T, 4T and 5T.
The old 5T envelope suggests the present domain can accommodate the primary
window, but the corrected trajectory must be checked. Continue through 6T
only if the new surface/near-wake envelope remains suitable. Do not extend
to the old final boundary-adjacent frames just to obtain more cycles.

## 8. Use a fixed analysis window and make only supported claims

| Window | Purpose | Limitation |
|---|---|---|
| 0--5T | Common startup manoeuvre, transient loads, trajectory, work and flow mechanisms | Includes initialization; not a steady-state average |
| T--6T | Complete five-period relative-phase sequence after the first base period | Still an evolving free swimmer, not evidence of a periodic flow |
| Individual base periods | Evolution of force, moment, work, pressure and circulation | Frequency-case cycles occupy different relative phases |

Five to six periods are sufficient for this **first finite-time startup
comparison**, provided motion checks pass and the retained flow is numerically
credible. They do not establish repeated beat statistics, an asymptotic
turning state, grid independence or domain independence. Keep targeted
numerical sensitivity tests in the study plan; keeping the current setup now
does not assert that those tests have already passed.

The primary deliverables are cycle-resolved impulse/work and response,
bilateral pressure/yaw-moment pathways, matched-phase vortex circulation and
shedding, and the frequency response over its changing relative phase. Use
those corrected results and their numerical uncertainty to choose the
additional 2--3 hypothesis-testing physics cases.

## Immediate next action

Upload the corrected verification package, prepare it with `--from-test`
and `--orientation-fix`, build the isolated copy and run one 25-step job.
Return the CSV, summary and manifest for review. The commands are in
[`VERIFY_ORIENTATION_FIX.md`](../hpc/rotation_smoke/VERIFY_ORIENTATION_FIX.md).
Leave the domain, grids and startup ramp unchanged for this check.

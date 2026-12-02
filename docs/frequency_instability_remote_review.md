# Frequency Instability Remote Results and Next Steps

Reviewed 1 December 2026. Input directory:
`/Users/rnuli95/Downloads/frequency_issue/frequency_instability_context/`.
This review concerns numerical validity, not new manuscript conclusions.

## Main Conclusion

The most actionable new finding is a **rotation-rate consistency discrepancy
already present before the first instability**. The saved rotation matrices
evolve at approximately three times the reported angular velocity when the
reported components are interpreted in the body frame. COM motion, by
contrast, agrees with the reported translational velocity. Check the angular
velocity definition and rotation integration before changing the mesh, domain,
LES model, or time step.

This discrepancy occurs in all five cases; it does not by itself explain why
frequency fails first. It could be an output convention, a time/frame
definition, or an inconsistency between geometry motion and boundary velocity.
Its relevance to the flow failure is conditional on which of those is true.

Three other conclusions change or sharpen the earlier audit:

1. The supplied grid metadata show the **same domain bounds in all five
   cases**, including both frequency runs. These files do not establish a
   wider-span domain experiment.
2. Frequency reaches a full orientation not closely reproduced by the controls
   (nearest amplitude orientation differs by 9.39 degrees), although amplitude
   later reaches the same heading. Full orientation remains a candidate;
   heading alone is insufficient.
3. At the first onset the COM is not approaching its nearest spanwise plane,
   and the nominal nose probe stays in the same grid spacing. Neither a
   nearest-wall COM threshold nor a probe-level grid-stretching transition
   explains the first disturbance. Actual surface clearance and the local IBM
   stencil remain unmeasured.

## Data Validation

All five cases have full saved rotations and grid metadata. Force-file times
match the kinematics histories at consecutive iteration numbers, confirming
that the detected record-spacing reductions are solver-step reductions, not a
change in output cadence. The fields themselves have not been loaded in this
stage, so a step collapse is still not an independently established vortex birth.

| Case | TXT end time (s) | Last supported rigid time (s) | Collapse episodes at ratio 0.35 |
|---|---:|---:|---:|
| Inline | 2.76875 | 2.76 | 0 |
| Amplitude | 2.76256 | 2.76 | 0 |
| Phase | 2.82867 | 2.82 | 0 |
| Frequency | 2.52873 | 2.52 | 8 |
| Original frequency run | 2.36307 | 2.36 | 7 |

The frequency history is now longer than the initial local copy. The late
events are consequently more complete; this is not evidence of newly created
early events or a changed detector.

The exported interpolated matrices are proper rotations to numerical precision.
The maximum COM discrepancy between interpolated rigid positions and TXT
positions is below 0.00039 coordinate units in every case. Those checks make a
gross pose-time offset less likely. They do not independently validate raw
restart-matrix orthogonality, because the interpolation represents rotations
on SO(3) and can normalize small original errors.

## Highest Priority Finding: Angular Velocity and Geometry Motion

### Observed discrepancy

At `t = 1.40`, frequency has:

- saved-matrix heading: 39.676 degrees;
- maneuver-aligned integral of reported `Omega_y`: 13.243 degrees;
- vertical-body-axis tilt: 5.497 degrees;
- total rotation from the initial pose: 40.078 degrees.

The near-threefold ratio is not explained merely by the fact that an integrated
angular-velocity component is not an Euler angle. A rotation-vector check over
the clean interval `0.10 <= t <= 1.30` reproduces it directly.

Let `R` map lab to body and `Q = R^T` map body to lab. For adjacent samples:

\[
\boldsymbol\omega_{\mathrm{geom}}
=\frac{\operatorname{vee}\{\log[Q(t_1)Q(t_0)^\mathsf{T}]\}}{t_1-t_0}.
\]

This is the finite-interval geometric rotation rate in lab axes. It is compared
with both possible interpretations of the reported vector:

\[
\boldsymbol\omega_{p,\mathrm{lab}}=\boldsymbol\Omega_{\mathrm{reported}},
\qquad
\boldsymbol\omega_{p,\mathrm{body}}=Q\boldsymbol\Omega_{\mathrm{reported}}.
\]

A scalar gain is fitted without an intercept:

\[
\alpha=\frac{\sum_k\boldsymbol\omega_{p,k}\cdot
\boldsymbol\omega_{\mathrm{geom},k}}
{\sum_k|\boldsymbol\omega_{p,k}|^2}.
\]

For 0.01-s intervals, with residual defined as the norm of the fitted error
divided by the norm of the geometric rate:

| Case | Gain, body interpretation | Relative fit residual | Relative residual if lab interpretation | Translational gain |
|---|---:|---:|---:|---:|
| Inline | 3.0105 | 1.55% | 1.56% | 0.99989 |
| Amplitude | 3.0009 | 0.23% | 4.93% | 0.99990 |
| Phase | 3.0066 | 0.24% | 3.38% | 0.99988 |
| Frequency | 3.0063 | 0.17% | 40.41% | 0.99990 |
| Original frequency run | 3.0079 | 0.31% | 40.38% | 0.99989 |

Here the lab-interpretation residual also allows its own fitted scalar gain;
the large frequency error is therefore not just failure to multiply by three.
The body interpretation strongly improves the vector relationship. Repeating
the calculation with 0.02- and 0.04-s intervals preserves the approximately
threefold relationship, with expected larger finite-interval averaging error.
The very small inline angular signal is a weaker scale check than the other
cases. Translational unit-scale relative errors at 0.01 s are below 0.02%.

### Implication and limit

The evidence is consistent with reported body-frame components and a separate
approximately threefold rotation advance. It is not sufficient to decide
whether that scale is intentional, confined to output, or present in the
geometry update. Do not simply multiply all published angular velocities by
three or modify the saved matrices to make them agree.

If the geometry actually rotates at a different rate from the velocity used
in the IBM boundary condition, its position derivative and enforced no-slip
velocity can disagree. That is a concrete mechanism to test, especially when
frequency combines appreciable rotation with rapidly varying nose deformation.
It is not yet a confirmed cause of the spurious structures.

The local reference checkout at
`/Users/rnuli95/Downloads/Github/fish/FDM_101_IBM_GEO.F90` contains
`IBM_GEO_COMBINE_MOTION` and `IBM_GEO_GET_MATX`, which apply an incremental
rotation update during geometry processing. It has **not** been verified as
the source compiled for these runs. In the actual runtime source, trace the
number of calls, stage-specific time increments, and whether the old rotation
is restored between coupling iterations. A repeated full-step advance is a
testable explanation for a near-integer gain, not an established diagnosis.

## Does Frequency Reach a Special Orientation?

At first onset, the closest full-orientation matches over available control
histories after `t=0.8` are:

| Control | Nearest time (s) | Full rotation mismatch | Step/reference at match |
|---|---:|---:|---:|
| Inline | 0.950 | 40.10 degrees | 1.00 |
| Amplitude | 1.870 | 9.39 degrees | 1.07 |
| Phase | 0.800 | 40.50 degrees | 0.94 |

Distance is the SO(3) relative-rotation angle, not a difference between Euler
components. Amplitude reaches the same 39.676-degree heading near `t=2.096`
without collapsing, and reaches the same tilt magnitude near `t=2.245`.
Those separate matches do not reproduce the same full pose: tilt direction,
other orientation components, rates, gait, and flow history differ.

**Conclusion:** the frequency pose is distinct within these records, but there
is no abrupt orientation jump identified at first onset and no demonstrated
critical angle. Keep the combined orientation-gait hypothesis; reject a claim
that crossing a heading alone has been shown to trigger the failure.

## Do the Free-Slip Planes or Grid Trigger It?

### Domain extent

Every metadata entry gives `x=[0,4]`, `y=[0,2]`, `z=[0,3.6]`. Verify the actual
submitted `GRID.IN`, mesh dimensions, and any coordinate scaling before
describing `freq_v2` as a wider-domain test. Identical bounds do not prove
identical interior coordinate arrays or identical submitted executables.

### Clearance and spacing at onset

For frequency at `t=1.40`, COM distances to the two spanwise planes are
1.93081 (lower plane) and 1.66919 (upper plane). The latter is the nearer COM
distance and is **increasing**, from approximately 1.40 initially toward 1.80
near the domain midplane. Amplitude later reaches the same nearest-COM
clearance near `t=2.167` without a collapse.

The nominal nose probe at onset is approximately `(x,z)=(1.93504,1.73929)`.
For every case, over the entire supported-pose interval, its sampled spacing is:

\[
\Delta x\simeq0.00454545,\quad
\Delta y\simeq0.00200000,\quad
\Delta z\simeq0.00363636.
\]

No grid-stretching transition at this probe accompanies first onset. Subcell
location and IBM stencil changes can still occur on a uniform grid. The probe
is a nominal lever arm, not necessarily the actual first-error location or the
closest part of the deformed swimmer to a boundary. Free-slip planes can still
affect the surrounding flow; no physical wall effect is ruled out by COM
clearance alone.

### Correction to the received grid-spacing plot

The sudden large spacing jumps at the ends of the received
`rigid_and_boundary_context` traces are **post-processing artifacts**. The TXT
histories extend several milliseconds beyond the saved rigid poses. The old
probe calculation passed NaN coordinates to grid search, which selected the
last coarse cell. These are not grid transitions reached by the swimmer.

The diagnostic now leaves spacing and cell-fraction values missing whenever
the probe pose is unsupported or outside the grid. The uploaded files remain
unchanged; pose-guarded review data and replacement figures are in the review
output directory.

## Event Timing and Gait Phase

The first frequency collapse remains robust across detection ratios 0.25,
0.35, and 0.50: its smoothed start is `t=1.414`. This is not an exact vortex
onset time because the detector uses a centered 21-ms median. The controls have
zero detected episodes for all three ratios after `t=1.3`.

| Frequency episode (s) | Time of smoothed minimum (s) | Minimum step/reference |
|---|---:|---:|
| 1.414--1.464 | 1.418 | 0.103 |
| 1.588--1.614 | 1.592 | 0.182 |
| 1.635--1.657 | 1.636 | 0.197 |
| 1.767--1.793 | 1.774 | 0.248 |
| 1.872--1.883 | 1.880 | 0.322 |
| 1.942--2.095 | 1.969 | 0.087 |
| 2.127--2.290 | 2.230 | 0.086 |
| 2.313--2.518 | 2.437 | 0.028 |

The same base and fast-fin clock phases were visited earlier with ordinary
step ratios. This weakens either clock as a sufficient trigger. The longer
remote history now passes one joint-gait period, `5T=2.09644 s`, but it does
not provide a second healthy realization of the first-onset joint phase:
`1.40+5T=3.49644 s` is not covered, and the flow is already suspect after 1.40.
Do not treat later bursts as independent clean tests of the initiating cause.

## Prioritized Next Steps

### Step 1: Resolve the rotation-rate discrepancy without a new flow run

Gather the exact source/version used for these cases, including the routines
that update `ROT_MATX`, integrate `OMG`, assemble rigid velocity for the IBM,
write `KINEMATICS.TXT`, and write rigid restart records. Include relevant
Runge-Kutta/coupling call sites and time-increment coefficients.

At native saved frames around `t=1.20--1.42`, compare angular velocity stored
in the raw rigid restart with the TXT value, matrix-derived rate, and the
frame convention actually used for boundary velocities. Verify paired H5 `T`
values directly and overlay the transformed body against the saved `PSI=0`
surface at 1.30 and 1.40. This separates a reader/logging convention from a
geometry/velocity mismatch without recompiling anything.

Decision: if the discrepancy is only a known output scaling, document and
correct post-processing definitions. If position and boundary velocity are
inconsistent, establish the smallest solver correction before spending effort
on turbulence modeling or further remeshing.

### Step 2: Bracket first-error growth with a small H5 selection

Start with frequency frames 130, 138, 139, 140, 141, 142, and 146 (filenames
are proposals; verify `T`). Use an exact-pose body-attached nose ROI and a fixed
Q threshold. At each frame locate maximum fluid speed, pressure gradient,
divergence, and Q in both lab and body coordinates; retain fluid cells at
several near-body exclusion distances.

Ask which signal changes **first**, whether its location is attached to the
nose or the Cartesian grid, and whether it is on the turning or modified-fin
side. A single high-Q image cannot distinguish a physical vortex from an IBM
error, and the old yaw-only sparse ROI should not supply the side labels.

### Step 3: Use specific controls rather than processing every case densely

Recommended comparison frames:

| Case | Approximate times (s) | Purpose |
|---|---|---|
| Frequency | 0.98, 1.05 | Earlier base- and fast-clock repeats |
| Inline | 1.40 | Symmetric same-time control |
| Amplitude | 1.40, 1.60 | Same time and similar spanwise COM |
| Amplitude | 1.87, 2.10 | Closest full orientation and similar heading |
| Phase | 1.40 | Different gait with nontrivial nose deformation |

The compact list is saved as `targeted_frame_review_plan.csv`; select native
H5 times rather than interpolating phase through an artifact.

### Step 4: Test IBM and geometry only where the first error appears

At that location compute surface-normal distance, nearby cell spacings,
pressure/velocity interpolation geometry, and changes of the `PSI<0` mask.
Measure the actual minimum deformed-surface distance to both free-slip planes.
Compare displacement-derived surface velocity with the prescribed IBM velocity
using the **verified** angular frame and scale. Saved-frame mask differences
aggregate many solver steps, so they locate a suspect region but cannot identify
an individual fresh/dead-cell update.

### Step 5: Choose one discriminating rerun only after those checks

Possible tests are a corrected rotation/velocity update, a shifted initial
placement on the same grid, or a verified domain-width change preserving the
near-body grid. Select one based on the identified failure, not all at once.
Do not add LES or numerical clipping as the primary diagnostic: either can
hide symptoms without testing the newly identified kinematic discrepancy.

## Files and Reproducibility

Review outputs are in `output/frequency_instability_context/remote_review/`:

- `first_onset_pose_boundary_grid`: onset-scale comparison with valid probes;
- `pre_onset_rotation_rate_consistency`: independent pre-onset motion check;
- `motion_consistency_fits.csv`: fitted gains/residuals at three time intervals;
- `rotation_interval_rates.csv`: vector rate samples used in the fits;
- `onset_pose_boundary_grid.csv`: per-case values at the reported onset;
- `context_histories_pose_guarded.csv`: derived copy with invalid probes masked;
- `targeted_frame_review_plan.csv`: compact H5 selection and purposes;
- `review_summary.json`: provenance, input hash, pose support, and grid ranges.

Reproduce the numerical review with:

```bash
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/stingray-mpl PYTHONPATH=src \
python3 scripts/review_instability_context_results.py \
  --results /Users/rnuli95/Downloads/frequency_issue/frequency_instability_context \
  --output-dir output/frequency_instability_context/remote_review
```

No simulation files, solver sources, or manuscript plots were changed. Focused
tests cover rotation-rate gains, translation, missing-pose gaps, and the corrected
grid-probe end-of-record handling.

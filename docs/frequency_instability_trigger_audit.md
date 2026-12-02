# Frequency-instability trigger audit

**Remote follow-up, 1 December 2026:**
[Remote Results and Next Steps](frequency_instability_remote_review.md)
adds full-pose evidence, identical parsed domain bounds, and a newly identified
approximately threefold angular-rate discrepancy. The local findings below
remain the record of the initial, shorter-history audit.

## Purpose and available evidence

This is numerical debugging, not manuscript flow-physics analysis. The objective
is to explain the first nose disturbance around physical time `t = 1.40`, then
its later bursts, without a new flow simulation or solver modifications.

The remote case root, confirmed by the user, is `/p/work/rnuli95/power_fix`,
with `inline/`, `amp/`, `phase/`, and `freq_v2/`. Both spanwise boundaries are
free-slip. They impose zero normal velocity despite permitting tangential slip;
they must not be treated as open boundaries.

The initial local run uses the matching `startup_inline`, `startup_amp`,
`startup_phase`, and `freq_v2` TXT histories. `startup_freq` is included as an
additional original-domain comparison. No temporary filters or manuscript
approval windows are applied. Current local raw folders lack `GRID.IN`,
`RESTART_RIGID`, and the full H5 fields. Consequently exact pose and actual
distance to the free-slip planes are not yet resolved by this local audit.

## Initial findings

### 1. The wider domain does not eliminate the event sequence

Frequency records in both domains show closely timed sustained collapses
starting around `t = 1.41`, with later episodes near `1.59`, `1.64`, and
`1.77`. This weakens a simple domain-size explanation. It does not rule out a
boundary or grid effect: the actual change in spanwise extent, initial
placement, near-body grid spacing, and stretching needs to be checked.

Using a median record interval over 21 ms and a threshold of 35% of the
case's median interval over `0.8 <= t <= 1.3` gives:

| Frequency interval (s) | Time of smoothed minimum (s) | Minimum / reference | Base phase | Fast-fin phase | Relative phase |
|---|---:|---:|---:|---:|---:|
| 1.414--1.464 | 1.418 | 0.103 | 0.382 | 0.058 | 0.676 |
| 1.588--1.614 | 1.592 | 0.182 | 0.797 | 0.556 | 0.759 |
| 1.635--1.657 | 1.636 | 0.197 | 0.902 | 0.682 | 0.780 |
| 1.767--1.793 | 1.774 | 0.248 | 0.231 | 0.077 | 0.846 |
| 1.872--1.883 | 1.880 | 0.322 | 0.484 | 0.381 | 0.897 |
| 1.942--1.996 | 1.969 | 0.087 | 0.696 | 0.635 | 0.939 |

The inline, amplitude, and phase histories have no episodes meeting this
criterion after `t = 1.3` through their available records. An event is a
**time-step-collapse candidate**, not an automatically confirmed spurious
vortex birth. Centered smoothing spreads event boundaries by approximately
half the 21-ms window; it must not be used to claim an exact first-onset time.
The exported sensitivity table repeats detection at ratios 0.25, 0.35, and
0.50 so the count and start-time sensitivity can be checked explicitly.

### 2. A single yaw, position, or speed threshold is insufficient

At `t = 1.40`, frequency has approximately:

- maneuver-aligned yaw integral: 13.243 degrees;
- `Omega_y = -0.1944 s^-1`;
- lab-frame `Cx = 2.1659`, `Cz = 1.9308`;
- forward speed `U = 1.1337 L/s`;
- maneuver-aligned spanwise speed `W = 0.4995 L/s`.

The amplitude control later reaches the following individual states without
the collapse sequence:

| Frequency onset scalar matched | Amplitude time (s) | Amplitude record interval / reference |
|---|---:|---:|
| Yaw integral, about 13.24 degrees | 2.097 | 1.02 |
| Lab spanwise COM position, about 1.9308 | 1.598 | 1.03 |
| Spanwise speed, about 0.4995 | 2.066 | 1.14 |

All three controls reach the frequency onset's streamwise COM location
without collapsing. The comparison is more informative than asking whether
frequency has the greatest yaw or displacement at the *same time*.
Frequency itself reached a larger maneuver-aligned yaw rate, approximately
`0.292 s^-1` at `t=0.703`, without a spacing collapse (interval/reference 0.98).
An instantaneous yaw-rate threshold alone therefore also looks insufficient.

These are independent scalar matches, not the same simultaneous motion or
flow state. In particular, integrating world `Omega_y` is not an exact heading
in the presence of pitch and roll. The local frequency and phase records
contain appreciable off-axis angular velocity, so full orientation cannot be
ruled in or out using the yaw proxy. The remote audit additionally compares
saved rotation matrices by their full SO(3) rotation distance.

### 3. No single base or fast-fin phase explains all later collapses

With `f_b = 2.385 s^-1` and `f_fast = 2.862 s^-1`:

\[
\phi_b=\operatorname{frac}(f_b t),\qquad
\phi_f=\operatorname{frac}(f_f t),\qquad
\Delta\phi=\operatorname{frac}[(f_f-f_b)t].
\]

The candidate minima span much of both phase clocks. At the approximate first
onset `t = 1.40`, the clock phases are `phi_b = 0.339`, `phi_f = 0.0068`,
and `Delta phi = 0.6678`. Thus onset is close to a fast-fin clock crossing,
but this coincidence alone is not proof of a trigger.
Previous visits to the same base phase occur near `t=0.981, 0.561, 0.142`,
and the same fast-fin phase near `t=1.051, 0.701, 0.352`. All have ordinary
interval/reference ratios, approximately 0.80--1.02. This further weakens either
single clock as a sufficient trigger; the other fin is in a different phase.

The joint gait repeats after `5T = 2.09644 s`, or six fast-fin cycles. The
local frequency record ends at `t = 2.00652`, before one joint repeat. Relative
phase increases monotonically over this record, so time and beat phase cannot
be separated with these events alone. Also, later bursts occur in a flow that
may already be contaminated. Treat *first birth* and *subsequent amplification*
as different questions. Clock phase is not the local stroke phase at every
surface point: the imposed streamwise traveling-wave phase must also be used.

### 4. The gait-nose interaction remains a stronger candidate than triangle quality alone

The earlier source-faithful prescribed-gait diagnostic on the v1 geometry
reported nose-edge velocity gradients at `t = 1.40` of approximately:

| Gait | Maximum nose-edge velocity difference / edge length (s^-1) |
|---|---:|
| Inline | 2.59 |
| Amplitude | 2.95 |
| Phase | 12.81 |
| Frequency | 17.06 |

This is a surface-motion gradient, **not** fluid vorticity. It supports
investigating the frequency blending region near the nose in combination with
translation, rotation, and IBM stencil changes. It is not a sufficient
threshold: the frequency gradient was even larger near `t = 1.222`, before the
reported onset. Phase modulation also develops poor nose triangles in that
earlier geometric test without the same reported flow failure. Edge flips away
from the nose did not eliminate the observed problem. Do not re-run broad
remeshing or add LES as the first diagnostic intervention.

Prior source: `geometry/repair_candidates/nose_diagnostics/` (the v1 geometry
and source-gait assumptions must be rechecked against the actual remote run).

## Methods and outputs

Run `scripts/audit_frequency_instability_context.py` on either the local raw
root or the remote `power_fix` root. It recognizes the two naming conventions.

- Reads unfiltered 16-column `KINEMATICS.TXT`; repeated times retain the last
  row; decreasing time is rejected rather than silently stitching restarts.
- Checks matching force iterations to establish whether record differences
  correspond to consecutive solver iterations. Extra final force rows are
  allowed; missing intermediate kinematics intervals do not pass the check.
- Samples at 1 ms in physical time, holds each recorded interval over its
  own time interval, and applies a 21-ms median. This prevents adaptive
  record density from biasing the detection.
- Flags ratios below 0.35 after the baseline interval, joins gaps of at most
  12 ms, and retains episodes spanning at least 5 ms.
- Keeps the reported visual onset separate from the automatically detected
  record-spacing events.
- With `RESTART_RIGID`, uses full saved rotations and SLERP between frames;
  never substitutes an integrated yaw for an exact-pose result. No endpoint
  pose is silently extrapolated beyond the saved range.
- With `GRID.IN`, reads coordinates and only the first H5 `U` shape to infer
  grid dimensions. No 3-D H5 array is loaded. COM-to-plane distances and grid
  spacing/subcell position at a nominal nose probe are written. The nose lever
  arm defaults to `x_b=-0.30`; it is not a reconstructed surface point.
- Rigid times use filename frame ID times 0.01 s unless paired rigid-H5 `T`
  values exist. Verify this convention when importing another simulation.

Generated tables:

- `context_histories.csv`: synchronized history, phases, optional pose/grid data;
- `collapse_events.csv`: detected intervals and context at smoothed minima;
- `onset_scalar_control_matches.csv`: independent nearest scalar controls;
- `full_orientation_control_matches.csv`: rotation-space matches when available;
- `same_clock_prior_visits.csv`: earlier base- or fast-clock repeats, not joint
  gait repeats;
- `detection_sensitivity.csv`: sensitivity to the collapse threshold;
- `candidate_dense_frames.csv`: proposed filename-time frame IDs, not validated
  H5-time matches;
- `audit_metadata.json`: provenance, cadence validation, missing inputs, settings.

Generated figures and how to use them:

1. `cross_case_event_context`: identifies which quantities change near onset.
   Vertical dashed line marks the reported `t=1.40`; purple bands mark detected
   frequency collapse intervals. The two frequency domains nearly overlap.
2. `collapse_phase_clocks`: tests phase concentration. Purple points mark
   smoothed minima, the black cross the reported onset, and gray traces the
   complete frequency clock history. Later phases are not independent healthy
   realizations of the first-onset mechanism.
3. `state_threshold_screen`: shows that amplitude can reach similar yaw-proxy
   and spanwise-COM values while maintaining its ordinary step size. Dots mark
   each case at `t=1.40`.
4. `rigid_and_boundary_context` (remote inputs required): separates exact
   orientation and COM distance to the free-slip planes from local grid spacing.

## Immediate remote step

Submit from the repository on Barfoot:

```bash
qsub -A ONRDC37792433 -q standard_lg \
  -v REPO_DIR="$PWD",CASE_ROOT=/p/work/rnuli95/power_fix \
  hpc/h5_analysis/audit_instability_context.pbs
```

Results default to `/p/work/rnuli95/power_fix/frequency_instability_context`.
The job uses the existing `stingray-h5` environment, performs no module switch,
and checks HDF5 compatibility. It gathers histories, rigid files, and grid
metadata only; it does not re-run the flow solver or analyze the 3-D fields.

## Next H5 investigations, in order

1. **Pin down first birth:** inspect all frames around `t=1.34--1.46` with the
   exact saved pose. Record the first suspicious location in both body and lab
   coordinates. Keep negative/healthy frames and report the onset bracket,
   not just the frame with the strongest feature.
2. **Test boundary and grid triggers:** calculate the minimum distance from the
   *deformed surface*, not COM, to both free-slip planes. Extract local cell
   widths/stretching at the nose, sign-change/IBM cells, and first Q feature.
   Compare the old and new frequency grids and same-position control frames.
   COM clearance in this first-stage audit is only a screening quantity.
3. **Test fresh/dead-cell amplification:** compare lab-grid `PSI<0` masks in
   consecutive saved frames, local divergence, velocity and pressure-gradient
   extrema, and surface-normal distance of the feature. At 0.01-s output spacing
   these mask changes aggregate many solver steps; they cannot identify the
   exact single-step stencil failure. Do not use legacy `BLOCK` as solid unless
   its encoding is verified. Compare stable controls with the same operators.
4. **Test combined kinematics:** evaluate the exact local motion
   `U_b(point) = U_COM + Omega x (point-COM) + R^T v_gait` and surface-normal
   velocity, including the curved geometry and nose blend. Determine whether
   the turning side has a special incidence/near-body crossflow condition that
   the phase and amplitude controls never reach simultaneously.
5. **Separate initiation from feedback:** do velocity/divergence/stencil changes
   lead the Q structure, or follow it? Align multiple episodes using absolute
   time, base and fast-fin clocks, then use the healthy part of the *original*
   frequency run only where it genuinely precedes its own first onset.

Only after these tests should a minimal rerun change one factor: local grid or
IBM treatment, a translated initial placement to test grid locking, a domain
change with the same near-body grid, or a controlled motion replay. A smaller
time step alone and extra dissipation can mask an IBM error without explaining it.

The fresh/dead-cell hypothesis is consistent with the numerical mechanisms
studied by [Seo and Mittal (2011)](https://engineering.jhu.edu/fsag/wp-content/uploads/2014/06/JCP_Seo_Mittal_2011_2.pdf),
but their result is not evidence that this particular solver has that defect.

# Rotation smoke result from the supplied log

Input: `/Users/rnuli95/Downloads/frequency_issue/ROTATION_SMOKE.csv`.
The complete log contains 25 physical steps, each with three geometry visits.
Use steps 3306--3326 only: 21 positive-timestep steps covering approximately
t=1.4700000043--1.4800000036. Steps 3327--3330 have negative DT and are excluded.

| Diagnostic | Measured value | Interpretation |
|---|---:|---|
| Rotation gain per physical step | 2.99692588 | Approximately three advances per physical step |
| Individual-step gain range | 2.99484--2.99826 | Consistent across all 21 valid steps |
| Rotation gain per geometry visit | 0.9999999805 | Each visit applies essentially one full DT |
| COM translation gain | 0.999999999999991 | Translation advances once per physical step |
| Body-frame rotation fit residual | 0.0436% | Strong agreement with repeated advancement |
| Maximum raw matrix orthogonality error | 0.00031123 | Small drift, not the source of the factor of three |

The geometry matrix logged after each visit exactly matches the pre-update
matrix (maximum difference zero). The saved matrix is then ahead of the
geometry by approximately one visit's increment. This identifies both the
repeated advance and an output/geometry stage separation in the current path.
It does not independently validate every angular-velocity or boundary-velocity
frame convention.

## Why the original summarizer stopped

There is no within-step disagreement in time or DT. Its generic error was
triggered by `dt <= 0`. At step 3327, DT is -3.557669937e-9. This is caused
by the original diagnostic wrapper suppressing the entire `IO_OUTPUT` call:
`NOUT` therefore remains at 148 after crossing t=1.48. The next adaptive
step tries to land on the already-passed output time and becomes negative.
This is a diagnostic-wrapper defect, not evidence of another flow instability
in the production solver.

The preparation script now leaves the main output call in place and instead
returns from `IO_OUTPUT_T` after advancing `NOUT`, before writing fields. The
summarizer retains positive-DT checks, quarantines the invalid tail explicitly,
and reports analyzed versus logged step counts. Regression checks reproduce
the old stalled clock and verify the corrected clock remains positive.

The valid prefix already establishes `MULTIPLE_ADVANCE_DETECTED`; no new
baseline solver run is required. The next solver change is to compute trial
orientations from one physical start-of-step reference, keeping geometry,
boundary velocity and accepted output consistent. That solver correction has
not been applied by this analysis.

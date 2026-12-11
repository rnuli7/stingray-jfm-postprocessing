# Frequency v2 vs v3: Findings

## Scope

The available local v2 TXT record ends at 2.006521895 s (4.785555 base
periods). V3 continues to 2.800000005 s (6.678 periods). Do not compare their
unmatched final samples as though they were simultaneous. The previously
downloaded remote context report used a longer v2 history; the present force,
power, and kinematics comparisons consistently use the local raw TXT copies.

All quantities below retain raw values, without power despiking or plot-level
anomaly filtering. Repeated coupling records use the final subiteration.
Means are time-integrated, not weighted by the number of adaptive time steps.

## Response Changes

Over the common late interval 1.4 <= t <= 2.006521895 s:

| Quantity | v2 | v3 | Change |
| --- | ---: | ---: | --- |
| Forward velocity, U (L/s) | 1.10450 | 1.18042 | 6.9% higher |
| Spanwise velocity, W (L/s) | 0.66638 | 0.58268 | 12.6% lower |
| Maneuver-aligned reported rate, -Omega_y (1/s) | 0.15975 | 0.35942 | 125% higher |
| Net streamwise force, Fx | -0.004440 | -0.000741 | Much closer to zero |
| Net spanwise force, Fz | 0.022285 | 0.023339 | 4.7% higher |
| Input-power magnitude, abs(Px+Py+Pz) | 0.133796 | 0.110825 | 17.2% lower |

The forward-speed records initially track one another, then v3 maintains a
higher streamwise component over the shared late interval. Spanwise speed is
lower in v3 at matched times, even though its longer record eventually
reaches W = 0.98425 L/s. This does not contradict its slightly higher late
Fz: velocity depends on the complete prior loading history, not just the
late-window force mean. Its early common-window spanwise force is lower.
These are fixed paper-frame components, not swimmer-frame surge/sway speeds.
The planar resultant at the common endpoint is 1.3443 L/s (v2) versus
1.3772 L/s (v3), a much smaller change than either yaw-rate or component
changes alone might suggest.

The v3 reported yaw rate fluctuates around a sustained positive maneuver
rate rather than undergoing the large relative dips seen in v2. However,
the rotation-advance and frame fixes change the relation between reported
angular velocity and actual geometric orientation. The integral of
-Omega_y is a proxy, not a verified heading. At the common endpoint, those
integrals are 18.79 degrees (v2) and 38.06 degrees (v3); they must not be
interpreted as a demonstrated doubling of actual geometric turn angle.

After the v2 endpoint, v3 forward velocity gradually decreases while spanwise
velocity continues increasing. At its own final time, U = 0.99884 L/s and
W = 0.98425 L/s. The histories show continuing reorientation/response
evolution, not an abrupt velocity discontinuity.
The final planar resultant is about 1.4023 L/s, so the decrease in the
streamwise component should not be described as an equivalent loss in total
swimming speed.

## Instability Indicators

The severe late-time signatures are substantially reduced:

| Common late-window diagnostic | v2 | v3 |
| --- | ---: | ---: |
| Largest absolute Fx | 0.12565 | 0.02454 |
| Largest absolute Fz | 0.17955 | 0.06947 |
| Largest input-power magnitude | 5.81160 | 0.22834 |
| Largest power change over 5 ms | 4.33434 | 0.06619 |
| Median solver step, ms | 0.09233 | 0.49791 |

Using the existing step-collapse detector, v2 has six sustained episodes
after t = 1.3 s; v3 has none through its complete 2.8-s record. The lowest
21-ms-smoothed step spacing falls to 8.7% of the pre-onset reference in v2,
but only to 90.6% in v3. Consecutive force iterations and matching force/TXT
times confirm that record spacing represents solver steps in these copies.
Individual short steps are not treated as sustained collapse episodes.

The answer is not that every sharp feature has disappeared. V3 retains
narrow force, acceleration, moment, and power fluctuations. For example,
Fz reaches 0.06947 near t = 1.8493 s, and power reaches 0.22834 near
t = 1.9092 s in the common interval. These are much smaller than the old
extreme spikes, and the new short-time variation is broadly comparable to
the new run's pre-onset scale rather than exhibiting the old escalation.
The initial transient near t = 0.01--0.02 s also remains. The unchanged
startup-ramp issue has not been investigated or corrected here.

## Interpretation and Next Check

The scalar records strongly support suppression of the previous severe
instability signature. They do not certify that every local spurious jet
or immersed-boundary fluctuation has disappeared. Inspect new H5 fields
around t = 1.40--1.46 s, 1.85 s, 1.89--1.91 s, and 1.94--2.00 s, plus a
late v3 frame, using fixed pressure/Q/vorticity ranges. Matching rigid
restarts are needed to verify actual orientation and surface motion.

Do not call the 17.2% reduction an efficiency improvement: the old signal
contains numerical contamination, and the fixes also change power/moment
accumulation and frame handling. This is a corrected-versus-previous solver
comparison, not a controlled physical change to the prescribed gait.

The earlier four-case review unintentionally used default processor power
despiking even though plot-level filters were disabled. Both review drivers
now explicitly disable that separate processing step, and the four-case
review has been regenerated with raw power.

See [methods, tables, and figure links](README.md) and the accompanying CSVs
for reproducible numerical details.

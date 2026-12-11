# Previous vs Corrected Frequency Run

Common raw-data interval ends at t=2.006521895 s, t/T=4.785555. The current local v2 TXT copy is shorter than the later remote-context history reviewed previously; no unmatched late endpoint is used here. All force/power/moment values use the final coupling subiteration. Power components are NOT despiked: P_input=abs(Px+Py+Pz). All histories are plotted without anomaly removal or approved-window clipping.

## Matched Endpoint

| case | time | cycle | U_forward | U_lateral_maneuver | yaw_rate_maneuver | yaw_angle_maneuver_deg | U_horizontal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| freq_v2 | 2.00652 | 4.78555 | 1.0715 | 0.811795 | 0.250798 | 18.7947 | 1.34429 |
| freq_v3 | 2.00652 | 4.78555 | 1.1628 | 0.737873 | 0.397048 | 38.0611 | 1.37716 |

## Common Post-Onset Means

Time-integrated means over 1.4 <= t <= 2.006521895 s, not record-count means.

| metric | freq_v2 | freq_v3 | change_percent |
| --- | --- | --- | --- |
| Fx | -0.00444002 | -0.000740528 | -83.3215 |
| Fz | 0.0222851 | 0.0233389 | 4.72852 |
| P_input | 0.133796 | 0.110825 | -17.1682 |
| U_forward | 1.1045 | 1.18042 | 6.87303 |
| U_lateral_maneuver | 0.666381 | 0.582676 | -12.561 |
| yaw_moment_signed | 0.000258122 | 0.000676098 | 161.93 |
| yaw_rate_maneuver | 0.159751 | 0.359421 | 124.988 |

## Raw Peak and Short-Time Change Checks

| case | metric | max_abs | max_abs_change_5ms | peak_time |
| --- | --- | --- | --- | --- |
| freq_v2 | Fx | 0.125653 | 0.122369 | 1.41377 |
| freq_v2 | Fz | 0.179553 | 0.141786 | 1.87072 |
| freq_v2 | P_input | 5.8116 | 4.33434 | 1.97179 |
| freq_v3 | Fx | 0.0245435 | 0.0176894 | 1.70912 |
| freq_v3 | Fz | 0.0694748 | 0.0300102 | 1.84932 |
| freq_v3 | P_input | 0.228342 | 0.0661884 | 1.90917 |

## Step-Size Checks

| case | end_time | reference_dt | collapse_count | common_post_onset_min_dt | common_post_onset_median_dt | min_smoothed_dt_ratio_after_1p3 |
| --- | --- | --- | --- | --- | --- | --- |
| freq_v2 | 2.00652 | 0.000490726 | 6 | 3.5368e-05 | 9.2331e-05 | 0.086641 |
| freq_v3 | 2.8 | 0.000524038 | 0 | 0.000340667 | 0.000497909 | 0.905995 |

Force iterations are consecutive and their times match KINEMATICS, so saved record spacing represents solver steps in these copies. The existing collapse detector uses a 21-ms running median on a 1-ms physical-time grid; reference spacing is its median over 0.8--1.3 s. A collapse is below 0.35 reference after 1.3 s, lasting at least 5 ms; gaps up to 12 ms are merged. This smoothing is solely for event detection, not removal of signal values. See episode CSV.

Short-time changes compare interpolated raw signals 5 ms apart on a 0.1-ms uniform grid; native extrema are retained separately. These statistics detect rapid variation, not its physical or numerical cause. The cycle-comparison dotted line marks the end of the common raw record; history dotted lines mark the old t=1.4-s onset. Cycle markers after the common record belong only to v3.

## Interpretation Limits

The solver changes alter rotation, frame handling, fin classification and power/moment accumulation. Differences are changes in the recorded simulation response, not a controlled measurement of one isolated fix or a validated efficiency gain. Reported -Omega_y is compared as saved; its time integral is a proxy, not the actual heading. The old orientation advanced inconsistently with its saved rates; do not scale v2 rates to compensate. No new H5 or rigid restarts are present, so smooth global histories alone cannot prove complete removal of a local jet.

The earlier four-case review inadvertently retained the processor's default one-sided power despiking, despite disabling plot-level filters. That processing option has now been exposed and disabled in both review drivers; the review suite is regenerated with raw power.

## Figures

- [completed cycle comparison](completed_cycle_comparison.pdf)
- [corrected raw loads closeup](corrected_raw_loads_closeup.pdf)
- [raw force moment power](raw_force_moment_power.pdf)
- [raw force moment power after 1p3s](raw_force_moment_power_after_1p3s.pdf)
- [response histories](response_histories.pdf)
- [step spacing and acceleration](step_spacing_and_acceleration.pdf)

# Corrected Frequency Review

Frequency uses the corrected freq_v3 solver; Inline, Amplitude and Phase use the older solver. These overlays are diagnostic trend comparisons, not a like-for-like corrected manuscript dataset. No anomaly filtering or old frequency cutoff is applied. Histories retain each full record. Primary aggregate comparisons use complete base cycles 1 through 5 (1 <= t/T <= 6); legacy scalar bars use the last common complete cycle (5 <= t/T <= 6). Cycle-resolved plots also show the startup cycle. Phase conditioning uses the base period for all cases, with additional modified-fin and beat-phase diagnostics for Frequency.

Open [the plot catalog](index.html) to browse all static figures.

## Start Here

- [Kinematics and full trajectory](figures/diagnostics/startup_asymmetry_study/legacy_recreated/trajectory/trajectory_velocity_comparison.pdf)
- [Streamwise force cycle averages](figures/diagnostics/startup_asymmetry_study/legacy_recreated/force/force_x_fin_cycle_averages.pdf)
- [Spanwise force cycle averages](figures/diagnostics/startup_asymmetry_study/legacy_recreated/force/force_z_fin_cycle_averages.pdf)
- [Fin-wise power cycle averages](figures/diagnostics/startup_asymmetry_study/legacy_recreated/power/power_fin_cycle_averages.pdf)
- [Yaw cycle response](figures/diagnostics/startup_asymmetry_study/legacy_recreated/kinematics/yaw_cycle_variation.pdf)
- [Base-period force and moment phases](figures/diagnostics/startup_asymmetry_study/phase_analysis/base_period/phase_force_moment.pdf)
- [Normalized cause-response chain](figures/diagnostics/startup_asymmetry_study/phase_analysis/base_period/gait_response/normalized_cause_response_chain.pdf)

## Methods and Limits

Paper axes reverse simulation x and z. Forward speed is -Ux; maneuver velocity is -Uz; maneuver-aligned yaw rate is -OMGy. Yaw angle is the time integral of yaw rate, not an independently recovered attitude. Repeated force/power/moment coupling records use the final subiteration. Input power follows the existing |Px+Py+Pz| convention; it is not a new metabolic or efficiency model. Cycle means integrate the signal over completed base cycles. Absolute force imbalance uses mean |Fz,R| minus mean |Fz,L|. Filtered acceleration figures are explicitly smoothed companion views; unfiltered histories remain in kinematics. Prescribed gait is reconstructed from the archived fish.UCD and existing gait model (including its documented startup-derivative limitation), assuming unchanged prescribed geometry/parameters. No freq_v3 H5 or rigid restart files were provided: these figures cannot certify removal of the spurious jet or provide new pressure/vortex visualizations.

Static plots: 240. Animation frames: 278.

Reproduce from the repository root:

```sh
PYTHONPATH=src python3 scripts/review_freq_v3.py --paths configs/paths.local.yaml
```

All outputs are isolated here; manuscript figures and processed data are unchanged.
See `run_metadata.json`, `record_audit.csv`, `endpoint_summary.csv`, and `logs/`.

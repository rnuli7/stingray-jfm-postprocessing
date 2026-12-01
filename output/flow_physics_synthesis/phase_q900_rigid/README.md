# Corrected flow-physics synthesis

All quantitative surface metrics use the calibrated 0.5-grid-cell pressure
offset and the exact saved rigid pose. The calculation and interpretation are
documented in `docs/corrected_flow_physics_report.md`.

## Recommended figures

- `surface_pressure_yaw_pathways`: total pressure yaw moment and its
  streamwise- and maneuver-force pathways.
- `surface_pressure_yaw_fin_decomposition`: cancellation between the turn- and
  opposite-fin moments.
- `surface_pressure_yaw_fore_aft_decomposition`: anterior/posterior moment
  cancellation.
- `flow_phase_state_matrix`: raw cross-stage state at the four base phases.
- `flow_cause_response_phase_chain`: within-case phase variation after
  mean-centering and amplitude normalization.
- `pressure_offset_sensitivity`: force validation and moment-offset audit.

`circulation_rank_robustness` demonstrates that independently ranked local
sections are not homologous. The circulation row in the state matrix and cause
chain, together with `section_circulation_*`, is diagnostic only and should not
support manuscript claims until matched sections pass the inline-symmetry gate.


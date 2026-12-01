# Corrected body-frame flow atlases

The atlases combine corrected surface-loading VTKs and common-threshold
\(Q=900\) VTKs in the paper body frame. Every panel uses the same crop and
scalar range. VTK reads the binary data; Matplotlib produces a deterministic
top projection without an off-screen OpenGL dependency.

- `phase_atlas_pressure_q`: pressure footprint plus projected Q topology.
- `phase_atlas_moment_q`: maneuver-signed pressure-yaw moment density plus Q.
- `phase_atlas_omega_q`: Q topology colored by signed streamwise body
  vorticity.
- `yaw_contrast_*`: the calibrated adverse and favorable pressure-yaw phases
  selected independently within each case.

Figure-by-figure explanations, selected phase extrema, and slide-ready bullet
points are provided in `PRESENTATION_NOTES.md`.

The surface VTK scalar maps use the stored 0.75-cell pressure sample, whereas
the quantitative synthesis uses the calibrated 0.5-cell integrals. See
`render_metadata.json` and `docs/corrected_flow_physics_report.md`.

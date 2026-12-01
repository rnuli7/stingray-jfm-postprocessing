# Stingray maneuvering analysis and figure catalog

This document is the running explanation of the post-processing journey. It
records what each figure measures, how it is calculated, what physical question
it addresses, and what limitations apply. Update the observation paragraphs
after every approved data run so that figure selection and manuscript claims
remain traceable to the analysis.

The current corrected results and their interpretation are summarized in
`docs/corrected_flow_physics_report.md`. That report supersedes the provisional
observations from the yaw-only coordinate reconstruction.

## 1. Common conventions

- Time is normalized by the base undulation period, (t/T), and phase is
  (phi_b=(t/T)\bmod 1).
- The turn side is the intended maneuver side; the opposite side is its
  bilateral counterpart. A bilateral activity asymmetry is

  \[
  A_q=\frac{q_{\mathrm{turn}}-q_{\mathrm{opp}}}
  {q_{\mathrm{turn}}+q_{\mathrm{opp}}}.
  \]

  Negative (A_q) means greater magnitude on the opposite side.
- Surface pressure force and yaw moment use

  \[
  \mathrm d\boldsymbol F_p=-(p-p_{\mathrm{ref}})\boldsymbol n\,\mathrm dA,
  \qquad
  \mathrm dM_y=r_z\,\mathrm dF_x-r_x\,\mathrm dF_z.
  \]

- Maneuver-positive quantities carry the superscript (s). The pressure yaw
  moment is decomposed as

  \[
  M^s_{y,p}=M^s_{y,p;F_x}+M^s_{y,p;F_z}.
  \]

- Every spatial partition and body-frame vector uses the exact saved rigid
  transform

  \[
  \boldsymbol x_b=R_{lb}(\boldsymbol x_{lab}-\boldsymbol C),
  \qquad
  \boldsymbol x_{lab}=R_{lb}^{T}\boldsymbol x_b+\boldsymbol C,
  \]

  where (R_{lb}=\mathtt{ROT\_MATX\_S}) is read from the matching
  `RIGID########_POSITION.DAT`. Consistent with `gait.F90`, the left/modified
  fin is (z_b\geq0), the right fin is (z_b<0), and the intended turn side is
  (z_b<0). Thus the modified-fin and turn-side labels are not synonymous.

- Every cross-case flow comparison uses the same (Q_0=900), four-cell body
  exclusion, 128-voxel minimum component, camera, crop, and colour range.
- The frequency-rerun data are labelled `freq_v2` in diagnostics. The label can
  become “Frequency” in manuscript figures only after that run is accepted as
  the replacement frequency dataset.

## 2. Stage A: prescribed gait, geometry, and input asymmetry

### Gait base and displacement/velocity maps

**Question.** What kinematic change is supplied to the fluid?

**Method.** The source-faithful Fortran gait is evaluated on the UCD stingray
surface. Displacement and velocity are area-averaged over each fin and
arc-length averaged along the curved trailing edge. The TE RMS quantities are
computed along the extracted edge, rather than at a single spanwise station.

**How to read.** Compare the two fins at common base phase. Amplitude modulation
changes motion scale, phase modulation changes timing, and frequency modulation
changes both local velocity and the progressive relative phase.

**Manuscript role.** This is the input block of the causal chain. It should
precede force, moment, power, and flow-field evidence.

**Caution.** A single nominal trailing-edge amplitude or velocity cannot
represent the curved edge and spatial envelope. Retain area- and edge-averaged
definitions in the caption or methods.

## 3. Stage B: vehicle response and hydrodynamic output

### Velocity, trajectory, acceleration, force, yaw rate, and power

**Question.** What maneuver and performance penalty does each prescribed gait
produce?

**Method.** Time histories start at (t/T=0). Completed-cycle averages are
formed over common base-period intervals; evolving startup cases are shown
cycle by cycle rather than reduced to one steady mean. The yaw response is
represented by (omega_y), while yaw angle is retained for accumulated heading.

**How to read.** Use force and acceleration for instantaneous response, cycle
impulse for accumulated translation, pressure/total moment and yaw rate for
reorientation, and input power/energy for cost.

**Manuscript role.** These figures define the observations that the subsequent
pressure and vortex analysis must explain.

**Caution.** A favorable lateral-force response does not guarantee a favorable
yaw response. Translation and reorientation have different moment arms and can
be driven by different pressure regions.

## 4. Stage C: surface-pressure loading

### Surface pressure and yaw-authority decomposition

**Question.** Where on the swimmer is the force generated, and how does that
loading create or oppose yaw?

**Method.** The body is the closed (Psi=0) isosurface. Quantitative pressure
integrals use the calibrated 0.5-grid-cell offset into the fluid and are
referenced by the outer-ROI pressure. The exported primary surface VTK stores
the 0.75-cell sample and is used for spatial visualization. Triangle forces
and moments are integrated over left/right
and anterior/posterior material-frame regions. The region coordinates are
calculated with the saved full rotation matrix, not a lab-fixed plane or a
yaw-only approximation. Offset calibration and force-history validation are
retained as audit products.

**VTK source.** `phase/surfaces/<case>_frame_<id>.vtk` contains cell fields:

- `pressure_gauge`: (p-p_{\mathrm{ref}}), for suction/loading maps;
- `pressure_force_paper`: local pressure-force vector;
- `My_pressure`: per-triangle yaw-moment contribution; divide by
  `surface_area` and multiply by the maneuver sign for a comparable moment
  density map;
- `My_pressure_from_Fx` and `My_pressure_from_Fz`: the two moment pathways;
- `x_body_sim`, `y_body_sim`, `z_body_sim`, paper-frame counterparts, and
  complementary left/right and anterior/posterior indicators.

**How to read.** A strong suction patch is dynamically important only when its
force direction and lever arm produce the observed sign of (M_y^s). Compare
`pressure_gauge` with `My_pressure`, then use the two component maps to identify
whether streamwise or maneuver-force loading controls the total.

**Manuscript role.** This is the bridge between the flow structures and vehicle
response.

**Caution.** The surface result is pressure loading only. The comparison with
the solver total moment is diagnostic because the solver history includes all
hydrodynamic contributions.

## 5. Stage D: global vortex survey

### `vortex_phase_activity`

**Question.** How much thresholded vortex activity exists, and how is it divided
between the two sides?

**Method.** The retained domain (Omega_Q^*) is the union of connected regions
satisfying (Q>900), (lambda_2<0), the four-cell body exclusion, and the
128-voxel minimum. The metrics are

\[
I_Q=\int_{\Omega_Q^*}Q\,\mathrm dV,
\qquad
\mathcal E_\omega=\int_{\Omega_Q^*}\frac12
|\boldsymbol\omega|^2\,\mathrm dV.
\]

**Current status.** The survey has been regenerated from matching full rigid
restarts. The inline validation gives \(\max|A_Q|=0.0149\) and
\(\max|A_{\mathcal E_\omega}|=0.0120\). Amplitude modulation has the strongest
persistent Q bias (0.104--0.392), phase modulation reverses sign
(-0.149--0.030), and frequency has the largest total activity but a modest,
phase-varying bilateral bias (-0.022--0.126).

**Interpretation.** (I_Q) and (mathcal E_\omega) quantify activity and
topology. They are not circulation and do not determine the sign of yaw.

### `vortex_pressure_yaw_linkage`

**Question.** Does bilateral unsigned vortex activity directly predict the
pressure yaw moment?

**Current status.** The corrected result shows that unsigned Q and enstrophy
activity do not map monotonically to pressure yaw moment. Use the global survey
to quantify vortex amount and the pressure decomposition to determine yaw
authority; signed structure identity and placement are still needed to bridge
the two.

**Manuscript role.** This figure motivates signed circulation, core position,
and pressure-footprint analysis. It should not be used to claim that greater
unsigned activity causes yaw.

### `dominant_vortex_centroid_phase_map`

**Question.** Where are the strongest retained structures, and where should
quantitative sections be placed?

**Method.** At each phase and side, the component with largest (I_Q) is shown
in the full saved swimmer frame.

**Caution.** Components are independently ranked at every phase. A jump can
indicate an identity switch rather than motion of one vortex. Use this figure
for section selection, not temporal vortex tracking.

## 6. Stage E: component-normal sections and circulation

### Method

For every reviewed component, construct a plane through the (Q)-weighted
centroid and normal to the component principal axis. The normal is given a
deterministic sign along its dominant body coordinate. Interpolate (Q),
(lambda_2), pressure, velocity, and vorticity onto a regular plane. Select the
connected region nearest the component centroid satisfying (Q>900),
(lambda_2<0), and the fluid/body mask. Then calculate

\[
\Gamma_n=\int_{A_c}\boldsymbol\omega\mathbin{\cdot}\boldsymbol n\,\mathrm dA.
\]

Positive, negative, signed, and absolute integrals are stored separately. The
in-plane velocity removes swimmer translation and the local rigid yaw velocity.

### `plane_normal_vorticity_yaw_contrast_<case>`

**Question.** How do the dominant turn- and opposite-side cores differ between
the most favorable and most adverse pressure-yaw phases?

**Visual encoding.** Colour is (omega_n), the solid contour is the connected
integration core, the dotted contour is (Q=900), and arrows are body-relative
in-plane velocity. One global vorticity limit and vector scale are used.

**Manuscript role.** Use one 2-by-2 panel per modulated gait: adverse/favorable
phase by turn/opposite side. The full four-phase atlases belong in the appendix.

### `section_circulation_phase`

**Question.** Does the signed local circulation recover the phase-dependent
loading that unsigned three-dimensional activity could not explain?

**Metrics.** The first two panels show dominant-core circulation magnitude on
each side. The bilateral measures are

\[
A_{|\Gamma|}=\frac{|\Gamma_\mathrm{turn}|-|\Gamma_\mathrm{opp}|}
{|\Gamma_\mathrm{turn}|+|\Gamma_\mathrm{opp}|},
\qquad
S_\Gamma=\frac{\Gamma_\mathrm{turn}+\Gamma_\mathrm{opp}}
{|\Gamma_\mathrm{turn}|+|\Gamma_\mathrm{opp}|}.
\]

**Caution.** Rank-one sections on the two fins often select different physical
structures and plane orientations. The top-three aggregate also fails the
inline-symmetry gate. The circulation plots are diagnostic only until LEV,
TEV, tip, or detached-wake structures are matched on common mirrored planes or
tracked by identity.

### `section_circulation_pressure_linkage`

**Question.** Which circulation imbalance accompanies each pressure-moment
pathway?

**How to read.** Compare (A_{|\Gamma|}) with total (M^s_{y,p}) and its
(F_x)- and (F_z)-derived components at the same phase. Agreement in phase,
sign, core position, and pressure footprint supports the proposed mechanism;
correlation alone does not prove it.

## 7. Co-registered ParaView flow figures

The section analyzer writes three compatible VTK products:

1. existing `phase/surfaces/*.vtk`: body pressure and moment density;
2. `q_surfaces/*.vtk`: retained (Q=900) topology, with body-frame vorticity;
3. `sections/*.vtk`: local (Q), (lambda_2), (omega_n), pressure, core mask,
   and body-relative in-plane velocity.

All use simulation/world coordinates and can be loaded together without a
transform. Use `scripts/paraview_render_phase_flow.py` to create four
standardized views per selected core:

- top-view surface pressure;
- top-view maneuver-signed yaw-moment density,
  (-\mathrm dM_y/\mathrm dA) for this study;
- surface pressure plus translucent (Q=900) topology;
- plane-normal vorticity viewed normal to the section, with the core boundary.

Freeze pressure, moment, and vorticity colour ranges from robust limits over
all 16 phase frames before final rendering. Do not auto-rescale per panel.
`output/vortex_phase_analysis/phase_q900_rigid/flow_visualization_plan.csv` identifies
the favorable/adverse rank-one sections selected for the main figures and the
remaining phase-context views intended for the appendix. The explicit
`figure_role`, `yaw_classification`, and `expected_section_key` columns can be
used to automate this selection without inferring it from row order.

A single standardized rendering is generated with

```bash
pvpython scripts/paraview_render_phase_flow.py \
  --surface /path/to/phase/surfaces/startup_amp_frame_00084.vtk \
  --q-surface /path/to/sections/startup_amp/q_surfaces/startup_amp_frame_00084_q900.vtk \
  --section /path/to/sections/startup_amp/sections/startup_amp_frame_00084_turn_r01_c0071.vtk \
  --metrics /path/to/sections/startup_amp/vortex_section_metrics.csv \
  --section-key startup_amp_frame_00084_turn_r01_c0071 \
  --output-dir /path/to/rendered \
  --pressure-limit PRESSURE_LIMIT \
  --moment-limit MOMENT_DENSITY_LIMIT \
  --vorticity-limit VORTICITY_LIMIT
```

The moment view uses the existing VTK arrays to calculate the maneuver-signed
moment density as `-My_pressure/surface_area`; the original surface VTK files
do not need to be regenerated.

### Recommended main-text flow composition

**Flow figure 1: phase-matched loading and topology.** Four columns are inline,
amplitude, phase, and frequency. Use one or two shared base phases at which the
case-to-case pressure-yaw response separates most clearly. Show the
pressure-coloured body plus translucent (Q=900) structures. Put the complete
four-phase common-clock atlas in the appendix. This is the fair cross-case
comparison; do not label a common phase favorable or adverse when its moment
sign differs among cases.

**Flow figure 2: favorable/adverse local mechanism.** For each modulation, use
a 2-by-2 figure: that case's most favorable and most adverse pressure-yaw phase
by turn/opposite section. Show (omega_n), the integration-core boundary, and
sparse relative-velocity vectors. State (phi_b) in every panel because these
extrema need not occur at the same phase in different cases. Place the
corresponding pressure/moment surface inset beside the section only when it
identifies the linked suction patch.

**Flow figure 3: quantitative linkage.** Pair the pressure-pathway and fin-wise
moment decompositions with a compact subset of pressure/Q views where the two
moment pathways reinforce or cancel. Do not place the current bilateral
circulation comparison in the causal chain until homologous structures pass the
inline validation.

## 8. Stage F: wake consequence

After the near-body mechanism is established, use body-aligned downstream
planes to quantify streamwise-vorticity circulation, wake deflection, lateral
momentum flux, and angular-momentum flux. These are momentum-flux diagnostics
until pressure, storage, and side-boundary terms close a control-volume budget.

## 9. Reproduction commands

First validate the corrected moving partitions on the amplitude frame at
(t=0.84). This writes a separate smoke result and does not overwrite the
canonical phase surfaces:

```bash
qsub -v REPO_DIR="$PWD",SELECTION_SET=phase,CASE_FILTER=startup_amp,EVENT_FILTER=base_phase_00_over_4,OUTPUT_DIR=/p/work/rnuli95/power_fix/flow_surface_loading/startup_asymmetry_study_freq_v2/body_frame_check_amp084 hpc/h5_analysis/analyze_surface_loading.pbs
```

In ParaView, colour the regenerated surface by `left_fin_indicator` and add a
zero contour of `z_body_sim`; the two boundaries must coincide and rotate with
the swimmer. Repeat with `anterior_indicator` and `x_body_sim=0`. Confirm that
`left_fin_indicator=1` lies on (z_b>=0), as prescribed in `gait.F90`.

After that audit passes, regenerate the canonical phase surface and vortex
inputs in dependency order:

```bash
qsub -v REPO_DIR="$PWD",SELECTION_SET=phase hpc/h5_analysis/analyze_surface_loading.pbs
qsub -v REPO_DIR="$PWD",BODY_EXCLUSION_CELLS=4.0,MIN_COMPONENT_VOXELS=128,Q_THRESHOLD=900,OUTPUT_ROOT=/p/work/rnuli95/power_fix/flow_vortex_linkage/startup_asymmetry_study_freq_v2/smoke_fixed_q900_rigid hpc/h5_analysis/analyze_vortex_smoke.pbs
qsub -v REPO_DIR="$PWD" hpc/h5_analysis/analyze_vortex_phase.pbs
```

Run the fixed-Q phase survey only after the corrected smoke set reproduces the
inline symmetry, four-cell exclusion-distance, and side-specific component
checks. If it does not, reopen the threshold/exclusion calibration rather than
carrying the old acceptance forward.

Build the component review and current analytical figures:

```bash
PYTHONPATH=src python3 scripts/plot_vortex_phase_results.py \
  --vortex-dir /path/to/phase_q900 \
  --surface-results /path/to/phase \
  --output-dir output/vortex_phase_analysis/phase_q900_rigid
```

Submit section and Q-surface extraction on the cluster:

```bash
qsub -v REPO_DIR="$PWD" hpc/h5_analysis/analyze_vortex_sections.pbs
```

After downloading the section output, generate analytical and slice figures:

```bash
PYTHONPATH=src python3 scripts/plot_vortex_section_results.py \
  --section-root /path/to/component_sections_q900 \
  --surface-results /path/to/phase \
  --output-dir output/vortex_section_analysis/phase_q900_rigid
```

Generate the corrected synthesis and deterministic body-frame flow atlases:

```bash
PYTHONPATH=src python3 scripts/plot_flow_physics_synthesis.py \
  --phase-results /path/to/phase \
  --phase-summary /path/to/component_sections_q900/review/vortex_phase_summary.csv \
  --section-metrics output/vortex_section_analysis/phase_q900_rigid/vortex_section_metrics_all_cases.csv \
  --section-bilateral output/vortex_section_analysis/phase_q900_rigid/vortex_section_bilateral_all_cases.csv \
  --output-dir output/flow_physics_synthesis/phase_q900_rigid

PYTHONPATH=src python3 scripts/render_vortex_pressure_atlas.py \
  --phase-results /path/to/phase \
  --section-root /path/to/component_sections_q900 \
  --output-dir output/flow_visualizations/phase_q900_rigid
```

## 10. Validation gates

1. Inline global vortex asymmetry and pressure moment should remain near zero.
   Bilateral circulation may be interpreted only after matched sections also
   satisfy this gate.
2. Section results must be insensitive to moderate plane-size and resolution
   changes.
3. The selected connected core must coincide with the intended structure in
   the three-dimensional (Q) rendering.
4. LEV/TEV/tip labels must remain physically consistent between phases before
   phase-lag or tracking claims are made.
5. Pressure, (Q), and vorticity colours must use frozen cross-case ranges.
6. Frequency frames must remain within the approved clean interval.
7. A proposed cause-and-effect link must agree in phase, sign, position, and
   loading pathway, not only by visual proximity or correlation.

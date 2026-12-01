# Corrected phase-resolved flow-physics report

This report records the methods, validation results, physical interpretation,
and recommended use of the corrected phase-resolved surface-loading and vortex
analyses. All spatial partitions use the complete rigid-body pose saved by the
solver. The report applies to the downloaded result sets
`phase`, `phase_q900`, and `component_sections_q900` received on 3 November
2026.

Generated products are organized as follows:

- global vortex figures: `output/vortex_phase_analysis/phase_q900_rigid`;
- local section figures: `output/vortex_section_analysis/phase_q900_rigid`;
- pressure/cause-response synthesis: `output/flow_physics_synthesis/phase_q900_rigid`;
- body-frame flow atlases: `output/flow_visualizations/phase_q900_rigid`.

## 1. Executive findings

1. The corrected datasets pass the rigid-pose, surface-validity, and frame-count
   checks. All 16 phase-matched surface frames, all 16 fixed-threshold vortex
   frames, and all 96 local sections were processed successfully.
2. The inline case provides a strong bilateral validation of the global vortex
   calculation: its maximum absolute Q-activity asymmetry is 0.0149 and its
   maximum absolute enstrophy asymmetry is 0.0120.
3. Amplitude modulation produces the clearest persistent bilateral bias in the
   retained vortex field. Its Q-activity asymmetry decreases from 0.392 at
   \(\phi_b=0\) to 0.104 at \(\phi_b=3/4\), but remains positive at all four
   phases.
4. Phase modulation produces a sign-changing vortex asymmetry, while the
   frequency case has the largest total retained vortex activity but only a
   weak, phase-varying bilateral bias. Vortex amount and yaw authority are
   therefore distinct quantities.
5. Pressure yaw authority is a small residual of much larger opposing
   contributions from the two fins. The streamwise-force and maneuver-force
   moment pathways also frequently oppose one another. This cancellation is
   the most direct explanation for why strong vortex activity or lateral force
   does not necessarily produce a strong favorable yaw response.
6. The independently ranked component-normal sections are not homologous
   between fins. Their circulation integrals are numerically complete, but the
   rank-one and top-three bilateral comparisons fail the inline-symmetry gate.
   These figures may illustrate local vortex anatomy; they must not yet be used
   to claim a quantitative circulation imbalance.

## 2. Coordinate and sign conventions

The exact saved transform is used for every surface vertex, vortex voxel, and
regional classification:

\[
\boldsymbol{x}_b=R_{lb}(\boldsymbol{x}_{lab}-\boldsymbol{C}),
\qquad
\boldsymbol{x}_{lab}=R_{lb}^{T}\boldsymbol{x}_b+\boldsymbol{C},
\]

where \(R_{lb}=\mathtt{ROT\_MATX\_S}\) and \(\boldsymbol C\) are read from the
matching `RESTART_RIGID/RIGID########_POSITION.DAT` file. This convention is
the inverse of the swimmer-to-lab operation in `gait.F90`.

In the solver body frame, the left/modified fin is \(z_b\geq0\), the right fin
is \(z_b<0\), and the intended turn side is the right fin. Paper coordinates
are \(x=-x_{b,sim}\), \(y=y_{b,sim}\), and \(z=-z_{b,sim}\). The modified-fin
and turn-side labels are consequently not interchangeable.

The bilateral asymmetry of a non-negative activity \(q\) is

\[
A_q=\frac{q_{\mathrm{turn}}-q_{\mathrm{opp}}}
{q_{\mathrm{turn}}+q_{\mathrm{opp}}}.
\]

Positive values indicate greater activity on the intended turn side. The
maneuver sign is applied to yaw moment, yaw rate, and yaw angular acceleration
so that positive values denote the intended maneuver direction.

## 3. Input gait metric

For each fin, the trailing-edge activity is the arc-length-weighted mean-square
trailing-edge velocity,

\[
Q_{\mathrm{TE},f}=
\frac{\int_{\mathcal E_f}v_{\mathrm{TE}}^2\,\mathrm ds}
{\int_{\mathcal E_f}\mathrm ds},
\qquad
A_{Q_{\mathrm{TE}}}=
\frac{Q_{\mathrm{TE,turn}}-Q_{\mathrm{TE,opp}}}
{Q_{\mathrm{TE,turn}}+Q_{\mathrm{TE,opp}}}.
\]

This metric preserves variation along the curved trailing edge and the body
amplitude envelope. It is an input-activity measure, not a hydrodynamic force
or circulation. The amplitude case has an almost phase-independent
\(A_{Q_{\mathrm{TE}}}\simeq-0.177\), whereas the frequency case varies from
-0.229 to -0.117 over the four base phases because the two fin clocks slip.

## 4. Global vortex calculation

The velocity-gradient tensor is decomposed into strain and rotation tensors,
\(S\) and \(\Omega\), and

\[
Q=\frac12\left(\lVert\Omega\rVert^2-\lVert S\rVert^2\right).
\]

The retained vortex domain \(\Omega_Q^*\) contains connected regions satisfying
all of the following:

- \(Q>900\);
- \(\lambda_2<0\);
- distance from the immersed body greater than four grid cells;
- at least 128 connected voxels.

The common threshold, exclusion distance, and component size are fixed for all
cases and phases. The reported global measures are

\[
I_Q=\int_{\Omega_Q^*}Q\,\mathrm dV,
\qquad
\mathcal E_\omega=\int_{\Omega_Q^*}
\frac12\lvert\boldsymbol\omega\rvert^2\,\mathrm dV.
\]

These are unsigned activity measures. They quantify how much rotationally
dominated flow is retained, but neither quantity specifies vortex rotation
sign, moment arm, or yaw direction.

### Global-vortex observations

| Case | \(A_Q\) over the four phases | Interpretation |
|---|---:|---|
| Inline | 0.0003 to 0.0149 | Bilaterally balanced; validates the moving side partition. |
| Amplitude | 0.104 to 0.392 | Strongest persistent turn-side Q bias, decaying across the sampled cycle. |
| Phase | -0.149 to 0.030 | Alternating side dominance, consistent with a timing-controlled mechanism. |
| Frequency | -0.022 to 0.126 | Large total activity with weak or reversing bilateral bias. |

The amplitude result is especially informative. Its input activity is greater
on the modified/opposite fin, but its retained Q activity is greater on the
turn side. This sign difference is present after applying the verified rigid
transform and is not a left/right coding reversal. It shows that local input
activity does not map directly to same-side thresholded vortex amount; vortex
transport, interaction, and the spatial threshold all intervene.

The frequency case has the highest \(I_Q\) at all four sampled phases
(approximately 23.8--26.4), yet its bilateral Q asymmetry is modest. Its strong
vehicle response cannot be explained by a simple excess of vortex volume on
one side. The relative phase slip and placement of signed structures must be
considered.

## 5. Surface pressure and yaw authority

Pressure force and yaw moment are integrated triangle by triangle:

\[
\mathrm d\boldsymbol F_p=-(p-p_{\mathrm{ref}})\boldsymbol n\,\mathrm dA,
\qquad
\mathrm dM_{y,p}=r_z\,\mathrm dF_x-r_x\,\mathrm dF_z.
\]

The maneuver-signed pressure moment is decomposed into force pathways,

\[
M^s_{y,p}=M^s_{y,p;F_x}+M^s_{y,p;F_z},
\]

and into material-frame fin and fore/aft regions. The quantitative plots use
the pooled calibration recommendation of 0.5 grid cells into the fluid. At this
offset the median reconstructed-force error is 2.7% for phase, 3.7% for
frequency, 4.9% for inline, and 6.7% for amplitude. The binary surface VTKs
store the originally selected 0.75-cell pressure sample, so their pressure and
moment maps are spatial visualizations rather than the exact cellwise field
used by the 0.5-cell quantitative integrals.

The normalized fin-moment imbalance is

\[
A_{|M|,p}=\frac{|M^s_{y,p,\mathrm{opp}}|-|M^s_{y,p,\mathrm{turn}}|}
{|M^s_{y,p,\mathrm{opp}}|+|M^s_{y,p,\mathrm{turn}}|}.
\]

It is zero when the opposed fin moments cancel in magnitude and positive when
the favorable opposite-fin contribution is larger.

### Loading observations

The two fins generate large opposed yaw moments. For example, at
\(\phi_b=1/2\) in the amplitude case,

\[
M^s_{y,p,\mathrm{turn}}=-0.00617,
\qquad
M^s_{y,p,\mathrm{opp}}=0.00832,
\qquad
M^s_{y,p}=0.00215.
\]

The same cancellation is nearly exact for inline swimming. At \(\phi_b=0\),
the two fin contributions are -0.01011 and 0.01025, leaving
\(M^s_{y,p}=1.41\times10^{-4}\). Inline symmetry therefore appears in both the
global vortex metrics and the integrated loading.

The force pathways can also oppose. At \(\phi_b=1/4\) in the amplitude case,

\[
M^s_{y,p;F_x}=-0.00492,
\qquad
M^s_{y,p;F_z}=0.00524,
\]

so their residual is only 0.00032. In the frequency case at \(\phi_b=0\), the
corresponding values are 0.00825 and -0.00451, yielding a favorable residual
of 0.00374. These examples show why maneuvering force, thrust, and yaw moment
must be discussed separately: force direction and moment arm determine whether
a pressure patch creates or opposes yaw.

Fore/aft cancellation is also case and phase dependent. Frequency modulation
at \(\phi_b=3/4\), for example, produces anterior and posterior contributions
of 0.0120 and -0.0109. A large local loading event can therefore leave only a
small net angular impulse.

## 6. Cause-response synthesis

The synthesis chain compares

\[
A_{Q_{\mathrm{TE}}}
\longrightarrow A_Q
\longrightarrow A_{|\Gamma|}^{(1:3)}
\longrightarrow M^s_{y,p}
\longrightarrow \dot\omega_y^s.
\]

For the normalized phase-chain figure, each quantity is centered by its
four-phase case mean and divided by its largest centered amplitude. A stage
whose phase variation is less than 5% of the largest cross-case amplitude for
that quantity is shown in gray with a dotted line. Thus a gray stage means
"little resolved phase variation," not "zero physical magnitude." In
particular, the nearly constant amplitude-case gait asymmetry is suppressed in
the normalized display although its nonzero baseline remains in the state
matrix and source table.

Only four phases are available per case. The correlation table is therefore a
descriptive audit and must not be used as a causal test. The more defensible
causal evidence is simultaneous agreement in phase, sign, spatial location,
pressure footprint, force pathway, and vehicle response.

## 7. Local section and circulation audit

For each independently ranked component, a plane is placed through its
Q-weighted centroid and normal to its principal axis. The connected section
core is integrated as

\[
\Gamma_n=\int_{A_c}\boldsymbol\omega\boldsymbol\cdot
\boldsymbol n\,\mathrm dA.
\]

All 96 section calculations completed, and the section VTKs correctly use the
saved rigid orientation. However, visual inspection of the section atlases
shows that rank one on the two sides frequently selects different physical
structures, locations, and plane orientations. Summing ranks 1--3 does not
repair this because the planes are still independently defined.

The inline case exposes the problem. Although its full-volume Q asymmetry is
below 0.015, the top-three local circulation-activity asymmetry ranges from
-0.082 to -0.163; rank-one values can be substantially larger and can change
sign relative to the top-three result. This is a correspondence failure, not a
failed numerical quadrature.

Accordingly:

- `plane_normal_vorticity_*` may be used to show local core shape, pressure,
  and relative velocity;
- `section_circulation_phase` and
  `section_circulation_pressure_linkage` are diagnostic only;
- no manuscript claim should compare left/right circulation until the same
  physical vortex family is tracked or sampled on common mirrored planes.

The preferred correction is to use fixed body-attached mirrored sections at
matched streamwise and normal coordinates, then classify LEV, TEV, tip, and
detached-wake structures. A complementary approach is temporal component
tracking with a cost based on mirrored centroid, principal direction, extent,
Q integral, and circulation sign.

## 8. Flow visualizations

The binary surface and Q VTKs were rendered in the paper body frame using fixed
cross-case ranges. VTK reads the binary geometry and arrays; a deterministic
top projection then avoids platform-dependent off-screen OpenGL behavior.
Surface colors retain the upper projected surface, Q contours show projected
Q-isosurface density, and the streamwise-vorticity atlas retains the signed
value with the largest magnitude in each projected bin.

### Phase atlases

- `phase_atlas_pressure_q`: surface \(p-p_{\mathrm{ref}}\) with projected
  \(Q=900\) topology. Use this to locate suction/pressure footprints adjacent
  to retained vortex structures.
- `phase_atlas_moment_q`: local maneuver-signed
  \(\mathrm dM^s_{y,p}/\mathrm dA\) with Q topology. This is the more direct
  cause-and-effect map because it includes force direction and moment arm.
- `phase_atlas_omega_q`: Q topology colored by \(\omega_{x,b}\). This separates
  counter-rotating streamwise structures that an unsigned Q rendering merges.

The inline pressure and moment maps remain approximately bilateral. Amplitude
modulation introduces a persistent loading imbalance whose strength changes
with phase. Phase modulation shifts the dominant pressure/moment footprint
between sides. Frequency modulation produces the most spatially complex signed
vorticity field and a phase-varying loading residual, consistent with its
progressively slipping fin phase.

### Favorable/adverse atlases

The `yaw_contrast_*` figures select, separately for each case, the phases with
minimum and maximum calibrated \(M^s_{y,p}\). They answer which pressure and
vortex arrangements accompany adverse and favorable yaw within a case. These
panels should not be read as common-phase case comparisons because the selected
phase differs between cases.

### ParaView use of the exported VTKs

Load the following files together without transforming their world geometry:

1. `phase/surfaces/<case>_frame_<id>.vtk` for pressure, force, moment density,
   and corrected material-frame indicators;
2. `component_sections_q900/<case>/q_surfaces/*_q900.vtk` for the common-Q
   topology and body-frame vorticity arrays;
3. `component_sections_q900/<case>/sections/*.vtk` for local normal-vorticity
   diagnostics.

Use one fixed camera, crop, Q threshold, and color range for all compared
panels. For surface yaw authority, calculate maneuver-signed
`My_pressure/surface_area`. Use the left/right and anterior/posterior fields to
audit orientation, but perform quantitative regional comparisons from the CSV
integrals at the calibrated offset. For vortex topology, use the Q surface as
a translucent spatial guide and color it by signed body-frame vorticity when
rotation direction matters.

## 9. Figure selection

### Main-text candidates

1. `vortex_phase_activity`: establishes total activity and bilateral global
   asymmetry, including the inline validation.
2. `surface_pressure_yaw_pathways`: shows how streamwise- and maneuver-force
   pathways reinforce or cancel.
3. `surface_pressure_yaw_fin_decomposition`: exposes the large opposed fin
   moments and the small residual that controls yaw.
4. `flow_phase_state_matrix` or `flow_cause_response_phase_chain`: compactly
   connects gait, global vortex activity, pressure moment, and angular
   acceleration. The circulation row must be omitted or marked provisional in
   a final manuscript version.
5. A reduced subset of `phase_atlas_moment_q`, chosen at one common phase and
   one response-separating phase, to connect vortex placement to loading.
6. `yaw_contrast_moment_q`: a within-case favorable/adverse mechanism figure.

### Appendix or methods candidates

- complete pressure, moment-density, and signed-vorticity phase atlases;
- `surface_pressure_yaw_fore_aft_decomposition`;
- `pressure_offset_sensitivity`;
- `dominant_vortex_centroid_phase_map`, with the independent-rank warning;
- full normal-vorticity section atlases as qualitative anatomy;
- `circulation_rank_robustness`, explicitly documenting why circulation claims
  were withheld.

### Figures not yet suitable for physical claims

- `section_circulation_phase`;
- `section_circulation_pressure_linkage`;
- any normalized-chain panel that treats the current top-three circulation row
  as a validated bilateral stage.

## 10. Recommended next analysis

1. Replace independently oriented bilateral sections with common mirrored
   body-attached planes and rerun the inline validation first.
2. Classify and track LEV, TEV, tip, and detached-wake families through phase;
   report circulation only within matched identities.
3. Add downstream body-attached planes for signed streamwise circulation,
   wake-centroid deflection, lateral momentum flux, and angular-momentum flux.
4. Select a small set of common phases from the loading decomposition and
   render pressure, moment density, Q topology, and signed vorticity together.
5. Regenerate the primary surface VTK pressure field at the calibrated
   0.5-cell offset before final manuscript rendering if exact visual/numerical
   consistency is required.

The present corrected analysis already supports a defensible central result:
asymmetric gait changes the strength, timing, and placement of the near-body
vortex and pressure fields, but yaw is determined by the incomplete
cancellation of spatially distributed pressure moments, not by vortex amount
alone. The next circulation and wake stages should identify which matched
structures create that residual and how it is carried into the wake.

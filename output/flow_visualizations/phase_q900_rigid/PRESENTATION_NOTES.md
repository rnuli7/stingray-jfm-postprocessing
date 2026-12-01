# Presentation guide: corrected phase-resolved flow atlases

## Common conventions

- Every panel is a body-fixed top projection with streamwise position vertical
  and spanwise position horizontal. The saved center of mass and complete
  rigid-body rotation matrix are used before projection.
- Rows are Inline, Phase, Amplitude, and Frequency. Columns in the phase
  atlases are the common base phases \(\phi_b=0,1/4,1/2,3/4\).
- Gray contours are the projected topology of the common \(Q=900\)
  isosurface. The threshold, crop, camera, and color limits are fixed across
  every case and phase.
- The pressure and moment maps in the VTK visualization use the stored
  0.75-cell pressure sample. Quantitative yaw extrema use the calibrated
  0.5-cell surface integrals, so the maps should be used to locate mechanisms
  rather than to re-integrate exact totals from image colors.
- Positive maneuver-signed moment is favorable: it acts in the intended yaw
  direction. Negative moment is adverse.

## `phase_atlas_pressure_q`

### What the figure shows

Surface gauge pressure, \(p-p_{\mathrm{ref}}\), is shown beneath the projected
\(Q=900\) topology. This figure connects coherent near-body vortical structures
to the pressure footprints that transmit hydrodynamic loading to the swimmer.
Pressure alone does not determine yaw because its force direction and moment
arm are not included.

### Main interpretation

The inline row remains approximately bilateral throughout the cycle, providing
an important control for the moving body-frame partition. Amplitude modulation
creates a persistent pressure imbalance whose location and strength evolve with
phase. Phase modulation moves the dominant pressure footprint between the two
fins, consistent with a timing-controlled mechanism. Frequency modulation
creates the most spatially complex and phase-sensitive pattern, as expected
when the two fin clocks progressively slip.

### Slide bullets

- The inline gait preserves an approximately bilateral pressure-vortex pattern.
- Amplitude modulation creates a persistent spatial loading bias.
- Phase modulation shifts the dominant pressure footprint from one fin to the
  other as the gait timing changes.
- Frequency modulation produces the most complex phase evolution because the
  relative fin phase is not fixed.
- Pressure identifies where loading develops; the moment-density maps determine
  whether that loading helps or opposes the turn.

**Spoken takeaway:** Gait asymmetry first reorganizes the vortex-associated
pressure field, but the yaw outcome depends on where that pressure acts.

## `phase_atlas_moment_q`

### What the figure shows

The surface color is the local maneuver-signed pressure-yaw moment density,

\[
\frac{\mathrm dM^s_{y,p}}{\mathrm dA}
=\frac{r_z\,\mathrm dF_x-r_x\,\mathrm dF_z}{\mathrm dA}.
\]

Red regions contribute favorable yaw and blue regions contribute adverse yaw.
The \(Q=900\) contours place those contributions relative to the retained
vortex topology. This is the most direct cause-and-effect visualization in the
set because it includes both pressure-force direction and moment arm.

### Main interpretation

Large favorable and adverse regions coexist on every swimmer, and the net yaw
moment is their relatively small residual. Inline swimming shows nearly
bilateral opposition and therefore little net yaw. The modulated gaits alter
the strength, position, and timing of these opposing regions. Amplitude changes
from adverse at \(\phi_b=0\) to favorable at \(\phi_b=1/2\); Phase is favorable
at \(1/4\) and adverse at \(1/2\); Frequency is strongly favorable at \(0\)
and adverse at \(1/4\).

### Slide bullets

- Net yaw authority is a residual of much larger opposing surface moments.
- Inline symmetry produces strong local moments but nearly complete bilateral
  cancellation.
- Modulation changes yaw by redistributing moment density, not simply by
  increasing the amount of vortical flow.
- The favorable phase is gait dependent: \(1/2\) for Amplitude, \(1/4\) for
  Phase, and \(0\) for Frequency in the sampled cycle.
- The nearby \(Q\) contours identify which retained vortex structures coincide
  with the pressure-moment footprint.

**Spoken takeaway:** The maneuver is controlled by imperfect cancellation of
opposed fin moments, and each gait breaks that cancellation in a different
phase and location.

## `phase_atlas_omega_q`

### What the figure shows

The retained \(Q=900\) topology is colored by signed streamwise body-frame
vorticity, \(\omega_{x,b}\). Red and blue distinguish counter-rotating
streamwise structures that would be merged in an unsigned Q rendering. The
gray swimmer silhouette provides the body-relative location of those
structures.

### Main interpretation

Inline swimming retains a nearly bilateral signed-vorticity organization.
Amplitude modulation sustains a side-biased vortex organization, whereas Phase
causes the dominant organization to change with base phase. Frequency has the
largest total retained Q activity, approximately 23.8--26.4 over the sampled
phases, but only a modest and sometimes reversing bilateral Q bias. Its yaw
response must therefore arise from signed structure placement and pressure
coupling rather than vortex amount alone.

### Slide bullets

- Signed \(\omega_{x,b}\) separates counter-rotating structures hidden by
  unsigned Q.
- Inline provides the expected near-bilateral vortex control.
- Amplitude gives the strongest persistent bilateral Q-activity bias
  (\(A_Q=0.104\)--0.392).
- Phase reverses its Q-activity asymmetry across the sampled cycle
  (\(A_Q=-0.149\)--0.030).
- Frequency has the most total Q activity but only a weak or reversing side
  bias (\(A_Q=-0.022\)--0.126).

**Spoken takeaway:** More vortex activity is not equivalent to more yaw; the
sign, phase, and body-relative placement of the structures matter.

## `yaw_contrast_pressure_q`

### What the figure shows

For each case, the left panel is the sampled phase with the minimum calibrated
pressure-yaw moment and the right panel is the phase with the maximum. The
figure therefore compares adverse and favorable pressure-vortex arrangements
within each gait. The selected phases are not common across rows.

### Selected phases

| Case | Adverse | Favorable |
|---|---:|---:|
| Inline | \(\phi_b=1/2\) | \(\phi_b=0\) |
| Phase | \(\phi_b=1/2\) | \(\phi_b=1/4\) |
| Amplitude | \(\phi_b=0\) | \(\phi_b=1/2\) |
| Frequency | \(\phi_b=1/4\) | \(\phi_b=0\) |

### Main interpretation

The inline pressure field changes through the cycle but retains near bilateral
balance, so its adverse and favorable net moments are both small. The modulated
gaits show stronger spatial redistribution between their extrema. Frequency
undergoes the largest favorable response even though its total Q activity is
high in both columns, showing that loading placement rather than a simple
increase in vortex volume sets the sign of yaw.

### Slide bullets

- Columns compare each gait's own adverse and favorable yaw states.
- Inline retains bilateral pressure balance and therefore weak yaw authority.
- Modulated gaits reverse yaw by moving and resizing the dominant pressure
  footprint relative to the center of mass.
- High Q activity can accompany either yaw sign; the pressure distribution
  determines how that activity loads the body.
- Use this figure to introduce the within-case mechanism before showing the
  moment-density decomposition.

**Spoken takeaway:** Favorable yaw is associated with a redistribution of the
vortex-linked pressure footprint, not with one universal phase or pressure
pattern.

## `yaw_contrast_moment_q`

### What the figure shows

This figure applies the same within-case adverse/favorable selection to local
pressure-yaw moment density. It is the clearest visual test of how the spatial
balance between favorable and adverse loading changes when the yaw response
changes sign.

### Calibrated pressure-moment extrema

| Case | Adverse \(M^s_{y,p}\) | Favorable \(M^s_{y,p}\) |
|---|---:|---:|
| Inline | \(-7.99\times10^{-5}\) | \(1.41\times10^{-4}\) |
| Phase | \(-4.61\times10^{-4}\) | \(1.17\times10^{-3}\) |
| Amplitude | \(-1.91\times10^{-3}\) | \(2.15\times10^{-3}\) |
| Frequency | \(-1.48\times10^{-3}\) | \(3.74\times10^{-3}\) |

### Main interpretation

Inline extrema are tiny because favorable and adverse fin moments almost
cancel. In the modulated cases, the dominant surface-moment regions shift or
change magnitude enough to leave a finite residual. Amplitude produces strong
responses of both signs. Phase produces a smaller adverse state and a clear
favorable state. Frequency produces the largest favorable pressure moment of
the four cases at \(\phi_b=0\), followed by an adverse state at \(1/4\),
demonstrating strong phase sensitivity.

### Slide bullets

- Red contributes to the intended turn; blue opposes it.
- The inline net moment is almost zero despite substantial local loading.
- Amplitude and Frequency show the largest phase-to-phase change in the
  balance of favorable and adverse surface moments.
- Frequency produces the largest sampled favorable pressure moment,
  \(M^s_{y,p}=3.74\times10^{-3}\), at \(\phi_b=0\).
- Yaw authority is produced by incomplete cancellation of distributed moments,
  not by a single isolated pressure patch.

**Spoken takeaway:** The sign and magnitude of yaw emerge from the residual of
distributed opposing moments; Frequency creates the largest favorable residual
in the sampled phases.

## `yaw_contrast_omega_q`

### What the figure shows

The adverse and favorable phases are again chosen from calibrated pressure-yaw
moment, but the panels display signed streamwise vorticity on the Q topology.
This asks which counter-rotating vortex organization accompanies each loading
extreme.

### Main interpretation

The inline adverse and favorable selections remain close to bilateral, in
agreement with the very small pressure moments. The modulated cases show
phase-dependent changes in the sign and location of streamwise structures near
the fins and near wake. The Frequency comparison is particularly important:
both extrema contain abundant retained vortex activity, but different signed
organization and placement accompany opposite yaw moments. This rejects a
simple "more vortex equals more yaw" explanation.

### Slide bullets

- The panels compare vortex rotation and placement at the two yaw-moment
  extrema of each gait.
- Inline topology remains nearly bilateral in both states.
- Modulation reorganizes counter-rotating structures relative to the fins and
  centerline.
- Frequency retains strong vortex activity in both columns, yet its yaw moment
  changes from adverse to strongly favorable.
- The causal chain is gait timing \(\rightarrow\) signed vortex organization
  \(\rightarrow\) pressure-moment redistribution \(\rightarrow\) yaw response.

**Spoken takeaway:** Opposite yaw states can contain similar amounts of vortical
flow; their different signed organization and pressure coupling determine the
vehicle response.

## Recommended presentation order

1. Begin with `phase_atlas_pressure_q` to establish the gait-dependent loading
   footprint and its relationship to coherent structures.
2. Use `phase_atlas_omega_q` to distinguish vortex amount from signed vortex
   organization.
3. Introduce `phase_atlas_moment_q` as the pressure-to-yaw conversion map.
4. Finish with `yaw_contrast_moment_q` as the strongest adverse-versus-favorable
   mechanism comparison.
5. Use the pressure and vorticity yaw contrasts as supporting slides or
   animation companions.

The core conclusion is that gait asymmetry does not map monotonically to a
same-side vortex excess. It changes the timing and placement of signed vortex
structures, which reorganize the surface pressure field. The resulting yaw is
the small residual left after large favorable and adverse pressure moments
cancel across the fins and along the body.

# JFM maneuvering story map

## 1. Working thesis

Prescribed bilateral gait asymmetry changes the magnitude, timing, and spatial
distribution of pectoral-fin motion. These changes reorganize the surface
pressure loading and the generation and shedding of coherent vortices. The
resulting momentum and angular-momentum transfer determines whether the swimmer
produces forward propulsion, lateral translation, yaw reorientation, or
opposing contributions that cancel over a cycle.

The central distinction is therefore

> Maneuvering force measures lateral authority, while yaw moment also depends
> on where that force acts and on streamwise-force asymmetry across the span.

This distinction explains why the gait producing the largest lateral impulse
need not produce the most consistently directed yaw response.

The present vehicle-response results suggest three control routes:

1. **Amplitude modulation:** a persistent strength asymmetry at a shared
   frequency and phase. The working hypothesis is a persistent circulation and
   pressure-loading bias, giving comparatively consistent yaw authority.
2. **Phase modulation:** a timing offset without a sustained velocity-scale
   increase. The working hypothesis is alternating fin dominance and substantial
   within-cycle cancellation, which can reverse the cycle-mean maneuver force.
3. **Frequency modulation:** a velocity-scale increase combined with progressive
   phase slip. The working hypothesis is a beat-modulated loading and wake,
   producing strong lateral authority but a yaw moment whose sign and effective
   moment arm vary from cycle to cycle.

The frequency conclusions remain provisional until the numerical instability
is removed or a demonstrably uncontaminated interval is established.

## 2. Causal map

```mermaid
flowchart LR
    subgraph I[Inputs: swimming kinematics]
        G[Geometry and amplitude envelope]
        D[Fin displacement field]
        V[Fin and trailing-edge velocity]
        A[Amplitude, phase, or frequency asymmetry]
    end

    subgraph N[Near-body fluid response]
        R[Relative incidence and surface orientation]
        C[Bound circulation and vortex formation]
        P[Surface pressure and viscous traction]
    end

    subgraph L[Hydrodynamic loading bridge]
        FF[Fin-resolved force]
        FM[Spatial force distribution]
        YM[Yaw-moment decomposition and moment arm]
    end

    subgraph W[Shed-flow consequence]
        VT[LEV, TEV, and tip-vortex strength and timing]
        CI[Left-right circulation imbalance]
        MF[Wake momentum and angular-momentum flux]
    end

    subgraph O[Vehicle response]
        UX[Forward speed and streamwise impulse]
        UZ[Lateral speed, displacement, and impulse]
        YR[Yaw rate, angle, and angular impulse]
        EN[Input power and maneuvering effectiveness]
    end

    G --> R
    D --> R
    V --> R
    A --> R
    R --> C
    R --> P
    C <--> P
    P --> FF
    P --> FM
    FF --> YM
    FM --> YM
    C --> VT
    VT --> CI
    VT --> MF
    FF --> UX
    FF --> UZ
    YM --> YR
    MF -. momentum-balance evidence .-> UX
    MF -. momentum-balance evidence .-> UZ
    MF -. angular-momentum evidence .-> YR
    V --> EN
    FF --> EN
    YM --> EN
```

Surface loading is the most direct bridge between gait and rigid-body response.
The wake should be used as the momentum-side expression of the same interaction,
not described loosely as a downstream structure that independently causes the
already-generated force.

## 3. Case-by-case hypothesis matrix

| Case | Prescribed input | Loading hypothesis | Wake hypothesis | Existing response to explain | Decisive new evidence |
|---|---|---|---|---|---|
| Inline | Bilaterally symmetric displacement and velocity | Equal and opposite lateral loading; symmetric pressure moment | Paired TEV/TV system with balanced circulation and momentum | Negligible lateral drift and yaw | Collapse of left/right pressure force, circulation, and wake momentum within uncertainty |
| Amplitude | Modified fin has larger displacement and velocity but the same frequency and nominal phase | Persistent loading-strength difference; pressure centroid remains biased in a favorable region | Stronger vortex circulation and momentum flux on the modified side without progressive timing drift | Positive maneuver impulse and comparatively consistent positive yaw angular impulse, with added power | Persistent sign of circulation difference, favorable surface-pressure moment, and effective moment arm |
| Phase | Modified fin is shifted by one-quarter cycle with similar motion scale | Fin dominance alternates in time; favorable and opposing moments cancel or reverse | Similar vortex strengths released at different times, causing temporal misalignment and wake cancellation | Later reversal of maneuver force and weak net yaw despite low power | Phase-alternating pressure and circulation differences whose cycle integrals cancel or change sign |
| Frequency | Modified fin has 1.2 times the base frequency and higher velocity; relative phase slips | Loading magnitude and center of pressure evolve over the five-cycle beat | Unequal shedding rate and changing vortex interactions; strong lateral momentum but variable angular-momentum transfer | Largest retained maneuver impulse and yaw-rate peaks, but sign-changing yaw angular impulse and reduced forward performance | Beat-phase dependence of pressure moment, circulation imbalance, wake deflection, and angular-momentum flux |

These are hypotheses to test, not captions to write before examining the flow.

## 4. The minimum flow-physics story

The manuscript does not need every possible flow diagnostic. A coherent JFM
argument can be built with three layers.

### Layer A: surface loading, the causal bridge

For pressure traction on a surface element,

\[
\mathrm{d}\boldsymbol{F}_p=-p\boldsymbol{n}\,\mathrm{d}A,
\qquad
\mathrm{d}\boldsymbol{M}=\boldsymbol{r}\times
\mathrm{d}\boldsymbol{F}_p.
\]

The yaw moment about the swimmer centre is

\[
M_y=\int_S \left(z\,\mathrm{d}F_x-x\,\mathrm{d}F_z\right).
\]

This gives two physically different yaw mechanisms:

\[
M_y^{(F_x)}=\int_S z\,\mathrm{d}F_x,
\qquad
M_y^{(F_z)}=-\int_S x\,\mathrm{d}F_z.
\]

The first is caused by left-right differences in streamwise loading. The second
is caused by lateral loading acting fore or aft of the centre. This decomposition
is the most important missing link between the existing fin-resolved forces and
the measured yaw response.

Required outputs:

- body-surface pressure maps at matched phases and response extrema;
- left/right and fore/aft pressure-force integrals;
- the two yaw-moment terms above;
- the centre of pressure or effective moment arm, reported only when the
  corresponding force is sufficiently far from zero;
- validation against the solver pressure-force channels and total yaw moment.

Implementation: `scripts/analyze_surface_loading.py` consumes the frozen flow
event manifest, reconstructs the `PSI = 0` surface, samples pressure at several
outward-normal offsets, and writes frame, regional, calibration, and selection
tables plus ParaView-readable binary VTK surfaces. Calibrate one common offset
using the amplitude favorable/opposing yaw extrema and one inline matched phase,
then run the phase set, and only then run the full pilot event set:

```bash
qsub -v REPO_DIR="$PWD",FREQUENCY_CASE_ID=freq_v2,SELECTION_SET=calibration,PRESSURE_OFFSETS=0.5:0.75:1.0:1.25:1.5:2.0,PRIMARY_OFFSET_CELLS=1.0,VTK_FORMAT=binary,OUTPUT_DIR=/p/work/rnuli95/power_fix/flow_surface_loading/startup_asymmetry_study_freq_v2/offset_calibration hpc/h5_analysis/analyze_surface_loading.pbs
```

The calibration is accepted only if every surface is closed, pressure coverage
is at least 98%, and the pressure-force signs agree with `FORCE1.TXT`. The
recommended offset minimizes the median relative error of the reconstructed
pressure-force vector against the solver `(Fpx,Fpz)` channels. Total solver
`My` remains a diagnostic because it also contains viscous loading.

The completed calibration selected a common offset of
\(\delta_p=0.75\Delta\). All three calibration frames independently preferred
this offset, with a mean pressure-force-vector error of 4.21%, a median error
of 3.94%, and a maximum error of 5.25%. Use the calibrated offset alone for the
16-frame phase-matched production set:

```bash
qsub -v REPO_DIR="$PWD",FREQUENCY_CASE_ID=freq_v2,SELECTION_SET=phase,PRESSURE_OFFSETS=0.75,PRIMARY_OFFSET_CELLS=0.75,VTK_FORMAT=binary,OUTPUT_DIR=/p/work/rnuli95/power_fix/flow_surface_loading/startup_asymmetry_study_freq_v2/phase hpc/h5_analysis/analyze_surface_loading.pbs
```

This set contains the four common base phases \(\phi_b=0,1/4,1/2,3/4\) for
the inline, phase-, amplitude-, and frequency-modulated cases. Audit closure,
pressure coverage, and force-sign agreement before promoting the same offset
to the full pilot event set.

The phase run passed the extraction audit for all 16 frames: every surface was
closed, pressure coverage was 100%, no ROI expansion was required, and the
reconstructed \(F_x\) and \(F_z\) signs agreed with the solver pressure-force
channels. The median force-vector error was 5.39%. The larger relative errors
at the inline and amplitude \(\phi_b=3/4\) snapshots occurred at comparatively
small force magnitudes; the absolute vector errors remained below 0.0047.

The phase-matched pressure moments establish the first causal result. The
streamwise-loading pathway \(M_y^{(F_x)}\) and lateral-loading pathway
\(M_y^{(F_z)}\) frequently oppose each other. At \(\phi_b=1/2\), amplitude
modulation produces a favorable \(M_y^{(F_x)}\) that exceeds the opposing
\(M_y^{(F_z)}\). At \(\phi_b=1/4\), phase modulation instead produces a
favorable \(M_y^{(F_z)}\) that exceeds an opposing \(M_y^{(F_x)}\). Frequency
modulation has the largest favorable pressure moment at \(\phi_b=0\), but it
also exhibits strong pathway cancellation and reverses at \(\phi_b=1/4\).

Run only the response- and gait-matched additions next; `events` excludes the
phase snapshots already completed. It contains 24 selections mapping to 22
unique H5 frames:

```bash
qsub -v REPO_DIR="$PWD",FREQUENCY_CASE_ID=freq_v2,SELECTION_SET=events,PRESSURE_OFFSETS=0.75,PRIMARY_OFFSET_CELLS=0.75,VTK_FORMAT=binary,OUTPUT_DIR=/p/work/rnuli95/power_fix/flow_surface_loading/startup_asymmetry_study_freq_v2/events hpc/h5_analysis/analyze_surface_loading.pbs
```

For matched-phase visualization, prioritize \(\phi_b=0\), where frequency and
amplitude modulation generate large moments of opposite sign, and
\(\phi_b=1/4\), where phase modulation is favorable while frequency modulation
is opposing. Use \(\phi_b=1/2\) as the amplitude-favorable comparison. Plot
surface pressure together with cellwise \(M_y^{(F_x)}\) and \(M_y^{(F_z)}\),
then inspect the adjacent LEV, TEV, and tip-vortex structures at the same
snapshots.

The event run also passed the extraction audit for all 22 unique frames. Every
surface was closed, pressure coverage was 100%, no ROI expansion was needed,
and the reconstructed pressure-force signs agreed with the solver. The median
force-vector error was 5.50%. The largest relative errors occurred at small
force magnitudes; the maximum absolute force-vector error was 0.00494. The
pressure-only and total solver yaw moments agreed in sign for 21 of 22 frames,
with the single disagreement confined to the near-zero inline response.

At every favorable and opposing yaw extremum, the pressure reconstruction has
the expected maneuver-aligned sign. The decisive non-inline extrema are:

| Case | State | Frame | \(\phi_b\) | \(M_y^s\) | \(M_y^{s,(F_x)}\) | \(M_y^{s,(F_z)}\) |
|---|---:|---:|---:|---:|---:|---:|
| Amplitude | opposing | 86 | 0.0469 | -0.001912 | -0.001663 | -0.000248 |
| Amplitude | favorable | 104 | 0.4844 | 0.002159 | 0.004788 | -0.002629 |
| Phase | opposing | 100 | 0.3906 | -0.003082 | -0.007552 | 0.004470 |
| Phase | favorable | 112 | 0.6719 | 0.003164 | 0.005713 | -0.002549 |
| Frequency | opposing | 111 | 0.6406 | -0.002775 | -0.000476 | -0.002298 |
| Frequency | favorable | 85 | 0.0156 | 0.004297 | 0.007934 | -0.003637 |

These six frames form the first near-body vortex-analysis smoke set. For each
frame, compute \(Q\), \(\lambda_2\), and vorticity in a body-aligned ROI; mask
the solid with `PSI`; catalog connected \(Q>Q_0,\lambda_2<0\) structures; and
report their side, volume, \(\int Q\,\mathrm{d}V\), peak vorticity, centroid,
principal direction, and distance to the surface. Calibrate \(Q_0\) on this
small set before processing the phase-matched frames. In ParaView, pair each
volume structure with the corresponding pressure, \(M_y^{(F_x)}\), and
\(M_y^{(F_z)}\) surface maps using one camera and common color limits.

Run the six extrema plus the inline \(\phi_b=0\) reference as independent
threshold-calibration analyses:

```bash
qsub -v REPO_DIR="$PWD",OUTPUT_ROOT=/p/work/rnuli95/power_fix/flow_vortex_linkage/startup_asymmetry_study_freq_v2/smoke hpc/h5_analysis/analyze_vortex_smoke.pbs
```

The smoke job excludes the first two fluid-cell layers outside `PSI = 0` to
reduce contamination by the immersed-boundary forcing layer. Each frame gets
its own provisional 99.5th-percentile \(Q_0\). Compare the seven reported
thresholds, component counts, surface distances, and divergence measures
before selecting one common \(Q_0\) for cross-case circulation and topology
comparisons. These per-frame component IDs are snapshots, not temporal tracks.

The original numerical smoke results used a yaw-only body pose. They remain a
historical threshold estimate but are invalid for body-frame ROI, side,
centroid, or principal-axis conclusions. Re-evaluate all acceptance checks
below with the matching saved rigid transforms.

Repeat the smoke set with a four-cell exclusion while retaining the independent
percentile thresholds:

```bash
qsub -v REPO_DIR="$PWD",BODY_EXCLUSION_CELLS=4.0,MIN_COMPONENT_VOXELS=128,OUTPUT_ROOT=/p/work/rnuli95/power_fix/flow_vortex_linkage/startup_asymmetry_study_freq_v2/smoke_exclusion4 hpc/h5_analysis/analyze_vortex_smoke.pbs
```

Accept the four-cell exclusion if the dominant-component centroids, side
assignments, and principal directions persist while their minimum surface
distance moves to the new mask boundary and the body-spanning shell fragments.
If those quantities still change materially, repeat at six cells. After the
exclusion converges, rerun with `Q_THRESHOLD=900` provisionally and compare
component persistence before freezing the common threshold.

The H5 component extractor splits the mask at the moving swimmer-frame plane
\(z_b=0\) before connected-component labeling. Test the four-cell exclusion
with the provisional common threshold using the corrected pose:

```bash
qsub -v REPO_DIR="$PWD",BODY_EXCLUSION_CELLS=4.0,MIN_COMPONENT_VOXELS=128,Q_THRESHOLD=900,OUTPUT_ROOT=/p/work/rnuli95/power_fix/flow_vortex_linkage/startup_asymmetry_study_freq_v2/smoke_fixed_q900_split hpc/h5_analysis/analyze_vortex_smoke.pbs
```

Use this fixed-threshold, side-separated run to compare component persistence
and bilateral activity. A six-cell exclusion is necessary only if the dominant
side-specific centroids or orientations remain sensitive after the split.

Do not treat \(Q_0=900\), the four-cell exclusion, or any prior bilateral
activity value as reaccepted until the corrected smoke run reproduces the
inline symmetry, exclusion-distance, and component-persistence checks. The
conceptual caution remains valid: integrated \(Q\) is an unsigned activity
measure, not circulation or yaw authority.

Run the 16 common phase frames with the frozen settings:

```bash
qsub -v REPO_DIR="$PWD",OUTPUT_ROOT=/p/work/rnuli95/power_fix/flow_vortex_linkage/startup_asymmetry_study_freq_v2/phase_q900 hpc/h5_analysis/analyze_vortex_phase.pbs
```

The phase analyzer also records signed vorticity-volume integrals, enstrophy,
helicity, kinetic energy, and pressure statistics for each side-specific
component. These are topology and intensity diagnostics; sectional
\(\Gamma=\int\boldsymbol{\omega}\cdot\boldsymbol{n}\,\mathrm{d}A\) remains the
circulation measure used for physical claims.

The event identifiers retain their existing filenames, but their descriptions
must be interpreted as extrema: `opposing_lateral_force` is the minimum signed
force and may remain positive, while the positive/negative TE-asymmetry events
are the maximum/minimum of \(Q_{\mathrm{TE}}^-\) and need not straddle zero.

### Layer B: near-body vortex mechanism

Use coherent structures to explain why the pressure field differs:

- leading-edge vortex formation, attachment, growth, and release;
- trailing-edge vortex strength and release timing along the curved edge;
- tip-vortex strength, trajectory, and interaction with the TEV;
- the relation between low-pressure footprints and nearby vortex cores;
- whether the modified fin changes vortex strength, timing, or both.

The primary quantitative circulation measure on an oriented section is

\[
\Gamma_n=\int_{A_c}\boldsymbol{\omega}\cdot\boldsymbol{n}\,\mathrm{d}A,
\]

where the core region \(A_c\) is defined consistently using signed vorticity
and a Q or \(\lambda_2\) mask. Positive and negative circulation must be
integrated separately before forming a bilateral difference.

Required outputs:

- circulation of the dominant LEV/TEV cores on each fin;
- core centroid, area, peak vorticity, and release phase;
- bilateral circulation difference and sum;
- phase lag between TE velocity, circulation, pressure loading, force, and yaw
  moment.

### Layer C: wake momentum consequence

On body-aligned wake planes, quantify rather than only display the deflected
jet and vortex topology. Useful comparative measures are

\[
\Pi_z=\int_A \rho u_n u_z\,\mathrm{d}A,
\]

and the flux of angular momentum about the swimmer centre,

\[
\mathcal{H}_y=\int_A \rho u_n
\left[z u_x-(x-x_c)u_z\right],\mathrm{d}A.
\]

For a moving, self-propelled swimmer, \(u_n\) must be formed relative to the
moving control plane. Pressure, unsteady storage, and side-boundary terms are
needed before claiming a closed force or moment budget. Until that full budget
is implemented, these should be labelled momentum-flux diagnostics rather than
force reconstructions.

Required outputs:

- lateral and streamwise momentum-flux profiles at several downstream stations;
- wake-centroid displacement and jet-deflection angle;
- angular-momentum-flux asymmetry;
- decay or persistence of bilateral circulation imbalance downstream.

## 5. ParaView visualization protocol

### 5.1 Lock the comparison conventions

- Use the same body-aligned coordinate system, camera, crop, and domain extent.
- Use the same nondimensional Q or \(\lambda_2\) threshold across cases.
- Scale Q with the base clock, for example \(Q^*=Q/f_b^2\), so the frequency
  case is not given a different visual threshold.
- Use fixed colour limits for pressure, vorticity, helicity, and velocity.
- Show the body as a pressure-coloured surface rather than an opaque neutral
  object whenever the loading is the point of the figure.
- Record the case, cycle, base phase, modified-fin phase, and relative phase in
  every exported filename or manifest row.

### 5.2 Views to generate

1. **Three-dimensional coherent structures:** Q or \(\lambda_2\) isosurfaces,
   coloured by a signed vorticity component. Use this to distinguish TEVs, TVs,
   and LEVs and to assess bilateral topology.
2. **Pressure plus vortex overlay:** surface \(C_p\) with a translucent nearby
   vortex-core isosurface. Look for spatial coincidence between suction and the
   core, not merely visual proximity in a projected camera view.
3. **Fin chord sections:** approximately streamwise-vertical planes through
   inner, midspan, and outer portions of each fin. Plot in-plane velocity and
   the vorticity normal to the section to identify LEV/TEV circulation.
4. **Cross-wake planes:** body-aligned \(y-z\) planes at fixed distances behind
   the trailing edge. Plot streamwise vorticity, lateral velocity, and velocity
   vectors to expose tip-vortex strength and wake deflection.
5. **Horizontal body/wake plane:** an \(x-z\) plane near the body mid-height,
   showing vertical vorticity, pressure, and in-plane velocity. This is useful
   for yaw-associated loading and lateral jet development.
6. **Surface streamlines or skin-friction lines:** only if they reveal separation
   or reattachment associated with the pressure and vortex observations.

Instantaneous streamlines should not be described as material trajectories in
this unsteady flow. Use pathlines only when the temporal sampling supports them.

### 5.3 Event selection

Use two complementary snapshot sets.

**Phase matched across cases:**

- \(\phi_b=0, 1/4, 1/2, 3/4\) in one common completed cycle;
- identical cycle and base phase for every case;
- frequency-case relative phase reported explicitly.

**Response matched within each case:**

- maximum favorable and maximum opposing yaw moment;
- maximum maneuvering force;
- maximum and minimum bilateral TE-velocity asymmetry;
- stroke reversal and peak TE velocity;
- for frequency modulation, relative phases
  \(\Delta\phi_{L-R}=0,1/4,1/2,3/4\) over the five-cycle beat.

This combination prevents cherry-picking. Phase-matched views compare the same
input clock, while response-matched views reveal the mechanism at dynamically
important events.

## 6. Python/H5 processing tools to build

### Priority 1: event manifest (implemented)

Create a single table joining gait, force, moment, power, kinematics, and H5
frames. Each row should contain:

- case, cycle, \(t/T\), base phase, modified-fin phase, and relative phase;
- nearest H5 frame and time mismatch;
- event type and source value;
- TE displacement/velocity sum and difference;
- \(F_x\), \(F_z\), \(M_y\), \(P_{\mathrm{in}}\), \(U\), \(W\), and
  \(\omega_y\);
- requested ParaView export names.

This manifest should drive both ParaView screenshots and H5 calculations.

The implementation is in `stingray_pp.flow_event_manifest` and can be run as

```bash
PYTHONPATH=src python3 scripts/build_flow_event_manifest.py \
  --paths configs/paths.local.yaml \
  --study startup_asymmetry_study
```

It writes `flow_event_manifest.csv`, an event-count/H5-status audit, run
metadata, and a selection contract. The current event families are fixed base
phase, response extrema, gait extrema, and the four analytically matched
frequency-beat states. Case-approved time windows are applied, but temporary
outlier filters are deliberately not applied. When H5 files are unavailable,
frame IDs are marked `predicted_from_cadence`; the same command should be run
on the cluster with repeated `--h5-dir CASE_ID=/path/to/DATA` arguments before
flow-field extraction.

Flow-field validity is evaluated separately from reduced-history plot
approval. For the existing startup frequency case, (t\leq1.30) is the
conservative clean interval, (1.30<t<1.40) is a transition interval, and
(t\geq1.40) is withheld because the first nose-region numerical structure is
observed near (t=1.40). This makes (n=2) the latest complete clean cycle
shared by all four cases. The complete audit remains in
`flow_event_manifest.csv`; only clean rows are copied to
`flow_event_manifest_physics_ready.csv`.

On the cluster, exact H5 times can be substituted without rebuilding any gait
or response quantities by submitting `hpc/h5_analysis/remap_flow_manifest.pbs`.
The batch job reads only H5 metadata and requires the four case `DATA`
directories through `STARTUP_INLINE_DATA`, `STARTUP_PHASE_DATA`,
`STARTUP_AMP_DATA`, and `STARTUP_FREQ_DATA`.

For flow analysis using the wider-domain frequency rerun, build the explicit
replacement set with `startup_inline`, `startup_phase`, `startup_amp`, and
`freq_v2`. The frequency response events are then selected from the `freq_v2`
TXT histories, while its analytically identical prescribed gait drivers are
copied from `startup_freq` only over completed `freq_v2` cycles. The generated
directory is `output/flow_event_manifest/startup_asymmetry_study_freq_v2`.
Remapping uses `FREQUENCY_CASE_ID=freq_v2` and
`FREQUENCY_DATA=/p/work/rnuli95/power_fix/freq_v2/DATA`.

### Priority 2: body-surface pressure and moment decomposition

Adapt the validated `Surface_Features` body-pressure method:

1. extract \(\Psi=0\) in a moving body-frame region;
2. obtain normals from \(\nabla\Psi\) or a triangulated isosurface;
3. sample pressure a controlled distance into the fluid to avoid IBM values;
4. integrate pressure force and moment over left/right and fore/aft regions;
5. validate against solver force and moment histories;
6. save surface maps and phase-conditioned regional integrals.

### Priority 3: section-based vortex and circulation analysis

For body-attached section definitions, calculate velocity, vorticity, Q,
\(\lambda_2\), circulation, core area, centroid, and peak strength. Use the
saved solver transform
\(\boldsymbol x_b=R_{lb}(\boldsymbol x_{lab}-\boldsymbol C)\), including roll,
pitch, and yaw, for every case and frame.

The fixed-threshold survey and surface partitions have now been regenerated
from `RESTART_RIGID/RIGID*_POSITION.DAT` with \(Q_0=900\), a four-cell body
exclusion, and a 128-voxel minimum. The corrected full-volume metrics pass the
inline symmetry check, and the pressure partitions rotate and translate with
the swimmer. The independently ranked local circulation sections do not pass a
homology check: opposite-side rank one often represents a different vortex
family or plane orientation. Global activity and pressure-loading conclusions
are therefore current, while bilateral local-circulation claims remain
provisional.

The next circulation calculation should use common mirrored body-attached
planes or explicitly tracked homologous cores. Use matched ParaView renderings
to classify structures as leading-edge, trailing-edge, tip, or detached wake
vortices before calculating

\[
\Gamma=\int_{A_c}\boldsymbol{\omega}\mathbin{\cdot}\boldsymbol n\,\mathrm dA,
\]

together with core area, centroid, peak vorticity, and pressure footprint. This
The existing component-normal planes remain useful for local anatomy, but
their independent orientation prevents a direct bilateral rank comparison.
The corrected global audit and plotting products are in
`output/vortex_phase_analysis/phase_q900_rigid`, and the reusable plotting
command is `scripts/plot_vortex_phase_results.py`.

The component-normal section tool is implemented in
`stingray_pp.vortex_sections`. It reads each selected H5 frame once, samples the
top reviewed components on planes normal to their principal axes, and writes
signed/positive/negative/absolute circulation, core geometry, compressed NPZ
planes, ParaView-readable section VTK files, and one retained (Q=900)
isosurface VTK per frame. Submit the four-case run with

```bash
qsub -v REPO_DIR="$PWD" hpc/h5_analysis/analyze_vortex_sections.pbs
```

The section and (Q)-surface VTK files are co-registered with the existing
`phase/surfaces/*.vtk` pressure surfaces. Use
`scripts/paraview_render_phase_flow.py` for fixed-camera pressure, maneuver-yaw
moment-density, pressure-plus-(Q), and plane-normal-vorticity views. After the
cluster results are downloaded, `scripts/plot_vortex_section_results.py`
generates the four-phase section atlases, favorable/adverse yaw contrasts,
circulation evolution, and circulation-pressure linkage. The complete methods,
figure meanings, limitations, and proposed manuscript composition are recorded
in `docs/jfm_analysis_figure_catalog.md`.

### Priority 4: wake momentum and angular-momentum diagnostics

Calculate moving-plane fluxes, wake centroids, deflection angles, and bilateral
circulation at several downstream stations. First report comparative fluxes;
attempt a closed control-volume force/moment budget only after pressure,
unsteady-storage, and side-boundary terms are included and validated.

### Priority 5: synthesis and lag analysis

Phase-condition the complete chain

\[
\Delta v_{\mathrm{TE}}
\longrightarrow
\Delta\Gamma
\longrightarrow
\Delta C_p
\longrightarrow
(F_z,M_y)
\longrightarrow
(W,\omega_y),
\]

and report signed phase lags and cycle-to-cycle changes. Correlation is
supporting evidence; it is not by itself proof of causality.

## 7. Manuscript figure architecture

### Main text

1. Gait geometry and TE kinematics: establish the input.
2. Vehicle response and cycle budgets: establish what each control achieves.
3. Phase-resolved fin loading: show when the response is generated.
4. Surface pressure and yaw-moment decomposition: explain translation versus
   reorientation.
5. Matched vortex topology and pressure footprints: explain the loading
   mechanism; add sectional circulation after homologous sections validate.
6. Wake momentum and angular-momentum asymmetry: close the momentum narrative.
7. Compact synthesis figure: gait asymmetry to loading to vehicle response.

### Appendix or supplementary material

- full displacement and velocity maps;
- threshold-sensitivity plots for Q and \(\lambda_2\);
- additional wake stations and phases;
- pressure-integration validation and grid/offset sensitivity;
- contaminated frequency frames and the objective retained-data criterion;
- optional enstrophy, helicity, spectra, POD, or other secondary diagnostics.

## 8. Tests that can falsify the proposed story

1. **Pressure validation fails:** do not interpret integrated surface-pressure
   maps until the reconstructed pressure force agrees acceptably with the solver.
2. **Matched amplitude circulation bias is not persistent:** revise the
   description from strength asymmetry to the mechanism actually observed.
3. **Phase-case asymmetry does not alternate:** do not attribute its force
   reversal to within-cycle cancellation without another loading explanation.
4. **Frequency response is not beat-phase locked:** progressive phase slip may
   not be the controlling mechanism; examine local incidence and vortex
   interactions instead.
5. **Lateral force and yaw moment have the same ordering and moment arm:** the
   proposed translation-versus-reorientation distinction is unnecessary.
6. **Wake flux does not follow force after accounting for storage and pressure:**
   treat the wake figure as topology only, not as a quantitative momentum budget.

## 9. Recommended execution order

1. Freeze the coordinate, sign, normalization, and event conventions.
2. Generate the event manifest from existing processed response and gait data.
3. Use ParaView for a fast matched-event survey before selecting expensive H5
   calculations.
4. Build and validate the pressure-force/yaw-moment decomposition.
5. Quantify circulation on the sections that the survey identifies as physically
   meaningful.
6. Add wake momentum diagnostics only after the near-body loading bridge is
   established.
7. Revisit the manuscript claims after every validation gate rather than adding
   every generated quantity to the paper.

The next concrete deliverable is a homologous-section validation followed by
body-attached wake planes. The event manifest and corrected phase atlas already
tie each current flow snapshot to its gait input and measured vehicle response.

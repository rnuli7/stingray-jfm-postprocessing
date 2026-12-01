# Phase-resolved vortex analysis

> **Invalidated result.** This directory was generated with a yaw-only body
> pose. Its left/right assignments, centroids, principal axes, and numerical
> conclusions must not be used. Regenerate the surface and fixed-Q phase inputs
> from the matching `RESTART_RIGID/RIGID*_POSITION.DAT` records.

## Definitions

- The fixed threshold is $Q_0=900$ for every case and phase.
- $\Omega_Q^*$ is the union of retained connected components after the four-cell body exclusion, $Q>Q_0$, and the 128-voxel minimum-size filter.
- $I_Q=\int_{\Omega_Q^*}Q\,\mathrm{d}V$ measures thresholded vortex activity; it is not circulation.
- $\mathcal{E}_\omega=\int_{\Omega_Q^*}|\boldsymbol{\omega}|^2/2\,\mathrm{d}V$ is thresholded enstrophy.
- $A_q=(q_\mathrm{turn}-q_\mathrm{opp})/(q_\mathrm{turn}+q_\mathrm{opp})$; negative values identify stronger activity on the opposite side.
- Pressure-yaw components use the manuscript maneuver-positive sign convention and satisfy $M^s_{y,p}=M^s_{y,p;F_x}+M^s_{y,p;F_z}$.
- Dominant centroids are selected independently at each phase as the connected component with the largest $I_Q$ on that side. They are not temporal vortex tracks.

## Quality checks and interpretation

- No numerical quality check or physical interpretation in this stale directory
  is accepted. Repeat the inline symmetry check and all modulated-case
  comparisons after regeneration from the full saved rigid orientation.

## Next measurements

1. Classify the dominant connected structures as leading-edge, trailing-edge, tip, or detached wake vortices using the phase-matched surface and Q renderings.
2. Through each classified core centroid, construct a plane normal to its principal axis and compute $\Gamma=\int_A\boldsymbol{\omega}\mathbin{\cdot}\boldsymbol{n}\,\mathrm{d}A$ using a connected $Q$ or $\lambda_2$ core mask.
3. Report $\Gamma_\mathrm{turn}$, $\Gamma_\mathrm{opp}$, their signed difference, core area, centroid, and convection from one phase to the next.
4. Co-register the circulation with left/right pressure footprints and $M^s_{y,p;F_x}$, $M^s_{y,p;F_z}$ to test the full gait-to-vortex-to-load-to-yaw chain.
5. Use additional intermediate phases only after the core identities are stable; the current four-phase set is adequate for defining the measurement geometry.

## Draft captions

**Vortex phase activity.** Phase variation of thresholded vortex activity for the inline, phase-, amplitude-, and frequency-modulated swimmers: (a) integrated $Q$, $I_Q$; (b) bilateral $Q$ asymmetry, $A_Q$; (c) thresholded enstrophy, $\mathcal{E}_\omega$; and (d) bilateral enstrophy asymmetry, $A_{\mathcal{E}_\omega}$. The retained domain $\Omega_Q^*$ contains connected components satisfying $Q>900$ after exclusion of the four-cell body neighborhood and removal of components smaller than 128 voxels. Asymmetry is defined as $(q_\mathrm{turn}-q_\mathrm{opp})/(q_\mathrm{turn}+q_\mathrm{opp})$, so negative values denote greater activity on the side opposite the intended turn.

**Vortex-pressure-yaw linkage.** Caption pending corrected full-orientation
regeneration.

**Dominant vortex centroids.** Body-frame streamwise-spanwise locations of the retained connected component with the largest integrated $Q$ on the turn and opposite sides at $\phi_b=0,1/4,1/2,$ and $3/4$. Marker area is proportional to component-integrated $Q$. Components are selected independently at each phase and therefore indicate dominant-structure locations rather than temporally tracked vortex trajectories.

# Phase-resolved vortex analysis

## Definitions

- The fixed threshold is $Q_0=900$ for every case and phase.
- $\Omega_Q^*$ is the union of retained connected components after the four-cell body exclusion, $Q>Q_0$, and the 128-voxel minimum-size filter.
- $I_Q=\int_{\Omega_Q^*}Q\,\mathrm{d}V$ measures thresholded vortex activity; it is not circulation.
- $\mathcal{E}_\omega=\int_{\Omega_Q^*}|\boldsymbol{\omega}|^2/2\,\mathrm{d}V$ is thresholded enstrophy.
- $A_q=(q_\mathrm{turn}-q_\mathrm{opp})/(q_\mathrm{turn}+q_\mathrm{opp})$; negative values identify stronger activity on the opposite side.
- Pressure-yaw components use the manuscript maneuver-positive sign convention and satisfy $M^s_{y,p}=M^s_{y,p;F_x}+M^s_{y,p;F_z}$.
- Dominant centroids are selected independently at each phase as the connected component with the largest $I_Q$ on that side. They are not temporal vortex tracks.

## Quality checks and interpretation

- The inline control remains balanced: $\max|A_Q|=0.015$ and $\max|A_{\mathcal{E}_\omega}|=0.012$.
- The modulated cases do not exhibit a universal correspondence between unsigned vortex-activity asymmetry and the sign of $M^s_{y,p}$.
- The pressure moment changes through competing streamwise-force and maneuver-force lever-arm pathways. Signed circulation and vortex position therefore need to be resolved before assigning a causal vortex mechanism.
- The centroid map is suitable for locating candidate structures, but the downloaded component-normal sections show that independent side ranks are not homologous. Rank-based bilateral circulation is diagnostic only.

## Next measurements

1. Classify the dominant connected structures as leading-edge, trailing-edge, tip, or detached wake vortices using the phase-matched surface and Q renderings.
2. Define common mirrored body-attached planes or track homologous core identities before making a bilateral comparison.
3. Compute $\Gamma=\int_A\boldsymbol{\omega}\mathbin{\cdot}\boldsymbol{n}\,\mathrm{d}A$ on the matched sections and require the inline circulation imbalance to collapse before interpreting modulated cases.
4. Co-register the circulation with left/right pressure footprints and $M^s_{y,p;F_x}$, $M^s_{y,p;F_z}$ to test the full gait-to-vortex-to-load-to-yaw chain.
5. Use additional intermediate phases only after the core identities are stable; the current four-phase set is adequate for defining the measurement geometry.

## Draft captions

**Vortex phase activity.** Phase variation of thresholded vortex activity for the inline, phase-, amplitude-, and frequency-modulated swimmers: (a) integrated $Q$, $I_Q$; (b) bilateral $Q$ asymmetry, $A_Q$; (c) thresholded enstrophy, $\mathcal{E}_\omega$; and (d) bilateral enstrophy asymmetry, $A_{\mathcal{E}_\omega}$. The retained domain $\Omega_Q^*$ contains connected components satisfying $Q>900$ after exclusion of the four-cell body neighborhood and removal of components smaller than 128 voxels. Asymmetry is defined as $(q_\mathrm{turn}-q_\mathrm{opp})/(q_\mathrm{turn}+q_\mathrm{opp})$, so negative values denote greater activity on the side opposite the intended turn.

**Vortex-pressure-yaw linkage.** Phase variation of (a) bilateral integrated-$Q$ asymmetry, (b) bilateral enstrophy asymmetry, (c) the streamwise pressure-force contribution to yaw moment, and (d) the maneuver-force contribution to yaw moment. Pressure moments use the maneuver-positive sign convention and satisfy $M^s_{y,p}=M^s_{y,p;F_x}+M^s_{y,p;F_z}$. The absence of a universal correspondence between unsigned vortex activity and either moment pathway motivates the subsequent signed-circulation and core-position analysis.

**Dominant vortex centroids.** Body-frame streamwise-spanwise locations of the retained connected component with the largest integrated $Q$ on the turn and opposite sides at $\phi_b=0,1/4,1/2,$ and $3/4$. Marker area is proportional to component-integrated $Q$. Components are selected independently at each phase and therefore indicate dominant-structure locations rather than temporally tracked vortex trajectories.

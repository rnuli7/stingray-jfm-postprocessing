# Fish UCD repair candidates

## `fish_edgeflip_v1.UCD`

Status: accepted for the three local anterior repairs.

This candidate changes only faces 1447, 2177, 3448, 5572, 6126, and 7207.
Its static and frequency-gait audits pass. Face 933 remains a pre-existing
posterior warning because it becomes nearly degenerate under the frequency
gait.

## `fish_edgeflip_v2.UCD`

Status: rejected; do not use for a fluid simulation.

This candidate adds an edge flip across faces 933 and 1910. The flip improves
the pair minimum quality over the five-cycle frequency supercycle from
0.002926 to 0.072027, and its global mass-property changes are negligible.
However, the retriangulated faces fold relative to one another during the
prescribed gait: their minimum normal dot product is -0.665203 at
`t/T = 1.89`. The other two possible diagonals around face 933 also produce
opposing face normals and are not acceptable connectivity-only repairs.

Use the reports in `fish_edgeflip_v1_to_v2_frequency_screen/` for the isolated
before/after comparison.

## Face-933 one-ring search

Status: rejected; no UCD candidate was emitted.

The fixed nine-edge boundary and three existing interior vertices admit no
triangulation that remains spatially coherent throughout the frequency gait.
The best of 24,978 fixed-node triangulations raises the patch minimum quality
to 0.032915 and removes temporal face reversal, but its minimum adjacent-normal
dot product remains -0.817177. Its sampled maximum static surface deviation is
also 0.0005083 L, just above the agreed 0.0005 L limit.

Internal-edge refinement, face-centroid refinement, smooth thin-plate patches,
and constrained Delaunay alternatives were also screened and did not remove
the transformed crease. See `face933_one_ring_search/one_ring_search_report.json`.

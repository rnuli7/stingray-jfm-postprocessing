# Remote frequency instability review

Full report: `docs/frequency_instability_remote_review.md`.

The highest-priority finding is an approximately threefold mismatch between
saved orientation evolution and reported angular rates under a body-frame
interpretation. It is present before the first collapse and across cases;
its source and relevance to the flow instability still need verification.

All five parsed domains have the same extents. Amplitude reaches the same
heading as the frequency onset but not the same full orientation. No local
probe grid-spacing transition coincides with onset. False coarse-grid jumps
at unsupported pose tails are masked in this derived copy.

Use `pre_onset_rotation_rate_consistency` to review the frame/scale evidence,
and `first_onset_pose_boundary_grid` to compare actual orientation, COM-plane
distance, probe spacing, and time-step reduction near onset. These are
diagnostic figures, not validated explanations of the spurious vortices.

Tables retain the fitted gains, time samples, onset states, and a targeted H5
frame list. Native data provenance and pose-support limits are recorded in
`review_summary.json`. The uploaded input directory has not been modified.

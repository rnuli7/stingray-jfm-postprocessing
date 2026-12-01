# Invalidated body-frame partition

These figures and CSV files were generated from phase diagnostics that used a
yaw-only pose reconstructed from `KINEMATICS.TXT`. They must not be used for
the manuscript because left/right, anterior/posterior, component centroids,
principal axes, and body-frame vorticity did not use the saved full
`ROT_MATX_S` orientation.

Regenerate `phase/surfaces`, `phase_q900`, the component review, and all
component-normal sections from `RESTART_RIGID/RIGID*_POSITION.DAT`. The plotting
scripts now reject legacy pose metadata unless `--allow-legacy-pose` is passed
explicitly for forensic comparison.

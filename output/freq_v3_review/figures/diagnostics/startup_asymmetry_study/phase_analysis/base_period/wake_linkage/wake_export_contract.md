# Wake-plane export contract

Export one comma-separated cross-stream plane for every row in
`wake_snapshot_manifest.csv`, using the exact path in `export_file`.

Required columns are `y`, `z`, and `omega_x` in paper coordinates. Accepted
aliases include `Coordinate Y`, `Coordinate Z`, and `Vorticity X`. The plane
must use one common streamwise station and include both wake halves. Coordinates
must use the same length normalization in every case.

The code integrates the streamwise vorticity over a Delaunay triangulation:

`Gamma+ = integral(max(omega_x,0) dA)`,
`Gamma- = integral(max(-omega_x,0) dA)`, and
`Gamma_abs = Gamma+ + Gamma-`.

The geometry convention is `z >= 0` for the left half and `z < 0` for the
right half. The reported activity asymmetry is

`A_Gamma = (Gamma_R_abs - Gamma_L_abs)/(Gamma_R_abs + Gamma_L_abs)`.

Positive `A_Gamma` therefore means stronger absolute streamwise-vorticity
activity on the right wake half. The response-matched rows identify extrema in
the latest complete base cycle common to all plotted cases. The
`modified_minus_base_phase` column records the frequency-case beat state.

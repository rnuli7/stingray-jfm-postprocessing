# HDF5 frequency-instability diagnostics

This framework analyzes the saved `V*.H5` fields without modifying or rerunning
the flow solver. It is intended to determine whether the structures that first
appear near the nose at approximately `t = 1.40` are resolved vortical features,
immersed-boundary/grid artifacts, or a broader loss of numerical quality.

## Environment

The environment follows the setup used by `Surface_Features` and adds the
existing stingray post-processing package in editable mode.

```bash
conda env create -f environment.yml
conda activate stingray-h5
python -m pip install -e .
```

`hdf5plugin` is imported before each H5 file is opened so solver files using a
non-standard compression filter can be read.

## First run: preflight

Run preflight before loading any three-dimensional field. It checks the saved
datasets, dimensions, compression, time values, missing frame IDs, and the
correspondence between `GRID.IN` and H5 storage.

```bash
stingray-h5-diagnostics preflight \
  --data /path/to/frequency_case/h5 \
  --grid /path/to/frequency_case/GRID.IN \
  --output h5_frequency_diagnostics/preflight.json
```

`NX`, `NY`, and `NZ` are inferred from `U` by default. Supply
`--grid-size NX NY NZ` if the inferred dimensions need to be overridden.
The H5 dataset `T` is the preferred time. If it is absent, the default fallback
is `time = 0.01 * frame_id`, consistent with file 160 representing `t = 1.6`.

## Analyze the onset window

Use the saved rigid-body motion to keep the sampling box fixed in the swimmer
frame. The default coordinates follow the simulation convention: the nose is
at negative `x_b`, the favorable turning side is negative `z_b`, and the
faster/modified fin is on positive `z_b`.

```bash
stingray-h5-diagnostics analyze \
  --data /path/to/frequency_case/h5 \
  --grid /path/to/frequency_case/GRID.IN \
  --kinematics /path/to/frequency_case/KINEMATICS.TXT \
  --rigid-root /path/to/frequency_case/RESTART_RIGID \
  --output-dir h5_frequency_diagnostics/onset \
  --frame-start 130 \
  --frame-end 210 \
  --stride 1 \
  --body-bounds -0.45 0.05 -0.15 0.15 -0.40 0.40 \
  --nose-body-x -0.30
```

The body limits are swimmer-frame coordinates, not absolute domain coordinates.
For each H5 frame the exact saved transform is
`x_body = ROT_MATX_S @ (x_lab - COM)`. Inspect one output slice and adjust the
limits if the nose or the forward structures are clipped. A useful two-pass workflow is a sparse scan of
the complete record with `--stride 5`, followed by a dense scan over the first
onset and frames 188 and 196.

If the exact Q-criterion isovalue used for rendering is known, pass it with
`--q-threshold VALUE`. Otherwise the default threshold is the 99.5th percentile
in the first retained frame and is fixed for every later frame. This makes the
growth and connected volume comparable in time.

Use `--body-exclusion-cells 1` as a sensitivity test. `PSI` is a signed
distance with `PSI < 0` inside the swimmer; this option removes the solid plus
one local grid spacing of near-surface fluid. A structure that vanishes only
under this test is tightly coupled to the immersed-boundary stencil.

## Quantities

Velocity derivatives are evaluated directly on the staggered MAC grid before
interpolation. The diagonal terms are face-to-face flux differences, and the
off-diagonal terms are formed at edges and averaged to cell centers.

The framework calculates:

- `Q`: positive values indicate local rotation exceeding strain.
- `lambda2`: a vortex core requires `lambda2 < 0` by default.
- vorticity magnitude and components.
- strain, rotation, speed, and pressure-gradient magnitude.
- divergence residual normalized by the RMS velocity-gradient magnitude.
- saved `DT` and `DTLAST`, where `DTLAST` is the preceding solver step used by
  the time-step growth cap.
- connected Q structures, including volume, centroid, body-frame extents,
  principal direction, distance from the nose, and turn-side classification.
- base phase, faster-fin phase, and left-right phase difference.
- the lateral velocity at the nose induced by yaw,
  `w_yaw,nose = -Omega_y * x_b,nose`.

The connected-component mask is

```text
PSI >= exclusion distance
and Q >= Q_threshold
and lambda2 < 0
```

with 26-neighbor connectivity. `--allow-positive-lambda2` removes the last
condition for direct comparison with a Q-only rendering.

## PBS execution

Do not run the three-dimensional analysis on a login node. Submit the sparse
reconnaissance set with the supplied PBS Pro script:

```bash
qsub -v REPO_DIR="$PWD",CASE_DIR=/p/work/rnuli95/power_fix/freq_v2 \
  hpc/h5_analysis/analyze_sparse.pbs
```

Supply the site allocation and queue through `qsub -A ALLOCATION -q QUEUE` when
required. Do not add `-V`: the job intentionally avoids inheriting the login
node's programming-environment modules. It first looks for
`$HOME/miniforge3/envs/stingray-h5`, then the dependency-compatible
`$HOME/miniforge3/envs/surfsig`. Override `ENV_PREFIX` or `OUTPUT_DIR` through
the same `-v` list. The job requests one node, four CPUs, 64 GB, and eight
hours. Each completed frame is written immediately to the partial CSV files,
and the PBS output records the elapsed time and connected-component count for
every frame.

## Outputs

- `frame_metrics.csv`: whole-ROI and side-resolved extrema, percentiles,
  divergence checks, `DT`/`DTLAST`, `PSI`/`BLOCK` mask agreement, pose, and
  gait phase.
- `q_components.csv`: connected structures and frame-to-frame track IDs.
- `analysis_metadata.json`: numerical conventions and all run settings.
- `diagnostic_summary.json`: frames/phases of peak events and the first tracked
  structure whose centroid lies ahead of the nominal nose.
- `extracts/frame_*.npz`: compact x-z projections and mid-plane data.
- `plots/h5_instability_time_histories.*`: side-resolved field histories.
- `plots/turn_side_amplification.*`: turning/opposite-side ratios.
- `plots/phase_of_q_structure_emergence.*`: onset versus base and beat phase.
- `plots/saved_timestep_history.*`: time steps stored at each output frame.
- `plots/q_component_tracks.*`: component volume, position, and orientation.
- `plots/slices/frame_*.*`: maps for every analyzed frame.

Partial CSV files are updated after every completed frame. A long allocation
that ends early therefore retains the completed analysis.

## Diagnostic interpretation

A resolved physical vortex should have positive Q, negative `lambda2`, a
coherent pressure-gradient signature, spatial continuity over several cells,
and low normalized divergence. A numerical feature is more likely if it is
one or two cells thick, coincides with a divergence spike, is locked to a
small `PSI` distance, changes strongly when one near-body layer is excluded,
or appears and disappears without coherent advection.

The side-resolved output directly tests the current observation. The favorable
turning side (`z_b < 0`) and the faster-fin side (`z_b > 0`) are not the same.
Growth confined to `z_b < 0` would implicate the combined yaw-induced inflow,
local incidence, and nose IBM treatment rather than a defect under the modified
fin itself. Phase locking to `Delta phi_(L-R)` would instead point toward the
frequency beat as the trigger.

`DT` may be shortened to land on an output time, and saved frames are separated
by many solver steps. The H5 time-step history is therefore supporting evidence,
not a substitute for a per-step CFL/time-step log when identifying the exact
minimum step between output frames.

# Configuration files

This folder contains configuration files for the stingray JFM post-processing project.

## `paths.template.yaml`

Template for machine-specific paths. Copy this file to either:

- `paths.local.yaml`
- `paths.remote.yaml`

and edit the paths based on the machine being used.

The `paths.local.yaml` and `paths.remote.yaml` files should not be tracked by Git because they contain machine-specific absolute paths.

## `cases.yaml`

Defines all simulation cases used in the project.

Each case has a unique case ID, display label, study membership, raw-data location, processed-data location, plotting style key, and file-name patterns.

The Python scripts should refer to cases using these case IDs instead of hard-coded paths.

## `studies.yaml`

Defines groups of cases that belong to each study.

The configured studies are:

- `post_steady_state_asymmetry_study`: asymmetry is applied after the swimmer
  reaches steady-state swimming speed.
- `startup_asymmetry_study`: asymmetry is applied from `t/T = 0`.
- `control_surface_study`: compares the fin regions used as control surfaces.

The asymmetry raw-data folders are expected to follow this layout:

```text
raw/
  post_steady_state_asymmetry_study/
    asym_inline/
    asym_phase/
    asym_amp/
    asym_freq/
  startup_asymmetry_study/
    startup_inline/
    startup_phase/
    startup_amp/
    startup_freq/
```

This file also defines the baseline/reference case for a study when applicable.

## `figures.yaml`

Defines paper figures and draft figures.

Each entry will eventually specify:

- which cases to plot
- which quantity to plot
- figure type
- time window
- normalization choice
- output filename

## `plot_style.yaml`

This includes figure sizes, fonts, line widths, colors, markers, legend style, export format, and case-specific visual styles.

## Temporary plot filters

A case can define `temporary_plot_filter` in `cases.yaml` when a known
numerical artifact needs to be suppressed while its simulation-side cause is
being repaired. These filters are applied in memory during diagnostic plotting
and never overwrite raw or processed data.

Use `--disable-temporary-filters` with `plot_metric_diagnostics.py` to recover
the unfiltered diagnostic plots for comparison.

"""
paths.py

Path-resolution utilities for the stingray JFM post-processing project.

This module converts case IDs such as:

    asym_amp
    asym_inline
    ctrl_combined

into actual machine-specific file paths using:

    configs/paths.local.yaml
    configs/paths.remote.yaml
    configs/cases.yaml

The goal is to avoid hard-coding absolute paths inside processing scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stingray_pp.config import get_case, get_cases, get_study_case_ids


# ---------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectPaths:
    """
    Stores resolved project path roots.

    These paths come from paths.local.yaml or paths.remote.yaml.
    """

    data_root: Path
    raw_root: Path
    processed_root: Path
    figures_root: Path
    tecplot_exports_root: Path
    sample_data_root: Path


# ---------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------


def _require_paths_data(config: dict[str, Any]) -> dict[str, Any]:
    """
    Return paths_data from the loaded config.

    Raises an error if no paths file was provided when loading the config.
    """

    paths_data = config.get("paths_data", None)

    if paths_data is None:
        raise ValueError(
            "No paths file was loaded. "
            "Call load_project_config(..., paths_file='configs/paths.local.yaml') "
            "or load_project_config(..., paths_file='configs/paths.remote.yaml')."
        )

    if "paths" not in paths_data:
        raise KeyError("The paths file must contain a top-level 'paths' entry.")

    return paths_data


def _get_project_root(config: dict[str, Any]) -> Path:
    """
    Return the project root directory.

    The project root is assumed to be the parent of the config directory.
    For example:

        project_root/
        ├── configs/
        ├── scripts/
        └── src/
    """

    config_dir = Path(config.get("config_dir", "configs")).expanduser().resolve()
    return config_dir.parent


def _resolve_path(path_value: str | Path, base_dir: Path) -> Path:
    """
    Resolve a path.

    Absolute paths are returned as absolute resolved paths.
    Relative paths are interpreted relative to base_dir.
    """

    path = Path(path_value).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (base_dir / path).resolve()


# ---------------------------------------------------------------------
# Root path accessors
# ---------------------------------------------------------------------


def get_project_paths(config: dict[str, Any]) -> ProjectPaths:
    """
    Return all resolved project path roots.

    Parameters
    ----------
    config:
        Loaded project configuration from load_project_config().

    Returns
    -------
    ProjectPaths
        Dataclass containing resolved root paths.
    """

    paths_data = _require_paths_data(config)
    paths = paths_data["paths"]

    required_fields = [
        "data_root",
        "raw_root",
        "processed_root",
        "figures_root",
        "tecplot_exports_root",
        "sample_data_root",
    ]

    for field in required_fields:
        if field not in paths:
            raise KeyError(f"paths file is missing required field: '{field}'")

    project_root = _get_project_root(config)

    return ProjectPaths(
        data_root=_resolve_path(paths["data_root"], project_root),
        raw_root=_resolve_path(paths["raw_root"], project_root),
        processed_root=_resolve_path(paths["processed_root"], project_root),
        figures_root=_resolve_path(paths["figures_root"], project_root),
        tecplot_exports_root=_resolve_path(paths["tecplot_exports_root"], project_root),
        sample_data_root=_resolve_path(paths["sample_data_root"], project_root),
    )


def get_data_root(config: dict[str, Any]) -> Path:
    """Return the resolved data root path."""
    return get_project_paths(config).data_root


def get_raw_root(config: dict[str, Any]) -> Path:
    """Return the resolved raw-data root path."""
    return get_project_paths(config).raw_root


def get_processed_root(config: dict[str, Any]) -> Path:
    """Return the resolved processed-data root path."""
    return get_project_paths(config).processed_root


def get_figures_root(config: dict[str, Any]) -> Path:
    """Return the resolved figures root path."""
    return get_project_paths(config).figures_root


def get_tecplot_exports_root(config: dict[str, Any]) -> Path:
    """Return the resolved Tecplot exports root path."""
    return get_project_paths(config).tecplot_exports_root


def get_sample_data_root(config: dict[str, Any]) -> Path:
    """Return the resolved sample-data root path."""
    return get_project_paths(config).sample_data_root


# ---------------------------------------------------------------------
# Case directory accessors
# ---------------------------------------------------------------------


def get_raw_case_dir(config: dict[str, Any], case_id: str) -> Path:
    """
    Return the raw-data directory for a case.

    Example
    -------
    For case_id = 'asym_amp', this may return:

        /path/to/stingray-jfm-data/raw/post_steady_state_asymmetry_study/asym_amp
    """

    case = get_case(config, case_id)
    raw_root = get_raw_root(config)

    if "raw_dir" not in case:
        raise KeyError(f"Case '{case_id}' is missing 'raw_dir' in cases.yaml.")

    return raw_root / case["raw_dir"]


def get_processed_case_dir(
    config: dict[str, Any],
    case_id: str,
    create: bool = False,
) -> Path:
    """
    Return the processed-data directory for a case.

    Parameters
    ----------
    config:
        Loaded project configuration.

    case_id:
        Case ID.

    create:
        If True, create the directory if it does not exist.
    """

    case = get_case(config, case_id)
    processed_root = get_processed_root(config)

    if "processed_dir" not in case:
        raise KeyError(f"Case '{case_id}' is missing 'processed_dir' in cases.yaml.")

    path = processed_root / case["processed_dir"]

    if create:
        path.mkdir(parents=True, exist_ok=True)

    return path


def get_tecplot_case_export_dir(
    config: dict[str, Any],
    case_id: str,
    create: bool = False,
) -> Path:
    """
    Return the Tecplot export directory for a case.

    This mirrors the processed-data layout. For example:

        tecplot_exports/post_steady_state_asymmetry_study/asym_amp
    """

    case = get_case(config, case_id)
    root = get_tecplot_exports_root(config)

    path = root / case["processed_dir"]

    if create:
        path.mkdir(parents=True, exist_ok=True)

    return path


def get_study_processed_dir(
    config: dict[str, Any],
    study_id: str,
    create: bool = False,
) -> Path:
    """
    Return the processed-data directory for a study.

    Example:

        processed/post_steady_state_asymmetry_study
    """

    processed_root = get_processed_root(config)
    path = processed_root / study_id

    if create:
        path.mkdir(parents=True, exist_ok=True)

    return path


def get_study_figures_dir(
    config: dict[str, Any],
    study_id: str,
    subfolder: str | None = None,
    create: bool = False,
) -> Path:
    """
    Return the figures directory for a study.

    Examples
    --------
    Without subfolder:

        figures/post_steady_state_asymmetry_study

    With subfolder='paper':

        figures/paper/post_steady_state_asymmetry_study
    """

    figures_root = get_figures_root(config)

    if subfolder is None:
        path = figures_root / study_id
    else:
        path = figures_root / subfolder / study_id

    if create:
        path.mkdir(parents=True, exist_ok=True)

    return path


# ---------------------------------------------------------------------
# File pattern accessors
# ---------------------------------------------------------------------


DEFAULT_FILE_PATTERNS: dict[str, str] = {
    "force_total": "FORCE1.TXT",
    "force_right_pec": "RIGHT_PEC_F.TXT",
    "force_left_pec": "LEFT_PEC_F.TXT",

    "power_total": "POWER1.TXT",
    "power_right_pec": "POWER1_RIGHT.TXT",
    "power_left_pec": "POWER1_LEFT.TXT",

    "moment": "MOMENT1.TXT",

    "kinematics": "KINEMATICS.TXT",
    "h5": "h5/V*.H5",
    "plt": "plt/P3D*.plt",
    "dat": "dat/*.dat",
}


def get_file_patterns(
    config: dict[str, Any],
    case_id: str | None = None,
) -> dict[str, str]:
    """
    Return file patterns used for a case.

    Pattern priority:
        1. DEFAULT_FILE_PATTERNS from this module
        2. top-level file_patterns in cases.yaml
        3. optional case-specific file_patterns in cases.yaml

    This lets individual cases override filenames later if needed.
    """

    patterns = dict(DEFAULT_FILE_PATTERNS)

    cases_data = config.get("cases_data", {})
    top_level_patterns = cases_data.get("file_patterns", {})

    if top_level_patterns is not None:
        if not isinstance(top_level_patterns, dict):
            raise ValueError("Top-level 'file_patterns' in cases.yaml must be a dictionary.")
        patterns.update(top_level_patterns)

    if case_id is not None:
        case = get_case(config, case_id)
        case_patterns = case.get("file_patterns", {})

        if case_patterns is not None:
            if not isinstance(case_patterns, dict):
                raise ValueError(
                    f"'file_patterns' for case '{case_id}' must be a dictionary."
                )
            patterns.update(case_patterns)

    return patterns


def get_case_file_paths(config: dict[str, Any], case_id: str) -> dict[str, Path]:
    """
    Return expected input file paths and glob patterns for one case.

    Returns
    -------
    dict[str, Path]
        Dictionary with entries such as:

        force
        power
        kinematics
        h5
        plt
        dat

    Notes
    -----
    Entries such as h5, plt, and dat may contain wildcard patterns.
    """

    raw_case_dir = get_raw_case_dir(config, case_id)
    patterns = get_file_patterns(config, case_id)

    return {
        key: raw_case_dir / pattern
        for key, pattern in patterns.items()
    }


def get_force_total_file(config: dict[str, Any], case_id: str) -> Path:
    """Return expected FORCE1.TXT path for a case."""
    return get_case_file_paths(config, case_id)["force_total"]


def get_force_right_pec_file(config: dict[str, Any], case_id: str) -> Path:
    """Return expected RIGHT_PEC_F.TXT path for a case."""
    return get_case_file_paths(config, case_id)["force_right_pec"]


def get_force_left_pec_file(config: dict[str, Any], case_id: str) -> Path:
    """Return expected LEFT_PEC_F.TXT path for a case."""
    return get_case_file_paths(config, case_id)["force_left_pec"]


def get_force_family_files(config: dict[str, Any], case_id: str) -> dict[str, Path]:
    """
    Return expected force-family file paths for one case.

    Returns
    -------
    dict[str, Path]
        Dictionary with keys:

            total
            right_pec
            left_pec
    """

    file_paths = get_case_file_paths(config, case_id)

    return {
        "total": file_paths["force_total"],
        "right_pec": file_paths["force_right_pec"],
        "left_pec": file_paths["force_left_pec"],
    }

def get_power_total_file(config: dict[str, Any], case_id: str) -> Path:
    """Return expected POWER1.TXT path for a case."""
    return get_case_file_paths(config, case_id)["power_total"]


def get_power_right_pec_file(config: dict[str, Any], case_id: str) -> Path:
    """Return expected POWER1_RIGHT.TXT path for a case."""
    return get_case_file_paths(config, case_id)["power_right_pec"]


def get_power_left_pec_file(config: dict[str, Any], case_id: str) -> Path:
    """Return expected POWER1_LEFT.TXT path for a case."""
    return get_case_file_paths(config, case_id)["power_left_pec"]


def get_power_family_files(config: dict[str, Any], case_id: str) -> dict[str, Path]:
    """
    Return expected power-family file paths for one case.

    Returns
    -------
    dict[str, Path]
        Dictionary with keys:

            total
            right_pec
            left_pec
    """

    file_paths = get_case_file_paths(config, case_id)

    return {
        "total": file_paths["power_total"],
        "right_pec": file_paths["power_right_pec"],
        "left_pec": file_paths["power_left_pec"],
    }


def get_power_file(config: dict[str, Any], case_id: str) -> Path:
    """
    Backward-compatible alias for the total swimmer power file.
    """
    return get_power_total_file(config, case_id)

def get_moment_file(config: dict[str, Any], case_id: str) -> Path:
    """Return expected MOMENT1.TXT path for a case."""
    return get_case_file_paths(config, case_id)["moment"]

def get_kinematics_file(config: dict[str, Any], case_id: str) -> Path:
    """Return expected KINEMATICS.TXT path for a case."""
    return get_case_file_paths(config, case_id)["kinematics"]


# ---------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------


def find_case_files(config: dict[str, Any], case_id: str) -> dict[str, list[Path]]:
    """
    Find files for a case using the configured file patterns.

    Returns
    -------
    dict[str, list[Path]]
        Dictionary where each key maps to a list of matching files.

    Notes
    -----
    For single expected files such as FORCE1.TXT, the list will contain
    either zero or one matching file.

    For H5, PLT, and DAT patterns, the list may contain many files.
    """

    raw_case_dir = get_raw_case_dir(config, case_id)
    patterns = get_file_patterns(config, case_id)

    found: dict[str, list[Path]] = {}

    for key, pattern in patterns.items():
        matches = sorted(raw_case_dir.glob(pattern))
        found[key] = matches

    return found


def check_case_files_exist(
    config: dict[str, Any],
    case_id: str,
    include_large_files: bool = False,
) -> dict[str, bool]:
    """
    Check whether expected case files exist.

    Parameters
    ----------
    config:
        Loaded project configuration.

    case_id:
        Case ID.

    include_large_files:
        If False, only check small text files.
        If True, also check H5, PLT, and DAT patterns.

    Returns
    -------
    dict[str, bool]
        Dictionary of file key -> exists.
    """

    keys_to_check = [
    "force_total",
    "force_right_pec",
    "force_left_pec",
    "power_total",
    "power_right_pec",
    "power_left_pec",
    "moment",
    "kinematics",
    ]

    if include_large_files:
        keys_to_check.extend(["h5", "plt", "dat"])

    found = find_case_files(config, case_id)

    return {
        key: len(found.get(key, [])) > 0
        for key in keys_to_check
    }


def report_case_file_status(
    config: dict[str, Any],
    case_id: str,
    include_large_files: bool = False,
) -> str:
    """
    Return a human-readable file-status report for a case.
    """

    raw_case_dir = get_raw_case_dir(config, case_id)
    processed_case_dir = get_processed_case_dir(config, case_id)
    file_paths = get_case_file_paths(config, case_id)
    status = check_case_files_exist(
        config,
        case_id,
        include_large_files=include_large_files,
    )

    lines: list[str] = []

    lines.append(f"Case: {case_id}")
    lines.append(f"Raw directory:       {raw_case_dir}")
    lines.append(f"Processed directory: {processed_case_dir}")
    lines.append("")

    for key, exists in status.items():
        mark = "OK" if exists else "MISSING"
        lines.append(f"{key:<12}: {mark:<8} {file_paths[key]}")

    return "\n".join(lines)


# ---------------------------------------------------------------------
# Directory creation helpers
# ---------------------------------------------------------------------


def ensure_core_output_dirs(config: dict[str, Any]) -> None:
    """
    Create core output directories if they do not exist.

    This creates:
        processed_root
        figures_root
        tecplot_exports_root

    It does not create raw-data directories.
    """

    project_paths = get_project_paths(config)

    project_paths.processed_root.mkdir(parents=True, exist_ok=True)
    project_paths.figures_root.mkdir(parents=True, exist_ok=True)
    project_paths.tecplot_exports_root.mkdir(parents=True, exist_ok=True)


def ensure_case_output_dirs(config: dict[str, Any], case_id: str) -> None:
    """
    Create processed and Tecplot export directories for one case.
    """

    get_processed_case_dir(config, case_id, create=True)
    get_tecplot_case_export_dir(config, case_id, create=True)


def ensure_study_output_dirs(config: dict[str, Any], study_id: str) -> None:
    """
    Create processed and Tecplot export directories for all cases in a study.
    """

    ensure_core_output_dirs(config)

    case_ids = get_study_case_ids(config, study_id, sort_by_plot_order=True)

    for case_id in case_ids:
        ensure_case_output_dirs(config, case_id)


def ensure_all_case_output_dirs(config: dict[str, Any]) -> None:
    """
    Create processed and Tecplot export directories for all cases.
    """

    ensure_core_output_dirs(config)

    cases = get_cases(config)

    for case_id in cases:
        ensure_case_output_dirs(config, case_id)


# ---------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------


def full_h5_available(config: dict[str, Any]) -> bool:
    """
    Return whether full H5 files are expected to be available on this machine.

    This is read from paths.local.yaml or paths.remote.yaml:

        runtime:
          full_h5_available: true
    """

    paths_data = _require_paths_data(config)
    runtime = paths_data.get("runtime", {})

    return bool(runtime.get("full_h5_available", False))


def get_default_workers(config: dict[str, Any]) -> int:
    """
    Return the default number of workers for local processing.

    This is read from the paths file:

        runtime:
          default_workers: 4
    """

    paths_data = _require_paths_data(config)
    runtime = paths_data.get("runtime", {})

    return int(runtime.get("default_workers", 1))


# ---------------------------------------------------------------------
# Summary helper
# ---------------------------------------------------------------------


def summarize_paths(config: dict[str, Any]) -> str:
    """
    Return a human-readable summary of project paths.
    """

    project_paths = get_project_paths(config)

    lines: list[str] = []

    lines.append("Project paths")
    lines.append("=" * 72)
    lines.append(f"data_root:            {project_paths.data_root}")
    lines.append(f"raw_root:             {project_paths.raw_root}")
    lines.append(f"processed_root:       {project_paths.processed_root}")
    lines.append(f"figures_root:         {project_paths.figures_root}")
    lines.append(f"tecplot_exports_root: {project_paths.tecplot_exports_root}")
    lines.append(f"sample_data_root:     {project_paths.sample_data_root}")
    lines.append("")
    lines.append(f"full_h5_available:    {full_h5_available(config)}")
    lines.append(f"default_workers:      {get_default_workers(config)}")

    return "\n".join(lines)

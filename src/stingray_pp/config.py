"""
config.py

Configuration utilities for the stingray JFM post-processing project.

This module reads YAML configuration files such as:

    configs/cases.yaml
    configs/studies.yaml
    configs/figures.yaml
    configs/plot_style.yaml
    configs/paths.local.yaml
    configs/paths.remote.yaml

The goal is to avoid hard-coding case names, study names, labels, paths,
or plotting styles inside the analysis scripts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------
# Basic YAML reader
# ---------------------------------------------------------------------


def read_yaml(file_path: str | Path) -> dict[str, Any]:
    """
    Read a YAML file and return its contents as a dictionary.

    Parameters
    ----------
    file_path:
        Path to the YAML file.

    Returns
    -------
    dict
        Parsed YAML contents.

    Raises
    ------
    FileNotFoundError
        If the YAML file does not exist.

    ValueError
        If the YAML file does not contain a dictionary at the top level.
    """

    file_path = Path(file_path).expanduser().resolve()

    if not file_path.exists():
        raise FileNotFoundError(f"YAML file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(
            f"YAML file must contain a dictionary at the top level: {file_path}"
        )

    return data


# ---------------------------------------------------------------------
# Main project config loader
# ---------------------------------------------------------------------


def load_project_config(
    config_dir: str | Path = "configs",
    paths_file: str | Path | None = None,
) -> dict[str, Any]:
    """
    Load the main project configuration files.

    Parameters
    ----------
    config_dir:
        Directory containing the configuration files.

    paths_file:
        Optional paths file, such as:

            configs/paths.local.yaml
            configs/paths.remote.yaml

    Returns
    -------
    dict
        Dictionary containing all loaded configuration data.

    Example
    -------
    config = load_project_config(
        config_dir="configs",
        paths_file="configs/paths.local.yaml",
    )
    """

    config_dir = Path(config_dir).expanduser().resolve()

    cases_file = config_dir / "cases.yaml"
    studies_file = config_dir / "studies.yaml"
    figures_file = config_dir / "figures.yaml"
    plot_style_file = config_dir / "plot_style.yaml"

    config: dict[str, Any] = {}

    config["config_dir"] = config_dir
    config["cases_data"] = read_yaml(cases_file)
    config["studies_data"] = read_yaml(studies_file)
    config["figures_data"] = read_yaml(figures_file)
    config["plot_style_data"] = read_yaml(plot_style_file)

    if paths_file is not None:
        config["paths_data"] = read_yaml(paths_file)
        config["paths_file"] = Path(paths_file).expanduser().resolve()
    else:
        config["paths_data"] = None
        config["paths_file"] = None

    return config


# ---------------------------------------------------------------------
# Accessors for cases and studies
# ---------------------------------------------------------------------


def get_cases(config: dict[str, Any]) -> dict[str, Any]:
    """
    Return the cases dictionary from the loaded project config.

    Returns
    -------
    dict
        Dictionary of cases from cases.yaml.
    """

    cases_data = config.get("cases_data", {})

    if "cases" not in cases_data:
        raise KeyError("cases.yaml must contain a top-level 'cases' entry.")

    cases = cases_data["cases"]

    if not isinstance(cases, dict):
        raise ValueError("'cases' in cases.yaml must be a dictionary.")

    return cases


def get_studies(config: dict[str, Any]) -> dict[str, Any]:
    """
    Return the studies dictionary from the loaded project config.

    Returns
    -------
    dict
        Dictionary of studies from studies.yaml.
    """

    studies_data = config.get("studies_data", {})

    if "studies" not in studies_data:
        raise KeyError("studies.yaml must contain a top-level 'studies' entry.")

    studies = studies_data["studies"]

    if not isinstance(studies, dict):
        raise ValueError("'studies' in studies.yaml must be a dictionary.")

    return studies


def get_case(config: dict[str, Any], case_id: str) -> dict[str, Any]:
    """
    Return information for a single case.

    Parameters
    ----------
    config:
        Loaded project configuration.

    case_id:
        Case ID, such as 'asym_amp' or 'ctrl_combined'.

    Returns
    -------
    dict
        Case information from cases.yaml.
    """

    cases = get_cases(config)

    if case_id not in cases:
        available = ", ".join(cases.keys())
        raise KeyError(
            f"Case '{case_id}' is not defined in cases.yaml. "
            f"Available cases: {available}"
        )

    return cases[case_id]


def get_study(config: dict[str, Any], study_id: str) -> dict[str, Any]:
    """
    Return information for a single study.

    Parameters
    ----------
    config:
        Loaded project configuration.

    study_id:
        Study ID, such as 'post_steady_state_asymmetry_study' or
        'control_surface_study'.

    Returns
    -------
    dict
        Study information from studies.yaml.
    """

    studies = get_studies(config)

    if study_id not in studies:
        available = ", ".join(studies.keys())
        raise KeyError(
            f"Study '{study_id}' is not defined in studies.yaml. "
            f"Available studies: {available}"
        )

    return studies[study_id]


def get_study_case_ids(
    config: dict[str, Any],
    study_id: str,
    sort_by_plot_order: bool = True,
) -> list[str]:
    """
    Return the case IDs belonging to a study.

    Parameters
    ----------
    config:
        Loaded project configuration.

    study_id:
        Study ID.

    sort_by_plot_order:
        If True, sort cases according to the plot_order field in cases.yaml.

    Returns
    -------
    list[str]
        List of case IDs.
    """

    study = get_study(config, study_id)

    if "cases" not in study:
        raise KeyError(f"Study '{study_id}' is missing a 'cases' entry.")

    case_ids = study["cases"]

    if not isinstance(case_ids, list):
        raise ValueError(f"'cases' for study '{study_id}' must be a list.")

    if sort_by_plot_order:
        cases = get_cases(config)
        case_ids = sorted(
            case_ids,
            key=lambda cid: cases[cid].get("plot_order", 999),
        )

    return case_ids


def get_study_cases(
    config: dict[str, Any],
    study_id: str,
    sort_by_plot_order: bool = True,
) -> dict[str, Any]:
    """
    Return case information for all cases in a study.

    Parameters
    ----------
    config:
        Loaded project configuration.

    study_id:
        Study ID.

    sort_by_plot_order:
        If True, sort cases according to plot_order.

    Returns
    -------
    dict
        Dictionary of case_id -> case_info for the selected study.
    """

    cases = get_cases(config)
    case_ids = get_study_case_ids(
        config,
        study_id,
        sort_by_plot_order=sort_by_plot_order,
    )

    return {case_id: cases[case_id] for case_id in case_ids}


def get_reference_case_id(config: dict[str, Any], study_id: str) -> str | None:
    """
    Return the reference case ID for a study.

    Parameters
    ----------
    config:
        Loaded project configuration.

    study_id:
        Study ID.

    Returns
    -------
    str | None
        Reference case ID, or None if no reference case is defined.
    """

    study = get_study(config, study_id)
    return study.get("reference_case", None)


# ---------------------------------------------------------------------
# Accessors for plot style
# ---------------------------------------------------------------------


def get_plot_style(config: dict[str, Any]) -> dict[str, Any]:
    """
    Return the main plot style dictionary.

    Returns
    -------
    dict
        Plot style dictionary from plot_style.yaml.
    """

    plot_style_data = config.get("plot_style_data", {})

    if "style" not in plot_style_data:
        raise KeyError("plot_style.yaml must contain a top-level 'style' entry.")

    style = plot_style_data["style"]

    if not isinstance(style, dict):
        raise ValueError("'style' in plot_style.yaml must be a dictionary.")

    return style


def get_case_style(config: dict[str, Any], case_id: str) -> dict[str, Any]:
    """
    Return plotting style for a single case.

    Parameters
    ----------
    config:
        Loaded project configuration.

    case_id:
        Case ID.

    Returns
    -------
    dict
        Plot style for the case.

    Notes
    -----
    If the case does not have a detailed style entry in plot_style.yaml,
    this function builds a minimal fallback style from cases.yaml.
    """

    style = get_plot_style(config)
    case_styles = style.get("case_styles", {})

    if case_id in case_styles:
        return case_styles[case_id]

    case = get_case(config, case_id)
    colors = style.get("colors", {})
    color_key = case.get("color_key", case_id)

    return {
        "color": colors.get(color_key, "#000000"),
        "linestyle": case.get("line_style", "-"),
        "marker": case.get("marker", "o"),
        "linewidth": style.get("lines", {}).get("default_linewidth", 1.5),
        "label": case.get("short_label", case_id),
    }


# ---------------------------------------------------------------------
# Accessors for figure definitions
# ---------------------------------------------------------------------


def get_figures(config: dict[str, Any]) -> dict[str, Any]:
    """
    Return figure definitions from figures.yaml.

    Returns
    -------
    dict
        Dictionary of figure definitions.
    """

    figures_data = config.get("figures_data", {})

    figures = figures_data.get("figures", {})

    if figures is None:
        return {}

    if not isinstance(figures, dict):
        raise ValueError("'figures' in figures.yaml must be a dictionary.")

    return figures


def get_figure(config: dict[str, Any], figure_id: str) -> dict[str, Any]:
    """
    Return one figure definition from figures.yaml.

    Parameters
    ----------
    config:
        Loaded project configuration.

    figure_id:
        Figure ID.

    Returns
    -------
    dict
        Figure definition.
    """

    figures = get_figures(config)

    if figure_id not in figures:
        available = ", ".join(figures.keys())
        raise KeyError(
            f"Figure '{figure_id}' is not defined in figures.yaml. "
            f"Available figures: {available}"
        )

    return figures[figure_id]


# ---------------------------------------------------------------------
# Lightweight validation
# ---------------------------------------------------------------------


def validate_config(config: dict[str, Any]) -> None:
    """
    Perform lightweight consistency checks on the loaded configuration.

    This does not check whether raw data files exist. That is handled later
    in path-resolution and processing scripts.

    Raises
    ------
    KeyError or ValueError
        If the configuration is inconsistent.
    """

    cases = get_cases(config)
    studies = get_studies(config)

    required_case_fields = [
        "study",
        "label",
        "short_label",
        "case_type",
        "raw_dir",
        "processed_dir",
        "color_key",
        "line_style",
        "marker",
        "plot_order",
    ]

    for case_id, case in cases.items():
        for field in required_case_fields:
            if field not in case:
                raise KeyError(
                    f"Case '{case_id}' is missing required field '{field}'."
                )

    for study_id, study in studies.items():
        if "cases" not in study:
            raise KeyError(f"Study '{study_id}' is missing required field 'cases'.")

        study_case_ids = study["cases"]

        if not isinstance(study_case_ids, list):
            raise ValueError(f"'cases' for study '{study_id}' must be a list.")

        for case_id in study_case_ids:
            if case_id not in cases:
                raise KeyError(
                    f"Study '{study_id}' references undefined case '{case_id}'."
                )

            case_study = cases[case_id].get("study")
            if case_study != study_id:
                raise ValueError(
                    f"Case '{case_id}' is listed under study '{study_id}', "
                    f"but cases.yaml assigns it to '{case_study}'."
                )

        reference_case = study.get("reference_case", None)

        if reference_case is not None:
            if reference_case not in cases:
                raise KeyError(
                    f"Reference case '{reference_case}' for study '{study_id}' "
                    f"is not defined in cases.yaml."
                )

            if reference_case not in study_case_ids:
                raise ValueError(
                    f"Reference case '{reference_case}' for study '{study_id}' "
                    f"is not listed in that study's cases."
                )


# ---------------------------------------------------------------------
# Convenience summary
# ---------------------------------------------------------------------


def summarize_config(config: dict[str, Any]) -> str:
    """
    Return a human-readable summary of the configured studies and cases.

    Returns
    -------
    str
        Multi-line summary string.
    """

    studies = get_studies(config)
    cases = get_cases(config)

    lines: list[str] = []

    lines.append("Project configuration summary")
    lines.append("=" * 72)

    for study_id, study in studies.items():
        title = study.get("title", study_id)
        reference_case = study.get("reference_case", None)

        lines.append("")
        lines.append(f"Study: {study_id}")
        lines.append(f"Title: {title}")
        lines.append(f"Reference case: {reference_case}")
        lines.append("Cases:")

        case_ids = get_study_case_ids(config, study_id, sort_by_plot_order=True)

        for case_id in case_ids:
            case = cases[case_id]
            plot_order = case.get("plot_order", "")
            label = case.get("label", case_id)
            case_type = case.get("case_type", "")

            lines.append(
                f"  {plot_order:>2}. {case_id:<18} "
                f"-> {label:<28} [{case_type}]"
            )

    return "\n".join(lines)

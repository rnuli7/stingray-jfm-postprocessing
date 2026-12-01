#!/usr/bin/env python3
"""
check_project_config.py

Checks that the configuration files for the stingray JFM post-processing
project are readable and internally consistent.

This script validates:
    1. cases.yaml
    2. studies.yaml
    3. plot_style.yaml
    4. optional paths.local.yaml or paths.remote.yaml

Example usage:
    python scripts/check_project_config.py

    python scripts/check_project_config.py --paths configs/paths.local.yaml

    python scripts/check_project_config.py --config-dir configs --paths configs/paths.remote.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------
# Basic YAML utilities
# ---------------------------------------------------------------------

def read_yaml(file_path: Path) -> dict[str, Any]:
    """Read a YAML file and return a dictionary."""
    if not file_path.exists():
        raise FileNotFoundError(f"Required config file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ValueError(f"YAML file must contain a dictionary at the top level: {file_path}")

    return data


def print_section(title: str) -> None:
    """Print a formatted section title."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def print_warning(message: str) -> None:
    """Print a warning message."""
    print(f"[WARNING] {message}")


def print_error(message: str) -> None:
    """Print an error message."""
    print(f"[ERROR] {message}")


# ---------------------------------------------------------------------
# Validation functions
# ---------------------------------------------------------------------

def validate_cases(cases_data: dict[str, Any]) -> dict[str, Any]:
    """Validate cases.yaml and return the cases dictionary."""
    if "cases" not in cases_data:
        raise KeyError("cases.yaml must contain a top-level 'cases' entry.")

    cases = cases_data["cases"]

    if not isinstance(cases, dict):
        raise ValueError("'cases' entry in cases.yaml must be a dictionary.")

    required_fields = [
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

    for case_id, case_info in cases.items():
        if not isinstance(case_info, dict):
            raise ValueError(f"Case '{case_id}' must be a dictionary.")

        for field in required_fields:
            if field not in case_info:
                raise KeyError(f"Case '{case_id}' is missing required field: '{field}'")

    return cases


def validate_studies(studies_data: dict[str, Any], cases: dict[str, Any]) -> dict[str, Any]:
    """Validate studies.yaml against cases.yaml."""
    if "studies" not in studies_data:
        raise KeyError("studies.yaml must contain a top-level 'studies' entry.")

    studies = studies_data["studies"]

    if not isinstance(studies, dict):
        raise ValueError("'studies' entry in studies.yaml must be a dictionary.")

    for study_id, study_info in studies.items():
        if not isinstance(study_info, dict):
            raise ValueError(f"Study '{study_id}' must be a dictionary.")

        if "cases" not in study_info:
            raise KeyError(f"Study '{study_id}' is missing required field: 'cases'")

        study_cases = study_info["cases"]

        if not isinstance(study_cases, list):
            raise ValueError(f"'cases' for study '{study_id}' must be a list.")

        for case_id in study_cases:
            if case_id not in cases:
                raise KeyError(
                    f"Study '{study_id}' references case '{case_id}', "
                    f"but this case is not defined in cases.yaml."
                )

            actual_study = cases[case_id].get("study")
            if actual_study != study_id:
                raise ValueError(
                    f"Case '{case_id}' is listed under study '{study_id}', "
                    f"but cases.yaml says its study is '{actual_study}'."
                )

        reference_case = study_info.get("reference_case", None)

        if reference_case is not None:
            if reference_case not in cases:
                raise KeyError(
                    f"Reference case '{reference_case}' for study '{study_id}' "
                    f"is not defined in cases.yaml."
                )

            if reference_case not in study_cases:
                raise ValueError(
                    f"Reference case '{reference_case}' for study '{study_id}' "
                    f"is not included in that study's case list."
                )

    return studies


def validate_plot_style(
    plot_style_data: dict[str, Any],
    cases: dict[str, Any],
) -> None:
    """Validate plot_style.yaml against cases.yaml."""
    if "style" not in plot_style_data:
        raise KeyError("plot_style.yaml must contain a top-level 'style' entry.")

    style = plot_style_data["style"]

    if not isinstance(style, dict):
        raise ValueError("'style' entry in plot_style.yaml must be a dictionary.")

    colors = style.get("colors", {})
    case_styles = style.get("case_styles", {})

    if not isinstance(colors, dict):
        raise ValueError("'style.colors' in plot_style.yaml must be a dictionary.")

    if not isinstance(case_styles, dict):
        raise ValueError("'style.case_styles' in plot_style.yaml must be a dictionary.")

    for case_id, case_info in cases.items():
        color_key = case_info.get("color_key", case_id)

        if color_key not in colors:
            print_warning(
                f"Color key '{color_key}' for case '{case_id}' is not defined "
                f"in plot_style.yaml under style.colors."
            )

        if case_id not in case_styles:
            print_warning(
                f"Case style for '{case_id}' is not defined in plot_style.yaml "
                f"under style.case_styles."
            )


def validate_paths(
    paths_data: dict[str, Any] | None,
    cases: dict[str, Any],
) -> None:
    """
    Validate path configuration.

    This does not fail if data folders are missing. It only warns, because the user
    may be running the check on a machine where full data are unavailable.
    """
    if paths_data is None:
        print_warning("No paths file provided. Skipping path existence checks.")
        return

    if "paths" not in paths_data:
        raise KeyError("paths file must contain a top-level 'paths' entry.")

    paths = paths_data["paths"]

    required_path_fields = [
        "data_root",
        "raw_root",
        "processed_root",
        "figures_root",
        "tecplot_exports_root",
        "sample_data_root",
    ]

    for field in required_path_fields:
        if field not in paths:
            raise KeyError(f"paths file is missing required path field: '{field}'")

    raw_root = Path(paths["raw_root"]).expanduser()
    processed_root = Path(paths["processed_root"]).expanduser()

    if not raw_root.exists():
        print_warning(f"Raw-data root does not exist on this machine: {raw_root}")

    if not processed_root.exists():
        print_warning(f"Processed-data root does not exist on this machine: {processed_root}")

    for case_id, case_info in cases.items():
        raw_dir = raw_root / case_info["raw_dir"]
        processed_dir = processed_root / case_info["processed_dir"]

        if not raw_dir.exists():
            print_warning(f"Raw directory missing for case '{case_id}': {raw_dir}")

        if not processed_dir.exists():
            print_warning(f"Processed directory missing for case '{case_id}': {processed_dir}")


# ---------------------------------------------------------------------
# Reporting functions
# ---------------------------------------------------------------------

def print_study_summary(studies: dict[str, Any], cases: dict[str, Any]) -> None:
    """Print a clean summary of studies and cases."""
    print_section("Project configuration summary")

    for study_id, study_info in studies.items():
        title = study_info.get("title", study_id)
        reference_case = study_info.get("reference_case", None)
        study_cases = study_info.get("cases", [])

        print(f"\nStudy: {study_id}")
        print(f"Title: {title}")
        print(f"Reference case: {reference_case}")

        sorted_cases = sorted(
            study_cases,
            key=lambda cid: cases[cid].get("plot_order", 999),
        )

        print("Cases:")

        for case_id in sorted_cases:
            case_info = cases[case_id]
            plot_order = case_info.get("plot_order", "")
            label = case_info.get("label", case_id)
            case_type = case_info.get("case_type", "")
            raw_dir = case_info.get("raw_dir", "")

            print(
                f"  {plot_order:>2}. {case_id:<18} "
                f"-> {label:<24} "
                f"[{case_type}]"
            )
            print(f"      raw_dir: {raw_dir}")


def print_path_summary(paths_data: dict[str, Any] | None) -> None:
    """Print path information if available."""
    print_section("Path summary")

    if paths_data is None:
        print("No paths file provided.")
        return

    paths = paths_data.get("paths", {})

    for key, value in paths.items():
        print(f"{key:<24}: {value}")

    runtime = paths_data.get("runtime", {})
    if runtime:
        print("\nRuntime:")
        for key, value in runtime.items():
            print(f"{key:<24}: {value}")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Check stingray JFM post-processing configuration files."
    )

    parser.add_argument(
        "--config-dir",
        type=str,
        default="configs",
        help="Directory containing cases.yaml, studies.yaml, figures.yaml, and plot_style.yaml.",
    )

    parser.add_argument(
        "--paths",
        type=str,
        default=None,
        help="Optional paths file, e.g. configs/paths.local.yaml or configs/paths.remote.yaml.",
    )

    return parser.parse_args()


def main() -> int:
    """Main driver."""
    args = parse_args()

    config_dir = Path(args.config_dir).expanduser().resolve()

    cases_file = config_dir / "cases.yaml"
    studies_file = config_dir / "studies.yaml"
    plot_style_file = config_dir / "plot_style.yaml"
    figures_file = config_dir / "figures.yaml"

    try:
        print_section("Loading configuration files")

        print(f"Reading: {cases_file}")
        cases_data = read_yaml(cases_file)

        print(f"Reading: {studies_file}")
        studies_data = read_yaml(studies_file)

        print(f"Reading: {plot_style_file}")
        plot_style_data = read_yaml(plot_style_file)

        if figures_file.exists():
            print(f"Reading: {figures_file}")
            _ = read_yaml(figures_file)
        else:
            print_warning(f"figures.yaml not found: {figures_file}")

        paths_data = None
        if args.paths is not None:
            paths_file = Path(args.paths).expanduser().resolve()
            print(f"Reading: {paths_file}")
            paths_data = read_yaml(paths_file)

        print_section("Validating configuration")

        cases = validate_cases(cases_data)
        print(f"Validated {len(cases)} cases.")

        studies = validate_studies(studies_data, cases)
        print(f"Validated {len(studies)} studies.")

        validate_plot_style(plot_style_data, cases)
        print("Validated plot style.")

        validate_paths(paths_data, cases)
        print("Validated paths.")

        print_study_summary(studies, cases)
        print_path_summary(paths_data)

        print_section("Result")
        print("Configuration check completed successfully.")

        return 0

    except Exception as exc:
        print_section("Result")
        print_error(str(exc))
        print("\nConfiguration check failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
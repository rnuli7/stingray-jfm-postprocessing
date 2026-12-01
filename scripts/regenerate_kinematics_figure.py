#!/usr/bin/env python3
"""Replace only the trajectory panel in the assembled kinematics PDF."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import fitz

from stingray_pp.config import get_case, load_project_config
from stingray_pp.legacy_diagnostics import (
    LEGACY_TRAJECTORY_BOX_ASPECT,
    _draw_arrow_trajectory,
    trajectory_sample_cycles_by_case,
)
from stingray_pp.plotting import apply_plot_style, format_axes
from stingray_pp.processed_io import load_processed_case


CASE_IDS = (
    "startup_inline",
    "startup_phase",
    "startup_amp",
    "startup_freq",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument(
        "--paths",
        type=Path,
        default=Path("configs/paths.local.yaml"),
    )
    parser.add_argument(
        "--panel-width-points",
        type=float,
        default=145.0,
        help="Width of the left panel region replaced in the source PDF.",
    )
    return parser.parse_args()


def retained_kinematics(
    config: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Load each full record, respecting case-approved plotting windows."""

    records: dict[str, pd.DataFrame] = {}
    required = {
        "cycle",
        "lateral_displacement_maneuver",
        "forward_displacement",
    }
    for case_id in CASE_IDS:
        bundle = load_processed_case(config, case_id, required=False)
        if "kinematics" not in bundle or bundle["kinematics"].empty:
            raise FileNotFoundError(f"No processed kinematics found for {case_id}.")
        frame = bundle["kinematics"].copy()
        if not required.issubset(frame.columns):
            missing = sorted(required.difference(frame.columns))
            raise KeyError(f"{case_id} kinematics missing columns: {missing}")

        window = get_case(config, case_id).get("approved_plot_window", {})
        if window.get("start_cycle") is not None:
            frame = frame.loc[frame["cycle"] >= float(window["start_cycle"])]
        if window.get("end_cycle") is not None:
            frame = frame.loc[frame["cycle"] <= float(window["end_cycle"])]
        records[case_id] = frame.reset_index(drop=True)

    return records


def render_trajectory_panel(
    config: dict[str, Any],
    kinematics: dict[str, pd.DataFrame],
    time_period: float,
    output: Path,
    width_points: float,
    height_points: float,
) -> None:
    """Render a vector trajectory panel through each retained endpoint."""

    apply_plot_style(config)
    samples = trajectory_sample_cycles_by_case(kinematics, time_period)
    fig = plt.figure(figsize=(width_points / 72.0, height_points / 72.0))
    ax = fig.add_axes((0.18, 0.08, 0.80, 0.865))
    plotted = _draw_arrow_trajectory(
        ax,
        config,
        kinematics,
        samples,
        add_legend_handles=False,
        box_aspect=LEGACY_TRAJECTORY_BOX_ASPECT,
    )
    if not plotted:
        plt.close(fig)
        raise ValueError("No trajectory data were available for the replacement panel.")
    format_axes(
        ax,
        config,
        xlabel=r"$z-z_0$",
        ylabel=r"$x-x_0$",
        title=r"$(a)\;(z-z_0,\;x-x_0)$",
    )
    with plt.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0.0}):
        fig.savefig(output, bbox_inches=None, pad_inches=0, facecolor="white")
    plt.close(fig)


def replace_left_panel(
    source: Path,
    replacement: Path,
    output: Path,
    panel_width: float,
) -> None:
    """Cover and replace the left panel while preserving the right panels."""

    document = fitz.open(source)
    if document.page_count != 1:
        document.close()
        raise ValueError("The kinematics source PDF must contain exactly one page.")
    page = document[0]
    panel_rectangle = fitz.Rect(0.0, 0.0, panel_width, page.rect.height)
    page.add_redact_annot(panel_rectangle, fill=(1.0, 1.0, 1.0))
    page.apply_redactions()
    replacement_document = fitz.open(replacement)
    page.show_pdf_page(
        panel_rectangle,
        replacement_document,
        0,
        keep_proportion=False,
        overlay=True,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    replacement_document.close()
    document.close()


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    config = load_project_config(args.config_dir, args.paths)
    kinematics = retained_kinematics(config)
    time_period = float(config["cases_data"]["metadata"]["time_period"])

    source_document = fitz.open(source)
    if source_document.page_count != 1:
        source_document.close()
        raise ValueError("The kinematics source PDF must contain exactly one page.")
    page_width = float(source_document[0].rect.width)
    page_height = float(source_document[0].rect.height)
    source_document.close()
    if not 0.0 < args.panel_width_points < page_width:
        raise ValueError("panel-width-points must lie inside the source page.")

    with TemporaryDirectory(prefix="kinematics-panel-") as temporary:
        temporary_root = Path(temporary)
        replacement = temporary_root / "trajectory_panel.pdf"
        render_trajectory_panel(
            config,
            kinematics,
            time_period,
            replacement,
            args.panel_width_points,
            page_height,
        )
        replace_left_panel(
            source,
            replacement,
            output,
            args.panel_width_points,
        )

    print(f"saved: {output}")


if __name__ == "__main__":
    main()

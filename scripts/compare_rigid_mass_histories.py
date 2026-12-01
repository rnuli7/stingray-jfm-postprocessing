#!/usr/bin/env python3
"""Compare synchronized rigid-mass histories for two stingray geometries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ORIGINAL_COLOR = "#333333"
V1_COLOR = "#A7945A"
DIFFERENCE_COLOR = "#802626"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--v1", required=True, type=Path)
    parser.add_argument("--period", type=float, default=1.0 / 2.385)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def read_history(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError(f"Expected at least two columns in {path}")
    mass = values[:, 0]
    time = values[:, 1]
    if not np.all(np.diff(time) > 0.0):
        raise ValueError(f"Time must increase strictly in {path}")
    return time, mass


def synchronize(
    original_time: np.ndarray,
    original_mass: np.ndarray,
    v1_time: np.ndarray,
    v1_mass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    original_keys = np.round(original_time, decimals=12)
    v1_keys = np.round(v1_time, decimals=12)
    common, original_indices, v1_indices = np.intersect1d(
        original_keys,
        v1_keys,
        assume_unique=True,
        return_indices=True,
    )
    if common.size == 0:
        raise ValueError("The histories do not contain common timestamps.")
    return (
        original_time[original_indices],
        original_mass[original_indices],
        v1_mass[v1_indices],
    )


def summary_statistics(
    time: np.ndarray,
    original: np.ndarray,
    v1: np.ndarray,
    period: float,
) -> dict[str, float | int]:
    difference = v1 - original
    relative = difference / original
    maximum_index = int(np.argmax(np.abs(relative)))
    return {
        "period": period,
        "sample_count": int(time.size),
        "time_start": float(time[0]),
        "time_end": float(time[-1]),
        "cycle_start": float(time[0] / period),
        "cycle_end": float(time[-1] / period),
        "original_mean_mass": float(np.mean(original)),
        "v1_mean_mass": float(np.mean(v1)),
        "mean_difference": float(np.mean(difference)),
        "mean_difference_relative_ppm": float(
            1.0e6 * np.mean(difference) / np.mean(original)
        ),
        "rms_difference": float(np.sqrt(np.mean(difference**2))),
        "rms_relative_difference_ppm": float(
            1.0e6 * np.sqrt(np.mean(relative**2))
        ),
        "maximum_absolute_difference": float(np.max(np.abs(difference))),
        "maximum_absolute_relative_difference_ppm": float(
            1.0e6 * np.max(np.abs(relative))
        ),
        "maximum_difference_time": float(time[maximum_index]),
        "maximum_difference_cycle": float(time[maximum_index] / period),
        "maximum_difference_phase": float((time[maximum_index] / period) % 1.0),
        "original_peak_to_peak_mass": float(np.ptp(original)),
        "v1_peak_to_peak_mass": float(np.ptp(v1)),
        "original_peak_to_peak_percent_of_mean": float(
            100.0 * np.ptp(original) / np.mean(original)
        ),
        "v1_peak_to_peak_percent_of_mean": float(
            100.0 * np.ptp(v1) / np.mean(v1)
        ),
        "pearson_correlation": float(np.corrcoef(original, v1)[0, 1]),
    }


def cycle_statistics(
    time: np.ndarray,
    original: np.ndarray,
    v1: np.ndarray,
    period: float,
) -> list[dict[str, float | int]]:
    cycle_coordinate = time / period
    cycle_index = np.floor(cycle_coordinate + 1.0e-12).astype(int)
    rows: list[dict[str, float | int]] = []
    for cycle in np.unique(cycle_index):
        selected = cycle_index == cycle
        phase = cycle_coordinate[selected] - cycle
        original_cycle = original[selected]
        v1_cycle = v1[selected]
        difference = v1_cycle - original_cycle
        relative = difference / original_cycle
        rows.append(
            {
                "cycle": int(cycle),
                "sample_count": int(np.count_nonzero(selected)),
                "phase_start": float(phase[0]),
                "phase_end": float(phase[-1]),
                "phase_span": float(phase[-1] - phase[0]),
                "original_mean_mass": float(np.mean(original_cycle)),
                "v1_mean_mass": float(np.mean(v1_cycle)),
                "mean_difference": float(np.mean(difference)),
                "mean_difference_relative_ppm": float(
                    1.0e6 * np.mean(difference) / np.mean(original_cycle)
                ),
                "rms_relative_difference_ppm": float(
                    1.0e6 * np.sqrt(np.mean(relative**2))
                ),
                "maximum_absolute_relative_difference_ppm": float(
                    1.0e6 * np.max(np.abs(relative))
                ),
                "original_peak_to_peak_mass": float(np.ptp(original_cycle)),
                "v1_peak_to_peak_mass": float(np.ptp(v1_cycle)),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.minorticks_on()
    ax.tick_params(
        which="both",
        direction="in",
        top=True,
        right=True,
        labelsize=8,
    )
    ax.tick_params(which="major", length=3.5, width=0.7)
    ax.tick_params(which="minor", length=2.0, width=0.55)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)


def plot_comparison(
    time: np.ndarray,
    original: np.ndarray,
    v1: np.ndarray,
    period: float,
    output_dir: Path,
) -> None:
    cycle = time / period
    relative_ppm = 1.0e6 * (v1 - original) / original
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "lines.linewidth": 0.85,
            "savefig.bbox": "tight",
        }
    ):
        fig, axes = plt.subplots(
            2,
            1,
            figsize=(5.7, 4.4),
            sharex=True,
            gridspec_kw={"height_ratios": (1.5, 1.0), "hspace": 0.12},
        )
        axes[0].plot(cycle, original, color=ORIGINAL_COLOR, label="Original")
        axes[0].plot(
            cycle,
            v1,
            color=V1_COLOR,
            linestyle="--",
            label="v1",
        )
        axes[0].set_ylabel(r"$M$")
        axes[0].set_title(r"$(a)\quad M(t)$", fontsize=9)
        axes[0].legend(frameon=False, ncol=2, loc="best")

        axes[1].plot(cycle, relative_ppm, color=DIFFERENCE_COLOR)
        axes[1].axhline(0.0, color="0.35", linewidth=0.55)
        axes[1].set_ylabel(r"$10^6(M_{\mathrm{v1}}-M_{\mathrm{orig}})/M_{\mathrm{orig}}$")
        axes[1].set_xlabel(r"$t/T$")
        axes[1].set_title(
            r"$(b)\quad \Delta M/M_{\mathrm{orig}}$",
            fontsize=9,
        )

        right_limit = max(2.0, np.ceil(10.0 * cycle[-1]) / 10.0)
        for ax in axes:
            format_axis(ax)
            ax.set_xlim(0.0, right_limit)
            ax.axvline(1.0, color="0.65", linewidth=0.55, linestyle=":")
        for extension in ("pdf", "png"):
            fig.savefig(
                output_dir / f"rigid_mass_original_vs_v1.{extension}",
                dpi=400,
            )
        plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.period <= 0.0:
        raise ValueError("The undulation period must be positive.")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    original_time, original_mass = read_history(args.original)
    v1_time, v1_mass = read_history(args.v1)
    time, original, v1 = synchronize(
        original_time,
        original_mass,
        v1_time,
        v1_mass,
    )

    summary = summary_statistics(time, original, v1, args.period)
    cycles = cycle_statistics(time, original, v1, args.period)
    (output_dir / "rigid_mass_comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(output_dir / "rigid_mass_cycle_comparison.csv", cycles)
    pointwise_rows = [
        {
            "time": float(sample_time),
            "t_over_T": float(sample_time / args.period),
            "phase": float((sample_time / args.period) % 1.0),
            "original_mass": float(original_value),
            "v1_mass": float(v1_value),
            "difference": float(v1_value - original_value),
            "relative_difference_ppm": float(
                1.0e6 * (v1_value - original_value) / original_value
            ),
        }
        for sample_time, original_value, v1_value in zip(
            time,
            original,
            v1,
            strict=True,
        )
    ]
    write_csv(output_dir / "rigid_mass_synchronized.csv", pointwise_rows)
    plot_comparison(time, original, v1, args.period, output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Screen original and repaired fish meshes through the startup frequency gait."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stingray_pp.gait_kinematics import (
    GaitParameters,
    extract_trailing_edge,
    gait_displacement_velocity,
    read_fortran_ucd,
)


REPAIR_SETS = {
    "anterior": ((5572, 1447), (3448, 7207), (6126, 2177)),
    "face933": ((933, 1910),),
    "anterior-plus-face933": (
        (5572, 1447),
        (3448, 7207),
        (6126, 2177),
        (933, 1910),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=1001)
    parser.add_argument("--cycles", type=float, default=5.0)
    parser.add_argument(
        "--repair-set",
        choices=tuple(REPAIR_SETS),
        default="anterior",
        help="Face pairs expected to differ between the two meshes.",
    )
    return parser.parse_args()


def face_state(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    triangles = vertices[faces]
    edge_01 = triangles[:, 1] - triangles[:, 0]
    edge_12 = triangles[:, 2] - triangles[:, 1]
    edge_20 = triangles[:, 0] - triangles[:, 2]
    cross = np.cross(edge_01, -edge_20)
    twice_area = np.linalg.norm(cross, axis=1)
    area = 0.5 * twice_area
    denominator = (
        np.einsum("ij,ij->i", edge_01, edge_01)
        + np.einsum("ij,ij->i", edge_12, edge_12)
        + np.einsum("ij,ij->i", edge_20, edge_20)
    )
    quality = 2.0 * np.sqrt(3.0) * twice_area / denominator
    normals = np.divide(
        cross,
        twice_area[:, None],
        out=np.zeros_like(cross),
        where=twice_area[:, None] > 1.0e-15,
    )
    return quality, area, normals


def volume_and_centroid(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[float, np.ndarray]:
    triangles = vertices[faces]
    volume_six = np.einsum(
        "ij,ij->i",
        triangles[:, 0],
        np.cross(triangles[:, 1], triangles[:, 2]),
    )
    signed_volume = float(np.sum(volume_six) / 6.0)
    centroid = np.sum(
        volume_six[:, None]
        * (triangles[:, 0] + triangles[:, 1] + triangles[:, 2])
        / 24.0,
        axis=0,
    ) / signed_volume
    return signed_volume, centroid


def face_neighbors(faces: np.ndarray, selected: set[int]) -> set[int]:
    selected_vertices = set(int(value) for value in faces[list(selected)].ravel())
    return {
        index
        for index, face in enumerate(faces)
        if any(int(vertex) in selected_vertices for vertex in face)
    }


def trailing_edge_audit(original: Any, candidate: Any) -> dict[str, Any]:
    old = extract_trailing_edge(original).sort_values("z_relative").reset_index(drop=True)
    new = extract_trailing_edge(candidate).sort_values("z_relative").reset_index(drop=True)
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        raise AssertionError("The repaired mesh changed the trailing-edge table structure.")

    numeric_columns = [column for column in old.columns if pd.api.types.is_numeric_dtype(old[column])]
    maximum_differences = {
        column: float(np.max(np.abs(old[column].to_numpy() - new[column].to_numpy())))
        for column in numeric_columns
    }
    categorical_identical = all(
        old[column].equals(new[column])
        for column in old.columns
        if column not in numeric_columns
    )
    return {
        "stations": len(old),
        "categorical_columns_identical": categorical_identical,
        "maximum_absolute_differences": maximum_differences,
        "identical": categorical_identical
        and all(value == 0.0 for value in maximum_differences.values()),
    }


def _format_axes(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    ax.minorticks_on()
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)


def plot_patch_history(
    history: pd.DataFrame,
    output_dir: Path,
    face_pairs: tuple[tuple[int, int], ...],
) -> None:
    fig, axes_array = plt.subplots(
        len(face_pairs),
        1,
        figsize=(6.4, 2.25 * len(face_pairs) + 0.5),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes_array)
    for ax, pair in zip(axes, face_pairs):
        prefix = f"f{pair[0]}_f{pair[1]}"
        ax.plot(
            history["t_over_T"],
            history[f"{prefix}_original_min_q"],
            color="0.55",
            linewidth=0.8,
            label="Original",
        )
        ax.plot(
            history["t_over_T"],
            history[f"{prefix}_candidate_min_q"],
            color="#5E597D",
            linewidth=0.9,
            label="Edge-flip candidate",
        )
        ax.axvspan(3.3, 4.7, color="0.92", linewidth=0.0, zorder=-10)
        ax.set_ylabel(r"$q_{\min}$")
        ax.set_title(rf"Faces $({pair[0]},\,{pair[1]})$", fontsize=9)
        _format_axes(ax)
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    axes[-1].set_xlabel(r"$t/T$")
    axes[-1].set_xlim(0.0, 5.0)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"frequency_gait_patch_quality.{suffix}", dpi=300)
    plt.close(fig)


def plot_global_history(history: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.0), sharex=True, constrained_layout=True)
    axes[0].plot(
        history["t_over_T"],
        history["original_global_min_q"],
        color="0.55",
        linewidth=0.8,
        label="Original",
    )
    axes[0].plot(
        history["t_over_T"],
        history["candidate_global_min_q"],
        color="#5E597D",
        linewidth=0.9,
        label="Edge-flip candidate",
    )
    volume_error = np.abs(
        history["candidate_volume"] - history["original_volume"]
    ) / np.abs(history["original_volume"])
    axes[1].semilogy(
        history["t_over_T"],
        np.maximum(volume_error, np.finfo(float).tiny),
        color="#802626",
        linewidth=0.9,
    )
    axes[0].set_ylabel(r"$q_{\min}$")
    axes[1].set_ylabel(r"$|\Delta V|/V$")
    axes[1].set_xlabel(r"$t/T$")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    for ax in axes:
        ax.axvspan(3.3, 4.7, color="0.92", linewidth=0.0, zorder=-10)
        ax.set_xlim(0.0, 5.0)
        _format_axes(ax)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"frequency_gait_global_quality.{suffix}", dpi=300)
    plt.close(fig)


def plot_pair_normal_history(
    history: pd.DataFrame,
    output_dir: Path,
    face_pairs: tuple[tuple[int, int], ...],
) -> None:
    fig, axes_array = plt.subplots(
        len(face_pairs),
        1,
        figsize=(6.4, 2.25 * len(face_pairs) + 0.5),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes_array)
    for ax, pair in zip(axes, face_pairs):
        prefix = f"f{pair[0]}_f{pair[1]}"
        ax.plot(
            history["t_over_T"],
            history[f"{prefix}_original_normal_dot"],
            color="0.55",
            linewidth=0.8,
            label="Original",
        )
        ax.plot(
            history["t_over_T"],
            history[f"{prefix}_candidate_normal_dot"],
            color="#5E597D",
            linewidth=0.9,
            label="Edge-flip candidate",
        )
        ax.axhline(0.0, color="0.2", linewidth=0.6)
        ax.axvspan(3.3, 4.7, color="0.92", linewidth=0.0, zorder=-10)
        ax.set_ylabel(r"$\boldsymbol{n}_1\!\cdot\!\boldsymbol{n}_2$")
        ax.set_title(rf"Faces $({pair[0]},\,{pair[1]})$", fontsize=9)
        _format_axes(ax)
    axes[0].legend(frameon=False, ncol=2, loc="lower right")
    axes[-1].set_xlabel(r"$t/T$")
    axes[-1].set_xlim(0.0, 5.0)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"frequency_gait_pair_normal_alignment.{suffix}", dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.samples < 1000:
        raise ValueError("Use at least 1000 samples for the frequency-gait screen.")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    original = read_fortran_ucd(args.original)
    candidate = read_fortran_ucd(args.candidate)
    repair_face_pairs = REPAIR_SETS[args.repair_set]
    if not np.array_equal(original.vertices, candidate.vertices):
        raise ValueError("The candidate changes welded vertex coordinates.")
    if len(original.faces) != len(candidate.faces):
        raise ValueError("The original and candidate face counts differ.")

    changed = set(
        int(value)
        for value in np.flatnonzero(
            np.any(original.faces != candidate.faces, axis=1)
        )
    )
    expected_changed = {face - 1 for pair in repair_face_pairs for face in pair}
    if changed != expected_changed:
        raise ValueError(f"Unexpected changed face set: {sorted(index + 1 for index in changed)}")
    one_ring = face_neighbors(original.faces, changed) | face_neighbors(candidate.faces, changed)

    params = GaitParameters()
    cycles = np.linspace(0.0, args.cycles, args.samples)
    face_count = len(original.faces)
    old_min_quality = np.full(face_count, np.inf)
    new_min_quality = np.full(face_count, np.inf)
    old_min_area = np.full(face_count, np.inf)
    new_min_area = np.full(face_count, np.inf)
    new_min_quality_cycle = np.zeros(face_count)
    new_min_consecutive_normal_dot = np.ones(face_count)
    previous_new_normals: np.ndarray | None = None
    history_rows: list[dict[str, float]] = []

    for cycle in cycles:
        time = cycle / params.base_frequency
        displacement, _ = gait_displacement_velocity(
            candidate.relative_vertices[:, 0],
            candidate.relative_vertices[:, 2],
            time,
            swim_mode=4,
            half_width=candidate.half_width,
            x_geometry=candidate.vertices[:, 0],
            x_geometry_min=float(candidate.vertices[:, 0].min()),
            disc_length=candidate.length,
            params=params,
            settled=False,
            startup_derivative_mode="fortran",
        )
        old_vertices = original.vertices.copy()
        new_vertices = candidate.vertices.copy()
        old_vertices[:, 1] += displacement
        new_vertices[:, 1] += displacement
        old_quality, old_area, old_normals = face_state(old_vertices, original.faces)
        new_quality, new_area, new_normals = face_state(new_vertices, candidate.faces)

        old_min_quality = np.minimum(old_min_quality, old_quality)
        new_min_area = np.minimum(new_min_area, new_area)
        old_min_area = np.minimum(old_min_area, old_area)
        improved = new_quality < new_min_quality
        new_min_quality[improved] = new_quality[improved]
        new_min_quality_cycle[improved] = cycle
        if previous_new_normals is not None:
            consecutive_dot = np.einsum("ij,ij->i", previous_new_normals, new_normals)
            new_min_consecutive_normal_dot = np.minimum(
                new_min_consecutive_normal_dot,
                consecutive_dot,
            )
        previous_new_normals = new_normals

        old_volume, old_centroid = volume_and_centroid(old_vertices, original.faces)
        new_volume, new_centroid = volume_and_centroid(new_vertices, candidate.faces)
        row: dict[str, float] = {
            "t_over_T": float(cycle),
            "original_global_min_q": float(np.min(old_quality)),
            "candidate_global_min_q": float(np.min(new_quality)),
            "original_global_min_area": float(np.min(old_area)),
            "candidate_global_min_area": float(np.min(new_area)),
            "original_volume": old_volume,
            "candidate_volume": new_volume,
            "centroid_delta_norm_over_L": float(
                np.linalg.norm(new_centroid - old_centroid) / original.length
            ),
        }
        for pair in repair_face_pairs:
            indices = np.asarray(pair, dtype=int) - 1
            prefix = f"f{pair[0]}_f{pair[1]}"
            row[f"{prefix}_original_min_q"] = float(np.min(old_quality[indices]))
            row[f"{prefix}_candidate_min_q"] = float(np.min(new_quality[indices]))
            row[f"{prefix}_candidate_min_area"] = float(np.min(new_area[indices]))
            row[f"{prefix}_original_normal_dot"] = float(
                np.dot(old_normals[indices[0]], old_normals[indices[1]])
            )
            row[f"{prefix}_candidate_normal_dot"] = float(
                np.dot(new_normals[indices[0]], new_normals[indices[1]])
            )
        history_rows.append(row)

    history = pd.DataFrame(history_rows)
    history_path = output_dir / "frequency_gait_history.csv"
    history.to_csv(history_path, index=False)

    face_table = pd.DataFrame(
        {
            "face_id": np.arange(1, face_count + 1),
            "changed_face": [index in changed for index in range(face_count)],
            "one_ring_face": [index in one_ring for index in range(face_count)],
            "original_min_quality": old_min_quality,
            "candidate_min_quality": new_min_quality,
            "candidate_min_quality_t_over_T": new_min_quality_cycle,
            "original_min_area": old_min_area,
            "candidate_min_area": new_min_area,
            "candidate_min_consecutive_normal_dot": new_min_consecutive_normal_dot,
        }
    )
    face_path = output_dir / "frequency_gait_face_minima.csv"
    face_table.to_csv(face_path, index=False)

    unchanged = np.asarray([index not in changed for index in range(face_count)])
    unchanged_quality_difference = float(
        np.max(np.abs(new_min_quality[unchanged] - old_min_quality[unchanged]))
    )
    critical = history[(history["t_over_T"] >= 3.3) & (history["t_over_T"] <= 4.7)]
    volume_error = np.abs(history["candidate_volume"] - history["original_volume"]) / np.abs(
        history["original_volume"]
    )
    pair_summaries: list[dict[str, Any]] = []
    for pair in repair_face_pairs:
        prefix = f"f{pair[0]}_f{pair[1]}"
        original_normal_column = history[f"{prefix}_original_normal_dot"]
        candidate_normal_column = history[f"{prefix}_candidate_normal_dot"]
        original_normal_index = int(original_normal_column.idxmin())
        candidate_normal_index = int(candidate_normal_column.idxmin())
        pair_summaries.append(
            {
                "face_pair": list(pair),
                "original_minimum_quality": float(
                    history[f"{prefix}_original_min_q"].min()
                ),
                "candidate_minimum_quality": float(
                    history[f"{prefix}_candidate_min_q"].min()
                ),
                "candidate_minimum_quality_critical_window": float(
                    critical[f"{prefix}_candidate_min_q"].min()
                ),
                "candidate_minimum_area": float(
                    history[f"{prefix}_candidate_min_area"].min()
                ),
                "original_minimum_pair_normal_dot": float(
                    original_normal_column.iloc[original_normal_index]
                ),
                "original_minimum_pair_normal_dot_t_over_T": float(
                    history["t_over_T"].iloc[original_normal_index]
                ),
                "candidate_minimum_pair_normal_dot": float(
                    candidate_normal_column.iloc[candidate_normal_index]
                ),
                "candidate_minimum_pair_normal_dot_t_over_T": float(
                    history["t_over_T"].iloc[candidate_normal_index]
                ),
            }
        )

    trailing_edge = trailing_edge_audit(original, candidate)
    worst_faces: list[dict[str, Any]] = []
    for face_index in np.argsort(new_min_quality)[:10]:
        centroid = candidate.relative_vertices[candidate.faces[face_index]].mean(axis=0)
        worst_faces.append(
            {
                "face_id": int(face_index + 1),
                "changed_face": bool(face_index in changed),
                "one_ring_face": bool(face_index in one_ring),
                "minimum_quality": float(new_min_quality[face_index]),
                "minimum_quality_t_over_T": float(new_min_quality_cycle[face_index]),
                "minimum_consecutive_normal_dot": float(
                    new_min_consecutive_normal_dot[face_index]
                ),
                "relative_centroid": centroid.tolist(),
            }
        )
    preexisting_normal_reversals: list[dict[str, Any]] = []
    for face_index in np.flatnonzero(
        unchanged & (new_min_consecutive_normal_dot < 0.0)
    ):
        centroid = candidate.relative_vertices[candidate.faces[face_index]].mean(axis=0)
        preexisting_normal_reversals.append(
            {
                "face_id": int(face_index + 1),
                "minimum_quality": float(new_min_quality[face_index]),
                "minimum_quality_t_over_T": float(new_min_quality_cycle[face_index]),
                "minimum_consecutive_normal_dot": float(
                    new_min_consecutive_normal_dot[face_index]
                ),
                "relative_centroid": centroid.tolist(),
            }
        )
    report = {
        "original": str(Path(args.original).expanduser().resolve()),
        "candidate": str(Path(args.candidate).expanduser().resolve()),
        "gait": {
            "swim_mode": 4,
            "startup_ramp_active": True,
            "base_frequency_hz": params.base_frequency,
            "modified_fin_frequency_hz": params.fast_frequency,
            "frequency_ratio": params.fast_frequency / params.base_frequency,
            "base_cycles": args.cycles,
            "samples": args.samples,
        },
        "repair_set": args.repair_set,
        "changed_face_ids": sorted(index + 1 for index in changed),
        "one_ring_face_count": len(one_ring),
        "original_global_minimum_quality": float(old_min_quality.min()),
        "original_global_minimum_quality_face": int(old_min_quality.argmin() + 1),
        "candidate_global_minimum_quality": float(new_min_quality.min()),
        "candidate_global_minimum_quality_face": int(new_min_quality.argmin() + 1),
        "candidate_global_minimum_quality_t_over_T": float(
            new_min_quality_cycle[new_min_quality.argmin()]
        ),
        "unchanged_face_minimum_quality_max_difference": unchanged_quality_difference,
        "candidate_one_ring_minimum_consecutive_normal_dot": float(
            new_min_consecutive_normal_dot[list(one_ring)].min()
        ),
        "maximum_relative_volume_difference": float(volume_error.max()),
        "maximum_centroid_difference_over_L": float(
            history["centroid_delta_norm_over_L"].max()
        ),
        "pair_summaries": pair_summaries,
        "candidate_worst_faces": worst_faces,
        "preexisting_unchanged_normal_reversals": preexisting_normal_reversals,
        "trailing_edge_audit": trailing_edge,
        "acceptance": {
            "at_least_1000_samples": args.samples >= 1000,
            "all_unchanged_faces_numerically_identical": unchanged_quality_difference < 1.0e-14,
            "no_one_ring_normal_reversal": float(
                new_min_consecutive_normal_dot[list(one_ring)].min()
            ) > 0.0,
            "all_repaired_pair_minima_above_0p02": all(
                item["candidate_minimum_quality"] > 0.02 for item in pair_summaries
            ),
            "all_repaired_pair_normals_coherent": all(
                item["candidate_minimum_pair_normal_dot"] > 0.0
                for item in pair_summaries
            ),
            "trailing_edge_identical": trailing_edge["identical"],
            "relative_volume_difference_below_1e_5": float(volume_error.max()) < 1.0e-5,
        },
    }
    report["accepted_for_local_repair"] = all(report["acceptance"].values())
    warnings: list[str] = []
    if preexisting_normal_reversals:
        warnings.append(
            "At least one unchanged face has a pre-existing normal reversal "
            "under the frequency gait."
        )
    if not report["acceptance"]["all_repaired_pair_normals_coherent"]:
        warnings.append(
            "At least one retriangulated pair folds to opposing face normals "
            "during the frequency gait."
        )
    report["global_mesh_warning"] = " ".join(warnings) if warnings else None
    report_path = output_dir / "frequency_gait_screen.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    plot_patch_history(history, output_dir, repair_face_pairs)
    plot_global_history(history, output_dir)
    plot_pair_normal_history(history, output_dir, repair_face_pairs)
    print(f"Wrote screen report: {report_path}")
    print(f"Wrote face minima:   {face_path}")
    print(f"Wrote gait history:  {history_path}")
    print(
        "Global minimum quality, original/candidate: "
        f"{report['original_global_minimum_quality']:.6e} / "
        f"{report['candidate_global_minimum_quality']:.6e}"
    )
    print(f"Accepted for local repair: {report['accepted_for_local_repair']}")
    if report["global_mesh_warning"]:
        print(f"Warning: {report['global_mesh_warning']}")


if __name__ == "__main__":
    main()

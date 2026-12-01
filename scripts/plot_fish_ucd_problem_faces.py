#!/usr/bin/env python3
"""Plot original stingray geometry with repaired and residual faces highlighted."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from stingray_pp.gait_kinematics import read_fortran_ucd


REPAIRED_PROBLEM_FACES = (5572, 3448, 6126)
EDGE_FLIP_PARTNERS = (1447, 7207, 2177)
FACE_933 = (933,)
FACE_1204 = (1204,)
FACE_933_ONE_RING = (
    930,
    931,
    933,
    934,
    1909,
    1910,
    3871,
    4318,
    5156,
    5158,
    5159,
    5160,
    5928,
)

COLORS = {
    "problem": "#802626",
    "partner": "#E68318",
    "face933": "#5E597D",
    "face1204": "#187A86",
    "ring": "#C9C5D8",
    "body": "#ECECEC",
    "edge": "#B7B7B7",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def neighboring_faces(faces: np.ndarray, face_ids: tuple[int, ...]) -> tuple[int, ...]:
    indices = np.asarray(face_ids, dtype=int) - 1
    vertices = set(int(value) for value in faces[indices].ravel())
    return tuple(
        index + 1
        for index, face in enumerate(faces)
        if any(int(vertex) in vertices for vertex in face)
    )


def body_coordinates(vertices: np.ndarray) -> tuple[np.ndarray, float, float]:
    length = float(np.ptp(vertices[:, 0]))
    x_min = float(vertices[:, 0].min())
    y_center = float(0.5 * (vertices[:, 1].min() + vertices[:, 1].max()))
    coordinates = np.column_stack(
        [
            (vertices[:, 0] - x_min) / length,
            (vertices[:, 1] - y_center) / length,
            vertices[:, 2] / length,
        ]
    )
    return coordinates, length, y_center


def projected_polygons(
    coordinates: np.ndarray,
    faces: np.ndarray,
    axes: tuple[int, int],
    face_ids: tuple[int, ...] | None = None,
) -> list[np.ndarray]:
    selected = faces if face_ids is None else faces[np.asarray(face_ids, dtype=int) - 1]
    return [coordinates[face][:, axes] for face in selected]


def add_surface(
    ax: plt.Axes,
    coordinates: np.ndarray,
    faces: np.ndarray,
    projection: tuple[int, int],
    *,
    edge_width: float,
) -> None:
    base = PolyCollection(
        projected_polygons(coordinates, faces, projection),
        facecolors=COLORS["body"],
        edgecolors=COLORS["edge"],
        linewidths=edge_width,
        rasterized=True,
        zorder=1,
    )
    ax.add_collection(base)
    ring = PolyCollection(
        projected_polygons(coordinates, faces, projection, FACE_933_ONE_RING),
        facecolors=COLORS["ring"],
        edgecolors=COLORS["face933"],
        linewidths=0.35,
        alpha=0.70,
        zorder=3,
    )
    ax.add_collection(ring)
    for face_ids, color, zorder in [
        (REPAIRED_PROBLEM_FACES, COLORS["problem"], 5),
        (EDGE_FLIP_PARTNERS, COLORS["partner"], 4),
        (FACE_933, COLORS["face933"], 7),
        (FACE_1204, COLORS["face1204"], 6),
    ]:
        collection = PolyCollection(
            projected_polygons(coordinates, faces, projection, face_ids),
            facecolors=color,
            edgecolors="white",
            linewidths=0.45,
            zorder=zorder,
        )
        ax.add_collection(collection)


def add_centroid_markers(
    ax: plt.Axes,
    coordinates: np.ndarray,
    faces: np.ndarray,
    projection: tuple[int, int],
    *,
    labels: tuple[int, ...] = (),
    label_offsets: dict[int, tuple[int, int]] | None = None,
) -> None:
    if label_offsets is None:
        label_offsets = {}
    groups = [
        (REPAIRED_PROBLEM_FACES, COLORS["problem"], "o"),
        (EDGE_FLIP_PARTNERS, COLORS["partner"], "s"),
        (FACE_933, COLORS["face933"], "D"),
        (FACE_1204, COLORS["face1204"], "P"),
    ]
    for face_ids, color, marker in groups:
        for face_id in face_ids:
            centroid = coordinates[faces[face_id - 1]].mean(axis=0)
            point = centroid[list(projection)]
            ax.scatter(
                point[0],
                point[1],
                s=19,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                zorder=10,
            )
            if face_id in labels:
                offset = label_offsets.get(face_id, (5, 5))
                ax.annotate(
                    f"F{face_id}",
                    point,
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=6.5,
                    color="black",
                    arrowprops={
                        "arrowstyle": "-",
                        "color": color,
                        "linewidth": 0.45,
                        "shrinkA": 1.0,
                        "shrinkB": 2.0,
                    },
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.82,
                        "pad": 0.5,
                    },
                    zorder=12,
                )


def set_zoom_limits(
    ax: plt.Axes,
    coordinates: np.ndarray,
    faces: np.ndarray,
    projection: tuple[int, int],
    context_faces: tuple[int, ...],
) -> None:
    points = coordinates[faces[np.asarray(context_faces, dtype=int) - 1]][
        :, :, list(projection)
    ].reshape(-1, 2)
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    span = np.maximum(upper - lower, np.array([0.0025, 0.0025]))
    padding = 0.16 * span
    ax.set_xlim(lower[0] - padding[0], upper[0] + padding[0])
    ax.set_ylim(lower[1] - padding[1], upper[1] + padding[1])


def format_axis(
    ax: plt.Axes,
    xlabel: str,
    ylabel: str,
    *,
    show_labels: bool,
    equal_aspect: bool,
) -> None:
    ax.grid(False)
    ax.set_aspect("equal" if equal_aspect else "auto", adjustable="box")
    ax.tick_params(direction="in", which="both", top=True, right=True, labelsize=7)
    ax.minorticks_on()
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
    if show_labels:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)


def plot_view(
    coordinates: np.ndarray,
    faces: np.ndarray,
    output_dir: Path,
    *,
    name: str,
    projection: tuple[int, int],
    ylabel: str,
) -> None:
    figure_height = 5.2 if name == "top" else 4.2
    fig = plt.figure(figsize=(9.0, figure_height))
    grid = fig.add_gridspec(3, 2, width_ratios=(2.35, 1.0))
    fig.subplots_adjust(
        left=0.065,
        right=0.985,
        bottom=0.105,
        top=0.84,
        wspace=0.23,
        hspace=0.48,
    )
    main = fig.add_subplot(grid[:, 0])
    zoom_axes = [fig.add_subplot(grid[index, 1]) for index in range(3)]

    add_surface(main, coordinates, faces, projection, edge_width=0.08)
    add_centroid_markers(main, coordinates, faces, projection)
    main.autoscale_view()
    main.margins(0.025)
    main.set_title("Full geometry", fontsize=9)
    format_axis(
        main,
        r"$x_b/L$",
        ylabel,
        show_labels=True,
        equal_aspect=True,
    )

    anterior_context = neighboring_faces(
        faces,
        REPAIRED_PROBLEM_FACES + EDGE_FLIP_PARTNERS,
    )
    face1204_context = neighboring_faces(faces, FACE_1204)
    zoom_specs = [
        (
            zoom_axes[0],
            "Accepted anterior repairs",
            anterior_context,
            REPAIRED_PROBLEM_FACES + EDGE_FLIP_PARTNERS,
            {
                5572: (-29, 8),
                1447: (7, -12),
                3448: (-30, 8),
                7207: (7, -12),
                6126: (-30, 8),
                2177: (7, -12),
            },
        ),
        (
            zoom_axes[1],
            "Face 933 and tested one-ring",
            FACE_933_ONE_RING,
            FACE_933,
            {933: (8, 5)},
        ),
        (
            zoom_axes[2],
            "Residual global minimum",
            face1204_context,
            FACE_1204,
            {1204: (8, 5)},
        ),
    ]
    for index, (ax, title, context, labels, label_offsets) in enumerate(zoom_specs):
        add_surface(ax, coordinates, faces, projection, edge_width=0.12)
        add_centroid_markers(
            ax,
            coordinates,
            faces,
            projection,
            labels=labels,
            label_offsets=label_offsets,
        )
        set_zoom_limits(ax, coordinates, faces, projection, context)
        ax.set_title(title, fontsize=8)
        format_axis(
            ax,
            r"$x_b/L$",
            ylabel,
            show_labels=index == len(zoom_specs) - 1,
            equal_aspect=False,
        )

    handles = [
        Line2D(
            [],
            [],
            color=COLORS["problem"],
            marker="o",
            linestyle="none",
            markersize=5,
            label="Problem face repaired in v1",
        ),
        Line2D(
            [],
            [],
            color=COLORS["partner"],
            marker="s",
            linestyle="none",
            markersize=5,
            label="Edge-flip partner",
        ),
        Line2D(
            [],
            [],
            color=COLORS["face933"],
            marker="D",
            linestyle="none",
            markersize=5,
            label="Residual face 933",
        ),
        Line2D(
            [],
            [],
            color=COLORS["face1204"],
            marker="P",
            linestyle="none",
            markersize=5,
            label="Residual face 1204",
        ),
        Patch(
            facecolor=COLORS["ring"],
            edgecolor=COLORS["face933"],
            label="Tested face-933 one-ring",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=3,
        frameon=False,
        fontsize=7.5,
    )
    for extension in ("pdf", "png"):
        fig.savefig(output_dir / f"fish_problem_faces_{name}.{extension}", dpi=400)
    plt.close(fig)


def write_face_table(
    coordinates: np.ndarray,
    faces: np.ndarray,
    output_dir: Path,
) -> None:
    rows = []
    groups = [
        (REPAIRED_PROBLEM_FACES, "problem_face_repaired_v1"),
        (EDGE_FLIP_PARTNERS, "edge_flip_partner"),
        (FACE_933, "residual_face_933"),
        (FACE_1204, "residual_face_1204"),
    ]
    for face_ids, category in groups:
        for face_id in face_ids:
            centroid = coordinates[faces[face_id - 1]].mean(axis=0)
            rows.append(
                {
                    "face_id": face_id,
                    "category": category,
                    "x_b_over_L": centroid[0],
                    "y_b_over_L": centroid[1],
                    "z_over_L": centroid[2],
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "fish_problem_face_locations.csv", index=False)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    mesh = read_fortran_ucd(args.geometry)
    coordinates, _, _ = body_coordinates(mesh.vertices)
    plot_view(
        coordinates,
        mesh.faces,
        output_dir,
        name="top",
        projection=(0, 2),
        ylabel=r"$z/L$",
    )
    plot_view(
        coordinates,
        mesh.faces,
        output_dir,
        name="side",
        projection=(0, 1),
        ylabel=r"$y_b/L$",
    )
    write_face_table(coordinates, mesh.faces, output_dir)
    print(f"Wrote highlighted geometry views to {output_dir}")


if __name__ == "__main__":
    main()

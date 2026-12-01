#!/usr/bin/env python3
"""Compare closed-surface mass properties for two solver-compatible UCD meshes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from stingray_pp.gait_kinematics import (
    SurfaceMesh,
    mesh_topology_summary,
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
    parser.add_argument("--output", required=True, type=Path, help="JSON report path.")
    parser.add_argument(
        "--csv",
        type=Path,
        help="Flat global-metric table. Defaults to OUTPUT with a .csv suffix.",
    )
    parser.add_argument(
        "--patch-samples",
        type=int,
        default=40,
        help="Barycentric subdivisions per edge for patch-distance estimates.",
    )
    parser.add_argument(
        "--repair-set",
        choices=tuple(REPAIR_SETS),
        default="anterior",
        help="Face pairs to include in the local patch comparison.",
    )
    return parser.parse_args()


def mass_properties(mesh: SurfaceMesh) -> dict[str, Any]:
    """Return exact polyhedral mass properties for uniform unit density."""

    triangles = mesh.vertices[mesh.faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    face_area = 0.5 * np.linalg.norm(cross, axis=1)
    signed_tetra_volume = np.einsum(
        "ij,ij->i",
        triangles[:, 0],
        np.cross(triangles[:, 1], triangles[:, 2]),
    ) / 6.0
    signed_volume = float(np.sum(signed_tetra_volume))
    if abs(signed_volume) <= 1.0e-14:
        raise ValueError("The mesh has zero enclosed signed volume.")

    orientation = np.sign(signed_volume)
    tetra_volume = orientation * signed_tetra_volume
    volume = float(np.sum(tetra_volume))
    vertex_sum = np.sum(triangles, axis=1)
    first_moment = np.sum(tetra_volume[:, None] * vertex_sum / 4.0, axis=0)
    centroid = first_moment / volume

    second_moment = np.zeros((3, 3), dtype=float)
    for weight, triangle, summed in zip(tetra_volume, triangles, vertex_sum):
        diagonal_outer_sum = sum(np.outer(vertex, vertex) for vertex in triangle)
        second_moment += weight * (
            np.outer(summed, summed) + diagonal_outer_sum
        ) / 20.0

    inertia_origin = np.trace(second_moment) * np.eye(3) - second_moment
    centroid_shift = volume * (
        np.dot(centroid, centroid) * np.eye(3) - np.outer(centroid, centroid)
    )
    inertia_centroid = inertia_origin - centroid_shift
    principal_moments, principal_axes = np.linalg.eigh(inertia_centroid)
    radii_of_gyration = np.sqrt(np.maximum(principal_moments / volume, 0.0))

    return {
        "surface_area": float(np.sum(face_area)),
        "signed_volume": signed_volume,
        "volume": volume,
        "unit_density_mass": volume,
        "centroid": centroid.tolist(),
        "inertia_tensor_centroid": inertia_centroid.tolist(),
        "principal_moments": principal_moments.tolist(),
        "principal_axes_columns": principal_axes.tolist(),
        "radii_of_gyration": radii_of_gyration.tolist(),
        "bounds_min": mesh.vertices.min(axis=0).tolist(),
        "bounds_max": mesh.vertices.max(axis=0).tolist(),
    }


def _triangle_quality(triangles: np.ndarray) -> np.ndarray:
    edge_01 = triangles[:, 1] - triangles[:, 0]
    edge_12 = triangles[:, 2] - triangles[:, 1]
    edge_20 = triangles[:, 0] - triangles[:, 2]
    twice_area = np.linalg.norm(np.cross(edge_01, -edge_20), axis=1)
    denominator = (
        np.einsum("ij,ij->i", edge_01, edge_01)
        + np.einsum("ij,ij->i", edge_12, edge_12)
        + np.einsum("ij,ij->i", edge_20, edge_20)
    )
    return 2.0 * np.sqrt(3.0) * twice_area / denominator


def _unit_normals(triangles: np.ndarray) -> np.ndarray:
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    return normals / np.linalg.norm(normals, axis=1)[:, None]


def _dihedral_angle(triangles: np.ndarray) -> float:
    normals = _unit_normals(triangles)
    cosine = float(np.clip(np.dot(normals[0], normals[1]), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _sample_triangles(triangles: np.ndarray, subdivisions: int) -> np.ndarray:
    if subdivisions < 2:
        raise ValueError("--patch-samples must be at least 2.")
    points: list[np.ndarray] = []
    for triangle in triangles:
        for i in range(subdivisions + 1):
            for j in range(subdivisions + 1 - i):
                first = i / subdivisions
                second = j / subdivisions
                points.append(
                    (1.0 - first - second) * triangle[0]
                    + first * triangle[1]
                    + second * triangle[2]
                )
    return np.asarray(points)


def _point_triangle_distance(point: np.ndarray, triangle: np.ndarray) -> float:
    """Distance from one point to a triangle using Voronoi-region tests."""

    a, b, c = triangle
    ab = b - a
    ac = c - a
    ap = point - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return float(np.linalg.norm(ap))

    bp = point - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return float(np.linalg.norm(bp))

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        weight = d1 / (d1 - d3)
        return float(np.linalg.norm(point - (a + weight * ab)))

    cp = point - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return float(np.linalg.norm(cp))

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        weight = d2 / (d2 - d6)
        return float(np.linalg.norm(point - (a + weight * ac)))

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        weight = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return float(np.linalg.norm(point - (b + weight * (c - b))))

    denominator = 1.0 / (va + vb + vc)
    ab_weight = vb * denominator
    ac_weight = vc * denominator
    projection = a + ab_weight * ab + ac_weight * ac
    return float(np.linalg.norm(point - projection))


def _directed_patch_distances(
    source: np.ndarray,
    target: np.ndarray,
    subdivisions: int,
) -> np.ndarray:
    points = _sample_triangles(source, subdivisions)
    return np.asarray(
        [
            min(_point_triangle_distance(point, triangle) for triangle in target)
            for point in points
        ]
    )


def patch_comparison(
    original: SurfaceMesh,
    candidate: SurfaceMesh,
    face_pair: tuple[int, int],
    subdivisions: int,
) -> dict[str, Any]:
    indices = np.asarray(face_pair, dtype=int) - 1
    old_triangles = original.vertices[original.faces[indices]]
    new_triangles = candidate.vertices[candidate.faces[indices]]
    old_to_new = _directed_patch_distances(old_triangles, new_triangles, subdivisions)
    new_to_old = _directed_patch_distances(new_triangles, old_triangles, subdivisions)
    symmetric = np.concatenate([old_to_new, new_to_old])

    old_area = 0.5 * np.linalg.norm(
        np.cross(
            old_triangles[:, 1] - old_triangles[:, 0],
            old_triangles[:, 2] - old_triangles[:, 0],
        ),
        axis=1,
    )
    new_area = 0.5 * np.linalg.norm(
        np.cross(
            new_triangles[:, 1] - new_triangles[:, 0],
            new_triangles[:, 2] - new_triangles[:, 0],
        ),
        axis=1,
    )
    length = original.length
    return {
        "face_pair": list(face_pair),
        "old_minimum_quality": float(np.min(_triangle_quality(old_triangles))),
        "new_minimum_quality": float(np.min(_triangle_quality(new_triangles))),
        "old_patch_area": float(np.sum(old_area)),
        "new_patch_area": float(np.sum(new_area)),
        "relative_patch_area_change": float(np.sum(new_area) / np.sum(old_area) - 1.0),
        "old_dihedral_angle_degrees": _dihedral_angle(old_triangles),
        "new_dihedral_angle_degrees": _dihedral_angle(new_triangles),
        "sampled_symmetric_max_distance": float(np.max(symmetric)),
        "sampled_symmetric_rms_distance": float(np.sqrt(np.mean(symmetric**2))),
        "sampled_symmetric_max_distance_over_L": float(np.max(symmetric) / length),
        "sampled_symmetric_rms_distance_over_L": float(
            np.sqrt(np.mean(symmetric**2)) / length
        ),
    }


def relative_change(new: float, old: float) -> float:
    return float(new / old - 1.0)


def global_comparison(
    original: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    old_centroid = np.asarray(original["centroid"])
    new_centroid = np.asarray(candidate["centroid"])
    old_inertia = np.asarray(original["inertia_tensor_centroid"])
    new_inertia = np.asarray(candidate["inertia_tensor_centroid"])
    old_principal = np.asarray(original["principal_moments"])
    new_principal = np.asarray(candidate["principal_moments"])
    return {
        "relative_surface_area_change": relative_change(
            candidate["surface_area"], original["surface_area"]
        ),
        "relative_volume_change": relative_change(
            candidate["volume"], original["volume"]
        ),
        "relative_unit_density_mass_change": relative_change(
            candidate["unit_density_mass"], original["unit_density_mass"]
        ),
        "centroid_delta": (new_centroid - old_centroid).tolist(),
        "centroid_delta_norm": float(np.linalg.norm(new_centroid - old_centroid)),
        "centroid_delta_norm_over_L": float(
            np.linalg.norm(new_centroid - old_centroid)
            / (original["bounds_max"][0] - original["bounds_min"][0])
        ),
        "relative_inertia_tensor_frobenius_change": float(
            np.linalg.norm(new_inertia - old_inertia) / np.linalg.norm(old_inertia)
        ),
        "relative_principal_moment_changes": (
            new_principal / old_principal - 1.0
        ).tolist(),
        "bounds_identical": bool(
            np.array_equal(original["bounds_min"], candidate["bounds_min"])
            and np.array_equal(original["bounds_max"], candidate["bounds_max"])
        ),
    }


def write_csv(
    path: Path,
    original: dict[str, Any],
    candidate: dict[str, Any],
) -> None:
    rows: list[tuple[str, float, float]] = [
        ("surface_area", original["surface_area"], candidate["surface_area"]),
        ("volume", original["volume"], candidate["volume"]),
        ("unit_density_mass", original["unit_density_mass"], candidate["unit_density_mass"]),
    ]
    for index, axis in enumerate("xyz"):
        rows.append(
            (
                f"centroid_{axis}",
                original["centroid"][index],
                candidate["centroid"][index],
            )
        )
    for index in range(3):
        rows.append(
            (
                f"principal_moment_{index + 1}",
                original["principal_moments"][index],
                candidate["principal_moments"][index],
            )
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "original", "candidate", "absolute_change", "relative_change"])
        for metric, old, new in rows:
            writer.writerow([metric, old, new, new - old, relative_change(new, old)])


def main() -> None:
    args = parse_args()
    original_path = args.original.expanduser().resolve()
    candidate_path = args.candidate.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv
        else output_path.with_suffix(".csv")
    )

    original_mesh = read_fortran_ucd(original_path)
    candidate_mesh = read_fortran_ucd(candidate_path)
    if not np.array_equal(original_mesh.vertices, candidate_mesh.vertices):
        raise ValueError("The candidate changes welded vertex coordinates.")
    changed_faces = (
        np.flatnonzero(np.any(original_mesh.faces != candidate_mesh.faces, axis=1)) + 1
    )

    original_properties = mass_properties(original_mesh)
    candidate_properties = mass_properties(candidate_mesh)
    report = {
        "original_path": str(original_path),
        "candidate_path": str(candidate_path),
        "mass_model": "closed polyhedron with uniform unit density",
        "repair_set": args.repair_set,
        "solver_note": (
            "FIND_COM_RIGID uses PSI<0 Eulerian cell occupancy; fluid-off solver "
            "tests are required to measure grid-discretized mass and COM."
        ),
        "coordinates_identical": True,
        "changed_face_ids": changed_faces.tolist(),
        "original_topology": mesh_topology_summary(original_mesh),
        "candidate_topology": mesh_topology_summary(candidate_mesh),
        "original_mass_properties": original_properties,
        "candidate_mass_properties": candidate_properties,
        "global_comparison": global_comparison(
            original_properties,
            candidate_properties,
        ),
        "local_patch_comparisons": [
            patch_comparison(
                original_mesh,
                candidate_mesh,
                pair,
                args.patch_samples,
            )
            for pair in REPAIR_SETS[args.repair_set]
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(csv_path, original_properties, candidate_properties)

    comparison = report["global_comparison"]
    print(f"Wrote JSON report: {output_path}")
    print(f"Wrote CSV table:   {csv_path}")
    print(
        "Relative area/volume/mass changes: "
        f"{comparison['relative_surface_area_change']:+.6e}, "
        f"{comparison['relative_volume_change']:+.6e}, "
        f"{comparison['relative_unit_density_mass_change']:+.6e}"
    )
    print(
        "Centroid shift / L: "
        f"{comparison['centroid_delta_norm_over_L']:.6e}"
    )
    print(
        "Relative inertia Frobenius change: "
        f"{comparison['relative_inertia_tensor_frobenius_change']:.6e}"
    )


if __name__ == "__main__":
    main()

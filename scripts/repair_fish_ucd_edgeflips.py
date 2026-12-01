#!/usr/bin/env python3
"""Create the minimal edge-flip repair candidate for ``fish.UCD``.

The repair preserves every node record and all non-connectivity data. Only the
two face records in each configured pair are retriangulated across their shared
geometric edge. Coordinates are matched geometrically because the source UCD
stores duplicate node tags at coincident surface vertices.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Face IDs are the one-based surface tags in the supplied fish.UCD. The chosen
# neighbors produce coherent local normals without moving any surface point.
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


@dataclass
class UCDData:
    lines: list[str]
    header_index: int
    node_count: int
    face_count: int
    node_tags: np.ndarray
    raw_vertices: np.ndarray
    face_tags: np.ndarray
    faces: np.ndarray
    face_line_indices: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original fish.UCD file.")
    parser.add_argument("output", type=Path, help="Repaired UCD output path.")
    parser.add_argument(
        "--repair-set",
        choices=tuple(REPAIR_SETS),
        default="anterior",
        help="Named set of local edge flips to apply.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="JSON audit path. Defaults to OUTPUT with a .report.json suffix.",
    )
    return parser.parse_args()


def _find_header(lines: list[str]) -> int:
    for index, line in enumerate(lines):
        fields = line.split()
        if len(fields) < 5:
            continue
        try:
            values = [int(value) for value in fields[:5]]
        except ValueError:
            continue
        if values[0] > 0 and values[1] > 0:
            return index
    raise ValueError("Could not locate the AVS UCD size header.")


def read_ucd(path: Path) -> UCDData:
    lines = path.expanduser().resolve().read_text(encoding="utf-8").splitlines()
    header_index = _find_header(lines)
    header = lines[header_index].split()
    node_count, face_count = int(header[0]), int(header[1])

    node_start = header_index + 1
    face_start = node_start + node_count
    if len(lines) < face_start + face_count:
        raise ValueError("The UCD file ends before the declared face block.")

    node_tags = np.empty(node_count, dtype=int)
    raw_vertices = np.empty((node_count, 3), dtype=float)
    for index, line in enumerate(lines[node_start:face_start]):
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"Malformed node record {index + 1}.")
        node_tags[index] = int(fields[0])
        raw_vertices[index] = [float(value) for value in fields[1:4]]

    expected_tags = np.arange(1, node_count + 1)
    if not np.array_equal(node_tags, expected_tags):
        raise ValueError(
            "Node tags must be contiguous and match file order for the Fortran reader."
        )

    face_tags = np.empty(face_count, dtype=int)
    faces = np.empty((face_count, 3), dtype=int)
    face_line_indices = np.arange(face_start, face_start + face_count)
    for index, line in enumerate(lines[face_start : face_start + face_count]):
        fields = line.split()
        if len(fields) < 6 or fields[2].lower() != "tri":
            raise ValueError(f"Malformed triangular face record {index + 1}.")
        face_tags[index] = int(fields[0])
        faces[index] = [int(value) for value in fields[3:6]]

    expected_faces = np.arange(1, face_count + 1)
    if not np.array_equal(face_tags, expected_faces):
        raise ValueError("Face tags must be contiguous and match file order.")
    if np.any(faces < 1) or np.any(faces > node_count):
        raise ValueError("At least one face references an invalid node tag.")

    return UCDData(
        lines=lines,
        header_index=header_index,
        node_count=node_count,
        face_count=face_count,
        node_tags=node_tags,
        raw_vertices=raw_vertices,
        face_tags=face_tags,
        faces=faces,
        face_line_indices=face_line_indices,
    )


def _normal(triangle: np.ndarray) -> np.ndarray:
    normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    magnitude = np.linalg.norm(normal)
    if magnitude <= 0.0:
        raise ValueError("Encountered a zero-area triangle during repair.")
    return normal / magnitude


def _tag_for_coordinate(
    coordinate: tuple[float, float, float],
    preferred_tags: np.ndarray,
    fallback_tags: np.ndarray,
    vertices_by_tag: dict[int, tuple[float, float, float]],
) -> int:
    for tags in (preferred_tags, fallback_tags):
        for tag in tags:
            if vertices_by_tag[int(tag)] == coordinate:
                return int(tag)
    raise ValueError(f"No raw node tag found for coordinate {coordinate}.")


def flip_face_pair(
    data: UCDData,
    first_face_id: int,
    second_face_id: int,
    vertices_by_tag: dict[int, tuple[float, float, float]],
) -> dict[str, object]:
    first_index = first_face_id - 1
    second_index = second_face_id - 1
    first_tags = data.faces[first_index].copy()
    second_tags = data.faces[second_index].copy()
    first_coordinates = [vertices_by_tag[int(tag)] for tag in first_tags]
    second_coordinates = [vertices_by_tag[int(tag)] for tag in second_tags]
    shared = set(first_coordinates).intersection(second_coordinates)
    if len(shared) != 2:
        raise ValueError(
            f"Faces {first_face_id} and {second_face_id} do not share exactly "
            "two geometric vertices."
        )

    # Rotate the first face conceptually so its shared directed edge is a -> b.
    directed_edge: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    for index in range(3):
        a = first_coordinates[index]
        b = first_coordinates[(index + 1) % 3]
        if a in shared and b in shared:
            directed_edge = (a, b)
            break
    if directed_edge is None:
        raise ValueError(f"Could not orient the shared edge for face {first_face_id}.")
    a, b = directed_edge

    second_has_reverse = any(
        second_coordinates[index] == b
        and second_coordinates[(index + 1) % 3] == a
        for index in range(3)
    )
    if not second_has_reverse:
        raise ValueError(
            f"Faces {first_face_id} and {second_face_id} are not coherently oriented."
        )

    c = next(coordinate for coordinate in first_coordinates if coordinate not in shared)
    d = next(coordinate for coordinate in second_coordinates if coordinate not in shared)
    first_new_coordinates = (c, a, d)
    second_new_coordinates = (d, b, c)

    first_new_tags = np.array(
        [
            _tag_for_coordinate(
                coordinate,
                first_tags,
                second_tags,
                vertices_by_tag,
            )
            for coordinate in first_new_coordinates
        ],
        dtype=int,
    )
    second_new_tags = np.array(
        [
            _tag_for_coordinate(
                coordinate,
                second_tags,
                first_tags,
                vertices_by_tag,
            )
            for coordinate in second_new_coordinates
        ],
        dtype=int,
    )

    old_triangles = data.raw_vertices[data.faces[[first_index, second_index]] - 1]
    new_triangles = data.raw_vertices[
        np.vstack([first_new_tags, second_new_tags]) - 1
    ]
    old_reference = _normal(old_triangles[0]) + _normal(old_triangles[1])
    old_reference /= np.linalg.norm(old_reference)
    new_alignment = [float(np.dot(_normal(triangle), old_reference)) for triangle in new_triangles]
    if min(new_alignment) <= 0.0:
        raise ValueError(
            f"Edge flip for faces {first_face_id}/{second_face_id} folds or reverses "
            "the local surface."
        )

    data.faces[first_index] = first_new_tags
    data.faces[second_index] = second_new_tags
    return {
        "face_pair": [first_face_id, second_face_id],
        "old_connectivity": {
            str(first_face_id): first_tags.tolist(),
            str(second_face_id): second_tags.tolist(),
        },
        "new_connectivity": {
            str(first_face_id): first_new_tags.tolist(),
            str(second_face_id): second_new_tags.tolist(),
        },
        "minimum_new_normal_alignment": min(new_alignment),
    }


def transformed_vertices(raw_vertices: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            0.4433 - raw_vertices[:, 0] / 1100.0,
            0.022727 + raw_vertices[:, 1] / 1100.0,
            -raw_vertices[:, 2] / 1100.0,
        ]
    )


def welded_surface(data: UCDData) -> tuple[np.ndarray, np.ndarray]:
    vertices = transformed_vertices(data.raw_vertices)
    rounded = np.round(vertices, 10)
    _, first_indices, inverse = np.unique(
        rounded,
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    order = np.argsort(first_indices)
    old_to_new = np.empty(len(order), dtype=int)
    old_to_new[order] = np.arange(len(order))
    welded_vertices = vertices[first_indices[order]]
    welded_faces = old_to_new[inverse[data.faces - 1]]
    return welded_vertices, welded_faces


def triangle_quality(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = vertices[faces]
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


def surface_summary(data: UCDData) -> dict[str, object]:
    vertices, faces = welded_surface(data)
    if np.any(
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 2] == faces[:, 0])
    ):
        raise ValueError("Welding produced a degenerate face.")

    triangles = vertices[faces]
    cross = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    area = 0.5 * np.linalg.norm(cross, axis=1)
    signed_volume = float(
        np.sum(
            np.einsum(
                "ij,ij->i",
                triangles[:, 0],
                np.cross(triangles[:, 1], triangles[:, 2]),
            )
        )
        / 6.0
    )
    edges = np.sort(
        np.vstack(
            [
                faces[:, [0, 1]],
                faces[:, [1, 2]],
                faces[:, [2, 0]],
            ]
        ),
        axis=1,
    )
    counts = Counter(map(tuple, edges.tolist()))
    edge_counts = np.fromiter(counts.values(), dtype=int)
    quality = triangle_quality(vertices, faces)
    return {
        "raw_nodes": data.node_count,
        "welded_nodes": len(vertices),
        "faces": data.face_count,
        "boundary_edges": int(np.count_nonzero(edge_counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(edge_counts != 2)),
        "euler_characteristic": int(len(vertices) - len(counts) + len(faces)),
        "surface_area": float(np.sum(area)),
        "signed_volume": signed_volume,
        "minimum_quality": float(np.min(quality)),
        "minimum_quality_face": int(np.argmin(quality) + 1),
    }


def write_ucd(data: UCDData, output: Path) -> None:
    lines = data.lines.copy()
    for face_index, line_index in enumerate(data.face_line_indices):
        fields = lines[int(line_index)].split()
        fields[3:6] = [str(value) for value in data.faces[face_index]]
        lines[int(line_index)] = " ".join(fields)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    report_path = (
        args.report.expanduser().resolve()
        if args.report
        else output.with_suffix(".report.json")
    )
    if source == output:
        raise ValueError("Refusing to overwrite the source UCD file.")

    original = read_ucd(source)
    original_faces = original.faces.copy()
    before = surface_summary(original)
    repair_pairs = REPAIR_SETS[args.repair_set]
    vertices_by_tag = {
        int(tag): tuple(float(value) for value in vertex)
        for tag, vertex in zip(original.node_tags, original.raw_vertices)
    }
    repairs = [
        flip_face_pair(original, first, second, vertices_by_tag)
        for first, second in repair_pairs
    ]
    after = surface_summary(original)

    changed_faces = np.flatnonzero(np.any(original.faces != original_faces, axis=1)) + 1
    expected_changed = sorted(face for pair in repair_pairs for face in pair)
    if changed_faces.tolist() != expected_changed:
        raise AssertionError(
            f"Unexpected changed face set: {changed_faces.tolist()} != {expected_changed}"
        )
    if after["boundary_edges"] or after["nonmanifold_edges"]:
        raise AssertionError("The repaired welded surface is not closed and manifold.")
    if after["euler_characteristic"] != before["euler_characteristic"]:
        raise AssertionError("The repair changed the Euler characteristic.")

    write_ucd(original, output)
    reread = read_ucd(output)
    if not np.array_equal(reread.raw_vertices, original.raw_vertices):
        raise AssertionError("Node coordinates changed while writing the candidate.")
    if not np.array_equal(reread.faces, original.faces):
        raise AssertionError("Written face connectivity does not match the repair.")

    report = {
        "source": str(source),
        "output": str(output),
        "repair_method": "local connectivity-only edge flips",
        "repair_set": args.repair_set,
        "changed_face_ids": changed_faces.tolist(),
        "repairs": repairs,
        "before": before,
        "after": after,
        "relative_surface_area_change": (
            float(after["surface_area"]) / float(before["surface_area"]) - 1.0
        ),
        "relative_signed_volume_change": (
            float(after["signed_volume"]) / float(before["signed_volume"]) - 1.0
        ),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote repaired candidate: {output}")
    print(f"Wrote audit report:      {report_path}")
    print(f"Changed faces:           {changed_faces.tolist()}")
    print(
        "Relative area/volume:   "
        f"{report['relative_surface_area_change']:+.6e} / "
        f"{report['relative_signed_volume_change']:+.6e}"
    )


if __name__ == "__main__":
    main()

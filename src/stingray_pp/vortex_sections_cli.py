"""CLI for component-normal vortex sections and circulation."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from stingray_pp.h5_diagnostics.grid import read_grid_in
from stingray_pp.h5_diagnostics.io import discover_frames
from stingray_pp.h5_diagnostics.pipeline import KINEMATICS_COLUMNS, PoseSeries
from stingray_pp.h5_diagnostics.rigid import RigidRestartCatalog
from stingray_pp.vortex_sections import (
    VortexSectionConfig,
    bilateral_section_metrics,
    canonical_plane_geometry,
    extract_q_isosurface,
    read_frame_fields,
    sample_component_section,
    section_metrics,
    write_section_npz,
    write_section_outputs,
    write_section_vtk,
    write_q_isosurface_vtk,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stingray-vortex-sections")
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--kinematics", type=Path)
    parser.add_argument("--rigid-root", type=Path)
    parser.add_argument("--rigid-body-index", type=int, default=0)
    parser.add_argument(
        "--allow-yaw-only-pose",
        action="store_true",
        help="Allow the legacy KINEMATICS yaw integration if rigid restarts are unavailable.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+")
    parser.add_argument("--max-side-rank", type=int, default=3)
    parser.add_argument("--only-labeled", action="store_true")
    parser.add_argument("--period", type=float, default=1.0 / 2.385)
    parser.add_argument(
        "--body-bounds",
        type=float,
        nargs=6,
        default=(-0.65, 0.85, -0.45, 0.45, -0.70, 0.70),
        metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
    )
    parser.add_argument("--body-exclusion-cells", type=float, default=4.0)
    parser.add_argument("--q-threshold", type=float, default=900.0)
    parser.add_argument("--min-component-voxels", type=int, default=128)
    parser.add_argument("--allow-positive-lambda2", action="store_true")
    parser.add_argument("--halo-cells", type=int, default=2)
    parser.add_argument("--resolution", type=int, default=181)
    parser.add_argument("--plane-scale", type=float, default=1.25)
    parser.add_argument("--minimum-half-width", type=float, default=0.06)
    parser.add_argument("--maximum-half-width", type=float, default=0.35)
    parser.add_argument("--vtk-format", choices=("binary", "ascii"), default="binary")
    parser.add_argument("--allow-failures", action="store_true")
    return parser


def _infer_grid_size(h5_path: Path) -> tuple[int, int, int]:
    with h5py.File(h5_path, "r") as handle:
        nz, ny, nx_plus_one = handle["U"].shape
    return int(nx_plus_one - 1), int(ny), int(nz)


def _center_velocity(poses: PoseSeries, time: float) -> np.ndarray:
    source_time = poses.values[:, 0]
    values = []
    for name in ("Ux", "Uy", "Uz"):
        column = KINEMATICS_COLUMNS.index(name)
        values.append(np.interp(time, source_time, poses.values[:, column]))
    return np.asarray(values, dtype=float)


def _finite_row_value(row: pd.Series, name: str, default: float = 0.0) -> float:
    value = pd.to_numeric(pd.Series([row.get(name)]), errors="coerce").iloc[0]
    return float(value) if np.isfinite(value) else default


def _selection(review: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    required = {
        "case_id",
        "frame_id",
        "side_label",
        "side_q_rank",
        "centroid_x_body",
        "centroid_y_body",
        "centroid_z_body",
        "principal_x_body",
        "principal_y_body",
        "principal_z_body",
        "extent_x_body",
        "extent_y_body",
        "extent_z_body",
    }
    missing = required.difference(review.columns)
    if missing:
        raise ValueError(f"Review table is missing columns: {sorted(missing)}")
    selected = review.loc[
        (review["case_id"] == args.case_id)
        & (pd.to_numeric(review["side_q_rank"]) <= args.max_side_rank)
    ].copy()
    if args.frames:
        selected = selected.loc[selected["frame_id"].isin(args.frames)]
    if args.only_labeled:
        if "structure_label" not in selected:
            raise ValueError("--only-labeled requires a structure_label column.")
        labels = selected["structure_label"].astype("string").str.strip()
        selected = selected.loc[labels.notna() & (labels != "")]
    if selected.empty:
        raise ValueError(f"No section rows selected for {args.case_id}.")
    return selected.sort_values(["frame_id", "side_label", "side_q_rank"])


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    review = pd.read_csv(args.review)
    selected = _selection(review, args)
    frames = discover_frames(args.data, frame_time_scale=0.01)
    frame_map = {frame.frame_id: frame for frame in frames}
    missing_frames = sorted(set(selected["frame_id"].astype(int)).difference(frame_map))
    if missing_frames:
        raise FileNotFoundError(f"H5 frames were not found: {missing_frames}")

    first_frame = frame_map[int(selected.iloc[0]["frame_id"])]
    grid = read_grid_in(args.grid, _infer_grid_size(first_frame.path))
    rigid_root = args.rigid_root
    automatic_rigid_root = args.data.parent / "RESTART_RIGID"
    if rigid_root is None and automatic_rigid_root.is_dir():
        rigid_root = automatic_rigid_root
    rigid_catalog = (
        RigidRestartCatalog(rigid_root, body_index=args.rigid_body_index)
        if rigid_root is not None
        else None
    )
    if rigid_catalog is None:
        if args.kinematics is None or not args.allow_yaw_only_pose:
            raise ValueError(
                "Component sections require --rigid-root (or an adjacent "
                "RESTART_RIGID directory). Use --allow-yaw-only-pose only for "
                "an explicitly legacy calculation."
            )
        poses = PoseSeries.from_file(args.kinematics)
    else:
        poses = None
    config = VortexSectionConfig(
        body_bounds=tuple(args.body_bounds),
        body_exclusion_cells=args.body_exclusion_cells,
        q_threshold=args.q_threshold,
        minimum_component_voxels=args.min_component_voxels,
        require_negative_lambda2=not args.allow_positive_lambda2,
        halo_cells=args.halo_cells,
        resolution=args.resolution,
        plane_scale=args.plane_scale,
        minimum_half_width=args.minimum_half_width,
        maximum_half_width=args.maximum_half_width,
        binary_vtk=args.vtk_format == "binary",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    q_surface_rows: list[dict[str, object]] = []
    failures: list[str] = []
    for frame_id, frame_rows in selected.groupby("frame_id", sort=True):
        frame = frame_map[int(frame_id)]
        if frame.time is None:
            raise ValueError(f"Frame {frame_id} has no physical time.")
        rigid_state = (
            rigid_catalog.state_for_frame(int(frame_id), h5_path=frame.path)
            if rigid_catalog is not None
            else None
        )
        pose = rigid_state.to_pose() if rigid_state is not None else poses.at(frame.time)
        print(
            f"[{args.case_id}] frame {frame_id} at t={frame.time:.8g}; "
            f"sections={len(frame_rows)}",
            flush=True,
        )
        fields = read_frame_fields(frame.path, grid, pose, config)
        center_velocity = (
            rigid_state.velocity_world
            if rigid_state is not None
            else _center_velocity(poses, frame.time)
        )
        q_surface_path = args.output_dir / "q_surfaces" / (
            f"{args.case_id}_frame_{int(frame_id):05d}_q{args.q_threshold:g}.vtk"
        )
        try:
            q_surface = extract_q_isosurface(
                fields,
                pose,
                config,
                reference_pressure=_finite_row_value(
                    frame_rows.iloc[0], "reference_pressure"
                ),
            )
            write_q_isosurface_vtk(
                q_surface_path,
                q_surface,
                binary=config.binary_vtk,
            )
            q_surface_rows.append(
                {
                    "case_id": args.case_id,
                    "frame_id": int(frame_id),
                    "time": float(frame.time),
                    "q_threshold": config.q_threshold,
                    "vertex_count": len(q_surface["vertices"]),
                    "face_count": len(q_surface["faces"]),
                    "q_surface_vtk": str(q_surface_path),
                    "analysis_status": "ok",
                    "analysis_error": "",
                }
            )
        except Exception as error:
            message = (
                f"{args.case_id}_frame_{int(frame_id):05d}_q_surface: "
                f"{type(error).__name__}: {error}"
            )
            failures.append(message)
            q_surface_rows.append(
                {
                    "case_id": args.case_id,
                    "frame_id": int(frame_id),
                    "time": float(frame.time),
                    "q_threshold": config.q_threshold,
                    "vertex_count": 0,
                    "face_count": 0,
                    "q_surface_vtk": "",
                    "analysis_status": "failed",
                    "analysis_error": message,
                }
            )
            print(message, flush=True)

        for _, row in frame_rows.iterrows():
            side = str(row["side_label"])
            rank = int(row["side_q_rank"])
            component_id = int(row["component_local_id"])
            key = (
                f"{args.case_id}_frame_{int(frame_id):05d}_{side}_"
                f"r{rank:02d}_c{component_id:04d}"
            )
            base = {
                "section_key": key,
                "case_id": args.case_id,
                "frame_id": int(frame_id),
                "time": float(frame.time),
                "t_over_T": float(frame.time / args.period),
                "phase_target": _finite_row_value(row, "phase_target", np.nan),
                "base_phase": _finite_row_value(row, "base_phase_frame", np.nan),
                "side_label": side,
                "side_q_rank": rank,
                "component_local_id": component_id,
                "structure_label": str(row.get("structure_label", "")),
                "source_h5": str(frame.path),
                "q_surface_vtk": str(q_surface_path) if q_surface_path.is_file() else "",
            }
            try:
                geometry = canonical_plane_geometry(row, pose, config)
                sampled = sample_component_section(
                    fields,
                    geometry,
                    pose,
                    config,
                    center_velocity_world=center_velocity,
                    reference_pressure=_finite_row_value(row, "reference_pressure"),
                )
                metric = {**base, **section_metrics(sampled, geometry)}
                vtk_path = write_section_vtk(
                    args.output_dir / "sections" / f"{key}.vtk",
                    sampled,
                    binary=config.binary_vtk,
                )
                npz_path = write_section_npz(
                    args.output_dir / "sections_npz" / f"{key}.npz", sampled
                )
                metric.update(
                    {
                        "section_vtk": str(vtk_path),
                        "section_npz": str(npz_path),
                        "analysis_error": "",
                    }
                )
                metric_rows.append(metric)
            except Exception as error:
                message = f"{key}: {type(error).__name__}: {error}"
                failures.append(message)
                metric_rows.append(
                    {
                        **base,
                        "section_status": "failed",
                        "analysis_error": message,
                        "section_vtk": "",
                        "section_npz": "",
                    }
                )
                print(message, flush=True)

    outputs = write_section_outputs(
        args.output_dir,
        metric_rows,
        config=config,
        metadata={
            "case_id": args.case_id,
            "review": str(args.review),
            "data": str(args.data),
            "grid": str(args.grid),
            "kinematics": str(args.kinematics),
            "rigid_root": str(rigid_root) if rigid_root is not None else "",
            "pose_source": (
                "rigid_restart" if rigid_catalog is not None else "kinematics_yaw_integration"
            ),
            "selected_section_count": len(selected),
            "failed_section_count": len(failures),
            "vtk_format": args.vtk_format,
            "method": {
                "plane": "through component centroid, normal to canonical principal axis",
                "core": "nearest connected Q/lambda2 region on the sampled plane",
                "circulation": "area integral of plane-normal vorticity over core",
                "velocity": "relative to center translation and local yaw velocity",
            },
        },
    )
    metrics = pd.DataFrame(metric_rows)
    bilateral_path = args.output_dir / "vortex_section_bilateral_metrics.csv"
    bilateral_section_metrics(metrics).to_csv(bilateral_path, index=False)
    q_surface_path_csv = args.output_dir / "q_surface_frames.csv"
    pd.DataFrame(q_surface_rows).to_csv(q_surface_path_csv, index=False)
    for label, path in outputs.items():
        print(f"{label}: {path}", flush=True)
    print(f"bilateral: {bilateral_path}", flush=True)
    print(f"q surfaces: {q_surface_path_csv}", flush=True)
    if failures and not args.allow_failures:
        raise SystemExit(f"Vortex sections failed for {len(failures)} selection(s).")


if __name__ == "__main__":
    main()

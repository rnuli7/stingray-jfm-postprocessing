"""CLI for manifest-driven immersed-surface pressure loading."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd

from stingray_pp.h5_diagnostics.grid import read_grid_in
from stingray_pp.h5_diagnostics.pipeline import PoseSeries
from stingray_pp.h5_diagnostics.rigid import RigidRestartCatalog
from stingray_pp.surface_loading import (
    SurfaceLoadingConfig,
    analyze_surface_frame,
    build_offset_calibration,
    load_validation_histories,
    select_surface_loading_events,
    write_surface_loading_outputs,
    write_surface_vtk,
)


def _mapping(values: list[str], option: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option} values must use CASE_ID=PATH: {value!r}")
        case_id, path = value.split("=", 1)
        if not case_id or not path:
            raise ValueError(f"{option} values must use CASE_ID=PATH: {value!r}")
        result[case_id] = Path(path).expanduser()
    return result


def _infer_grid_size(h5_path: Path) -> tuple[int, int, int]:
    with h5py.File(h5_path, "r") as handle:
        if "U" not in handle or handle["U"].ndim != 3:
            raise ValueError(f"Cannot infer grid size from U in {h5_path}.")
        nz, ny, nx_plus_one = handle["U"].shape
    return int(nx_plus_one - 1), int(ny), int(nz)


def _frame_id(row: pd.Series, h5_path: Path) -> int:
    value = pd.to_numeric(pd.Series([row.get("h5_frame_id")]), errors="coerce").iloc[0]
    if np.isfinite(value):
        return int(value)
    matches = re.findall(r"(\d+)", h5_path.stem)
    return int(matches[-1]) if matches else -1


def _actual_h5_path(row: pd.Series, case_root: Path) -> Path:
    manifest_path = Path(str(row["h5_file"]))
    candidate = case_root / "DATA" / manifest_path.name
    return candidate if candidate.is_file() else manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stingray-surface-loading")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--case-root",
        action="append",
        default=[],
        metavar="CASE_ID=PATH",
        help="Case directory containing DATA, GRID.IN, and KINEMATICS.TXT.",
    )
    parser.add_argument(
        "--selection-set",
        choices=("calibration", "pilot", "events", "phase", "all"),
        default="pilot",
    )
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--event", action="append", default=[])
    parser.add_argument(
        "--body-bounds",
        type=float,
        nargs=6,
        default=(-0.56, 0.58, -0.32, 0.34, -0.57, 0.57),
        metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
    )
    parser.add_argument("--psi-level", type=float, default=0.0)
    parser.add_argument("--fluid-psi-sign", type=int, choices=(-1, 1), default=1)
    parser.add_argument("--halo-cells", type=int, default=4)
    parser.add_argument("--roi-expansion-cells", type=int, default=8)
    parser.add_argument("--max-roi-expansions", type=int, default=3)
    parser.add_argument(
        "--pressure-offset-cells",
        type=float,
        nargs="+",
        default=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
    )
    parser.add_argument("--primary-offset-cells", type=float, default=0.75)
    parser.add_argument("--vtk-format", choices=("binary", "ascii"), default="binary")
    parser.add_argument(
        "--fore-aft-split",
        type=float,
        default=0.0,
        help="Swimmer-frame x_b boundary; anterior satisfies x_b <= this value.",
    )
    parser.add_argument("--yaw-direction-sign", type=int, choices=(-1, 1), default=-1)
    parser.add_argument("--minimum-valid-pressure-fraction", type=float, default=0.98)
    parser.add_argument("--allow-open-surface", action="store_true")
    parser.add_argument("--allow-failures", action="store_true")
    parser.add_argument(
        "--pose-source",
        choices=("rigid", "kinematics"),
        default="rigid",
        help="Use exact rigid restarts by default; kinematics is a legacy yaw-only fallback.",
    )
    parser.add_argument("--rigid-body-index", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    manifest = pd.read_csv(args.manifest, dtype={"h5_file": "string"})
    selected = select_surface_loading_events(
        manifest,
        selection_set=args.selection_set,
        cases=args.case or None,
        event_ids=args.event or None,
    )
    case_roots = _mapping(args.case_root, "--case-root")
    missing_roots = sorted(set(selected["case_id"]).difference(case_roots))
    if missing_roots:
        raise ValueError(f"Missing --case-root mappings for: {missing_roots}")

    config = SurfaceLoadingConfig(
        body_bounds=tuple(args.body_bounds),
        psi_level=args.psi_level,
        fluid_psi_sign=args.fluid_psi_sign,
        halo_cells=args.halo_cells,
        roi_expansion_cells=args.roi_expansion_cells,
        max_roi_expansions=args.max_roi_expansions,
        pressure_offset_cells=tuple(args.pressure_offset_cells),
        primary_offset_cells=args.primary_offset_cells,
        fore_aft_split=args.fore_aft_split,
        yaw_direction_sign=args.yaw_direction_sign,
        minimum_valid_pressure_fraction=args.minimum_valid_pressure_fraction,
        require_closed_surface=not args.allow_open_surface,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection_rows: list[dict[str, object]] = []
    frame_rows: list[dict[str, object]] = []
    region_rows: list[dict[str, object]] = []
    failures: list[str] = []
    frame_results: dict[tuple[str, str], dict[str, object]] = {}

    for case_id, case_events in selected.groupby("case_id", sort=False):
        case_root = case_roots[case_id]
        grid_path = case_root / "GRID.IN"
        kinematics_path = case_root / "KINEMATICS.TXT"
        if not grid_path.is_file() or not kinematics_path.is_file():
            raise FileNotFoundError(
                f"{case_id} requires {grid_path} and {kinematics_path}."
            )
        rigid_root = case_root / "RESTART_RIGID"
        rigid_catalog = None
        if args.pose_source == "rigid":
            rigid_catalog = RigidRestartCatalog(
                rigid_root, body_index=args.rigid_body_index
            )
        first_h5 = _actual_h5_path(case_events.iloc[0], case_root)
        if not first_h5.is_file():
            raise FileNotFoundError(f"H5 frame does not exist: {first_h5}")
        grid = read_grid_in(grid_path, _infer_grid_size(first_h5))
        poses = PoseSeries.from_file(kinematics_path)
        force_history, moment_history = load_validation_histories(
            case_root / "FORCE1.TXT", case_root / "MOMENT1.TXT"
        )

        unique_rows = case_events.drop_duplicates("h5_file", keep="first")
        for _, row in unique_rows.iterrows():
            h5_path = _actual_h5_path(row, case_root)
            frame_id = _frame_id(row, h5_path)
            frame_time = float(row["h5_frame_time"])
            frame_key = f"{case_id}_frame_{frame_id:05d}"
            cache_key = (case_id, str(h5_path))
            print(
                f"[{len(frame_results) + 1}] {case_id}: frame {frame_id} "
                f"at t={frame_time:.8g}",
                flush=True,
            )
            base: dict[str, object] = {
                "surface_frame_key": frame_key,
                "case_id": case_id,
                "h5_frame_id": frame_id,
                "h5_frame_time": frame_time,
                "h5_file": str(h5_path),
            }
            try:
                pose = (
                    rigid_catalog.pose_for_frame(frame_id, h5_path=h5_path)
                    if rigid_catalog is not None
                    else poses.at(frame_time)
                )
                result = analyze_surface_frame(
                    h5_path,
                    grid,
                    pose,
                    config,
                    frame_time=frame_time,
                    force_history=force_history,
                    moment_history=moment_history,
                )
                vtk_path = write_surface_vtk(
                    args.output_dir / "surfaces" / f"{frame_key}.vtk",
                    result.mesh,
                    result.surface_fields,
                    binary=args.vtk_format == "binary",
                )
                frame_summary = {
                    **base,
                    **result.summary,
                    "analysis_status": "ok",
                    "analysis_error": "",
                    "surface_vtk": str(vtk_path),
                    "surface_vtk_format": args.vtk_format,
                    "surface_vtk_bytes": vtk_path.stat().st_size,
                }
                frame_rows.append(frame_summary)
                for region in result.regions:
                    region_rows.append({**base, **region})
                frame_results[cache_key] = frame_summary
            except Exception as error:  # retain an audit row before failing the batch job
                message = f"{frame_key}: {type(error).__name__}: {error}"
                failures.append(message)
                frame_summary = {
                    **base,
                    "analysis_status": "failed",
                    "analysis_error": message,
                    "surface_vtk": "",
                    "surface_vtk_format": args.vtk_format,
                    "surface_vtk_bytes": np.nan,
                }
                frame_rows.append(frame_summary)
                frame_results[cache_key] = frame_summary
                print(message, flush=True)

        for _, row in case_events.iterrows():
            h5_path = _actual_h5_path(row, case_root)
            frame_summary = frame_results[(case_id, str(h5_path))]
            selection_rows.append({**row.to_dict(), **frame_summary})

    offset_validation_rows, offset_calibration_rows, recommended_offset = (
        build_offset_calibration(frame_rows, region_rows)
    )
    metadata = {
        "manifest": str(args.manifest),
        "selection_set": args.selection_set,
        "selection_count": len(selected),
        "unique_frame_count": len(frame_rows),
        "successful_frame_count": sum(row["analysis_status"] == "ok" for row in frame_rows),
        "failed_frame_count": len(failures),
        "vtk_format": args.vtk_format,
        "recommended_pressure_offset_cells": recommended_offset,
        "offset_recommendation_basis": (
            "minimum median relative error of the reconstructed pressure-force "
            "vector against solver (Fpx,Fpz); total My is diagnostic only"
        ),
        "case_roots": {key: str(value) for key, value in case_roots.items()},
        "config": asdict(config),
        "force_formula": "dF_p = -(p-p_ref) n dA",
        "yaw_formula": "dMy = r_z dF_x - r_x dF_z",
        "coordinate_system": "paper: x=-x_sim, y=y_sim, z=-z_sim",
        "pose_source": args.pose_source,
        "body_coordinate_transform": "x_body = ROT_MATX_S @ (x_lab - COM)",
        "rigid_body_index": args.rigid_body_index,
        "region_convention": {
            "left_fin": "z_body_sim >= 0 (gait.F90 convention)",
            "right_fin": "z_body_sim < 0",
            "anterior": "x_body_sim <= fore_aft_split",
            "posterior": "x_body_sim > fore_aft_split",
        },
    }
    paths = write_surface_loading_outputs(
        args.output_dir,
        selection_rows,
        frame_rows,
        region_rows,
        metadata=metadata,
        offset_validation_rows=offset_validation_rows,
        offset_calibration_rows=offset_calibration_rows,
    )
    for label, path in paths.items():
        print(f"{label}: {path}", flush=True)
    if recommended_offset is not None:
        print(
            f"Recommended common pressure offset: {recommended_offset:g} cells",
            flush=True,
        )
    if args.selection_set == "calibration" and recommended_offset is None:
        raise SystemExit("Calibration produced no finite pressure-force comparison.")
    if failures and not args.allow_failures:
        raise SystemExit(
            f"Surface loading failed for {len(failures)} frame(s); audit tables were retained."
        )


if __name__ == "__main__":
    main()

"""Command-line interface for solver HDF5 instability diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py

from .features import BodyPose
from .grid import Grid, read_grid_in
from .io import FrameInfo, discover_frames, preflight_report
from .pipeline import AnalysisConfig, PoseSeries, run_analysis
from .rigid import RigidRestartCatalog


def _common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, required=True, help="Directory containing V*.H5.")
    parser.add_argument("--grid", type=Path, required=True, help="Solver GRID.IN.")
    parser.add_argument("--grid-size", type=int, nargs=3, metavar=("NX", "NY", "NZ"))
    parser.add_argument("--pattern", default="V*.H5")
    parser.add_argument(
        "--frame-time-scale",
        type=float,
        default=0.01,
        help="Fallback filename-ID to physical-time scale; H5 dataset T takes precedence.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stingray-h5-diagnostics")
    subparsers = parser.add_subparsers(dest="command", required=True)

    preflight = subparsers.add_parser("preflight", help="Inspect datasets and verify GRID.IN.")
    _common_parser(preflight)
    preflight.add_argument("--output", type=Path)

    analyze = subparsers.add_parser("analyze", help="Compute and track nose-region diagnostics.")
    _common_parser(analyze)
    analyze.add_argument("--output-dir", type=Path, required=True)
    analyze.add_argument("--kinematics", type=Path)
    analyze.add_argument(
        "--rigid-root",
        type=Path,
        help="Directory containing RIGID*_POSITION.DAT files.",
    )
    analyze.add_argument("--rigid-body-index", type=int, default=0)
    analyze.add_argument(
        "--allow-yaw-only-pose",
        action="store_true",
        help="Explicitly allow legacy KINEMATICS yaw integration when rigid restarts are unavailable.",
    )
    analyze.add_argument("--initial-yaw", type=float, default=0.0)
    analyze.add_argument("--center", type=float, nargs=3, metavar=("CX", "CY", "CZ"))
    analyze.add_argument("--yaw", type=float, default=0.0)
    analyze.add_argument("--yaw-rate", type=float, default=0.0)
    analyze.add_argument("--frames", type=int, nargs="+")
    analyze.add_argument("--frame-start", type=int)
    analyze.add_argument("--frame-end", type=int)
    analyze.add_argument("--time-start", type=float)
    analyze.add_argument("--time-end", type=float)
    analyze.add_argument("--stride", type=int, default=1)
    analyze.add_argument("--period", type=float, default=1.0 / 2.385)
    analyze.add_argument("--frequency-ratio", type=float, default=1.2)
    analyze.add_argument(
        "--body-bounds",
        type=float,
        nargs=6,
        default=(-0.45, 0.05, -0.15, 0.15, -0.40, 0.40),
        metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
    )
    analyze.add_argument("--nose-body-x", type=float, default=-0.30)
    analyze.add_argument("--turn-side-sign", type=int, choices=(-1, 1), default=-1)
    analyze.add_argument("--modified-fin-side-sign", type=int, choices=(-1, 1), default=1)
    analyze.add_argument("--body-exclusion-cells", type=float, default=0.0)
    analyze.add_argument("--q-percentile", type=float, default=99.5)
    analyze.add_argument("--q-threshold", type=float)
    analyze.add_argument("--allow-positive-lambda2", action="store_true")
    analyze.add_argument("--min-component-voxels", type=int, default=8)
    analyze.add_argument("--split-components-by-side", action="store_true")
    analyze.add_argument("--halo-cells", type=int, default=2)
    analyze.add_argument("--max-tracking-distance", type=float, default=0.08)
    analyze.add_argument("--no-extracts", action="store_true")
    analyze.add_argument("--no-plots", action="store_true")

    plotting = subparsers.add_parser("plot", help="Replot an existing analysis directory.")
    plotting.add_argument("--output-dir", type=Path, required=True)
    return parser


def _infer_grid_size(frame: FrameInfo) -> tuple[int, int, int]:
    with h5py.File(frame.path, "r") as handle:
        if "U" not in handle or handle["U"].ndim != 3:
            raise ValueError("Cannot infer grid size: the first H5 frame has no 3-D U dataset.")
        nz, ny, nx_plus_one = handle["U"].shape
    return int(nx_plus_one - 1), int(ny), int(nz)


def _load_frames_and_grid(args: argparse.Namespace) -> tuple[list[FrameInfo], Grid]:
    frames = discover_frames(
        args.data,
        pattern=args.pattern,
        frame_time_scale=args.frame_time_scale,
    )
    if not frames:
        raise FileNotFoundError(f"No files matching {args.pattern!r} in {args.data}.")
    expected = tuple(args.grid_size) if args.grid_size else _infer_grid_size(frames[0])
    return frames, read_grid_in(args.grid, expected)


def _select_frames(frames: list[FrameInfo], args: argparse.Namespace) -> list[FrameInfo]:
    selected = frames
    if args.frames:
        requested = set(args.frames)
        selected = [frame for frame in selected if frame.frame_id in requested]
        missing = sorted(requested.difference(frame.frame_id for frame in selected))
        if missing:
            raise ValueError(f"Requested frame IDs were not found: {missing}")
    if args.frame_start is not None:
        selected = [frame for frame in selected if frame.frame_id >= args.frame_start]
    if args.frame_end is not None:
        selected = [frame for frame in selected if frame.frame_id <= args.frame_end]
    if args.time_start is not None:
        selected = [
            frame for frame in selected if frame.time is not None and frame.time >= args.time_start
        ]
    if args.time_end is not None:
        selected = [
            frame for frame in selected if frame.time is not None and frame.time <= args.time_end
        ]
    return selected[:: args.stride]


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "plot":
        from .plotting import plot_all

        plot_all(args.output_dir)
        return

    frames, grid = _load_frames_and_grid(args)
    if args.command == "preflight":
        report = preflight_report(
            args.data,
            grid,
            pattern=args.pattern,
            frame_time_scale=args.frame_time_scale,
        )
        rendered = json.dumps(report, indent=2)
        print(rendered)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        return

    selected = _select_frames(frames, args)
    rigid_root = args.rigid_root
    automatic_rigid_root = args.data.parent / "RESTART_RIGID"
    if rigid_root is None and automatic_rigid_root.is_dir():
        rigid_root = automatic_rigid_root
    rigid_catalog = (
        RigidRestartCatalog(rigid_root, body_index=args.rigid_body_index)
        if rigid_root is not None
        else None
    )
    if rigid_catalog is None and args.center is None:
        if args.kinematics is None:
            parser.error(
                "analyze requires --rigid-root, an adjacent RESTART_RIGID directory, "
                "or --center CX CY CZ."
            )
        if not args.allow_yaw_only_pose:
            parser.error(
                "KINEMATICS.TXT does not contain the full saved orientation. Provide "
                "--rigid-root or explicitly add --allow-yaw-only-pose for a legacy run."
            )
    pose_series = (
        PoseSeries.from_file(args.kinematics, initial_yaw=args.initial_yaw)
        if rigid_catalog is None and args.kinematics is not None
        else None
    )
    fixed_pose = (
        BodyPose(*args.center, yaw=args.yaw, yaw_rate=args.yaw_rate)
        if args.center is not None
        else None
    )
    config = AnalysisConfig(
        period=args.period,
        frequency_ratio=args.frequency_ratio,
        body_bounds=tuple(args.body_bounds),
        nose_body_x=args.nose_body_x,
        turn_side_sign=args.turn_side_sign,
        modified_fin_side_sign=args.modified_fin_side_sign,
        body_exclusion_cells=args.body_exclusion_cells,
        q_percentile=args.q_percentile,
        q_threshold=args.q_threshold,
        require_negative_lambda2=not args.allow_positive_lambda2,
        min_component_voxels=args.min_component_voxels,
        split_components_by_side=args.split_components_by_side,
        halo_cells=args.halo_cells,
        max_tracking_distance=args.max_tracking_distance,
        save_slice_extracts=not args.no_extracts,
    )
    run_analysis(
        selected,
        grid,
        args.output_dir,
        config,
        pose_series=pose_series,
        rigid_catalog=rigid_catalog,
        fixed_pose=fixed_pose,
    )
    if not args.no_plots:
        from .plotting import plot_all

        plot_all(args.output_dir)


if __name__ == "__main__":
    main()

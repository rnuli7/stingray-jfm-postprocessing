"""Lightweight, cross-case context for frequency-instability events.

No flow field is loaded. Record-spacing collapses are candidates for inspection,
not automatic labels of unphysical Q structures. Yaw integrated from OMGy is
explicitly a proxy; exact orientation is only reported from rigid restarts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from .io_txt import KINEMATICS_COLUMNS


CASE_FOLDERS = {
    "inline": ("inline", "startup_inline"),
    "amp": ("amp", "startup_amp"),
    "phase": ("phase", "startup_phase"),
    "freq_v2": ("freq_v2",),
    "freq_original": ("freq", "startup_freq"),
}


def load_history(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    values = np.loadtxt(path, ndmin=2)
    if values.shape[1] != len(KINEMATICS_COLUMNS) or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected 16 finite KINEMATICS columns.")
    if np.any(np.diff(values[:, 0]) < 0.0):
        raise ValueError(f"{path}: decreasing time; stitch restart branches first.")
    frame = pd.DataFrame(values, columns=KINEMATICS_COLUMNS)
    duplicate_count = int(frame.duplicated("time").sum())
    frame = frame.drop_duplicates("time", keep="last").reset_index(drop=True)
    if len(frame) < 3:
        raise ValueError(f"{path}: at least three unique records are required.")
    frame["record_dt"] = frame["time"].diff()
    frame["yaw_integral_proxy_deg"] = np.rad2deg(
        cumulative_trapezoid(frame["OMGy"], frame["time"], initial=0.0)
    )
    return frame, {
        "kinematics": str(path.resolve()),
        "rows": len(frame),
        "duplicate_times_removed": duplicate_count,
        "first_time": float(frame["time"].iloc[0]),
        "last_time": float(frame["time"].iloc[-1]),
        "off_axis_omega_max": float(frame[["OMGx", "OMGz"]].abs().max().max()),
    }


def gait_phases(time: np.ndarray, case_id: str, frequency: float) -> dict[str, np.ndarray]:
    ratio = 1.2 if case_id.startswith("freq") else 1.0
    # Gait argument is k*x - 2*pi*f*t + pi/2 in phase mode.
    offset = -0.25 if case_id == "phase" else 0.0
    base = np.mod(frequency * time, 1.0)
    return {
        "base_phase": base,
        "modified_fin_phase": np.mod(ratio * frequency * time + offset, 1.0),
        "relative_phase": np.mod((ratio - 1.0) * frequency * time + offset, 1.0),
    }


def uniform_history(
    frame: pd.DataFrame,
    case_id: str,
    *,
    frequency: float = 2.385,
    sample_step: float = 0.001,
    smooth_duration: float = 0.021,
) -> pd.DataFrame:
    if min(frequency, sample_step, smooth_duration) <= 0:
        raise ValueError("Frequency and sampling/smoothing durations must be positive.")
    source_time = frame["time"].to_numpy()
    time = np.arange(source_time[0], source_time[-1], sample_step)
    result = pd.DataFrame({"time": time, "case_id": case_id})
    for column in frame.columns.difference(["time", "record_dt"]):
        result[column] = np.interp(time, source_time, frame[column])
    # Hold each saved spacing over the interval ending at that record, rather
    # than weighting an episode by its (potentially enormous) record count.
    end_indices = np.searchsorted(source_time, time, side="right")
    end_indices = np.clip(end_indices, 1, len(source_time) - 1)
    result["record_dt"] = frame["record_dt"].to_numpy()[end_indices]
    count = max(3, int(round(smooth_duration / sample_step)))
    count += 1 - count % 2
    result["record_dt_median"] = result["record_dt"].rolling(
        count, center=True, min_periods=count
    ).median()
    result["cycle"] = frequency * time
    result["forward_speed"] = -result["Ux"]
    result["spanwise_speed"] = -result["Uz"]
    result["lateral_displacement"] = -(result["Cz"] - frame["Cz"].iloc[0])
    result["yaw_rate_maneuver"] = -result["OMGy"]
    result["yaw_integral_proxy_deg"] *= -1.0
    for name, values in gait_phases(time, case_id, frequency).items():
        result[name] = values
    return result


def detect_collapses(
    history: pd.DataFrame,
    *,
    baseline: tuple[float, float] = (0.8, 1.3),
    search_start: float = 1.3,
    ratio: float = 0.35,
    merge_gap: float = 0.012,
    minimum_duration: float = 0.005,
) -> tuple[pd.DataFrame, float]:
    if not 0 < ratio < 1 or baseline[0] >= baseline[1]:
        raise ValueError("Collapse ratio must be in (0,1) and baseline must increase.")
    if merge_gap < 0 or minimum_duration < 0:
        raise ValueError("Event durations must be nonnegative.")
    window = history["time"].between(*baseline)
    reference = float(history.loc[window, "record_dt_median"].median())
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("Baseline does not contain usable record intervals.")
    selected = np.flatnonzero(
        (history["time"] >= search_start)
        & (history["record_dt_median"] < ratio * reference)
    )
    columns = ["case_id", "start_time", "end_time", "minimum_time", "dt_ratio", "duration"]
    if not len(selected):
        return pd.DataFrame(columns=columns), reference
    time = history["time"].to_numpy()
    step = float(np.median(np.diff(time)))
    breaks = np.flatnonzero(np.diff(time[selected]) > merge_gap + step + 1.0e-10) + 1
    rows = []
    for indices in np.split(selected, breaks):
        duration = float(time[indices[-1]] - time[indices[0]])
        if duration + 1.0e-10 < minimum_duration:
            continue
        group = history.iloc[indices]
        minimum = group.loc[group["record_dt_median"].idxmin()]
        row = minimum.to_dict()
        row.update(
            start_time=float(group["time"].iloc[0]),
            end_time=float(group["time"].iloc[-1]),
            minimum_time=float(minimum["time"]),
            duration=duration,
            dt_ratio=float(minimum["record_dt_median"] / reference),
            event_kind="record_spacing_collapse_not_verified_flow_onset",
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else columns), reference


def match_scalar_controls(
    histories: dict[str, pd.DataFrame],
    *,
    target_time: float = 1.40,
    control_start: float = 0.8,
) -> pd.DataFrame:
    """Match scalars independently, not full multivariate or flow states."""

    target = histories["freq_v2"]
    if not target["time"].min() <= target_time <= target["time"].max():
        raise ValueError("Target event time is outside freq_v2 history.")
    metrics = [
        "yaw_integral_proxy_deg", "yaw_rate_maneuver", "Cx", "Cz",
        "forward_speed", "spanwise_speed",
    ]
    metrics.extend(column for column in (
        "heading_from_matrix_deg", "vertical_axis_tilt_deg",
        "com_to_nearest_spanwise_plane", "probe_grid_dz",
    ) if column in target and target[column].notna().any())
    rows = []
    for metric in metrics:
        value = float(np.interp(target_time, target["time"], target[metric]))
        for case_id, history in histories.items():
            if case_id.startswith("freq"):
                continue
            if metric not in history:
                continue
            valid = history.loc[history["time"] >= control_start].dropna(subset=[metric])
            if valid.empty:
                continue
            match = valid.loc[(valid[metric] - value).abs().idxmin()]
            rows.append({
                "metric": metric, "target_time": target_time, "target_value": value,
                "control_case": case_id, "matched_time": float(match["time"]),
                "matched_value": float(match[metric]),
                "absolute_mismatch": float(abs(match[metric] - value)),
                "within_control_range": bool(valid[metric].min() <= value <= valid[metric].max()),
                "matched_dt_ratio": float(match["record_dt_ratio"]),
                "caveat": "Single scalar only; does not match full orientation or flow history.",
            })
    return pd.DataFrame(rows)


def match_full_orientation(
    histories: dict[str, pd.DataFrame], target_time: float = 1.40,
) -> pd.DataFrame:
    """Use rotation-space distance, not a single Euler angle, for pose matches."""

    columns = [f"rotation_{i}{j}" for i in range(3) for j in range(3)]
    target = histories["freq_v2"]
    if not all(column in target for column in columns):
        return pd.DataFrame(columns=["control_case", "orientation_mismatch_deg", "matched_time"])
    row = target.iloc[np.argmin(abs(target.time - target_time))]
    matrix = row[columns].to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        return pd.DataFrame(columns=["control_case", "orientation_mismatch_deg", "matched_time"])
    rows = []
    for case_id, history in histories.items():
        if case_id.startswith("freq") or not all(column in history for column in columns):
            continue
        valid = history.loc[history.time >= .8].dropna(subset=columns)
        if valid.empty:
            continue
        traces = valid[columns].to_numpy() @ matrix
        distances = np.rad2deg(np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0)))
        index = int(np.argmin(distances))
        match = valid.iloc[index]
        rows.append({"control_case": case_id, "target_time": target_time,
                     "orientation_mismatch_deg": float(distances[index]),
                     "matched_time": float(match.time),
                     "matched_dt_ratio": float(match.record_dt_ratio)})
    return pd.DataFrame(rows)


def earlier_clock_visits(
    history: pd.DataFrame, target_time: float, frequency: float,
) -> pd.DataFrame:
    """List previous single-clock repeats; these do not repeat the joint gait."""

    rows = []
    for clock, period in (("base", 1 / frequency), ("fast", 1 / (1.2 * frequency))):
        repeat = 1
        while target_time - repeat * period >= history.time.min():
            time = target_time - repeat * period
            row = {"clock": clock, "target_time": target_time, "prior_time": time}
            for column in ("record_dt_ratio", "yaw_rate_maneuver", "spanwise_speed"):
                row[column] = float(np.interp(time, history.time, history[column]))
            for column, phase in gait_phases(np.array([time]), "freq_v2", frequency).items():
                row[column] = float(phase[0])
            rows.append(row)
            repeat += 1
    return pd.DataFrame(rows)


def enrich_geometry_context(
    history: pd.DataFrame,
    case_root: Path,
    *,
    frame_time_scale: float = 0.01,
    nose_body_x: float = -0.30,
    grid_size: tuple[int, int, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add exact-pose projections and COM-boundary distances when available.

    Only H5 array shapes are inspected to identify the grid. No 3-D arrays are
    read. The nominal nose is a diagnostic lever arm, not a reconstructed mesh.
    """
    result = history.copy()
    audit: dict[str, Any] = {"rigid_pose": "unavailable", "grid": "unavailable"}
    rigid_root = case_root / "RESTART_RIGID"
    grid_path = case_root / "GRID.IN"
    if rigid_root.is_dir():
        from .h5_diagnostics.rigid import RigidRestartSeries

        series = RigidRestartSeries(rigid_root, frame_time_scale=frame_time_scale)
        audit["rigid_pose"] = "saved_rotation_with_slerp_between_frames"
        audit["rigid_time_range"] = [float(series.times[0]), float(series.times[-1])]
        audit["rigid_time_assumption"] = "frame_id * frame_time_scale unless paired RIGID*.H5/T exists"
        initial = series.states[0].rotation_world_to_body
        rows = []
        for time in result["time"]:
            # The existing interpolator clips out of range: guard explicitly.
            if time < series.times[0] or time > series.times[-1]:
                rows.append({})
                continue
            pose = series.pose_at(float(time))
            matrix = pose.world_to_body
            # Heading of the swimmer's forward (-x_body) axis in lab x-z.
            heading = np.arctan2(matrix[0, 2], matrix[0, 0])
            tilt = np.arccos(np.clip(matrix[1, 1], -1, 1))
            relative = matrix @ initial.T
            angle = np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))
            nose = pose.center + pose.body_to_world @ np.array([nose_body_x, 0, 0])
            row = {
                "heading_from_matrix_deg": float(np.rad2deg(heading)),
                "vertical_axis_tilt_deg": float(np.rad2deg(tilt)),
                "orientation_change_deg": float(np.rad2deg(angle)),
            }
            for i in range(3):
                for j in range(3):
                    row[f"rotation_{i}{j}"] = float(matrix[i, j])
            for i, axis in enumerate("xyz"):
                row[f"pose_center_{axis}"] = float(pose.center[i])
                row[f"nominal_nose_{axis}"] = float(nose[i])
            rows.append(row)
        result = pd.concat([result, pd.DataFrame(rows, index=result.index)], axis=1)
    if grid_path.is_file():
        from .h5_diagnostics.grid import read_grid_in

        if grid_size is None:
            import h5py

            paths = sorted((case_root / "DATA").glob("V*.H5"))
            if not paths:
                raise FileNotFoundError(f"{case_root}: GRID.IN needs DATA/V*.H5 or --grid-size.")
            with h5py.File(paths[0], "r") as handle:
                nz, ny, nx_plus_one = handle["U"].shape
            grid_size = nx_plus_one - 1, ny, nz
        grid = read_grid_in(grid_path, grid_size)
        audit["grid"] = str(grid_path)
        audit["grid_layout"] = grid.source_layout
        audit["grid_bounds"] = {}
        for axis, center_column in zip("xyz", ("Cx", "Cy", "Cz"), strict=True):
            faces = getattr(grid, f"{axis}_faces")
            centers = getattr(grid, axis)
            audit["grid_bounds"][axis] = [float(faces[0]), float(faces[-1])]
            center = result.get(f"pose_center_{axis}", result[center_column])
            result[f"com_to_{axis}_lower_plane"] = center - faces[0]
            result[f"com_to_{axis}_upper_plane"] = faces[-1] - center
            points = result.get(f"nominal_nose_{axis}", center).to_numpy()
            cell = np.clip(np.searchsorted(faces, points, side="right") - 1, 0, len(centers) - 1)
            valid = np.isfinite(points) & (points >= faces[0]) & (points <= faces[-1])
            result[f"probe_grid_d{axis}"] = np.where(valid, np.diff(faces)[cell], np.nan)
            result[f"probe_grid_fraction_{axis}"] = np.where(
                valid, (points - faces[cell]) / np.diff(faces)[cell], np.nan
            )
        result["com_to_nearest_spanwise_plane"] = result[
            ["com_to_z_lower_plane", "com_to_z_upper_plane"]
        ].min(axis=1)
        audit["probe"] = "Nominal nose if exact pose exists, COM otherwise; not nearest surface."
        audit["clearance_caveat"] = "COM-to-plane distance only, not deformed-surface clearance."
    return result, audit

"""Build a common event index for gait, response, and flow-field analysis.

The manifest is the hand-off between the reduced TXT histories, prescribed
gait metrics, solver HDF5 frames, and ParaView exports.  It records why each
instant was selected and keeps phase- and response-matched comparisons from
drifting onto unrelated snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from stingray_pp.config import get_case
from stingray_pp.h5_diagnostics.io import FrameInfo, discover_frames
from stingray_pp.paths import (
    get_file_patterns,
    get_raw_case_dir,
)
from stingray_pp.phase_diagnostics import phase_cycle_samples
from stingray_pp.phase_utils import get_study_maneuver_signs
from stingray_pp.processed_io import load_processed_case


BASE_PHASES = (0.0, 0.25, 0.5, 0.75)
BEAT_PHASES = (0.0, 0.25, 0.5, 0.75)


@dataclass(frozen=True)
class EventSpec:
    """Definition of one case-specific response or gait event."""

    event_id: str
    data_key: str
    column: str
    selector: str
    symbol: str
    description: str


@dataclass(frozen=True)
class FlowValidity:
    """Physics-use classification for one flow-field instant."""

    status: str
    use_for_physics: bool
    reason: str
    source: str
    clean_through_time: float | None
    artifact_onset_time: float | None


RESPONSE_EVENTS = (
    EventSpec(
        "favorable_yaw_moment",
        "moment",
        "yaw_moment_signed",
        "max",
        r"$\max M_y^s$",
        "Maximum yaw moment in the intended maneuver direction.",
    ),
    EventSpec(
        "opposing_yaw_moment",
        "moment",
        "yaw_moment_signed",
        "min",
        r"$\min M_y^s$",
        "Most strongly opposing yaw moment.",
    ),
    EventSpec(
        "favorable_lateral_force",
        "force_total",
        "net_lateral_force_signed",
        "max",
        r"$\max F_{\mathrm{man}}^s$",
        "Maximum signed force in the intended maneuver direction.",
    ),
    EventSpec(
        "opposing_lateral_force",
        "force_total",
        "net_lateral_force_signed",
        "min",
        r"$\min F_{\mathrm{man}}^s$",
        "Minimum signed maneuver force; this can remain favorable when the "
        "force does not reverse.",
    ),
    EventSpec(
        "yaw_acceleration",
        "kinematics",
        "yaw_angular_accel_maneuver",
        "max",
        r"$\max \alpha_y^+$",
        "Maximum maneuver-aligned yaw angular acceleration.",
    ),
    EventSpec(
        "yaw_rate_excursion",
        "kinematics",
        "yaw_rate_maneuver",
        "centered_max",
        r"$\max(\omega_y'-\langle\omega_y'\rangle_n)$",
        "Maximum within-cycle positive yaw-rate excursion.",
    ),
    EventSpec(
        "input_power",
        "power_total",
        "P_input",
        "max",
        r"$\max P_{\mathrm{in}}$",
        "Maximum mechanical input power.",
    ),
)


GAIT_EVENTS = (
    EventSpec(
        "positive_te_velocity_asymmetry",
        "gait",
        "q_te_minus",
        "max",
        r"$\max Q_{\mathrm{TE}}^-$",
        "Maximum bilateral trailing-edge velocity asymmetry in the retained "
        "interval.",
    ),
    EventSpec(
        "negative_te_velocity_asymmetry",
        "gait",
        "q_te_minus",
        "min",
        r"$\min Q_{\mathrm{TE}}^-$",
        "Minimum bilateral trailing-edge velocity asymmetry in the retained "
        "interval.",
    ),
    EventSpec(
        "peak_te_velocity",
        "gait",
        "q_te_plus",
        "max",
        r"$\max Q_{\mathrm{TE}}^+$",
        "Maximum bilateral trailing-edge velocity activity.",
    ),
    EventSpec(
        "stroke_reversal",
        "gait",
        "q_te_plus",
        "min",
        r"$\min Q_{\mathrm{TE}}^+$",
        "Minimum trailing-edge velocity activity, used as a stroke-reversal proxy.",
    ),
)


SYNC_COLUMNS: dict[str, tuple[str, ...]] = {
    "force_total": (
        "Fx",
        "Fz",
        "thrust_total",
        "net_lateral_force_signed",
        "lateral_maneuver_total",
    ),
    "moment": ("My", "yaw_moment_signed", "yaw_moment_maneuver"),
    "power_total": ("P_input", "P", "Px", "Pz"),
    "kinematics": (
        "U_forward",
        "U_lateral_maneuver",
        "A_forward",
        "A_lateral_maneuver",
        "yaw_rate_maneuver",
        "yaw_angular_accel_maneuver",
        "yaw_angle_maneuver",
    ),
}

GAIT_COLUMNS = (
    "d_te_left",
    "d_te_right",
    "d_te_plus",
    "d_te_minus",
    "v_te_left",
    "v_te_right",
    "v_te_plus",
    "v_te_minus",
    "q_te_left",
    "q_te_right",
    "q_te_plus",
    "q_te_minus",
)


def _finite_numeric(frame: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def _approved_window(
    config: dict[str, Any],
    case_id: str,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Apply only the case's approved plotting interval, never a signal filter."""

    if frame is None or frame.empty or "cycle" not in frame.columns:
        return pd.DataFrame() if frame is None else frame.copy()
    settings = get_case(config, case_id).get("approved_plot_window", {})
    if not settings:
        return frame.copy()
    cycle = pd.to_numeric(frame["cycle"], errors="coerce")
    mask = np.isfinite(cycle)
    if settings.get("start_cycle") is not None:
        mask &= cycle >= float(settings["start_cycle"])
    if settings.get("end_cycle") is not None:
        mask &= cycle <= float(settings["end_cycle"])
    return frame.loc[mask].copy().reset_index(drop=True)


def load_manifest_bundles(
    config: dict[str, Any],
    case_ids: Iterable[str],
    *,
    study_id: str,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Load manifest signals and apply coordinate/sign backfills and approvals."""

    yaw_sign = get_study_maneuver_signs(config, study_id)["yaw_direction_sign"]
    bundles: dict[str, dict[str, pd.DataFrame]] = {}
    for case_id in case_ids:
        raw = load_processed_case(config, case_id, required=False)
        case_bundle: dict[str, pd.DataFrame] = {}
        for data_key in SYNC_COLUMNS:
            frame = _approved_window(
                config,
                case_id,
                raw.get(data_key, pd.DataFrame()),
            )
            if (
                data_key == "kinematics"
                and not frame.empty
                and "yaw_angular_accel_maneuver" not in frame.columns
                and "AAy" in frame.columns
            ):
                frame["yaw_angular_accel_maneuver"] = (
                    float(yaw_sign) * pd.to_numeric(frame["AAy"], errors="coerce")
                )
            case_bundle[data_key] = frame
        bundles[case_id] = case_bundle
    return bundles


def condition_manifest_bundles(
    bundles: dict[str, dict[str, pd.DataFrame]],
    *,
    base_period: float,
    n_phase: int,
    start_cycle: float | None = None,
    end_cycle: float | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Interpolate every complete cycle onto one common base-phase grid."""

    conditioned: dict[str, dict[str, pd.DataFrame]] = {}
    for case_id, bundle in bundles.items():
        case_data: dict[str, pd.DataFrame] = {}
        for data_key, requested in SYNC_COLUMNS.items():
            frame = bundle.get(data_key, pd.DataFrame())
            available = [column for column in requested if column in frame.columns]
            if frame.empty or not available:
                case_data[data_key] = pd.DataFrame()
                continue
            case_data[data_key] = phase_cycle_samples(
                frame,
                available,
                period=base_period,
                n_phase=n_phase,
                start_cycle=start_cycle,
                end_cycle=end_cycle,
            )
        conditioned[case_id] = case_data
    return conditioned


def load_or_compute_gait_samples(
    config: dict[str, Any],
    case_ids: Iterable[str],
    conditioned: dict[str, dict[str, pd.DataFrame]],
    *,
    base_period: float,
    gait_driver_csv: str | Path | None = None,
    gait_geometry: str | Path | None = None,
) -> pd.DataFrame:
    """Read existing gait drivers or evaluate them from the source-faithful gait."""

    case_ids = list(case_ids)
    loaded_rows: list[pd.DataFrame] = []
    missing_case_ids: list[str] = []
    if gait_driver_csv is not None:
        path = Path(gait_driver_csv).expanduser()
        if path.exists():
            frame = pd.read_csv(path)
            for case_id in case_ids:
                source_case_id = str(
                    get_case(config, case_id).get(
                        "gait_driver_source_case",
                        case_id,
                    )
                )
                case_rows = frame[frame["case_id"] == source_case_id].copy()
                if case_rows.empty:
                    missing_case_ids.append(case_id)
                    continue
                available_sets = [
                    set(values["cycle_index"].astype(int))
                    for values in conditioned.get(case_id, {}).values()
                    if not values.empty
                ]
                available_cycles = (
                    set.intersection(*available_sets) if available_sets else set()
                )
                case_rows = case_rows[
                    case_rows["cycle_index"].astype(int).isin(available_cycles)
                ].copy()
                if case_rows.empty:
                    missing_case_ids.append(case_id)
                    continue
                case_rows["case_id"] = case_id
                loaded_rows.append(case_rows)
    else:
        missing_case_ids = list(case_ids)

    if not missing_case_ids:
        return pd.concat(loaded_rows, ignore_index=True)
    if gait_geometry is None:
        return pd.concat(loaded_rows, ignore_index=True) if loaded_rows else pd.DataFrame()

    from stingray_pp.gait_kinematics import extract_trailing_edge, read_fortran_ucd
    from stingray_pp.gait_response_diagnostics import compute_gait_driver_samples

    mesh = read_fortran_ucd(gait_geometry)
    trailing_edge = extract_trailing_edge(mesh)
    rows: list[pd.DataFrame] = list(loaded_rows)
    for case_id in missing_case_ids:
        phase_sets = [
            frame[["cycle_index", "phase"]]
            for frame in conditioned.get(case_id, {}).values()
            if not frame.empty
        ]
        if not phase_sets:
            continue
        cycles = sorted(
            set.intersection(
                *(set(frame["cycle_index"].astype(int)) for frame in phase_sets)
            )
        )
        phases = np.sort(phase_sets[0]["phase"].unique())
        if not cycles or phases.size == 0:
            continue
        rows.append(
            compute_gait_driver_samples(
                config,
                mesh,
                trailing_edge,
                case_id,
                cycles,
                phases,
                base_period=base_period,
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _shared_cycle_indices(
    conditioned: dict[str, dict[str, pd.DataFrame]],
    case_ids: Iterable[str],
    gait_samples: pd.DataFrame | None = None,
) -> set[int]:
    """Return complete cycle indices available for every case and core signal."""

    cycle_sets: list[set[int]] = []
    for case_id in case_ids:
        for data_key in SYNC_COLUMNS:
            frame = conditioned.get(case_id, {}).get(data_key, pd.DataFrame())
            if frame.empty:
                return set()
            cycle_sets.append(set(frame["cycle_index"].astype(int)))
        if gait_samples is not None and not gait_samples.empty:
            gait = gait_samples[gait_samples["case_id"] == case_id]
            if gait.empty:
                return set()
            cycle_sets.append(set(gait["cycle_index"].astype(int)))
    return set.intersection(*cycle_sets) if cycle_sets else set()


def latest_shared_cycle(
    conditioned: dict[str, dict[str, pd.DataFrame]],
    case_ids: Iterable[str],
    gait_samples: pd.DataFrame | None = None,
) -> int | None:
    """Return the latest complete cycle available for every case and core signal."""

    common = _shared_cycle_indices(conditioned, case_ids, gait_samples)
    return max(common) if common else None


def classify_flow_validity(
    config: dict[str, Any],
    case_id: str,
    time: float,
) -> FlowValidity:
    """Classify an instant independently of reduced-history plot approval."""

    settings = get_case(config, case_id).get("flow_field_validity", {})
    if not settings:
        return FlowValidity(
            status="clean",
            use_for_physics=True,
            reason="No case-specific flow-field restriction is configured.",
            source="case configuration",
            clean_through_time=None,
            artifact_onset_time=None,
        )

    clean_through = settings.get("clean_through_time")
    artifact_onset = settings.get("artifact_onset_time")
    clean_through = None if clean_through is None else float(clean_through)
    artifact_onset = None if artifact_onset is None else float(artifact_onset)
    if clean_through is not None and clean_through < 0.0:
        raise ValueError(f"Negative flow clean-through time for {case_id}.")
    if artifact_onset is not None and artifact_onset < 0.0:
        raise ValueError(f"Negative flow artifact-onset time for {case_id}.")
    if (
        clean_through is not None
        and artifact_onset is not None
        and artifact_onset < clean_through
    ):
        raise ValueError(
            f"flow_field_validity.artifact_onset_time precedes "
            f"clean_through_time for {case_id}."
        )

    tolerance = 1.0e-12
    if clean_through is None or time <= clean_through + tolerance:
        status = "clean"
        use_for_physics = True
    elif artifact_onset is None or time < artifact_onset - tolerance:
        status = "transition"
        use_for_physics = False
    else:
        status = "exclude"
        use_for_physics = False
    return FlowValidity(
        status=status,
        use_for_physics=use_for_physics,
        reason=str(settings.get("reason", "Case-specific flow-field validity gate.")),
        source=str(settings.get("source", "case configuration")),
        clean_through_time=clean_through,
        artifact_onset_time=artifact_onset,
    )


def latest_shared_flow_cycle(
    config: dict[str, Any],
    conditioned: dict[str, dict[str, pd.DataFrame]],
    case_ids: Iterable[str],
    *,
    base_period: float,
    gait_samples: pd.DataFrame | None = None,
) -> int | None:
    """Return the latest complete cycle classified clean for every case."""

    common = _shared_cycle_indices(conditioned, case_ids, gait_samples)
    for cycle_index in sorted(common, reverse=True):
        cycle_end_time = (cycle_index + 1.0) * base_period
        if all(
            classify_flow_validity(config, case_id, cycle_end_time).use_for_physics
            for case_id in case_ids
        ):
            return cycle_index
    return None


def _cycle_rows(frame: pd.DataFrame, cycle_index: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    return frame.loc[
        frame["cycle_index"].astype(int) == int(cycle_index)
    ].sort_values("phase")


def _event_phase(
    frame: pd.DataFrame,
    cycle_index: int,
    spec: EventSpec,
) -> tuple[float, float]:
    rows = _cycle_rows(frame, cycle_index)
    if rows.empty or spec.column not in rows.columns:
        return np.nan, np.nan
    values = _finite_numeric(rows, spec.column)
    phases = _finite_numeric(rows, "phase")
    finite = np.isfinite(values) & np.isfinite(phases)
    if not finite.any():
        return np.nan, np.nan
    values = values[finite]
    phases = phases[finite]
    selected = values - np.mean(values) if spec.selector == "centered_max" else values
    index = int(np.argmin(selected) if spec.selector == "min" else np.argmax(selected))
    return float(phases[index]), float(selected[index])


def _periodic_interpolate(
    frame: pd.DataFrame,
    cycle_index: int,
    phase: float,
    column: str,
) -> float:
    rows = _cycle_rows(frame, cycle_index)
    if rows.empty or column not in rows.columns:
        return np.nan
    x = _finite_numeric(rows, "phase")
    y = _finite_numeric(rows, column)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size == 0:
        return np.nan
    if x.size == 1:
        return float(y[0])
    order = np.argsort(x)
    x, y = x[order], y[order]
    x_ext = np.concatenate(([x[-1] - 1.0], x, [x[0] + 1.0]))
    y_ext = np.concatenate(([y[-1]], y, [y[0]]))
    return float(np.interp(float(np.mod(phase, 1.0)), x_ext, y_ext))


def _relative_phase(config: dict[str, Any], case_id: str, cycle: float) -> tuple[float, float]:
    def unit_phase(value: float) -> float:
        phase = float(np.mod(value, 1.0))
        return 0.0 if np.isclose(phase, 0.0) or np.isclose(phase, 1.0) else phase

    settings = get_case(config, case_id).get("phase_analysis", {})
    ratio = float(settings.get("frequency_ratio_to_base", 1.0))
    offset = float(settings.get("phase_offset_cycles", 0.0))
    modified = unit_phase(ratio * cycle + offset)
    difference = unit_phase((ratio - 1.0) * cycle + offset)
    return modified, difference


def _frequency_case(config: dict[str, Any], case_id: str) -> bool:
    settings = get_case(config, case_id).get("phase_analysis", {})
    return not np.isclose(float(settings.get("frequency_ratio_to_base", 1.0)), 1.0)


def _beat_event_rows(
    config: dict[str, Any],
    case_id: str,
    gait_samples: pd.DataFrame,
) -> list[tuple[str, str, float, float, str]]:
    if not _frequency_case(config, case_id) or "case_id" not in gait_samples.columns:
        return []
    candidates = gait_samples[gait_samples["case_id"] == case_id]
    if candidates.empty:
        return []
    settings = get_case(config, case_id).get("phase_analysis", {})
    phase_rate = float(settings.get("frequency_ratio_to_base", 1.0)) - 1.0
    offset = float(settings.get("phase_offset_cycles", 0.0))
    cycle_indices = pd.to_numeric(candidates["cycle_index"], errors="coerce")
    first_cycle = int(cycle_indices.min())
    last_cycle = int(cycle_indices.max())
    interval_start = float(first_cycle)
    interval_end = float(last_cycle + 1)
    events: list[tuple[str, str, float, float, str]] = []
    for target in BEAT_PHASES:
        # Solve (phase_rate * cycle + offset) mod 1 = target exactly.  Prefer
        # the latest solution so delta-phi=0 samples beat closure rather than
        # the startup instant when a full supercycle is available.
        phase_bounds = [
            phase_rate * interval_start + offset - target,
            phase_rate * interval_end + offset - target,
        ]
        k_min = int(np.floor(min(phase_bounds))) - 2
        k_max = int(np.ceil(max(phase_bounds))) + 2
        solutions = [
            (target - offset + k) / phase_rate
            for k in range(k_min, k_max + 1)
            if interval_start - 1.0e-12
            <= (target - offset + k) / phase_rate
            <= interval_end + 1.0e-12
        ]
        if not solutions:
            continue
        cycle = float(max(solutions))
        if np.isclose(cycle, interval_end):
            source_cycle = last_cycle
            phase = 1.0
        else:
            source_cycle = int(np.floor(cycle + 1.0e-12))
            phase = cycle - source_cycle
        event_id = f"relative_phase_{int(round(4.0 * target)):02d}_over_4"
        events.append(
            (
                event_id,
                rf"$\Delta\phi_{{L-R}}={target:g}$",
                float(source_cycle),
                float(phase),
                "Analytically matched relative fin phase in the retained beat sequence.",
            )
        )
    return events


def _match_frame(
    event_time: float,
    frames: list[FrameInfo],
    *,
    fallback_time_scale: float,
) -> dict[str, Any]:
    timed = [frame for frame in frames if frame.time is not None and np.isfinite(frame.time)]
    if timed:
        selected = min(timed, key=lambda frame: abs(float(frame.time) - event_time))
        frame_time = float(selected.time)
        tolerance = 0.5 * fallback_time_scale + 1.0e-12
        minimum_time = min(float(frame.time) for frame in timed)
        maximum_time = max(float(frame.time) for frame in timed)
        mismatch_abs = abs(frame_time - event_time)
        if event_time < minimum_time - tolerance or event_time > maximum_time + tolerance:
            status = "outside_h5_time_range"
        elif mismatch_abs > tolerance:
            status = "h5_time_gap"
        else:
            status = "matched_h5_time"
        path = str(selected.path)
    elif frames:
        target_id = int(round(event_time / fallback_time_scale))
        selected = min(frames, key=lambda frame: abs(frame.frame_id - target_id))
        frame_time = float(selected.frame_id * fallback_time_scale)
        status = "matched_frame_id_cadence"
        path = str(selected.path)
    else:
        target_id = int(round(event_time / fallback_time_scale))
        selected = FrameInfo(Path(), target_id, target_id * fallback_time_scale)
        frame_time = float(selected.time)
        status = "predicted_from_cadence"
        path = ""
    mismatch = frame_time - event_time
    return {
        "h5_frame_id": int(selected.frame_id),
        "h5_frame_time": frame_time,
        "h5_time_mismatch": mismatch,
        "h5_time_mismatch_abs": abs(mismatch),
        "h5_match_status": status,
        "h5_file": path,
    }


def _snapshot_stem(
    case_id: str,
    match_type: str,
    event_id: str,
    cycle_index: int,
    phase: float,
) -> str:
    safe_phase = f"{phase:.5f}".replace(".", "p")
    return f"{case_id}_{match_type}_{event_id}_n{cycle_index:02d}_phi{safe_phase}"


def _selection_row(
    config: dict[str, Any],
    conditioned: dict[str, dict[str, pd.DataFrame]],
    gait_samples: pd.DataFrame,
    frames_by_case: dict[str, list[FrameInfo]],
    paraview_roots: dict[str, Path],
    *,
    case_id: str,
    match_type: str,
    event_id: str,
    event_symbol: str,
    event_description: str,
    cycle_index: int,
    phase: float,
    source_data_key: str,
    source_column: str,
    source_value: float,
    base_period: float,
    frame_time_scale: float,
) -> dict[str, Any]:
    cycle = float(cycle_index + phase)
    time = cycle * base_period
    validity = classify_flow_validity(config, case_id, time)
    modified_phase, relative_phase = _relative_phase(config, case_id, cycle)
    stem = _snapshot_stem(case_id, match_type, event_id, cycle_index, phase)
    root = paraview_roots.get(case_id, Path())
    row: dict[str, Any] = {
        "selection_id": stem,
        "case_id": case_id,
        "case_label": str(get_case(config, case_id).get("short_label", case_id)),
        "match_type": match_type,
        "event_id": event_id,
        "event_symbol": event_symbol,
        "event_description": event_description,
        "source_data_key": source_data_key,
        "source_column": source_column,
        "source_value": source_value,
        "cycle_index": int(cycle_index),
        "cycle": cycle,
        "t_over_T": cycle,
        "base_phase": float(np.mod(phase, 1.0)),
        "modified_fin_phase": modified_phase,
        "modified_minus_base_phase": relative_phase,
        "time": time,
        "flow_validity": validity.status,
        "flow_use_for_physics": validity.use_for_physics,
        "flow_validity_reason": validity.reason,
        "flow_validity_source": validity.source,
        "flow_clean_through_time": validity.clean_through_time,
        "flow_clean_through_t_over_T": (
            validity.clean_through_time / base_period
            if validity.clean_through_time is not None
            else np.nan
        ),
        "flow_artifact_onset_time": validity.artifact_onset_time,
        "flow_artifact_onset_t_over_T": (
            validity.artifact_onset_time / base_period
            if validity.artifact_onset_time is not None
            else np.nan
        ),
        "snapshot_stem": stem,
        "paraview_output_file": (
            str(root / "event_snapshots" / f"{stem}.png")
            if str(root) != "."
            else ""
        ),
    }
    for data_key, columns in SYNC_COLUMNS.items():
        frame = conditioned.get(case_id, {}).get(data_key, pd.DataFrame())
        for column in columns:
            row[column] = _periodic_interpolate(frame, cycle_index, phase, column)
    gait = (
        gait_samples[gait_samples["case_id"] == case_id]
        if "case_id" in gait_samples.columns
        else pd.DataFrame()
    )
    for column in GAIT_COLUMNS:
        row[column] = _periodic_interpolate(gait, cycle_index, phase, column)
    row.update(
        _match_frame(
            time,
            frames_by_case.get(case_id, []),
            fallback_time_scale=frame_time_scale,
        )
    )
    row["h5_match_within_half_cadence"] = bool(
        row["h5_time_mismatch_abs"] <= 0.5 * frame_time_scale + 1.0e-12
    )
    return row


def build_flow_event_manifest(
    config: dict[str, Any],
    conditioned: dict[str, dict[str, pd.DataFrame]],
    case_ids: list[str],
    *,
    base_period: float,
    gait_samples: pd.DataFrame | None = None,
    frames_by_case: dict[str, list[FrameInfo]] | None = None,
    paraview_roots: dict[str, Path] | None = None,
    representative_cycle: int | None = None,
    frame_time_scale: float = 0.01,
) -> pd.DataFrame:
    """Create phase-, response-, and beat-matched flow-field selections."""

    gait_samples = pd.DataFrame() if gait_samples is None else gait_samples.copy()
    frames_by_case = {} if frames_by_case is None else frames_by_case
    paraview_roots = {} if paraview_roots is None else paraview_roots
    if representative_cycle is None:
        representative_cycle = latest_shared_flow_cycle(
            config,
            conditioned,
            case_ids,
            base_period=base_period,
            gait_samples=gait_samples if not gait_samples.empty else None,
        )
    if representative_cycle is None:
        raise ValueError(
            "No complete cycle is shared by all requested cases and signals."
        )

    selections: list[dict[str, Any]] = []
    for case_id in case_ids:
        requests: list[tuple[str, str, str, str, int, float, str, str, float]] = []
        for phase in BASE_PHASES:
            event_id = f"base_phase_{int(round(4.0 * phase)):02d}_over_4"
            requests.append(
                (
                    "phase_matched",
                    event_id,
                    rf"$\phi_b={phase:g}$",
                    "Fixed base-gait phase shared by all cases.",
                    representative_cycle,
                    phase,
                    "phase",
                    "base_phase",
                    phase,
                )
            )

        for spec in RESPONSE_EVENTS:
            frame = conditioned.get(case_id, {}).get(spec.data_key, pd.DataFrame())
            phase, value = _event_phase(frame, representative_cycle, spec)
            if np.isfinite(phase):
                requests.append(
                    (
                        "response_matched",
                        spec.event_id,
                        spec.symbol,
                        spec.description,
                        representative_cycle,
                        phase,
                        spec.data_key,
                        spec.column,
                        value,
                    )
                )

        case_gait = (
            gait_samples[gait_samples["case_id"] == case_id]
            if "case_id" in gait_samples.columns
            else pd.DataFrame()
        )
        for spec in GAIT_EVENTS:
            phase, value = _event_phase(case_gait, representative_cycle, spec)
            if np.isfinite(phase):
                requests.append(
                    (
                        "gait_matched",
                        spec.event_id,
                        spec.symbol,
                        spec.description,
                        representative_cycle,
                        phase,
                        spec.data_key,
                        spec.column,
                        value,
                    )
                )

        for event_id, symbol, cycle_value, phase, description in _beat_event_rows(
            config,
            case_id,
            gait_samples,
        ):
            requests.append(
                (
                    "beat_matched",
                    event_id,
                    symbol,
                    description,
                    int(cycle_value),
                    phase,
                    "phase",
                    "modified_minus_base_phase",
                    _relative_phase(config, case_id, cycle_value + phase)[1],
                )
            )

        for request in requests:
            selections.append(
                _selection_row(
                    config,
                    conditioned,
                    gait_samples,
                    frames_by_case,
                    paraview_roots,
                    case_id=case_id,
                    match_type=request[0],
                    event_id=request[1],
                    event_symbol=request[2],
                    event_description=request[3],
                    cycle_index=request[4],
                    phase=request[5],
                    source_data_key=request[6],
                    source_column=request[7],
                    source_value=request[8],
                    base_period=base_period,
                    frame_time_scale=frame_time_scale,
                )
            )

    manifest = pd.DataFrame(selections)
    if manifest.empty:
        return manifest
    if manifest["selection_id"].duplicated().any():
        duplicates = manifest.loc[
            manifest["selection_id"].duplicated(keep=False), "selection_id"
        ].tolist()
        raise ValueError(f"Manifest contains duplicate selection IDs: {duplicates}")
    return manifest.reset_index(drop=True)


def discover_case_frames(
    config: dict[str, Any],
    case_ids: Iterable[str],
    *,
    h5_dirs: dict[str, Path] | None = None,
    pattern: str = "V*.H5",
    frame_time_scale: float = 0.01,
) -> tuple[dict[str, list[FrameInfo]], dict[str, str]]:
    """Discover H5 frames without loading any three-dimensional field."""

    h5_dirs = {} if h5_dirs is None else h5_dirs
    frames_by_case: dict[str, list[FrameInfo]] = {}
    data_dirs: dict[str, str] = {}
    for case_id in case_ids:
        candidates: list[tuple[Path, str]] = []
        if case_id in h5_dirs:
            candidates.append((Path(h5_dirs[case_id]), pattern))
        raw = get_raw_case_dir(config, case_id)
        configured = get_file_patterns(config, case_id).get("h5", "h5/V*.H5")
        configured_path = raw / configured
        candidates.append((configured_path.parent, configured_path.name))
        candidates.append((raw / "DATA", pattern))

        selected_dir, selected_pattern = candidates[0]
        for directory, candidate_pattern in candidates:
            if directory.exists() and any(directory.glob(candidate_pattern)):
                selected_dir, selected_pattern = directory, candidate_pattern
                break
        data_dirs[case_id] = str(selected_dir)
        if selected_dir.exists():
            frames_by_case[case_id] = discover_frames(
                selected_dir,
                pattern=selected_pattern,
                frame_time_scale=frame_time_scale,
            )
        else:
            frames_by_case[case_id] = []
    return frames_by_case, data_dirs


def remap_manifest_h5_frames(
    manifest: pd.DataFrame,
    frames_by_case: dict[str, list[FrameInfo]],
    *,
    frame_time_scale: float = 0.01,
) -> pd.DataFrame:
    """Replace provisional frame IDs using exact times from discovered H5 files."""

    if "case_id" not in manifest.columns or "time" not in manifest.columns:
        raise ValueError("Manifest remapping requires case_id and time columns.")
    remapped = manifest.copy()
    matches: list[dict[str, Any]] = []
    within_half_cadence: list[bool] = []
    for _, row in remapped.iterrows():
        case_id = str(row["case_id"])
        match = _match_frame(
            float(row["time"]),
            frames_by_case.get(case_id, []),
            fallback_time_scale=frame_time_scale,
        )
        matches.append(match)
        within_half_cadence.append(
            bool(
                match["h5_time_mismatch_abs"]
                <= 0.5 * frame_time_scale + 1.0e-12
            )
        )

    # Assign whole typed columns. A CSV column containing only empty H5 paths
    # is inferred by pandas as float64, so scalar string assignment would fail
    # on the cluster when the first real path is inserted.
    remapped["h5_frame_id"] = pd.Series(
        [match["h5_frame_id"] for match in matches],
        index=remapped.index,
        dtype="int64",
    )
    for column in [
        "h5_frame_time",
        "h5_time_mismatch",
        "h5_time_mismatch_abs",
    ]:
        remapped[column] = pd.Series(
            [match[column] for match in matches],
            index=remapped.index,
            dtype="float64",
        )
    for column in ["h5_match_status", "h5_file"]:
        remapped[column] = pd.Series(
            [match[column] for match in matches],
            index=remapped.index,
            dtype="object",
        )
    remapped["h5_match_within_half_cadence"] = pd.Series(
        within_half_cadence,
        index=remapped.index,
        dtype="bool",
    )
    return remapped


def write_flow_event_manifest(
    manifest: pd.DataFrame,
    output_dir: str | Path,
    *,
    study_id: str,
    representative_cycle: int,
    base_period: float,
    frame_time_scale: float,
    h5_data_dirs: dict[str, str],
) -> dict[str, Path]:
    """Write the manifest, compact selection audit, metadata, and usage note."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "flow_event_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    physics_ready = manifest[manifest["flow_use_for_physics"].astype(bool)].copy()
    withheld = manifest[~manifest["flow_use_for_physics"].astype(bool)].copy()
    physics_ready_path = output_dir / "flow_event_manifest_physics_ready.csv"
    withheld_path = output_dir / "flow_event_manifest_withheld.csv"
    physics_ready.to_csv(physics_ready_path, index=False)
    withheld.to_csv(withheld_path, index=False)

    audit = (
        manifest.groupby(
            ["case_id", "match_type", "flow_validity", "h5_match_status"],
            dropna=False,
        )
        .size()
        .rename("selection_count")
        .reset_index()
    )
    audit_path = output_dir / "flow_event_manifest_audit.csv"
    audit.to_csv(audit_path, index=False)

    metadata = {
        "study_id": study_id,
        "representative_cycle": int(representative_cycle),
        "base_period": float(base_period),
        "frame_time_scale": float(frame_time_scale),
        "h5_data_dirs": h5_data_dirs,
        "selection_count": int(len(manifest)),
        "physics_ready_selection_count": int(len(physics_ready)),
        "withheld_selection_count": int(len(withheld)),
        "flow_validity_counts": {
            str(status): int(count)
            for status, count in manifest["flow_validity"].value_counts().items()
        },
        "case_ids": list(dict.fromkeys(manifest["case_id"].astype(str))),
        "temporary_signal_filter_applied": False,
        "approved_case_windows_applied": True,
        "flow_field_validity_gate_applied": True,
    }
    metadata_path = output_dir / "flow_event_manifest_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    note_path = output_dir / "README.md"
    note_path.write_text(
        """# Flow event manifest

`flow_event_manifest.csv` is the common index for prescribed gait, reduced
vehicle/loading histories, HDF5 fields, and ParaView exports.

`flow_event_manifest_physics_ready.csv` contains only selections classified
`clean`. `flow_event_manifest_withheld.csv` retains transition and excluded
events for auditing; these rows must not be used as physical evidence.

Selection families:

- `phase_matched`: the same base phases, $0$, $1/4$, $1/2$, and $3/4$, in the
  latest complete representative cycle common to all requested cases.
- `response_matched`: case-specific extrema of maneuver force, yaw moment,
  yaw acceleration, yaw-rate excursion, and input power in that cycle.
- `gait_matched`: extrema of bilateral trailing-edge velocity activity and
  asymmetry, including a minimum-activity stroke-reversal proxy.
- `beat_matched`: frequency-case samples at relative fin phases $0$,
  $1/4$, $1/2$, and $3/4$ across the retained beat sequence.

The synchronized columns are interpolated on the common base-phase grid.
`source_value` is the value used to select a response/gait extremum; for the
cycle-centered yaw-rate event it is the excursion from that cycle's mean.
`cycle` and `t_over_T` are identical. The bilateral gait reductions use
`q_plus=(q_left+q_right)/2` and `q_minus=(q_left-q_right)/2`, with the same
half-sum/half-difference convention for `d_te` and `v_te`.

HDF5 statuses:

- `matched_h5_time`: nearest frame selected using its stored `T` value.
- `matched_frame_id_cadence`: a discovered frame was matched by filename ID
  because no stored time was available.
- `outside_h5_time_range`: the requested event precedes or follows the H5
  record and the nearest endpoint must not be used for analysis.
- `h5_time_gap`: the event lies inside the nominal record but no frame is
  available within half the configured output cadence.
- `predicted_from_cadence`: HDF5 files were unavailable on this machine; the
  frame ID is provisional and must be regenerated or audited where the case
  `DATA` directory is mounted.

Flow-field validity is independent of reduced-history plot approval:

- `clean`: approved for pressure, vortex, circulation, and wake analysis;
- `transition`: inside a conservative buffer before the observed artifact;
- `exclude`: at or after the observed artifact onset.

`flow_use_for_physics` is true only for `clean` rows. The default
representative cycle is the latest complete cycle that is clean in every case.

No temporary outlier filter is applied. Case-level approved plotting windows
are honored, including the currently retained frequency-modulation interval.
Use `selection_id` as the stable filename/key in Python and ParaView outputs.
""",
        encoding="utf-8",
    )
    return {
        "manifest": manifest_path,
        "physics_ready": physics_ready_path,
        "withheld": withheld_path,
        "audit": audit_path,
        "metadata": metadata_path,
        "readme": note_path,
    }


__all__ = [
    "BASE_PHASES",
    "BEAT_PHASES",
    "GAIT_EVENTS",
    "RESPONSE_EVENTS",
    "build_flow_event_manifest",
    "classify_flow_validity",
    "condition_manifest_bundles",
    "discover_case_frames",
    "latest_shared_cycle",
    "latest_shared_flow_cycle",
    "load_manifest_bundles",
    "load_or_compute_gait_samples",
    "remap_manifest_h5_frames",
    "write_flow_event_manifest",
]

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from stingray_pp.flow_event_manifest import (
    build_flow_event_manifest,
    classify_flow_validity,
    latest_shared_flow_cycle,
    load_or_compute_gait_samples,
    remap_manifest_h5_frames,
)
from stingray_pp.h5_diagnostics.io import FrameInfo


def _samples(column_values: dict[str, np.ndarray]) -> pd.DataFrame:
    phase = np.tile(np.array([0.125, 0.375, 0.625, 0.875]), 5)
    cycle_index = np.repeat(np.arange(5), 4)
    frame = pd.DataFrame(
        {
            "cycle_index": cycle_index,
            "cycle_center": cycle_index + 0.5,
            "phase": phase,
        }
    )
    for column, values in column_values.items():
        frame[column] = np.tile(np.asarray(values, dtype=float), 5)
    return frame


def _case_bundle(scale: float) -> dict[str, pd.DataFrame]:
    wave = scale * np.array([0.0, 2.0, -1.0, 1.0])
    return {
        "force_total": _samples(
            {
                "Fx": wave,
                "Fz": -wave,
                "thrust_total": np.maximum(wave, 0.0),
                "net_lateral_force_signed": wave,
                "lateral_maneuver_total": np.maximum(wave, 0.0),
            }
        ),
        "moment": _samples(
            {
                "My": -wave,
                "yaw_moment_signed": wave,
                "yaw_moment_maneuver": np.maximum(wave, 0.0),
            }
        ),
        "power_total": _samples(
            {
                "P_input": np.abs(wave) + 1.0,
                "P": wave,
                "Px": 0.5 * wave,
                "Pz": -0.25 * wave,
            }
        ),
        "kinematics": _samples(
            {
                "U_forward": wave,
                "U_lateral_maneuver": -wave,
                "A_forward": 2.0 * wave,
                "A_lateral_maneuver": -2.0 * wave,
                "yaw_rate_maneuver": wave,
                "yaw_angular_accel_maneuver": 3.0 * wave,
                "yaw_angle_maneuver": 0.1 * wave,
            }
        ),
    }


def _gait() -> pd.DataFrame:
    rows = []
    for case_id, scale in [("inline", 1.0), ("frequency", 2.0)]:
        for cycle_index in range(5):
            for index, phase in enumerate([0.125, 0.375, 0.625, 0.875]):
                wave = scale * np.array([0.0, 2.0, -1.0, 1.0])[index]
                row = {
                    "case_id": case_id,
                    "cycle_index": cycle_index,
                    "phase": phase,
                }
                for column in [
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
                ]:
                    row[column] = wave
                rows.append(row)
    return pd.DataFrame(rows)


def test_build_flow_event_manifest() -> None:
    config = {
        "cases_data": {
            "cases": {
                "inline": {
                    "short_label": "Inline",
                    "phase_analysis": {"frequency_ratio_to_base": 1.0},
                },
                "frequency": {
                    "short_label": "Frequency",
                    "phase_analysis": {"frequency_ratio_to_base": 1.2},
                    "flow_field_validity": {
                        "clean_through_time": 2.0,
                        "artifact_onset_time": 3.0,
                        "source": "synthetic test",
                        "reason": "Synthetic validity gate.",
                    },
                },
            }
        }
    }
    conditioned = {"inline": _case_bundle(1.0), "frequency": _case_bundle(2.0)}
    assert latest_shared_flow_cycle(
        config,
        conditioned,
        ["inline", "frequency"],
        base_period=1.0,
        gait_samples=_gait(),
    ) == 1
    assert classify_flow_validity(config, "frequency", 1.9).status == "clean"
    assert classify_flow_validity(config, "frequency", 2.5).status == "transition"
    assert classify_flow_validity(config, "frequency", 3.0).status == "exclude"
    frames = {
        case_id: [
            FrameInfo(Path(f"{case_id}_{index}.H5"), index, 0.1 * index)
            for index in range(61)
        ]
        for case_id in conditioned
    }
    manifest = build_flow_event_manifest(
        config,
        conditioned,
        ["inline", "frequency"],
        base_period=1.0,
        gait_samples=_gait(),
        frames_by_case=frames,
        representative_cycle=1,
        frame_time_scale=0.1,
    )

    assert manifest["selection_id"].is_unique
    assert set(manifest["match_type"]) == {
        "phase_matched",
        "response_matched",
        "gait_matched",
        "beat_matched",
    }
    assert len(manifest[manifest["match_type"] == "phase_matched"]) == 8
    assert len(manifest[manifest["match_type"] == "response_matched"]) == 14
    assert len(manifest[manifest["match_type"] == "gait_matched"]) == 8
    assert len(manifest[manifest["match_type"] == "beat_matched"]) == 4

    favorable = manifest[
        (manifest["case_id"] == "frequency")
        & (manifest["event_id"] == "favorable_yaw_moment")
    ].iloc[0]
    assert np.isclose(favorable["base_phase"], 0.375)
    assert np.isclose(favorable["source_value"], 4.0)
    assert favorable["h5_match_status"] == "matched_h5_time"
    assert favorable["h5_match_within_half_cadence"]
    assert favorable["flow_validity"] == "clean"
    assert favorable["flow_use_for_physics"]

    beat = manifest[
        (manifest["case_id"] == "frequency")
        & (manifest["event_id"] == "relative_phase_01_over_4")
    ].iloc[0]
    assert np.isclose(beat["modified_minus_base_phase"], 0.25)
    assert np.isclose(beat["modified_fin_phase"], np.mod(1.2 * beat["cycle"], 1.0))
    assert beat["flow_validity"] == "clean"

    transition = manifest[
        (manifest["case_id"] == "frequency")
        & (manifest["event_id"] == "relative_phase_02_over_4")
    ].iloc[0]
    assert transition["flow_validity"] == "transition"
    assert not transition["flow_use_for_physics"]

    beat_closure = manifest[
        (manifest["case_id"] == "frequency")
        & (manifest["event_id"] == "relative_phase_00_over_4")
    ].iloc[0]
    assert np.isclose(beat_closure["cycle"], 5.0)
    assert np.isclose(beat_closure["modified_minus_base_phase"], 0.0)
    assert beat_closure["flow_validity"] == "exclude"

    response_only = build_flow_event_manifest(
        config,
        conditioned,
        ["inline", "frequency"],
        base_period=1.0,
        gait_samples=None,
        frames_by_case=frames,
        representative_cycle=1,
        frame_time_scale=0.1,
    )
    assert set(response_only["match_type"]) == {
        "phase_matched",
        "response_matched",
    }
    assert response_only["q_te_plus"].isna().all()

    provisional = build_flow_event_manifest(
        config,
        conditioned,
        ["inline", "frequency"],
        base_period=1.0,
        gait_samples=_gait(),
        frames_by_case={},
        representative_cycle=1,
        frame_time_scale=0.1,
    )
    assert (provisional["h5_match_status"] == "predicted_from_cadence").all()
    with TemporaryDirectory() as directory:
        csv_path = Path(directory) / "manifest.csv"
        provisional.to_csv(csv_path, index=False)
        csv_round_trip = pd.read_csv(csv_path)
    assert csv_round_trip["h5_file"].dtype.kind == "f"
    remapped = remap_manifest_h5_frames(
        csv_round_trip,
        frames,
        frame_time_scale=0.1,
    )
    assert (remapped["h5_match_status"] == "matched_h5_time").all()
    assert remapped["h5_file"].str.endswith(".H5").all()
    assert remapped["h5_file"].dtype == object

    config["cases_data"]["cases"]["freq_v2"] = {
        "short_label": "Frequency v2",
        "phase_analysis": {"frequency_ratio_to_base": 1.2},
        "gait_driver_source_case": "frequency",
    }
    v2_conditioned = {"freq_v2": _case_bundle(2.1)}
    for data_key, values in v2_conditioned["freq_v2"].items():
        v2_conditioned["freq_v2"][data_key] = values[
            values["cycle_index"] < 4
        ].copy()
    with TemporaryDirectory() as directory:
        gait_path = Path(directory) / "gait.csv"
        _gait().to_csv(gait_path, index=False)
        v2_gait = load_or_compute_gait_samples(
            config,
            ["freq_v2"],
            v2_conditioned,
            base_period=1.0,
            gait_driver_csv=gait_path,
        )
    assert set(v2_gait["case_id"]) == {"freq_v2"}
    assert set(v2_gait["cycle_index"].astype(int)) == {0, 1, 2, 3}

    incomplete_frames = {
        "frequency": [
            FrameInfo(Path(f"late_{index}.H5"), index, 1.0 + 0.1 * index)
            for index in range(6)
        ]
    }
    one_early_event = provisional[
        provisional["case_id"] == "frequency"
    ].head(1).copy()
    one_early_event["time"] = 0.2
    incomplete = remap_manifest_h5_frames(
        one_early_event,
        incomplete_frames,
        frame_time_scale=0.1,
    )
    assert incomplete.iloc[0]["h5_match_status"] == "outside_h5_time_range"
    assert not incomplete.iloc[0]["h5_match_within_half_cadence"]

"""Compare saved rigid orientations with reported angular and linear motion."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


ROTATION_COLUMNS = [f"rotation_{i}{j}" for i in range(3) for j in range(3)]


def rotation_interval_rates(
    history: pd.DataFrame, *, window: tuple[float, float] = (.1, 1.3),
    interval: float = .01,
) -> pd.DataFrame:
    """Compute interval rotation vectors in lab axes without Euler derivatives.

    Q=R^T maps body to lab. log(Q_next Q_previous^T)/dt is the interval-average
    spatial rotation rate. It is compared with both possible frames of the
    reported omega; neither convention is silently assumed correct.
    """
    if interval <= 0 or window[1] <= window[0]:
        raise ValueError("Interval must be positive and window must increase.")
    required = ["time", *ROTATION_COLUMNS, "OMGx", "OMGy", "OMGz", "Ux", "Uy", "Uz",
                "pose_center_x", "pose_center_y", "pose_center_z"]
    work = history.loc[history.time.between(*window), required].copy()
    work = work.sort_values("time").drop_duplicates("time")
    if len(work) < 3:
        raise ValueError("At least three pose samples are required in the review window.")
    step = float(np.median(np.diff(work.time)))
    work = work.iloc[::max(1, int(round(interval / step)))]
    time = work.time.to_numpy()
    matrix = work[ROTATION_COLUMNS].to_numpy().reshape(-1, 3, 3)
    valid = np.isfinite(work.to_numpy()).all(axis=1)
    # Do not bridge missing-pose gaps or convert NaNs to projected rotations.
    pairs = valid[:-1] & valid[1:]
    starts = np.flatnonzero(pairs)
    if not len(starts):
        raise ValueError("No adjacent valid poses are available.")
    q0, q1 = matrix[starts].transpose(0, 2, 1), matrix[starts+1].transpose(0, 2, 1)
    dt = time[starts+1] - time[starts]
    geometric = Rotation.from_matrix(q1 @ q0.transpose(0, 2, 1)).as_rotvec() / dt[:, None]
    reported = work[["OMGx", "OMGy", "OMGz"]].to_numpy()
    lab_assumed = .5 * (reported[starts] + reported[starts+1])
    body_assumed = .5 * (
        np.einsum("nij,nj->ni", q0, reported[starts])
        + np.einsum("nij,nj->ni", q1, reported[starts+1])
    )
    centers = work[["pose_center_x", "pose_center_y", "pose_center_z"]].to_numpy()
    translation = (centers[starts+1] - centers[starts]) / dt[:, None]
    velocity = work[["Ux", "Uy", "Uz"]].to_numpy()
    reported_velocity = .5 * (velocity[starts] + velocity[starts+1])
    out = pd.DataFrame({"time_mid": .5 * (time[starts]+time[starts+1]), "interval_dt": dt})
    for prefix, array in (("omega_geometric", geometric), ("omega_reported_lab_assumed", lab_assumed),
                          ("omega_reported_body_rotated", body_assumed),
                          ("velocity_geometric", translation), ("velocity_reported", reported_velocity)):
        for index, axis in enumerate("xyz"):
            out[f"{prefix}_{axis}"] = array[:, index]
    return out


def vector_scale_fit(observed: np.ndarray, predictor: np.ndarray) -> dict[str, float]:
    """Fit one scalar gain with no intercept and report relative norm residuals."""
    observed = np.asarray(observed, dtype=float)
    predictor = np.asarray(predictor, dtype=float)
    energy = float(np.sum(predictor**2))
    scale = float(np.sum(observed * predictor) / energy) if energy > 1e-24 else np.nan
    norm = np.linalg.norm(observed)
    return {
        "scale": scale,
        "relative_residual": float(np.linalg.norm(observed - scale * predictor) / norm) if norm else np.nan,
        "unit_scale_relative_residual": float(np.linalg.norm(observed - predictor) / norm) if norm else np.nan,
        "triple_scale_relative_residual": float(np.linalg.norm(observed - 3 * predictor) / norm) if norm else np.nan,
    }


def rate_summary(rates: pd.DataFrame) -> dict[str, float]:
    values = lambda prefix: rates[[f"{prefix}_{axis}" for axis in "xyz"]].to_numpy()
    observed = values("omega_geometric")
    result = {"interval_count": len(rates)}
    for name, predictor in (("lab_assumed", values("omega_reported_lab_assumed")),
                            ("body_assumed", values("omega_reported_body_rotated"))):
        for key, value in vector_scale_fit(observed, predictor).items():
            result[f"omega_{name}_{key}"] = value
    for key, value in vector_scale_fit(values("velocity_geometric"), values("velocity_reported")).items():
        result[f"translation_{key}"] = value
    return result

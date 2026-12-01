"""MAC-grid velocity calculus and vortex diagnostics."""

from __future__ import annotations

import numpy as np


def _consecutive_difference(field: np.ndarray, coordinate: np.ndarray, axis: int) -> np.ndarray:
    difference = np.diff(field, axis=axis)
    shape = [1, 1, 1]
    shape[axis] = -1
    return difference / np.diff(np.asarray(coordinate, dtype=float)).reshape(shape)


def _consecutive_average(field: np.ndarray, axis: int) -> np.ndarray:
    left = [slice(None)] * field.ndim
    right = [slice(None)] * field.ndim
    left[axis] = slice(None, -1)
    right[axis] = slice(1, None)
    return 0.5 * (field[tuple(left)] + field[tuple(right)])


def mac_gradient_tensor_at_centers(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    x: np.ndarray,
    x_faces: np.ndarray,
    y: np.ndarray,
    y_lower_faces: np.ndarray,
    z: np.ndarray,
    z_lower_faces: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute all nine gradients directly from lower-face-indexed MAC data.

    Diagonal terms are exact face differences at cell centers. Off-diagonal
    terms are differenced at edges and averaged to centers. Incomplete outer
    stencils are NaN; callers should read a halo and retain the interior ROI.
    """
    nx, ny, nz = len(x), len(y), len(z)
    expected_u = (nx + 1, ny, nz)
    expected_vw = (nx, ny, nz)
    if u.shape != expected_u or v.shape != expected_vw or w.shape != expected_vw:
        raise ValueError(
            f"MAC shapes U={u.shape}, V={v.shape}, W={w.shape} do not match "
            f"expected {expected_u}, {expected_vw}, {expected_vw}."
        )

    def empty() -> np.ndarray:
        return np.full((nx, ny, nz), np.nan, dtype=float)

    gradient: dict[str, np.ndarray] = {}
    gradient["ux"] = _consecutive_difference(u, x_faces, axis=0)

    value = empty()
    value[:, : ny - 1, :] = _consecutive_difference(v, y_lower_faces, axis=1)
    gradient["vy"] = value

    value = empty()
    value[:, :, : nz - 1] = _consecutive_difference(w, z_lower_faces, axis=2)
    gradient["wz"] = value

    value = empty()
    value[:, 1 : ny - 1, :] = _consecutive_average(
        _consecutive_average(_consecutive_difference(u, y, axis=1), axis=0), axis=1
    )
    gradient["uy"] = value

    value = empty()
    value[:, :, 1 : nz - 1] = _consecutive_average(
        _consecutive_average(_consecutive_difference(u, z, axis=2), axis=0), axis=2
    )
    gradient["uz"] = value

    value = empty()
    value[1 : nx - 1, : ny - 1, :] = _consecutive_average(
        _consecutive_average(_consecutive_difference(v, x, axis=0), axis=0), axis=1
    )
    gradient["vx"] = value

    value = empty()
    value[:, : ny - 1, 1 : nz - 1] = _consecutive_average(
        _consecutive_average(_consecutive_difference(v, z, axis=2), axis=1), axis=2
    )
    gradient["vz"] = value

    value = empty()
    value[1 : nx - 1, :, : nz - 1] = _consecutive_average(
        _consecutive_average(_consecutive_difference(w, x, axis=0), axis=0), axis=2
    )
    gradient["wx"] = value

    value = empty()
    value[:, 1 : ny - 1, : nz - 1] = _consecutive_average(
        _consecutive_average(_consecutive_difference(w, y, axis=1), axis=1), axis=2
    )
    gradient["wy"] = value
    return gradient


def _middle_eigenvalue_symmetric_3x3(
    a00: np.ndarray,
    a11: np.ndarray,
    a22: np.ndarray,
    a01: np.ndarray,
    a02: np.ndarray,
    a12: np.ndarray,
) -> np.ndarray:
    trace_third = (a00 + a11 + a22) / 3.0
    off_diagonal_square = a01**2 + a02**2 + a12**2
    scale = np.sqrt(
        (
            (a00 - trace_third) ** 2
            + (a11 - trace_third) ** 2
            + (a22 - trace_third) ** 2
            + 2.0 * off_diagonal_square
        )
        / 6.0
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse_scale = np.where(scale > 0.0, 1.0 / scale, 0.0)
    b00 = (a00 - trace_third) * inverse_scale
    b11 = (a11 - trace_third) * inverse_scale
    b22 = (a22 - trace_third) * inverse_scale
    b01 = a01 * inverse_scale
    b02 = a02 * inverse_scale
    b12 = a12 * inverse_scale
    determinant = (
        b00 * (b11 * b22 - b12**2)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02)
    )
    phase = np.arccos(np.clip(0.5 * determinant, -1.0, 1.0)) / 3.0
    largest = trace_third + 2.0 * scale * np.cos(phase)
    smallest = trace_third + 2.0 * scale * np.cos(phase + 2.0 * np.pi / 3.0)
    return np.where(scale > 0.0, 3.0 * trace_third - largest - smallest, trace_third)


def lambda2_from_gradients(gradient: dict[str, np.ndarray]) -> np.ndarray:
    """Compute the Jeong-Hussain lambda_2 vortex criterion."""
    tensor = (
        (gradient["ux"], gradient["uy"], gradient["uz"]),
        (gradient["vx"], gradient["vy"], gradient["vz"]),
        (gradient["wx"], gradient["wy"], gradient["wz"]),
    )

    def entry(i: int, j: int) -> np.ndarray:
        return 0.5 * sum(
            tensor[i][k] * tensor[k][j] + tensor[k][i] * tensor[j][k]
            for k in range(3)
        )

    return _middle_eigenvalue_symmetric_3x3(
        entry(0, 0),
        entry(1, 1),
        entry(2, 2),
        entry(0, 1),
        entry(0, 2),
        entry(1, 2),
    )


def centered_velocity(
    u: np.ndarray, v: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate MAC faces to cell centers while retaining invalid boundaries."""
    uc = 0.5 * (u[:-1, :, :] + u[1:, :, :])
    vc = np.full(v.shape, np.nan, dtype=float)
    wc = np.full(w.shape, np.nan, dtype=float)
    vc[:, :-1, :] = 0.5 * (v[:, :-1, :] + v[:, 1:, :])
    wc[:, :, :-1] = 0.5 * (w[:, :, :-1] + w[:, :, 1:])
    return uc, vc, wc


def compute_mac_fields(
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    x: np.ndarray,
    x_faces: np.ndarray,
    y: np.ndarray,
    y_lower_faces: np.ndarray,
    z: np.ndarray,
    z_lower_faces: np.ndarray,
) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
    """Return centered velocity, gradient invariants, Q, lambda_2, and vorticity."""
    gradient = mac_gradient_tensor_at_centers(
        u,
        v,
        w,
        x,
        x_faces,
        y,
        y_lower_faces,
        z,
        z_lower_faces,
    )
    omega_x = gradient["wy"] - gradient["vz"]
    omega_y = gradient["uz"] - gradient["wx"]
    omega_z = gradient["vx"] - gradient["uy"]
    divergence = gradient["ux"] + gradient["vy"] + gradient["wz"]
    q_criterion = -0.5 * (
        gradient["ux"] ** 2
        + gradient["vy"] ** 2
        + gradient["wz"] ** 2
        + 2.0
        * (
            gradient["uy"] * gradient["vx"]
            + gradient["uz"] * gradient["wx"]
            + gradient["vz"] * gradient["wy"]
        )
    )
    lambda2 = lambda2_from_gradients(gradient)
    uc, vc, wc = centered_velocity(u, v, w)
    speed = np.sqrt(uc**2 + vc**2 + wc**2)
    omega_magnitude = np.sqrt(omega_x**2 + omega_y**2 + omega_z**2)

    gradient_square = sum(component**2 for component in gradient.values())
    strain_square = (
        gradient["ux"] ** 2
        + gradient["vy"] ** 2
        + gradient["wz"] ** 2
        + 0.5
        * (
            (gradient["uy"] + gradient["vx"]) ** 2
            + (gradient["uz"] + gradient["wx"]) ** 2
            + (gradient["vz"] + gradient["wy"]) ** 2
        )
    )
    rotation_square = 0.5 * omega_magnitude**2
    return {
        "u": uc,
        "v": vc,
        "w": wc,
        "speed": speed,
        "gradient": gradient,
        "gradient_magnitude": np.sqrt(gradient_square),
        "strain_magnitude": np.sqrt(2.0 * strain_square),
        "rotation_magnitude": np.sqrt(2.0 * rotation_square),
        "omega_x": omega_x,
        "omega_y": omega_y,
        "omega_z": omega_z,
        "omega_magnitude": omega_magnitude,
        "divergence": divergence,
        "q": q_criterion,
        "lambda2": lambda2,
    }


def pressure_gradient_magnitude(
    pressure: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> np.ndarray:
    gradients = np.gradient(pressure, x, y, z, edge_order=2)
    return np.sqrt(sum(component**2 for component in gradients))

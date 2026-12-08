"""Analytic checks for resolution-screen stress and time integration."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("setup_audit", Path(__file__).parents[1] / "scripts/audit_simulation_setup.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_couette_traction_and_rotation_invariance():
    g = np.zeros((1, 3, 3))
    g[0, 0, 1] = 4
    n = np.array([[0., 1., 0.]])
    np.testing.assert_allclose(audit.tangential_traction(g, n, .1), [[.4, 0, 0]])
    a = .7
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rotated_g = np.einsum("ij,njk,lk->nil", r, g, r)
    np.testing.assert_allclose(audit.tangential_traction(rotated_g, n @ r.T, .1), audit.tangential_traction(g,n,.1) @ r.T, atol=1e-15)


def test_rigid_rotation_has_no_viscous_shear():
    g = np.array([[[0., -3, 2], [3, 0, -1], [-2, 1, 0]]])
    np.testing.assert_allclose(audit.tangential_traction(g, np.array([[1., 0, 0]]), .1), 0)


def test_time_weighting_exact_boundaries_and_no_extrapolation():
    t = np.array([.1, .11, .12, .8, 1.])
    assert np.isclose(audit.time_average(t, 2*t, .2, .9), 1.1)
    assert np.isnan(audit.time_average(t, 2*t, 0, 1))

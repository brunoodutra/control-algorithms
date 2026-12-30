"""Tests of control_algorithms.dmc."""

from __future__ import annotations

import numpy as np
import pytest

from control_algorithms.dmc import DynamicMatrixControl, dynamic_matrix, step_coefficients
from control_algorithms.lqr import incremental_model
from control_algorithms.mpc import ConstrainedMpc, StateSpaceMpc, prediction_matrices
from control_algorithms.plants import wood_berry_column

A = np.array([[0.7, 0.1], [0.0, 0.5]])
B = np.array([[1.0], [0.4]])
C = np.array([[0.3, 1.0]])


def test_coefficients_and_dynamic_matrix_match_the_incremental_model() -> None:
    plant = wood_berry_column().to_state_space(1.0)
    s = step_coefficients(plant.A, plant.B, plant.C, 200)
    a, b = incremental_model(plant.A, plant.B, plant.C)
    n = plant.A.shape[0]
    _, phi = prediction_matrices(a, b, np.hstack([np.zeros((2, n)), np.eye(2)]), 30, 6)
    np.testing.assert_allclose(dynamic_matrix(s, 30, 6), phi, atol=1e-10)
    np.testing.assert_allclose(s[-1], wood_berry_column().dc_gain, rtol=1e-3)


@pytest.mark.parametrize("limits", [{}, dict(u_max=0.45, du_min=-0.1, du_max=0.1, y_max=1.05)])
def test_dmc_is_state_space_mpc_on_the_model_state_plus_a_bias(limits: dict) -> None:
    s = step_coefficients(A, B, C, 120)
    dmc = DynamicMatrixControl(s, 15, 4, 1.0, 0.5, **limits)
    mpc = ConstrainedMpc(A, B, C, 15, 4, 1.0, 0.5, **limits)
    x = np.zeros(2)                                              # plant and model are the same; the load is at the output
    x_model, x_prev = np.zeros(2), np.zeros(2)
    for k in range(150):
        y = (C @ x)[0] + 0.3 * (k >= 60)
        r = float(k >= 5)
        u = dmc.step(y, r)
        u_ss = mpc._step_incremental(np.concatenate([x_model - x_prev, [y]]), r)
        np.testing.assert_allclose(u, u_ss, atol=1e-6)
        x_prev = x_model
        x_model = A @ x_model + B @ u
        x = A @ x + B @ u
    assert abs((C @ x)[0] + 0.3 - 1.0) < 1e-3


def test_no_offset_with_model_error_and_input_load() -> None:
    dmc = DynamicMatrixControl(1.3 * step_coefficients(A, B, C, 60), 15, 3, 1.0, 1.0)
    x = np.zeros(2)
    for _ in range(300):
        x = A @ x + B @ (dmc.step(C @ x, 1.0) + 0.2)
    np.testing.assert_allclose(C @ x, 1.0, atol=1e-8)


def test_measured_disturbance_is_cancelled_when_the_plant_allows_it() -> None:
    # the disturbance enters like the input, one sample later: perfect cancellation is possible
    s = step_coefficients(A, B, C, 80)
    s_d = np.concatenate([np.zeros((1, 1, 1)), s[:-1]])
    dmc = DynamicMatrixControl(s, 10, 10, 1.0, 1e-9, s_disturbance=s_d)
    x, d_old = np.zeros(2), 0.0
    for k in range(60):
        d = float(k >= 20)
        u = dmc.step(C @ x, 0.0, d)
        x = A @ x + B @ (u + d_old)
        d_old = d
        assert abs((C @ x)[0]) < 1e-5


def test_input_limits_hold_and_start_inside_the_range() -> None:
    dmc = DynamicMatrixControl(step_coefficients(A, B, C, 60), 15, 3, 1.0, 0.01, u_min=0.1, u_max=0.3, du_min=-0.05, du_max=0.05)
    x, u_old = np.zeros(2), 0.1
    for _ in range(40):
        u = dmc.step(C @ x, 1.0)
        assert 0.1 <= u[0] <= 0.3 and abs(u[0] - u_old) <= 0.05 + 1e-12
        x, u_old = A @ x + B @ u, u[0]
    assert u[0] == pytest.approx(0.3, abs=1e-4)
    with pytest.raises(ValueError):
        dmc.reset(u0=0.0)


def test_reset_starts_at_rest() -> None:
    dmc = DynamicMatrixControl(step_coefficients(A, B, C, 60), 15, 3, 1.0, 0.1)
    dmc.step(3.0, 1.0)
    dmc.reset(y0=2.0, u0=0.7)
    np.testing.assert_allclose(dmc.step(2.0, 2.0), 0.7)


def test_truncation_is_reported_and_bad_arguments_are_rejected() -> None:
    s = step_coefficients(A, B, C, 60)
    assert DynamicMatrixControl(s, 10, 2, 1.0, 0.1).truncation < 1e-8
    assert DynamicMatrixControl(s[:5], 5, 2, 1.0, 0.1).truncation > 0.05
    with pytest.raises(ValueError, match="horizons"):
        DynamicMatrixControl(s[:5], 10, 2, 1.0, 0.1)
    with pytest.raises(ValueError, match="determined"):
        DynamicMatrixControl(np.concatenate([np.zeros(8), np.ones(20)]), 8, 2, 1.0, 0.0)
    with pytest.raises(ValueError, match="s_disturbance"):
        DynamicMatrixControl(s, 10, 2, 1.0, 0.1, s_disturbance=np.ones(5))
    with pytest.raises(ValueError):
        DynamicMatrixControl(s, 10, 2, 1.0, 0.1).step([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        DynamicMatrixControl(s, 10, 2, 1.0, 0.1).step(1.0, 0.0, 2.0)


def test_unconstrained_gain_matches_state_space_design() -> None:
    dmc = DynamicMatrixControl(step_coefficients(A, B, C, 40), 12, 3, 2.0, 0.3)
    np.testing.assert_allclose(dmc.gain, StateSpaceMpc.design(A, B, C, 12, 3, 2.0, 0.3).k_ref, atol=1e-12)

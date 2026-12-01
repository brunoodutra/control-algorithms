"""Tests for :mod:`control_algorithms.identification`.

One section per technique; each replicates the Section 6 verification of the
corresponding notebook in ``notebooks/identification``.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.signal as sig

from control_algorithms import identification as ident
from control_algorithms.plants import electronic_board_mimo, servo_motor_raj
from control_algorithms.utils import (
    d2c_zoh_tf,
    prbs,
    random_binary,
    simulate_difference_equation,
    simulate_state_space,
    ss_to_tf,
    white_noise,
)


# ===========================================================================
# 1. Batch least squares -- ARX, FIR, MISO and MIMO ARX  (replicates least_squares.ipynb Section 6)
# ===========================================================================
LS_TOL = 1e-10


def test_ls_regressor_structure() -> None:
    y = 10.0 * np.arange(1, 7)
    u = np.arange(1.0, 7.0)
    Phi, Y = ident.arx_regressor(y, u, 2, 2, 1)
    assert Phi.shape == (6, 4)
    np.testing.assert_array_equal(Phi[2], [-20.0, -10.0, 2.0, 1.0])
    np.testing.assert_array_equal(Y, y)
    Phi_t, Y_t = ident.arx_regressor(y, u, 2, 2, 1, zero_initial=False)
    assert Phi_t.shape == (4, 4)
    np.testing.assert_array_equal(Y_t, y[2:])


def test_ls_siso_exact_recovery() -> None:
    plant = servo_motor_raj()
    u = prbs(400, np.random.default_rng(123), n_bits=9, hold=2)
    y = simulate_difference_equation(plant.a, plant.b, u, nk=1)
    theta_true = np.r_[plant.a[1:], plant.b]
    for zero_initial in (True, False):
        theta = ident.arx_least_squares(y, u, 2, 2, 1, zero_initial=zero_initial)
        assert np.max(np.abs(theta - theta_true)) < LS_TOL


def test_ls_miso_exact_recovery() -> None:
    board = electronic_board_mimo(1)
    rng = np.random.default_rng(31)
    U = np.column_stack([prbs(1500, rng, 9, 3), random_binary(1500, rng, high=1.0, low=-1.0, p_low=0.5)])
    C1 = board.C[:1]
    y, _ = simulate_state_space(board.A, board.B, C1, np.zeros((1, 2)), U)
    den = np.real(np.poly(np.linalg.eigvals(board.A)))
    nums = [ss_to_tf(board.A, board.B[:, j : j + 1], C1, np.zeros((1, 1)))[0][1:] for j in range(2)]
    theta = ident.arx_least_squares(y[:, 0], U, 4, 4, 1)
    assert np.max(np.abs(theta - np.r_[den[1:], nums[0], nums[1]])) < LS_TOL


def test_ls_mimo_exact_recovery_full_order() -> None:
    board = electronic_board_mimo(1)
    rng = np.random.default_rng(7)
    U = np.column_stack([prbs(1500, rng, 9, 5), prbs(1500, rng, 10, 5)])
    Y, _ = simulate_state_space(board.A, board.B, board.C, board.D, U)
    a, b = ident.mimo_arx_least_squares(Y, U, 4, 5, 0)
    den = np.real(np.poly(np.linalg.eigvals(board.A)))
    for i in range(2):
        assert np.max(np.abs(a[i] - den)) < LS_TOL
        for j in range(2):
            num, _ = ss_to_tf(board.A, board.B[:, j : j + 1], board.C[i : i + 1], board.D[i : i + 1, j : j + 1])
            assert np.max(np.abs(b[i, j] - num)) < LS_TOL


def test_ls_mimo_matches_joint_problem() -> None:
    board = electronic_board_mimo(1)
    rng = np.random.default_rng(8)
    U = np.column_stack([prbs(800, rng, 9, 5), prbs(800, rng, 10, 5)])
    Y, _ = simulate_state_space(board.A, board.B, board.C, board.D, U)
    Y = Y + 1e-3 * rng.standard_normal(Y.shape)
    a, b = ident.mimo_arx_least_squares(Y, U, 2, 2, 1)
    for i in range(2):
        theta_i = ident.arx_least_squares(Y[:, i], U, 2, 2, 1)
        np.testing.assert_allclose(np.r_[a[i, 1:], b[i].ravel()], theta_i, atol=1e-12)


def test_ls_fir_closed_form_teste_fir() -> None:
    u = np.array([0, 1, -1, 1, 1, 1, -1, -1, 0, 0, 0], dtype=float)
    y = np.array([0, 1.1, -0.2, 0.1, 0.9, 1, 0.1, -1.1, -0.8, -0.1, 0])
    b = ident.fir_least_squares(y, u, nb=2, nk=0)
    assert np.max(np.abs(b - np.array([4.3 / 7.0, 3.6 / 7.0]))) < 1e-12


def test_ls_fir_exact_recovery() -> None:
    u = prbs(400, np.random.default_rng(123), n_bits=9, hold=2)
    b_true = np.array([0.5, 0.3, -0.2, 0.1])
    Phi, _ = ident.arx_regressor(np.zeros(400), u, 0, 4, 0)
    b = ident.fir_least_squares(Phi @ b_true, u, nb=4)
    assert np.max(np.abs(b - b_true)) < LS_TOL


def test_ls_predict_against_scipy() -> None:
    plant = servo_motor_raj()
    rng = np.random.default_rng(2024)
    u = prbs(1000, rng, 9, 4, 0.0, 1.8)
    y = simulate_difference_equation(plant.a, plant.b, u, nk=1, e=white_noise(1000, rng, variance=1e-4))
    theta = ident.arx_least_squares(y, u, 2, 2, 1)
    theta_ref, *_ = np.linalg.lstsq(*ident.arx_regressor(y, u, 2, 2, 1), rcond=None)
    assert np.max(np.abs(theta - theta_ref)) < 1e-10
    a, (b,) = ident.arx_split_theta(theta, 2, 2)
    y_free = ident.arx_predict(theta, None, u, 2, 2, 1, mode="free_run")
    y_ref = sig.lfilter(np.r_[0.0, b], a, u)
    assert np.max(np.abs(y_free - y_ref)) < 1e-9
    y_one = ident.arx_predict(theta, y, u, 2, 2, 1, mode="one_step")
    Phi, _ = ident.arx_regressor(y, u, 2, 2, 1)
    np.testing.assert_allclose(y_one, Phi @ theta, atol=1e-14)
    # residuals orthogonal to regressors
    assert np.max(np.abs(Phi.T @ (y - y_one))) < 1e-8


def test_ls_covariance_and_d2c_round_trip() -> None:
    plant = servo_motor_raj()
    rng = np.random.default_rng(1)
    u = prbs(1000, rng, 9, 4)
    y = simulate_difference_equation(plant.a, plant.b, u, nk=1, e=white_noise(1000, rng, variance=1e-4))
    Phi, Y = ident.arx_regressor(y, u, 2, 2, 1)
    theta = ident.arx_least_squares(y, u, 2, 2, 1)
    sigma2, cov = ident.ls_parameter_covariance(Phi, Y, theta)
    assert abs(np.sqrt(sigma2) - 0.01) < 1e-3
    assert cov.shape == (4, 4) and np.all(np.linalg.eigvalsh(cov) > 0)
    a, (b,) = ident.arx_split_theta(theta, 2, 2)
    num_c, den_c = d2c_zoh_tf(np.r_[0.0, b], a, plant.ts)
    num_d, den_d, _ = sig.cont2discrete((num_c, den_c), plant.ts, method="zoh")
    assert np.max(np.abs(np.ravel(num_d)[-3:] - np.r_[0.0, b])) < 1e-10
    assert np.max(np.abs(den_d - a)) < 1e-10


def test_ls_rank_deficient_raises() -> None:
    u = np.ones(200)
    y = simulate_difference_equation(servo_motor_raj().a, servo_motor_raj().b, u, nk=1)
    with pytest.raises(np.linalg.LinAlgError):
        ident.arx_least_squares(y, np.zeros(200), 2, 2, 1)

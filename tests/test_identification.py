"""Tests for :mod:`control_algorithms.identification`.

One section per technique; each replicates the Section 6 verification of the
corresponding notebook in ``notebooks/identification``.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg
import scipy.signal as sig

from control_algorithms import identification as ident
from control_algorithms.plants import electronic_board_mimo, servo_motor_raj
from control_algorithms.utils import (
    d2c_zoh_tf,
    prbs,
    random_binary,
    simulate_difference_equation,
    simulate_miso_difference_equation,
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


# ===========================================================================
# 2. Recursive least squares with exponential forgetting  (replicates recursive_least_squares.ipynb Section 6)
# ===========================================================================
RLS_B2 = np.array([0.010, 0.006])


def _rls_data(noise: bool, n: int = 1500, seed: int = 2024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    plant = servo_motor_raj()
    rng = np.random.default_rng(seed)
    u = np.column_stack([prbs(n, rng, n_bits=9, hold=5), prbs(n, rng, n_bits=10, hold=7)])
    e = white_noise(n, rng, variance=1e-4) if noise else None
    y = simulate_miso_difference_equation(plant.a, [plant.b, RLS_B2], u, nk=[1, 1], e=e)
    theta_true = np.concatenate([plant.a[1:], plant.b, RLS_B2])
    return y, u, theta_true


def _rls_phi_matrix(y: np.ndarray, u: np.ndarray, ny: int, nu: list[int]) -> np.ndarray:
    def lag(x: np.ndarray, i: int) -> np.ndarray:
        return np.concatenate([np.zeros(i), x[:-i]])

    cols = [-lag(y, i) for i in range(1, ny + 1)]
    for j, nuj in enumerate(nu):
        cols += [lag(u[:, j], i) for i in range(1, nuj + 1)]
    return np.column_stack(cols)


def test_rls_noise_free_exact_recovery() -> None:
    y, u, theta_true = _rls_data(noise=False)
    theta, _, _ = ident.rls_forgetting(y, u, 2, 2, lam=0.98)
    assert np.max(np.abs(theta - theta_true)) < 1e-10


@pytest.mark.parametrize("lam", [1.0, 0.98, 0.9])
def test_rls_equals_regularised_weighted_batch_ls(lam: float) -> None:
    y, u, _ = _rls_data(noise=True)
    p0, theta0 = 1000.0, 0.1
    theta_rls, P_rls, traj = ident.rls_forgetting(y, u, 2, [2, 2], lam=lam, p0=p0, theta0=theta0)
    Phi = _rls_phi_matrix(y, u, 2, [2, 2])
    n = Phi.shape[1]
    for t in (5, 100, 700, len(y) - 1):
        m = t + 1
        w = lam ** np.arange(m - 1, -1, -1)
        R = Phi[:m].T @ (w[:, None] * Phi[:m]) + lam**m * np.eye(n) / p0
        f = Phi[:m].T @ (w * y[:m]) + lam**m * np.full(n, theta0) / p0
        th_b = scipy.linalg.solve(R, f, assume_a="pos")
        assert np.max(np.abs(traj[t] - th_b)) / np.max(np.abs(th_b)) < 1e-9
    P_b = np.linalg.inv(R)
    assert np.max(np.abs(P_rls - P_b)) / np.max(np.abs(P_b)) < 1e-9
    assert np.allclose(theta_rls, traj[-1])


def test_rls_siso_script_configuration_with_k_start() -> None:
    plant = servo_motor_raj()
    rng = np.random.default_rng(3)
    u = prbs(800, rng, hold=5)
    y = simulate_difference_equation(plant.a, plant.b, u, e=white_noise(800, rng, variance=1e-4))
    lam, k0 = 0.9, 2
    theta, _, traj = ident.rls_forgetting(y, u, 2, 2, lam=lam, theta0=0.0, k_start=k0)
    assert np.all(traj[:k0] == 0.0)
    Phi = _rls_phi_matrix(y, u.reshape(-1, 1), 2, [2])[k0:]
    m = len(Phi)
    w = lam ** np.arange(m - 1, -1, -1)
    R = Phi.T @ (w[:, None] * Phi) + lam**m * np.eye(4) / 1000.0
    th_b = scipy.linalg.solve(R, Phi.T @ (w * y[k0:]))
    assert np.max(np.abs(theta - th_b)) / np.max(np.abs(th_b)) < 1e-9


@pytest.mark.parametrize("p0", [1e1, 1e3, 1e5])
def test_rls_p0_bias_matches_closed_form(p0: float) -> None:
    y, u, _ = _rls_data(noise=True)
    theta0 = np.full(6, 0.1)
    theta_rls, _, _ = ident.rls_forgetting(y, u, 2, 2, lam=1.0, p0=p0, theta0=theta0)
    Phi = _rls_phi_matrix(y, u, 2, [2, 2])
    theta_ls = scipy.linalg.lstsq(Phi, y)[0]
    pred = np.linalg.solve(Phi.T @ Phi + np.eye(6) / p0, (theta0 - theta_ls) / p0)
    meas = theta_rls - theta_ls
    assert np.max(np.abs(meas - pred)) / np.max(np.abs(pred)) < 1e-8


def test_rls_update_matches_information_form() -> None:
    rng = np.random.default_rng(0)
    n, lam = 4, 0.95
    M = rng.standard_normal((n, n))
    P = M @ M.T + np.eye(n)
    theta, phi, y = rng.standard_normal(n), rng.standard_normal(n), 0.7
    th_new, P_new, eps = ident.rls_update(theta, P, phi, y, lam)
    R_new = lam * np.linalg.inv(P) + np.outer(phi, phi)
    np.testing.assert_allclose(P_new, np.linalg.inv(R_new), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(th_new, np.linalg.solve(R_new, lam * np.linalg.inv(P) @ theta + phi * y), atol=1e-12)
    assert eps == pytest.approx(y - phi @ theta)


def test_rls_zero_padded_regressor_and_validation() -> None:
    y = np.arange(1.0, 7.0)
    u = np.column_stack([10 * y, 100 * y])
    assert np.array_equal(ident._rls_regressor(y, u, 0, 2, [2, 2]), np.zeros(6))
    assert np.array_equal(ident._rls_regressor(y, u, 1, 2, [2, 2]), [-1, 0, 10, 0, 100, 0])
    with pytest.raises(ValueError):
        ident.rls_forgetting(y, u, 2, 2, lam=1.2)
    with pytest.raises(ValueError):
        ident.rls_forgetting(y, u, 2, [2], lam=1.0)
    with pytest.raises(ValueError):
        ident.rls_update(np.zeros(2), np.eye(2), np.ones(2), 0.0, lam=0.0)

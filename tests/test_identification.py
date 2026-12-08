"""Tests for :mod:`control_algorithms.identification`.

One section per technique; each replicates the Section 6 verification of the
corresponding notebook in ``notebooks/identification``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from math import comb

import control
import numpy as np
import pytest
import scipy.linalg
import scipy.signal
import scipy.signal as sig
import scipy.stats
from scipy import signal
from scipy.linalg import solve_discrete_are
from scipy.signal import dlsim, lfilter

from control_algorithms import identification as ident
from control_algorithms.plants import (
    StateSpacePlant,
    TransferFunctionPlant,
    armax_pulse_test_plant,
    cstr_narx_input,
    drone_altitude,
    electronic_board_mimo,
    fopdt_test_plant,
    laguerre_demo_plant,
    servo_motor_raj,
    servo_motor_rajg,
    simulate_cstr,
    wood_berry_column,
)
from control_algorithms.utils import (
    autocorrelation,
    d2c_zoh_tf,
    prbs,
    random_binary,
    simulate_difference_equation,
    simulate_miso_difference_equation,
    simulate_state_space,
    ss_to_tf,
    step_response_continuous,
    white_noise,
)


# ===========================================================================
# 1. Batch least squares -- ARX, FIR, MISO and MIMO ARX  (replicates least_squares.ipynb Section 6)
# ===========================================================================
LS_TOL = 1e-10


def test_ls_regressor_structure() -> None:
    y = 10.0 * np.arange(1, 7)
    u = np.arange(1.0, 7.0)
    Phi, Y = ident.arx_regressor(y, u, 2, 2, 1, zero_initial=True)
    assert Phi.shape == (6, 4)
    np.testing.assert_array_equal(Phi[2], [-20.0, -10.0, 2.0, 1.0])
    np.testing.assert_array_equal(Y, y)
    # default: only rows whose regressors lie inside the record (N - n rows)
    Phi_t, Y_t = ident.arx_regressor(y, u, 2, 2, 1)
    assert Phi_t.shape == (4, 4)
    np.testing.assert_array_equal(Phi_t, Phi[2:])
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


def test_ls_fir_closed_form_worked_example() -> None:
    u = np.array([0, 1, -1, 1, 1, 1, -1, -1, 0, 0, 0], dtype=float)
    y = np.array([0, 1.1, -0.2, 0.1, 0.9, 1, 0.1, -1.1, -0.8, -0.1, 0])
    b = ident.fir_least_squares(y, u, nb=2, nk=0)
    assert np.max(np.abs(b - np.array([4.3 / 7.0, 3.6 / 7.0]))) < 1e-12


def test_ls_fir_exact_recovery() -> None:
    u = prbs(400, np.random.default_rng(123), n_bits=9, hold=2)
    b_true = np.array([0.5, 0.3, -0.2, 0.1])
    Phi, _ = ident.arx_regressor(np.zeros(400), u, 0, 4, 0, zero_initial=True)
    b = ident.fir_least_squares(Phi @ b_true, u, nb=4, nk=0)
    assert np.max(np.abs(b - b_true)) < LS_TOL
    # default delay nk = 1: y(k) = sum b_i u(k - 1 - i)
    Phi1, _ = ident.arx_regressor(np.zeros(400), u, 0, 4, 1, zero_initial=True)
    b1 = ident.fir_least_squares(Phi1 @ b_true, u, nb=4)
    assert np.max(np.abs(b1 - b_true)) < LS_TOL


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
    Phi, _ = ident.arx_regressor(y, u, 2, 2, 1, zero_initial=True)
    np.testing.assert_allclose(y_one, Phi @ theta, atol=1e-14)
    # residuals orthogonal to the regressors of the fitted rows (k >= 2)
    assert np.max(np.abs(Phi[2:].T @ (y[2:] - y_one[2:]))) < 1e-8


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


def test_rls_siso_configuration_with_k_start() -> None:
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


# ===========================================================================
# 3. Extended recursive least squares for ARMAX models  (replicates extended_rls_armax.ipynb Section 6)
# ===========================================================================
def _erls_true_theta(plant: TransferFunctionPlant) -> np.ndarray:
    return np.concatenate([plant.a[1:], plant.b, plant.c[1:]])


def _erls_arx_ols(y: np.ndarray, u: np.ndarray, k0: int = 4) -> tuple[np.ndarray, np.ndarray]:
    phi = np.column_stack([-y[k0 - 1 : -1], -y[k0 - 2 : -2], u[k0 - 1 : -1], u[k0 - 2 : -2]])
    theta, *_ = np.linalg.lstsq(phi, y[k0:], rcond=None)
    return theta, y[k0:] - phi @ theta


def _erls_ljung_box_pvalue(x: np.ndarray, m: int) -> float:
    n = x.size
    r = autocorrelation(x, m)[1:]
    q = n * (n + 2) * np.sum(r**2 / (n - np.arange(1, m + 1)))
    return float(scipy.stats.chi2.sf(q, m))


@pytest.fixture(scope="module")
def erls_noisy_data() -> tuple[np.ndarray, np.ndarray]:
    plant = servo_motor_rajg()
    rng = np.random.default_rng(2024)
    u = prbs(3000, rng, n_bits=9)
    e = white_noise(3000, rng, variance=0.01**2)
    return plant.simulate(u, e), u


def test_erls_noise_free_exact_recovery() -> None:
    plant = servo_motor_rajg()
    rng = np.random.default_rng(11)
    u = prbs(2000, rng, n_bits=9)
    y = plant.simulate(u)
    res = ident.extended_rls_armax(y, u, forgetting=0.99, p0=1e6, start=4)
    assert np.max(np.abs(res.theta[:4] - _erls_true_theta(plant)[:4])) < 1e-10
    assert np.allclose(res.a, np.concatenate(([1.0], res.theta[:2])))
    assert np.allclose(res.c, np.concatenate(([1.0], res.theta[4:])))


@pytest.mark.parametrize("lam", [1.0, 0.995])
def test_erls_batch_equivalence(erls_noisy_data: tuple[np.ndarray, np.ndarray], lam: float) -> None:
    y, u = erls_noisy_data
    k0, n, p0 = 4, y.size, 1000.0
    res = ident.extended_rls_armax(y, u, forgetting=lam, p0=p0, start=k0)
    w = res.posterior_residual
    ks = np.arange(k0, n)
    phi = np.column_stack([-y[ks - 1], -y[ks - 2], u[ks - 1], u[ks - 2], w[ks - 1], w[ks - 2]])
    weights = lam ** (n - 1 - ks)
    info = lam ** (n - k0) * np.eye(6) / p0 + phi.T @ (weights[:, None] * phi)
    theta_batch = scipy.linalg.solve(info, phi.T @ (weights * y[ks]), assume_a="pos")
    assert np.max(np.abs(res.theta - theta_batch)) / np.max(np.abs(theta_batch)) < 1e-10
    # a-priori / a-posteriori bookkeeping
    assert np.allclose(res.prior_error[ks], y[ks] - res.y_prior[ks])


def test_erls_bias_ols_vs_erls() -> None:
    plant = servo_motor_rajg()
    theta_true = _erls_true_theta(plant)
    est_ols, est_erls = [], []
    for s in range(20):
        rng = np.random.default_rng(1000 + s)
        u = prbs(8000, rng, n_bits=10)
        y = plant.simulate(u, white_noise(8000, rng, variance=0.01**2))
        est_ols.append(_erls_arx_ols(y, u)[0])
        est_erls.append(ident.extended_rls_armax(y, u, start=4).theta)
    bias_ols = np.mean(est_ols, axis=0) - theta_true[:4]
    bias_erls = np.mean(est_erls, axis=0) - theta_true
    assert abs(bias_ols[0]) > 0.05
    assert np.all(np.abs(bias_erls[:2]) < 0.2 * np.abs(bias_ols[:2]))
    assert np.max(np.abs(bias_erls[:4])) < 0.01


def test_erls_residual_whiteness(erls_noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
    y, u = erls_noisy_data
    res = ident.extended_rls_armax(y, u, start=4)
    y_hat = ident.armax_one_step_prediction(res.a, res.b, res.c, y, u, nk=1)
    assert _erls_ljung_box_pvalue((y - y_hat)[50:], 20) > 0.05
    resid_ols = _erls_arx_ols(y, u)[1]
    assert _erls_ljung_box_pvalue(resid_ols[46:], 20) < 0.01


def test_erls_predictor_matches_lfilter(erls_noisy_data: tuple[np.ndarray, np.ndarray]) -> None:
    y, u = erls_noisy_data
    res = ident.extended_rls_armax(y, u, start=4)
    a, c = res.a, res.c
    b = np.concatenate(([0.0], res.b))
    ref = scipy.signal.lfilter(c - a, c, y) + scipy.signal.lfilter(b, c, u)
    y_hat = ident.armax_one_step_prediction(a, res.b, c, y, u, nk=1)
    assert np.max(np.abs(y_hat - ref)) < 1e-12


def test_erls_pulse_plant_converges() -> None:
    plant = armax_pulse_test_plant()
    rng = np.random.default_rng(7)
    u = prbs(4000, rng, n_bits=9, hold=3)
    y = plant.simulate(u, white_noise(4000, rng, variance=0.05**2))
    res = ident.extended_rls_armax(y, u)
    assert np.max(np.abs(res.theta[:2] - _erls_true_theta(plant)[:2])) < 0.05


def test_erls_input_validation() -> None:
    with pytest.raises(ValueError):
        ident.extended_rls_armax(np.zeros(10), np.zeros(9))
    with pytest.raises(ValueError):
        ident.extended_rls_armax(np.zeros(10), np.zeros(10), forgetting=0.0)
    with pytest.raises(ValueError):
        ident.extended_rls_armax(np.zeros(10), np.zeros(10), start=1)


# ===========================================================================
# 4. State-space least squares with measured (finite-difference) states  (replicates state_space_least_squares.ipynb Section 6)
# ===========================================================================
def _ssls_markov(A: np.ndarray, B: np.ndarray, C: np.ndarray, count: int = 30) -> np.ndarray:
    out, Ak = [], np.eye(A.shape[0])
    for _ in range(count):
        out.append((C @ Ak @ B).ravel())
        Ak = A @ Ak
    return np.array(out)


@pytest.fixture(scope="module")
def ssls_servo_data() -> tuple[np.ndarray, np.ndarray, float]:
    plant = servo_motor_raj()
    rng = np.random.default_rng(3)
    u = prbs(1000, rng, n_bits=7, hold=25)
    e = white_noise(1000, rng, variance=1e-5)
    y = simulate_difference_equation(plant.a, plant.b, u, plant.nk, servo_motor_rajg().c, e)
    return y, u, plant.ts


def test_ssls_measured_state_matrix_layout() -> None:
    y = np.column_stack([np.arange(6.0) ** 2, np.arange(6.0)])
    X = ident.measured_state_matrix(y, 3, 0.5)
    assert X.shape == (6, 6)
    np.testing.assert_allclose(X[:, 0], y[:, 0])
    np.testing.assert_allclose(X[1:, 1], np.diff(y[:, 0]) / 0.5)
    np.testing.assert_allclose(X[2:, 2], np.diff(y[:, 0], 2) / 0.25)
    np.testing.assert_allclose(X[:, 3], y[:, 1])
    assert X[0, 1] == 0.0 and X[0, 4] == 0.0


@pytest.mark.parametrize("n", [2, 3])
def test_ssls_exact_recovery_siso_all_pole(n: int) -> None:
    drone = drone_altitude()
    a = np.poly(drone.A)
    b = np.array([0.0347])
    u = prbs(600, np.random.default_rng(7), n_bits=7, hold=3)
    y = simulate_difference_equation(a, b, u, 1)
    h_true = simulate_difference_equation(a, b, np.r_[1.0, np.zeros(30)], 1)[1:]
    res = ident.state_space_least_squares(y, u, n, drone.ts)
    assert np.max(np.abs(_ssls_markov(res.A, res.B, res.C).ravel() - h_true)) < 1e-10
    if n == 2:
        assert np.max(np.abs(np.poly(res.A) - a)) < 1e-10
        T = np.array([[1.0, 0.0], [1.0 / drone.ts, -1.0 / drone.ts]])
        A_comp = np.array([[-a[1], -a[2]], [1.0, 0.0]])
        assert np.max(np.abs(res.A - T @ A_comp @ np.linalg.inv(T))) < 1e-10


def test_ssls_exact_recovery_mimo_matrix_arx() -> None:
    A1 = np.array([[-1.6, 0.2], [-0.1, -1.5]])
    A2 = np.array([[0.68, -0.1], [0.05, 0.6]])
    B0 = np.array([[0.5, -0.3], [0.2, 0.4]])
    A_cal = np.block([[-A1, -A2], [np.eye(2), np.zeros((2, 2))]])
    B_cal = np.vstack([B0, np.zeros((2, 2))])
    C_cal = np.hstack([np.eye(2), np.zeros((2, 2))])
    rng = np.random.default_rng(7)
    U = np.column_stack([prbs(800, rng, n_bits=8, hold=2), prbs(800, rng, n_bits=9, hold=3)])
    Y, _ = simulate_state_space(A_cal, B_cal, C_cal, np.zeros((2, 2)), U)
    res = ident.state_space_least_squares(Y, U, 2, 1.0)
    assert np.max(np.abs(_ssls_markov(res.A, res.B, res.C) - _ssls_markov(A_cal, B_cal, C_cal))) < 1e-10
    eig_err = np.sort_complex(np.linalg.eigvals(res.A)) - np.sort_complex(np.linalg.eigvals(A_cal))
    assert np.max(np.abs(eig_err)) < 1e-10


@pytest.mark.parametrize("p0", [1.0, 1000.0])
@pytest.mark.parametrize("residual", ["state", "output", None])
def test_ssls_recursive_equals_regularized_ls(ssls_servo_data: tuple[np.ndarray, np.ndarray, float], p0: float, residual: str | None) -> None:
    y, u, ts = ssls_servo_data
    res = ident.state_space_least_squares(y, u, 2, ts, method="recursive", residual=residual, p0=p0)
    k0 = 2
    if residual == "state":
        w_reg = res.residuals
    elif residual == "output":
        w_reg = res.residuals @ res.C.T
    else:
        w_reg = np.zeros((len(y), 0))
    Phi = np.hstack([res.X[k0 - 1 : -1], u[k0 - 1 : -1, None], w_reg[k0 - 1 : -1]])
    n_phi = Phi.shape[1]
    theta0 = np.zeros((n_phi, res.X.shape[1]))  # default theta0 = 0
    ref = np.linalg.solve(np.eye(n_phi) / p0 + Phi.T @ Phi, theta0 / p0 + Phi.T @ res.X[k0:])
    assert np.max(np.abs(res.theta - ref)) / np.max(np.abs(ref)) < 1e-10
    if residual is not None:
        assert res.gamma is not None and res.gamma.shape[0] == 2


def _ssls_dare_gain(
    A: np.ndarray, C: np.ndarray, Q: np.ndarray, R: np.ndarray, S: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    S = np.zeros((A.shape[0], C.shape[0])) if S is None else S
    P = solve_discrete_are(A.T, C.T, Q, R, s=S)
    return (A @ P @ C.T + S) @ np.linalg.inv(C @ P @ C.T + R), P


@pytest.mark.parametrize("with_cross", [False, True])
def test_ssls_kalman_gain_vs_dare(with_cross: bool) -> None:
    rng = np.random.default_rng(5)
    M = rng.standard_normal((3, 3))
    A = 0.9 * M / np.max(np.abs(np.linalg.eigvals(M)))
    C = rng.standard_normal((2, 3))
    G = rng.standard_normal((3, 3))
    Q = G @ G.T + 0.1 * np.eye(3)
    R = np.diag([0.5, 0.2])
    S = 0.1 * rng.standard_normal((3, 2)) if with_cross else None
    L, P, _ = ident.stochastic_kalman_gain(A, C, Q, R, S)
    L_ref, P_ref = _ssls_dare_gain(A, C, Q, R, S)
    assert np.max(np.abs(L - L_ref)) < 1e-10
    assert np.max(np.abs(P - P_ref)) / np.max(np.abs(P_ref)) < 1e-10
    if not with_cross:
        L_s, _, _ = ident.stochastic_kalman_gain(A, C, Q, R, None, one_sided_cross_term=True)
        assert np.max(np.abs(L_s - L)) < 1e-10


def test_ssls_kalman_gain_innovation_closed_form() -> None:
    g = servo_motor_rajg()
    A = np.array([[-g.a[1], 1.0], [-g.a[2], 0.0]])
    C = np.array([[1.0, 0.0]])
    K = (g.c[1:] - g.a[1:]).reshape(2, 1)
    L, P, _ = ident.stochastic_kalman_gain(A, C, K @ K.T, 1.0, K)
    assert np.max(np.abs(L - K)) < 1e-10
    assert np.max(np.abs(P)) < 1e-10
    L_one_sided, _, _ = ident.stochastic_kalman_gain(A, C, K @ K.T, 1.0, K, one_sided_cross_term=True)
    assert np.max(np.abs(L_one_sided - K)) > 1e-2  # the simplified recursion is wrong for S != 0


def test_ssls_simulation_and_predictor_vs_dlsim(ssls_servo_data: tuple[np.ndarray, np.ndarray, float]) -> None:
    y, u, ts = ssls_servo_data
    res = ident.state_space_least_squares(y, u, 2, ts)
    L, _, _ = ident.stochastic_kalman_gain(res.A, res.C, np.diag(res.W), np.diag(res.V))
    y_kf, _ = ident.kalman_one_step_predictor(res.A, res.B, res.C, L, u, y, res.X[0])
    _, y_ref, _ = dlsim(
        (res.A - L @ res.C, np.hstack([res.B, L]), res.C, np.zeros((1, 2)), ts),
        np.column_stack([u, y]),
        x0=res.X[0],
    )
    assert np.max(np.abs(y_kf - y_ref)) < 1e-10

    wb = wood_berry_column().to_state_space(1.0)
    r1 = np.zeros(400)
    r1[10:200], r1[200:] = 0.96, 0.5
    r2 = np.zeros(400)
    r2[100:300], r2[300:] = 0.5, 1.0
    U = np.column_stack([r1, r2])
    Y, _ = simulate_state_space(wb.A, wb.B, wb.C, wb.D, U)
    res_wb = ident.state_space_least_squares(Y, U, 2, 1.0, method="recursive", residual="output",
                                           p0=500.0, theta0=0.0, start=4)
    assert res_wb.gamma is not None and res_wb.gamma.shape == (4, 2)
    y_sim, _ = simulate_state_space(res_wb.A, res_wb.B, res_wb.C, np.zeros((2, 2)), U)
    _, y_ref, _ = dlsim((res_wb.A, res_wb.B, res_wb.C, np.zeros((2, 2)), 1.0), U)
    assert np.max(np.abs(y_sim - y_ref)) < 1e-10
    q = ident.ss_quality_indices(Y, y_sim, 2, 1)
    assert np.all(q["fit"] > 90.0)


def test_ssls_order_selection_aic(ssls_servo_data: tuple[np.ndarray, np.ndarray, float]) -> None:
    y, u, ts = ssls_servo_data
    plant = servo_motor_raj()
    rng = np.random.default_rng(3)
    u_full = prbs(2000, rng, n_bits=7, hold=25)
    e = white_noise(2000, rng, variance=1e-5)
    y_full = simulate_difference_equation(plant.a, plant.b, u_full, plant.nk, servo_motor_rajg().c, e)
    sel = ident.order_selection_aic(y_full[:1000], u_full[:1000], y_full[1000:], u_full[1000:], ts)
    assert sel["aic"].shape == (4,) and sel["r2"].shape == (4, 1)
    assert int(sel["best_aic"]) > 1 and int(sel["best_mse_penalized"]) > 1
    assert sel["fit"][0, 0] < sel["fit"][1, 0]  # n = 1 (no derivative) is insufficient


# ===========================================================================
# 5. Ordinary MOESP subspace identification  (replicates subspace_moesp.ipynb Section 6)
# ===========================================================================
MOESP_W = np.linspace(0.0, np.pi, 500)


def _moesp_eig_error(lam_hat: np.ndarray, lam_true: np.ndarray) -> float:
    return float(min(np.abs(lam_hat[list(p)] - lam_true).max() for p in itertools.permutations(range(len(lam_hat)))))


def _moesp_data(plant: StateSpacePlant, n_samples: int = 2000, seed: int = 2024) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if plant.n_inputs == 2:
        u = np.column_stack([prbs(n_samples, rng, n_bits=10), prbs(n_samples, rng, n_bits=11)])
    else:
        u = prbs(n_samples, rng, n_bits=10)
    y, _ = simulate_state_space(plant.A, plant.B, plant.C, plant.D, u)
    return y, u


def test_moesp_block_hankel_definition_and_checks() -> None:
    s = np.random.default_rng(3).standard_normal((3, 40))
    H = ident.block_hankel(s, 6, 30)
    assert H.shape == (18, 30)
    for r in range(6):
        for c in range(30):
            assert np.array_equal(H[3 * r:3 * r + 3, c], s[:, r + c])
    assert np.array_equal(H, ident.block_hankel(s.T, 6, 30))
    assert ident.block_hankel(s, 6, 35).shape == (18, 35)
    for i, j in [(-1, 5), (5, -1), (6, 36)]:
        with pytest.raises(ValueError):
            ident.block_hankel(s, i, j)


def test_moesp_length_check() -> None:
    with pytest.raises(ValueError):
        ident.moesp(np.zeros((10, 1)), np.zeros((11, 1)), 3)


def test_moesp_lq_factor() -> None:
    y, u = _moesp_data(electronic_board_mimo(1))
    res = ident.moesp(y, u, 10)
    n_col = y.shape[0] - 10 + 1
    W_data = np.vstack([ident.block_hankel(u.T, 10, n_col), ident.block_hankel(y.T, 10, n_col)]) / np.sqrt(n_col)
    assert np.abs(res.L @ res.L.T - W_data @ W_data.T).max() < 1e-12
    assert np.allclose(np.triu(res.L, 1), 0.0)


@pytest.mark.parametrize("plant", [electronic_board_mimo(1), servo_motor_raj().to_state_space()], ids=["mimo", "siso"])
def test_moesp_noise_free_invariants(plant: StateSpacePlant) -> None:
    y, u = _moesp_data(plant)
    res = ident.moesp(y, u, 10)
    s = res.singular_values
    n_max = 9 * plant.n_outputs
    n_sel = ident.moesp_order_by_gap(s, n_max)
    assert n_sel == plant.n_states
    A, B, C, D = res.state_space(n_sel)
    assert _moesp_eig_error(np.linalg.eigvals(A), np.linalg.eigvals(plant.A)) < 1e-10
    h_hat = ident.markov_parameters(A, B, C, D, 50)
    h_true = ident.markov_parameters(plant.A, plant.B, plant.C, plant.D, 50)
    assert np.abs(h_hat - h_true).max() < 1e-10
    G_hat = ident.frequency_response(A, B, C, D, MOESP_W)
    G_true = ident.frequency_response(plant.A, plant.B, plant.C, plant.D, MOESP_W)
    assert np.abs(G_hat - G_true).max() < 1e-10


def test_moesp_cross_check_scipy() -> None:
    servo_tf = servo_motor_raj()
    plant = servo_tf.to_state_space()
    y, u = _moesp_data(plant)
    A, B, C, D = ident.moesp(y, u, 10).state_space(2)
    _, g_hat = sig.dfreqresp(sig.dlti(A, B, C, D, dt=plant.ts), w=MOESP_W)
    num = np.concatenate([servo_tf.b_full, np.zeros(len(servo_tf.a) - len(servo_tf.b_full))])
    _, g_ref = sig.dfreqresp(sig.dlti(num, servo_tf.a, dt=plant.ts), w=MOESP_W)
    assert np.abs(g_hat - g_ref).max() < 1e-10
    G_lib = ident.frequency_response(A, B, C, D, MOESP_W)[:, 0, 0]
    assert np.abs(G_lib - g_hat).max() < 1e-10


def test_moesp_cross_check_control_mimo() -> None:
    control = pytest.importorskip("control")
    board = electronic_board_mimo(1)
    y, u = _moesp_data(board)
    A, B, C, D = ident.moesp(y, u, 10).state_space(4)
    z = np.exp(1j * MOESP_W)
    G_hat = control.ss(A, B, C, D, board.ts)(z)
    G_ref = control.ss(board.A, board.B, board.C, board.D, board.ts)(z)
    assert np.abs(G_hat - G_ref).max() < 1e-10


def test_moesp_white_output_noise_consistency() -> None:
    board = electronic_board_mimo(1)
    rng = np.random.default_rng(5)
    h_true = ident.markov_parameters(board.A, board.B, board.C, board.D, 50)
    errors = []
    for n_samples in (1000, 16000):
        u = np.column_stack([prbs(n_samples, rng, n_bits=12), prbs(n_samples, rng, n_bits=13)])
        y, _ = simulate_state_space(board.A, board.B, board.C, board.D, u)
        y = y + white_noise(n_samples, rng, variance=(0.1 * y.std(axis=0)) ** 2)
        A, B, C, D = ident.moesp(y, u, 10).state_space(4)
        errors.append(np.abs(ident.markov_parameters(A, B, C, D, 50) - h_true).max())
    assert errors[1] < errors[0]


def test_moesp_order_bounds() -> None:
    y, u = _moesp_data(electronic_board_mimo(1), n_samples=300)
    res = ident.moesp(y, u, 3)
    with pytest.raises(ValueError):
        res.state_space(5)


def test_moesp_noise_floor_order_siso_with_output_noise() -> None:
    plant = servo_motor_raj().to_state_space()
    y, u = _moesp_data(plant)
    rng = np.random.default_rng(7)
    y = y + white_noise(y.shape[0], rng, variance=(0.1 * y.std()) ** 2).reshape(-1, 1)
    s = ident.moesp(y, u, 10).singular_values
    assert ident.moesp_order_by_gap(s, 9) == 1          # dominant slow pole fools the gap rule
    assert ident.moesp_order_by_noise_floor(s, 9) == 2


# ===========================================================================
# 6. Past-output subspace identification (PO-MOESP and N4SID)  (replicates subspace_past_output.ipynb Section 6)
# ===========================================================================
SPO_TOL = 1e-10


def _spo_markov(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, count: int = 8) -> np.ndarray:
    out, M = [D], B
    for _ in range(count):
        out.append(C @ M)
        M = A @ M
    return np.vstack(out)


def _spo_eig_err(A: np.ndarray, A_ref: np.ndarray) -> float:
    return float(np.abs(np.sort_complex(np.linalg.eigvals(A)) - np.sort_complex(np.linalg.eigvals(A_ref))).max())


def _spo_siso_true() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = servo_motor_rajg()
    a1, a2 = p.a[1:]
    b0, b1 = p.b
    return np.array([[-a1, 1.0], [-a2, 0.0]]), np.array([[b0], [b1]]), np.array([[1.0, 0.0]]), np.zeros((1, 1))


@pytest.fixture(scope="module")
def spo_siso_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    u = prbs(1000, rng, n_bits=10)
    return u, servo_motor_rajg().simulate(u)


@pytest.fixture(scope="module")
def spo_mimo_data() -> tuple[np.ndarray, np.ndarray]:
    pm = electronic_board_mimo(1)
    rng = np.random.default_rng(1)
    u = np.column_stack([prbs(1000, rng, n_bits=10), prbs(1000, rng, n_bits=11)])
    y, _ = simulate_state_space(pm.A, pm.B, pm.C, pm.D, u)
    return u, y


@pytest.mark.parametrize(
    "fn",
    [
        lambda u, y: ident.po_moesp(u, y, 3, 2, markov_rows=2, markov_cols=1),
        lambda u, y: ident.po_moesp(u, y, 50, 2),
        lambda u, y: ident.po_moesp(u, y, 50, 2, weighting="r32"),
        lambda u, y: ident.n4sid(u, y, 10, 2),
        lambda u, y: ident.n4sid(u, y, 50, 2),
    ],
)
def test_spo_siso_noise_free_recovery(
    spo_siso_data: tuple[np.ndarray, np.ndarray],
    fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, ...]],
) -> None:
    u, y = spo_siso_data
    ref = _spo_siso_true()
    A, B, C, D, sv = fn(u, y)
    assert _spo_eig_err(A, ref[0]) < SPO_TOL
    assert np.abs(_spo_markov(A, B, C, D) - _spo_markov(*ref)).max() < SPO_TOL
    assert sv[2] < 1e-10 * sv[0]


@pytest.mark.parametrize("name", ["po_moesp", "n4sid"])
def test_spo_mimo_noise_free_recovery(spo_mimo_data: tuple[np.ndarray, np.ndarray], name: str) -> None:
    u, y = spo_mimo_data
    pm = electronic_board_mimo(1)
    A, B, C, D, _ = getattr(ident, name)(u, y, 10, 4)
    assert _spo_eig_err(A, pm.A) < SPO_TOL
    assert np.abs(_spo_markov(A, B, C, D) - _spo_markov(pm.A, pm.B, pm.C, pm.D)).max() < SPO_TOL


def test_spo_frequency_response_matches_scipy(spo_mimo_data: tuple[np.ndarray, np.ndarray]) -> None:
    u, y = spo_mimo_data
    pm = electronic_board_mimo(1)
    A, B, C, D, _ = ident.po_moesp(u, y, 10, 4)
    w = np.logspace(-3, np.log10(np.pi), 100)
    for r in range(2):
        for c in range(2):
            H = np.array([C[r] @ np.linalg.solve(np.exp(1j * wk) * np.eye(4) - A, B[:, c]) + D[r, c] for wk in w])
            ref = signal.dlti(pm.A, pm.B[:, [c]], pm.C[[r], :], pm.D[[r], [c]].reshape(1, 1), dt=pm.ts)
            _, H_ref = signal.dfreqresp(ref, w=w)
            assert np.max(np.abs(H - H_ref) / np.abs(H_ref)) < SPO_TOL


def test_spo_k3_original_hankel_raises(spo_siso_data: tuple[np.ndarray, np.ndarray]) -> None:
    u, y = spo_siso_data
    with pytest.raises(ValueError):
        ident.po_moesp(u, y, 3, 2)


def test_spo_monte_carlo_consistency_under_armax_noise() -> None:
    p = servo_motor_rajg()
    a_true = p.a[1:]
    n_runs, n_samples = 15, 8000
    coef = {"po": [], "n4": []}
    for r in range(n_runs):
        rng = np.random.default_rng(500 + r)
        u = prbs(n_samples, rng, n_bits=10)
        y = p.simulate(u, 0.01 * rng.standard_normal(n_samples))
        coef["po"].append(np.poly(np.linalg.eigvals(ident.po_moesp(u, y, 10, 2, weighting="r32")[0])).real[1:])
        coef["n4"].append(np.poly(np.linalg.eigvals(ident.n4sid(u, y, 10, 2)[0])).real[1:])
    for c in coef.values():
        c = np.array(c)
        bias = c.mean(axis=0) - a_true
        se = c.std(axis=0, ddof=1) / np.sqrt(n_runs)
        assert np.all(np.abs(bias) < 4 * se + 1e-3)
        assert np.all(np.abs(bias) < 0.02)


# ===========================================================================
# 7. Step-response (characteristic-point) identification -- FOPDT / SOPDT  (replicates fopdt_step_response.ipynb Section 6)
# ===========================================================================
STEP_H = 0.01
STEP_VARIANTS = ["default", "second_order_lag_delay", "underdamped_delay", "third_order_lag_delay", "third_order_lag"]


def _step_grid(t_end: float) -> np.ndarray:
    return np.arange(0.0, t_end + STEP_H / 2, STEP_H)


def test_step_evaluators_match_scipy_step() -> None:
    for name in STEP_VARIANTS:
        p = fopdt_test_plant(name)
        t = _step_grid(30.0)
        step, _ = ident.continuous_step_evaluators(p.num, p.den, p.delay)
        y = np.array([step(tk) for tk in t])
        k0 = int(round(p.delay / STEP_H))
        _, y_ref = sig.step((p.num, p.den), T=t)
        y_ref = np.concatenate([np.zeros(k0), y_ref[: t.size - k0]])
        assert np.max(np.abs(y - y_ref)) < 1e-9


@pytest.mark.parametrize("name", STEP_VARIANTS)
def test_step_info_matches_control(name: str) -> None:
    p = fopdt_test_plant(name)
    t = _step_grid(150.0 if "third" in name else 30.0)
    y = step_response_continuous(p.num, p.den, t, p.delay)
    mine = ident.step_info(t, y)
    ref = control.step_info(y, T=t)
    pairs = {"rise_time": "RiseTime", "settling_time": "SettlingTime", "peak": "Peak",
             "peak_time": "PeakTime", "overshoot": "Overshoot"}
    for k, v in pairs.items():
        assert abs(mine[k] - ref[v]) < 1e-12


@pytest.mark.parametrize("delay", [0.0, 1.0])
def test_step_second_order_exact_recovery(delay: float) -> None:
    p = fopdt_test_plant("underdamped_delay")
    t = _step_grid(40.0)
    step, imp = ident.continuous_step_evaluators(p.num, p.den, delay)
    y = step_response_continuous(p.num, p.den, t, delay)
    info = ident.step_info(t, y, y_final=2.0 / 9.0, response=step, impulse=imp)
    zeta, wn = ident.second_order_from_overshoot(info["overshoot"], info["peak_time"] - delay)
    assert abs(zeta - 0.2) < 1e-10 and abs(wn - 3.0) < 1e-10
    if delay == 0.0:
        fit = ident.fit_second_order_overshoot(t, y, y_final=2.0 / 9.0, response=step, impulse=imp)
        assert max(abs(fit["zeta"] - 0.2), abs(fit["omega_n"] - 3.0), abs(fit["gain"] - 2.0 / 9.0)) < 1e-10


def test_step_second_order_monotone_raises() -> None:
    with pytest.raises(ValueError):
        ident.second_order_from_overshoot(0.0, 1.0)


@pytest.mark.parametrize(
    "num, den, delay, truth, t_end",
    [
        ([1.7], [3.0, 1.0], 1.234, (1.7, 3.0, 1.234), 60.0),
        (None, None, None, (12.8, 16.7, 1.0), 200.0),
    ],
)
def test_step_smith_exact_recovery(
    num: list[float] | None,
    den: list[float] | None,
    delay: float | None,
    truth: tuple[float, float, float],
    t_end: float,
) -> None:
    if num is None:
        g = wood_berry_column().elements[0][0]
        num, den, delay = g.num, g.den, g.delay
    t = _step_grid(t_end)
    y = step_response_continuous(num, den, t, delay)
    step, _ = ident.continuous_step_evaluators(num, den, delay)
    fit = ident.fit_fopdt_smith(t, y, y_final=truth[0], response=step)
    err = np.max(np.abs(np.array([fit["gain"], fit["tau"], fit["theta"]]) - np.array(truth)))
    assert err < 1e-10


@pytest.mark.parametrize("levels", [(0.353, 0.853), (0.283, 0.632), (0.1, 0.9)])
def test_step_two_point_exact_at_any_levels(levels: tuple[float, float]) -> None:
    num, den, delay, truth = [1.7], [3.0, 1.0], 1.234, np.array([1.7, 3.0, 1.234])
    t = _step_grid(60.0)
    y = step_response_continuous(num, den, t, delay)
    step, _ = ident.continuous_step_evaluators(num, den, delay)
    fit = ident.fit_fopdt_smith(t, y, y_final=truth[0], response=step, levels=levels)
    err = np.max(np.abs(np.array([fit["gain"], fit["tau"], fit["theta"]]) - truth))
    assert err < 1e-10


def test_step_mollenkamp_hand_computed_on_default_plant() -> None:
    p = fopdt_test_plant("default")
    t = _step_grid(30.0)
    y = step_response_continuous(p.num, p.den, t, p.delay)
    fit = ident.fit_sopdt_mollenkamp(t, y, crossing="previous_sample")
    # previous-sample crossings on the 0.01 s grid
    assert (fit["t1"], fit["t2"], fit["t3"]) == pytest.approx((0.54, 1.09, 1.91), abs=1e-12)
    x = (1.09 - 0.54) / (1.91 - 0.54)
    zeta = (0.0805 - 5.547 * (0.475 - x) ** 2) / (x - 0.356)
    wn = (2.6 * zeta - 0.6) / (1.91 - 0.54)
    theta = 1.09 - 0.922 * 1.66**zeta / wn
    assert fit["zeta"] == pytest.approx(zeta, abs=1e-12)
    assert fit["omega_n"] == pytest.approx(wn, abs=1e-12)
    assert fit["theta"] == pytest.approx(theta, abs=1e-12)
    assert fit["tau1"] * fit["tau2"] == pytest.approx(1.0 / wn**2, rel=1e-12)
    assert fit["tau1"] + fit["tau2"] == pytest.approx(2.0 * zeta / wn, rel=1e-12)


def test_step_mollenkamp_overshoot_override_exact_zeta() -> None:
    K, zeta, wn, theta = 1.5, 0.5, 2.0, 0.7
    num, den = [K * wn**2], [1.0, 2 * zeta * wn, wn**2]
    t = _step_grid(40.0)
    y = step_response_continuous(num, den, t, theta)
    step, imp = ident.continuous_step_evaluators(num, den, theta)
    fit = ident.fit_sopdt_mollenkamp(t, y, y_final=K, response=step, impulse=imp)
    assert abs(fit["zeta"] - zeta) < 1e-10
    assert abs(fit["omega_n"] - wn) / wn < 0.05
    assert abs(fit["theta"] - theta) < 0.05


def test_step_mollenkamp_textbook_constant_overdamped() -> None:
    tau1, tau2, theta, K = 4.0, 1.5, 2.0, 0.8
    num, den = [K], [tau1 * tau2, tau1 + tau2, 1.0]
    t = _step_grid(60.0)
    y = step_response_continuous(num, den, t, theta)
    step, _ = ident.continuous_step_evaluators(num, den, theta)
    fit = ident.fit_sopdt_mollenkamp(t, y, y_final=K, response=step, zeta_constant=0.0805)
    zeta_true = (tau1 + tau2) / (2 * np.sqrt(tau1 * tau2))
    assert abs(fit["zeta"] - zeta_true) < 0.01
    assert abs(fit["theta"] - theta) < 0.05


@pytest.mark.parametrize("order", range(1, 7))
def test_step_pade_matches_control(order: int) -> None:
    for theta in (0.5, 1.0, 2.45):
        n_mine, d_mine = ident.pade_delay(theta, order)
        n_ref, d_ref = control.pade(theta, order)
        n_ref, d_ref = np.asarray(n_ref) / d_ref[0], np.asarray(d_ref) / d_ref[0]
        assert np.max(np.abs(n_mine - n_ref) / np.maximum(1.0, np.abs(n_ref))) < 1e-12
        assert np.max(np.abs(d_mine - d_ref) / np.maximum(1.0, np.abs(d_ref))) < 1e-12


def test_step_crossing_time_rules() -> None:
    t = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0.0, 0.2, 0.6, 1.0])
    assert ident.crossing_time(t, y, 0.4, "previous_sample") == 1.0
    assert ident.crossing_time(t, y, 0.4, "linear") == pytest.approx(1.5)


def test_step_fit_metrics_perfect_model() -> None:
    y = np.linspace(0.0, 1.0, 11)
    m = ident.step_fit_metrics(y, y, 0.1)
    assert m["iae"] == 0.0 and m["rmse"] == 0.0 and m["fit"] == 100.0


# ===========================================================================
# 8. Polynomial NARX with forward orthogonal least squares  (replicates polynomial_narx.ipynb Section 6)
# ===========================================================================
NARX_TRUE_MODEL = {
    (): 0.2,
    (("y", 1),): 0.5,
    (("y", 2),): -0.2,
    (("u", 1),): 0.6,
    (("y", 1), ("u", 1)): 0.1,
    (("y", 1), ("y", 1)): -0.08,
    (("u", 2), ("u", 2)): -0.1,
}
NARX_M_TERMS = [
    (("y", 1),), (("y", 2),), (("u", 1),), (("y", 1), ("y", 1)), (("y", 1), ("y", 2)),
    (("y", 2), ("y", 2)), (("y", 1), ("u", 1)), (("y", 2), ("u", 1)),
]
NARX_ARX_TERMS = [(("y", 1),), (("y", 2),), (("u", 1),), (("u", 2),)]


@pytest.fixture(scope="module")
def narx_synthetic() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2024)
    n = 600
    u = rng.uniform(-1.0, 1.0, n)
    y = np.zeros(n)
    for k in range(n):
        y1 = y[k - 1] if k >= 1 else 0.0
        y2 = y[k - 2] if k >= 2 else 0.0
        u1 = u[k - 1] if k >= 1 else 0.0
        u2 = u[k - 2] if k >= 2 else 0.0
        y[k] = 0.2 + 0.5 * y1 - 0.2 * y2 + 0.6 * u1 + 0.1 * y1 * u1 - 0.08 * y1**2 - 0.1 * u2**2
    return y, u


@pytest.mark.parametrize(("ny", "nu", "degree"), [(2, 1, 2), (2, 2, 2), (2, 2, 3), (3, 3, 3)])
def test_narx_dictionary_size(ny: int, nu: int, degree: int) -> None:
    assert len(ident.narx_terms(ny, nu, degree)) == comb(ny + nu + degree, degree)
    assert len(ident.narx_terms(ny, nu, degree, include_constant=False)) == comb(ny + nu + degree, degree) - 1


def test_narx_exact_recovery_true_and_full_dictionary(narx_synthetic: tuple[np.ndarray, np.ndarray]) -> None:
    y, u = narx_synthetic
    terms = list(NARX_TRUE_MODEL)
    theta_true = np.array(list(NARX_TRUE_MODEL.values()))
    phi, _ = ident.narx_regressor(y, u, terms=terms)
    assert phi.shape[0] == y.size - 2  # rows k >= max_lag only
    assert np.max(np.abs(ident.narx_least_squares(phi, y[2:]) - theta_true)) < 1e-10
    phi_f, terms_f = ident.narx_regressor(y, u, 2, 2, 2)
    expected = np.array([NARX_TRUE_MODEL.get(t, 0.0) for t in terms_f])
    assert np.max(np.abs(ident.narx_least_squares(phi_f, y[2:]) - expected)) < 1e-10
    y_sim = ident.narx_simulate(theta_true, terms, u, y_init=y[:2], n_init=2)
    assert np.max(np.abs(y_sim - y)) < 1e-10


def test_narx_forward_ols_err_recovers_structure(narx_synthetic: tuple[np.ndarray, np.ndarray]) -> None:
    y, u = narx_synthetic
    phi, terms = ident.narx_regressor(y, u, 2, 2, 3)
    y = y[2:]
    sel, err, theta = ident.forward_ols_err(phi, y, rho=1e-10)
    sel_terms = [terms[i] for i in sel]
    assert set(NARX_TRUE_MODEL) <= set(sel_terms)
    assert abs(1.0 - err.sum()) < 1e-10
    expected = np.array([NARX_TRUE_MODEL.get(t, 0.0) for t in sel_terms])
    assert np.max(np.abs(theta - expected)) < 1e-10
    assert np.max(np.abs(theta - ident.narx_least_squares(phi[:, sel], y))) < 1e-10
    pruned = {t for t, th in zip(sel_terms, theta) if abs(th) > 1e-8}
    assert pruned == set(NARX_TRUE_MODEL)


def test_narx_cstr_regressor_and_free_run_match_explicit_loops() -> None:
    u = cstr_narx_input(1200)
    y, _ = simulate_cstr(u)
    n = y.size
    phi_zero, _ = ident.narx_regressor(y, u, terms=NARX_M_TERMS, zero_initial=True)
    rows = [np.zeros(8), np.array([y[0], 0, u[0], y[0] ** 2, 0, 0, y[0] * u[0], 0])]
    for i in range(2, n):
        rows.append(np.array([y[i - 1], y[i - 2], u[i - 1], y[i - 1] ** 2, y[i - 1] * y[i - 2],
                              y[i - 2] ** 2, y[i - 1] * u[i - 1], y[i - 2] * u[i - 1]]))
    assert np.array_equal(np.vstack(rows), phi_zero)
    phi, _ = ident.narx_regressor(y, u, terms=NARX_M_TERMS)
    assert np.array_equal(phi, phi_zero[2:])
    theta = ident.narx_least_squares(phi, y[2:])
    ynl = np.zeros(n)
    for k in range(3, n):
        p = np.array([ynl[k - 1], ynl[k - 2], u[k - 1], ynl[k - 1] ** 2, ynl[k - 1] * ynl[k - 2],
                      ynl[k - 2] ** 2, ynl[k - 1] * u[k - 1], ynl[k - 2] * u[k - 1]])
        ynl[k] = p @ theta
    assert np.max(np.abs(ident.narx_simulate(theta, NARX_M_TERMS, u, n_init=3) - ynl)) < 1e-12


def test_narx_linear_special_case_matches_lfilter() -> None:
    rng = np.random.default_rng(2024)
    a_true, b_true = np.array([1.0, -1.5, 0.7]), np.array([0.0, 1.0, 0.5])
    u = rng.standard_normal(400)
    y = lfilter(b_true, a_true, u)
    phi, _ = ident.narx_regressor(y, u, terms=NARX_ARX_TERMS)
    theta = ident.narx_least_squares(phi, y[y.size - phi.shape[0]:])
    assert np.max(np.abs(theta - np.array([1.5, -0.7, 1.0, 0.5]))) < 1e-10
    y_sim = ident.narx_simulate(theta, NARX_ARX_TERMS, u, n_init=0)
    assert np.max(np.abs(y_sim - y)) < 1e-10


def test_narx_simulate_flags_divergence() -> None:
    terms = [(("y", 1), ("y", 1)), ()]
    y_hat = ident.narx_simulate(np.array([2.0, 1.0]), terms, np.zeros(50), bound=1e6)
    assert np.isnan(y_hat[-1]) and np.isfinite(y_hat[:3]).all()


def test_narx_term_label() -> None:
    assert ident.narx_term_label(()) == "1"
    assert ident.narx_term_label((("y", 1), ("y", 1), ("u", 2))) == "y(k-1)^2 u(k-2)"


# ===========================================================================
# 9. Discrete Laguerre orthonormal basis  (replicates laguerre_basis.ipynb Section 6)
# ===========================================================================
LAG_TOL = 1e-10


def _lag_power(p: np.ndarray, n: int) -> np.ndarray:
    out = np.array([1.0])
    for _ in range(n):
        out = np.convolve(out, p)
    return out


def test_lag_network_matches_lagd_values() -> None:
    A_l, L0 = ident.laguerre_network(0.87, 3)
    beta = 1 - 0.87**2
    expected_A = np.array([[0.87, 0, 0], [beta, 0.87, 0], [-0.87 * beta, beta, 0.87]])
    np.testing.assert_allclose(A_l, expected_A, atol=1e-15)
    np.testing.assert_allclose(L0, np.sqrt(beta) * np.array([1, -0.87, 0.87**2]), atol=1e-15)


def test_lag_n_terms_one_and_validation() -> None:
    A_l, L0 = ident.laguerre_network(0.5, 1)
    assert A_l.shape == (1, 1) and L0.shape == (1,)
    assert A_l[0, 0] == 0.5 and np.isclose(L0[0], np.sqrt(0.75))
    with pytest.raises(ValueError):
        ident.laguerre_network(1.0, 3)
    with pytest.raises(ValueError):
        ident.laguerre_network(0.5, 0)


@pytest.mark.parametrize("a,n", [(-0.6, 5), (0.0, 4), (0.3, 6), (0.87, 3), (0.95, 8), (0.5, 1)])
def test_lag_orthonormality(a: float, n: int) -> None:
    A_l, L0 = ident.laguerre_network(a, n)
    assert np.max(np.abs(A_l @ A_l.T + np.outer(L0, L0) - np.eye(n))) < LAG_TOL
    L = ident.laguerre_functions(a, n, 4000)
    assert L.shape == (n, 4000)
    assert np.max(np.abs(L @ L.T - np.eye(n))) < LAG_TOL
    A60 = np.linalg.matrix_power(A_l, 60)
    assert np.max(np.abs(L[:, :60] @ L[:, :60].T - (np.eye(n) - A60 @ A60.T))) < LAG_TOL


@pytest.mark.parametrize("a", [-0.7, 0.0, 0.3, 0.87, 0.95])
def test_lag_functions_vs_dimpulse(a: float) -> None:
    n = 4
    L = ident.laguerre_functions(a, n, 120)
    for i in range(1, n + 1):
        num = np.sqrt(1 - a**2) * np.polymul([1.0, 0.0], _lag_power(np.array([-a, 1.0]), i - 1))
        _, (ref,) = signal.dimpulse((num, np.poly(np.full(i, a)), 1.0), n=120)
        assert np.max(np.abs(ref.ravel() - L[i - 1])) < LAG_TOL


def test_lag_impulse_projection_exact_recovery() -> None:
    a, n = 0.87, 5
    c_true = np.random.default_rng(7).standard_normal(n)
    h = np.zeros(2000)
    for i in range(1, n + 1):  # independent reference: dimpulse of each Gamma_i
        num = np.sqrt(1 - a**2) * np.polymul([1.0, 0.0], _lag_power(np.array([-a, 1.0]), i - 1))
        _, (ref,) = signal.dimpulse((num, np.poly(np.full(i, a)), 1.0), n=2000)
        h += c_true[i - 1] * ref.ravel()
    assert np.max(np.abs(ident.laguerre_projection(h, a, n, exact=False) - c_true)) < LAG_TOL
    assert np.max(np.abs(ident.laguerre_projection(h[:60], a, n, exact=True) - c_true)) < LAG_TOL


def test_lag_least_squares_first_order_closed_form() -> None:
    u = np.random.default_rng(11).standard_normal(3000)
    p, b = 0.9, 0.5
    y = signal.lfilter([0.0, b], [1.0, -p], u)
    c, y_hat = ident.laguerre_least_squares(u, y, p, 4)
    assert np.max(np.abs(c - np.array([b / np.sqrt(1 - p**2), 0, 0, 0]))) < LAG_TOL
    assert np.max(np.abs(y_hat - y)) < 1e-9


def test_lag_least_squares_multi_term_recovery_and_tf() -> None:
    rng = np.random.default_rng(11)
    u = rng.standard_normal(3000)
    a, n = 0.9, 5
    c_true = rng.standard_normal(n)
    y = np.zeros_like(u)
    for i in range(1, n + 1):
        num = np.r_[0.0, np.sqrt(1 - a**2) * _lag_power(np.array([-a, 1.0]), i - 1)]
        y += c_true[i - 1] * signal.lfilter(num, _lag_power(np.array([1.0, -a]), i), u)
    c, y_hat = ident.laguerre_least_squares(u, y, a, n)
    assert np.max(np.abs(c - c_true)) < LAG_TOL
    a_poly, b_poly = ident.laguerre_model_tf(c_true, a)
    y_tf = signal.lfilter(np.r_[0.0, b_poly], a_poly, u)
    assert np.max(np.abs(y_tf - y)) < 1e-9


def test_lag_regressor_matches_dlsim() -> None:
    a, n = 0.95, 4
    u = np.random.default_rng(3).standard_normal(500)
    A_l, L0 = ident.laguerre_network(a, n)
    _, _, x = signal.dlsim((A_l, L0[:, None], np.eye(n), np.zeros((n, 1)), 1.0), u)
    assert np.max(np.abs(ident.laguerre_regressor(u, a, n) - x)) < LAG_TOL


def test_lag_demo_plant_matches_lagdmodel() -> None:
    plant = laguerre_demo_plant()
    np.testing.assert_allclose(plant.a, [1.0, -1.7, 0.72], atol=1e-15)
    pulse = np.zeros(60)
    pulse[0] = 1.0
    h = plant.simulate(pulse)
    _, (ref,) = signal.dimpulse((plant.b, plant.a, plant.ts), n=60)
    assert np.max(np.abs(h - ref.ravel())) < LAG_TOL
    assert h[0] == 0.0 and h[1] == 1.0


def test_textbook_defaults() -> None:
    import inspect

    def default(func: object, name: str) -> object:
        return inspect.signature(func).parameters[name].default

    assert default(ident.arx_regressor, "zero_initial") is False
    assert default(ident.arx_least_squares, "zero_initial") is False
    assert default(ident.fir_least_squares, "nk") == 1
    assert default(ident.rls_forgetting, "theta0") == 0.0
    assert default(ident.state_space_least_squares, "theta0") == 0.0
    assert default(ident.state_space_least_squares, "p0") == 1000.0
    assert default(ident.po_moesp, "weighting") == "r32"
    assert default(ident.narx_regressor, "zero_initial") is False
    assert default(ident.laguerre_projection, "exact") is True

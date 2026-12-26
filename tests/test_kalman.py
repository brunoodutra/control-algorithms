"""Tests for control_algorithms.kalman, replicating the checks of Section 6 of the notebook."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from control_algorithms.kalman import (
    KalmanFilter,
    StationaryKalmanFilter,
    kalman_covariance_recursion,
    process_noise_covariance,
    stationary_error_covariance,
    steady_state_kalman_gain,
)
from control_algorithms.plants import ball_and_beam

TOL = 1e-10


def _setup() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ball and beam with two position-like sensors; noise in the input channel."""
    _, plant = ball_and_beam(ts=0.05)
    a, b = np.asarray(plant.A), np.asarray(plant.B)
    c = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    g = b.copy()
    q = process_noise_covariance(g, 0.5**2)
    r = np.diag(np.array([0.002, 0.002]) ** 2)
    p0 = np.diag([0.01, 0.10, 0.05, 1.00])
    return a, b, c, g, q, r, p0


def _simulate(n_steps: int, seed: int = 2024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Open-loop-free record: random input, true states and noisy measurements."""
    a, b, c, g, _, r, _ = _setup()
    rng = np.random.default_rng(seed)
    sigma_v = np.sqrt(np.diag(r))
    x = np.array([[0.10], [0.0], [0.0], [0.0]])
    x_true = np.zeros((n_steps, a.shape[0], 1))
    y = np.zeros((n_steps, c.shape[0], 1))
    u = rng.normal(0.0, 0.5, (n_steps, b.shape[1], 1))
    for k in range(n_steps):
        x_true[k] = x
        y[k] = c @ x + sigma_v[:, None] * rng.normal(size=(c.shape[0], 1))
        x = a @ x + b @ u[k] + g * (0.5 * rng.normal())
    return x_true, y, u


def test_covariance_recursion_converges_to_the_dual_dare() -> None:
    a, _, c, _, q, r, p0 = _setup()
    _, _, p_pred = kalman_covariance_recursion(a, c, q, r, p0, 400)
    p_are = solve_discrete_are(a.T, c.T, q, r)          # duality: A -> A^T, B -> C^T
    assert np.max(np.abs(p_pred[-1] - p_are)) / np.max(np.abs(p_are)) < TOL


def test_gain_depends_only_on_the_ratio_of_q_and_r() -> None:
    a, _, c, _, q, r, p0 = _setup()
    gain, p_filt, _ = kalman_covariance_recursion(a, c, q, r, p0, 300)
    gain_scaled, p_scaled, _ = kalman_covariance_recursion(a, c, 1e3 * q, 1e3 * r, 1e3 * p0, 300)
    assert np.max(np.abs(gain_scaled[-1] - gain[-1])) / np.max(np.abs(gain[-1])) < TOL
    assert np.max(np.abs(p_scaled[-1] / 1e3 - p_filt[-1])) / np.max(np.abs(p_filt[-1])) < TOL


def test_joseph_form_matches_the_short_form_at_the_optimal_gain() -> None:
    a, _, c, _, q, r, p0 = _setup()
    gain, p_filt, p_pred = kalman_covariance_recursion(a, c, q, r, p0, 50)
    k = 30
    i_kc = np.eye(a.shape[0]) - gain[k] @ c
    short = i_kc @ p_pred[k]
    assert np.max(np.abs(p_filt[k] - short)) / np.max(np.abs(short)) < TOL


def test_filter_matches_the_offline_covariance_recursion() -> None:
    a, b, c, _, q, r, p0 = _setup()
    _, y, u = _simulate(60)
    gain, p_filt, _ = kalman_covariance_recursion(a, c, q, r, p0, len(y))
    kf = KalmanFilter(a, b, c, q, r)
    kf.reset(np.zeros((a.shape[0], 1)), p0)
    for k in range(len(y)):
        kf.step(y[k], u[k])
        assert np.max(np.abs(kf.gain - gain[k])) < TOL
    assert np.max(np.abs(kf.p - (a @ p_filt[-1] @ a.T + q))) < TOL


def test_matches_batch_weighted_least_squares() -> None:
    """The recursion is the recursive solution of one weighted least-squares problem."""
    a, b, c, g, q, r, p0 = _setup()
    n_steps = 30
    x_true, y, u = _simulate(n_steps + 1)
    n, m_w = a.shape[0], g.shape[1]
    x0_hat = np.zeros((n, 1))
    q_w = np.array([[0.5**2]])

    kf = KalmanFilter(a, b, c, q, r)
    kf.reset(x0_hat, p0)
    for k in range(n_steps):
        kf.step(y[k], u[k])
    x_rec, p_rec = kf.update(y[n_steps]), kf.p

    # dense smoothing problem over z = [x(0), w(0..N-1)]
    n_z = n + m_w * n_steps
    f_map = [np.hstack([np.eye(n), np.zeros((n, m_w * n_steps))])]
    f_in = [np.zeros((n, 1))]
    for k in range(n_steps):
        f_k = a @ f_map[k]
        f_k[:, n + m_w * k: n + m_w * (k + 1)] += g
        f_map.append(f_k)
        f_in.append(a @ f_in[k] + b @ u[k])
    rows, rhs = [], []
    w_prior = np.linalg.inv(np.linalg.cholesky(p0))
    rows.append(np.hstack([w_prior, np.zeros((n, m_w * n_steps))]))
    rhs.append(w_prior @ x0_hat)
    w_proc = np.linalg.inv(np.linalg.cholesky(q_w))
    for k in range(n_steps):
        row = np.zeros((m_w, n_z))
        row[:, n + m_w * k: n + m_w * (k + 1)] = w_proc
        rows.append(row)
        rhs.append(np.zeros((m_w, 1)))
    w_meas = np.linalg.inv(np.linalg.cholesky(r))
    for k in range(n_steps + 1):
        rows.append(w_meas @ c @ f_map[k])
        rhs.append(w_meas @ (y[k] - c @ f_in[k]))
    matrix, target = np.vstack(rows), np.vstack(rhs)
    z = np.linalg.lstsq(matrix, target, rcond=None)[0]
    x_batch = f_map[n_steps] @ z + f_in[n_steps]
    p_batch = f_map[n_steps] @ np.linalg.inv(matrix.T @ matrix) @ f_map[n_steps].T

    assert np.max(np.abs(x_batch - x_rec)) / np.max(np.abs(x_rec)) < TOL
    assert np.max(np.abs(p_batch - p_rec)) / np.max(np.abs(p_rec)) < TOL


def test_statistical_consistency_over_many_realizations() -> None:
    """The reported P is the real error covariance and the NIS averages the number of sensors."""
    a, b, c, g, q, r, p0 = _setup()
    n_steps, n_mc = 150, 3000
    n, p = a.shape[0], c.shape[0]
    gain, p_filt, p_pred = kalman_covariance_recursion(a, c, q, r, p0, n_steps)
    rng = np.random.default_rng(11)
    sigma_v = np.sqrt(np.diag(r))
    x0_hat = np.zeros((n, 1))

    x = x0_hat + np.linalg.cholesky(p0) @ rng.normal(size=(n_mc, n, 1))
    x_hat = np.tile(x0_hat, (n_mc, 1, 1))
    u = rng.normal(0.0, 0.5, (n_steps, b.shape[1], 1))
    error = np.zeros((n_steps, n_mc, n))
    nis = np.zeros((n_steps, n_mc))
    for k in range(n_steps):
        y = c @ x + sigma_v[:, None] * rng.normal(size=(n_mc, p, 1))
        eps = y - c @ x_hat
        s_inv = np.linalg.inv(c @ p_pred[k] @ c.T + r)
        nis[k] = np.einsum("mi,ij,mj->m", eps[:, :, 0], s_inv, eps[:, :, 0])
        x_hat = x_hat + gain[k] @ eps
        error[k] = (x - x_hat)[:, :, 0]
        x = a @ x + b @ u[k] + g * (0.5 * rng.normal(size=(n_mc, 1, 1)))
        x_hat = a @ x_hat + b @ u[k]

    k_eval = 120
    ratio = np.diag(np.cov(error[k_eval].T)) / np.diag(p_filt[k_eval])
    assert np.max(np.abs(ratio - 1.0)) < 0.08      # sampling error of a variance over 3000 runs
    assert abs(nis[40:].mean() - p) < 0.05


def test_predictor_gain_and_observer_eigenvalues() -> None:
    a, b, c, _, q, r, p0 = _setup()
    kf = KalmanFilter(a, b, c, q, r)
    kf.reset(np.zeros((a.shape[0], 1)), p0)
    for _ in range(300):
        kf.step(np.zeros((c.shape[0], 1)))
    l_gain = kf.predictor_gain()
    assert np.allclose(l_gain, a @ kf.gain)
    assert np.max(np.abs(np.linalg.eigvals(a - l_gain @ c))) < 1.0


def test_step_returns_the_filtered_estimate_and_scalars_are_accepted() -> None:
    a = np.array([[0.9]])
    b = np.array([[0.1]])
    c = np.array([[1.0]])
    kf = KalmanFilter(a, b, c, np.array([[0.01]]), np.array([[0.25]]))
    kf.reset(np.zeros((1, 1)), np.array([[1.0]]))
    x_filtered = kf.step(1.0, 0.5)
    assert x_filtered.shape == (1, 1)
    assert 0.0 < float(x_filtered[0, 0]) < 1.0
    assert float(kf.x[0, 0]) == pytest.approx(0.9 * float(x_filtered[0, 0]) + 0.05)


def test_rejects_inconsistent_shapes() -> None:
    a = np.eye(2)
    with pytest.raises(ValueError):
        KalmanFilter(a, np.ones((2, 1)), np.array([[1.0, 0.0]]), np.eye(3), np.eye(1))
    with pytest.raises(ValueError):
        KalmanFilter(np.ones((2, 3)), np.ones((2, 1)), np.array([[1.0, 0.0]]), np.eye(2), np.eye(1))
    with pytest.raises(ValueError):
        kalman_covariance_recursion(a, np.array([[1.0, 0.0]]), np.eye(2), np.eye(1), np.eye(2), 0)


# ---------------------------------------------------------------------------
# Steady-state filter (notebook kalman/steady_state_kalman.ipynb)
# ---------------------------------------------------------------------------
def test_both_dare_solvers_agree_and_leave_no_residual() -> None:
    a, _, c, _, q, r, _ = _setup()
    p_pencil, k_pencil, l_pencil = steady_state_kalman_gain(a, c, q, r)
    p_iter, _, _ = steady_state_kalman_gain(a, c, q, r, method="iteration")
    scale = np.max(np.abs(p_pencil))

    def residual(p: np.ndarray) -> float:
        s = c @ p @ c.T + r
        res = a @ p @ a.T - a @ p @ c.T @ np.linalg.solve(s, c @ p @ a.T) + q - p
        return float(np.max(np.abs(res)) / scale)

    assert residual(p_pencil) < TOL
    assert residual(p_iter) < TOL
    assert np.max(np.abs(p_pencil - p_iter)) / scale < TOL
    assert np.max(np.abs(p_pencil - p_pencil.T)) / scale < TOL
    assert np.min(np.linalg.eigvalsh(p_pencil)) > -1e-12
    assert np.allclose(l_pencil, a @ k_pencil)
    assert np.max(np.abs(np.linalg.eigvals(a - l_pencil @ c))) < 1.0


def test_steady_state_solution_matches_scipy_and_the_recursion() -> None:
    a, _, c, _, q, r, p0 = _setup()
    p_cov, _, _ = steady_state_kalman_gain(a, c, q, r)
    p_are = solve_discrete_are(a.T, c.T, q, r)
    _, _, p_pred = kalman_covariance_recursion(a, c, q, r, p0, 600)
    scale = np.max(np.abs(p_cov))
    assert np.max(np.abs(p_cov - p_are)) / scale < TOL
    assert np.max(np.abs(p_cov - p_pred[-1])) / scale < TOL


def test_lyapunov_covariance_equals_the_riccati_solution_and_is_minimal() -> None:
    a, _, c, _, q, r, _ = _setup()
    p_cov, _, l_gain = steady_state_kalman_gain(a, c, q, r)
    pi_opt = stationary_error_covariance(a, c, q, r, l_gain)
    assert np.max(np.abs(pi_opt - p_cov)) / np.max(np.abs(p_cov)) < TOL

    trace_opt = np.trace(pi_opt)
    for alpha in (0.6, 0.8, 0.9, 1.1, 1.3, 1.8):
        pi_alpha = stationary_error_covariance(a, c, q, r, alpha * l_gain)
        assert np.trace(pi_alpha) > trace_opt


def test_stationary_error_covariance_rejects_an_unstable_gain() -> None:
    a, _, c, _, q, r, _ = _setup()
    _, _, l_gain = steady_state_kalman_gain(a, c, q, r)
    with pytest.raises(ValueError):
        stationary_error_covariance(a, c, q, r, 3.0 * l_gain)
    with pytest.raises(ValueError):
        steady_state_kalman_gain(a, c, q, r, method="schur")


def test_stationary_filter_reaches_the_same_estimate_as_the_recursion() -> None:
    a, b, c, _, q, r, p0 = _setup()
    _, y, u = _simulate(400)
    kf = KalmanFilter(a, b, c, q, r)
    kf.reset(np.zeros((a.shape[0], 1)), p0)
    x_var = np.array([kf.step(y[k], u[k]) for k in range(len(y))])[:, :, 0]

    ss = StationaryKalmanFilter.design(a, b, c, q, r)
    x_const = np.array([ss.step(y[k], u[k]) for k in range(len(y))])[:, :, 0]

    # The transient differs; once the recursion has converged the two agree.
    assert np.max(np.abs(x_const[200:] - x_var[200:])) < 1e-8
    assert np.max(np.abs(x_const[:5] - x_var[:5])) > 1e-3


def test_stationary_filter_error_covariance_matches_the_lyapunov_prediction() -> None:
    a, b, c, g, q, r, _ = _setup()
    n, p = a.shape[0], c.shape[0]
    p_cov, _, l_gain = steady_state_kalman_gain(a, c, q, r)
    rng = np.random.default_rng(5)
    sigma_v = np.sqrt(np.diag(r))
    n_mc, n_burn, n_keep = 3000, 120, 200
    x = np.zeros((n_mc, n, 1))
    x_hat = np.zeros((n_mc, n, 1))
    acc = np.zeros((n, n))
    for k in range(n_burn + n_keep):
        y = c @ x + sigma_v[:, None] * rng.normal(size=(n_mc, p, 1))
        if k >= n_burn:
            e = (x - x_hat)[:, :, 0]
            acc += e.T @ e / (n_mc * n_keep)
        x_hat = a @ x_hat + l_gain @ (y - c @ x_hat)
        x = a @ x + g * (0.5 * rng.normal(size=(n_mc, 1, 1)))
    ratio = np.diag(acc) / np.diag(p_cov)
    assert np.max(np.abs(ratio - 1.0)) < 0.08

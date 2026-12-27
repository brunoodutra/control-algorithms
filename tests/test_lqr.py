"""Tests for control_algorithms.lqr, replicating the checks of Section 6 of the notebook."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from control_algorithms.lqr import IncrementalLqr, discrete_lqr, finite_horizon_lqr, incremental_model
from control_algorithms.plants import inverted_pendulum_cart, quanser_2dof
from control_algorithms.utils.simulate import c2d_zoh

C = np.array([[1.0, 0.0]])


def _plant() -> tuple[np.ndarray, np.ndarray]:
    return c2d_zoh(np.array([[0.0, 1.0], [-4.0, -1.2]]), np.array([[0.0], [4.0]]), 0.1)


def _problem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a, b = incremental_model(*_plant(), C)
    return a, b, np.diag([0.0, 0.0, 1.0]), np.array([[1.0]])


def _mimo() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    plant = quanser_2dof()
    return np.asarray(plant.A), np.asarray(plant.B), np.diag([10.0, 10.0, 1.0, 1.0]), np.diag([0.1, 0.2])


@pytest.mark.parametrize("problem", [_problem, _mimo])
def test_stationary_gain_matches_scipy(problem) -> None:
    a, b, q, r = problem()
    k_gain, p, poles = discrete_lqr(a, b, q, r)
    p_ref = solve_discrete_are(a, b, q, r)
    k_ref = np.linalg.solve(r + b.T @ p_ref @ b, b.T @ p_ref @ a)
    np.testing.assert_allclose(p, p_ref, rtol=1e-8, atol=1e-10 * np.max(p_ref))
    np.testing.assert_allclose(k_gain, k_ref, atol=1e-9 * np.max(np.abs(k_ref)))
    assert np.max(np.abs(poles)) < 1.0


def test_stationary_gain_stabilizes_an_unstable_plant() -> None:
    _, plant = inverted_pendulum_cart()
    _, _, poles = discrete_lqr(plant.A, plant.B, np.eye(4), 1.0)
    assert np.max(np.abs(np.linalg.eigvals(plant.A))) > 1.0 > np.max(np.abs(poles))


def test_finite_horizon_converges_to_the_stationary_gain() -> None:
    a, b, q, r = _problem()
    k_gain, p, _ = discrete_lqr(a, b, q, r)
    gains, p_seq = finite_horizon_lqr(a, b, q, r, q, 400)
    np.testing.assert_allclose(gains[0], k_gain, rtol=1e-9)
    np.testing.assert_allclose(p_seq[0], p, rtol=1e-9)


@pytest.mark.parametrize("problem", [_problem, _mimo])
def test_finite_horizon_matches_the_stacked_least_squares(problem) -> None:
    a, b, q, r = problem()
    n, m = b.shape
    horizon, p_final, x0 = 15, 3.0 * np.eye(n), np.arange(1.0, n + 1.0)
    phi = np.vstack([np.linalg.matrix_power(a, i + 1) for i in range(horizon)])
    gamma = np.zeros((n * horizon, m * horizon))
    for i in range(horizon):
        for j in range(i + 1):
            gamma[n * i : n * (i + 1), m * j : m * (j + 1)] = np.linalg.matrix_power(a, i - j) @ b
    q_bar = np.kron(np.eye(horizon), q)
    q_bar[-n:, -n:] = p_final
    hessian = gamma.T @ q_bar @ gamma + np.kron(np.eye(horizon), r)
    u_batch = -np.linalg.solve(hessian, gamma.T @ q_bar @ phi @ x0).reshape(horizon, m)
    gains, p_seq = finite_horizon_lqr(a, b, q, r, p_final, horizon)
    x, cost = x0.copy(), 0.0
    for k in range(horizon):
        u = -gains[k] @ x
        np.testing.assert_allclose(u, u_batch[k], atol=1e-9 * np.max(np.abs(u_batch)))
        cost += x @ q @ x + u @ r @ u
        x = a @ x + b @ u
    assert cost + x @ p_final @ x == pytest.approx(x0 @ p_seq[0] @ x0, rel=1e-10)


def _run(controller: IncrementalLqr, reference: float, disturbance: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    a, b = _plant()
    x, y, u = np.zeros(2), np.zeros(n_steps), np.zeros(n_steps)
    for k in range(n_steps):
        y[k] = (C @ x).item()
        u[k] = controller.step(x, reference).item()
        x = a @ x + b.ravel() * (u[k] + disturbance)
    return y, u


def test_incremental_law_removes_the_offset_of_a_load_disturbance() -> None:
    _, _, q, r = _problem()
    y, u = _run(IncrementalLqr.design(*_plant(), C, q, r), 1.0, 0.3, 300)
    assert y[-1] == pytest.approx(1.0, abs=1e-8)
    assert u[-1] == pytest.approx(0.7, abs=1e-8)


def test_incremental_law_respects_limits_and_recovers() -> None:
    _, _, q, r = _problem()
    controller = IncrementalLqr.design(*_plant(), C, q, r, u_min=0.0, u_max=1.05)
    y, u = _run(controller, 1.0, 0.0, 300)
    assert u.min() >= 0.0 and u.max() <= 1.05
    assert y[-1] == pytest.approx(1.0, abs=1e-6)


def test_missing_output_weight_is_rejected() -> None:
    a, b, _, r = _problem()
    with pytest.raises(ValueError):
        discrete_lqr(a, b, np.diag([1.0, 1.0, 0.0]), r)          # the integrator is not seen by q


def test_wrong_shapes_are_rejected() -> None:
    a, b, q, r = _problem()
    with pytest.raises(ValueError):
        discrete_lqr(a, b, np.ones(3), r)
    with pytest.raises(ValueError):
        finite_horizon_lqr(a, b, q, r, np.ones(3), 5)
    with pytest.raises(ValueError):
        incremental_model(a, b, C)


@pytest.mark.parametrize("delay", [1, 2, 3, 5, 10])
def test_stationary_gain_with_input_delay(delay: int) -> None:
    """Dead time gives repeated poles at zero, where an eigenvector basis breaks down."""
    a_p, b_p = _plant()
    n = 2 + delay
    a, b = np.zeros((n, n)), np.zeros((n, 1))
    a[:2, :2], a[:2, 2] = a_p, b_p[:, 0]
    a[2 : n - 1, 3:n] = np.eye(delay - 1)
    b[-1] = 1.0
    a_aug, b_aug = incremental_model(a, b, np.hstack([C, np.zeros((1, delay))]))
    q = np.diag(np.r_[np.zeros(n), 1.0])
    k_gain, p, _ = discrete_lqr(a_aug, b_aug, q, 1.0)
    p_ref = solve_discrete_are(a_aug, b_aug, q, np.eye(1))
    k_ref = np.linalg.solve(1.0 + b_aug.T @ p_ref @ b_aug, b_aug.T @ p_ref @ a_aug)
    np.testing.assert_allclose(p, p_ref, atol=1e-9 * np.max(p_ref))
    np.testing.assert_allclose(k_gain, k_ref, atol=1e-9 * np.max(np.abs(k_ref)))

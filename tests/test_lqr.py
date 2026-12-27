"""Tests for control_algorithms.lqr, replicating the checks of Section 6 of the notebook."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from control_algorithms.lqr import (
    IncrementalLqr,
    LqgController,
    StateSpaceServo,
    discrete_lqr,
    finite_horizon_lqr,
    incremental_model,
    lqg_cost,
)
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


# ---------------------------------------------------------------------------
# LQG
# ---------------------------------------------------------------------------
def _lqg_problem() -> tuple[np.ndarray, ...]:
    """Inverted pendulum, cart position and angle measured, noise force on the cart."""
    _, plant = inverted_pendulum_cart(ts=0.02)
    a, b = np.asarray(plant.A), np.asarray(plant.B)
    c = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    return a, b, c, np.diag([10.0, 0.0, 10.0, 0.0]), np.array([[0.1]]), 0.05**2 * b @ b.T, np.diag([0.002, 0.005]) ** 2


def _closed_loop(controller: LqgController) -> np.ndarray:
    ac, bc, cc, dc = controller.compensator()
    a, b, c = controller.a, controller.b, controller.c
    return np.block([[a + b @ dc @ c, b @ cc], [bc @ c, ac]])


def test_lqg_poles_are_those_of_regulator_and_filter() -> None:
    a, b, c, q, r, q_noise, r_noise = _lqg_problem()
    controller = LqgController.design(a, b, c, q, r, q_noise, r_noise)
    separate = np.r_[
        np.linalg.eigvals(a - b @ controller.k_gain), np.linalg.eigvals(a - a @ controller.k_filter @ c)
    ]
    np.testing.assert_allclose(np.poly(_closed_loop(controller)), np.poly(separate), atol=1e-9)


def test_lqg_cost_matches_the_closed_loop_covariance() -> None:
    a, b, c, q, r, q_noise, r_noise = _lqg_problem()
    controller = LqgController.design(a, b, c, q, r, q_noise, r_noise)
    _, bc, cc, dc = controller.compensator()
    m = _closed_loop(controller)
    v = np.vstack([b @ dc, bc])                                  # sensor noise into [x; x_pred]
    noise = v @ r_noise @ v.T
    noise[:4, :4] += q_noise
    cov = np.linalg.solve(np.eye(64) - np.kron(m, m), noise.ravel()).reshape(8, 8)
    u_row = np.hstack([dc @ c, cc])
    cost = np.trace(q @ cov[:4, :4]) + np.trace(r @ (u_row @ cov @ u_row.T + dc @ r_noise @ dc.T))
    assert sum(lqg_cost(a, b, c, q, r, q_noise, r_noise)) == pytest.approx(cost, rel=1e-8)


def test_lqg_step_equals_the_compensator_form() -> None:
    controller = LqgController.design(*_lqg_problem())
    ac, bc, cc, dc = controller.compensator()
    z = np.zeros(4)
    for y in np.random.default_rng(4).normal(0.0, 0.01, (60, 2)):
        np.testing.assert_allclose(controller.step(y), cc @ z + dc @ y, atol=1e-11)
        z = ac @ z + bc @ y


def test_lqg_filter_receives_the_saturated_input() -> None:
    a, b, c, *rest = _lqg_problem()
    controller = LqgController.design(a, b, c, *rest, u_min=-1.0, u_max=1.0)
    u = controller.step([0.0, 0.3])
    assert abs(u.item()) == 1.0
    np.testing.assert_allclose(controller.x_pred, a @ controller.x_hat + b @ u)


def test_lqg_rejects_wrong_shapes() -> None:
    a, b, c, q, r, q_noise, r_noise = _lqg_problem()
    with pytest.raises(ValueError):
        LqgController.design(a, b, c, q, r, q_noise, np.diag(r_noise))
    with pytest.raises(ValueError):
        LqgController(a, b, c, np.zeros((1, 4)), np.zeros((2, 4)))


# ---------------------------------------------------------------------------
# Two-degree-of-freedom servo
# ---------------------------------------------------------------------------
def _servo(state_weight: float = 1.0, k_model: np.ndarray | None = None, **limits: float) -> StateSpaceServo:
    a, b, _, r = _mimo()
    c = np.asarray(quanser_2dof().C)
    if k_model is None:
        k_model, _, _ = discrete_lqr(a, b, np.diag([5.0, 5.0, 1.0, 1.0]), np.eye(2))
    q = state_weight * np.diag([10.0, 10.0, 1.0, 1.0])
    return StateSpaceServo.design(a, b, c, q, r, 1e-4 * b @ b.T, 1e-3 * np.eye(2), 1e-6 * np.eye(2), k_model, **limits)


def _run_servo(servo: StateSpaceServo, disturbance: np.ndarray, gain: float = 1.0, n_steps: int = 600) -> np.ndarray:
    x, y = np.zeros(4), np.zeros((n_steps, 2))
    for k in range(n_steps):
        y[k] = servo.c @ x
        u = servo.step(y[k], [0.3, -0.2])
        x = servo.a @ x + gain * servo.b @ (u + disturbance)
    return y


def test_servo_reference_response_does_not_depend_on_the_feedback() -> None:
    slow, fast = _servo(0.01), _servo(10.0)
    y_slow, y_fast = _run_servo(slow, np.zeros(2)), _run_servo(fast, np.zeros(2))
    x, y_model = np.zeros(4), np.zeros_like(y_slow)
    for k in range(len(y_model)):
        y_model[k] = slow.c @ x
        x = slow.a @ x + slow.b @ (-slow.k_model @ x + slow.n_model @ [0.3, -0.2])
    np.testing.assert_allclose(y_slow, y_model, atol=1e-10)
    np.testing.assert_allclose(y_fast, y_model, atol=1e-10)


@pytest.mark.parametrize("gain", [1.0, 1.2])
def test_servo_removes_the_offset_of_a_constant_disturbance(gain: float) -> None:
    y = _run_servo(_servo(), np.array([0.5, -0.8]), gain)
    np.testing.assert_allclose(y[-1], [0.3, -0.2], atol=1e-6)


def test_servo_recovers_from_saturation() -> None:
    y = _run_servo(_servo(u_min=-1.0, u_max=1.0), np.array([0.2, -0.3]), n_steps=1500)
    np.testing.assert_allclose(y[-1], [0.3, -0.2], atol=1e-6)


def test_servo_rejects_an_unstable_reference_model() -> None:
    with pytest.raises(ValueError):
        _servo(k_model=np.zeros((2, 4)))

"""Tests of the minimum variance and generalized minimum variance module."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from control_algorithms.gmv import (
    StateFeedbackGmv,
    generalized_minimum_variance,
    gmv_poles,
    innovation_form,
    loop_shaping_weight,
    minimum_variance,
    noise_polynomial,
    performance_index,
)

A = np.array([1.0, -0.8])
B = np.array([0.2, 0.05])
C = np.array([1.0, -0.4])
NK = 4
E = np.array([1.0, 1.4, 1.72, 1.976])
PENDULUM = np.array([1.0, -1.884, 0.923])


def simulate(step, noise: np.ndarray, r: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Closed loop on ``A y = q^-nk B u + C e / Delta``."""
    disturbance = np.cumsum(np.convolve(C, noise)[: noise.size])
    y, u = np.zeros(noise.size), np.zeros(noise.size)
    for k in range(noise.size):
        y[k] = disturbance[k] - (A[1] * y[k - 1] if k else 0.0)
        y[k] += sum(B[i] * u[k - NK - i] for i in range(2) if k >= NK + i)
        u[k] = step(y[k], r)
    return y, u


@pytest.mark.parametrize("weight", [0.0, 0.2, 2.0])
def test_generalized_output_is_the_prediction_error(weight: float) -> None:
    noise = np.random.default_rng(0).standard_normal(1500)
    y, u = simulate(generalized_minimum_variance(A, B, C, NK, weight).step, noise)
    phi = y[NK:] + weight * np.diff(u, prepend=0.0)[:-NK]
    assert np.max(np.abs(phi - np.convolve(E, noise)[NK:1500])) < 1e-9
    assert minimum_variance(A, C, NK) == pytest.approx(np.sum(E**2), rel=1e-12)


def test_poles() -> None:
    for weight in (0.1, 2.0):
        controller = generalized_minimum_variance(A, B, C, NK, weight)
        expected = np.sort(np.abs(gmv_poles(A, B, weight)))[::-1]
        found = np.sort(np.abs(controller.poles))[::-1][: expected.size]
        assert np.allclose(found, expected, atol=1e-9)
    # Pendulum: a larger weight destabilizes the loop before stabilizing it again.
    a, b = PENDULUM, np.array([0.0155, 0.0151])
    radius = [np.max(np.abs(gmv_poles(a, b, weight))) for weight in (0.001, 0.1, 20.0)]
    assert radius[0] < 1.0 < radius[1] and radius[2] < 1.0


def test_weight_follows_the_static_gain_and_not_b0() -> None:
    a, b = np.array([1.0, -1.5, 0.56]), np.array([-0.05, 0.11])          # starts down, ends up
    assert np.max(np.abs(gmv_poles(a, b, 5.0))) < 1.0
    for weight in (-0.01, -0.1, -1.0, -5.0, -100.0):
        roots = gmv_poles(a, b, weight)
        assert np.any((np.abs(roots.imag) < 1e-9) & (roots.real > 1.0))


def test_performance_index() -> None:
    noise = 0.5 * np.random.default_rng(1).standard_normal(8000)
    y, _ = simulate(generalized_minimum_variance(A, B, C, NK, 0.0).step, noise)
    index, minimum = performance_index(y, NK)
    assert index > 0.98 and minimum == pytest.approx(0.25 * np.sum(E**2), rel=0.05)
    state = [0.0, 0.0]

    def pi_law(y_k: float, r: float) -> float:
        error = r - y_k
        state[0] += 0.5 * (error - state[1]) + 0.05 * error
        state[1] = error
        return state[0]

    slow, _ = simulate(pi_law, noise)
    index, minimum = performance_index(slow, NK)
    assert index < 0.3 and minimum == pytest.approx(0.25 * np.sum(E**2), rel=0.05)
    with pytest.raises(ValueError):
        performance_index(slow[:50], NK)
    with pytest.raises(ValueError):
        performance_index(slow, 0)


def test_noise_polynomial_is_the_spectral_factor() -> None:
    q, r = 0.3, 0.7
    c, variance = noise_polynomial(A, B, q, r)
    a_tilde = np.convolve(A, [1.0, -1.0])
    assert np.max(np.abs(np.roots(c))) < 1.0
    # C(z) C(1/z) var = B(z) B(1/z) q + A~(z) A~(1/z) r, compared coefficient by coefficient.
    total = r * np.convolve(a_tilde, a_tilde[::-1])
    total[1:-1] += q * np.convolve(B, B[::-1])
    assert np.allclose(variance * np.convolve(c, c[::-1]), total, atol=1e-10)


def _lqr(a_ss: np.ndarray, b_ss: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    q = np.diag(np.eye(a_ss.shape[0])[0])
    p = solve_discrete_are(a_ss, b_ss, q, np.array([[r]]))
    return np.linalg.solve(r + b_ss.T @ p @ b_ss, b_ss.T @ p @ a_ss), p


def test_loop_shaping_weight() -> None:
    a_ss, b_ss, _ = innovation_form(PENDULUM, np.array([0.0155, 0.0151]), np.array([1.0, -0.8672]))
    gain, p = _lqr(a_ss, b_ss, 0.5)
    w = loop_shaping_weight(a_ss, b_ss, gain, 0.5)
    assert np.allclose(w, b_ss.T @ p, rtol=1e-8)
    other = np.array([[3.0, 2.0, 1.0]])
    w = loop_shaping_weight(a_ss, b_ss, other, 0.5)
    assert np.allclose(np.linalg.solve(w @ b_ss + 0.5, w @ a_ss), other, rtol=1e-9)


def test_state_feedback_equals_lqr_of_the_delayed_model() -> None:
    a_ss, b_ss, g_ss = innovation_form(A, B, C)
    n, r = a_ss.shape[0], 0.3
    # State: x(k), then the moves already applied that did not arrive yet.
    big_a, big_b = np.zeros((n + NK - 1, n + NK - 1)), np.zeros((n + NK - 1, 1))
    big_a[:n, :n], big_a[:n, n] = a_ss, b_ss[:, 0]
    big_a[n:-1, n + 1 :] = np.eye(NK - 2)
    big_b[-1] = 1.0
    big_gain, _ = _lqr(big_a, big_b, r)
    gain, _ = _lqr(a_ss, b_ss, r)
    controller = StateFeedbackGmv(A, B, C, NK, gain)
    noise = np.random.default_rng(2).standard_normal(400)
    y, u = simulate(controller.step, noise)
    # Time update after the measurement: the filtered state x + A^-1 G eps.
    x, moves, expected = np.zeros(n), np.zeros(NK - 1), np.zeros(noise.size)
    for k in range(noise.size):
        eps = y[k] - x[0]
        filtered = x + np.linalg.solve(a_ss, g_ss[:, 0]) * eps
        expected[k] = -(big_gain @ np.append(filtered, moves))[0]
        x = a_ss @ filtered + b_ss[:, 0] * moves[0]
        moves = np.append(moves[1:], expected[k])
    assert np.max(np.abs(np.diff(u, prepend=0.0) - expected)) < 1e-8


def test_state_feedback_reference_limits_and_errors() -> None:
    a_ss, b_ss, _ = innovation_form(A, B, C)
    gain, _ = _lqr(a_ss, b_ss, 0.3)
    controller = StateFeedbackGmv(A, B, C, NK, gain, u_max=1.0)
    y, u = simulate(controller.step, np.zeros(200), r=1.0)
    assert y[-1] == pytest.approx(1.0, abs=1e-9) and u.max() <= 1.0
    assert np.max(np.abs(controller.poles)) < 1.0
    controller.reset(y0=1.0, u0=0.8)
    assert controller.step(1.0, 1.0) == pytest.approx(0.8, abs=1e-12)
    for options in (dict(nk=0), dict(gain=np.ones(5)), dict(c=np.array([1.0, -1.5])), dict(u_min=2.0, u_max=1.0)):
        with pytest.raises(ValueError):
            StateFeedbackGmv(**{**dict(a=A, b=B, c=C, nk=NK, gain=gain), **options})

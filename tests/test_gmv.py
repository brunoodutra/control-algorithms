"""Tests of the minimum variance and generalized minimum variance module."""

from __future__ import annotations

import numpy as np
import pytest

from control_algorithms.gmv import generalized_minimum_variance, gmv_poles, minimum_variance, performance_index

A = np.array([1.0, -0.8])
B = np.array([0.2, 0.05])
C = np.array([1.0, -0.4])
NK = 4
E = np.array([1.0, 1.4, 1.72, 1.976])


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
    a, b = np.array([1.0, -1.884, 0.923]), np.array([0.0155, 0.0151])
    radius = [np.max(np.abs(gmv_poles(a, b, weight))) for weight in (0.001, 0.1, 20.0)]
    assert radius[0] < 1.0 < radius[1] and radius[2] < 1.0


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

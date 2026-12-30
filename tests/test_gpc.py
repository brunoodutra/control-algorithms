"""Tests of the generalized predictive control module."""

from __future__ import annotations

import numpy as np
import pytest

from control_algorithms.gpc import GeneralizedPredictiveControl, diophantine
from control_algorithms.mpc import UnrestrictedHorizonController

A = np.array([1.0, -1.5, 0.7])
B = np.array([1.0, 0.5])
T = np.array([1.0, -0.6, 0.2])


def simulate(step, samples: int = 80, nk: int = 2, noise: float = 0.0, load: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Closed loop on ``A y = q^-nk B u`` with noise in the measurement and a load at the input."""
    w = noise * np.random.default_rng(0).standard_normal(samples)
    y, u = np.zeros(samples), np.zeros(samples)
    for k in range(samples):
        y[k] = -sum(A[i] * y[k - i] for i in range(1, 3) if k >= i)
        y[k] += sum(B[i] * (u[k - nk - i] + load * (k > samples // 2)) for i in range(2) if k >= nk + i)
        u[k] = step(y[k] + w[k], 1.0 if k >= 5 else 0.0)
    return y, u


@pytest.mark.parametrize("c", [np.array([1.0]), T, np.array([1.0, -0.5, 0.1, 0.05, 0.02])])
def test_diophantine_by_multiplication(c: np.ndarray) -> None:
    a = np.convolve(A, [1.0, -1.0])
    e, f = diophantine(a, c, 12)
    for j in range(1, 13):
        total = np.zeros(40)
        product = np.convolve(e[:j], a)
        total[: product.size] += product
        total[j : j + f.shape[1]] += f[j - 1]
        assert np.allclose(total[: c.size], c, atol=1e-11) and np.max(np.abs(total[c.size :])) < 1e-10


@pytest.mark.parametrize("nk", [1, 2, 4])
@pytest.mark.parametrize("n1", [1, 3])
def test_moves_equal_innovation_form_prediction(nk: int, n1: int) -> None:
    n2, nu, weight = 12, 4, 0.3
    gpc = GeneralizedPredictiveControl(A, B, nk, n1, n2, nu, weight, T)
    # x(k+1) = Phi x + Bz du + Gamma eps, y = x_1 + eps, with the delay in the numerator.
    a = np.convolve(A, [1.0, -1.0])
    bz = np.concatenate([np.zeros(nk - 1), B])
    n = max(a.size - 1, bz.size, T.size - 1)
    a, bz, t = (np.append(v, np.zeros(m - v.size)) for v, m in ((a, n + 1), (bz, n), (T, n + 1)))
    phi, gamma = np.hstack([-a[1:, None], np.eye(n)[:, : n - 1]]), t[1:] - a[1:]
    powers = [np.linalg.matrix_power(phi, i)[0] for i in range(n2 + 1)]
    g = np.array([[powers[j - 1 - i] @ bz if j > i else 0.0 for i in range(nu)] for j in range(n1, n2 + 1)])
    assert np.allclose(gpc.g, g, atol=1e-11)
    gain = np.linalg.solve(g.T @ g + weight * np.eye(nu), g.T)[0]
    x, u = np.zeros(n), 0.0

    def reference_law(y: float, r: float) -> float:
        nonlocal x, u
        eps = y - x[0]
        free = np.array([powers[j] @ x + powers[j - 1] @ gamma * eps for j in range(n1, n2 + 1)])
        du = float(gain @ (r - free))
        x, u = phi @ x + bz * du + gamma * eps, u + du
        return u

    ours = simulate(gpc.step, nk=nk, noise=0.1, load=-0.3)
    assert np.max(np.abs(np.array(ours) - simulate(reference_law, nk=nk, noise=0.1, load=-0.3))) < 1e-9


def test_one_prediction_one_move_is_uhpc() -> None:
    uhpc = UnrestrictedHorizonController(A, B, T, 2, 6, 0.3)
    gpc = GeneralizedPredictiveControl(A, B, 2, 6, 6, 1, 0.3 * uhpc.h, T)
    assert np.max(np.abs(np.array(simulate(gpc.step, noise=0.1)) - simulate(uhpc.step, noise=0.1))) < 1e-10


def test_poles_and_steady_state() -> None:
    gpc = GeneralizedPredictiveControl(A, B, 2, 2, 12, 3, 0.3, T)
    assert np.max(np.abs(gpc.poles)) < 1.0
    for root in np.roots(T):
        assert np.min(np.abs(gpc.poles - root)) < 1e-8
    assert abs(simulate(gpc.step, 160, load=-0.3)[0][-1] - 1.0) < 1e-9
    gpc.reset(y0=2.0, u0=1.5)
    assert gpc.step(2.0, 2.0) == pytest.approx(1.5, abs=1e-12)


@pytest.mark.parametrize("t", [None, T])
def test_rst_form(t: np.ndarray | None) -> None:
    gpc = GeneralizedPredictiveControl(A, B, 2, 2, 12, 4, 0.3, t)
    rst = gpc.rst()
    assert np.max(np.abs(np.array(simulate(gpc.step, noise=0.1)) - simulate(lambda y, r: rst.step(r, y), noise=0.1))) < 1e-10
    # With one move, limiting the input inside the optimization and clipping it are the same thing.
    limited = GeneralizedPredictiveControl(A, B, 2, 2, 12, 1, 0.3, t, u_min=-0.1, u_max=0.12)
    rst = limited.rst()
    y, u = simulate(limited.step, noise=0.1)
    assert u.max() == 0.12
    assert np.max(np.abs(np.array((y, u)) - simulate(lambda y, r: rst.step(r, y), noise=0.1))) < 1e-9


def test_limits_and_known_future_reference() -> None:
    gpc = GeneralizedPredictiveControl(A, B, 2, 2, 12, 4, 0.05, u_max=0.2, du_max=0.05)
    y, u = simulate(gpc.step)
    assert u.max() <= 0.2 and np.diff(u, prepend=0.0).max() <= 0.05 + 1e-12
    free = GeneralizedPredictiveControl(A, B, 2, 2, 12, 4, 0.05)
    assert free.step(0.0, np.append(np.zeros(5), np.ones(6))) != 0.0


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        diophantine(np.array([2.0, 1.0]), np.array([1.0]), 3)
    for options in (
        dict(nk=0), dict(n1=0), dict(n2=1), dict(nu=0), dict(weight=-1.0), dict(t_poly=np.array([1.0, -1.2])), dict(n1=8, n2=6)
    ):
        with pytest.raises(ValueError):
            GeneralizedPredictiveControl(**{**dict(a=A, b=B, nk=2, n1=1, n2=10, nu=2, weight=0.1), **options})
    unstable = np.array([1.0, -4.7707, 7.3891])
    with pytest.raises(ValueError, match="unstable"):
        GeneralizedPredictiveControl(unstable, np.array([1.22, 2.4]), 1, 1, 30, 3, 1.0)

"""Minimum variance and generalized minimum variance control (GMV).

Model, with ``Delta = 1 - q^-1`` and white noise ``e``::

    A(q^-1) y(k) = q^-nk B(q^-1) u(k) + C(q^-1) e(k) / Delta
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

from control_algorithms.gpc import diophantine
from control_algorithms.mpc import UnrestrictedHorizonController

__all__ = [
    "StateFeedbackGmv",
    "generalized_minimum_variance",
    "gmv_poles",
    "innovation_form",
    "loop_shaping_weight",
    "minimum_variance",
    "noise_polynomial",
    "performance_index",
]


def generalized_minimum_variance(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, nk: int, weight: float, u_min: float = -np.inf, u_max: float = np.inf
) -> UnrestrictedHorizonController:
    """Controller that minimizes the variance of ``phi(k+nk) = y(k+nk) - r(k+nk) + weight du(k)``.

    It is the :class:`~control_algorithms.mpc.UnrestrictedHorizonController` whose
    horizon is the delay. ``weight = 0`` gives the minimum variance controller, which
    needs all the zeros of the plant inside the unit circle.

    Parameters
    ----------
    a, b, c : np.ndarray
        Model polynomials in powers of ``q^-1``; ``a`` and ``c`` monic.
    nk : int
        Delay in samples, at least 1.
    weight : float
        Weight of the move in ``phi``. Use the sign of the static gain, which is not
        that of ``b[0]`` when the plant starts the wrong way. Check the attribute
        ``poles``: a larger weight is not always safer.
    u_min, u_max : float
        Input limits.
    """
    return UnrestrictedHorizonController(a, b, c, nk, nk, weight, u_min, u_max)


def gmv_poles(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    """Closed-loop poles, roots of ``B + weight A Delta``. They do not depend on the delay or on ``C``."""
    a_tilde, b = np.convolve(a, [1.0, -1.0]), np.atleast_1d(np.asarray(b, dtype=float))
    n = max(a_tilde.size, b.size)
    return np.roots(np.append(b, np.zeros(n - b.size)) + weight * np.append(a_tilde, np.zeros(n - a_tilde.size)))


def minimum_variance(a: np.ndarray, c: np.ndarray, nk: int) -> float:
    """Smallest output variance that any controller can reach, for noise of unit variance."""
    e, _ = diophantine(np.convolve(a, [1.0, -1.0]), c, nk)
    return float(np.sum(e**2))


def performance_index(y: np.ndarray, nk: int, order: int = 30) -> tuple[float, float]:
    """Minimum variance over actual variance, from output data of the closed loop in normal operation.

    The output is regressed on its own values ``nk`` or more samples old. What the
    regression does not explain is what no controller can remove.

    Parameters
    ----------
    y : np.ndarray, shape (n,)
        Output with a constant reference.
    nk : int
        Delay in samples, at least 1.
    order : int
        Number of past values in the regression.

    Returns
    -------
    index : float
        Between 0 and 1; 1 is minimum variance.
    minimum : float
        Estimate of the minimum variance.
    """
    y = np.asarray(y, dtype=float).ravel()
    y = y - y.mean()
    if nk < 1 or order < 1:
        raise ValueError("nk and order must be at least 1.")
    start = nk + order - 1
    if y.size < start + 5 * order:
        raise ValueError("y is too short for this order.")
    past = np.column_stack([y[start - nk - i : y.size - nk - i] for i in range(order)])
    target = y[start:]
    residual = target - past @ np.linalg.lstsq(past, target, rcond=None)[0]
    minimum = float(np.sum(residual**2) / (target.size - order))
    return minimum / float(np.mean(target**2)), minimum


def innovation_form(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Matrices of ``x(k+1) = A x(k) + B du(k-nk+1) + G eps(k)``, ``y(k) = x_1(k) + eps(k)``.

    Returns
    -------
    a_ss : np.ndarray, shape (n, n)
    b_ss : np.ndarray, shape (n, 1)
    g_ss : np.ndarray, shape (n, 1)
        Observer gain; the eigenvalues of ``a_ss - g_ss [1 0 ... 0]`` are the roots of ``c``.
    """
    a, b, c = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (a, b, c))
    if a[0] != 1.0 or c[0] != 1.0:
        raise ValueError("a and c must be monic.")
    a_tilde = np.convolve(a, [1.0, -1.0])
    n = max(a_tilde.size - 1, b.size, c.size - 1)
    a_tilde, b, c = (np.append(v, np.zeros(m - v.size)) for v, m in ((a_tilde, n + 1), (b, n), (c, n + 1)))
    return np.hstack([-a_tilde[1:, None], np.eye(n)[:, : n - 1]]), b[:, None], (c - a_tilde)[1:, None]


def noise_polynomial(a: np.ndarray, b: np.ndarray, load_variance: float, measurement_variance: float) -> tuple[np.ndarray, float]:
    """Polynomial ``C`` and variance of ``e`` equivalent to two physical noises.

    A load at the input that changes by a random amount at each sample, with variance
    ``load_variance``, and white noise in the measurement. Solved as a steady-state
    Kalman filter; the roots of ``C`` are its poles.
    """
    if load_variance <= 0.0 or measurement_variance <= 0.0:
        raise ValueError("the variances must be positive.")
    a_ss, b_ss, _ = innovation_form(a, b, np.array([1.0]))
    c_ss = np.eye(a_ss.shape[0])[:1]
    p = solve_discrete_are(a_ss.T, c_ss.T, load_variance * b_ss @ b_ss.T, np.array([[measurement_variance]]))
    variance = float(p[0, 0] + measurement_variance)
    gain = (a_ss @ p @ c_ss.T)[:, 0] / variance
    return np.append(1.0, gain - a_ss[:, 0]), variance


def loop_shaping_weight(a_ss: np.ndarray, b_ss: np.ndarray, gain: np.ndarray, weight: np.ndarray | float) -> np.ndarray:
    """Output weight ``W`` for which GMV reproduces the state feedback ``du = -gain x``.

    Minimizing the variance of ``W x(k+1) + weight du(k)`` gives the feedback
    ``(W B + weight)^-1 W A``. It equals ``gain`` for ``W = weight gain (A - B gain)^-1``.
    For the LQR with input weight ``weight`` this is ``W = B^T P``.
    """
    a_ss, b_ss = np.atleast_2d(np.asarray(a_ss, dtype=float)), np.atleast_2d(np.asarray(b_ss, dtype=float))
    gain = np.asarray(gain, dtype=float).reshape(b_ss.shape[1], a_ss.shape[0])
    weight = np.atleast_2d(np.asarray(weight, dtype=float))
    closed = a_ss - b_ss @ gain
    if np.linalg.cond(closed) > 1e12:
        raise ValueError("A - B gain is singular: the feedback places a pole at zero.")
    return weight @ np.linalg.solve(closed.T, gain.T).T


class StateFeedbackGmv:
    """GMV whose generalized output is shaped by a state feedback gain, such as an LQR.

    The feedback acts on the state predicted for the end of the delay, so the
    closed-loop poles are those of ``A - B gain`` for any delay, plus the roots of
    ``c`` (and zeros of the delay).

    Parameters
    ----------
    a, b, c : np.ndarray
        Model polynomials in powers of ``q^-1``; ``a`` and ``c`` monic, ``c`` stable.
    nk : int
        Delay in samples, at least 1.
    gain : np.ndarray, shape (n,)
        Feedback of the moves, ``du = -gain x``, for the ``A`` and ``B`` of
        :func:`innovation_form`.
    u_min, u_max : float
        Input limits.
    """

    def __init__(
        self, a: np.ndarray, b: np.ndarray, c: np.ndarray, nk: int, gain: np.ndarray, u_min: float = -np.inf, u_max: float = np.inf
    ) -> None:
        c = np.atleast_1d(np.asarray(c, dtype=float))
        self._a, b_ss, g_ss = innovation_form(a, b, c)
        self._b, self._g = b_ss[:, 0], g_ss[:, 0]
        n = self._b.size
        gain = np.asarray(gain, dtype=float).ravel()
        if gain.size != n:
            raise ValueError(f"gain must have {n} entries.")
        if nk < 1:
            raise ValueError("nk must be at least 1.")
        if c.size > 1 and np.max(np.abs(np.roots(c))) >= 1.0:
            raise ValueError("c must have its roots inside the unit circle.")
        if u_min > u_max:
            raise ValueError("u_min must not exceed u_max.")
        # du = -m x(k+nk with the input stopped), with m A = gain.
        m = np.linalg.lstsq(self._a.T, gain, rcond=None)[0]
        if np.max(np.abs(m @ self._a - gain)) > 1e-8 * max(np.max(np.abs(gain)), 1e-300):
            raise ValueError("this gain feeds back a state that the output does not show.")
        powers = [np.eye(n)]
        for _ in range(nk):
            powers.append(powers[-1] @ self._a)
        self._row_x, self._row_eps = m @ powers[nk], float(m @ powers[nk - 1] @ self._g)
        self._row_moves = np.array([m @ powers[nk - i] @ self._b for i in range(1, nk)])
        a_tilde = -self._a[:, 0]
        self._rest = np.array([1.0 if i == 0 else -np.sum(a_tilde[i:]) for i in range(n)])
        self._gain_r = float(gain @ self._rest)
        self.poles = np.linalg.eigvals(self._a - np.outer(self._b, gain))
        self.nk, self.u_min, self.u_max = nk, float(u_min), float(u_max)
        self.reset(u0=min(max(0.0, self.u_min), self.u_max))

    def reset(self, y0: float = 0.0, u0: float = 0.0) -> None:
        """Start at rest with output ``y0`` and the input ``u0``, inside its limits, already applied."""
        if not self.u_min <= u0 <= self.u_max:
            raise ValueError("u0 is outside the input limits.")
        self._x, self._moves, self._u_prev = self._rest * y0, np.zeros(self.nk), float(u0)

    def step(self, y: float, r: float) -> float:
        """Control ``u(k)`` for the measured ``y(k)``; ``r`` is the reference wanted at ``k + nk``."""
        eps = y - self._x[0]
        du = self._gain_r * r - self._row_x @ self._x - self._row_eps * eps - self._row_moves @ self._moves[1:]
        u = min(max(self._u_prev + du, self.u_min), self.u_max)
        self._moves = np.append(self._moves[1:], u - self._u_prev)
        self._x = self._a @ self._x + self._b * self._moves[0] + self._g * eps
        self._u_prev = u
        return u

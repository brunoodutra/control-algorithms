"""Minimum variance and generalized minimum variance control (GMV).

Model, with ``Delta = 1 - q^-1`` and white noise ``e``::

    A(q^-1) y(k) = q^-nk B(q^-1) u(k) + C(q^-1) e(k) / Delta
"""

from __future__ import annotations

import numpy as np

from control_algorithms.gpc import diophantine
from control_algorithms.mpc import UnrestrictedHorizonController

__all__ = ["generalized_minimum_variance", "gmv_poles", "minimum_variance", "performance_index"]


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
        Weight of the move in ``phi``. It must have the sign of ``b[0]`` to act as a
        penalty. Check the attribute ``poles``: a larger weight is not always safer.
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

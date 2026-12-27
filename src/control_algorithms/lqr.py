"""Discrete-time linear quadratic regulator (LQR).

Notebook ``lqr/discrete_lqr.ipynb``: for ``x(k+1) = A x(k) + B u(k)`` and the cost

``J = sum_{k=0}^{N-1} [x'(k) Q x(k) + u'(k) R u(k)] + x'(N) P_N x(N)``,

dynamic programming gives ``u(k) = -K(k) x(k)`` with a backward Riccati
recursion (:func:`finite_horizon_lqr`). As ``N`` grows the gain converges to the
constant one of :func:`discrete_lqr`. :func:`incremental_model` writes the plant
in the state ``[x(k) - x(k-1); y(k) - r]`` and the input ``u(k) - u(k-1)``, which
adds integral action; :class:`IncrementalLqr` runs the resulting law.

Conventions: ``A (n, n)``, ``B (n, m)``, ``C (p, n)``, ``Q (n, n)``, ``R (m, m)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from control_algorithms.kalman import steady_state_kalman_gain

__all__ = ["IncrementalLqr", "discrete_lqr", "finite_horizon_lqr", "incremental_model"]


def _matrix(x: np.ndarray | float, shape: tuple[int, int] | None, name: str) -> np.ndarray:
    out = np.atleast_2d(np.asarray(x, dtype=float))
    if shape is not None and out.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {out.shape}.")
    return out


def _check_problem(
    a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a, b = _matrix(a, None, "a"), _matrix(b, None, "b")
    n, m = a.shape[0], b.shape[1]
    a, b = _matrix(a, (n, n), "a"), _matrix(b, (n, m), "b")
    return a, b, _matrix(q, (n, n), "q"), _matrix(r, (m, m), "r")


def finite_horizon_lqr(
    a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray, p_final: np.ndarray, n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Optimal gains over a finite horizon, by the backward Riccati recursion.

    Parameters
    ----------
    a, b : np.ndarray, shapes (n, n) and (n, m)
    q : np.ndarray, shape (n, n)
        State weight, positive semidefinite.
    r : np.ndarray, shape (m, m)
        Input weight, positive definite.
    p_final : np.ndarray, shape (n, n)
        Weight of the final state ``x(N)``.
    n_steps : int
        Horizon ``N``.

    Returns
    -------
    gains : np.ndarray, shape (N, m, n)
        ``K(k)`` of ``u(k) = -K(k) x(k)``.
    p : np.ndarray, shape (N + 1, n, n)
        ``P(k)``; the optimal cost from ``x(k)`` is ``x'(k) P(k) x(k)``.
    """
    a, b, q, r = _check_problem(a, b, q, r)
    n, m = b.shape
    p = np.zeros((n_steps + 1, n, n))
    gains = np.zeros((n_steps, m, n))
    p[-1] = _matrix(p_final, (n, n), "p_final")
    for k in range(n_steps - 1, -1, -1):
        gains[k] = np.linalg.solve(r + b.T @ p[k + 1] @ b, b.T @ p[k + 1] @ a)
        a_cl = a - b @ gains[k]
        p[k] = a_cl.T @ p[k + 1] @ a_cl + gains[k].T @ r @ gains[k] + q
    return gains, p


def discrete_lqr(
    a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stationary (infinite-horizon) LQR gain.

    The Riccati equation is the one of the Kalman filter with ``A -> A'`` and
    ``C -> B'``, so the solver of :mod:`control_algorithms.kalman` is reused.

    Returns
    -------
    k_gain : np.ndarray, shape (m, n)
        ``K = (R + B' P B)^-1 B' P A``.
    p : np.ndarray, shape (n, n)
        Stabilizing Riccati solution; the optimal cost is ``x0' P x0``.
    poles : np.ndarray, shape (n,)
        Eigenvalues of ``A - B K``.

    Raises
    ------
    ValueError
        If there is no stabilizing solution: ``(A, B)`` not stabilizable, or a
        mode on the unit circle that ``Q`` does not see.
    """
    a, b, q, r = _check_problem(a, b, q, r)
    p, _, l_gain = steady_state_kalman_gain(a.T, b.T, q, r)
    k_gain = l_gain.T
    poles = np.linalg.eigvals(a - b @ k_gain)
    if np.max(np.abs(poles)) > 1.0 - 1e-6:          # round-off splits a double eigenvalue at 1
        raise ValueError("no stabilizing solution: check stabilizability and the modes seen by q.")
    return k_gain, p, poles


def incremental_model(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Augmented model in the state ``[x(k) - x(k-1); y(k) - r]`` and input ``u(k) - u(k-1)``.

    ``A_a = [[A, 0], [C A, I]]``, ``B_a = [[B], [C B]]`` for a constant ``r``.

    Returns
    -------
    a_aug : np.ndarray, shape (n + p, n + p)
    b_aug : np.ndarray, shape (n + p, m)
    """
    a, b, c = _matrix(a, None, "a"), _matrix(b, None, "b"), _matrix(c, None, "c")
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    _matrix(a, (n, n), "a"), _matrix(b, (n, m), "b"), _matrix(c, (p, n), "c")
    return np.block([[a, np.zeros((n, p))], [c @ a, np.eye(p)]]), np.vstack([b, c @ b])


@dataclass
class IncrementalLqr:
    """LQR with integral action: ``u(k) = u(k-1) - K_x [x(k) - x(k-1)] - K_y [y(k) - r(k)]``.

    The saturated input is the one stored, so the integral action does not
    wind up at the limits.

    Parameters
    ----------
    c : np.ndarray, shape (p, n)
        Output matrix, ``y = C x``.
    k_x, k_y : np.ndarray, shapes (m, n) and (m, p)
    u_min, u_max : float or np.ndarray
        Actuator limits.
    """

    c: np.ndarray
    k_x: np.ndarray
    k_y: np.ndarray
    u_min: float | np.ndarray = -np.inf
    u_max: float | np.ndarray = np.inf
    _x_prev: np.ndarray = field(init=False, repr=False)
    _u_prev: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.c = _matrix(self.c, None, "c")
        p, n = self.c.shape
        self.k_x = _matrix(self.k_x, None, "k_x")
        m = self.k_x.shape[0]
        self.k_x, self.k_y = _matrix(self.k_x, (m, n), "k_x"), _matrix(self.k_y, (m, p), "k_y")
        self.reset()

    @classmethod
    def design(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        q: np.ndarray,
        r: np.ndarray,
        u_min: float | np.ndarray = -np.inf,
        u_max: float | np.ndarray = np.inf,
    ) -> IncrementalLqr:
        """Design on :func:`incremental_model`; ``q`` is (n + p, n + p) and ``r`` weights ``u(k) - u(k-1)``."""
        a_aug, b_aug = incremental_model(a, b, c)
        k_gain, _, _ = discrete_lqr(a_aug, b_aug, q, r)
        n = np.atleast_2d(a).shape[0]
        return cls(c, k_gain[:, :n], k_gain[:, n:], u_min, u_max)

    def reset(self, x0: np.ndarray | None = None, u0: np.ndarray | float = 0.0) -> None:
        """Start from state ``x0`` (zeros by default) with the input ``u0`` already applied."""
        m, n = self.k_x.shape
        self._x_prev = np.zeros(n) if x0 is None else np.array(x0, dtype=float).reshape(n)
        self._u_prev = np.broadcast_to(np.asarray(u0, dtype=float).ravel(), (m,)).copy()

    def step(self, x: np.ndarray, r: np.ndarray | float) -> np.ndarray:
        """Control for the measured state ``x(k)`` and reference ``r(k)``; returns ``u(k)``, shape (m,)."""
        p, n = self.c.shape
        x = np.asarray(x, dtype=float).reshape(n)
        error = self.c @ x - np.asarray(r, dtype=float).reshape(p)
        du = -self.k_x @ (x - self._x_prev) - self.k_y @ error
        self._u_prev = np.clip(self._u_prev + du, self.u_min, self.u_max)
        self._x_prev = x.copy()
        return self._u_prev.copy()

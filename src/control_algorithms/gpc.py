"""Generalized predictive control (GPC) from an input-output polynomial model.

Model, with ``Delta = 1 - q^-1`` and white noise ``e``::

    A(q^-1) y(k) = q^-nk B(q^-1) u(k) + T(q^-1) e(k) / Delta

``T`` is the noise polynomial or, more often, a filter chosen by the designer.
"""

from __future__ import annotations

import numpy as np

from control_algorithms.embedded import RstController
from control_algorithms.mpc import QpSolution, _MoveQp, _stack_reference

__all__ = ["diophantine", "GeneralizedPredictiveControl"]


def diophantine(a: np.ndarray, c: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``C = E_j A + q^-j F_j`` for ``j = 1, ..., steps`` by recursion.

    Parameters
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic polynomial in powers of ``q^-1``.
    c : np.ndarray, shape (nc + 1,)
        Monic polynomial in powers of ``q^-1``.
    steps : int
        Number of equations.

    Returns
    -------
    e : np.ndarray, shape (steps,)
        ``E_j`` is ``e[:j]``: every quotient contains the previous ones.
    f : np.ndarray, shape (steps, max(na, nc))
        Row ``j - 1`` holds the coefficients of ``F_j``.
    """
    a, c = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (a, c))
    if a[0] != 1.0 or c[0] != 1.0:
        raise ValueError("a and c must be monic.")
    if steps < 1:
        raise ValueError("steps must be at least 1.")
    n = max(a.size - 1, c.size - 1, 1)
    a, c = np.append(a, np.zeros(n + 1 - a.size)), np.append(c, np.zeros(n + 1 - c.size))
    e, f = np.zeros(steps), np.zeros((steps, n))
    e[0], f[0] = 1.0, c[1:] - a[1:]
    for j in range(1, steps):
        e[j] = f[j - 1, 0]
        f[j] = np.append(f[j - 1, 1:], 0.0) - e[j] * a[1:]
    return e, f


class GeneralizedPredictiveControl:
    """GPC of one input and one output, with optional limits.

    Minimizes ``sum_{j=n1}^{n2} (r(k+j) - y(k+j))^2 + weight sum_{i<nu} du(k+i)^2``
    at each sample. The output limits are soft, as in
    :class:`~control_algorithms.mpc.ConstrainedMpc`.

    Parameters
    ----------
    a, b : np.ndarray, shapes (na + 1,) and (nb + 1,)
        Model polynomials in powers of ``q^-1``, ``a[0] = 1``.
    nk : int
        Delay in samples, at least 1.
    n1, n2, nu : int
        First and last predicted samples and number of moves.
        With ``n1 = nk`` no useless prediction is computed.
    weight : float
        Weight of the squared moves.
    t_poly : np.ndarray, shape (nt + 1,), optional
        Filter ``T``, monic with roots inside the unit circle. Default 1.
    du_min, du_max, u_min, u_max, y_min, y_max, slack_weight, max_sweeps, tol
        As in :class:`~control_algorithms.mpc.ConstrainedMpc`.

    Attributes
    ----------
    g : np.ndarray, shape (n2 - n1 + 1, nu)
        Forced response to the moves.
    gain : np.ndarray, shape (n2 - n1 + 1,)
        First move without limits: ``du = gain @ (reference - free response)``.
    r_poly, s_poly, ref_poly : np.ndarray
        The law without limits for a reference held constant over the horizon,
        ``r_poly u = ref_poly r - s_poly y``.
    poles : np.ndarray
        Closed-loop poles without limits, with the exact model. The roots of
        ``t_poly`` are among them.
    solution : QpSolution or None
        Optimization of the last :meth:`step`.
    """

    def __init__(
        self,
        a: np.ndarray,
        b: np.ndarray,
        nk: int,
        n1: int,
        n2: int,
        nu: int,
        weight: float,
        t_poly: np.ndarray | None = None,
        du_min: float = -np.inf,
        du_max: float = np.inf,
        u_min: float = -np.inf,
        u_max: float = np.inf,
        y_min: float = -np.inf,
        y_max: float = np.inf,
        slack_weight: float = 100.0,
        max_sweeps: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        a, b = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (a, b))
        t = np.array([1.0]) if t_poly is None else np.atleast_1d(np.asarray(t_poly, dtype=float))
        if a[0] != 1.0 or t[0] != 1.0:
            raise ValueError("a and t_poly must be monic.")
        if t.size > 1 and np.max(np.abs(np.roots(t))) >= 1.0:
            raise ValueError("t_poly must have its roots inside the unit circle.")
        if nk < 1 or not 1 <= n1 <= n2 or nu < 1:
            raise ValueError("nk, n1 and nu must be at least 1, and n2 at least n1.")
        if n2 < nk:
            raise ValueError("no prediction reaches beyond the delay: increase n2.")
        if weight < 0.0:
            raise ValueError("weight must not be negative.")
        delta = np.array([1.0, -1.0])
        b_shifted = np.append(np.zeros(nk - 1), b)                          # A y(k) = b_shifted u(k-1)
        e, f = diophantine(np.convolve(a, delta), t, n2)
        # E_j B = T G_j + q^-j H_j: the division of B / (A Delta) stopped at j terms, written over T.
        step, _ = self._divide(b_shifted.copy(), np.convolve(a, delta), n2)
        n_h = max(b_shifted.size - 1, t.size - 1, 1)
        h = np.zeros((n2, n_h))
        for j in range(1, n2 + 1):
            _, rest = self._divide(np.convolve(e[:j], b_shifted), t, j)
            h[j - 1, : min(rest.size, n_h)] = rest[:n_h]
        rows = np.arange(n1 - 1, n2)
        self.g = np.array([[step[i - c] if i >= c else 0.0 for c in range(nu)] for i in rows])
        self._f, self._h = f[rows], h[rows]
        hessian = self.g.T @ self.g + weight * np.eye(nu)
        if np.linalg.cond(hessian) > 1e14:
            raise ValueError(
                "the moves are not determined: increase weight or n2, or reduce nu. "
                "With an unstable model, reduce n2 instead."
            )
        self.gain = np.linalg.solve(hessian, self.g.T)[0]
        self.n1, self.n2, self.nk = n1, n2, nk
        moves = np.append(t, np.zeros(max(n_h + 1 - t.size, 0)))
        moves[1 : n_h + 1] += self.gain @ self._h
        self.r_poly, self.s_poly, self.ref_poly = np.convolve(moves, delta), self.gain @ self._f, self.gain.sum() * t
        loop, feedback = np.convolve(self.r_poly, a), np.convolve(np.append(np.zeros(nk), b), self.s_poly)
        size = max(loop.size, feedback.size)
        characteristic = np.append(loop, np.zeros(size - loop.size)) + np.append(feedback, np.zeros(size - feedback.size))
        # Cancelled leading zeros of a delay leave rounding residues at the end, which roots() would turn into poles.
        last = np.flatnonzero(np.abs(characteristic) > 1e-13 * np.max(np.abs(characteristic)))[-1]
        self.poles = np.roots(characteristic[: last + 1])
        self._t = t
        self._qp = _MoveQp(
            self.g, hessian, np.eye(1), 1, du_min, du_max, u_min, u_max, y_min, y_max, slack_weight, max_sweeps, tol
        )
        self.reset(u0=float(np.clip(0.0, u_min, u_max)))

    @staticmethod
    def _divide(num: np.ndarray, den: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
        """``num / den = quotient + q^-steps remainder / den``."""
        rest = np.append(num, np.zeros(max(steps + den.size - 1 - num.size, 0)))
        quotient = np.zeros(steps)
        for i in range(steps):
            quotient[i] = rest[i]
            rest[i : i + den.size] -= quotient[i] * den
        return quotient, np.append(rest[steps:], 0.0)

    def reset(self, y0: float = 0.0, u0: float = 0.0) -> None:
        """Start at rest with output ``y0`` and the input ``u0``, inside its limits, already applied."""
        self._u_prev = self._qp.start(u0)
        gain = 1.0 / float(np.sum(self._t))
        self._y_f = np.full(max(self._f.shape[1], self._t.size), float(y0) * gain)      # y / T, newest first
        self._du_f = np.zeros(max(self._h.shape[1], self._t.size))                      # Delta u / T, newest first
        self.solution: QpSolution | None = None

    def _filter(self, past: np.ndarray, value: float) -> np.ndarray:
        """Append ``value / T`` to the filtered signal."""
        return np.append(value - self._t[1:] @ past[: self._t.size - 1], past[:-1])

    def step(self, y: float, r: float | np.ndarray) -> float:
        """Control ``u(k)`` for the measured ``y(k)``.

        ``r`` is one reference, held over the horizon, or its future values
        ``r(k+n1), ..., r(k+n2)``.
        """
        self._y_f = self._filter(self._y_f, float(y))
        free = self._f @ self._y_f[: self._f.shape[1]] + self._h @ self._du_f[: self._h.shape[1]]
        u, self.solution = self._qp.solve(self._u_prev, free, _stack_reference(r, self.g.shape[0], 1))
        self._du_f = self._filter(self._du_f, float(u[0] - self._u_prev[0]))
        self._u_prev = u
        return float(u[0])

    def rst(self, ts: float = 1.0) -> RstController:
        """The law without move or output limits as a controller that generates C code; the input is clipped."""
        u_min, u_max = float(self._qp.u_min[0]), float(self._qp.u_max[0])
        controller = RstController(self.r_poly, self.s_poly, self.ref_poly, u_min, u_max, ts, ao_poly=self._t)
        controller.reset(u0=float(np.clip(0.0, u_min, u_max)))
        return controller

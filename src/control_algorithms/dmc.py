"""Dynamic matrix control (DMC): predictive control from step-response coefficients.

Notebook ``dmc/dmc_siso.ipynb`` derives the method for one input and one output,
and ``dmc/dmc_mimo.ipynb`` extends it to several inputs and outputs, limits and
measured disturbances. The model is the list of samples of the step response,

``y(k) = sum_{i=1}^{N-1} S_i du(k-i) + S_N u(k-N) + bias``,

which is measured in a single test and needs no order, delay or state. It only
represents stable plants, sampled until they settle.
"""

from __future__ import annotations

import numpy as np

from control_algorithms.mpc import QpSolution, _matrix, _MoveQp, _stack_reference

__all__ = ["DynamicMatrixControl", "dynamic_matrix", "step_coefficients"]


def _coefficients(s: np.ndarray, name: str) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    if s.ndim == 1:
        s = s[:, None, None]
    if s.ndim != 3:
        raise ValueError(f"{name} must have shape (n,) or (n, p, m).")
    return s


def step_coefficients(a: np.ndarray, b: np.ndarray, c: np.ndarray, n: int) -> np.ndarray:
    """``S_1, ..., S_n`` of a state-space model, shape (n, p, m): outputs after a unit step on each input."""
    a, b, c = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (a, b, c))
    x, out = np.zeros_like(b), []
    for _ in range(n):
        x = a @ x + b
        out.append(c @ x)
    return np.array(out)


def dynamic_matrix(s: np.ndarray, n_p: int, n_c: int) -> np.ndarray:
    """Block Toeplitz matrix ``G``, shape (p n_p, m n_c), with block ``(i, j) = S_{i-j+1}`` for ``j <= i``."""
    s = _coefficients(s, "s")
    n, p, m = s.shape
    if not 1 <= n_c <= n_p <= n:
        raise ValueError("the horizons must satisfy 1 <= n_c <= n_p <= number of coefficients.")
    g = np.zeros((p * n_p, m * n_c))
    for j in range(n_c):
        g[p * j :, m * j : m * (j + 1)] = s[: n_p - j].reshape(-1, m)
    return g


class DynamicMatrixControl:
    """DMC with optional limits and feedforward of a measured disturbance.

    At each sample the difference between the measured output and the model is
    added to all the predictions, and the moves minimize
    ``sum |r - y|_Q^2 + sum |du|_R^2`` under the limits, as in
    :class:`~control_algorithms.mpc.ConstrainedMpc`. The output limits are soft.

    Parameters
    ----------
    s : np.ndarray, shape (n,) or (n, p, m)
        Step-response coefficients ``S_1, ..., S_n``. The last one must be the
        static gain, or almost: see :attr:`truncation`.
    n_p, n_c : int
        Prediction and control horizons, ``n_c <= n_p <= n``.
    q, r : float or np.ndarray, shapes (p, p) and (m, m)
        Weights of the errors and of the moves.
    du_min, du_max, u_min, u_max, y_min, y_max, slack_weight, max_sweeps, tol
        As in :class:`~control_algorithms.mpc.ConstrainedMpc`.
    s_disturbance : np.ndarray, shape (n,) or (n, p, m_d), optional
        Step response of the outputs to disturbances that are measured.

    Attributes
    ----------
    g : np.ndarray
        Dynamic matrix.
    gain : np.ndarray, shape (m, p n_p)
        First moves without limits: ``du = gain (R_s - free response)``.
    truncation : float
        Largest change between the last two coefficients, relative to the largest
        coefficient of the same input-output pair. Zero for a settled response.
    solution : QpSolution or None
        Optimization of the last :meth:`step`.
    """

    def __init__(
        self,
        s: np.ndarray,
        n_p: int,
        n_c: int,
        q: np.ndarray | float,
        r: np.ndarray | float,
        du_min: float | np.ndarray = -np.inf,
        du_max: float | np.ndarray = np.inf,
        u_min: float | np.ndarray = -np.inf,
        u_max: float | np.ndarray = np.inf,
        y_min: float | np.ndarray = -np.inf,
        y_max: float | np.ndarray = np.inf,
        slack_weight: float = 100.0,
        s_disturbance: np.ndarray | None = None,
        max_sweeps: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        self._s = _coefficients(s, "s")
        n, p, m = self._s.shape
        self._s_d = np.zeros((n, p, 0)) if s_disturbance is None else _coefficients(s_disturbance, "s_disturbance")
        if self._s_d.shape[:2] != (n, p):
            raise ValueError("s_disturbance must have as many samples and outputs as s.")
        self.g = dynamic_matrix(self._s, n_p, n_c)
        self.n_p = n_p
        q, r = _matrix(q, (p, p), "q"), _matrix(r, (m, m), "r")
        weighted = self.g.T @ np.kron(np.eye(n_p), q)
        hessian = weighted @ self.g + np.kron(np.eye(n_c), r)
        if np.linalg.cond(hessian) > 1e14:
            raise ValueError("the moves are not determined: increase r or n_p, or reduce n_c.")
        self.gain = np.linalg.solve(hessian, weighted)[:m]
        size = np.max(np.abs(self._s), axis=0)
        change = np.abs(self._s[-1] - self._s[-2]) if n > 1 else np.zeros((p, m))
        self.truncation = float(np.max(np.divide(change, size, out=np.zeros((p, m)), where=size > 0)))
        self._qp = _MoveQp(self.g, hessian, q, m, du_min, du_max, u_min, u_max, y_min, y_max, slack_weight, max_sweeps, tol)
        self.reset(u0=np.clip(0.0, self._qp.u_min, self._qp.u_max))

    def reset(self, y0: np.ndarray | float = 0.0, u0: np.ndarray | float = 0.0, d0: np.ndarray | float = 0.0) -> None:
        """Start at rest with output ``y0``, input ``u0`` already applied and measured disturbance ``d0``."""
        n, p, m_d = self._s_d.shape
        self._u_prev = self._qp.start(u0)
        self._model = np.tile(np.broadcast_to(np.asarray(y0, dtype=float).ravel(), (p,)), (n, 1))
        self._d_prev = np.broadcast_to(np.asarray(d0, dtype=float).ravel(), (m_d,)).copy() if m_d else np.zeros(0)
        self.solution: QpSolution | None = None

    def step(self, y: np.ndarray | float, r: np.ndarray | float, d: np.ndarray | float | None = None) -> np.ndarray:
        """Control ``u(k)``, shape (m,).

        Parameters
        ----------
        y : float or np.ndarray, shape (p,)
            Measured output ``y(k)``.
        r : float or np.ndarray
            One reference, shape (p,), held over the horizon, or its future values
            ``r(k+1), ..., r(k+n_p)``, shape (n_p, p).
        d : float or np.ndarray, shape (m_d,), optional
            Measured disturbance ``d(k)``. If omitted, the last value is kept.
        """
        p = self._s.shape[1]
        y = np.asarray(y, dtype=float).ravel()
        if y.size != p:
            raise ValueError(f"y must have {p} entries.")
        bias = y - self._model[0]
        self._model = np.vstack([self._model[1:], self._model[-1:]])            # now k+1, ..., k+n
        if d is not None:
            d = np.asarray(d, dtype=float).ravel()
            if d.size != self._d_prev.size:
                raise ValueError(f"d must have {self._d_prev.size} entries.")
            self._model += self._s_d @ (d - self._d_prev)
            self._d_prev = d.copy()
        free = (self._model[: self.n_p] + bias).ravel()
        u, self.solution = self._qp.solve(self._u_prev, free, _stack_reference(r, self.n_p, p))
        self._model += self._s @ (u - self._u_prev)
        self._u_prev = u
        return u.copy()

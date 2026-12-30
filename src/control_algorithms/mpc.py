"""State-space model predictive control (MPC).

Notebook ``mpc/state_space_mpc.ipynb``: the plant ``x(k+1) = A x(k) + B u(k)``,
``y = C x`` is written in the state ``xi = [x(k) - x(k-1); y(k)]`` and the input
``du(k) = u(k) - u(k-1)``. Over ``n_p`` samples, with ``n_c`` free input moves,

``Y = F xi(k) + Phi dU``                       (:func:`prediction_matrices`)

and the cost ``sum_{i=1}^{n_p} |r(k+i) - y(k+i)|_Q^2 + sum_{i=0}^{n_c-1} |du(k+i)|_R^2``
has an explicit minimum. Only the first move is applied and the problem is
solved again at the next sample, which without constraints is the constant law
``du(k) = K_r R_s - K xi(k)`` run by :class:`StateSpaceMpc`.

Notebook ``mpc/constrained_mpc_hildreth.ipynb``: limits on the moves, the inputs
and the outputs are linear in ``dU``, so each sample solves a quadratic program.
:func:`hildreth_qp` solves it through its dual, one multiplier at a time, and
:class:`ConstrainedMpc` runs the loop.

Notebook ``mpc/mpc_kalman_mimo.ipynb``: when only noisy outputs are measured,
:class:`OutputFeedbackMpc` estimates ``xi`` with a stationary Kalman filter
written on the incremental model, which removes constant loads without offset.

Notebook ``mpc/uhpc.ipynb``: :class:`UnrestrictedHorizonController` predicts a
single output, ``N`` samples ahead, from a model with noise polynomial ``C``, and
computes a single move with one division.

Notebooks ``mpc/mpc_pso.ipynb``, ``mpc/mpc_cuckoo_search.ipynb`` and
``mpc/mpc_differential_evolution.ipynb``: :class:`MpcTuningCost` turns horizons
and weights into one number, from requirements on the closed loop, to be
minimized by :mod:`control_algorithms.metaheuristics`.

Conventions: ``A (n, n)``, ``B (n, m)``, ``C (p, n)``, output weight ``Q (p, p)``,
move weight ``R (m, m)``. Stacked vectors go sample by sample.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from control_algorithms.embedded import RstController
from control_algorithms.kalman import steady_state_kalman_gain
from control_algorithms.lqr import incremental_model

__all__ = [
    "ConstrainedMpc",
    "MpcTuningCost",
    "OutputFeedbackMpc",
    "QpSolution",
    "StateSpaceMpc",
    "UnrestrictedHorizonController",
    "hildreth_qp",
    "prediction_matrices",
]


def _matrix(x: np.ndarray | float, shape: tuple[int, int] | None, name: str) -> np.ndarray:
    out = np.atleast_2d(np.asarray(x, dtype=float))
    if shape is not None and out.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {out.shape}.")
    return out


def _stack_reference(r: np.ndarray | float, n_p: int, p: int) -> np.ndarray:
    """``[r(k+1); ...; r(k+n_p)]`` from one held value or from the known future."""
    r = np.asarray(r, dtype=float)
    if r.ndim <= 1 and r.size == p:
        return np.tile(r.ravel(), n_p)
    if r.shape == (n_p, p) or (p == 1 and r.shape == (n_p,)):
        return r.ravel()
    raise ValueError(f"r must have shape ({p},) or ({n_p}, {p}), got {r.shape}.")


def prediction_matrices(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, n_p: int, n_c: int
) -> tuple[np.ndarray, np.ndarray]:
    """Matrices of ``[y(k+1); ...; y(k+n_p)] = F x(k) + Phi [u(k); ...; u(k+n_c-1)]``.

    The input is zero after the first ``n_c`` samples. For MPC pass the
    incremental model, so that "zero input" means "no further move".

    Parameters
    ----------
    a, b, c : np.ndarray, shapes (n, n), (n, m) and (p, n)
    n_p : int
        Prediction horizon.
    n_c : int
        Control horizon, ``1 <= n_c <= n_p``.

    Returns
    -------
    f : np.ndarray, shape (p n_p, n)
        Block row ``i`` is ``C A^i``, ``i = 1..n_p``.
    phi : np.ndarray, shape (p n_p, m n_c)
        Block ``(i, j)`` is ``C A^(i-j) B`` for ``j <= i`` and zero otherwise.
    """
    a, b, c = _matrix(a, None, "a"), _matrix(b, None, "b"), _matrix(c, None, "c")
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    a, b, c = _matrix(a, (n, n), "a"), _matrix(b, (n, m), "b"), _matrix(c, (p, n), "c")
    if not 1 <= n_c <= n_p:
        raise ValueError("the horizons must satisfy 1 <= n_c <= n_p.")
    f, column = np.zeros((n_p, p, n)), np.zeros((n_p, p, m))
    power = c
    for i in range(n_p):
        column[i] = power @ b
        power = power @ a
        f[i] = power
    phi = np.zeros((p * n_p, m * n_c))
    for j in range(n_c):
        phi[p * j :, m * j : m * (j + 1)] = column[: n_p - j].reshape(-1, m)
    return f.reshape(p * n_p, n), phi


@dataclass
class StateSpaceMpc:
    """Unconstrained MPC: ``u(k) = u(k-1) + K_r R_s - K [x(k) - x(k-1); y(k)]``.

    ``R_s`` stacks the reference over the horizon, ``r(k+1), ..., r(k+n_p)``.
    Usually built with :meth:`design`. The limits only clip the computed input:
    the predictions do not know about them.

    Parameters
    ----------
    c : np.ndarray, shape (p, n)
        Output matrix, ``y = C x``.
    k_gain : np.ndarray, shape (m, n + p)
        Feedback gain ``K``.
    k_ref : np.ndarray, shape (m, p n_p)
        Gain ``K_r`` on the stacked reference.
    u_min, u_max : float or np.ndarray
        Actuator limits.

    Attributes
    ----------
    f, phi, hessian : np.ndarray or None
        Prediction matrices and ``Phi' Q Phi + R`` of the design.
    poles : np.ndarray or None
        Closed-loop eigenvalues. A finite horizon does not guarantee stability,
        so they should be checked.
    """

    c: np.ndarray
    k_gain: np.ndarray
    k_ref: np.ndarray
    u_min: float | np.ndarray = -np.inf
    u_max: float | np.ndarray = np.inf
    f: np.ndarray | None = field(default=None, repr=False)
    phi: np.ndarray | None = field(default=None, repr=False)
    hessian: np.ndarray | None = field(default=None, repr=False)
    poles: np.ndarray | None = field(default=None, repr=False)
    _x_prev: np.ndarray = field(init=False, repr=False)
    _u_prev: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.c = _matrix(self.c, None, "c")
        p, n = self.c.shape
        self.k_gain = _matrix(self.k_gain, None, "k_gain")
        self.k_gain = _matrix(self.k_gain, (self.k_gain.shape[0], n + p), "k_gain")
        self.k_ref = _matrix(self.k_ref, None, "k_ref")
        if self.k_ref.shape[0] != self.k_gain.shape[0] or self.k_ref.shape[1] % p:
            raise ValueError("k_ref must have shape (m, p * n_p).")
        self.reset()

    @classmethod
    def design(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        n_p: int,
        n_c: int,
        q: np.ndarray | float,
        r: np.ndarray | float,
        u_min: float | np.ndarray = -np.inf,
        u_max: float | np.ndarray = np.inf,
    ) -> StateSpaceMpc:
        """Design from the plant matrices; ``q`` weights ``r - y`` and ``r`` weights ``u(k) - u(k-1)``.

        Raises
        ------
        ValueError
            If the horizons are invalid, or if some input cannot change any output
            within ``n_p`` samples (dead time as long as the horizon).
        """
        a_aug, b_aug = incremental_model(a, b, c)
        c = np.atleast_2d(np.asarray(c, dtype=float))
        p, n = c.shape
        m = b_aug.shape[1]
        q, r = _matrix(q, (p, p), "q"), _matrix(r, (m, m), "r")
        c_aug = np.hstack([np.zeros((p, n)), np.eye(p)])
        f, phi = prediction_matrices(a_aug, b_aug, c_aug, n_p, n_c)
        reach = np.max(np.abs(phi[:, :m]), axis=0)
        if np.any(reach <= 1e-12 * np.linalg.norm(c) * np.linalg.norm(b_aug[:n], axis=0)):
            raise ValueError("an input has no effect within n_p samples: increase the prediction horizon.")
        weighted = phi.T @ np.kron(np.eye(n_p), q)
        hessian = weighted @ phi + np.kron(np.eye(n_c), r)
        k_ref = np.linalg.solve(hessian, weighted)[:m]
        k_gain = k_ref @ f
        poles = np.linalg.eigvals(a_aug - b_aug @ k_gain)
        return cls(c, k_gain, k_ref, u_min, u_max, f, phi, hessian, poles)

    @property
    def n_p(self) -> int:
        """Prediction horizon."""
        return self.k_ref.shape[1] // self.c.shape[0]

    def reset(self, x0: np.ndarray | None = None, u0: np.ndarray | float = 0.0) -> None:
        """Start from state ``x0`` (zeros by default) with the input ``u0`` already applied."""
        m, n = self.k_gain.shape[0], self.c.shape[1]
        self._x_prev = np.zeros(n) if x0 is None else np.array(x0, dtype=float).reshape(n)
        self._u_prev = np.broadcast_to(np.asarray(u0, dtype=float).ravel(), (m,)).copy()

    def step(self, x: np.ndarray, r: np.ndarray | float) -> np.ndarray:
        """Control for the measured state ``x(k)``.

        Parameters
        ----------
        x : np.ndarray, shape (n,)
        r : float or np.ndarray
            Either one reference, shape (p,), held over the whole horizon, or the
            known future ``r(k+1), ..., r(k+n_p)``, shape (n_p, p) (or (n_p,) if p = 1).

        Returns
        -------
        np.ndarray, shape (m,)
            ``u(k)``.
        """
        x = np.asarray(x, dtype=float).reshape(self.c.shape[1])
        u = self._step_incremental(np.concatenate([x - self._x_prev, self.c @ x]), r)
        self._x_prev = x.copy()
        return u

    def _step_incremental(self, xi: np.ndarray, r: np.ndarray | float) -> np.ndarray:
        du = self.k_ref @ _stack_reference(r, self.n_p, self.c.shape[0]) - self.k_gain @ xi
        self._u_prev = np.clip(self._u_prev + du, self.u_min, self.u_max)
        return self._u_prev.copy()


@dataclass(frozen=True)
class QpSolution:
    """Result of :func:`hildreth_qp`.

    Attributes
    ----------
    x : np.ndarray, shape (n,)
        Minimizer. If ``converged`` is false it may violate the constraints.
    multipliers : np.ndarray, shape (q,)
        Lagrange multipliers, zero for inactive constraints.
    sweeps : int
        Passes over all the multipliers; zero if no constraint is active.
    converged : bool
        Whether the optimality conditions hold within the tolerance. False means
        too few sweeps, or constraints that no ``x`` can satisfy.
    """

    x: np.ndarray
    multipliers: np.ndarray
    sweeps: int
    converged: bool


def _hildreth_dual(p: np.ndarray, d: np.ndarray, max_sweeps: int, tol: float) -> tuple[np.ndarray, int, bool]:
    """Minimize ``0.5 l' P l + d' l`` over ``l >= 0``, one entry at a time."""
    multipliers = np.zeros(d.size)
    if d.size == 0 or np.min(d) >= -tol:
        return multipliers, 0, True
    diagonal = np.diag(p)
    for sweep in range(1, max_sweeps + 1):
        for i in range(d.size):
            multipliers[i] = max(0.0, multipliers[i] - (p[i] @ multipliers + d[i]) / diagonal[i])
        margin = p @ multipliers + d                                     # gamma - M x (plus the slack)
        scale = 1.0 + np.max(multipliers)
        if np.min(margin) >= -tol and np.max(np.abs(multipliers * margin)) <= tol * scale:
            return multipliers, sweep, True
    return multipliers, max_sweeps, False


def hildreth_qp(
    h: np.ndarray,
    f: np.ndarray,
    m: np.ndarray,
    gamma: np.ndarray,
    slack_weight: np.ndarray | float = np.inf,
    max_sweeps: int = 5000,
    tol: float = 1e-9,
) -> QpSolution:
    """Minimize ``0.5 x' H x + f' x`` subject to ``M x <= gamma`` by Hildreth's method.

    Parameters
    ----------
    h : np.ndarray, shape (n, n)
        Symmetric positive definite.
    f : np.ndarray, shape (n,)
    m : np.ndarray, shape (q, n)
        No row may be zero.
    gamma : np.ndarray, shape (q,)
    slack_weight : float or np.ndarray, shape (q,)
        ``inf`` keeps a row as it is. A finite ``w`` softens it to
        ``M x <= gamma + e`` and adds ``0.5 w e^2`` to the cost.
    max_sweeps : int
    tol : float
        Largest violation accepted, and scale of the complementarity test.
    """
    h = np.atleast_2d(np.asarray(h, dtype=float))
    f, gamma = np.asarray(f, dtype=float).ravel(), np.asarray(gamma, dtype=float).ravel()
    m = _matrix(m, (gamma.size, f.size), "m")
    h = _matrix(h, (f.size, f.size), "h")
    if not np.allclose(h, h.T) or np.min(np.linalg.eigvalsh(h)) <= 0.0:
        raise ValueError("h must be symmetric positive definite.")
    if np.any(np.max(np.abs(m), axis=1) == 0.0):
        raise ValueError("m has a zero row.")
    weight = np.broadcast_to(np.asarray(slack_weight, dtype=float), gamma.shape)
    if np.any(weight <= 0.0):
        raise ValueError("slack_weight must be positive.")
    x_free, h_inv_mt = -np.linalg.solve(h, f), np.linalg.solve(h, m.T)
    p = m @ h_inv_mt + np.diag(1.0 / weight)
    multipliers, sweeps, converged = _hildreth_dual(p, gamma - m @ x_free, max_sweeps, tol)
    return QpSolution(x_free - h_inv_mt @ multipliers, multipliers, sweeps, converged)


class _MoveQp:
    """``min |R_s - Y_free - Phi dU|_Q^2 + |dU|_R^2`` with limits on moves, inputs and outputs.

    Shared by the controllers with a finite number of free moves, whatever model
    gives the free response. The matrices of the dual are computed once.
    """

    def __init__(
        self,
        phi: np.ndarray,
        hessian: np.ndarray,
        q: np.ndarray,
        m: int,
        du_min: float | np.ndarray,
        du_max: float | np.ndarray,
        u_min: float | np.ndarray,
        u_max: float | np.ndarray,
        y_min: float | np.ndarray,
        y_max: float | np.ndarray,
        slack_weight: float,
        max_sweeps: int,
        tol: float,
    ) -> None:
        p = q.shape[0]
        n_p, n_c = phi.shape[0] // p, phi.shape[1] // m
        self.n_c, self.max_sweeps, self.tol = n_c, max_sweeps, tol
        self.du_min, self.du_max, self.u_min, self.u_max = (
            np.broadcast_to(np.asarray(v, dtype=float).ravel(), (m,)).copy() for v in (du_min, du_max, u_min, u_max)
        )
        y_min, y_max = (np.broadcast_to(np.asarray(v, dtype=float).ravel(), (p,)) for v in (y_min, y_max))
        if np.any(self.du_min > 0.0) or np.any(self.du_max < 0.0):
            raise ValueError("the move limits must satisfy du_min <= 0 <= du_max.")
        if np.any(self.u_min > self.u_max) or np.any(y_min > y_max):
            raise ValueError("a lower limit is above the upper limit.")
        if not slack_weight > 0.0:
            raise ValueError("slack_weight must be positive.")
        self._y_low, self._y_high = np.tile(y_min, n_p), np.tile(y_max, n_p)
        cumulative = np.kron(np.tril(np.ones((n_c, n_c))), np.eye(m))[m:]        # u(k+1), ..., u(k+n_c-1)
        rows = np.vstack([np.eye(m * n_c), cumulative, phi])
        low, high = self._bounds(np.zeros(m), np.zeros(p * n_p))
        self._use_high = np.isfinite(high) & np.any(rows != 0.0, axis=1)
        self._use_low = np.isfinite(low) & np.any(rows != 0.0, axis=1)
        self._m = np.vstack([rows[self._use_high], -rows[self._use_low]])
        inverse_weight = np.concatenate([np.zeros(m * (2 * n_c - 1)), np.full(p * n_p, 1.0 / slack_weight)])
        self._h_inv_mt = np.linalg.solve(hessian, self._m.T)
        self._p = self._m @ self._h_inv_mt
        self._p += np.diag(np.concatenate([inverse_weight[self._use_high], inverse_weight[self._use_low]]))
        self._gain = np.linalg.solve(hessian, phi.T @ np.kron(np.eye(n_p), q))

    def _bounds(self, u_prev: np.ndarray, y_free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Limits on ``[dU; u(k+1..k+n_c-1) - u(k-1); Phi dU]``; the first move carries both of its limits."""
        n_c = self.n_c
        low = [np.maximum(self.du_min, self.u_min - u_prev), np.tile(self.du_min, n_c - 1)]
        high = [np.minimum(self.du_max, self.u_max - u_prev), np.tile(self.du_max, n_c - 1)]
        low += [np.tile(self.u_min - u_prev, n_c - 1), self._y_low - y_free]
        high += [np.tile(self.u_max - u_prev, n_c - 1), self._y_high - y_free]
        return np.concatenate(low), np.concatenate(high)

    def start(self, u0: np.ndarray | float) -> np.ndarray:
        """``u0`` as a vector, after checking that it is allowed."""
        u = np.broadcast_to(np.asarray(u0, dtype=float).ravel(), (self.u_min.size,)).copy()
        if np.any(u < self.u_min) or np.any(u > self.u_max):
            raise ValueError("u0 is outside the input limits.")
        return u

    def solve(self, u_prev: np.ndarray, y_free: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, QpSolution]:
        """Input ``u(k)``, always inside its limits, and the optimization behind it."""
        moves = self._gain @ (reference - y_free)
        low, high = self._bounds(u_prev, y_free)
        gamma = np.concatenate([high[self._use_high], -low[self._use_low]])
        multipliers, sweeps, converged = _hildreth_dual(self._p, gamma - self._m @ moves, self.max_sweeps, self.tol)
        moves = moves - self._h_inv_mt @ multipliers
        m = self.u_min.size
        du = np.clip(moves[:m], low[:m], high[:m])
        return np.clip(u_prev + du, self.u_min, self.u_max), QpSolution(moves, multipliers, sweeps, converged)


class ConstrainedMpc:
    """MPC with limits on moves, inputs and outputs, solved by Hildreth's method.

    At each sample, minimizes the cost of :class:`StateSpaceMpc` subject to
    ``du_min <= du(k+i) <= du_max`` and ``u_min <= u(k+i) <= u_max`` for the
    ``n_c`` free moves and ``y_min <= y(k+i) <= y_max`` for the ``n_p`` predicted
    outputs. The output limits are soft: exceeding them by ``e`` costs
    ``slack_weight * e^2``, which keeps the problem solvable after a disturbance
    (``slack_weight=np.inf`` makes them hard).

    The applied move is always clipped to the move and input limits, so an
    unfinished optimization cannot violate them. Convergence is slow when ``r`` is
    small, more so with several inputs: ``max_sweeps`` may not be enough, so check
    ``solution.converged``.

    The loop starts at rest with the allowed input closest to zero; use
    :meth:`reset` for another starting point.

    Parameters
    ----------
    a, b, c, n_p, n_c, q, r
        As in :meth:`StateSpaceMpc.design`.
    du_min, du_max, u_min, u_max : float or np.ndarray, shape (m,)
        ``du_min <= 0 <= du_max``. Infinite limits are ignored.
    y_min, y_max : float or np.ndarray, shape (p,)
    slack_weight : float
    max_sweeps, tol
        As in :func:`hildreth_qp`.

    Attributes
    ----------
    unconstrained : StateSpaceMpc
        The same design without limits (gains, poles, prediction matrices).
    solution : QpSolution or None
        Optimization of the last :meth:`step`; ``solution.converged`` should be
        monitored.
    """

    def __init__(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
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
        max_sweeps: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        self.unconstrained = StateSpaceMpc.design(a, b, c, n_p, n_c, q, r)
        base, p = self.unconstrained, self.unconstrained.c.shape[0]
        self._qp = _MoveQp(
            base.phi, base.hessian, _matrix(q, (p, p), "q"), base.k_gain.shape[0],
            du_min, du_max, u_min, u_max, y_min, y_max, slack_weight, max_sweeps, tol,
        )
        self.n_c, self.u_min, self.u_max = n_c, self._qp.u_min, self._qp.u_max
        self.reset(u0=np.clip(0.0, self.u_min, self.u_max))

    def reset(self, x0: np.ndarray | None = None, u0: np.ndarray | float = 0.0) -> None:
        """Start from state ``x0`` (zeros by default) with the input ``u0``, inside its limits, already applied."""
        n = self.unconstrained.c.shape[1]
        self._x_prev = np.zeros(n) if x0 is None else np.array(x0, dtype=float).reshape(n)
        self._u_prev = self._qp.start(u0)
        self.solution: QpSolution | None = None

    def step(self, x: np.ndarray, r: np.ndarray | float) -> np.ndarray:
        """Control ``u(k)``, shape (m,), for the measured state; ``r`` as in :meth:`StateSpaceMpc.step`."""
        c = self.unconstrained.c
        x = np.asarray(x, dtype=float).reshape(c.shape[1])
        u = self._step_incremental(np.concatenate([x - self._x_prev, c @ x]), r)
        self._x_prev = x.copy()
        return u

    def _step_incremental(self, xi: np.ndarray, r: np.ndarray | float) -> np.ndarray:
        base = self.unconstrained
        reference = _stack_reference(r, base.n_p, base.c.shape[0])
        self._u_prev, self.solution = self._qp.solve(self._u_prev, base.f @ xi, reference)
        return self._u_prev.copy()


class OutputFeedbackMpc:
    """MPC driven by noisy outputs: a stationary Kalman filter estimates ``xi = [dx; y]``.

    The model is ``xi(k+1) = A_a xi(k) + B_a [du(k) + w(k)]``, ``y_m(k) = C_a xi(k) + v(k)``:
    ``w`` is the change of an unknown load at the plant input, and ``v`` the sensor
    noise. Because the load enters only through its changes, a constant one leaves
    no offset. The filter is told the move really applied, after the limits.

    The loop starts at rest with zero output and the allowed input closest to zero;
    building this object also resets the controller.

    Parameters
    ----------
    a, b : np.ndarray, shapes (n, n) and (n, m)
        At least as many inputs as outputs.
    controller : StateSpaceMpc or ConstrainedMpc
        Designed for the same plant. It is driven by this object; do not call its
        ``step`` directly.
    q_load : float or np.ndarray, shape (m, m)
        Covariance of ``w``, positive definite. Larger means a faster filter that
        passes more noise to the input.
    r_noise : float or np.ndarray, shape (p, p)
        Covariance of ``v``. A scalar means that value times the identity.

    Attributes
    ----------
    xi : np.ndarray, shape (n + p,)
        Estimate used by the last :meth:`step`.
    kalman_gain : np.ndarray, shape (n + p, p)
    observer_poles : np.ndarray
        Eigenvalues of the estimation error; together with the poles of the
        controller they are the poles of the loop while no limit is active.
    """

    def __init__(
        self,
        a: np.ndarray,
        b: np.ndarray,
        controller: StateSpaceMpc | ConstrainedMpc,
        q_load: np.ndarray | float,
        r_noise: np.ndarray | float,
    ) -> None:
        self.controller = controller
        c = controller.c if isinstance(controller, StateSpaceMpc) else controller.unconstrained.c
        p, n = c.shape
        self._a, self._b = incremental_model(a, b, c)
        self._c = np.hstack([np.zeros((p, n)), np.eye(p)])
        m = self._b.shape[1]
        if p > m:
            raise ValueError("more outputs than inputs: they cannot all be held without offset.")
        q_load, r_noise = (
            np.asarray(v, dtype=float) * np.eye(size) if np.ndim(v) == 0 else _matrix(v, (size, size), name)
            for v, size, name in ((q_load, m, "q_load"), (r_noise, p, "r_noise"))
        )
        for matrix, name in ((q_load, "q_load"), (r_noise, "r_noise")):
            if not np.allclose(matrix, matrix.T) or np.min(np.linalg.eigvalsh(matrix)) <= 0.0:
                raise ValueError(f"{name} must be symmetric positive definite.")
        _, self.kalman_gain, l_gain = steady_state_kalman_gain(self._a, self._c, self._b @ q_load @ self._b.T, r_noise)
        self.observer_poles = np.linalg.eigvals(self._a - l_gain @ self._c)
        self.reset(u0=np.clip(0.0, controller.u_min, controller.u_max))

    def reset(self, y0: np.ndarray | float = 0.0, u0: np.ndarray | float = 0.0) -> None:
        """Start at rest with output ``y0`` and the input ``u0`` already applied."""
        p, size = self._c.shape
        self.controller.reset(u0=u0)
        self._xi_predicted = np.zeros(size)
        self._xi_predicted[size - p :] = np.asarray(y0, dtype=float)
        self.xi = self._xi_predicted.copy()

    def step(self, y: np.ndarray | float, r: np.ndarray | float) -> np.ndarray:
        """Control ``u(k)``, shape (m,), for the measured output; ``r`` as in :meth:`StateSpaceMpc.step`."""
        y = np.asarray(y, dtype=float).reshape(self._c.shape[0])
        self.xi = self._xi_predicted + self.kalman_gain @ (y - self._c @ self._xi_predicted)
        u_prev = self.controller._u_prev
        u = self.controller._step_incremental(self.xi, r)
        self._xi_predicted = self._a @ self.xi + self._b @ (u - u_prev)
        return u


class UnrestrictedHorizonController:
    """Unrestricted horizon predictive control (UHPC) of a single-input single-output plant.

    For ``A (1 - q^-1) y(k) = q^-nk B du(k) + C e(k)``, the output at ``k + N`` is
    predicted with the input held after the present move, and that move is

    ``du(k) = [r - free response at k + N] / (weight + h)``,

    where ``h`` is the step response of the plant after ``N - nk + 1`` samples. It is
    the MPC with one free move that looks only at the last output, with move weight
    ``weight * h``. For a stable plant and a long horizon the closed loop keeps the
    poles of the plant and adds one at ``weight / (weight + static gain)``.

    Parameters
    ----------
    a, b, c : np.ndarray
        Polynomials in powers of ``q^-1``; ``a[0] = c[0] = 1``, and ``b[0]`` multiplies
        ``u(k - nk)``. ``c`` must have its roots inside the unit circle.
    nk : int
        Delay, at least 1.
    horizon : int
        ``N >= nk``. Only ``N - nk`` matters to the response.
    weight : float
        Weight of the present move, with the sign of ``h``.
    u_min, u_max : float
        Limits. The applied input is clipped, and the predictor is told. The loop
        starts with the allowed input closest to zero.

    Attributes
    ----------
    h : float
    r_poly, s_poly, t_poly : np.ndarray
        The same law as ``R u(k) = T r(k) - S y(k)``.
    poles : np.ndarray
        Closed-loop poles from reference to output; the roots of ``C`` are cancelled.
        No horizon guarantees stability, so they should be checked.
    """

    def __init__(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        nk: int,
        horizon: int,
        weight: float,
        u_min: float = -np.inf,
        u_max: float = np.inf,
    ) -> None:
        a, b, c = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (a, b, c))
        if a[0] != 1.0 or c[0] != 1.0:
            raise ValueError("a and c must be monic.")
        if nk < 1 or horizon < nk:
            raise ValueError("the horizon must be at least the delay, and the delay at least 1.")
        if c.size > 1 and np.max(np.abs(np.roots(c))) >= 1.0:
            raise ValueError("c must have its roots inside the unit circle.")
        if u_min > u_max:
            raise ValueError("u_min must not exceed u_max.")
        a_int = np.convolve(a, [1.0, -1.0])
        n = max(a_int.size - 1, b.size, c.size - 1)
        a_int, b, c = (np.append(v, np.zeros(size - v.size)) for v, size in ((a_int, n + 1), (b, n), (c, n + 1)))
        self._a = np.hstack([-a_int[1:, None], np.eye(n)[:, : n - 1]])
        self._b, self._gamma = b, c[1:] - a_int[1:]
        rows = [np.eye(n)[0]]                                               # C A^i, i = 0..N
        for _ in range(horizon):
            rows.append(rows[-1] @ self._a)
        self.h = float(rows[horizon - nk] @ b)
        size = max(abs(float(row @ b)) for row in rows[: horizon - nk + 1])
        if abs(weight + self.h) <= 1e-9 * (abs(weight) + size):
            raise ValueError("weight + h is zero: change the horizon or the weight.")
        self._divisor = weight + self.h
        self._row, self._innovation = rows[horizon], float(rows[horizon - 1] @ self._gamma)
        self._past = np.array([rows[horizon - i] @ b for i in range(1, nk)])
        self.nk, self.u_min, self.u_max = nk, float(u_min), float(u_max)

        def divide(num: np.ndarray, den: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
            """``num / den = quotient + q^-steps remainder / den``."""
            rest = np.append(num, np.zeros(max(steps + den.size - 1 - num.size, 0)))
            quotient = np.zeros(steps)
            for i in range(steps):
                quotient[i] = rest[i]
                rest[i : i + den.size] -= quotient[i] * den
            return quotient, rest[steps:]

        e, f = divide(c, a_int, horizon)
        _, past = divide(np.convolve(e, b), c, horizon - nk + 1)
        moves = np.append(self._divisor * c, np.zeros(max(past.size + 1 - c.size, 0)))
        moves[1 : past.size + 1] += past
        self.r_poly = np.convolve(moves, [1.0, -1.0]) / self._divisor
        self.s_poly, self.t_poly = f / self._divisor, c / self._divisor
        self._c = c
        _, tail = divide(b, a_int, horizon - nk)
        characteristic = weight * a_int
        tail = np.append(tail, np.zeros(max(a_int.size - tail.size, 0)))
        characteristic = np.append(characteristic, np.zeros(tail.size - characteristic.size)) + tail
        self.poles = np.roots(characteristic)
        self._u_start = min(max(0.0, self.u_min), self.u_max)
        self.reset(self._u_start)

    def reset(self, u0: float = 0.0, y0: float = 0.0) -> None:
        """Start at rest with output ``y0`` and the input ``u0``, inside its limits, already applied."""
        if not self.u_min <= u0 <= self.u_max:
            raise ValueError("u0 is outside the input limits.")
        n = self._b.size
        # Rest of the innovation form with y = y0 and no moves: x_i = -(a_{i+1} + ... + a_n) y0.
        a_int = -self._a[:, 0]
        self._x = np.array([1.0 if i == 0 else -np.sum(a_int[i:]) for i in range(n)]) * y0
        self._moves = np.zeros(self.nk)                                     # du(k-nk+1), ..., du(k)
        self._u_prev = float(u0)

    def step(self, y: float, r: float) -> float:
        """Control ``u(k)`` for the measured ``y(k)``; ``r`` is the reference wanted at ``k + nk``."""
        innovation = y - self._x[0]
        free = self._row @ self._x + self._innovation * innovation + self._past @ self._moves[1:]
        u = min(max(self._u_prev + (r - free) / self._divisor, self.u_min), self.u_max)
        self._moves = np.append(self._moves[1:], u - self._u_prev)
        self._x = self._a @ self._x + self._b * self._moves[0] + self._gamma * innovation
        self._u_prev = u
        return u

    def rst(self, ts: float = 1.0) -> RstController:
        """The same controller as an :class:`~control_algorithms.embedded.RstController`, which generates C code."""
        controller = RstController(self.r_poly, self.s_poly, self.t_poly, self.u_min, self.u_max, ts, ao_poly=self._c)
        controller.reset(u0=self._u_start)
        return controller


class MpcTuningCost:
    """One number for a tuning of :class:`StateSpaceMpc`, computed on the closed loop.

    A tuning is ``x = [n_p, n_c, log10 r_1..r_m, log10 q_2..q_p]`` (``q_1 = 1``:
    only ratios of weights matter). The horizons are rounded and ``n_c`` is
    limited to ``n_p``. With a unit reference step on one output at a time,

    ``J = t_s + 0.2 [M - overshoot]_+ + 5 [S - sensitivity]_+ + w_u V``

    where ``t_s`` is the time in seconds after which every output stays within
    2 % of its reference, ``M`` the overshoot of the stepped output in %, ``S`` the peak of the input
    sensitivity (largest singular value; the distance to the critical point is
    ``1/S`` for one input) and ``V`` the total variation of the inputs. The worst
    reference channel counts and, with several plants, the worst plant. An
    unstable loop costs ``1000`` times its spectral radius.

    Parameters
    ----------
    plants : sequence of (A, B, C)
        The controller is designed on the first one and evaluated on all of them,
        with the same states measured.
    ts : float
        Sampling period in seconds.
    steps : int
        Samples simulated; must cover the settling time.
    overshoot : float
        Overshoot allowed, in %.
    sensitivity : float
        Sensitivity peak allowed.
    variation_weight : float
        ``w_u``.
    """

    def __init__(
        self,
        plants: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
        ts: float,
        steps: int = 300,
        overshoot: float = 2.0,
        sensitivity: float = 1.4,
        variation_weight: float = 0.02,
    ) -> None:
        self.plants = [tuple(np.atleast_2d(np.asarray(v, dtype=float)) for v in plant) for plant in plants]
        self.ts, self.steps = ts, steps
        self.overshoot, self.sensitivity, self.variation_weight = overshoot, sensitivity, variation_weight
        self._z = np.exp(1j * np.pi * np.logspace(-3, 0, 120))
        self._models = []
        for a, b, c in self.plants:
            a_aug, b_aug = incremental_model(a, b, c)
            eye = np.eye(a_aug.shape[0])
            self._models.append((a_aug, b_aug, np.stack([np.linalg.solve(z * eye - a_aug, b_aug) for z in self._z])))
        self._f = self._phi = np.zeros((0, 0))                                  # longest prediction matrices so far

    def tuning(self, x: np.ndarray) -> tuple[int, int, np.ndarray, np.ndarray]:
        """``n_p, n_c, Q, R`` described by one vector."""
        x = np.asarray(x, dtype=float).ravel()
        m, p = self.plants[0][1].shape[1], self.plants[0][2].shape[0]
        if x.size != 1 + m + p:
            raise ValueError(f"x must have {1 + m + p} entries.")
        n_p = max(1, int(np.rint(x[0])))
        n_c = min(max(1, int(np.rint(x[1]))), n_p)
        return n_p, n_c, np.diag(np.concatenate([[1.0], 10.0 ** x[2 + m :]])), np.diag(10.0 ** x[2 : 2 + m])

    def controller(self, x: np.ndarray) -> StateSpaceMpc:
        """The controller described by one vector."""
        n_p, n_c, q, r = self.tuning(x)
        return StateSpaceMpc.design(*self.plants[0], n_p, n_c, q, r)

    def _gain(self, x: np.ndarray) -> np.ndarray:
        """Gain of :meth:`controller`, from slices of prediction matrices that are computed once."""
        n_p, n_c, q, r = self.tuning(x)
        a, b, _ = self._models[0]
        m, p = r.shape[0], q.shape[0]
        if self._f.shape[0] < p * n_p or self._phi.shape[1] < m * n_c:
            longest = max(n_p, self._f.shape[0] // p)
            c_aug = np.hstack([np.zeros((p, a.shape[0] - p)), np.eye(p)])
            self._f, self._phi = prediction_matrices(a, b, c_aug, longest, max(n_c, self._phi.shape[1] // m))
        f, phi = self._f[: p * n_p], self._phi[: p * n_p, : m * n_c]
        weighted = phi.T * np.tile(np.diag(q), n_p)
        return np.linalg.solve(weighted @ phi + np.diag(np.tile(np.diag(r), n_c)), weighted @ f)[:m]

    def indices(self, gains: np.ndarray, plant: int = 0) -> dict[str, np.ndarray]:
        """Closed-loop indices of a batch of gains ``K``, shape (L, m, n + p), on one plant.

        Returns
        -------
        dict
            ``settling`` [s], ``overshoot`` [%], ``sensitivity``, ``variation`` and
            ``radius`` (spectral radius), each of shape (L,).
        """
        a, b, transfer = self._models[plant]
        gains = np.asarray(gains, dtype=float)
        size, p = gains.shape[0], self.plants[plant][2].shape[0]
        closed = a - b @ gains
        radius = np.max(np.abs(np.linalg.eigvals(closed)), axis=1)
        stable = np.nonzero(radius < 1.0)[0]
        out = {name: np.full(size, np.inf) for name in ("settling", "overshoot", "sensitivity", "variation")}
        out["radius"] = radius
        if stable.size == 0:
            return out
        k, closed = gains[stable], closed[stable]
        k_y = k[:, :, -p:]                                                      # gain on the reference
        xi = np.zeros((stable.size, a.shape[0], p))                             # one column per reference channel
        error, moves = np.zeros((self.steps, stable.size, p, p)), np.zeros((self.steps, *k_y.shape))
        for i in range(self.steps):
            moves[i] = k_y - k @ xi
            xi = closed @ xi + b @ k_y
            error[i] = xi[:, -p:] - np.eye(p)
        outside = np.any(np.abs(error) > 0.02, axis=(2, 3))
        last = np.where(outside.any(axis=0), self.steps - np.argmax(outside[::-1], axis=0), 0)
        out["settling"][stable] = (last + 1) * self.ts
        own = np.max(np.diagonal(error, axis1=2, axis2=3), axis=(0, 2))
        out["overshoot"][stable] = 100.0 * np.maximum(own, 0.0)
        out["variation"][stable] = np.max(np.sum(np.abs(moves), axis=(0, 2)), axis=1)
        returned = np.eye(b.shape[1]) + k[:, None] @ transfer[None]             # I + K (zI - A)^-1 B
        out["sensitivity"][stable] = 1.0 / np.min(np.linalg.svd(returned, compute_uv=False)[..., -1], axis=1)
        return out

    def from_gains(self, gains: np.ndarray) -> np.ndarray:
        """Cost ``J`` of a batch of gains, shape (L, m, n + p): the worst plant counts."""
        worst = np.zeros(len(gains))
        for plant in range(len(self.plants)):
            index = self.indices(gains, plant)
            with np.errstate(invalid="ignore"):
                value = index["settling"] + 0.2 * np.maximum(index["overshoot"] - self.overshoot, 0.0)
                value += 5.0 * np.maximum(index["sensitivity"] - self.sensitivity, 0.0)
                value += self.variation_weight * index["variation"]
            worst = np.maximum(worst, np.where(index["radius"] < 1.0, value, 1000.0 * index["radius"]))
        return worst

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Cost of each row of ``x``, shape (L, 1 + m + p); shape (L,)."""
        return self.from_gains(np.stack([self._gain(row) for row in np.atleast_2d(x)]))

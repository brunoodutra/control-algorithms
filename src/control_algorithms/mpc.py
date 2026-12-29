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

Conventions: ``A (n, n)``, ``B (n, m)``, ``C (p, n)``, output weight ``Q (p, p)``,
move weight ``R (m, m)``. Stacked vectors go sample by sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from control_algorithms.kalman import steady_state_kalman_gain
from control_algorithms.lqr import incremental_model

__all__ = ["ConstrainedMpc", "OutputFeedbackMpc", "QpSolution", "StateSpaceMpc", "hildreth_qp", "prediction_matrices"]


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
        phi, h = self.unconstrained.phi, self.unconstrained.hessian
        p, m = self.unconstrained.c.shape[0], self.unconstrained.k_gain.shape[0]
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
        self._h_inv_mt = np.linalg.solve(h, self._m.T)
        self._p = self._m @ self._h_inv_mt
        self._p += np.diag(np.concatenate([inverse_weight[self._use_high], inverse_weight[self._use_low]]))
        self._gain = np.linalg.solve(h, phi.T @ np.kron(np.eye(n_p), _matrix(q, (p, p), "q")))
        self.reset(u0=np.clip(0.0, self.u_min, self.u_max))

    def _bounds(self, u_prev: np.ndarray, y_free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Limits on ``[dU; u(k+1..k+n_c-1) - u(k-1); Phi dU]``; the first move carries both of its limits."""
        n_c = self.n_c
        low = [np.maximum(self.du_min, self.u_min - u_prev), np.tile(self.du_min, n_c - 1)]
        high = [np.minimum(self.du_max, self.u_max - u_prev), np.tile(self.du_max, n_c - 1)]
        low += [np.tile(self.u_min - u_prev, n_c - 1), self._y_low - y_free]
        high += [np.tile(self.u_max - u_prev, n_c - 1), self._y_high - y_free]
        return np.concatenate(low), np.concatenate(high)

    def reset(self, x0: np.ndarray | None = None, u0: np.ndarray | float = 0.0) -> None:
        """Start from state ``x0`` (zeros by default) with the input ``u0``, inside its limits, already applied."""
        m, n = self.u_min.size, self.unconstrained.c.shape[1]
        self._x_prev = np.zeros(n) if x0 is None else np.array(x0, dtype=float).reshape(n)
        self._u_prev = np.broadcast_to(np.asarray(u0, dtype=float).ravel(), (m,)).copy()
        if np.any(self._u_prev < self.u_min) or np.any(self._u_prev > self.u_max):
            raise ValueError("u0 is outside the input limits.")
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
        y_free = base.f @ xi
        moves = self._gain @ (_stack_reference(r, base.n_p, base.c.shape[0]) - y_free)
        low, high = self._bounds(self._u_prev, y_free)
        gamma = np.concatenate([high[self._use_high], -low[self._use_low]])
        multipliers, sweeps, converged = _hildreth_dual(self._p, gamma - self._m @ moves, self.max_sweeps, self.tol)
        moves = moves - self._h_inv_mt @ multipliers
        self.solution = QpSolution(moves, multipliers, sweeps, converged)
        m = self.u_min.size
        du = np.clip(moves[:m], low[:m], high[:m])
        self._u_prev = np.clip(self._u_prev + du, self.u_min, self.u_max)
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

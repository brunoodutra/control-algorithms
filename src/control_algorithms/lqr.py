"""Discrete-time linear quadratic regulator (LQR).

Notebook ``lqr/discrete_lqr.ipynb``: for ``x(k+1) = A x(k) + B u(k)`` and the cost

``J = sum_{k=0}^{N-1} [x'(k) Q x(k) + u'(k) R u(k)] + x'(N) P_N x(N)``,

dynamic programming gives ``u(k) = -K(k) x(k)`` with a backward Riccati
recursion (:func:`finite_horizon_lqr`). As ``N`` grows the gain converges to the
constant one of :func:`discrete_lqr`. :func:`incremental_model` writes the plant
in the state ``[x(k) - x(k-1); y(k) - r]`` and the input ``u(k) - u(k-1)``, which
adds integral action; :class:`IncrementalLqr` runs the resulting law.

Notebook ``lqr/lqg.ipynb``: with noisy partial measurements the state is replaced
by its Kalman estimate. :class:`LqgController` runs filter and regulator together
and :func:`lqg_cost` gives the average cost per sample.

Notebook ``lqr/state_space_servo_2dof.ipynb``: :class:`StateSpaceServo` follows a
reference model and cancels a constant input disturbance that it estimates, so
the reference response and the disturbance rejection are designed separately.

Conventions: ``A (n, n)``, ``B (n, m)``, ``C (p, n)``, ``Q (n, n)``, ``R (m, m)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from control_algorithms.kalman import steady_state_kalman_gain

__all__ = [
    "IncrementalLqr",
    "LqgController",
    "StateSpaceServo",
    "discrete_lqr",
    "finite_horizon_lqr",
    "incremental_model",
    "lqg_cost",
]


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


def lqg_cost(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    q_noise: np.ndarray,
    r_noise: np.ndarray,
) -> tuple[float, float]:
    """Minimum average cost per sample ``E[x' Q x + u' R u]`` of the LQG problem.

    Returns
    -------
    state_term : float
        ``trace(P Q_noise)``: what remains even if the state is measured exactly.
    estimation_term : float
        ``trace(K' (R + B' P B) K P_f)``, the price of using the estimate, with
        ``P_f`` the covariance of the filtered estimation error.
    """
    a, b, q, r = _check_problem(a, b, q, r)
    n = a.shape[0]
    c = _matrix(c, None, "c")
    c, q_noise = _matrix(c, (c.shape[0], n), "c"), _matrix(q_noise, (n, n), "q_noise")
    r_noise = _matrix(r_noise, (c.shape[0], c.shape[0]), "r_noise")
    k_gain, p, _ = discrete_lqr(a, b, q, r)
    p_pred, k_filter, _ = steady_state_kalman_gain(a, c, q_noise, r_noise)
    p_filtered = p_pred - k_filter @ c @ p_pred
    weight = k_gain.T @ (r + b.T @ p @ b) @ k_gain
    return float(np.trace(p @ q_noise)), float(np.trace(weight @ p_filtered))


@dataclass
class LqgController:
    """Stationary Kalman filter followed by the LQR gain.

    ``x(k|k) = x(k|k-1) + K_f [y(k) - C x(k|k-1)]``, ``u(k) = -K [x(k|k) - x_ref]``,
    ``x(k+1|k) = A x(k|k) + B u(k)``. The filter receives the saturated input, the
    one the plant receives.

    Parameters
    ----------
    a, b, c : np.ndarray, shapes (n, n), (n, m) and (p, n)
    k_gain : np.ndarray, shape (m, n)
        Regulator gain.
    k_filter : np.ndarray, shape (n, p)
        Filter gain ``K_f`` (not the predictor gain ``A K_f``).
    u_min, u_max : float or np.ndarray
        Actuator limits.
    """

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    k_gain: np.ndarray
    k_filter: np.ndarray
    u_min: float | np.ndarray = -np.inf
    u_max: float | np.ndarray = np.inf
    x_pred: np.ndarray = field(init=False, repr=False)
    x_hat: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.a, self.b, self.c = (_matrix(v, None, s) for v, s in ((self.a, "a"), (self.b, "b"), (self.c, "c")))
        n, m, p = self.a.shape[0], self.b.shape[1], self.c.shape[0]
        self.a, self.b = _matrix(self.a, (n, n), "a"), _matrix(self.b, (n, m), "b")
        self.c = _matrix(self.c, (p, n), "c")
        self.k_gain = _matrix(self.k_gain, (m, n), "k_gain")
        self.k_filter = _matrix(self.k_filter, (n, p), "k_filter")
        self.reset()

    @classmethod
    def design(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        q: np.ndarray,
        r: np.ndarray,
        q_noise: np.ndarray,
        r_noise: np.ndarray,
        u_min: float | np.ndarray = -np.inf,
        u_max: float | np.ndarray = np.inf,
    ) -> LqgController:
        """Weights ``q, r`` set the regulator; covariances ``q_noise, r_noise`` set the filter."""
        k_gain, _, _ = discrete_lqr(a, b, q, r)
        n, p = np.atleast_2d(a).shape[0], np.atleast_2d(c).shape[0]
        _, k_filter, _ = steady_state_kalman_gain(
            a, c, _matrix(q_noise, (n, n), "q_noise"), _matrix(r_noise, (p, p), "r_noise")
        )
        return cls(a, b, c, k_gain, k_filter, u_min, u_max)

    def reset(self, x0: np.ndarray | None = None) -> None:
        """Set the first prediction ``x(0|-1)`` (zeros by default)."""
        n = self.a.shape[0]
        self.x_pred = np.zeros(n) if x0 is None else np.array(x0, dtype=float).reshape(n)
        self.x_hat = self.x_pred.copy()

    def step(self, y: np.ndarray | float, x_ref: np.ndarray | None = None) -> np.ndarray:
        """Control ``u(k)``, shape (m,), from the measurement ``y(k)`` and the target state ``x_ref``."""
        n, p = self.a.shape[0], self.c.shape[0]
        y = np.asarray(y, dtype=float).reshape(p)
        target = np.zeros(n) if x_ref is None else np.asarray(x_ref, dtype=float).reshape(n)
        self.x_hat = self.x_pred + self.k_filter @ (y - self.c @ self.x_pred)
        u = np.clip(-self.k_gain @ (self.x_hat - target), self.u_min, self.u_max)
        self.x_pred = self.a @ self.x_hat + self.b @ u
        return u

    def compensator(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Matrices ``(A_c, B_c, C_c, D_c)`` of the controller seen as a system from ``y`` to ``u``.

        Its state is ``x(k|k-1)``; valid without saturation and with ``x_ref = 0``.
        """
        correct = np.eye(self.a.shape[0]) - self.k_filter @ self.c
        closed = self.a - self.b @ self.k_gain
        return closed @ correct, closed @ self.k_filter, -self.k_gain @ correct, -self.k_gain @ self.k_filter


@dataclass
class StateSpaceServo:
    """Two-degree-of-freedom servo for a square plant with a constant input disturbance.

    Plant: ``x(k+1) = A x + B (u + d)``, ``y = C x``, as many outputs as inputs.

    - Reference model: ``u_m = -K_m x_m + N_m r``, ``x_m(k+1) = A x_m + B u_m``.
    - Filter: estimates ``x`` and ``d`` from ``y`` and the applied input.
    - Control: ``u = u_m - K (x_hat - x_m) - d_hat``.

    With an exact model the response to ``r`` is that of the reference model,
    whatever ``K`` and the filter are. The estimate of ``d`` is the integral
    action; the filter receives the saturated input, so it does not wind up.

    Parameters
    ----------
    a, b, c : np.ndarray, shapes (n, n), (n, m) and (m, n)
    k_gain : np.ndarray, shape (m, n)
        Feedback gain ``K``.
    k_filter : np.ndarray, shape (n + m, m)
        Filter gain for the state ``[x; d]``.
    k_model : np.ndarray, shape (m, n)
        Gain ``K_m`` of the reference model.
    u_min, u_max : float or np.ndarray
        Actuator limits.
    """

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    k_gain: np.ndarray
    k_filter: np.ndarray
    k_model: np.ndarray
    u_min: float | np.ndarray = -np.inf
    u_max: float | np.ndarray = np.inf
    n_model: np.ndarray = field(init=False, repr=False)
    x_model: np.ndarray = field(init=False, repr=False)
    x_pred: np.ndarray = field(init=False, repr=False)
    d_pred: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.a, self.b, self.c = (_matrix(v, None, s) for v, s in ((self.a, "a"), (self.b, "b"), (self.c, "c")))
        n, m = self.a.shape[0], self.b.shape[1]
        self.a, self.b = _matrix(self.a, (n, n), "a"), _matrix(self.b, (n, m), "b")
        self.c = _matrix(self.c, (m, n), "c")
        self.k_gain = _matrix(self.k_gain, (m, n), "k_gain")
        self.k_filter = _matrix(self.k_filter, (n + m, m), "k_filter")
        self.k_model = _matrix(self.k_model, (m, n), "k_model")
        closed = self.a - self.b @ self.k_model
        if np.max(np.abs(np.linalg.eigvals(closed))) >= 1.0:
            raise ValueError("the reference model a - b k_model must be stable.")
        self.n_model = np.linalg.inv(self.c @ np.linalg.solve(np.eye(n) - closed, self.b))
        self.reset()

    @staticmethod
    def disturbance_model(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``A_e, C_e`` of the state ``[x; d]`` with ``d(k+1) = d(k)`` entering with the input."""
        a, b, c = _matrix(a, None, "a"), _matrix(b, None, "b"), _matrix(c, None, "c")
        n, m = b.shape
        a_ext = np.block([[a, b], [np.zeros((m, n)), np.eye(m)]])
        return a_ext, np.hstack([c, np.zeros((c.shape[0], m))])

    @classmethod
    def design(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        q: np.ndarray,
        r: np.ndarray,
        q_noise: np.ndarray,
        q_disturbance: np.ndarray,
        r_noise: np.ndarray,
        k_model: np.ndarray | None = None,
        u_min: float | np.ndarray = -np.inf,
        u_max: float | np.ndarray = np.inf,
    ) -> StateSpaceServo:
        """LQR feedback and stationary Kalman filter.

        ``q_disturbance`` (m, m) is the covariance of the change of ``d`` per
        sample: the larger it is, the faster the integral action. ``k_model``
        defaults to the feedback gain.
        """
        k_gain, _, _ = discrete_lqr(a, b, q, r)
        n, m = np.atleast_2d(b).shape
        a_ext, c_ext = cls.disturbance_model(a, b, c)
        q_ext = np.zeros((n + m, n + m))
        q_ext[:n, :n] = _matrix(q_noise, (n, n), "q_noise")
        q_ext[n:, n:] = _matrix(q_disturbance, (m, m), "q_disturbance")
        p = c_ext.shape[0]
        _, k_filter, _ = steady_state_kalman_gain(a_ext, c_ext, q_ext, _matrix(r_noise, (p, p), "r_noise"))
        return cls(a, b, c, k_gain, k_filter, k_gain if k_model is None else k_model, u_min, u_max)

    def reset(self, x0: np.ndarray | None = None) -> None:
        """Start model and filter at ``x0`` (zeros by default), with no disturbance estimate."""
        n, m = self.b.shape
        self.x_model = np.zeros(n) if x0 is None else np.array(x0, dtype=float).reshape(n)
        self.x_pred, self.d_pred = self.x_model.copy(), np.zeros(m)

    def step(self, y: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Control ``u(k)``, shape (m,), from the measurement ``y(k)`` and the reference ``r(k)``."""
        n, m = self.b.shape
        innovation = np.asarray(y, dtype=float).reshape(m) - self.c @ self.x_pred
        x_hat = self.x_pred + self.k_filter[:n] @ innovation
        d_hat = self.d_pred + self.k_filter[n:] @ innovation
        u_model = -self.k_model @ self.x_model + self.n_model @ np.asarray(r, dtype=float).reshape(m)
        u = np.clip(u_model - self.k_gain @ (x_hat - self.x_model) - d_hat, self.u_min, self.u_max)
        self.x_model = self.a @ self.x_model + self.b @ u_model
        self.x_pred, self.d_pred = self.a @ x_hat + self.b @ (u + d_hat), d_hat
        return u

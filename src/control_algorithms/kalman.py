"""Discrete-time Kalman filtering.

Notebook ``kalman/kalman_filter.ipynb``: the linear discrete Kalman filter for

``x(k+1) = A x(k) + B u(k) + G w(k)``,  ``y(k) = C x(k) + v(k)``,

with ``w`` and ``v`` zero-mean, white and mutually uncorrelated, of covariances
``Q_w`` and ``R``. The filter alternates a measurement update,

``K(k) = P(k|k-1) C' S^-1(k)``, ``S(k) = C P(k|k-1) C' + R``,
``x(k|k) = x(k|k-1) + K(k) [y(k) - C x(k|k-1)]``,

with a time update, ``x(k+1|k) = A x(k|k) + B u(k)`` and
``P(k+1|k) = A P(k|k) A' + Q``, where ``Q = G Q_w G'``. The covariance
is propagated in Joseph form, which stays symmetric for any gain.

Neither the gain nor the covariance depends on the measured data, so
:func:`kalman_covariance_recursion` can produce the whole sequence offline.

Notebook ``kalman/steady_state_kalman.ipynb``: the fixed point of that
recursion is the stabilizing solution of the discrete algebraic Riccati
equation; :func:`steady_state_kalman_gain` returns it with the constant gains
``K`` and ``L = A K``, :class:`StationaryKalmanFilter` runs the resulting
observer, and :func:`stationary_error_covariance` gives the error covariance
of any constant gain through a Lyapunov equation.

Notebook ``kalman/extended_kalman_filter.ipynb``:
:class:`ExtendedKalmanFilter` carries the same two updates through a nonlinear
model, propagating the mean through the maps and the covariance through their
Jacobians.

Conventions: states are column vectors of shape ``(n, 1)``; ``A (n, n)``,
``B (n, m)``, ``C (p, n)``, ``Q (n, n)``, ``R (p, p)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "ExtendedKalmanFilter",
    "KalmanFilter",
    "StationaryKalmanFilter",
    "kalman_covariance_recursion",
    "process_noise_covariance",
    "steady_state_kalman_gain",
    "stationary_error_covariance",
]


def _as_matrix(x: np.ndarray | list, rows: int | None = None) -> np.ndarray:
    a = np.atleast_2d(np.asarray(x, dtype=float))
    if rows is not None and a.shape != (rows, 1):
        a = a.reshape(rows, 1)
    return a


def process_noise_covariance(g: np.ndarray, q_w: np.ndarray | float) -> np.ndarray:
    """``Q = G Q_w G^T`` from the noise input matrix and the noise covariance.

    Parameters
    ----------
    g : np.ndarray, shape (n, m_w)
        How the process noise enters the state equation.
    q_w : np.ndarray, shape (m_w, m_w), or float
        Covariance of ``w(k)``; a scalar is taken as a 1x1 covariance.

    Returns
    -------
    q : np.ndarray, shape (n, n)
    """
    g = np.atleast_2d(np.asarray(g, dtype=float))
    q_w_mat = np.atleast_2d(np.asarray(q_w, dtype=float))
    return g @ q_w_mat @ g.T


def kalman_covariance_recursion(
    a: np.ndarray,
    c: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    p0: np.ndarray,
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gain and covariance sequences of the filter, computed without any measurement.

    Parameters
    ----------
    a : np.ndarray, shape (n, n)
    c : np.ndarray, shape (p, n)
    q : np.ndarray, shape (n, n)
        Process noise covariance ``G Q_w G^T``.
    r : np.ndarray, shape (p, p)
        Sensor noise covariance, positive definite.
    p0 : np.ndarray, shape (n, n)
        Covariance of the initial estimate, ``P(0|-1)``.
    n_steps : int
        Number of samples to propagate.

    Returns
    -------
    gain : np.ndarray, shape (n_steps, n, p)
        ``K(k)``.
    p_filtered : np.ndarray, shape (n_steps, n, n)
        ``P(k|k)``.
    p_predicted : np.ndarray, shape (n_steps, n, n)
        ``P(k|k-1)``.

    Notes
    -----
    Chaining the three recursions is a Riccati difference equation. When
    ``(a, c)`` is detectable and ``q`` is positive semidefinite with the pair
    ``(a, q)`` stabilizable, the sequences converge to constants; the limit of
    ``p_predicted`` solves the discrete algebraic Riccati equation of the
    problem dual to the LQR.
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    c = np.atleast_2d(np.asarray(c, dtype=float))
    q = np.atleast_2d(np.asarray(q, dtype=float))
    r = np.atleast_2d(np.asarray(r, dtype=float))
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1.")
    n = a.shape[0]
    eye = np.eye(n)
    p_pred = np.atleast_2d(np.asarray(p0, dtype=float)).copy()
    gain = np.empty((n_steps, n, c.shape[0]))
    p_filtered = np.empty((n_steps, n, n))
    p_predicted = np.empty((n_steps, n, n))
    for k in range(n_steps):
        s = c @ p_pred @ c.T + r
        k_gain = p_pred @ c.T @ np.linalg.inv(s)
        i_kc = eye - k_gain @ c
        p_filt = i_kc @ p_pred @ i_kc.T + k_gain @ r @ k_gain.T
        gain[k] = k_gain
        p_filtered[k] = p_filt
        p_predicted[k] = p_pred
        p_pred = a @ p_filt @ a.T + q
    return gain, p_filtered, p_predicted


@dataclass
class KalmanFilter:
    """Discrete Kalman filter for ``x(k+1) = A x + B u + G w``, ``y = C x + v``.

    Parameters
    ----------
    a : np.ndarray, shape (n, n)
    b : np.ndarray, shape (n, m)
    c : np.ndarray, shape (p, n)
    q : np.ndarray, shape (n, n)
        Process noise covariance ``G Q_w G^T`` (see :func:`process_noise_covariance`).
    r : np.ndarray, shape (p, p)
        Sensor noise covariance, positive definite.

    Attributes
    ----------
    x : np.ndarray, shape (n, 1)
        Current estimate: ``x(k|k-1)`` before :meth:`update`, ``x(k|k)`` after.
    p : np.ndarray, shape (n, n)
        Covariance of the current estimate.
    innovation : np.ndarray, shape (p, 1)
        Last ``y(k) - C x(k|k-1)``.
    innovation_covariance : np.ndarray, shape (p, p)
        Last ``S(k) = C P(k|k-1) C^T + R``.
    gain : np.ndarray, shape (n, p)
        Last ``K(k)``.

    Examples
    --------
    >>> kf = KalmanFilter(a, b, c, q, r)
    >>> kf.reset(x0, p0)
    >>> for y_k, u_k in zip(y, u):
    ...     x_hat = kf.step(y_k, u_k)
    """

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    q: np.ndarray
    r: np.ndarray
    x: np.ndarray = field(init=False, repr=False)
    p: np.ndarray = field(init=False, repr=False)
    innovation: np.ndarray = field(init=False, repr=False)
    innovation_covariance: np.ndarray = field(init=False, repr=False)
    gain: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.a = np.atleast_2d(np.asarray(self.a, dtype=float))
        self.b = np.atleast_2d(np.asarray(self.b, dtype=float))
        self.c = np.atleast_2d(np.asarray(self.c, dtype=float))
        self.q = np.atleast_2d(np.asarray(self.q, dtype=float))
        self.r = np.atleast_2d(np.asarray(self.r, dtype=float))
        n, p = self.a.shape[0], self.c.shape[0]
        if self.a.shape != (n, n):
            raise ValueError("a must be square.")
        if self.c.shape[1] != n or self.b.shape[0] != n:
            raise ValueError("b and c must have n rows and n columns respectively.")
        if self.q.shape != (n, n) or self.r.shape != (p, p):
            raise ValueError("q must be (n, n) and r must be (p, p).")
        self.reset(np.zeros((n, 1)), np.eye(n))

    @property
    def n_states(self) -> int:
        """Number of states ``n``."""
        return self.a.shape[0]

    @property
    def n_outputs(self) -> int:
        """Number of measured outputs ``p``."""
        return self.c.shape[0]

    def reset(self, x0: np.ndarray, p0: np.ndarray) -> None:
        """Set the initial estimate ``x(0|-1)`` and its covariance ``P(0|-1)``."""
        self.x = _as_matrix(x0, self.n_states)
        self.p = np.atleast_2d(np.asarray(p0, dtype=float)).copy()
        if self.p.shape != (self.n_states, self.n_states):
            raise ValueError("p0 must be (n, n).")
        self.innovation = np.zeros((self.n_outputs, 1))
        self.innovation_covariance = self.c @ self.p @ self.c.T + self.r
        self.gain = np.zeros((self.n_states, self.n_outputs))

    def update(self, y: np.ndarray | float) -> np.ndarray:
        """Measurement update with ``y(k)``; returns ``x(k|k)``.

        Parameters
        ----------
        y : np.ndarray, shape (p, 1), or float

        Returns
        -------
        x : np.ndarray, shape (n, 1)
        """
        y_vec = _as_matrix(y, self.n_outputs)
        self.innovation = y_vec - self.c @ self.x
        self.innovation_covariance = self.c @ self.p @ self.c.T + self.r
        self.gain = self.p @ self.c.T @ np.linalg.inv(self.innovation_covariance)
        self.x = self.x + self.gain @ self.innovation
        i_kc = np.eye(self.n_states) - self.gain @ self.c
        self.p = i_kc @ self.p @ i_kc.T + self.gain @ self.r @ self.gain.T  # Joseph form
        return self.x

    def predict(self, u: np.ndarray | float | None = None) -> np.ndarray:
        """Time update with the applied ``u(k)``; returns ``x(k+1|k)``.

        Parameters
        ----------
        u : np.ndarray, shape (m, 1), float or None
            ``None`` means a zero input.

        Returns
        -------
        x : np.ndarray, shape (n, 1)
        """
        u_vec = np.zeros((self.b.shape[1], 1)) if u is None else _as_matrix(u, self.b.shape[1])
        self.x = self.a @ self.x + self.b @ u_vec
        self.p = self.a @ self.p @ self.a.T + self.q
        return self.x

    def step(self, y: np.ndarray | float, u: np.ndarray | float | None = None) -> np.ndarray:
        """One sample: measurement update with ``y(k)``, then time update with ``u(k)``.

        Returns
        -------
        x_filtered : np.ndarray, shape (n, 1)
            ``x(k|k)``, taken before the time update.
        """
        x_filtered = self.update(y).copy()
        self.predict(u)
        return x_filtered

    def predictor_gain(self) -> np.ndarray:
        """Predictor-form gain ``L = A K`` of the last measurement update, shape (n, p)."""
        return self.a @ self.gain


def steady_state_kalman_gain(
    a: np.ndarray,
    c: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    method: str = "pencil",
    tol: float = 1e-14,
    max_iter: int = 5000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stabilizing solution of the filter DARE and the constant gains.

    Solves ``P = A P A' - A P C' (C P C' + R)^-1 C P A' + Q`` for the unique
    ``P >= 0`` whose gain makes ``A - L C`` stable.

    Parameters
    ----------
    a : np.ndarray, shape (n, n)
    c : np.ndarray, shape (p, n)
    q : np.ndarray, shape (n, n)
        Process noise covariance ``G Q_w G^T``.
    r : np.ndarray, shape (p, p)
        Sensor noise covariance, positive definite.
    method : {"pencil", "iteration"}
        ``"pencil"`` reads ``P = X2 X1^-1`` off the stable deflating subspace of
        the symplectic pencil (direct, one ordered QZ decomposition); ``"iteration"``
        runs the Riccati difference equation to its fixed point.
    tol, max_iter : float, int
        Stopping rule of ``"iteration"`` only.

    Returns
    -------
    p_cov : np.ndarray, shape (n, n)
        ``P``, the stationary covariance of the prediction error.
    k_gain : np.ndarray, shape (n, p)
        ``K = P C' (C P C' + R)^-1``, the filter gain.
    l_gain : np.ndarray, shape (n, p)
        ``L = A K``, the predictor gain of the observer ``A - L C``.

    Raises
    ------
    ValueError
        If the pencil has eigenvalues on the unit circle, which means there is
        no stabilizing solution (``(a, c)`` not detectable, or ``q`` not
        stabilizable through the pair).
    RuntimeError
        If ``"iteration"`` does not converge within ``max_iter``.
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    c = np.atleast_2d(np.asarray(c, dtype=float))
    q = np.atleast_2d(np.asarray(q, dtype=float))
    r = np.atleast_2d(np.asarray(r, dtype=float))
    n = a.shape[0]
    if method == "iteration":
        p_cov = np.zeros((n, n))
        for _ in range(max_iter):
            s = c @ p_cov @ c.T + r
            p_next = a @ p_cov @ a.T - a @ p_cov @ c.T @ np.linalg.solve(s, c @ p_cov @ a.T) + q
            delta = np.max(np.abs(p_next - p_cov)) / max(np.max(np.abs(p_next)), 1.0)
            p_cov = 0.5 * (p_next + p_next.T)
            if delta < tol:
                break
        else:
            raise RuntimeError("the Riccati iteration did not converge; try method='pencil'.")
    elif method == "pencil":
        from scipy.linalg import ordqz

        zero, eye = np.zeros((n, n)), np.eye(n)
        pencil_l = np.block([[a.T, zero], [-q, eye]])
        pencil_m = np.block([[eye, c.T @ np.linalg.solve(r, c)], [zero, a]])
        # Ordered Schur basis, not eigenvectors: a plant with dead time has repeated
        # poles at zero, whose eigenvectors are parallel.
        _, _, alpha, beta, _, z = ordqz(pencil_l, pencil_m, sort="iuc", output="real")
        inside = np.abs(alpha) < np.abs(beta)
        if not (inside[:n].all() and not inside[n:].any()):
            raise ValueError("no stabilizing solution: the pencil has eigenvalues on the unit circle.")
        p_cov = np.linalg.solve(z[:n, :n].T, z[n:, :n].T).T
        p_cov = 0.5 * (p_cov + p_cov.T)
        s = c @ p_cov @ c.T + r
        residual = a @ p_cov @ a.T - a @ p_cov @ c.T @ np.linalg.solve(s, c @ p_cov @ a.T) + q - p_cov
        if np.max(np.abs(residual)) > 1e-6 * max(np.max(np.abs(p_cov)), np.max(np.abs(q))):
            raise ValueError("the Riccati solution is inaccurate: check stabilizability or rescale the model.")
    else:
        raise ValueError("method must be 'pencil' or 'iteration'.")
    k_gain = p_cov @ c.T @ np.linalg.inv(c @ p_cov @ c.T + r)
    return p_cov, k_gain, a @ k_gain


def stationary_error_covariance(
    a: np.ndarray, c: np.ndarray, q: np.ndarray, r: np.ndarray, l_gain: np.ndarray
) -> np.ndarray:
    """Stationary prediction error covariance of a constant-gain filter.

    Solves the discrete Lyapunov equation ``Pi = M Pi M' + Q + L R L'`` with
    ``M = A - L C``, by vectorization. With the optimal ``L`` it returns the
    solution of the Riccati equation; with any other stabilizing gain it
    returns something larger, which is how the optimality of the Kalman gain
    is measured rather than assumed.

    Parameters
    ----------
    a : np.ndarray, shape (n, n)
    c : np.ndarray, shape (p, n)
    q : np.ndarray, shape (n, n)
    r : np.ndarray, shape (p, p)
    l_gain : np.ndarray, shape (n, p)
        Predictor gain; ``A - L C`` must be stable.

    Returns
    -------
    pi : np.ndarray, shape (n, n)

    Raises
    ------
    ValueError
        If ``A - L C`` is not stable, so no stationary covariance exists.
    """
    a = np.atleast_2d(np.asarray(a, dtype=float))
    c = np.atleast_2d(np.asarray(c, dtype=float))
    q = np.atleast_2d(np.asarray(q, dtype=float))
    r = np.atleast_2d(np.asarray(r, dtype=float))
    l_gain = np.atleast_2d(np.asarray(l_gain, dtype=float))
    m = a - l_gain @ c
    if np.max(np.abs(np.linalg.eigvals(m))) >= 1.0:
        raise ValueError("a - l_gain @ c is not stable: there is no stationary error covariance.")
    n = a.shape[0]
    rhs = (q + l_gain @ r @ l_gain.T).reshape(-1, order="F")
    pi = np.linalg.solve(np.eye(n * n) - np.kron(m, m), rhs)
    pi = pi.reshape(n, n, order="F")
    return 0.5 * (pi + pi.T)


@dataclass
class StationaryKalmanFilter:
    """Constant-gain Kalman filter: one matrix update per sample, no covariance.

    Holds the prediction ``x(k|k-1)``; :meth:`step` corrects it with ``K`` and
    predicts the next one with ``L``, which is
    ``x(k+1|k) = (A - L C) x(k|k-1) + B u(k) + L y(k)``.

    Parameters
    ----------
    a : np.ndarray, shape (n, n)
    b : np.ndarray, shape (n, m)
    c : np.ndarray, shape (p, n)
    k_gain : np.ndarray, shape (n, p)
        Filter gain, from :func:`steady_state_kalman_gain`.
    l_gain : np.ndarray, shape (n, p)
        Predictor gain ``A K``.

    Attributes
    ----------
    x : np.ndarray, shape (n, 1)
        Current prediction ``x(k|k-1)``.
    innovation : np.ndarray, shape (p, 1)
        Last ``y(k) - C x(k|k-1)``.
    """

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    k_gain: np.ndarray
    l_gain: np.ndarray
    x: np.ndarray = field(init=False, repr=False)
    innovation: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.a = np.atleast_2d(np.asarray(self.a, dtype=float))
        self.b = np.atleast_2d(np.asarray(self.b, dtype=float))
        self.c = np.atleast_2d(np.asarray(self.c, dtype=float))
        self.k_gain = np.atleast_2d(np.asarray(self.k_gain, dtype=float))
        self.l_gain = np.atleast_2d(np.asarray(self.l_gain, dtype=float))
        n, p = self.a.shape[0], self.c.shape[0]
        if self.k_gain.shape != (n, p) or self.l_gain.shape != (n, p):
            raise ValueError("k_gain and l_gain must both be (n, p).")
        self.reset(np.zeros((n, 1)))

    @classmethod
    def design(
        cls,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        q: np.ndarray,
        r: np.ndarray,
        method: str = "pencil",
    ) -> StationaryKalmanFilter:
        """Build the filter directly from the model and the noise covariances."""
        _, k_gain, l_gain = steady_state_kalman_gain(a, c, q, r, method=method)
        return cls(a, b, c, k_gain, l_gain)

    @property
    def observer_matrix(self) -> np.ndarray:
        """``A - L C``, whose eigenvalues are the filter poles, shape (n, n)."""
        return self.a - self.l_gain @ self.c

    def reset(self, x0: np.ndarray) -> None:
        """Set the initial prediction ``x(0|-1)``."""
        self.x = _as_matrix(x0, self.a.shape[0])
        self.innovation = np.zeros((self.c.shape[0], 1))

    def step(self, y: np.ndarray | float, u: np.ndarray | float | None = None) -> np.ndarray:
        """One sample with ``y(k)`` and the applied ``u(k)``.

        Returns
        -------
        x_filtered : np.ndarray, shape (n, 1)
            ``x(k|k)``; the object then holds ``x(k+1|k)``.
        """
        y_vec = _as_matrix(y, self.c.shape[0])
        u_vec = np.zeros((self.b.shape[1], 1)) if u is None else _as_matrix(u, self.b.shape[1])
        self.innovation = y_vec - self.c @ self.x
        x_filtered = self.x + self.k_gain @ self.innovation
        self.x = self.observer_matrix @ self.x + self.b @ u_vec + self.l_gain @ y_vec
        return x_filtered


@dataclass
class ExtendedKalmanFilter:
    """Extended Kalman filter for ``x(k+1) = f(x, u) + w``, ``y = h(x) + v``.

    The estimate is propagated through the nonlinear maps; the Jacobians only
    propagate the covariance. ``jac_f`` is evaluated at ``x(k|k), u(k)`` and
    ``jac_h`` at ``x(k|k-1)``. The filter is a first-order approximation: it is
    not optimal and it can diverge from a poor initial estimate. Call
    :meth:`reset` before the first sample.

    Parameters
    ----------
    f : callable ``(x, u) -> x_next``
        Discrete state map; ``x`` and ``x_next`` have shape (n,), ``u`` (m,).
    h : callable ``x -> y``
        Measurement map, returns shape (p,).
    jac_f : callable ``(x, u) -> F``
        Jacobian of ``f`` with respect to ``x``, shape (n, n).
    jac_h : callable ``x -> H``
        Jacobian of ``h``, shape (p, n).
    q : np.ndarray, shape (n, n), or callable ``(x, u) -> Q``
        Process noise covariance, constant or state dependent.
    r : np.ndarray, shape (p, p)
        Sensor noise covariance, positive definite.

    Attributes
    ----------
    x : np.ndarray, shape (n, 1)
        Current estimate: ``x(k|k-1)`` before :meth:`update`, ``x(k|k)`` after.
    p : np.ndarray, shape (n, n)
        Covariance of the current estimate, according to the linearization.
    innovation : np.ndarray, shape (p, 1)
        Last ``y(k) - h(x(k|k-1))``.
    innovation_covariance : np.ndarray, shape (p, p)
        Last ``S(k) = H P(k|k-1) H^T + R``.
    gain : np.ndarray, shape (n, p)
        Last ``K(k)``.
    """

    f: Callable[[np.ndarray, np.ndarray], np.ndarray]
    h: Callable[[np.ndarray], np.ndarray]
    jac_f: Callable[[np.ndarray, np.ndarray], np.ndarray]
    jac_h: Callable[[np.ndarray], np.ndarray]
    q: np.ndarray | Callable[[np.ndarray, np.ndarray], np.ndarray]
    r: np.ndarray
    x: np.ndarray = field(init=False, repr=False)
    p: np.ndarray = field(init=False, repr=False)
    innovation: np.ndarray = field(init=False, repr=False)
    innovation_covariance: np.ndarray = field(init=False, repr=False)
    gain: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.r = np.atleast_2d(np.asarray(self.r, dtype=float))
        if self.r.shape[0] != self.r.shape[1]:
            raise ValueError("r must be square.")
        if not callable(self.q):
            self.q = np.atleast_2d(np.asarray(self.q, dtype=float))

    def reset(self, x0: np.ndarray, p0: np.ndarray) -> None:
        """Set the initial estimate ``x(0|-1)`` and its covariance ``P(0|-1)``."""
        self.x = np.array(x0, dtype=float).reshape(-1, 1)
        n, p = self.x.shape[0], self.r.shape[0]
        self.p = np.atleast_2d(np.asarray(p0, dtype=float)).copy()
        if self.p.shape != (n, n):
            raise ValueError("p0 must be (n, n).")
        self.innovation = np.zeros((p, 1))
        self.innovation_covariance = self.r.copy()
        self.gain = np.zeros((n, p))

    def update(self, y: np.ndarray | float) -> np.ndarray:
        """Measurement update with ``y(k)``; returns ``x(k|k)``, shape (n, 1)."""
        n, p = self.x.shape[0], self.r.shape[0]
        x_pred = self.x.ravel()
        jac = np.atleast_2d(self.jac_h(x_pred))
        if jac.shape != (p, n):
            raise ValueError("jac_h must return a (p, n) matrix.")
        self.innovation = _as_matrix(y, p) - _as_matrix(self.h(x_pred), p)
        self.innovation_covariance = jac @ self.p @ jac.T + self.r
        self.gain = self.p @ jac.T @ np.linalg.inv(self.innovation_covariance)
        self.x = self.x + self.gain @ self.innovation
        i_kh = np.eye(n) - self.gain @ jac
        self.p = i_kh @ self.p @ i_kh.T + self.gain @ self.r @ self.gain.T  # Joseph form
        return self.x

    def predict(self, u: np.ndarray | float | None = None) -> np.ndarray:
        """Time update with ``u(k)`` (``None`` means an empty input); returns ``x(k+1|k)``."""
        x_filtered = self.x.ravel()
        u_vec = np.zeros(0) if u is None else np.atleast_1d(np.asarray(u, dtype=float)).ravel()
        n = x_filtered.size
        jac = np.atleast_2d(self.jac_f(x_filtered, u_vec))
        q = np.atleast_2d(self.q(x_filtered, u_vec) if callable(self.q) else self.q)
        if jac.shape != (n, n) or q.shape != (n, n):      # broadcasting would hide the mistake
            raise ValueError("jac_f and q must be (n, n) matrices.")
        self.x = _as_matrix(self.f(x_filtered, u_vec), x_filtered.size)
        self.p = jac @ self.p @ jac.T + q
        return self.x

    def step(self, y: np.ndarray | float, u: np.ndarray | float | None = None) -> np.ndarray:
        """Measurement update with ``y(k)``, then time update with ``u(k)``; returns ``x(k|k)``."""
        x_filtered = self.update(y).copy()
        self.predict(u)
        return x_filtered

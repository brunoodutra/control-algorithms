"""State-space model predictive control (MPC).

Notebook ``mpc/state_space_mpc.ipynb``: the plant ``x(k+1) = A x(k) + B u(k)``,
``y = C x`` is written in the state ``xi = [x(k) - x(k-1); y(k)]`` and the input
``du(k) = u(k) - u(k-1)``. Over ``n_p`` samples, with ``n_c`` free input moves,

``Y = F xi(k) + Phi dU``                       (:func:`prediction_matrices`)

and the cost ``sum_{i=1}^{n_p} |r(k+i) - y(k+i)|_Q^2 + sum_{i=0}^{n_c-1} |du(k+i)|_R^2``
has an explicit minimum. Only the first move is applied and the problem is
solved again at the next sample, which without constraints is the constant law
``du(k) = K_r R_s - K xi(k)`` run by :class:`StateSpaceMpc`.

Conventions: ``A (n, n)``, ``B (n, m)``, ``C (p, n)``, output weight ``Q (p, p)``,
move weight ``R (m, m)``. Stacked vectors go sample by sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from control_algorithms.lqr import incremental_model

__all__ = ["StateSpaceMpc", "prediction_matrices"]


def _matrix(x: np.ndarray | float, shape: tuple[int, int] | None, name: str) -> np.ndarray:
    out = np.atleast_2d(np.asarray(x, dtype=float))
    if shape is not None and out.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {out.shape}.")
    return out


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
        p, n = self.c.shape
        x, r = np.asarray(x, dtype=float).reshape(n), np.asarray(r, dtype=float)
        if r.ndim <= 1 and r.size == p:
            stacked = np.tile(r.ravel(), self.n_p)
        elif r.shape == (self.n_p, p) or (p == 1 and r.shape == (self.n_p,)):
            stacked = r.ravel()
        else:
            raise ValueError(f"r must have shape ({p},) or ({self.n_p}, {p}), got {r.shape}.")
        xi = np.concatenate([x - self._x_prev, self.c @ x])
        du = self.k_ref @ stacked - self.k_gain @ xi
        self._u_prev = np.clip(self._u_prev + du, self.u_min, self.u_max)
        self._x_prev = x.copy()
        return self._u_prev.copy()

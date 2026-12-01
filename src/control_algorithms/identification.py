"""System identification algorithms graduated from ``notebooks/identification``.

Every function below is the clean, tested extraction of the step-by-step
derivation in the corresponding notebook (Section 4), verified against the
references of its Section 6. Only NumPy and low-level ``scipy.linalg`` are
used. Signals are passed time-major: ``(N,)`` for one channel or
``(N, channels)`` for several; regressors treat samples before ``k = 0`` as
zero (plant at rest) unless stated otherwise.

1. Batch least squares -- ARX, FIR, MISO and MIMO ARX
-----------------------------------------------------
Notebook ``least_squares.ipynb``; sources ``identificação/minimos_quadrados.m``,
``ARX.m``, ``MQ_coelho.m``, ``identi_com_prbs.m``, ``MQ_ident.m``,
``identification_mimo_arx.m`` and ``teste_FIR.m``.

MISO ARX model with ``nu`` inputs::

    y(k) + a_1 y(k-1) + ... + a_na y(k-na)
        = sum_j  b_{j,0} u_j(k-nk_j) + ... + b_{j,nb_j-1} u_j(k-nk_j-nb_j+1) + e(k)

``nb_j`` is the *number* of numerator coefficients of input ``j`` (MATLAB
``arx`` convention) and ``nk_j`` its delay in samples. The parameter vector is
``theta = [a_1..a_na, b_{1,0}..b_{1,nb_1-1}, ..., b_{nu,0}..b_{nu,nb_nu-1}]``.

:func:`arx_regressor`, :func:`arx_least_squares`, :func:`ls_parameter_covariance`,
:func:`arx_split_theta`, :func:`arx_predict`, :func:`fir_least_squares`,
:func:`mimo_arx_least_squares`.

2. Recursive least squares with exponential forgetting
------------------------------------------------------
Notebook ``recursive_least_squares.ipynb``; sources
``identificação/minimos_quadrados_recursivo.m`` and ``MQR_ident.m``.
Regressor (every input delayed by one sample, zeros for negative time)::

    phi(k) = [-y(k-1), ..., -y(k-ny), u_1(k-1), ..., u_1(k-nu_1), ..., u_m(k-nu_m)]

:func:`rls_update`, :func:`rls_forgetting`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "arx_regressor",
    "arx_least_squares",
    "ls_parameter_covariance",
    "arx_split_theta",
    "arx_predict",
    "fir_least_squares",
    "mimo_arx_least_squares",
    "rls_update",
    "rls_forgetting",
]


# ---------------------------------------------------------------------------
# 1. Batch least squares -- ARX, FIR, MISO and MIMO ARX
# ---------------------------------------------------------------------------
def _as_columns(x: np.ndarray) -> np.ndarray:
    """Return ``x`` as an ``(N, channels)`` float array (1-D input becomes one column)."""
    x = np.asarray(x, dtype=float)
    return x.reshape(-1, 1) if x.ndim == 1 else x


def _per_input(value: int | Sequence[int], n_inputs: int, name: str) -> list[int]:
    if np.isscalar(value):
        return [int(value)] * n_inputs  # type: ignore[arg-type]
    out = [int(v) for v in value]  # type: ignore[union-attr]
    if len(out) != n_inputs:
        raise ValueError(f"{name} must have one entry per input column.")
    return out


def _lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """``x(k - lag)`` for ``k = 0..N-1`` with zeros for negative indices."""
    out = np.zeros_like(x)
    if lag == 0:
        out[:] = x
    elif lag < x.size:
        out[lag:] = x[:-lag]
    return out


def arx_regressor(
    y: np.ndarray,
    u: np.ndarray,
    na: int,
    nb: int | Sequence[int],
    nk: int | Sequence[int] = 1,
    zero_initial: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the ARX regression matrix ``Phi`` and target vector ``Y``.

    Row ``k`` is ``phi(k)^T = [-y(k-1) .. -y(k-na), u_1(k-nk_1) .. u_1(k-nk_1-nb_1+1), ...]``.

    Parameters
    ----------
    y : np.ndarray, shape (N,)
        Output sequence.
    u : np.ndarray, shape (N,) or (N, nu)
        Input sequence(s).
    na : int
        Number of autoregressive coefficients (``na >= 0``; ``na = 0`` gives FIR).
    nb : int or sequence of int, length nu
        Number of numerator coefficients per input.
    nk : int or sequence of int, length nu, default 1
        Input delay(s) in samples (``nk >= 0``).
    zero_initial : bool, default True
        If True, every sample ``k = 0..N-1`` is a row and signals are taken as
        zero for negative time (``MQ_coelho.m`` / ``ARX.m`` convention, exact
        when the experiment starts at rest). If False, only rows with all
        regressors inside the record are kept (``k >= n_max``).

    Returns
    -------
    Phi : np.ndarray, shape (M, na + sum(nb))
        Regression matrix (``M = N`` or ``N - n_max``).
    Y : np.ndarray, shape (M,)
        Target vector.
    """
    y = np.asarray(y, dtype=float).ravel()
    u = _as_columns(u)
    n_samples, n_inputs = u.shape
    if y.size != n_samples:
        raise ValueError("y and u must have the same number of samples.")
    nb_l = _per_input(nb, n_inputs, "nb")
    nk_l = _per_input(nk, n_inputs, "nk")
    columns = [-_lagged(y, i) for i in range(1, na + 1)]
    for j in range(n_inputs):
        columns += [_lagged(u[:, j], nk_l[j] + i) for i in range(nb_l[j])]
    Phi = np.column_stack(columns) if columns else np.zeros((n_samples, 0))
    if zero_initial:
        return Phi, y.copy()
    n_max = max([na] + [nk_l[j] + nb_l[j] - 1 for j in range(n_inputs)])
    return Phi[n_max:], y[n_max:].copy()


def arx_least_squares(
    y: np.ndarray,
    u: np.ndarray,
    na: int,
    nb: int | Sequence[int],
    nk: int | Sequence[int] = 1,
    zero_initial: bool = True,
) -> np.ndarray:
    """Batch least-squares ARX estimate ``theta = argmin ||Y - Phi theta||^2``.

    Parameters
    ----------
    y : np.ndarray, shape (N,)
    u : np.ndarray, shape (N,) or (N, nu)
    na, nb, nk, zero_initial
        See :func:`arx_regressor`.

    Returns
    -------
    theta : np.ndarray, shape (na + sum(nb),)
        ``[a_1..a_na, b_{1,0}.., ..., b_{nu,0}..]``.

    Raises
    ------
    np.linalg.LinAlgError
        If ``Phi`` is rank deficient (input not persistently exciting).
    """
    Phi, Y = arx_regressor(y, u, na, nb, nk, zero_initial)
    if np.linalg.matrix_rank(Phi) < Phi.shape[1]:
        raise np.linalg.LinAlgError("Regression matrix is rank deficient (insufficient excitation).")
    theta, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    return theta


def ls_parameter_covariance(
    Phi: np.ndarray, Y: np.ndarray, theta: np.ndarray
) -> tuple[float, np.ndarray]:
    """Unbiased noise variance and parameter covariance ``sigma^2 (Phi^T Phi)^{-1}``.

    Parameters
    ----------
    Phi : np.ndarray, shape (M, p)
    Y : np.ndarray, shape (M,)
    theta : np.ndarray, shape (p,)

    Returns
    -------
    sigma2 : float
        ``||Y - Phi theta||^2 / (M - p)``.
    cov : np.ndarray, shape (p, p)
    """
    m, p = Phi.shape
    residuals = Y - Phi @ theta
    sigma2 = float(residuals @ residuals) / (m - p)
    return sigma2, sigma2 * np.linalg.inv(Phi.T @ Phi)


def arx_split_theta(
    theta: np.ndarray, na: int, nb: int | Sequence[int], n_inputs: int = 1
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Split ``theta`` into the monic ``A`` polynomial and per-input ``B`` polynomials.

    Parameters
    ----------
    theta : np.ndarray, shape (na + sum(nb),)
    na : int
    nb : int or sequence of int
    n_inputs : int, default 1

    Returns
    -------
    a : np.ndarray, shape (na + 1,)
        ``[1, a_1, ..., a_na]``.
    b : list of np.ndarray
        ``b[j]`` has shape ``(nb_j,)``: ``[b_{j,0}, ..., b_{j,nb_j-1}]``.
    """
    theta = np.asarray(theta, dtype=float).ravel()
    nb_l = _per_input(nb, n_inputs, "nb")
    a = np.concatenate([[1.0], theta[:na]])
    b, pos = [], na
    for nbj in nb_l:
        b.append(theta[pos : pos + nbj].copy())
        pos += nbj
    return a, b


def arx_predict(
    theta: np.ndarray,
    y: np.ndarray | None,
    u: np.ndarray,
    na: int,
    nb: int | Sequence[int],
    nk: int | Sequence[int] = 1,
    mode: str = "one_step",
) -> np.ndarray:
    """One-step-ahead or free-run (simulation) output of an ARX model.

    Zero initial conditions (all signals zero for negative time).

    Parameters
    ----------
    theta : np.ndarray, shape (na + sum(nb),)
    y : np.ndarray, shape (N,) or None
        Measured output (required for ``mode="one_step"``, ignored otherwise).
    u : np.ndarray, shape (N,) or (N, nu)
    na, nb, nk
        See :func:`arx_regressor`.
    mode : {"one_step", "free_run"}
        ``one_step``: ``y_hat(k) = phi(k)^T theta`` with *measured* past outputs.
        ``free_run``: past outputs replaced by the model's own outputs
        (MATLAB ``dlsim``).

    Returns
    -------
    y_hat : np.ndarray, shape (N,)
    """
    u = _as_columns(u)
    n_samples, n_inputs = u.shape
    if mode == "one_step":
        if y is None:
            raise ValueError("one-step prediction needs the measured output y.")
        Phi, _ = arx_regressor(y, u, na, nb, nk, zero_initial=True)
        return Phi @ np.asarray(theta, dtype=float)
    if mode != "free_run":
        raise ValueError("mode must be 'one_step' or 'free_run'.")
    a, b = arx_split_theta(theta, na, nb, n_inputs)
    nk_l = _per_input(nk, n_inputs, "nk")
    # Input contribution sum_j B_j(q^-1) u_j(k - nk_j) is known in advance.
    forced = np.zeros(n_samples)
    for j in range(n_inputs):
        for i, bij in enumerate(b[j]):
            forced += bij * _lagged(u[:, j], nk_l[j] + i)
    y_sim = np.zeros(n_samples)
    for k in range(n_samples):
        acc = forced[k]
        for i in range(1, na + 1):
            if k - i >= 0:
                acc -= a[i] * y_sim[k - i]
        y_sim[k] = acc
    return y_sim


def fir_least_squares(
    y: np.ndarray, u: np.ndarray, nb: int, nk: int = 0, zero_initial: bool = True
) -> np.ndarray:
    """Least-squares FIR model ``y(k) = sum_{i=0}^{nb-1} b_i u(k - nk - i) + e(k)``.

    Parameters
    ----------
    y : np.ndarray, shape (N,)
    u : np.ndarray, shape (N,)
    nb : int
        Number of impulse-response coefficients.
    nk : int, default 0
        Delay (``teste_FIR.m`` uses ``nk = 0``).
    zero_initial : bool, default True

    Returns
    -------
    b : np.ndarray, shape (nb,)
    """
    return arx_least_squares(y, u, 0, nb, nk, zero_initial)


def mimo_arx_least_squares(
    y: np.ndarray,
    u: np.ndarray,
    na: int,
    nb: int | Sequence[int],
    nk: int | Sequence[int] = 1,
    zero_initial: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """MIMO ARX as ``ny`` independent MISO least-squares problems.

    Output ``i`` obeys ``A_i(q^-1) y_i(k) = sum_j B_ij(q^-1) u_j(k - nk_j) + e_i(k)``
    (diagonal ``A``), so ``G_ij(q) = q^{-nk_j} B_ij(q^-1) / A_i(q^-1)``.

    Parameters
    ----------
    y : np.ndarray, shape (N, ny)
    u : np.ndarray, shape (N, nu)
    na : int
    nb : int or sequence of int (equal lengths required here)
        Number of numerator coefficients per input.
    nk : int or sequence of int, default 1
    zero_initial : bool, default True

    Returns
    -------
    a : np.ndarray, shape (ny, na + 1)
        Monic denominators, row ``i`` for output ``i``.
    b : np.ndarray, shape (ny, nu, nb_max)
        ``b[i, j]`` = coefficients of ``B_ij`` (zero-padded to ``nb_max``).
    """
    y = np.asarray(y, dtype=float)
    y = y.reshape(-1, 1) if y.ndim == 1 else y
    u = _as_columns(u)
    n_outputs, n_inputs = y.shape[1], u.shape[1]
    nb_l = _per_input(nb, n_inputs, "nb")
    a = np.zeros((n_outputs, na + 1))
    b = np.zeros((n_outputs, n_inputs, max(nb_l)))
    for i in range(n_outputs):
        theta = arx_least_squares(y[:, i], u, na, nb_l, nk, zero_initial)
        a[i], b_i = arx_split_theta(theta, na, nb_l, n_inputs)
        for j in range(n_inputs):
            b[i, j, : nb_l[j]] = b_i[j]
    return a, b


# ---------------------------------------------------------------------------
# 2. Recursive least squares with exponential forgetting
# ---------------------------------------------------------------------------
def rls_update(
    theta: np.ndarray,
    P: np.ndarray,
    phi: np.ndarray,
    y: float,
    lam: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """One recursive-least-squares step with forgetting factor.

    .. math::
        \\varepsilon = y - \\varphi^\\top\\theta,\\quad
        K = \\frac{P\\varphi}{\\lambda + \\varphi^\\top P \\varphi},\\quad
        \\theta^+ = \\theta + K\\varepsilon,\\quad
        P^+ = \\frac{1}{\\lambda}\\big(P - K (P\\varphi)^\\top\\big)

    Parameters
    ----------
    theta : np.ndarray, shape (n,)
        Current estimate :math:`\\hat\\theta(k-1)`.
    P : np.ndarray, shape (n, n)
        Current covariance-like matrix :math:`P(k-1)` (symmetric positive definite).
    phi : np.ndarray, shape (n,)
        Regressor :math:`\\varphi(k)`.
    y : float
        New measurement :math:`y(k)`.
    lam : float, default 1.0
        Forgetting factor, ``0 < lam <= 1``.

    Returns
    -------
    theta_new : np.ndarray, shape (n,)
    P_new : np.ndarray, shape (n, n)
        Symmetrised updated matrix.
    eps : float
        A priori prediction error :math:`y(k) - \\varphi^\\top(k)\\hat\\theta(k-1)`.
    """
    if not 0.0 < lam <= 1.0:
        raise ValueError("lam must satisfy 0 < lam <= 1.")
    theta = np.asarray(theta, dtype=float)
    P = np.asarray(P, dtype=float)
    phi = np.asarray(phi, dtype=float)
    eps = float(y) - float(phi @ theta)
    P_phi = P @ phi
    K = P_phi / (lam + phi @ P_phi)
    theta_new = theta + K * eps
    P_new = (P - np.outer(K, P_phi)) / lam
    return theta_new, 0.5 * (P_new + P_new.T), eps


def _rls_regressor(y: np.ndarray, u: np.ndarray, k: int, ny: int, nu: Sequence[int]) -> np.ndarray:
    phi = np.zeros(ny + sum(nu))
    for i in range(1, ny + 1):
        if k - i >= 0:
            phi[i - 1] = -y[k - i]
    col = ny
    for j, nuj in enumerate(nu):
        for i in range(1, nuj + 1):
            if k - i >= 0:
                phi[col + i - 1] = u[k - i, j]
        col += nuj
    return phi


def rls_forgetting(
    y: np.ndarray,
    u: np.ndarray,
    ny: int,
    nu: int | Sequence[int],
    lam: float = 1.0,
    p0: float | np.ndarray = 1000.0,
    theta0: float | np.ndarray = 0.1,
    k_start: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recursive least-squares identification of a (MISO) ARX model.

    Reproduces ``MQR_ident.m`` (defaults ``P0 = 1000 I``, ``theta0 = 0.1``) and,
    with ``ny=2, nu=2, lam=0.9, theta0=0, k_start=2``, ``minimos_quadrados_recursivo.m``.
    After ``m = t - k_start + 1`` updates the estimate equals the minimiser of
    ``sum lam^(t-k) (y(k) - phi(k)^T theta)^2 + lam^m (theta - theta0)^T P0^-1 (theta - theta0)``.

    Parameters
    ----------
    y : np.ndarray, shape (N,)
        Output record.
    u : np.ndarray, shape (N,) or (N, n_inputs)
        Input record, one column per input.
    ny : int
        Number of output lags (``>= 0``).
    nu : int or sequence of int
        Number of lags of each input (scalar: same for all inputs).
    lam : float, default 1.0
        Forgetting factor, ``0 < lam <= 1`` (``MQR_ident.m`` asks for ``0.9 <= lam <= 1``).
    p0 : float or np.ndarray, shape (n, n), default 1000.0
        Initial covariance; a scalar means ``p0 * I``.
    theta0 : float or np.ndarray, shape (n,), default 0.1
        Initial estimate; a scalar is broadcast.
    k_start : int, default 0
        First sample at which an update is made (earlier rows of the trajectory
        hold ``theta0``).

    Returns
    -------
    theta : np.ndarray, shape (n,)
        Final estimate, ``n = ny + sum(nu)``.
    P : np.ndarray, shape (n, n)
        Final covariance-like matrix.
    theta_traj : np.ndarray, shape (N, n)
        Estimate after each sample.
    """
    y = np.asarray(y, dtype=float).ravel()
    u = np.asarray(u, dtype=float)
    u = u.reshape(-1, 1) if u.ndim == 1 else u
    if u.shape[0] != y.size:
        raise ValueError("u and y must have the same number of samples.")
    nu_list = [int(nu)] * u.shape[1] if np.isscalar(nu) else [int(v) for v in nu]  # type: ignore[union-attr]
    if len(nu_list) != u.shape[1]:
        raise ValueError("nu must have one entry per input column.")
    if ny < 0 or min(nu_list, default=0) < 0:
        raise ValueError("orders must be non-negative.")
    if not 0.0 < lam <= 1.0:
        raise ValueError("lam must satisfy 0 < lam <= 1.")
    n = ny + sum(nu_list)
    if n == 0:
        raise ValueError("model has no parameters.")
    P = p0 * np.eye(n) if np.isscalar(p0) else np.array(p0, dtype=float)
    if P.shape != (n, n):
        raise ValueError(f"p0 must be a scalar or an ({n}, {n}) matrix.")
    theta = np.broadcast_to(np.asarray(theta0, dtype=float), (n,)).copy()
    theta_traj = np.tile(theta, (y.size, 1))
    for k in range(k_start, y.size):
        phi = _rls_regressor(y, u, k, ny, nu_list)
        theta, P, _ = rls_update(theta, P, phi, y[k], lam)
        theta_traj[k] = theta
    return theta, P, theta_traj

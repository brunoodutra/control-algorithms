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

3. Extended recursive least squares for ARMAX models
----------------------------------------------------
Notebook ``extended_rls_armax.ipynb``; sources ``identificação/MQRE.m`` and
``teste_impulso.m``. Pseudo-linear regression with a-posteriori residuals as
noise estimates for ``A(q^-1) y(k) = B(q^-1) u(k-nk) + C(q^-1) e(k)``.

:class:`ExtendedRlsArmaxResult`, :func:`extended_rls_armax`,
:func:`armax_one_step_prediction`.

4. State-space least squares with measured (finite-difference) states
---------------------------------------------------------------------
Notebook ``state_space_least_squares.ipynb``; sources ``SS_mq/mq_nr_ee*.m``,
``MQR_SS/ident_MQR_SS*.m``, ``MQR_SS/MQR_SS_WB*.m``, ``MQR_SS/MQ_SS_drone.m``,
``plantas_processos/ident_MQR_SS_master.m``, ``plantas_processos/AIC_MQR_SS.m``
and ``SS_mq/kalman_stochastic_gain.m``.

:class:`SSLSResult`, :func:`measured_state_matrix`,
:func:`state_space_least_squares`, :func:`stochastic_kalman_gain`,
:func:`kalman_one_step_predictor`, :func:`ss_quality_indices`,
:func:`order_selection_aic`.

5. Ordinary MOESP subspace identification
-----------------------------------------
Notebook ``subspace_moesp.ipynb``; sources ``SS_mq/blkhank.m`` and
``identificação/ident_functions/moesp.m`` (Yi Cao, 2008, after Katayama 2005).
:func:`block_hankel`, :func:`markov_parameters` and :func:`frequency_response`
are shared with the past-output methods below.

:func:`block_hankel`, :class:`MoespResult`, :func:`moesp`,
:func:`moesp_state_space`, :func:`moesp_order_by_gap`,
:func:`moesp_order_by_noise_floor`, :func:`markov_parameters`,
:func:`frequency_response`.

6. Past-output subspace identification (PO-MOESP and N4SID)
-----------------------------------------------------------
Notebook ``subspace_past_output.ipynb``; sources ``SS_mq/estados.m`` /
``estados1.m`` (PO-MOESP with the oblique projection coefficient
``xi = R32 R22^+``) and ``SS_mq/estados4.m`` (N4SID, Van Overschee & De Moor
Algorithm 1 with state sequences). Both use :func:`block_hankel`.

:func:`po_moesp`, :func:`n4sid`.

7. Step-response (characteristic-point) identification -- FOPDT / SOPDT
-----------------------------------------------------------------------
Notebook ``fopdt_step_response.ipynb``; source ``identificação/FOPDT_molekamp.m``.
``stepinfo`` metrics from samples, ``zeta``/``omega_n`` from overshoot and peak
time, Mollenkamp three-point SOPDT fit, Smith two-point FOPDT fit, Pade
approximation of the dead time and fit metrics. When continuous evaluators of
the response are passed (``response``/``impulse``), characteristic times are
refined to machine precision by bisection (``scipy.linalg.expm`` only).

:func:`continuous_step_evaluators`, :func:`bisect_root`, :func:`crossing_time`,
:func:`step_info`, :func:`second_order_from_overshoot`,
:func:`fit_second_order_overshoot`, :func:`fit_sopdt_mollenkamp`,
:func:`fit_fopdt_smith`, :func:`pade_delay`, :func:`step_fit_metrics`.

8. Polynomial NARX with forward orthogonal least squares
--------------------------------------------------------
Notebook ``polynomial_narx.ipynb``; sources ``identificação/narx/narx.m`` and
``MQ_ident.m`` (option 3). A *term* (monomial) is a tuple of ``(signal, lag)``
pairs with ``signal in {"y", "u"}`` and ``lag >= 1``; the constant term is
``()``. For example ``(("y", 1), ("u", 1))`` is ``y(k-1) u(k-1)``.

:data:`NarxTerm`, :func:`narx_terms`, :func:`narx_term_label`,
:func:`narx_regressor`, :func:`narx_least_squares`, :func:`narx_simulate`,
:func:`forward_ols_err`.

9. Discrete Laguerre orthonormal basis
--------------------------------------
Notebook ``laguerre_basis.ipynb``; sources ``identificação/laguerre/lagd.m``
and ``lagdmodel.m`` (Wang, 2009).

:func:`laguerre_network`, :func:`laguerre_functions`,
:func:`laguerre_projection`, :func:`laguerre_regressor`,
:func:`laguerre_least_squares`, :func:`laguerre_model_tf`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import factorial

import numpy as np
from scipy.linalg import expm

from control_algorithms.utils.simulate import tf_to_ss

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
    "ExtendedRlsArmaxResult",
    "extended_rls_armax",
    "armax_one_step_prediction",
    "SSLSResult",
    "measured_state_matrix",
    "state_space_least_squares",
    "stochastic_kalman_gain",
    "kalman_one_step_predictor",
    "ss_quality_indices",
    "order_selection_aic",
    "block_hankel",
    "MoespResult",
    "moesp",
    "moesp_state_space",
    "moesp_order_by_gap",
    "moesp_order_by_noise_floor",
    "markov_parameters",
    "frequency_response",
    "po_moesp",
    "n4sid",
    "continuous_step_evaluators",
    "bisect_root",
    "crossing_time",
    "step_info",
    "second_order_from_overshoot",
    "fit_second_order_overshoot",
    "fit_sopdt_mollenkamp",
    "fit_fopdt_smith",
    "pade_delay",
    "step_fit_metrics",
    "NarxTerm",
    "narx_terms",
    "narx_term_label",
    "narx_regressor",
    "narx_least_squares",
    "narx_simulate",
    "forward_ols_err",
    "laguerre_network",
    "laguerre_functions",
    "laguerre_projection",
    "laguerre_regressor",
    "laguerre_least_squares",
    "laguerre_model_tf",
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


# ---------------------------------------------------------------------------
# 3. Extended recursive least squares for ARMAX models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExtendedRlsArmaxResult:
    """Output of :func:`extended_rls_armax`.

    Attributes
    ----------
    theta : np.ndarray, shape (p,)
        Final estimate ``[a_1..a_na, b_0..b_{nb-1}, c_1..c_nc]``, ``p = na + nb + nc``.
    a : np.ndarray, shape (na + 1,)
        Monic ``[1, a_1, ..., a_na]``.
    b : np.ndarray, shape (nb,)
        ``[b_0, ..., b_{nb-1}]`` applied to ``u(k - nk)``.
    c : np.ndarray, shape (nc + 1,)
        Monic ``[1, c_1, ..., c_nc]``.
    theta_history : np.ndarray, shape (N, p)
        Estimate after the update at each sample (zeros before ``start``).
    prior_error : np.ndarray, shape (N,)
        A-priori prediction error ``eps(k) = y(k) - phi^T(k) theta(k-1)``
        (``e`` in ``MQRE.m``).
    posterior_residual : np.ndarray, shape (N,)
        A-posteriori residual ``w(k) = y(k) - phi^T(k) theta(k)`` used as the
        noise estimate in later regressors (``W`` in ``MQRE.m``).
    y_prior : np.ndarray, shape (N,)
        A-priori prediction ``phi^T(k) theta(k-1)`` (``Yhat`` in ``MQRE.m``).
    trace_p : np.ndarray, shape (N,)
        ``trace(P(k))`` after each update.
    """

    theta: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    theta_history: np.ndarray
    prior_error: np.ndarray
    posterior_residual: np.ndarray
    y_prior: np.ndarray
    trace_p: np.ndarray


def extended_rls_armax(
    y: np.ndarray,
    u: np.ndarray,
    na: int = 2,
    nb: int = 2,
    nc: int = 2,
    nk: int = 1,
    forgetting: float = 1.0,
    p0: float = 1000.0,
    theta0: np.ndarray | None = None,
    start: int | None = None,
) -> ExtendedRlsArmaxResult:
    """Extended recursive least squares (pseudo-linear regression) for ARMAX.

    Model ``A(q^-1) y(k) = B(q^-1) u(k - nk) + C(q^-1) e(k)`` with regressor

    ``phi(k) = [-y(k-1..k-na), u(k-nk..k-nk-nb+1), w(k-1..k-nc)]^T``

    where ``w`` are the a-posteriori residuals, exactly as in ``MQRE.m``::

        eps(k)   = y(k) - phi^T theta(k-1)
        K(k)     = P phi / (lambda + phi^T P phi)
        theta(k) = theta(k-1) + K eps(k)
        w(k)     = y(k) - phi^T theta(k)
        P(k)     = (I - K phi^T) P / lambda

    Parameters
    ----------
    y, u : np.ndarray, shape (N,)
        Output and input sequences.
    na, nb, nc : int
        Number of ``a``, ``b`` and ``c`` coefficients.
    nk : int, default 1
        Input delay (samples), ``nk >= 0``.
    forgetting : float, default 1.0
        Forgetting factor ``lambda`` in ``(0, 1]``.
    p0 : float, default 1000.0
        Initial covariance ``P(0) = p0 * I``.
    theta0 : np.ndarray, shape (p,), optional
        Initial estimate (zeros by default).
    start : int, optional
        First updated sample (0-based). Defaults to ``max(na, nk + nb - 1, nc)``;
        ``MQRE.m`` uses ``t = 5`` (1-based), i.e. ``start = 4``.

    Returns
    -------
    ExtendedRlsArmaxResult
    """
    y = np.asarray(y, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    if y.shape != u.shape:
        raise ValueError("y and u must have the same length.")
    if not 0.0 < forgetting <= 1.0:
        raise ValueError("forgetting must lie in (0, 1].")
    n = y.size
    p = na + nb + nc
    if start is None:
        start = max(na, nk + nb - 1, nc)
    if start < max(na, nk + nb - 1, nc):
        raise ValueError("start is too small for the requested orders.")
    theta = np.zeros(p) if theta0 is None else np.asarray(theta0, dtype=float).copy()
    cov = p0 * np.eye(p)
    eye = np.eye(p)
    w = np.zeros(n)
    eps = np.zeros(n)
    y_prior = np.zeros(n)
    history = np.zeros((n, p))
    trace_p = np.zeros(n)
    for k in range(start, n):
        phi = np.concatenate(
            [
                -y[k - na : k][::-1] if na else np.zeros(0),
                u[k - nk - nb + 1 : k - nk + 1][::-1] if nb else np.zeros(0),
                w[k - nc : k][::-1] if nc else np.zeros(0),
            ]
        )
        y_prior[k] = phi @ theta
        eps[k] = y[k] - y_prior[k]
        p_phi = cov @ phi
        gain = p_phi / (forgetting + phi @ p_phi)
        theta = theta + gain * eps[k]
        w[k] = y[k] - phi @ theta
        cov = (eye - np.outer(gain, phi)) @ cov / forgetting
        history[k] = theta
        trace_p[k] = np.trace(cov)
    return ExtendedRlsArmaxResult(
        theta=theta,
        a=np.concatenate(([1.0], theta[:na])),
        b=theta[na : na + nb].copy(),
        c=np.concatenate(([1.0], theta[na + nb :])),
        theta_history=history,
        prior_error=eps,
        posterior_residual=w,
        y_prior=y_prior,
        trace_p=trace_p,
    )


def armax_one_step_prediction(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    nk: int = 1,
) -> np.ndarray:
    """Optimal one-step-ahead ARMAX predictor ``C yhat = (C - A) y + B u(k - nk)``.

    Zero initial conditions (all signals zero for negative time).

    Parameters
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic ``[1, a_1, ..., a_na]``.
    b : np.ndarray, shape (nb,)
        ``[b_0, ..., b_{nb-1}]`` applied to ``u(k - nk)``.
    c : np.ndarray, shape (nc + 1,)
        Monic ``[1, c_1, ..., c_nc]`` (stable roots required).
    y, u : np.ndarray, shape (N,)

    Returns
    -------
    y_hat : np.ndarray, shape (N,)
        Prediction ``yhat(k | k-1)``; ``y - y_hat`` is the innovation estimate.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    c = np.asarray(c, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    n = y.size
    eps = np.zeros(n)
    for k in range(n):
        acc = 0.0
        for i in range(1, a.size):
            if k - i >= 0:
                acc -= a[i] * y[k - i]
        for j in range(b.size):
            if k - nk - j >= 0:
                acc += b[j] * u[k - nk - j]
        for i in range(1, c.size):
            if k - i >= 0:
                acc += c[i] * eps[k - i]
        eps[k] = y[k] - acc
    return y - eps


# ---------------------------------------------------------------------------
# 4. State-space least squares with measured (finite-difference) states
# ---------------------------------------------------------------------------
def _scaled_lstsq(phi: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least squares with column equilibration (the 1/Ts^j columns are badly scaled)."""
    scale = np.sqrt(np.sum(phi**2, axis=0))
    scale[scale == 0.0] = 1.0
    theta_s, *_ = np.linalg.lstsq(phi / scale, target, rcond=None)
    return theta_s / scale[:, None]


def measured_state_matrix(y: np.ndarray, n: int, ts: float) -> np.ndarray:
    """Measured state built from each output and its successive backward differences.

    For output ``i`` the block is ``[y_i, D y_i, D^2 y_i, ..., D^{n-1} y_i]`` with
    ``D z(k) = (z(k) - z(k-1)) / ts`` and ``D z(0) = 0`` (plant assumed at rest),
    exactly as the loop of ``ident_MQR_SS_master.m``.

    Parameters
    ----------
    y : np.ndarray, shape (N,) or (N, ny)
        Measured outputs.
    n : int
        Number of measured states per output (order per output, ``n >= 1``).
    ts : float
        Sampling period.

    Returns
    -------
    X : np.ndarray, shape (N, n * ny)
        Columns ordered output by output: ``[y_1, Dy_1, ..., y_2, Dy_2, ...]``.
    """
    if n < 1:
        raise ValueError("n must be >= 1.")
    y = _as_columns(y)
    n_samples, ny = y.shape
    X = np.zeros((n_samples, n * ny))
    for i in range(ny):
        col = i * n
        X[:, col] = y[:, i]
        for j in range(1, n):
            X[1:, col + j] = (X[1:, col + j - 1] - X[:-1, col + j - 1]) / ts
    return X


@dataclass(frozen=True)
class SSLSResult:
    """Identified measured-state model ``x(k+1) = A x + B u + Gamma w``, ``y = C x``.

    Attributes
    ----------
    A : np.ndarray, shape (nx, nx)
    B : np.ndarray, shape (nx, nu)
    C : np.ndarray, shape (ny, nx)
    gamma : np.ndarray or None, shape (nx, nw)
        Residual (noise) coefficient matrix of the extended regression
        (``nw = nx`` for ``residual="state"``, ``nw = ny`` for ``"output"``).
    W : np.ndarray, shape (nx,)
        Sample variances of the state-equation residuals ``x(k) - x_hat(k)``.
    V : np.ndarray, shape (ny,)
        Sample variances of the one-step output residuals ``y(k) - C x_hat(k)``.
    X : np.ndarray, shape (N, nx)
        Measured state sequence.
    X_hat : np.ndarray, shape (N, nx)
        One-step predicted states (zeros before ``start``).
    residuals : np.ndarray, shape (N, nx)
        State-equation residuals (zeros before ``start``).
    trace_p : np.ndarray, shape (N,)
        ``trace(P)`` history (recursive method only, zeros otherwise).
    theta : np.ndarray, shape (n_phi, nx)
        Final parameter matrix (``x(k)^T = phi(k)^T theta``).
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    gamma: np.ndarray | None
    W: np.ndarray
    V: np.ndarray
    X: np.ndarray
    X_hat: np.ndarray
    residuals: np.ndarray
    trace_p: np.ndarray
    theta: np.ndarray


def state_space_least_squares(
    y: np.ndarray,
    u: np.ndarray,
    n: int,
    ts: float,
    method: str = "batch",
    residual: str | None = "state",
    p0: float = 1.0,
    theta0: float = 0.1,
    lam: float = 1.0,
    start: int | None = None,
) -> SSLSResult:
    """Least-squares identification of ``(A, B, C)`` from measured states.

    ``method="batch"`` solves the normal equations of ``mq_nr_ee.m`` / ``MQ_SS_drone.m``:
    ``x(k) = A x(k-1) + B u(k-1) + w(k)``. ``method="recursive"`` runs the extended
    RLS of ``ident_MQR_SS_master.m``, whose regressor also contains the previous
    a-posteriori residual, ``x(k) = A x(k-1) + B u(k-1) + Gamma w(k-1) + w(k)``.
    ``C`` is the least-squares map from the measured state to the output.

    Parameters
    ----------
    y : np.ndarray, shape (N,) or (N, ny)
    u : np.ndarray, shape (N,) or (N, nu)
    n : int
        Measured states per output (``nx = n * ny``).
    ts : float
        Sampling period.
    method : {"batch", "recursive"}
    residual : {"state", "output", None}
        Recursive method only: residual fed back in the regressor, the full state
        residual (``ident_MQR_SS_master.m``, ``MQR_SS_WB.m``), its output
        projection ``C w`` (``MQR_SS_WB_2.m``) or none (``plantas_processos/MQR_SS.m``).
    p0 : float
        Initial covariance ``P(0) = p0 I`` (recursive).
    theta0 : float
        Initial value of every parameter (recursive).
    lam : float
        Forgetting factor (recursive).
    start : int, optional
        First sample index ``k`` used as a target; default ``n`` (only differences
        computed from genuine samples enter the regression).

    Returns
    -------
    SSLSResult
    """
    y = _as_columns(y)
    u = _as_columns(u)
    n_samples, ny = y.shape
    nu = u.shape[1]
    X = measured_state_matrix(y, n, ts)
    nx = X.shape[1]
    k0 = n if start is None else int(start)
    C = _scaled_lstsq(X, y).T
    X_hat = np.zeros_like(X)
    resid = np.zeros_like(X)
    trace_p = np.zeros(n_samples)
    gamma = None

    if method == "batch":
        phi = np.hstack([X[k0 - 1 : -1], u[k0 - 1 : -1]])
        theta = _scaled_lstsq(phi, X[k0:])
        X_hat[k0:] = phi @ theta
        resid[k0:] = X[k0:] - X_hat[k0:]
    elif method == "recursive":
        if residual not in ("state", "output", None):
            raise ValueError("residual must be 'state', 'output' or None.")
        nw = {"state": nx, "output": ny, None: 0}[residual]
        n_phi = nx + nu + nw
        theta = theta0 * np.ones((n_phi, nx))
        P = p0 * np.eye(n_phi)
        w_reg = np.zeros((n_samples, nw))
        for k in range(k0, n_samples):
            phi = np.concatenate([X[k - 1], u[k - 1], w_reg[k - 1]])
            x_pred = phi @ theta
            X_hat[k] = x_pred
            err = X[k] - x_pred
            Pphi = P @ phi
            gain = Pphi / (lam + phi @ Pphi)
            theta = theta + np.outer(gain, err)
            w_post = X[k] - phi @ theta
            resid[k] = w_post
            if residual == "state":
                w_reg[k] = w_post
            elif residual == "output":
                w_reg[k] = C @ w_post
            P = (P - np.outer(gain, Pphi)) / lam
            trace_p[k] = np.trace(P)
        if nw:
            gamma = theta[nx + nu :].T
    else:
        raise ValueError("method must be 'batch' or 'recursive'.")

    A = theta[:nx].T
    B = theta[nx : nx + nu].T
    W = np.var(resid[k0:], axis=0, ddof=1)
    V = np.var(y[k0:] - X_hat[k0:] @ C.T, axis=0, ddof=1)
    return SSLSResult(A, B, C, gamma, W, V, X, X_hat, resid, trace_p, theta)


def stochastic_kalman_gain(
    A: np.ndarray,
    C: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    S: np.ndarray | None = None,
    p0: float = 100.0,
    max_iter: int = 4000,
    tol: float = 1e-13,
    script_recursion: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Steady-state one-step predictor gain by iterating the Riccati difference equation.

    ``P <- A P A^T + Q - (A P C^T + S)(C P C^T + R)^{-1}(A P C^T + S)^T`` from
    ``P(0) = p0 I``; ``L = (A P C^T + S)(C P C^T + R)^{-1}``
    (``SS_mq/kalman_stochastic_gain.m`` with ``Q = G R G^T``, ``S = G R``).

    Parameters
    ----------
    A : np.ndarray, shape (nx, nx)
    C : np.ndarray, shape (ny, nx)
    Q : np.ndarray, shape (nx, nx)
        Process-noise covariance.
    R : np.ndarray, shape (ny, ny)
        Measurement-noise covariance.
    S : np.ndarray, shape (nx, ny), optional
        Cross covariance ``E[w v^T]`` (zero by default).
    p0 : float
        ``P(0) = p0 I`` (the script uses 100).
    max_iter : int
        Maximum iterations (the script runs exactly 4000).
    tol : float
        Stop when ``max|P(k) - P(k-1)| <= tol * max(1, max|P(k)|)``.
    script_recursion : bool
        If true, reproduce the script literally: cross term on one side of the
        update only and gain ``A P C^T (C P C^T + R)^{-1}`` (identical to the
        correct form only when ``S = 0``).

    Returns
    -------
    L : np.ndarray, shape (nx, ny)
    P : np.ndarray, shape (nx, nx)
        Steady-state a-priori error covariance.
    n_iter : int
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    C = np.atleast_2d(np.asarray(C, dtype=float))
    nx, ny = A.shape[0], C.shape[0]
    Q = np.asarray(Q, dtype=float).reshape(nx, nx)
    R = np.asarray(R, dtype=float).reshape(ny, ny)
    S = np.zeros((nx, ny)) if S is None else np.asarray(S, dtype=float).reshape(nx, ny)
    P = p0 * np.eye(nx)
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        apc = A @ P @ C.T
        innov = C @ P @ C.T + R
        if script_recursion:
            P_new = A @ P @ A.T + Q - apc @ np.linalg.solve(innov, (apc + S).T)
        else:
            P_new = A @ P @ A.T + Q - (apc + S) @ np.linalg.solve(innov, (apc + S).T)
            P_new = 0.5 * (P_new + P_new.T)
        done = np.max(np.abs(P_new - P)) <= tol * max(1.0, np.max(np.abs(P_new)))
        P = P_new
        if done:
            break
    innov = C @ P @ C.T + R
    cross = A @ P @ C.T if script_recursion else A @ P @ C.T + S
    L = np.linalg.solve(innov.T, cross.T).T
    return L, P, n_iter


def kalman_one_step_predictor(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    L: np.ndarray,
    u: np.ndarray,
    y: np.ndarray,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``x_hat(k+1) = (A - L C) x_hat(k) + B u(k) + L y(k)``, ``y_hat(k) = C x_hat(k)``.

    Parameters
    ----------
    A, B, C, L : np.ndarray, shapes (nx, nx), (nx, nu), (ny, nx), (nx, ny)
    u : np.ndarray, shape (N,) or (N, nu)
    y : np.ndarray, shape (N,) or (N, ny)
    x0 : np.ndarray, shape (nx,), optional

    Returns
    -------
    y_hat : np.ndarray, shape (N, ny)
    x_hat : np.ndarray, shape (N, nx)
    """
    u = _as_columns(u)
    y = _as_columns(y)
    nx = A.shape[0]
    x = np.zeros(nx) if x0 is None else np.asarray(x0, dtype=float).copy()
    x_hat = np.zeros((u.shape[0], nx))
    for k in range(u.shape[0]):
        x_hat[k] = x
        x = A @ x + B @ u[k] + L @ (y[k] - C @ x)
    return x_hat @ C.T, x_hat


def ss_quality_indices(y: np.ndarray, y_hat: np.ndarray, n: int, n_params: int) -> dict[str, np.ndarray | float]:
    """Quality indices of ``ident_MQR_SS_master.m`` / ``AIC_MQR_SS.m`` (corrected).

    Parameters
    ----------
    y, y_hat : np.ndarray, shape (N,) or (N, ny)
        Measured and simulated outputs.
    n : int
        Order per output (penalty of the script's AIC).
    n_params : int
        Number of estimated parameters ``d`` (standard AIC).

    Returns
    -------
    dict
        ``mse`` (ny,), ``mse_total`` (script ``emq_``), ``aic_script = (1 + n/N) mse_total``,
        ``aic = N ln det(E^T E / N) + 2 d``, ``r2`` (ny,) in %, ``fit`` (ny,) NRMSE fit in %.
    """
    y = _as_columns(y)
    e = y - _as_columns(y_hat)
    N = y.shape[0]
    sse = np.sum(e**2, axis=0)
    sst = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    mse_total = float(np.sum(sse) / N)
    _, logdet = np.linalg.slogdet(e.T @ e / N)
    return {
        "mse": sse / N,
        "mse_total": mse_total,
        "aic_script": (1.0 + n / N) * mse_total,
        "aic": N * logdet + 2.0 * n_params,
        "r2": 100.0 * (1.0 - sse / sst),
        "fit": 100.0 * (1.0 - np.sqrt(sse) / np.sqrt(sst)),
    }


def order_selection_aic(
    y_id: np.ndarray,
    u_id: np.ndarray,
    y_val: np.ndarray,
    u_val: np.ndarray,
    ts: float,
    orders: tuple[int, ...] = (1, 2, 3, 4),
    **kwargs: object,
) -> dict[str, np.ndarray]:
    """Order sweep of ``AIC_MQR_SS.m``: identify for each ``n``, free-run on validation data.

    Parameters
    ----------
    y_id, u_id : np.ndarray, shapes (Ni, ny), (Ni, nu)
        Identification data.
    y_val, u_val : np.ndarray, shapes (Nv, ny), (Nv, nu)
        Validation data (contiguous continuation of the identification record).
    ts : float
    orders : tuple of int
        Candidate orders per output.
    **kwargs
        Forwarded to :func:`state_space_least_squares`.

    Returns
    -------
    dict of np.ndarray
        ``orders``, ``aic_script``, ``aic``, ``mse_total`` of shape (n_orders,) and
        ``r2``, ``fit`` of shape (n_orders, ny); ``best_aic`` / ``best_aic_script``
        are the selected orders.
    """
    y_id, u_id, y_val, u_val = map(_as_columns, (y_id, u_id, y_val, u_val))
    y_all = np.vstack([y_id, y_val])
    n_id = y_id.shape[0]
    out: dict[str, list] = {k: [] for k in ("aic_script", "aic", "mse_total", "r2", "fit")}
    for n in orders:
        res = state_space_least_squares(y_id, u_id, n, ts, **kwargs)
        x = measured_state_matrix(y_all, n, ts)[n_id].copy()
        y_sim = np.zeros_like(y_val)
        for k in range(y_val.shape[0]):
            y_sim[k] = res.C @ x
            x = res.A @ x + res.B @ u_val[k]
        nx, nu = res.B.shape
        d = nx * (nx + nu) + (0 if res.gamma is None else res.gamma.size)
        idx = ss_quality_indices(y_val, y_sim, n, d)
        for key in out:
            out[key].append(idx[key])
    result = {k: np.asarray(v) for k, v in out.items()}
    result["orders"] = np.asarray(orders)
    result["best_aic"] = np.asarray(orders[int(np.argmin(result["aic"]))])
    result["best_aic_script"] = np.asarray(orders[int(np.argmin(result["aic_script"]))])
    return result


# ---------------------------------------------------------------------------
# 5. Ordinary MOESP subspace identification
# ---------------------------------------------------------------------------
def block_hankel(y: np.ndarray, i: int, j: int) -> np.ndarray:
    """Block Hankel matrix with ``i`` block rows and ``j`` columns (``blkhank.m``).

    Parameters
    ----------
    y : np.ndarray, shape (l, nd) or (nd, l)
        Signal with ``l`` channels and ``nd`` samples. As in ``blkhank.m``, the
        array is transposed when it has more rows than columns, so both the
        channel-by-time and the time-by-channel layouts are accepted.
    i : int
        Number of block rows (must be non-negative).
    j : int
        Number of columns, ``0 <= j <= nd - i + 1``.

    Returns
    -------
    H : np.ndarray, shape (l * i, j)
        ``H[(k*l):(k+1)*l, c] = y[:, k + c]`` for ``k = 0..i-1``.

    Raises
    ------
    ValueError
        Same three checks as ``blkhank.m``: ``i < 0``, ``j < 0``, ``j > nd - i + 1``.
    """
    y = np.atleast_2d(np.asarray(y, dtype=float))
    l, nd = y.shape
    if nd < l:
        y = y.T
        l, nd = y.shape
    if i < 0:
        raise ValueError("block_hankel: i should be positive")
    if j < 0:
        raise ValueError("block_hankel: j should be positive")
    if j > nd - i + 1:
        raise ValueError("block_hankel: j too big")
    H = np.zeros((l * i, j))
    for k in range(i):
        H[k * l:(k + 1) * l, :] = y[:, k:k + j]
    return H


@dataclass(frozen=True)
class MoespResult:
    """Output of :func:`moesp` (the ``ss`` score vector plus what ``ssmat`` needs).

    Attributes
    ----------
    singular_values : np.ndarray, shape (d * ny,)
        Singular values of ``L22`` (``ss`` in ``moesp.m``).
    U1 : np.ndarray, shape (d * ny, d * ny)
        Left singular vectors of ``L22``.
    L : np.ndarray, shape (d * (nu + ny), d * (nu + ny))
        Lower-triangular LQ factor of ``[U_f; Y_f] / sqrt(N)``.
    d, nu, ny : int
        Block rows, number of inputs, number of outputs.
    """

    singular_values: np.ndarray
    U1: np.ndarray
    L: np.ndarray
    d: int
    nu: int
    ny: int

    def state_space(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``[A, B, C, D] = ssfun(n)`` of ``moesp.m``; see :func:`moesp_state_space`."""
        return moesp_state_space(self, n)


def moesp(y: np.ndarray, u: np.ndarray, d: int) -> MoespResult:
    """Ordinary MOESP: block Hankel data, LQ decomposition and SVD of ``L22``.

    Parameters
    ----------
    y : np.ndarray, shape (N_data, ny) or (N_data,)
        Measured outputs.
    u : np.ndarray, shape (N_data, nu) or (N_data,)
        Measured inputs.
    d : int
        Number of block rows (embedding dimension), larger than the order.

    Returns
    -------
    MoespResult
        Call ``.state_space(n)`` to obtain ``A, B, C, D``.
    """
    y = np.asarray(y, dtype=float)
    u = np.asarray(u, dtype=float)
    y = y.reshape(-1, 1) if y.ndim == 1 else y
    u = u.reshape(-1, 1) if u.ndim == 1 else u
    ndat, ny = y.shape
    mdat, nu = u.shape
    if ndat != mdat:
        raise ValueError("Y and U have different length.")
    n_col = ndat - d + 1
    Yf = block_hankel(y.T, d, n_col) / np.sqrt(n_col)
    Uf = block_hankel(u.T, d, n_col) / np.sqrt(n_col)
    R = np.linalg.qr(np.vstack([Uf, Yf]).T, mode="r")
    L = R.T
    L22 = L[d * nu:, d * nu:]
    U1, s, _ = np.linalg.svd(L22)
    return MoespResult(singular_values=s, U1=U1, L=L, d=d, nu=nu, ny=ny)


def moesp_state_space(res: MoespResult, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``A, B, C, D`` of order ``n`` exactly as ``ssmat`` in ``moesp.m``.

    Parameters
    ----------
    res : MoespResult
    n : int
        Model order, ``1 <= n <= (d - 1) * ny``.

    Returns
    -------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    C : np.ndarray, shape (ny, n)
    D : np.ndarray, shape (ny, nu)
    """
    d, nu, ny = res.d, res.nu, res.ny
    if not 1 <= n <= (d - 1) * ny:
        raise ValueError("n must satisfy 1 <= n <= (d - 1) * ny.")
    s, U1, L = res.singular_values, res.U1, res.L
    Ok = U1[:, :n] * np.sqrt(s[:n])
    C = Ok[:ny, :]
    A = np.linalg.lstsq(Ok[:ny * (d - 1), :], Ok[ny:, :], rcond=None)[0]
    L1 = U1[:, n:].T
    R11 = L[:d * nu, :d * nu]
    R21 = L[d * nu:, :d * nu]
    M1 = np.linalg.solve(R11.T, (L1 @ R21).T).T
    m = ny * d - n
    M = np.zeros((m * d, nu))
    Lm = np.zeros((m * d, ny + n))
    for k in range(1, d + 1):
        M[(k - 1) * m:k * m, :] = M1[:, (k - 1) * nu:k * nu]
        Lm[(k - 1) * m:k * m, :ny] = L1[:, (k - 1) * ny:k * ny]
        Lm[(k - 1) * m:k * m, ny:] = L1[:, k * ny:] @ Ok[:d * ny - k * ny, :]
    DB = np.linalg.lstsq(Lm, M, rcond=None)[0]
    return A, DB[ny:, :], C, DB[:ny, :]


def moesp_order_by_gap(singular_values: np.ndarray, n_max: int) -> int:
    """Order at the largest ratio ``sigma_i / sigma_{i+1}``, ``i = 1..n_max``.

    Parameters
    ----------
    singular_values : np.ndarray, shape (r,), r > n_max
    n_max : int
        Largest admissible order, ``(d - 1) * ny``.
    """
    s = np.maximum(np.asarray(singular_values, dtype=float), np.finfo(float).tiny)
    return int(np.argmax(np.log(s[:n_max] / s[1:n_max + 1]))) + 1


def moesp_order_by_noise_floor(singular_values: np.ndarray, n_max: int, kappa: float = 1.25) -> int:
    """Number of singular values above ``kappa`` times the noise floor.

    The floor is the median of the trailing half of the spectrum; with white
    output noise the ``d*ny - n`` noise singular values all tend to ``sigma_v``.

    Parameters
    ----------
    singular_values : np.ndarray, shape (r,)
    n_max : int
        Largest admissible order, ``(d - 1) * ny``.
    kappa : float, default 1.25
    """
    s = np.asarray(singular_values, dtype=float)
    floor = np.median(s[s.size // 2:])
    return int(np.sum(s[:n_max] > kappa * floor))


def markov_parameters(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, n_terms: int) -> np.ndarray:
    """Impulse-response (Markov) parameters ``h_0 = D``, ``h_k = C A^{k-1} B``.

    Returns
    -------
    h : np.ndarray, shape (n_terms, ny, nu)
    """
    h = np.zeros((n_terms, C.shape[0], B.shape[1]))
    h[0] = D
    Ak_B = B.copy()
    for k in range(1, n_terms):
        h[k] = C @ Ak_B
        Ak_B = A @ Ak_B
    return h


def frequency_response(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``G(e^{jw}) = C (e^{jw} I - A)^{-1} B + D`` on normalized frequencies ``w`` [rad/sample].

    Returns
    -------
    G : np.ndarray, shape (len(w), ny, nu), complex
    """
    n = A.shape[0]
    eye = np.eye(n)
    return np.array([C @ np.linalg.solve(np.exp(1j * wk) * eye - A, B) + D for wk in np.asarray(w)])


# ---------------------------------------------------------------------------
# 6. Past-output subspace identification (PO-MOESP and N4SID)
# ---------------------------------------------------------------------------
def _pinv(M: np.ndarray) -> np.ndarray:
    """Pseudo-inverse with MATLAB's default tolerance ``max(size) * eps * sigma_max``."""
    return np.linalg.pinv(M, rcond=max(M.shape) * np.finfo(float).eps)


def _lq(M: np.ndarray) -> np.ndarray:
    """Lower-triangular factor ``L`` of ``M = L Q`` (MATLAB ``qr(M', 0)'``)."""
    return np.linalg.qr(M.T, mode="r").T


def po_moesp(
    u: np.ndarray,
    y: np.ndarray,
    k: int,
    n: int,
    markov_rows: int = 3,
    markov_cols: int = 2,
    weighting: str = "xi",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PO-MOESP with the oblique-projection coefficient (``estados.m``).

    Builds ``2k`` block rows, takes the LQ factor of ``[Uf; Up; Yp; Yf]``,
    computes ``xi = R32 R22^+`` (the coefficient of the past data in the
    oblique projection ``Yf /_{Uf} Wp``), and obtains ``A, C`` from the
    shift invariance of ``U_1 S_1^{1/2}`` and ``B, D`` from the Markov
    parameters stored in the first block column of the Toeplitz estimate
    ``(R31 - R32 R22^+ R21) R11^{-1}``.

    Parameters
    ----------
    u : np.ndarray, shape (N,) or (N, m)
    y : np.ndarray, shape (N,) or (N, l)
    k : int
        Past = future horizon (block rows of each half).
    n : int
        Model order (``n <= l * markov_rows`` and ``n < l * k``).
    markov_rows, markov_cols : int
        Size of the block-Hankel matrix of Markov parameters used for ``B``
        (``estados.m`` uses 3 x 2, i.e. ``G1..G4``); needs
        ``markov_rows + markov_cols <= k``.
    weighting : {"xi", "r32"}
        Matrix whose SVD gives the extended observability matrix:
        ``"xi"`` = ``R32 R22^+`` (``estados.m``, default) or ``"r32"`` =
        ``R32`` (Verhaegen's PO-MOESP; same column space, lower variance).

    Returns
    -------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, m)
    C : np.ndarray, shape (l, n)
    D : np.ndarray, shape (l, m)
    singular_values : np.ndarray, shape (min(l k, k (m + l)),)
        Singular values of the weighted matrix (``xi`` or ``R32``).
    """
    u2, y2 = _as_columns(u), _as_columns(y)
    m, l = u2.shape[1], y2.shape[1]
    if weighting not in ("xi", "r32"):
        raise ValueError("weighting must be 'xi' or 'r32'.")
    if markov_rows + markov_cols > k:
        raise ValueError("need markov_rows + markov_cols <= k.")
    j = y2.shape[0] - 2 * k + 1
    U = block_hankel(u2.T, 2 * k, j)
    Y = block_hankel(y2.T, 2 * k, j)
    km, kl = k * m, k * l
    Up, Uf = U[:km], U[km:]
    Yp, Yf = Y[:kl], Y[kl:]
    L = _lq(np.vstack([Uf, Up, Yp, Yf]))
    R11 = L[:km, :km]
    R21 = L[km : 2 * km + kl, :km]
    R22 = L[km : 2 * km + kl, km : 2 * km + kl]
    R31 = L[2 * km + kl :, :km]
    R32 = L[2 * km + kl :, km : 2 * km + kl]
    R22_pinv = _pinv(R22)
    xi = R32 @ R22_pinv
    UU, ss, _ = np.linalg.svd(xi if weighting == "xi" else R32)
    Ok = UU[:, :n] * np.sqrt(ss[:n])
    C = Ok[:l, :]
    A = _pinv(Ok[: l * (k - 1)]) @ Ok[l : l * k]
    toep = (R31 - xi @ R21) @ np.linalg.inv(R11)
    G = toep[:, :m]
    if n > l * markov_rows:
        raise ValueError("need n <= l * markov_rows.")
    D = G[:l].copy()
    markov = [G[i * l : (i + 1) * l] for i in range(k)]
    Hk = np.block(
        [[markov[1 + r + c] for c in range(markov_cols)] for r in range(markov_rows)]
    )
    Ck = _pinv(Ok[: markov_rows * l]) @ Hk
    B = Ck[:, :m]
    return A, B, C, D, ss


def n4sid(
    u: np.ndarray, y: np.ndarray, i: int, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """N4SID with state sequences (``estados4.m``; Van Overschee & De Moor Alg. 1).

    The data are scaled by ``1/sqrt(j)`` so that ``R R^T`` is the sample
    covariance. Oblique projections ``O_i = Yf /_{Uf} Wp`` and
    ``O_{i-1} = Yf^- /_{Uf^-} Wp^+`` give the state sequences
    ``X_i = Gamma_i^+ O_i`` and ``X_{i+1} = Gamma_{i-1}^+ O_{i-1}``; then
    ``[X_{i+1}; Y_{i|i}] = [A B; C D] [X_i; U_{i|i}]`` is solved by least
    squares.

    Parameters
    ----------
    u : np.ndarray, shape (N,) or (N, m)
    y : np.ndarray, shape (N,) or (N, l)
    i : int
        Number of past (= future) block rows.
    n : int
        Model order, ``1 <= n <= l i - 1``.

    Returns
    -------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, m)
    C : np.ndarray, shape (l, n)
    D : np.ndarray, shape (l, m)
    singular_values : np.ndarray, shape (l i,)
        Singular values of the oblique projection ``O_i``.
    """
    u2, y2 = _as_columns(u), _as_columns(y)
    m, l = u2.shape[1], y2.shape[1]
    j = u2.shape[0] - 2 * i + 1
    U = block_hankel((u2 / np.sqrt(j)).T, 2 * i, j)
    Y = block_hankel((y2 / np.sqrt(j)).T, 2 * i, j)
    R = _lq(np.vstack([U, Y]))[: 2 * i * (m + l), : 2 * i * (m + l)]
    mi2 = 2 * m * i

    def _oblique(Rf: np.ndarray, Wp: np.ndarray, Ru: np.ndarray) -> np.ndarray:
        Ru_pinv = _pinv(Ru)
        Rfp = np.hstack([Rf[:, :mi2] - (Rf[:, :mi2] @ Ru_pinv) @ Ru, Rf[:, mi2:]])
        Wpp = np.hstack([Wp[:, :mi2] - (Wp[:, :mi2] @ Ru_pinv) @ Ru, Wp[:, mi2:]])
        return (Rfp @ _pinv(Wpp)) @ Wp

    Yf = R[(2 * m + l) * i :, :]
    Wp = np.vstack([R[: m * i], R[2 * m * i : (2 * m + l) * i]])
    Ru = R[m * i : 2 * m * i, :mi2]
    Ob = _oblique(Yf, Wp, Ru)
    UU, ss, _ = np.linalg.svd(Ob)
    gam = UU[:, :n] * np.sqrt(ss[:n])
    gamm = gam[: l * (i - 1)]
    Yf_minus = R[(2 * m + l) * i + l :, :]
    Wp_plus = np.vstack([R[: m * (i + 1)], R[2 * m * i : (2 * m + l) * i + l]])
    Ru_minus = R[m * i + m : 2 * m * i, :mi2]
    Obm = _oblique(Yf_minus, Wp_plus, Ru_minus)
    Xi = _pinv(gam) @ Ob
    Xip = _pinv(gamm) @ Obm
    rhs = np.vstack([Xi, R[m * i : m * (i + 1), :]])
    lhs = np.vstack([Xip, R[(2 * m + l) * i : (2 * m + l) * i + l, :]])
    sol = lhs @ _pinv(rhs)
    A = sol[:n, :n]
    B = sol[:n, n : n + m]
    C = sol[n : n + l, :n]
    D = sol[n : n + l, n : n + m]
    return A, B, C, D, ss


# ---------------------------------------------------------------------------
# 7. Step-response (characteristic-point) identification -- FOPDT / SOPDT
# ---------------------------------------------------------------------------
SMITH_LEVELS: tuple[float, float] = (1.0 - np.exp(-1.0 / 3.0), 1.0 - np.exp(-1.0))
MOLLENKAMP_LEVELS: tuple[float, float, float] = (0.15, 0.45, 0.75)


Scalar = Callable[[float], float]


def continuous_step_evaluators(
    num: np.ndarray, den: np.ndarray, delay: float = 0.0
) -> tuple[Scalar, Scalar]:
    """Exact pointwise step and impulse responses of ``num/den e^{-delay s}``.

    ``y(t) = C (int_0^{t-delay} e^{A s} ds) B + D`` and
    ``h(t) = C e^{A (t-delay)} B`` (``t >= delay``, zero before), evaluated with
    the block exponential ``expm([[A, B], [0, 0]] tau)``.

    Parameters
    ----------
    num : np.ndarray, shape (m + 1,)
        Strictly proper numerator (``m < n``), descending powers of ``s``.
    den : np.ndarray, shape (n + 1,)
    delay : float, default 0

    Returns
    -------
    step, impulse : callable float -> float
    """
    A, B, C, D = tf_to_ss(num, den)
    n = A.shape[0]
    M = np.zeros((n + 1, n + 1))
    M[:n, :n] = A
    M[:n, n:] = B

    def step(t: float) -> float:
        tau = t - delay
        if tau <= 0.0:
            return 0.0
        E = expm(M * tau)
        return float((C @ E[:n, n:])[0, 0] + D[0, 0])

    def impulse(t: float) -> float:
        tau = t - delay
        if tau < 0.0:
            return 0.0
        return float((C @ expm(A * tau) @ B)[0, 0])

    return step, impulse


def bisect_root(fun: Scalar, a: float, b: float, max_iter: int = 200) -> float:
    """Root of ``fun`` in ``[a, b]`` (sign change required) by bisection to machine precision.

    Parameters
    ----------
    fun : callable float -> float
    a, b : float
        Bracket with ``fun(a) * fun(b) <= 0``.
    max_iter : int, default 200

    Returns
    -------
    float
    """
    fa = fun(a)
    if fa == 0.0:
        return float(a)
    if fa * fun(b) > 0:
        raise ValueError("bisect_root needs a sign change on [a, b].")
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        if m <= a or m >= b:
            break
        fm = fun(m)
        if fm == 0.0:
            return float(m)
        if fa * fm < 0:
            b = m
        else:
            a, fa = m, fm
    return float(0.5 * (a + b))


def crossing_time(
    t: np.ndarray,
    y: np.ndarray,
    level: float,
    method: str = "linear",
    response: Scalar | None = None,
) -> float:
    """First time a sampled (rising) response exceeds ``level``.

    Parameters
    ----------
    t : np.ndarray, shape (N,)
        Increasing time grid.
    y : np.ndarray, shape (N,)
        Response samples.
    level : float
        Crossing level (same units as ``y``).
    method : {"linear", "previous_sample"}
        ``"linear"`` interpolates between the bracketing samples.
        ``"previous_sample"`` reproduces ``FOPDT_molekamp.m``:
        ``i = find(y > Y); t(i(1) - 1)`` (or ``t(i(1))`` when ``i(1) = 1``).
    response : callable, optional
        Continuous step response; if given, the crossing is refined by
        bisection between the two bracketing samples (``method`` ignored).

    Returns
    -------
    float
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    above = np.nonzero(y > level)[0]
    if above.size == 0:
        raise ValueError(f"The response never exceeds level {level:.6g}.")
    i = int(above[0])
    if response is not None and i > 0:
        return bisect_root(lambda tt: response(tt) - level, float(t[i - 1]), float(t[i]))
    if method == "previous_sample":
        return float(t[i - 1] if i > 0 else t[i])
    if method != "linear":
        raise ValueError("method must be 'linear' or 'previous_sample'.")
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1]))


def step_info(
    t: np.ndarray,
    y: np.ndarray,
    y_final: float | None = None,
    settling_threshold: float = 0.02,
    rise_limits: tuple[float, float] = (0.1, 0.9),
    response: Scalar | None = None,
    impulse: Scalar | None = None,
) -> dict[str, float]:
    """Step-response characteristics (MATLAB ``stepinfo`` conventions, sample based).

    Parameters
    ----------
    t : np.ndarray, shape (N,)
    y : np.ndarray, shape (N,)
        Step response starting from rest (``y(0) = 0``).
    y_final : float, optional
        Steady-state value; defaults to ``y[-1]``.
    settling_threshold : float, default 0.02
    rise_limits : tuple of float, default (0.1, 0.9)
    response, impulse : callable, optional
        Continuous step/impulse responses. If both are given and the response
        overshoots, the peak time is refined by bisection on ``h(t) = 0``
        between the samples around the discrete maximum and the peak value is
        evaluated there (rise/settling times stay sample based, as in MATLAB).

    Returns
    -------
    dict
        ``rise_time``, ``settling_time``, ``peak``, ``peak_time``,
        ``overshoot`` [%], ``steady_state``.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    yf = float(y[-1] if y_final is None else y_final)
    sgn = np.sign(yf)
    i_lo = int(np.nonzero(sgn * (y - rise_limits[0] * yf) >= 0)[0][0])
    i_hi = int(np.nonzero(sgn * (y - rise_limits[1] * yf) >= 0)[0][0])
    outside = np.nonzero(np.abs(y / yf - 1.0) >= settling_threshold)[0]
    settled = 0 if outside.size == 0 else int(outside[-1]) + 1
    settling_time = float(t[settled]) if settled < t.size else float("nan")
    k_peak = int(np.argmax(np.abs(y)))
    peak, peak_time = float(abs(y[k_peak])), float(t[k_peak])
    if response is not None and impulse is not None and 0 < k_peak < t.size - 1:
        a, b = float(t[k_peak - 1]), float(t[k_peak + 1])
        if impulse(a) * impulse(b) <= 0:  # interior peak (monotone responses are left as sampled)
            peak_time = bisect_root(impulse, a, b)
            peak = abs(response(peak_time))
    excess = peak - abs(yf)
    overshoot = float(100.0 * excess / abs(yf)) if excess > 0 else 0.0
    return {
        "rise_time": float(t[i_hi] - t[i_lo]),
        "settling_time": settling_time,
        "peak": peak,
        "peak_time": peak_time,
        "overshoot": overshoot,
        "steady_state": yf,
    }


def second_order_from_overshoot(overshoot: float, peak_time: float) -> tuple[float, float]:
    """Damping ratio and natural frequency from percent overshoot and peak time.

    ``zeta = |ln M_p| / sqrt(pi^2 + ln^2 M_p)``, ``omega_n = pi / (t_p sqrt(1 - zeta^2))``
    with ``M_p = overshoot / 100``. Valid only for underdamped responses
    (``overshoot > 0``).

    Parameters
    ----------
    overshoot : float
        Percent overshoot (> 0).
    peak_time : float
        Time of the first peak [s].

    Returns
    -------
    zeta, omega_n : float
    """
    if overshoot <= 0:
        raise ValueError("Overshoot must be positive (underdamped response).")
    log_mp = np.log(overshoot / 100.0)
    zeta = float(abs(log_mp) / np.sqrt(np.pi**2 + log_mp**2))
    omega_n = float(np.pi / (peak_time * np.sqrt(1.0 - zeta**2)))
    return zeta, omega_n


def fit_second_order_overshoot(
    t: np.ndarray,
    y: np.ndarray,
    u_final: float = 1.0,
    y_final: float | None = None,
    response: Scalar | None = None,
    impulse: Scalar | None = None,
) -> dict[str, object]:
    """Second-order model ``K wn^2 / (s^2 + 2 zeta wn s + wn^2)`` from ``stepinfo`` (``G_est1``).

    Parameters
    ----------
    t, y : np.ndarray, shape (N,)
        Step response.
    u_final : float, default 1
        Step amplitude.
    y_final : float, optional
        Steady state (default ``y[-1]``).
    response, impulse : callable, optional
        Passed to :func:`step_info` for an exact peak.

    Returns
    -------
    dict
        ``gain``, ``zeta``, ``omega_n``, ``num`` (1,), ``den`` (3,), ``delay`` (0).
    """
    info = step_info(t, y, y_final=y_final, response=response, impulse=impulse)
    zeta, wn = second_order_from_overshoot(info["overshoot"], info["peak_time"])
    gain = info["steady_state"] / u_final
    return {
        "gain": gain,
        "zeta": zeta,
        "omega_n": wn,
        "num": np.array([gain * wn**2]),
        "den": np.array([1.0, 2.0 * zeta * wn, wn**2]),
        "delay": 0.0,
    }


def fit_sopdt_mollenkamp(
    t: np.ndarray,
    y: np.ndarray,
    u_final: float = 1.0,
    crossing: str = "previous_sample",
    zeta_constant: float = 0.085,
    overshoot_tol: float = 1e-9,
    y_final: float | None = None,
    response: Scalar | None = None,
    impulse: Scalar | None = None,
) -> dict[str, object]:
    """Mollenkamp three-point SOPDT fit, exactly as in ``FOPDT_molekamp.m``.

    ``x = (t2 - t1)/(t3 - t1)`` with ``t1, t2, t3`` the 15/45/75 % times,
    ``zeta = (c0 - 5.547 (0.475 - x)^2) / (x - 0.356)`` (script: ``c0 = 0.085``;
    Smith & Corripio print ``0.0805``). If ``zeta < 1`` the script replaces it by
    the overshoot formula; ``f2 = 0.708 * 2.811^zeta`` (``zeta < 1``) or
    ``2.6 zeta - 0.6``; ``wn = f2/(t3 - t1)``; ``f3 = 0.922 * 1.66^zeta``;
    ``theta = t2 - f3/wn``; model ``K/((tau1 s+1)(tau2 s+1)) e^{-|theta| s}``
    (``zeta >= 1``) or ``K wn^2/(s^2 + 2 zeta wn s + wn^2) e^{-|theta| s}``.

    Parameters
    ----------
    t, y : np.ndarray, shape (N,)
        Step response from rest; ``y[-1]`` must be the steady state.
    u_final : float, default 1
    crossing : {"previous_sample", "linear"}
        Crossing-time rule (see :func:`crossing_time`).
    zeta_constant : float, default 0.085
    overshoot_tol : float, default 1e-9
        Relative overshoot below which the response is treated as monotone;
        the overshoot replacement is then skipped (the script would produce
        ``log(0)`` = NaN).
    y_final : float, optional
        Steady state (default ``y[-1]``, i.e. MATLAB ``y(end)``).
    response, impulse : callable, optional
        Continuous responses: crossing times and the peak are refined by bisection.

    Returns
    -------
    dict
        ``t1, t2, t3, x, zeta_correlation, zeta, f2, f3, omega_n, theta,
        gain, tau1, tau2`` (``nan`` if underdamped), ``num``, ``den``, ``delay``.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    yf = float(y[-1] if y_final is None else y_final)
    peak = step_info(t, y, y_final=yf, response=response, impulse=impulse)["peak"]
    mp = (peak - yf) / yf
    t1, t2, t3 = (crossing_time(t, y, p * yf, crossing, response) for p in MOLLENKAMP_LEVELS)
    x = (t2 - t1) / (t3 - t1)
    zeta_corr = (zeta_constant - 5.547 * (0.475 - x) ** 2) / (x - 0.356)
    zeta = zeta_corr
    if zeta < 1.0:
        if mp > overshoot_tol:
            zeta = abs(np.log(mp)) / np.sqrt(np.pi**2 + np.log(mp) ** 2)
        f2 = 0.708 * 2.811**zeta
    else:
        f2 = 2.6 * zeta - 0.6
    wn = f2 / (t3 - t1)
    f3 = 0.922 * 1.66**zeta
    theta = t2 - f3 / wn
    gain = yf / u_final
    if zeta >= 1.0:
        root = np.sqrt(zeta**2 - 1.0)
        tau1, tau2 = (zeta + root) / wn, (zeta - root) / wn
        num = np.array([gain])
        den = np.array([tau1 * tau2, tau1 + tau2, 1.0])
    else:
        tau1 = tau2 = float("nan")
        num = np.array([gain * wn**2])
        den = np.array([1.0, 2.0 * zeta * wn, wn**2])
    return {
        "t1": t1, "t2": t2, "t3": t3, "x": x,
        "zeta_correlation": float(zeta_corr), "zeta": float(zeta),
        "f2": float(f2), "f3": float(f3), "omega_n": float(wn), "theta": float(theta),
        "gain": gain, "tau1": float(tau1), "tau2": float(tau2),
        "num": num, "den": den, "delay": float(abs(theta)),
    }


def fit_fopdt_smith(
    t: np.ndarray,
    y: np.ndarray,
    u_final: float = 1.0,
    crossing: str = "linear",
    levels: tuple[float, float] = SMITH_LEVELS,
    y_final: float | None = None,
    response: Scalar | None = None,
) -> dict[str, object]:
    """Two-point FOPDT fit ``K e^{-theta s}/(tau s + 1)`` (Smith by default).

    ``t_a`` and ``t_b`` are the times at which the response reaches the
    fractions ``p_a``, ``p_b`` of its final value. Inverting
    ``t_p = theta - tau ln(1 - p)`` at both points gives
    ``tau = (t_b - t_a) / (ln(1 - p_a) - ln(1 - p_b))`` and
    ``theta = t_b + tau ln(1 - p_b)``, exact for an FOPDT response at any pair
    of levels. Smith's levels ``1 - e^{-1/3}`` (28.3 %) and ``1 - e^{-1}``
    (63.2 %) reduce this to ``tau = 1.5 (t_b - t_a)``, ``theta = t_b - tau``;
    ``levels=(0.353, 0.853)`` gives Sundaresan & Krishnaswamy's method.

    Parameters
    ----------
    t, y : np.ndarray, shape (N,)
    u_final : float, default 1
    crossing : {"linear", "previous_sample"}
    levels : tuple of float
        Fractions of the final value (defaults: exact ``1 - e^{-1/3}``, ``1 - e^{-1}``).
    y_final : float, optional
        Steady state (default ``y[-1]``).
    response : callable, optional
        Continuous step response for bisection-refined crossing times.

    Returns
    -------
    dict
        ``t_a, t_b, gain, tau, theta, num, den, delay``.
    """
    yf = float(np.asarray(y, dtype=float)[-1] if y_final is None else y_final)
    t_a = crossing_time(t, y, levels[0] * yf, crossing, response)
    t_b = crossing_time(t, y, levels[1] * yf, crossing, response)
    log_a, log_b = np.log1p(-levels[0]), np.log1p(-levels[1])
    tau = float((t_b - t_a) / (log_a - log_b))
    theta = float(t_b + tau * log_b)
    gain = yf / u_final
    return {
        "t_a": t_a, "t_b": t_b, "gain": gain, "tau": tau, "theta": theta,
        "num": np.array([gain]), "den": np.array([tau, 1.0]), "delay": float(max(theta, 0.0)),
    }


def pade_delay(theta: float, order: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Diagonal ``(n, n)`` Padé approximation of ``exp(-theta s)``.

    ``exp(-theta s) ~ sum_k (-1)^k c_k (theta s)^k / sum_k c_k (theta s)^k``,
    ``c_k = (2n - k)! n! / ((2n)! k! (n - k)!)``.

    Parameters
    ----------
    theta : float
        Dead time [s] (>= 0).
    order : int, default 1

    Returns
    -------
    num, den : np.ndarray, shape (order + 1,)
        Descending powers of ``s``, ``den`` monic.
    """
    n = order
    c = np.array([factorial(2 * n - k) * factorial(n) / (factorial(2 * n) * factorial(k) * factorial(n - k))
                  for k in range(n + 1)])
    powers = theta ** np.arange(n + 1)
    den_asc = c * powers
    num_asc = c * powers * (-1.0) ** np.arange(n + 1)
    num, den = num_asc[::-1], den_asc[::-1]
    return num / den[0], den / den[0]


def step_fit_metrics(y: np.ndarray, y_hat: np.ndarray, dt: float) -> dict[str, float]:
    """IAE, ISE, RMSE and normalized FIT % between two sampled responses.

    Parameters
    ----------
    y, y_hat : np.ndarray, shape (N,)
    dt : float
        Uniform sampling step (rectangle rule).

    Returns
    -------
    dict
        ``iae``, ``ise``, ``rmse``, ``fit`` (``100 (1 - ||y - y_hat|| / ||y - mean(y)||)``).
    """
    e = np.asarray(y, dtype=float) - np.asarray(y_hat, dtype=float)
    y = np.asarray(y, dtype=float)
    return {
        "iae": float(np.sum(np.abs(e)) * dt),
        "ise": float(np.sum(e**2) * dt),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "fit": float(100.0 * (1.0 - np.linalg.norm(e) / np.linalg.norm(y - y.mean()))),
    }


# ---------------------------------------------------------------------------
# 8. Polynomial NARX with forward orthogonal least squares
# ---------------------------------------------------------------------------
NarxTerm = tuple[tuple[str, int], ...]


def narx_terms(ny: int, nu: int, degree: int, include_constant: bool = True) -> list[NarxTerm]:
    """Full polynomial dictionary of a NARX model.

    Parameters
    ----------
    ny : int
        Output lags ``y(k-1), ..., y(k-ny)``.
    nu : int
        Input lags ``u(k-1), ..., u(k-nu)``.
    degree : int
        Nonlinearity degree ``l`` (maximum total monomial degree).
    include_constant : bool
        Prepend the constant term ``()``.

    Returns
    -------
    terms : list of NarxTerm, length ``M = (n + l)! / (n! l!)`` (``n = ny + nu``),
        minus one if ``include_constant`` is False.
    """
    base = [("y", i) for i in range(1, ny + 1)] + [("u", j) for j in range(1, nu + 1)]
    terms: list[NarxTerm] = [()] if include_constant else []
    for d in range(1, degree + 1):
        terms.extend(tuple(c) for c in combinations_with_replacement(base, d))
    return terms


def narx_term_label(term: NarxTerm) -> str:
    """Readable label such as ``y(k-1)^2 u(k-1)`` (``"1"`` for the constant)."""
    if not term:
        return "1"
    parts: list[str] = []
    for factor in dict.fromkeys(term):
        power = term.count(factor)
        name = f"{factor[0]}(k-{factor[1]})"
        parts.append(name if power == 1 else f"{name}^{power}")
    return " ".join(parts)


def _max_lag(terms: list[NarxTerm]) -> int:
    return max((lag for term in terms for _, lag in term), default=0)


def narx_regressor(
    y: np.ndarray,
    u: np.ndarray,
    ny: int = 2,
    nu: int = 2,
    degree: int = 2,
    terms: list[NarxTerm] | None = None,
    include_constant: bool = True,
) -> tuple[np.ndarray, list[NarxTerm]]:
    """Polynomial NARX regressor matrix (monomial dictionary evaluated on data).

    Past samples before ``k = 0`` are taken as zero, exactly like the
    zero-padded first rows of ``PHI_n`` in ``narx.m``; drop the first
    ``max_lag`` rows if that transient is unwanted.

    Parameters
    ----------
    y, u : np.ndarray, shape (N,)
        Output and input sequences.
    ny, nu, degree : int
        Dictionary size, used only when ``terms`` is None.
    terms : list of NarxTerm, optional
        Explicit term list (e.g. the 8 fixed terms of ``narx.m``).
    include_constant : bool
        Used only when ``terms`` is None.

    Returns
    -------
    Phi : np.ndarray, shape (N, M)
        ``Phi[k, m] = prod_{(s, l) in terms[m]} s(k - l)``.
    terms : list of NarxTerm, length M
    """
    y = np.asarray(y, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    if terms is None:
        terms = narx_terms(ny, nu, degree, include_constant)
    n = y.size
    lag_max = _max_lag(terms)
    pad = {"y": np.concatenate([np.zeros(lag_max), y]), "u": np.concatenate([np.zeros(lag_max), u])}
    Phi = np.ones((n, len(terms)))
    for m, term in enumerate(terms):
        for sig, lag in term:
            Phi[:, m] *= pad[sig][lag_max - lag : lag_max - lag + n]
    return Phi, list(terms)


def narx_least_squares(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares NARX parameters ``theta = argmin ||y - Phi theta||_2``.

    Parameters
    ----------
    Phi : np.ndarray, shape (N, M)
    y : np.ndarray, shape (N,)

    Returns
    -------
    theta : np.ndarray, shape (M,)
        Minimum-norm solution if ``Phi`` is rank deficient.
    """
    theta, *_ = np.linalg.lstsq(np.asarray(Phi, float), np.asarray(y, float).ravel(), rcond=None)
    return theta


def narx_simulate(
    theta: np.ndarray,
    terms: list[NarxTerm],
    u: np.ndarray,
    y_init: np.ndarray | None = None,
    n_init: int | None = None,
    bound: float = 1e6,
) -> np.ndarray:
    """Free-run (simulation) output of a polynomial NARX model.

    Parameters
    ----------
    theta : np.ndarray, shape (M,)
    terms : list of NarxTerm, length M
    u : np.ndarray, shape (N,)
    y_init : np.ndarray, shape (n_init,), optional
        Initial outputs ``y(0..n_init-1)`` (zeros by default, as in ``narx.m``).
    n_init : int, optional
        Number of initial samples held at ``y_init`` (default: maximum lag).
    bound : float
        Once ``|y_hat| > bound`` the remaining samples are set to NaN
        (free-run divergence of an unstable model).

    Returns
    -------
    y_hat : np.ndarray, shape (N,)
    """
    theta = np.asarray(theta, dtype=float).ravel()
    u = np.asarray(u, dtype=float).ravel()
    n = u.size
    if n_init is None:
        n_init = _max_lag(terms)
    y_hat = np.zeros(n)
    if y_init is not None:
        y_hat[:n_init] = np.asarray(y_init, dtype=float).ravel()[:n_init]
    sig = {"y": y_hat, "u": u}
    for k in range(n_init, n):
        acc = 0.0
        for th, term in zip(theta, terms):
            val = th
            for s, lag in term:
                val *= sig[s][k - lag] if k - lag >= 0 else 0.0
            acc += val
        if not np.isfinite(acc) or abs(acc) > bound:
            y_hat[k:] = np.nan
            break
        y_hat[k] = acc
    return y_hat


def forward_ols_err(
    Phi: np.ndarray,
    y: np.ndarray,
    n_terms: int | None = None,
    rho: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-regression orthogonal least squares with the error reduction ratio.

    Greedy FROLS (Billings, Chen & Korenberg 1989): at each step every
    remaining candidate is orthogonalised (modified Gram-Schmidt) against the
    selected ones and the candidate with the largest
    ``ERR = (w^T y)^2 / ((w^T w)(y^T y))`` is added.

    Parameters
    ----------
    Phi : np.ndarray, shape (N, M)
        Candidate regressor matrix.
    y : np.ndarray, shape (N,)
    n_terms : int, optional
        Number of terms to select (default: until ``1 - sum(ERR) <= rho`` or
        all ``M`` candidates).
    rho : float
        Stopping tolerance on the unexplained output energy ``1 - sum(ERR)``.

    Returns
    -------
    selected : np.ndarray of int, shape (s,)
        Column indices of ``Phi`` in selection order.
    err : np.ndarray, shape (s,)
        Error reduction ratio of each selected term.
    theta : np.ndarray, shape (s,)
        Parameters of the selected terms (back-substitution of ``A theta = g``).
    """
    P = np.asarray(Phi, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, m = P.shape
    max_terms = m if n_terms is None else min(n_terms, m)
    yy = float(y @ y)
    W = np.zeros((n, max_terms))
    A = np.eye(max_terms)
    g = np.zeros(max_terms)
    selected: list[int] = []
    err: list[float] = []
    Q = P.copy()  # candidates orthogonalised against the selected terms so far
    for s in range(max_terms):
        qq = np.einsum("ij,ij->j", Q, Q)
        num = (Q.T @ y) ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            errs = np.where(qq > 1e-12 * max(qq.max(), 1.0), num / (qq * yy), -1.0)
        errs[selected] = -1.0
        j = int(np.argmax(errs))
        if errs[j] < 0:
            break
        w = Q[:, j].copy()
        for r in range(s):
            A[r, s] = (W[:, r] @ P[:, j]) / (W[:, r] @ W[:, r])
        W[:, s] = w
        g[s] = (w @ y) / (w @ w)
        selected.append(j)
        err.append(float(errs[j]))
        # Modified Gram-Schmidt: remove the new direction from all candidates.
        Q = Q - np.outer(w, (w @ Q) / (w @ w))
        if n_terms is None and 1.0 - sum(err) <= rho:
            break
    s = len(selected)
    theta = np.linalg.solve(np.triu(A[:s, :s]), g[:s]) if s else np.zeros(0)
    return np.array(selected, dtype=int), np.array(err), theta


# ---------------------------------------------------------------------------
# 9. Discrete Laguerre orthonormal basis
# ---------------------------------------------------------------------------
def laguerre_network(a: float, n_terms: int) -> tuple[np.ndarray, np.ndarray]:
    """Discrete Laguerre network matrices of ``lagd.m``.

    The Laguerre functions satisfy ``L(k + 1) = A_l L(k)`` with
    ``L(k) = [l_1(k), ..., l_N(k)]^T``.

    Parameters
    ----------
    a : float
        Laguerre pole (time scale), ``|a| < 1``.
    n_terms : int
        Number of Laguerre functions ``N >= 1``.

    Returns
    -------
    A_l : np.ndarray, shape (N, N)
        Lower-triangular Toeplitz matrix with first column
        ``[a, beta, -a beta, ..., (-a)^(N-2) beta]``, ``beta = 1 - a^2``.
    L0 : np.ndarray, shape (N,)
        Initial vector ``sqrt(beta) [1, -a, a^2, ..., (-a)^(N-1)]``.
    """
    if not -1.0 < a < 1.0:
        raise ValueError("The Laguerre pole must satisfy |a| < 1.")
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1.")
    beta = 1.0 - a * a
    idx = np.arange(n_terms)
    v = np.empty(n_terms)
    v[0] = a
    v[1:] = (-a) ** (idx[1:] - 1) * beta
    L0 = np.sqrt(beta) * (-a) ** idx
    A_l = np.zeros((n_terms, n_terms))
    for i in range(n_terms):
        A_l[i:, i] = v[: n_terms - i]
    return A_l, L0


def laguerre_functions(a: float, n_terms: int, n_samples: int) -> np.ndarray:
    """Discrete Laguerre functions by the network recursion.

    Parameters
    ----------
    a : float
        Laguerre pole, ``|a| < 1``.
    n_terms : int
        Number of functions ``N``.
    n_samples : int
        Horizon ``K``.

    Returns
    -------
    L : np.ndarray, shape (N, K)
        Column ``k`` is ``L(k) = A_l^k L(0)``; row ``i`` is ``l_{i+1}(k)``.
    """
    A_l, L0 = laguerre_network(a, n_terms)
    L = np.zeros((n_terms, n_samples))
    if n_samples == 0:
        return L
    L[:, 0] = L0
    for k in range(1, n_samples):
        L[:, k] = A_l @ L[:, k - 1]
    return L


def laguerre_projection(h: np.ndarray, a: float, n_terms: int, exact: bool = True) -> np.ndarray:
    """Laguerre coefficients of an impulse response, ``h(k) ~ c^T L(k)``.

    Parameters
    ----------
    h : np.ndarray, shape (K,)
        Impulse response samples ``h(0), ..., h(K-1)``.
    a : float
        Laguerre pole, ``|a| < 1``.
    n_terms : int
        Number of functions ``N``.
    exact : bool, default True
        ``True`` solves the finite-horizon normal equations
        ``(sum_k L L^T) c = sum_k L h``; ``False`` uses the plain projection
        ``c_i = sum_k l_i(k) h(k)`` of ``lagdmodel.m``.

    Returns
    -------
    c : np.ndarray, shape (N,)
    """
    h = np.asarray(h, dtype=float).ravel()
    L = laguerre_functions(a, n_terms, h.size)
    rhs = L @ h
    if not exact:
        return rhs
    return np.linalg.solve(L @ L.T, rhs)


def laguerre_regressor(u: np.ndarray, a: float, n_terms: int) -> np.ndarray:
    """Laguerre-filtered input regressor matrix.

    Parameters
    ----------
    u : np.ndarray, shape (M,)
        Input sequence (plant at rest before ``k = 0``).
    a : float
        Laguerre pole, ``|a| < 1``.
    n_terms : int
        Number of functions ``N``.

    Returns
    -------
    Phi : np.ndarray, shape (M, N)
        Row ``k`` is ``x(k)^T`` with ``x(k+1) = A_l x(k) + L(0) u(k)``, ``x(0) = 0``.
    """
    u = np.asarray(u, dtype=float).ravel()
    A_l, L0 = laguerre_network(a, n_terms)
    Phi = np.zeros((u.size, n_terms))
    x = np.zeros(n_terms)
    for k in range(u.size):
        Phi[k] = x
        x = A_l @ x + L0 * u[k]
    return Phi


def laguerre_least_squares(
    u: np.ndarray, y: np.ndarray, a: float, n_terms: int
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares Laguerre model ``y(k) ~ c^T x(k)``, i.e. ``G(z) ~ z^-1 sum_i c_i Gamma_i(z)``.

    Parameters
    ----------
    u : np.ndarray, shape (M,)
        Input sequence.
    y : np.ndarray, shape (M,)
        Output sequence.
    a : float
        Laguerre pole, ``|a| < 1``.
    n_terms : int
        Number of functions ``N``.

    Returns
    -------
    c : np.ndarray, shape (N,)
        Laguerre coefficients.
    y_hat : np.ndarray, shape (M,)
        Model output (simultaneously one-step prediction and free-run simulation).
    """
    Phi = laguerre_regressor(u, a, n_terms)
    Y = np.asarray(y, dtype=float).ravel()
    if Y.size != Phi.shape[0]:
        raise ValueError("u and y must have the same length.")
    c, *_ = np.linalg.lstsq(Phi, Y, rcond=None)
    return c, Phi @ c


def laguerre_model_tf(c: np.ndarray, a: float) -> tuple[np.ndarray, np.ndarray]:
    """Rational form of the Laguerre model, ``A_L(q^-1) y(k) = B_L(q^-1) u(k-1)``.

    Parameters
    ----------
    c : np.ndarray, shape (N,)
        Laguerre coefficients.
    a : float
        Laguerre pole, ``|a| < 1``.

    Returns
    -------
    a_poly : np.ndarray, shape (N + 1,)
        ``(1 - a q^-1)^N`` in ascending powers of ``q^-1``.
    b_poly : np.ndarray, shape (N,)
        ``sqrt(1-a^2) sum_i c_i (q^-1 - a)^(i-1) (1 - a q^-1)^(N-i)`` (ascending).
    """
    c = np.asarray(c, dtype=float).ravel()
    n_terms = c.size

    def power(p: np.ndarray, n: int) -> np.ndarray:
        out = np.array([1.0])
        for _ in range(n):
            out = np.convolve(out, p)
        return out

    a_poly = power(np.array([1.0, -a]), n_terms)
    b_poly = np.zeros(n_terms)
    for i in range(1, n_terms + 1):
        term = np.convolve(power(np.array([-a, 1.0]), i - 1), power(np.array([1.0, -a]), n_terms - i))
        b_poly += np.sqrt(1.0 - a * a) * c[i - 1] * term
    return a_poly, b_poly

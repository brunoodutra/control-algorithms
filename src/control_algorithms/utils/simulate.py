"""Discrete-time difference-equation, state-space, ZOH discretization, and fit helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import expm


def c2d_zoh(
    ac: np.ndarray,
    bc: np.ndarray,
    cc: np.ndarray,
    dc: np.ndarray | float,
    ts: float,
    input_delay_steps: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Discretize a continuous-time LTI state-space model using exact Zero-Order Hold (ZOH).

    Uses the Van Loan block-matrix exponential:

    .. math::
        \\exp\\!\\left(\\begin{bmatrix} A_c & B_c \\\\ 0 & 0 \\end{bmatrix} T_s\\right)
        = \\begin{bmatrix} A_d & B_d \\\\ 0 & I \\end{bmatrix}

    Optionally augments the discrete realization with ``input_delay_steps`` shift-register
    states per input channel when a pure integer transport delay ``z^{-d}`` is present.

    Parameters
    ----------
    ac : np.ndarray, shape (n, n)
        Continuous-time state matrix.
    bc : np.ndarray, shape (n, n_u) or (n,)
        Continuous-time input matrix.
    cc : np.ndarray, shape (n_y, n) or (n,)
        Output matrix.
    dc : np.ndarray | float, shape (n_y, n_u) or scalar
        Feedthrough matrix.
    ts : float
        Sampling period ``T_s > 0`` in seconds.
    input_delay_steps : int, default=0
        Non-negative integer input delay ``d`` in samples.

    Returns
    -------
    ad : np.ndarray, shape (n_aug, n_aug)
        Discrete-time state matrix.
    bd : np.ndarray, shape (n_aug, n_u)
        Discrete-time input matrix.
    cd : np.ndarray, shape (n_y, n_aug)
        Discrete-time output matrix.
    dd : np.ndarray, shape (n_y, n_u)
        Discrete-time feedthrough matrix.
    """
    if ts <= 0.0:
        raise ValueError("Sampling time ts must be positive.")
    if input_delay_steps < 0:
        raise ValueError("input_delay_steps must be >= 0.")

    a_mat = np.atleast_2d(np.asarray(ac, dtype=np.float64))
    n = a_mat.shape[0]
    b_raw = np.asarray(bc, dtype=np.float64)
    b_mat = b_raw.reshape(n, -1) if b_raw.ndim == 1 else b_raw
    n_u = b_mat.shape[1]

    c_raw = np.asarray(cc, dtype=np.float64)
    c_mat = c_raw.reshape(-1, n) if c_raw.ndim == 1 else c_raw
    n_y = c_mat.shape[0]

    d_raw = np.asarray(dc, dtype=np.float64)
    if d_raw.ndim == 0:
        d_mat = np.full((n_y, n_u), float(d_raw), dtype=np.float64)
    else:
        d_mat = d_raw.reshape(n_y, n_u)

    block = np.zeros((n + n_u, n + n_u), dtype=np.float64)
    block[:n, :n] = a_mat * ts
    block[:n, n:] = b_mat * ts
    phi = expm(block)

    ad = phi[:n, :n]
    bd = phi[:n, n:]
    cd = c_mat.copy()
    dd = d_mat.copy()

    if input_delay_steps > 0:
        if not np.allclose(dd, 0.0):
            raise ValueError("Non-zero feedthrough D with input_delay_steps > 0 is unsupported.")
        d_steps = int(input_delay_steps)
        n_delay = d_steps * n_u
        ad_aug = np.zeros((n + n_delay, n + n_delay), dtype=np.float64)
        bd_aug = np.zeros((n + n_delay, n_u), dtype=np.float64)
        cd_aug = np.zeros((n_y, n + n_delay), dtype=np.float64)

        ad_aug[:n, :n] = ad
        # Last stage of the shift register feeds the plant via bd
        ad_aug[:n, n + (d_steps - 1) * n_u : n + d_steps * n_u] = bd
        for stage in range(1, d_steps):
            row_slice = slice(n + stage * n_u, n + (stage + 1) * n_u)
            col_slice = slice(n + (stage - 1) * n_u, n + stage * n_u)
            ad_aug[row_slice, col_slice] = np.eye(n_u)

        bd_aug[n : n + n_u, :] = np.eye(n_u)
        cd_aug[:, :n] = cd
        return ad_aug, bd_aug, cd_aug, np.zeros((n_y, n_u), dtype=np.float64)

    return ad, bd, cd, dd


def c2d_fopdt_zoh(
    gain: float,
    tau: float,
    delay: float,
    ts: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact ZOH state-space discretization of a SISO FOPDT element ``K exp(-theta s) / (tau s + 1)``.

    Handles both integer and fractional dead-time ``theta = (d + f) * ts`` with
    ``d = floor(theta / ts)`` and ``0 <= f < 1``:

    .. math::
        G_z(z) = z^{-d} \\frac{b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1}}

    Parameters
    ----------
    gain : float
        Static gain ``K``.
    tau : float
        Time constant ``tau > 0`` in seconds.
    delay : float
        Transport delay ``theta >= 0`` in seconds.
    ts : float
        Sampling time ``ts > 0`` in seconds.

    Returns
    -------
    ad, bd, cd, dd : tuple[np.ndarray, ...]
        Minimal discrete state-space realization of the delayed FOPDT channel.
    """
    if tau <= 0.0 or ts <= 0.0 or delay < 0.0:
        raise ValueError("Require tau > 0, ts > 0, and delay >= 0.")

    ratio = delay / ts
    d_int = int(np.floor(ratio + 1e-12))
    frac = max(0.0, ratio - d_int)
    m_frac = 1.0 - frac

    alpha = float(np.exp(-ts / tau))
    if frac <= 1e-12:
        b_coeffs = np.array([gain * (1.0 - alpha)], dtype=np.float64)
    else:
        b1 = gain * (1.0 - float(np.exp(-m_frac * ts / tau)))
        b2 = gain * (float(np.exp(-m_frac * ts / tau)) - alpha)
        b_coeffs = np.array([b1, b2], dtype=np.float64)

    # Polynomials in q^-1: A(q^-1) = 1 - alpha q^-1, B_total(q^-1) = q^{-(d_int + 1)} * (b1 + b2 q^-1)
    order = d_int + b_coeffs.size
    a_poly = np.zeros(order + 1, dtype=np.float64)
    a_poly[0] = 1.0
    a_poly[1] = -alpha

    b_poly = np.zeros(order + 1, dtype=np.float64)
    b_poly[d_int + 1 : d_int + 1 + b_coeffs.size] = b_coeffs

    # Observable canonical realization of y(k) = -sum a_i y(k-i) + sum b_i u(k-i)
    ad = np.zeros((order, order), dtype=np.float64)
    ad[:, 0] = -a_poly[1:]
    if order > 1:
        ad[:-1, 1:] = np.eye(order - 1)
    bd = b_poly[1:].reshape(order, 1)
    cd = np.zeros((1, order), dtype=np.float64)
    cd[0, 0] = 1.0
    dd = np.zeros((1, 1), dtype=np.float64)
    return ad, bd, cd, dd


def simulate_armax(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    u: np.ndarray,
    c: Sequence[float] | np.ndarray | None = None,
    e: np.ndarray | None = None,
    nk: int = 1,
    y0: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Simulate a SISO discrete-time ARX/ARMAX difference equation.

    Evaluates:

    .. math::
        A(q^{-1}) y(k) = B(q^{-1}) u(k - n_k) + C(q^{-1}) e(k)

    where ``a = [1, a_1, ..., a_{na}]``, ``b = [b_0, b_1, ..., b_{nb-1}]``, and
    ``c = [1, c_1, ..., c_{nc}]``.

    Parameters
    ----------
    a : Sequence[float] | np.ndarray, shape (na + 1,)
        Monic denominator coefficients ``[1.0, a_1, ..., a_{na}]``.
    b : Sequence[float] | np.ndarray, shape (nb,)
        Numerator coefficients ``[b_0, ..., b_{nb-1}]`` multiplying ``u(k - nk - j)``.
    u : np.ndarray, shape (N,)
        Input sequence.
    c : Sequence[float] | np.ndarray | None, default=None
        Monic noise polynomial ``[1.0, c_1, ..., c_{nc}]``. Defaults to ``[1.0]``.
    e : np.ndarray | None, default=None
        Driving noise/innovation sequence of shape ``(N,)``. Defaults to zeros.
    nk : int, default=1
        Pure input delay ``n_k >= 0`` in samples.
    y0 : Sequence[float] | np.ndarray | None, default=None
        Optional initial outputs ``y[0 : len(y0)]`` held fixed before recursion starts.

    Returns
    -------
    y : np.ndarray, shape (N,)
        Simulated output sequence.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    u_arr = np.asarray(u, dtype=np.float64).ravel()
    if a_arr.ndim != 1 or a_arr.size == 0 or not np.isclose(a_arr[0], 1.0):
        raise ValueError("Polynomial 'a' must be 1D and monic with a[0] == 1.0.")
    if nk < 0:
        raise ValueError("Delay nk must be >= 0.")

    c_arr = np.array([1.0], dtype=np.float64) if c is None else np.asarray(c, dtype=np.float64)
    if c_arr.ndim != 1 or c_arr.size == 0 or not np.isclose(c_arr[0], 1.0):
        raise ValueError("Polynomial 'c' must be 1D and monic with c[0] == 1.0.")

    n_samples = u_arr.size
    e_arr = np.zeros(n_samples, dtype=np.float64) if e is None else np.asarray(e, dtype=np.float64).ravel()
    if e_arr.size != n_samples:
        raise ValueError("Input u and noise e must have the same length.")

    y = np.zeros(n_samples, dtype=np.float64)
    start_k = 0
    if y0 is not None:
        y0_arr = np.asarray(y0, dtype=np.float64).ravel()
        start_k = min(n_samples, y0_arr.size)
        y[:start_k] = y0_arr[:start_k]

    na = a_arr.size - 1
    nb = b_arr.size
    nc = c_arr.size - 1

    for k in range(start_k, n_samples):
        acc = 0.0
        for i in range(1, na + 1):
            if k - i >= 0:
                acc -= a_arr[i] * y[k - i]
        for j in range(nb):
            idx_u = k - nk - j
            if idx_u >= 0:
                acc += b_arr[j] * u_arr[idx_u]
        acc += e_arr[k]
        for m in range(1, nc + 1):
            if k - m >= 0:
                acc += c_arr[m] * e_arr[k - m]
        y[k] = acc

    return y


def simulate_ss_discrete(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray | float = 0.0,
    u: np.ndarray | None = None,
    x0: np.ndarray | None = None,
    process_noise: np.ndarray | None = None,
    measurement_noise: np.ndarray | None = None,
    squeeze_siso: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a discrete-time state-space system ``x(k+1) = A x(k) + B u(k) + w(k)``.

    Parameters
    ----------
    a : np.ndarray, shape (n, n)
        Discrete state transition matrix.
    b : np.ndarray, shape (n, n_u) or (n,)
        Discrete input matrix.
    c : np.ndarray, shape (n_y, n) or (n,)
        Output matrix.
    d : np.ndarray | float, default=0.0
        Feedthrough matrix of shape ``(n_y, n_u)`` or scalar.
    u : np.ndarray, shape (N,) or (N, n_u)
        Input trajectory over ``N`` steps.
    x0 : np.ndarray | None, default=None
        Initial state vector of shape ``(n,)``. Defaults to zeros.
    process_noise : np.ndarray | None, default=None
        Additive state disturbance ``w(k)`` of shape ``(N, n)``.
    measurement_noise : np.ndarray | None, default=None
        Additive output disturbance ``v(k)`` of shape ``(N,)`` or ``(N, n_y)``.
    squeeze_siso : bool, default=True
        If ``True`` and ``n_y == 1``, returns ``y`` with shape ``(N,)`` instead of ``(N, 1)``.

    Returns
    -------
    y : np.ndarray, shape (N,) or (N, n_y)
        Output trajectory.
    x : np.ndarray, shape (N, n)
        State trajectory ``x(k)`` for ``k = 0, ..., N - 1``.
    """
    if u is None:
        raise ValueError("Input array u must be provided.")

    a_mat = np.atleast_2d(np.asarray(a, dtype=np.float64))
    n = a_mat.shape[0]
    b_raw = np.asarray(b, dtype=np.float64)
    b_mat = b_raw.reshape(n, -1) if b_raw.ndim == 1 else b_raw
    n_u = b_mat.shape[1]

    c_raw = np.asarray(c, dtype=np.float64)
    c_mat = c_raw.reshape(-1, n) if c_raw.ndim == 1 else c_raw
    n_y = c_mat.shape[0]

    d_raw = np.asarray(d, dtype=np.float64)
    d_mat = np.full((n_y, n_u), float(d_raw), dtype=np.float64) if d_raw.ndim == 0 else d_raw.reshape(n_y, n_u)

    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.ndim == 1:
        if n_u != 1:
            raise ValueError(f"1D input u requires n_u == 1, got n_u={n_u}.")
        u_mat = u_arr.reshape(-1, 1)
    else:
        u_mat = u_arr
    n_samples = u_mat.shape[0]

    w_mat = np.zeros((n_samples, n), dtype=np.float64) if process_noise is None else np.asarray(process_noise, dtype=np.float64).reshape(n_samples, n)
    v_mat = np.zeros((n_samples, n_y), dtype=np.float64) if measurement_noise is None else np.asarray(measurement_noise, dtype=np.float64).reshape(n_samples, n_y)

    x_traj = np.zeros((n_samples, n), dtype=np.float64)
    y_traj = np.zeros((n_samples, n_y), dtype=np.float64)
    xk = np.zeros(n, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64).reshape(n)

    for k in range(n_samples):
        x_traj[k] = xk
        y_traj[k] = c_mat @ xk + d_mat @ u_mat[k] + v_mat[k]
        xk = a_mat @ xk + b_mat @ u_mat[k] + w_mat[k]

    if squeeze_siso and n_y == 1:
        return y_traj[:, 0], x_traj
    return y_traj, x_traj


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float | np.ndarray:
    """Compute the coefficient of determination ``R^2`` along time axis 0.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,) or (N, n_y)
        Ground-truth output.
    y_pred : np.ndarray, shape (N,) or (N, n_y)
        Predicted or simulated output.

    Returns
    -------
    r2 : float | np.ndarray
        Scalar for 1D arrays, or per-channel array of shape ``(n_y,)`` for 2D arrays.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((yt - yp) ** 2, axis=0)
    ss_tot = np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2, axis=0)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-15)
    return float(r2) if yt.ndim == 1 else r2


def nrmse_fit(y_true: np.ndarray, y_pred: np.ndarray) -> float | np.ndarray:
    """Compute percentage NRMSE fit ``100 * (1 - ||y - y_hat||_2 / ||y - mean(y)||_2)``.

    Matches MATLAB's ``goodnessOfFit(y_pred, y_true, 'NRMSE') * 100``.

    Parameters
    ----------
    y_true : np.ndarray, shape (N,) or (N, n_y)
        Ground-truth output.
    y_pred : np.ndarray, shape (N,) or (N, n_y)
        Predicted or simulated output.

    Returns
    -------
    fit_pct : float | np.ndarray
        Percentage fit in ``(-inf, 100.0]``.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    num = np.linalg.norm(yt - yp, axis=0)
    den = np.linalg.norm(yt - np.mean(yt, axis=0, keepdims=True), axis=0)
    fit = 100.0 * (1.0 - num / np.maximum(den, 1e-15))
    return float(fit) if yt.ndim == 1 else fit

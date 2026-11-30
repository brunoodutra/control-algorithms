"""Discrete-time simulation loops and model-conversion helpers.

These helpers set up and simulate plants; they are *not* identification or
control techniques. Everything is written with NumPy and ``scipy.linalg``
(``expm``, ``logm``, ``svd``) so that the conversions stay transparent.

Polynomial conventions
----------------------
Discrete polynomials are stored in ascending powers of the backward-shift
operator :math:`q^{-1}`::

    a = [1, a_1, ..., a_na]      ->  A(q^-1) = 1 + a_1 q^-1 + ... + a_na q^-na
    b = [b_0, b_1, ..., b_nb]    ->  B(q^-1) = b_0 + b_1 q^-1 + ... + b_nb q^-nb

and the input enters as ``B(q^-1) u(k - nk)``. A "full" numerator ``b_full``
already contains the ``nk`` leading zeros (``b_full = [0]*nk + b``).

Continuous polynomials are stored in descending powers of ``s`` (MATLAB/scipy
convention).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import expm, logm, svd

__all__ = [
    "simulate_difference_equation",
    "simulate_miso_difference_equation",
    "simulate_state_space",
    "c2d_zoh",
    "c2d_zoh_delay",
    "c2d_zoh_tf",
    "d2c_zoh",
    "d2c_zoh_tf",
    "tf_to_ss",
    "ss_to_tf",
    "tf_matrix_to_ss",
    "minimal_realization",
    "split_delay",
    "step_response_continuous",
]


# ---------------------------------------------------------------------------
# Difference equations
# ---------------------------------------------------------------------------
def simulate_difference_equation(
    a: np.ndarray,
    b: np.ndarray,
    u: np.ndarray,
    nk: int = 1,
    c: np.ndarray | None = None,
    e: np.ndarray | None = None,
) -> np.ndarray:
    """Simulate ``A(q^-1) y(k) = B(q^-1) u(k-nk) + C(q^-1) e(k)`` (SISO).

    Zero initial conditions are assumed (``u``, ``y`` and ``e`` are zero for
    negative time indices).

    Parameters
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic denominator ``[1, a_1, ..., a_na]``.
    b : np.ndarray, shape (nb + 1,)
        Numerator ``[b_0, ..., b_nb]`` applied to ``u(k - nk)``.
    u : np.ndarray, shape (N,)
        Input sequence.
    nk : int, default 1
        Input delay in samples (``nk >= 0``).
    c : np.ndarray, shape (nc + 1,), optional
        Monic noise polynomial ``[1, c_1, ..., c_nc]``. Defaults to ``[1]``.
    e : np.ndarray, shape (N,), optional
        Noise sequence. Defaults to zeros.

    Returns
    -------
    y : np.ndarray, shape (N,)
        Output sequence.
    """
    return simulate_miso_difference_equation(
        a, [np.asarray(b, dtype=float)], np.asarray(u, dtype=float).reshape(-1, 1), [nk], c, e
    )


def simulate_miso_difference_equation(
    a: np.ndarray,
    b: Sequence[np.ndarray],
    u: np.ndarray,
    nk: Sequence[int],
    c: np.ndarray | None = None,
    e: np.ndarray | None = None,
) -> np.ndarray:
    """Simulate a MISO ARMAX model with zero initial conditions.

    .. math::
        A(q^{-1}) y(k) = \\sum_{j=1}^{n_u} B_j(q^{-1}) u_j(k - n_{k,j}) + C(q^{-1}) e(k)

    Parameters
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic denominator ``[1, a_1, ..., a_na]``.
    b : sequence of np.ndarray, length nu
        ``b[j]`` has shape ``(nb_j + 1,)``.
    u : np.ndarray, shape (N, nu)
        Input sequences, one column per input.
    nk : sequence of int, length nu
        Delay of each input in samples.
    c : np.ndarray, shape (nc + 1,), optional
        Monic noise polynomial. Defaults to ``[1]``.
    e : np.ndarray, shape (N,), optional
        Noise sequence. Defaults to zeros.

    Returns
    -------
    y : np.ndarray, shape (N,)
        Output sequence.
    """
    a = np.asarray(a, dtype=float)
    if a[0] != 1.0:
        raise ValueError("a must be monic (a[0] == 1).")
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u.reshape(-1, 1)
    n_samples, n_inputs = u.shape
    if len(b) != n_inputs or len(nk) != n_inputs:
        raise ValueError("b and nk must have one entry per input column.")
    c = np.array([1.0]) if c is None else np.asarray(c, dtype=float)
    e = np.zeros(n_samples) if e is None else np.asarray(e, dtype=float).ravel()
    b_list = [np.asarray(bj, dtype=float).ravel() for bj in b]

    y = np.zeros(n_samples)
    for k in range(n_samples):
        acc = 0.0
        for i in range(1, len(a)):
            if k - i >= 0:
                acc -= a[i] * y[k - i]
        for j in range(n_inputs):
            for i, bij in enumerate(b_list[j]):
                idx = k - nk[j] - i
                if idx >= 0:
                    acc += bij * u[idx, j]
        for i, ci in enumerate(c):
            if k - i >= 0:
                acc += ci * e[k - i]
        y[k] = acc
    return y


# ---------------------------------------------------------------------------
# State space
# ---------------------------------------------------------------------------
def simulate_state_space(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    u: np.ndarray,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate ``x(k+1) = A x(k) + B u(k)``, ``y(k) = C x(k) + D u(k)``.

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    C : np.ndarray, shape (ny, n)
    D : np.ndarray, shape (ny, nu)
    u : np.ndarray, shape (N, nu) or (N,)
        Input sequence (a 1-D array is treated as a single input).
    x0 : np.ndarray, shape (n,), optional
        Initial state. Defaults to zeros.

    Returns
    -------
    y : np.ndarray, shape (N, ny)
        Output sequence.
    x : np.ndarray, shape (N, n)
        State sequence ``x(0), ..., x(N-1)`` (same convention as
        ``scipy.signal.dlsim``).
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    n = A.shape[0]
    B = np.asarray(B, dtype=float).reshape(n, -1)
    C = np.atleast_2d(np.asarray(C, dtype=float))
    D = np.asarray(D, dtype=float).reshape(C.shape[0], B.shape[1])
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u.reshape(-1, 1)
    n_samples = u.shape[0]
    x = np.zeros((n_samples, n))
    y = np.zeros((n_samples, C.shape[0]))
    xk = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).ravel().copy()
    for k in range(n_samples):
        x[k] = xk
        y[k] = C @ xk + D @ u[k]
        xk = A @ xk + B @ u[k]
    return y, x


# ---------------------------------------------------------------------------
# Continuous <-> discrete (zero-order hold)
# ---------------------------------------------------------------------------
def _zoh_integrals(A: np.ndarray, B: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(e^{A t}, int_0^t e^{A s} ds B)`` via one block matrix exponential."""
    n, m = B.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A * t
    M[:n, n:] = B * t
    E = expm(M)
    return E[:n, :n], E[:n, n:]


def c2d_zoh(A: np.ndarray, B: np.ndarray, ts: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-order-hold discretization of ``dx/dt = A x + B u``.

    Uses the block exponential
    ``expm([[A, B], [0, 0]] * ts) = [[Ad, Bd], [0, I]]``.

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    ts : float
        Sampling period.

    Returns
    -------
    Ad : np.ndarray, shape (n, n)
    Bd : np.ndarray, shape (n, nu)
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    B = np.asarray(B, dtype=float).reshape(A.shape[0], -1)
    return _zoh_integrals(A, B, ts)


def c2d_zoh_delay(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    ts: float,
    delay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ZOH discretization with an input dead time ``u(t - delay)`` (all inputs).

    Write ``delay = d*ts + r`` with integer ``d >= 0`` and ``0 <= r < ts``. Then
    (Franklin, Powell & Workman)

    .. math::
        x(k+1) = \\Phi x(k) + \\Gamma_1 u(k-d-1) + \\Gamma_0 u(k-d),

    with :math:`\\Phi = e^{A T_s}`,
    :math:`\\Gamma_0 = \\int_0^{T_s-r} e^{As}ds\\,B`,
    :math:`\\Gamma_1 = e^{A(T_s-r)} \\int_0^{r} e^{As}ds\\,B`.
    Past inputs are appended to the state (delay states at ``z = 0``).

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    C : np.ndarray, shape (ny, n)
    D : np.ndarray, shape (ny, nu)
    ts : float
        Sampling period.
    delay : float
        Input dead time (``>= 0``).

    Returns
    -------
    Ad : np.ndarray, shape (n + q*nu, n + q*nu)
    Bd : np.ndarray, shape (n + q*nu, nu)
    Cd : np.ndarray, shape (ny, n + q*nu)
    Dd : np.ndarray, shape (ny, nu)
        ``q = d`` if ``r == 0`` else ``d + 1`` extra input-memory blocks.
        The augmented state is ``[x(k); u(k-1); ...; u(k-q)]``.
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    n = A.shape[0]
    B = np.asarray(B, dtype=float).reshape(n, -1)
    C = np.atleast_2d(np.asarray(C, dtype=float))
    D = np.asarray(D, dtype=float).reshape(C.shape[0], B.shape[1])
    nu = B.shape[1]
    if delay < 0:
        raise ValueError("delay must be non-negative.")
    d = int(np.floor(delay / ts + 1e-12))
    r = delay - d * ts
    if abs(r) < 1e-12 * max(ts, 1.0):
        r = 0.0
    Phi, Gamma_full = _zoh_integrals(A, B, ts)
    if r == 0.0:
        Gamma0, Gamma1, q = Gamma_full, np.zeros_like(Gamma_full), d
    else:
        E_tr, Gamma0 = _zoh_integrals(A, B, ts - r)
        _, G_r = _zoh_integrals(A, B, r)
        Gamma1 = E_tr @ G_r
        q = d + 1
    if q == 0:
        # No delay: direct feedthrough of D stays.
        return Phi, Gamma0, C.copy(), D.copy()

    n_aug = n + q * nu
    Ad = np.zeros((n_aug, n_aug))
    Bd = np.zeros((n_aug, nu))
    Ad[:n, :n] = Phi

    def block(i: int) -> slice:  # state block holding u(k - i), i = 1..q
        return slice(n + (i - 1) * nu, n + i * nu)

    # Gamma0 multiplies u(k-d), Gamma1 multiplies u(k-d-1).
    if d == 0:
        Bd[:n] += Gamma0
    else:
        Ad[:n, block(d)] += Gamma0
    if r != 0.0:
        Ad[:n, block(d + 1)] += Gamma1
    # Shift register for past inputs.
    Bd[block(1)] = np.eye(nu)
    for i in range(2, q + 1):
        Ad[block(i), block(i - 1)] = np.eye(nu)
    Cd = np.zeros((C.shape[0], n_aug))
    Cd[:, :n] = C
    # D u(t - delay): only representable for integer delays.
    Dd = np.zeros_like(D)
    if np.any(D != 0):
        if r != 0.0:
            raise ValueError("Fractional delay with nonzero D is not supported.")
        if d == 0:
            Dd = D.copy()
        else:
            Cd[:, block(d)] += D
    return Ad, Bd, Cd, Dd


def c2d_zoh_tf(
    num: np.ndarray, den: np.ndarray, ts: float, delay: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """ZOH discretization of ``G(s) = num(s)/den(s) e^{-delay s}`` (SISO).

    Parameters
    ----------
    num : np.ndarray, shape (m + 1,)
        Numerator in descending powers of ``s`` (proper, ``m <= n``).
    den : np.ndarray, shape (n + 1,)
        Denominator in descending powers of ``s``.
    ts : float
        Sampling period.
    delay : float, default 0
        Dead time (integer or fractional multiple of ``ts``).

    Returns
    -------
    b_full : np.ndarray, shape (n + q + 1,)
        Numerator in ascending powers of ``q^{-1}``, including the leading
        zeros produced by the delay (use :func:`split_delay` to get ``b, nk``).
    a : np.ndarray, shape (n + q + 1,)
        Monic denominator in ascending powers of ``q^{-1}``.
    """
    if delay < 0:
        raise ValueError("delay must be non-negative.")
    A, B, C, D = tf_to_ss(num, den)
    # Integer part of the delay = pure shift z^{-d}; only the fractional
    # remainder needs an extra state (keeps the eigenproblem small).
    d = int(np.floor(delay / ts + 1e-12))
    r = max(delay - d * ts, 0.0)
    Ad, Bd, Cd, Dd = c2d_zoh_delay(A, B, C, D, ts, r)
    b_part, a_part = ss_to_tf(Ad, Bd, Cd, Dd)
    b_full = np.concatenate([np.zeros(d), b_part])
    a = np.concatenate([a_part, np.zeros(d)])
    return b_full, a


def d2c_zoh(Ad: np.ndarray, Bd: np.ndarray, ts: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse ZOH (MATLAB ``d2c(sys, 'zoh')``) for a state-space model.

    Uses ``logm([[Ad, Bd], [0, I]]) / ts = [[A, B], [0, 0]]``. Requires that
    ``Ad`` has no eigenvalues on the closed negative real axis.

    Parameters
    ----------
    Ad : np.ndarray, shape (n, n)
    Bd : np.ndarray, shape (n, nu)
    ts : float

    Returns
    -------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    """
    Ad = np.atleast_2d(np.asarray(Ad, dtype=float))
    n = Ad.shape[0]
    Bd = np.asarray(Bd, dtype=float).reshape(n, -1)
    m = Bd.shape[1]
    M = np.eye(n + m)
    M[:n, :n] = Ad
    M[:n, n:] = Bd
    L = logm(M) / ts
    L = np.real_if_close(L, tol=1e6)
    if np.iscomplexobj(L):
        raise ValueError("d2c_zoh: matrix logarithm is complex (poles on the negative real axis?).")
    return np.asarray(L[:n, :n], dtype=float), np.asarray(L[:n, n:], dtype=float)


def d2c_zoh_tf(b_full: np.ndarray, a: np.ndarray, ts: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse ZOH of a discrete SISO transfer function (no delay states).

    Parameters
    ----------
    b_full : np.ndarray, shape (nb + 1,)
        Numerator in ascending powers of ``q^{-1}`` (``b_full[0]`` is the
        direct feedthrough, usually 0).
    a : np.ndarray, shape (na + 1,)
        Monic denominator in ascending powers of ``q^{-1}``.
    ts : float

    Returns
    -------
    num : np.ndarray, shape (n + 1,)
        Continuous numerator, descending powers of ``s``.
    den : np.ndarray, shape (n + 1,)
        Continuous monic denominator, descending powers of ``s``.
    """
    Ad, Bd, Cd, Dd = tf_to_ss(b_full, a)
    A, B = d2c_zoh(Ad, Bd, ts)
    return ss_to_tf(A, B, Cd, Dd)


# ---------------------------------------------------------------------------
# Transfer function <-> state space
# ---------------------------------------------------------------------------
def tf_to_ss(
    num: np.ndarray, den: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Controllable canonical realization of a SISO transfer function.

    Works for both conventions once the polynomials are padded to the same
    length: descending powers of ``s`` (continuous) or ascending powers of
    ``q^{-1}`` (discrete; equivalent to descending powers of ``z``).

    Parameters
    ----------
    num : np.ndarray, shape (m + 1,)
        Numerator (``m <= n``). A shorter numerator is left-padded with
        zeros, which is correct for descending powers of ``s``/``z``. For the
        ``q^{-1}`` convention, right-pad ``num`` and ``den`` to equal length
        before calling.
    den : np.ndarray, shape (n + 1,)
        Denominator with ``den[0] != 0``.

    Returns
    -------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, 1)
    C : np.ndarray, shape (1, n)
    D : np.ndarray, shape (1, 1)
    """
    num = np.atleast_1d(np.asarray(num, dtype=float))
    den = np.atleast_1d(np.asarray(den, dtype=float))
    den = np.trim_zeros(den, "f")
    if len(num) > len(den):
        extra = num[: len(num) - len(den)]
        if np.any(extra != 0):
            raise ValueError("Improper transfer function.")
        num = num[len(num) - len(den) :]
    num = np.concatenate([np.zeros(len(den) - len(num)), num])
    num = num / den[0]
    den = den / den[0]
    n = len(den) - 1
    D = np.array([[num[0]]])
    if n == 0:
        return np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), D
    A = np.zeros((n, n))
    A[0, :] = -den[1:]
    A[1:, :-1] = np.eye(n - 1)
    B = np.zeros((n, 1))
    B[0, 0] = 1.0
    C = (num[1:] - num[0] * den[1:]).reshape(1, n)
    return A, B, C, D


def ss_to_tf(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """SISO transfer function of a state-space model.

    Uses ``den = det(sI - A)`` (characteristic polynomial from the eigenvalues)
    and ``num = det(sI - A + B C) - det(sI - A) + D det(sI - A)``.

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, 1)
    C : np.ndarray, shape (1, n)
    D : np.ndarray, shape (1, 1)

    Returns
    -------
    num : np.ndarray, shape (n + 1,)
    den : np.ndarray, shape (n + 1,)
        Monic. Descending powers of ``s``/``z`` (= ascending powers of
        ``q^{-1}``).
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    n = A.shape[0]
    B = np.asarray(B, dtype=float).reshape(n, 1)
    C = np.asarray(C, dtype=float).reshape(1, n)
    d = float(np.asarray(D, dtype=float).ravel()[0])
    if n == 0:
        return np.array([d]), np.array([1.0])
    den = np.real(np.poly(np.linalg.eigvals(A)))
    num = np.real(np.poly(np.linalg.eigvals(A - B @ C))) - den + d * den
    return num, den


def split_delay(b_full: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, int]:
    """Split ``b_full = [0]*nk + b`` into ``(b, nk)``.

    Parameters
    ----------
    b_full : np.ndarray, shape (L,)
    tol : float
        Coefficients with ``|b| <= tol * max|b_full|`` count as zero.

    Returns
    -------
    b : np.ndarray, shape (L - nk,)
    nk : int
    """
    b_full = np.asarray(b_full, dtype=float)
    scale = max(np.max(np.abs(b_full)), 1e-300)
    nz = np.flatnonzero(np.abs(b_full) > tol * scale)
    nk = int(nz[0]) if nz.size else 0
    b = b_full[nk:].copy()
    # Trim negligible trailing coefficients.
    while len(b) > 1 and abs(b[-1]) <= tol * scale:
        b = b[:-1]
    return b, nk


def tf_matrix_to_ss(
    elements: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Realize a MIMO discrete transfer matrix by stacking SISO realizations.

    Each element ``(b_full, a)`` (ascending powers of ``q^{-1}``) gets its own
    controllable canonical block; the result is generally non-minimal (pass
    it through :func:`minimal_realization` for the analogue of MATLAB's
    ``ss(Gz, 'min')``).

    Parameters
    ----------
    elements : ny x nu nested sequence of (b_full, a) tuples

    Returns
    -------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    C : np.ndarray, shape (ny, n)
    D : np.ndarray, shape (ny, nu)
    """
    ny = len(elements)
    nu = len(elements[0])
    blocks = []
    for i in range(ny):
        for j in range(nu):
            b_full, a = elements[i][j]
            length = max(len(b_full), len(a))
            bp = np.concatenate([np.asarray(b_full, float), np.zeros(length - len(b_full))])
            ap = np.concatenate([np.asarray(a, float), np.zeros(length - len(a))])
            blocks.append((i, j, *tf_to_ss(bp, ap)))
    n = sum(blk[2].shape[0] for blk in blocks)
    A = np.zeros((n, n))
    B = np.zeros((n, nu))
    C = np.zeros((ny, n))
    D = np.zeros((ny, nu))
    pos = 0
    for i, j, Ai, Bi, Ci, Di in blocks:
        ni = Ai.shape[0]
        A[pos : pos + ni, pos : pos + ni] = Ai
        B[pos : pos + ni, j] = Bi[:, 0]
        C[i, pos : pos + ni] = Ci[0]
        D[i, j] = Di[0, 0]
        pos += ni
    return A, B, C, D


def minimal_realization(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove uncontrollable and unobservable modes (analogue of ``ss(G,'min')``).

    Two orthogonal projections: first onto the range of the controllability
    matrix, then onto the orthogonal complement of the unobservable subspace.
    Ranks are decided with singular values relative to the largest one.

    Parameters
    ----------
    A : np.ndarray, shape (n, n)
    B : np.ndarray, shape (n, nu)
    C : np.ndarray, shape (ny, n)
    D : np.ndarray, shape (ny, nu)
    tol : float
        Relative singular-value threshold.

    Returns
    -------
    Ar : np.ndarray, shape (r, r)
    Br : np.ndarray, shape (r, nu)
    Cr : np.ndarray, shape (ny, r)
    Dr : np.ndarray, shape (ny, nu)
        The state basis differs from MATLAB's; only input-output behavior
        (Markov parameters) is preserved.
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    n = A.shape[0]
    B = np.asarray(B, dtype=float).reshape(n, -1)
    C = np.asarray(C, dtype=float).reshape(-1, n)
    D = np.asarray(D, dtype=float).reshape(C.shape[0], B.shape[1])

    def _range_basis(M: np.ndarray) -> np.ndarray:
        U, s, _ = svd(M, full_matrices=False)
        if s.size == 0 or s[0] == 0:
            return U[:, :0]
        r = int(np.sum(s > tol * s[0]))
        return U[:, :r]

    # Controllable part.
    blocks = [B]
    for _ in range(1, n):
        blocks.append(A @ blocks[-1])
    T = _range_basis(np.hstack(blocks)) if n else np.zeros((0, 0))
    A1, B1, C1 = T.T @ A @ T, T.T @ B, C @ T
    # Observable part of the controllable subsystem.
    n1 = A1.shape[0]
    rows = [C1]
    for _ in range(1, n1):
        rows.append(rows[-1] @ A1)
    S = _range_basis(np.vstack(rows).T) if n1 else np.zeros((0, 0))
    return S.T @ A1 @ S, S.T @ B1, C1 @ S, D.copy()


# ---------------------------------------------------------------------------
# Continuous step response
# ---------------------------------------------------------------------------
def step_response_continuous(
    num: np.ndarray,
    den: np.ndarray,
    t: np.ndarray,
    delay: float = 0.0,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Exact step response of ``G(s) e^{-delay s}`` on a time grid.

    For ``t >= delay``: ``y(t) = C (int_0^{t-delay} e^{A s} ds) B + D`` (times
    the step amplitude), evaluated with one block matrix exponential per
    sample; for ``t < delay``: ``y(t) = 0``.

    Parameters
    ----------
    num : np.ndarray, shape (m + 1,)
        Numerator, descending powers of ``s``.
    den : np.ndarray, shape (n + 1,)
        Denominator, descending powers of ``s``.
    t : np.ndarray, shape (N,)
        Time instants (any grid, non-negative).
    delay : float, default 0
        Dead time.
    amplitude : float, default 1
        Step amplitude.

    Returns
    -------
    y : np.ndarray, shape (N,)
    """
    A, B, C, D = tf_to_ss(num, den)
    t = np.asarray(t, dtype=float)
    y = np.zeros_like(t)
    for i, ti in enumerate(t):
        tau = ti - delay
        if tau < 0:
            continue
        if A.shape[0] == 0:
            y[i] = D[0, 0]
            continue
        _, G = _zoh_integrals(A, B, tau)
        y[i] = (C @ G)[0, 0] + D[0, 0]
    return amplitude * y

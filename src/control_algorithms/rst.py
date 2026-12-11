"""RST (two-degree-of-freedom polynomial) controllers.

Notebook ``rst/rst_pole_placement.ipynb``: pole placement for
``A(q^-1) y(k) = B(q^-1) u(k - nk)`` with the controller
``R(q^-1) u(k) = T(q^-1) r(k) - S(q^-1) y(k)``. ``R = (1 - q^-1) R'`` and ``S``
solve the Diophantine equation ``A' R' + q^-nk B S = Pc Po`` (``A' = (1 - q^-1) A``)
through the Sylvester matrix; ``T = Po Pc(1) / B(1)`` cancels the observer
polynomial from the reference response.

Notebook ``rst/rst_static_gain_ipd.ipynb``: the same equation solved on the
static-gain model ``q^-nk B(1) / A`` with observer polynomial ``Ho`` (default ``A``),
extra degrees of freedom given to ``R`` or to ``S``; digital PID and I-PD forms.

Conventions: polynomials are coefficient arrays in powers of ``q^-1``
(``a = [1, a_1, ..., a_na]``, ``b = [b_0, ..., b_nb]`` acting on ``u(k - nk)``).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "diophantine_matrix",
    "sylvester_matrix",
    "rst_pole_placement",
    "rst_static_gain",
    "simulate_rst",
    "rst_sensitivities",
]


def diophantine_matrix(a_aug: np.ndarray, b_aug: np.ndarray, deg_r: int, deg_s: int) -> np.ndarray:
    """Coefficient matrix of ``A' R' + B' S = P`` for chosen degrees of ``R'`` and ``S``.

    Parameters
    ----------
    a_aug, b_aug : np.ndarray
        Polynomials ``A'`` and ``B'`` in powers of ``q^-1``.
    deg_r, deg_s : int
        Degrees of the unknown polynomials ``R'`` and ``S``.

    Returns
    -------
    np.ndarray, shape (n, n), ``n = deg_r + deg_s + 2``
        Columns: ``deg_r + 1`` shifted copies of ``A'``, then ``deg_s + 1`` shifted copies
        of ``B'``; row ``i`` collects the coefficient of ``q^-i``.
    """
    a_aug = np.asarray(a_aug, dtype=float)
    b_aug = np.asarray(b_aug, dtype=float)
    if deg_r < 0 or deg_s < 0:
        raise ValueError("deg_r and deg_s must be >= 0.")
    n = deg_r + deg_s + 2
    if a_aug.size + deg_r > n or b_aug.size + deg_s > n:
        raise ValueError("A' R' or B' S has more coefficients than equations: the system is not square.")
    m = np.zeros((n, n))
    for j in range(deg_r + 1):
        m[j : j + a_aug.size, j] = a_aug
    for j in range(deg_s + 1):
        m[j : j + b_aug.size, deg_r + 1 + j] = b_aug
    return m


def sylvester_matrix(a_aug: np.ndarray, b_aug: np.ndarray) -> np.ndarray:
    """Sylvester matrix of the Diophantine equation ``A' R' + B' S = P``.

    Parameters
    ----------
    a_aug : np.ndarray, shape (nA + 1,)
        Polynomial ``A'`` in powers of ``q^-1``.
    b_aug : np.ndarray, shape (nB + 1,)
        Polynomial ``B'`` in powers of ``q^-1`` (delay as leading zeros).

    Returns
    -------
    np.ndarray, shape (nA + nB, nA + nB)
        Columns: ``nB`` shifted copies of ``A'`` (unknowns ``r'_0 .. r'_{nB-1}``), then
        ``nA`` shifted copies of ``B'`` (unknowns ``s_0 .. s_{nA-1}``); row ``i`` collects
        the coefficient of ``q^-i``.
    """
    a_aug = np.asarray(a_aug, dtype=float)
    b_aug = np.asarray(b_aug, dtype=float)
    na, nb = a_aug.size - 1, b_aug.size - 1
    if na < 0 or nb < 1:
        raise ValueError("A' must be nonempty and B' must have degree >= 1.")
    n = na + nb
    m = np.zeros((n, n))
    for j in range(nb):
        m[j : j + na + 1, j] = a_aug
    for j in range(na):
        m[j : j + nb + 1, nb + j] = b_aug
    return m


def rst_pole_placement(
    a: np.ndarray,
    b: np.ndarray,
    nk: int,
    pc: np.ndarray,
    po: np.ndarray,
    integral: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RST pole placement with ``P = Pc Po`` and ``T = Po Pc(1) / B(1)``.

    Parameters
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic plant denominator.
    b : np.ndarray, shape (nb + 1,)
        Plant numerator acting on ``u(k - nk)``, ``b[0] != 0``, ``B(1) != 0``.
    nk : int
        Delay in samples, ``nk >= 1``.
    pc, po : np.ndarray
        Monic dominant and observer polynomials in ``q^-1``.
    integral : bool
        If True, ``R = (1 - q^-1) R'`` and ``deg(P) <= na + nb + nk``; otherwise
        ``deg(P) <= na + nb + nk - 1``.

    Returns
    -------
    r_poly : np.ndarray, shape (nb + nk + 1,) with ``integral`` (``nb + nk`` without)
    s_poly : np.ndarray, shape (na + 1,) with ``integral`` (``na`` without)
    t_poly : np.ndarray, shape (deg(po) + 1,)
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pc = np.asarray(pc, dtype=float)
    po = np.asarray(po, dtype=float)
    if nk < 1:
        raise ValueError("nk must be >= 1.")
    if a.size == 0 or a[0] != 1.0:
        raise ValueError("a must be monic (a[0] = 1).")
    if b.size == 0 or b[0] == 0.0:
        raise ValueError("b[0] = 0: put the delay in nk, not as leading zeros of b.")
    if pc.size == 0 or po.size == 0 or pc[0] != 1.0 or po[0] != 1.0:
        raise ValueError("pc and po must be monic.")
    b_sum = float(np.sum(b))
    if b_sum == 0.0:
        raise ValueError("B(1) = 0: no static gain, T cannot give unit gain.")
    delta = np.array([1.0, -1.0])
    a_aug = np.convolve(delta, a) if integral else a
    b_aug = np.r_[np.zeros(nk), b]
    n_a, n_b = a_aug.size - 1, b_aug.size - 1
    p = np.convolve(pc, po)
    if p.size - 1 > n_a + n_b - 1:
        raise ValueError(f"deg(Pc Po) = {p.size - 1} exceeds the minimal-degree limit {n_a + n_b - 1}.")
    syl = sylvester_matrix(a_aug, b_aug)
    if np.linalg.cond(syl) > 1e12:
        raise ValueError("Sylvester matrix is singular: A' and q^-nk B have a common factor.")
    x = np.linalg.solve(syl, np.pad(p, (0, n_a + n_b - p.size)))
    r_prime, s_poly = x[:n_b], x[n_b:]
    r_poly = np.convolve(delta, r_prime) if integral else r_prime
    t_poly = po * float(np.sum(pc)) / b_sum
    return r_poly, s_poly, t_poly


def rst_static_gain(
    a: np.ndarray,
    b: np.ndarray,
    nk: int,
    hc: np.ndarray,
    ho: np.ndarray | None = None,
    priority: str = "r",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Incremental RST designed on the static-gain model ``A y(k) = B(1) u(k - nk)``.

    Solves ``(1 - q^-1) A R' + q^-nk B(1) S = Hc Ho`` with the minimal degrees
    ``deg R' = nk - 1``, ``deg S = na``; when ``deg(Hc Ho)`` exceeds ``na + nk``, the extra
    coefficients go to ``R'`` (``priority="r"``) or to ``S`` (``priority="s"``).
    ``T = Ho Hc(1) / B(1)``.

    Parameters
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic plant denominator.
    b : np.ndarray, shape (nb + 1,)
        Plant numerator; only ``B(1) = sum(b)`` enters the design.
    nk : int
        Delay in samples, ``nk >= 1``.
    hc : np.ndarray
        Monic desired (dominant) polynomial.
    ho : np.ndarray, optional
        Monic observer polynomial; defaults to ``a`` (observer poles at the plant poles).
    priority : {"r", "s"}

    Returns
    -------
    r_poly, s_poly, t_poly : np.ndarray
        ``R = (1 - q^-1) R'``, ``S``, ``T`` in powers of ``q^-1``.
    """
    a = np.asarray(a, dtype=float)
    hc = np.asarray(hc, dtype=float)
    ho = a.copy() if ho is None else np.asarray(ho, dtype=float)
    if nk < 1:
        raise ValueError("nk must be >= 1.")
    if a.size == 0 or a[0] != 1.0 or hc[0] != 1.0 or ho[0] != 1.0:
        raise ValueError("a, hc and ho must be monic.")
    if priority not in ("r", "s"):
        raise ValueError('priority must be "r" or "s".')
    b_sum = float(np.sum(b))
    if b_sum == 0.0:
        raise ValueError("B(1) = 0: no static gain.")
    delta = np.array([1.0, -1.0])
    a_aug = np.convolve(delta, a)
    b_aug = np.r_[np.zeros(nk), b_sum]
    p = np.convolve(hc, ho)
    na = a.size - 1
    extra = max(0, (p.size - 1) - (na + nk))
    deg_r = nk - 1 + (extra if priority == "r" else 0)
    deg_s = na + (extra if priority == "s" else 0)
    m = diophantine_matrix(a_aug, b_aug, deg_r, deg_s)
    x = np.linalg.solve(m, np.pad(p, (0, m.shape[0] - p.size)))
    r_poly = np.convolve(delta, x[: deg_r + 1])
    s_poly = x[deg_r + 1 :]
    t_poly = ho * float(np.sum(hc)) / b_sum
    return r_poly, s_poly, t_poly


def simulate_rst(
    a: np.ndarray,
    b: np.ndarray,
    nk: int,
    r_poly: np.ndarray,
    s_poly: np.ndarray,
    t_poly: np.ndarray,
    ref: np.ndarray,
    d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed loop of ``A y(k) = B [u + d](k - nk)`` and ``R u(k) = T ref(k) - S y(k)``.

    Parameters
    ----------
    a, b : np.ndarray
        Plant polynomials in ``q^-1`` (``a`` monic).
    nk : int
        Plant delay in samples (``nk >= 1``).
    r_poly, s_poly, t_poly : np.ndarray
        Controller polynomials (``r_poly[0] != 0``).
    ref : np.ndarray, shape (N,)
        Reference.
    d : np.ndarray, shape (N,), optional
        Load disturbance at the plant input.

    Returns
    -------
    y, u : np.ndarray, shape (N,)
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rp, sp, tp = (np.asarray(x, dtype=float) for x in (r_poly, s_poly, t_poly))
    ref = np.asarray(ref, dtype=float)
    n = ref.size
    d = np.zeros(n) if d is None else np.asarray(d, dtype=float)
    if rp[0] == 0.0:
        raise ValueError("r_poly[0] must be nonzero.")
    y, u = np.zeros(n), np.zeros(n)
    for k in range(n):
        acc = 0.0
        for i in range(1, a.size):
            if k - i >= 0:
                acc -= a[i] * y[k - i]
        for i in range(b.size):
            if k - nk - i >= 0:
                acc += b[i] * (u[k - nk - i] + d[k - nk - i])
        y[k] = acc
        acc = 0.0
        for i in range(tp.size):
            if k - i >= 0:
                acc += tp[i] * ref[k - i]
        for i in range(sp.size):
            if k - i >= 0:
                acc -= sp[i] * y[k - i]
        for i in range(1, rp.size):
            if k - i >= 0:
                acc -= rp[i] * u[k - i]
        u[k] = acc / rp[0]
    return y, u


def rst_sensitivities(
    a: np.ndarray,
    b: np.ndarray,
    nk: int,
    r_poly: np.ndarray,
    s_poly: np.ndarray,
    ts: float,
    w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Output sensitivity ``S_yp = A R / P`` and noise-to-control ``S_up = -A S / P``.

    Parameters
    ----------
    a, b, nk : plant polynomials and delay.
    r_poly, s_poly : np.ndarray
        Feedback polynomials of the RST controller.
    ts : float
        Sampling period.
    w : np.ndarray, shape (M,)
        Frequencies in rad/s.

    Returns
    -------
    s_yp, s_up : np.ndarray, shape (M,), complex
    """
    zi = np.exp(-1j * np.asarray(w, dtype=float) * ts)

    def pv(c: np.ndarray) -> np.ndarray:
        return np.polyval(np.asarray(c, dtype=float)[::-1], zi)

    p = pv(a) * pv(r_poly) + zi**nk * pv(b) * pv(s_poly)
    return pv(a) * pv(r_poly) / p, -pv(a) * pv(s_poly) / p

"""Digital PID controllers in incremental (velocity) form.

Notebook ``pid/pole_cancellation_pid.ipynb``: PID whose numerator cancels the
poles of a discrete model ``A(q^-1) y(k) = B(q^-1) u(k-1)`` and imposes a
closed-loop time constant (Dahlin's controller with ``B`` replaced by ``B(1)``).

Notebook ``pid/imc_pid.ipynb``: IMC (internal model control) PID for a
second-order-plus-dead-time model, ``e^{-theta s} ~ 1 - theta s``, mapped to the
same velocity form.

Notebook ``pid/dahlin_controller.ipynb``: Dahlin's direct-synthesis controller
for ``A y(k) = B u(k - nk)`` (first-order closed loop with the plant delay) and
two ringing-free variants, as polynomial controllers ``D_c u(k) = N_c e(k)``.

Notebook ``pid/lqr_optimal_pid.ipynb``: PID as the LQR state feedback of the
error dynamics of ``c/(s^2 + a1 s + a0)``, weights from the desired poles
(Chang-Letov), digital I-PD implementation.

Conventions: polynomials are coefficient arrays in powers of ``q^-1``
(``a = [1, a_1, ..., a_na]``, ``b = [b_0, ..., b_nb]`` acting on ``u(k-1)``), and
the controller is ``C(z) = S(z^-1) / (1 - z^-1)`` with
``Delta u(k) = s_0 e(k) + s_1 e(k-1) + s_2 e(k-2)``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "pole_cancellation_pid",
    "velocity_to_parallel",
    "parallel_to_velocity",
    "imc_pid",
    "ideal_to_velocity",
    "closed_loop_polynomial",
    "loop_frequency_response",
    "sensitivity_peaks",
    "stability_margins",
    "simulate_velocity_pid",
    "dahlin_controller",
    "simulate_polynomial_controller",
    "pid_from_poles",
    "lqr_pid_weights",
    "lqr_pid",
    "simulate_velocity_ipd",
]


def pole_cancellation_pid(a: np.ndarray, b: np.ndarray, ts: float, tau_cl: float) -> np.ndarray:
    """Velocity-form PID numerator ``S = s0 A`` with ``s0 = (1 - z_d) / B(1)``.

    Parameters
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic plant denominator ``[1, a_1, ..., a_na]`` (``na = 2`` gives a PID).
    b : np.ndarray, shape (nb + 1,)
        Plant numerator acting on ``u(k-1)``; ``B(1) = sum(b)`` must be nonzero.
    ts : float
        Sampling period.
    tau_cl : float
        Desired closed-loop time constant (same unit as ``ts``); ``z_d = exp(-ts / tau_cl)``.

    Returns
    -------
    s : np.ndarray, shape (na + 1,)
        Controller numerator ``[s_0, s_1, ..., s_na]``.
    """
    b_sum = float(np.sum(b))
    if b_sum == 0.0:
        raise ValueError("B(1) = 0: the plant numerator has no static gain.")
    if tau_cl <= 0.0:
        raise ValueError("tau_cl must be positive.")
    z_d = np.exp(-ts / tau_cl)
    return (1.0 - z_d) / b_sum * np.asarray(a, dtype=float)


def velocity_to_parallel(s: np.ndarray, ts: float) -> tuple[float, float, float]:
    """Parallel gains of a backward-difference PID from ``[s_0, s_1, s_2]``.

    ``K_d = s_2 T_s``, ``K_p = -s_1 - 2 s_2``, ``K_i = (s_0 + s_1 + s_2) / T_s``.

    Returns
    -------
    kp, ki, kd : float
    """
    s0, s1, s2 = (float(v) for v in s)
    return -s1 - 2.0 * s2, (s0 + s1 + s2) / ts, s2 * ts


def parallel_to_velocity(kp: float, ki: float, kd: float, ts: float) -> np.ndarray:
    """Velocity-form coefficients ``[s_0, s_1, s_2]`` of a backward-difference PID.

    Returns
    -------
    s : np.ndarray, shape (3,)
    """
    return np.array([kp + ki * ts + kd / ts, -kp - 2.0 * kd / ts, kd / ts])


def imc_pid(gain: float, den: np.ndarray, theta: float, tau_c: float) -> tuple[float, float, float]:
    """IMC PID (ideal form) for ``G(s) = K e^{-theta s} / (d_2 s^2 + d_1 s + d_0)``.

    With the filter ``f = 1/(tau_c s + 1)`` and ``e^{-theta s} ~ 1 - theta s``,
    ``C = q / (1 - G q) = D(s) / (K (tau_c + theta) s)`` with ``D`` normalized to
    ``D(0) = 1``, i.e. ``K_c (1 + 1/(T_i s) + T_d s)`` with

    ``T_i = d_1/d_0``, ``T_d = d_2/d_1``, ``K_c = T_i / (K (tau_c + theta))``.

    Overdamped ``(tau_1 s+1)(tau_2 s+1)``: ``T_i = tau_1 + tau_2``,
    ``T_d = tau_1 tau_2/(tau_1 + tau_2)``; underdamped ``tau^2 s^2 + 2 zeta tau s + 1``:
    ``T_i = 2 zeta tau``, ``T_d = tau/(2 zeta)``; first order ``tau s + 1``: PI, ``T_d = 0``.

    Parameters
    ----------
    gain : float
        Model gain ``K`` (numerator constant; the static gain is ``K/d_0``).
    den : np.ndarray, shape (2,) or (3,)
        Model denominator in descending powers of ``s``; ``d_0 != 0`` (no integrator).
    theta : float
        Dead time, ``theta >= 0``.
    tau_c : float
        Closed-loop time constant, ``tau_c > 0``.

    Returns
    -------
    kc, ti, td : float
        Ideal-form gain, integral time and derivative time.
    """
    den = np.asarray(den, dtype=float)
    if den.size not in (2, 3):
        raise ValueError("den must be first or second order.")
    if den[-1] == 0.0:
        raise ValueError("den(0) = 0: integrating models are not covered by this rule.")
    if theta < 0.0 or tau_c <= 0.0:
        raise ValueError("theta must be >= 0 and tau_c > 0.")
    if gain == 0.0:
        raise ValueError("gain must be nonzero.")
    d = np.r_[np.zeros(3 - den.size), den] / den[-1]
    k_static = gain / den[-1]
    ti = d[1]
    if ti <= 0.0 or d[0] < 0.0:
        raise ValueError("the model denominator must be stable (d_1/d_0 > 0 and d_2/d_0 >= 0).")
    return float(ti / (k_static * (tau_c + theta))), float(ti), float(d[0] / ti)


def ideal_to_velocity(kc: float, ti: float, td: float, ts: float) -> np.ndarray:
    """``[s_0, s_1, s_2]`` of ``K_c (1 + 1/(T_i s) + T_d s)`` (backward difference).

    ``s_0 = K_c (1 + T_s/T_i + T_d/T_s)``, ``s_1 = -K_c (1 + 2 T_d/T_s)``, ``s_2 = K_c T_d/T_s``.

    Returns
    -------
    s : np.ndarray, shape (3,)
    """
    return parallel_to_velocity(kc, kc / ti, kc * td, ts)


def closed_loop_polynomial(a: np.ndarray, b: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Characteristic polynomial ``A (1 - q^-1) + q^-1 B S`` (no cancellation).

    Returns
    -------
    p : np.ndarray, shape (max(na + 2, nb + ns + 2),)
        Coefficients in powers of ``q^-1``.
    """
    left = np.convolve(np.asarray(a, dtype=float), [1.0, -1.0])
    right = np.convolve(np.r_[0.0, np.asarray(b, dtype=float)], np.asarray(s, dtype=float))
    n = max(left.size, right.size)
    return np.pad(left, (0, n - left.size)) + np.pad(right, (0, n - right.size))


def loop_frequency_response(a: np.ndarray, b: np.ndarray, s: np.ndarray, ts: float, w: np.ndarray) -> np.ndarray:
    """Loop gain ``L = z^-1 B S / (A (1 - z^-1))`` at ``z = exp(j w ts)``.

    Parameters
    ----------
    w : np.ndarray, shape (M,)
        Angular frequencies in rad per time unit, ``0 < w <= pi / ts``.

    Returns
    -------
    L : np.ndarray, shape (M,), complex
    """
    zi = np.exp(-1j * np.asarray(w, dtype=float) * ts)

    def poly(c: np.ndarray) -> np.ndarray:
        return np.polyval(np.asarray(c, dtype=float)[::-1], zi)

    return zi * poly(b) * poly(s) / (poly(a) * (1.0 - zi))


def sensitivity_peaks(a: np.ndarray, b: np.ndarray, s: np.ndarray, ts: float, n_grid: int = 20000) -> tuple[float, float]:
    """Peaks ``M_s = max |1 / (1 + L)|`` and ``M_t = max |L / (1 + L)|`` on a frequency grid.

    Returns
    -------
    ms, mt : float
    """
    w = np.linspace(1e-6, np.pi / ts, n_grid)
    L = loop_frequency_response(a, b, s, ts, w)
    return float(np.max(np.abs(1.0 / (1.0 + L)))), float(np.max(np.abs(L / (1.0 + L))))


def _bisect_sign_change(f, lo: float, hi: float, n_iter: int = 80) -> float:
    f_lo = np.sign(f(lo))
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if np.sign(f(mid)) == f_lo:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def stability_margins(a: np.ndarray, b: np.ndarray, s: np.ndarray, ts: float, n_grid: int = 20000) -> tuple[float, float]:
    """Gain margin and phase margin [deg] of the loop ``L``.

    Phase crossovers (``Im L = 0`` with ``Re L < 0``, including the Nyquist
    frequency where ``L`` is real) and gain crossovers (``|L| = 1``) are
    bracketed on a grid and refined by bisection; the smallest margins are returned.

    Returns
    -------
    gm : float
        ``np.inf`` if the phase never reaches -180 deg.
    pm : float
        Degrees; ``np.inf`` if ``|L|`` never crosses 1.
    """
    def L_at(x: float) -> complex:
        return complex(loop_frequency_response(a, b, s, ts, np.array([x]))[0])

    w = np.linspace(1e-6, np.pi / ts, n_grid)
    L = loop_frequency_response(a, b, s, ts, w)
    gms = [1.0 / abs(L[-1])] if L[-1].real < 0 else []
    for i in np.nonzero(np.diff(np.sign(L.imag[:-1])) != 0)[0]:
        wp = _bisect_sign_change(lambda x: L_at(x).imag, w[i], w[i + 1])
        if L_at(wp).real < 0:
            gms.append(1.0 / abs(L_at(wp)))
    pms = []
    for i in np.nonzero(np.diff(np.sign(np.abs(L) - 1.0)) != 0)[0]:
        wc = _bisect_sign_change(lambda x: abs(L_at(x)) - 1.0, w[i], w[i + 1])
        pms.append(180.0 + np.degrees(np.angle(L_at(wc))))
    return (min(gms) if gms else np.inf), (min(pms) if pms else np.inf)


def simulate_velocity_pid(
    a: np.ndarray,
    b: np.ndarray,
    s: np.ndarray,
    r: np.ndarray,
    d: np.ndarray | None = None,
    c: np.ndarray | None = None,
    e: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed loop of ``A y(k) = B [u(k-1) + d(k-1)] + C e(k)`` with the velocity-form PID.

    ``u(k) = u(k-1) + sum_i s_i e_r(k-i)`` with ``e_r(k) = r(k) - y(k)``; all
    signals are zero for negative time.

    Parameters
    ----------
    a, b, s : np.ndarray
        Plant denominator, plant numerator (delay one sample) and controller numerator.
    r : np.ndarray, shape (N,)
        Reference.
    d : np.ndarray, shape (N,), optional
        Load disturbance at the plant input.
    c : np.ndarray, shape (nc + 1,), optional
        Noise polynomial (default ``[1]``).
    e : np.ndarray, shape (N,), optional
        Noise sequence (default zeros).

    Returns
    -------
    y : np.ndarray, shape (N,)
    u : np.ndarray, shape (N,)
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    s = np.asarray(s, dtype=float)
    r = np.asarray(r, dtype=float)
    n = r.size
    d = np.zeros(n) if d is None else np.asarray(d, dtype=float)
    c = np.array([1.0]) if c is None else np.asarray(c, dtype=float)
    e = np.zeros(n) if e is None else np.asarray(e, dtype=float)
    y, u, err = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        acc = 0.0
        for i in range(1, a.size):
            if k - i >= 0:
                acc -= a[i] * y[k - i]
        for i in range(b.size):
            if k - 1 - i >= 0:
                acc += b[i] * (u[k - 1 - i] + d[k - 1 - i])
        for i in range(c.size):
            if k - i >= 0:
                acc += c[i] * e[k - i]
        y[k] = acc
        err[k] = r[k] - y[k]
        du = sum(s[i] * err[k - i] for i in range(s.size) if k - i >= 0)
        u[k] = (u[k - 1] if k > 0 else 0.0) + du
    return y, u


def _poly_add(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    n = max(p.size, q.size)
    return np.pad(p, (0, n - p.size)) + np.pad(q, (0, n - q.size))


def dahlin_controller(
    a: np.ndarray,
    b: np.ndarray,
    nk: int,
    ts: float,
    tau_cl: float,
    variant: str = "exact",
) -> tuple[np.ndarray, np.ndarray]:
    """Dahlin's controller ``C = T_d / (G (1 - T_d))`` and two ringing-free variants.

    Plant ``A(q^-1) y(k) = B(q^-1) u(k - nk)``; target
    ``T_d = (1 - z_d) z^-nk / (1 - z_d z^-1)``, ``z_d = exp(-ts / tau_cl)``.
    With ``M = 1 + (1 - z_d)(q^-1 + ... + q^-(nk-1))``:

    - ``"exact"``: ``N_c = (1 - z_d) A``, ``D_c = (1 - q^-1) B M`` (closed loop exactly
      ``T_d``; controller poles at the plant zeros: ringing near ``-1``, unstable outside);
    - ``"static_b"``: ``B`` replaced by ``B(1)``, ``D_c = B(1) (1 - q^-1) M``
      (for ``nk = 1`` the pole-cancellation PID);
    - ``"keep_zeros"``: target ``T_d B / B(1)``,
      ``D_c = B(1)(1 - z_d q^-1) - (1 - z_d) q^-nk B``.

    Parameters
    ----------
    a : np.ndarray, shape (na + 1,)
        Monic plant denominator.
    b : np.ndarray, shape (nb + 1,)
        Plant numerator acting on ``u(k - nk)``; ``B(1) != 0``.
    nk : int
        Delay in samples, ``nk >= 1`` (includes the sample of the ZOH).
    ts, tau_cl : float
        Sampling period and closed-loop time constant (``tau_cl > 0``).
    variant : {"exact", "static_b", "keep_zeros"}

    Returns
    -------
    num, den : np.ndarray
        ``N_c`` and ``D_c`` in powers of ``q^-1``, for ``D_c u(k) = N_c e(k)``.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if nk < 1:
        raise ValueError("nk must be >= 1.")
    if b.size == 0 or b[0] == 0.0:
        raise ValueError("b[0] = 0: put the delay in nk, not as leading zeros of b.")
    if tau_cl <= 0.0:
        raise ValueError("tau_cl must be positive.")
    b_sum = float(np.sum(b))
    if b_sum == 0.0:
        raise ValueError("B(1) = 0: the plant numerator has no static gain.")
    z_d = np.exp(-ts / tau_cl)
    num = (1.0 - z_d) * a
    m = np.r_[1.0, (1.0 - z_d) * np.ones(nk - 1)]
    delta_m = np.convolve([1.0, -1.0], m)
    if variant == "exact":
        den = np.convolve(delta_m, b)
    elif variant == "static_b":
        den = b_sum * delta_m
    elif variant == "keep_zeros":
        den = _poly_add(b_sum * np.array([1.0, -z_d]), -(1.0 - z_d) * np.r_[np.zeros(nk), b])
    else:
        raise ValueError('variant must be "exact", "static_b" or "keep_zeros".')
    return num, den


def simulate_polynomial_controller(
    a: np.ndarray,
    b: np.ndarray,
    nk: int,
    num: np.ndarray,
    den: np.ndarray,
    r: np.ndarray,
    d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed loop of ``A y(k) = B [u + d](k - nk)`` and ``D_c u(k) = N_c (r - y)(k)``.

    Parameters
    ----------
    a, b : np.ndarray
        Plant polynomials in ``q^-1`` (``a`` monic).
    nk : int
        Plant delay in samples (``nk >= 1``).
    num, den : np.ndarray
        Controller ``N_c`` and ``D_c`` in ``q^-1`` (``den[0] != 0``).
    r : np.ndarray, shape (N,)
        Reference.
    d : np.ndarray, shape (N,), optional
        Load disturbance at the plant input.

    Returns
    -------
    y, u : np.ndarray, shape (N,)
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    r = np.asarray(r, dtype=float)
    n = r.size
    d = np.zeros(n) if d is None else np.asarray(d, dtype=float)
    y, u, e = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        acc = 0.0
        for i in range(1, a.size):
            if k - i >= 0:
                acc -= a[i] * y[k - i]
        for i in range(b.size):
            if k - nk - i >= 0:
                acc += b[i] * (u[k - nk - i] + d[k - nk - i])
        y[k] = acc
        e[k] = r[k] - y[k]
        acc = 0.0
        for i in range(num.size):
            if k - i >= 0:
                acc += num[i] * e[k - i]
        for i in range(1, den.size):
            if k - i >= 0:
                acc -= den[i] * u[k - i]
        u[k] = acc / den[0]
    return y, u


def _error_model(c: float, den: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    den = np.asarray(den, dtype=float)
    if den.size != 3 or den[0] == 0.0:
        raise ValueError("den must be [1, a1, a0] (second order).")
    a1, a0 = den[1] / den[0], den[2] / den[0]
    a_m = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -a0, -a1]])
    b_m = np.array([[0.0], [0.0], [-c / den[0]]])
    return a_m, b_m


def pid_from_poles(c: float, den: np.ndarray, poles: np.ndarray) -> tuple[float, float, float]:
    """PID gains placing the poles of ``c/(s^2 + a1 s + a0)`` under ``kp + ki/s + kd s``.

    ``s^3 + (a1 + c kd) s^2 + (a0 + c kp) s + c ki = prod(s - alpha_i)``.

    Parameters
    ----------
    c : float
        Plant numerator (``den[0] = 1`` assumed after normalization).
    den : np.ndarray, shape (3,)
        ``[1, a1, a0]``.
    poles : np.ndarray, shape (3,)
        Desired closed-loop poles (complex ones in conjugate pairs).

    Returns
    -------
    kp, ki, kd : float
    """
    den = np.asarray(den, dtype=float)
    c = c / float(den[0])
    den = den / float(den[0])
    p = np.real(np.poly(np.asarray(poles, dtype=complex)))
    return float((p[2] - den[2]) / c), float(p[3] / c), float((p[1] - den[1]) / c)


def lqr_pid_weights(c: float, den: np.ndarray, poles: np.ndarray, r: float = 1.0) -> np.ndarray:
    """Diagonal LQR weights for which the pole-placement PID is optimal (Chang-Letov).

    Error state ``x = [e, de/dt, d2e/dt2]``, input ``du/dt``, cost
    ``int x' Q x + r (du/dt)^2 dt``; with ``e_k`` the elementary symmetric
    functions of ``alpha_i^2``: ``q1 = r e_3/c^2``, ``q2 = r (e_2 - a0^2)/c^2``,
    ``q3 = r (e_1 - a1^2 + 2 a0)/c^2``. A diagonal ``Q >= 0`` exists only if
    ``q2 >= 0`` and ``q3 >= 0`` (Yu and Hwang, 2004); the values are returned
    as computed, possibly negative.

    Returns
    -------
    q : np.ndarray, shape (3,)
    """
    den = np.asarray(den, dtype=float)
    a1, a0 = den[1] / den[0], den[2] / den[0]
    c = c / den[0]
    al2 = np.asarray(poles, dtype=complex) ** 2
    if al2.size != 3:
        raise ValueError("three poles are required.")
    e1 = al2.sum()
    e2 = al2[0] * al2[1] + al2[0] * al2[2] + al2[1] * al2[2]
    e3 = np.prod(al2)
    return np.real(np.array([r * e3, r * (e2 - a0**2), r * (e1 - a1**2 + 2.0 * a0)])) / c**2


def _care_hamiltonian(a_m: np.ndarray, b_m: np.ndarray, q_m: np.ndarray, r: float) -> np.ndarray:
    n = a_m.shape[0]
    h = np.block([[a_m, -b_m @ b_m.T / r], [-q_m, -a_m.T]])
    lam, v = np.linalg.eig(h)
    v_s = v[:, lam.real < 0]
    if v_s.shape[1] != n:
        raise ValueError("the Hamiltonian has eigenvalues on the imaginary axis (no stabilizing solution).")
    p = np.real(v_s[n:] @ np.linalg.inv(v_s[:n]))
    return 0.5 * (p + p.T)


def lqr_pid(c: float, den: np.ndarray, q: np.ndarray, r: float = 1.0) -> tuple[float, float, float]:
    """LQR-optimal PID for ``c/(s^2 + a1 s + a0)`` (error-state formulation).

    Solves ``A'P + PA - P B B' P / r + Q = 0`` from the stable invariant subspace
    of the Hamiltonian and returns ``[ki, kp, kd] = -B'P/r``.

    Parameters
    ----------
    c : float
    den : np.ndarray, shape (3,)
        ``[1, a1, a0]``.
    q : np.ndarray, shape (3,) or (3, 3)
        Diagonal weights or the full positive semidefinite matrix.
    r : float, default 1
        Weight of ``(du/dt)^2``, ``r > 0``.

    Returns
    -------
    kp, ki, kd : float
    """
    if r <= 0.0:
        raise ValueError("r must be positive.")
    a_m, b_m = _error_model(c, den)
    q = np.asarray(q, dtype=float)
    q_m = np.diag(q) if q.ndim == 1 else q
    if q_m.shape != (3, 3) or np.min(np.linalg.eigvalsh(0.5 * (q_m + q_m.T))) < -1e-12 * max(1.0, np.abs(q_m).max()):
        raise ValueError("Q must be a positive semidefinite 3x3 matrix (or 3 nonnegative weights).")
    k = (b_m.T @ _care_hamiltonian(a_m, b_m, q_m, r) / r).ravel()
    return float(-k[1]), float(-k[0]), float(-k[2])


def simulate_velocity_ipd(
    a: np.ndarray,
    b: np.ndarray,
    kp: float,
    ki: float,
    kd: float,
    ts: float,
    r: np.ndarray,
    d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Digital I-PD: ``du(k) = ki ts e(k) - kp dy(k) - kd/ts d2y(k)`` on ``A y = B [u + d](k-1)``.

    Returns
    -------
    y, u : np.ndarray, shape (N,)
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    r = np.asarray(r, dtype=float)
    n = r.size
    d = np.zeros(n) if d is None else np.asarray(d, dtype=float)
    y, u = np.zeros(n), np.zeros(n)
    for k in range(n):
        acc = 0.0
        for i in range(1, a.size):
            if k - i >= 0:
                acc -= a[i] * y[k - i]
        for i in range(b.size):
            if k - 1 - i >= 0:
                acc += b[i] * (u[k - 1 - i] + d[k - 1 - i])
        y[k] = acc
        y1 = y[k - 1] if k >= 1 else 0.0
        y2 = y[k - 2] if k >= 2 else 0.0
        du = ki * ts * (r[k] - y[k]) - kp * (y[k] - y1) - kd / ts * (y[k] - 2.0 * y1 + y2)
        u[k] = (u[k - 1] if k > 0 else 0.0) + du
    return y, u

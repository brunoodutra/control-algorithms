"""Controllers ready for an embedded loop: RST form, saturation, quantization, C code.

Every linear SISO controller in this package (velocity PID, I-PD, Dahlin,
polynomial controllers) is a special case of the two-degree-of-freedom law

``R(q^-1) u(k) = T(q^-1) r(k) - S(q^-1) y(k)``,  ``R`` monic,

which a microcontroller runs as one difference equation per sample. This
module provides

* :class:`RstController`, a stateful controller with actuator saturation and
  anti-windup (the recursion is fed the *applied*, saturated input),
  constructors from the PID family and a C code generator;
* :func:`simulate_rst_loop`, the closed loop of a discrete plant
  ``A y(k) = B [u + d](k - nk)`` with that controller, ADC/DAC quantization
  and measurement noise, i.e. what the embedded loop will see.

Used by the application projects in ``projects/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "RstController",
    "quantize",
    "rst_characteristic_polynomial",
    "rst_sensitivity_peaks",
    "simulate_rst_loop",
]


def quantize(x: np.ndarray | float, step: float | None) -> np.ndarray | float:
    """Round ``x`` to the nearest multiple of ``step`` (no-op if ``step`` is None or 0)."""
    if not step:
        return x
    return np.round(np.asarray(x, dtype=float) / step) * step


@dataclass
class RstController:
    """``R(q^-1) u(k) = T(q^-1) r(k) - S(q^-1) y(k)`` with saturation and anti-windup.

    Parameters
    ----------
    r_poly : np.ndarray, shape (nr + 1,)
        ``R`` in powers of ``q^-1``; normalized so that ``r_poly[0] = 1``.
    s_poly : np.ndarray, shape (ns + 1,)
        ``S`` (feedback from the measured output).
    t_poly : np.ndarray, shape (nt + 1,)
        ``T`` (feedforward from the reference).
    u_min, u_max : float
        Actuator limits (``-inf``/``inf`` for none).
    ts : float
        Sampling period (only stored, for the C code and for reports).
    u_step : float, optional
        Actuator resolution (e.g. one PWM count in volts): the saturated
        output is rounded to a multiple of it before it is applied and stored.

    Notes
    -----
    Anti-windup: the past inputs in the recursion are the saturated ones that
    were actually applied. For ``R = 1 - q^-1`` (velocity PID, I-PD) this is
    exactly integrator clamping. For an ``R`` with other roots it keeps the
    controller state consistent with the applied input; those other roots
    must be stable, otherwise the controller itself diverges while saturated.
    """

    r_poly: np.ndarray
    s_poly: np.ndarray
    t_poly: np.ndarray
    u_min: float = -np.inf
    u_max: float = np.inf
    ts: float = 1.0
    u_step: float | None = None
    _u_past: np.ndarray = field(init=False, repr=False)
    _y_past: np.ndarray = field(init=False, repr=False)
    _r_past: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        r = np.atleast_1d(np.asarray(self.r_poly, dtype=float))
        if r.size == 0 or r[0] == 0.0:
            raise ValueError("r_poly[0] must be nonzero.")
        self.r_poly = r / r[0]
        self.s_poly = np.atleast_1d(np.asarray(self.s_poly, dtype=float)) / r[0]
        self.t_poly = np.atleast_1d(np.asarray(self.t_poly, dtype=float)) / r[0]
        if self.u_min > self.u_max:
            raise ValueError("u_min must not exceed u_max.")
        self.reset()

    # ------------------------------------------------------------------
    # Constructors from the PID family
    # ------------------------------------------------------------------
    @classmethod
    def from_velocity_pid(cls, s: np.ndarray, ts: float, u_min: float = -np.inf, u_max: float = np.inf, u_step: float | None = None
    ) -> RstController:
        """PID on the error, ``Delta u(k) = s_0 e(k) + s_1 e(k-1) + s_2 e(k-2)`` (``T = S``)."""
        s = np.asarray(s, dtype=float)
        return cls(np.array([1.0, -1.0]), s, s.copy(), u_min, u_max, ts, u_step)

    @classmethod
    def from_ipd(
        cls,
        kp: float,
        ki: float,
        kd: float,
        ts: float,
        u_min: float = -np.inf,
        u_max: float = np.inf,
        u_step: float | None = None,
    ) -> RstController:
        """I-PD, ``Delta u = ki ts e - kp Delta y - (kd/ts) Delta^2 y`` (``T = S(1) = ki ts``)."""
        s = np.array([kp + ki * ts + kd / ts, -kp - 2.0 * kd / ts, kd / ts])
        return cls(np.array([1.0, -1.0]), s, np.array([ki * ts]), u_min, u_max, ts, u_step)

    @classmethod
    def from_polynomial(
        cls,
        num: np.ndarray,
        den: np.ndarray,
        ts: float,
        u_min: float = -np.inf,
        u_max: float = np.inf,
        u_step: float | None = None,
    ) -> RstController:
        """Error-driven polynomial controller ``D_c u(k) = N_c e(k)`` (``R = D_c``, ``S = T = N_c``)."""
        num = np.asarray(num, dtype=float)
        return cls(np.asarray(den, dtype=float), num, num.copy(), u_min, u_max, ts, u_step)

    # ------------------------------------------------------------------
    # Run time
    # ------------------------------------------------------------------
    def reset(self, u0: float = 0.0, y0: float = 0.0, r0: float = 0.0) -> None:
        """Set all past values (bumpless start from a steady state ``u0, y0, r0``)."""
        self._u_past = np.full(max(self.r_poly.size - 1, 0), float(u0))
        self._y_past = np.full(max(self.s_poly.size - 1, 0), float(y0))
        self._r_past = np.full(max(self.t_poly.size - 1, 0), float(r0))

    def step(self, r: float, y: float) -> float:
        """One sample: read ``r(k)``, ``y(k)``; return the saturated ``u(k)``."""
        acc = self.t_poly[0] * r - self.s_poly[0] * y
        acc += float(self.t_poly[1:] @ self._r_past) - float(self.s_poly[1:] @ self._y_past)
        acc -= float(self.r_poly[1:] @ self._u_past)
        u = min(max(acc, self.u_min), self.u_max)
        if self.u_step:
            u = float(quantize(u, self.u_step))
        if self._u_past.size:
            self._u_past = np.r_[u, self._u_past[:-1]]
        if self._y_past.size:
            self._y_past = np.r_[y, self._y_past[:-1]]
        if self._r_past.size:
            self._r_past = np.r_[r, self._r_past[:-1]]
        return u

    # ------------------------------------------------------------------
    # Code generation
    # ------------------------------------------------------------------
    def to_c(self, name: str = "ctrl") -> str:
        """C99 source (``float`` arithmetic, no dynamic memory) of :meth:`step`.

        The generated unit defines ``<name>_reset(void)`` and
        ``float <name>_step(float r, float y)``; call ``_step`` once per
        sampling period ``ts`` with the reference and the measured output.
        """

        def arr(v: np.ndarray) -> str:
            return "{" + ", ".join(f"{x:.9e}f" for x in v) + "}"

        nr, ns, nt = self.r_poly.size - 1, self.s_poly.size - 1, self.t_poly.size - 1
        lo = "-INFINITY" if np.isinf(self.u_min) else f"{self.u_min:.9e}f"
        hi = "INFINITY" if np.isinf(self.u_max) else f"{self.u_max:.9e}f"
        lines = [
            f"/* RST controller '{name}': R u = T r - S y, Ts = {self.ts:g} s. Generated by control_algorithms.embedded. */",
            "#include <math.h>",
            "",
            f"#define {name.upper()}_NR {nr}",
            f"#define {name.upper()}_NS {ns}",
            f"#define {name.upper()}_NT {nt}",
            f"static const float {name}_R[{nr + 1}] = {arr(self.r_poly)};",
            f"static const float {name}_S[{ns + 1}] = {arr(self.s_poly)};",
            f"static const float {name}_T[{nt + 1}] = {arr(self.t_poly)};",
            f"static const float {name}_UMIN = {lo};",
            f"static const float {name}_UMAX = {hi};",
            f"static float {name}_u[{max(nr, 1)}], {name}_y[{max(ns, 1)}], {name}_r[{max(nt, 1)}];",
            "",
            f"void {name}_reset(void) {{",
            "    int i;",
            f"    for (i = 0; i < {max(nr, 1)}; i++) {name}_u[i] = 0.0f;",
            f"    for (i = 0; i < {max(ns, 1)}; i++) {name}_y[i] = 0.0f;",
            f"    for (i = 0; i < {max(nt, 1)}; i++) {name}_r[i] = 0.0f;",
            "}",
            "",
            f"float {name}_step(float r, float y) {{",
            "    int i;",
            f"    float acc = {name}_T[0] * r - {name}_S[0] * y;",
            f"    for (i = 1; i <= {name.upper()}_NT; i++) acc += {name}_T[i] * {name}_r[i - 1];",
            f"    for (i = 1; i <= {name.upper()}_NS; i++) acc -= {name}_S[i] * {name}_y[i - 1];",
            f"    for (i = 1; i <= {name.upper()}_NR; i++) acc -= {name}_R[i] * {name}_u[i - 1];",
            f"    if (acc < {name}_UMIN) acc = {name}_UMIN;",
            f"    if (acc > {name}_UMAX) acc = {name}_UMAX;",
            *([f"    acc = roundf(acc / {self.u_step:.9e}f) * {self.u_step:.9e}f;"] if self.u_step else []),
            f"    for (i = {name.upper()}_NR - 1; i > 0; i--) {name}_u[i] = {name}_u[i - 1];",
            f"    for (i = {name.upper()}_NS - 1; i > 0; i--) {name}_y[i] = {name}_y[i - 1];",
            f"    for (i = {name.upper()}_NT - 1; i > 0; i--) {name}_r[i] = {name}_r[i - 1];",
            f"    if ({name.upper()}_NR > 0) {name}_u[0] = acc;",
            f"    if ({name.upper()}_NS > 0) {name}_y[0] = y;",
            f"    if ({name.upper()}_NT > 0) {name}_r[0] = r;",
            "    return acc;",
            "}",
        ]
        return "\n".join(lines) + "\n"


def simulate_rst_loop(
    a: np.ndarray,
    b: np.ndarray,
    nk: int,
    controller: RstController,
    r: np.ndarray,
    d: np.ndarray | None = None,
    noise: np.ndarray | None = None,
    adc_step: float | None = None,
    y_range: tuple[float, float] = (-np.inf, np.inf),
) -> dict[str, np.ndarray]:
    """Closed loop ``A y(k) = B [u + d](k - nk)`` with an :class:`RstController`.

    Per sample: the plant output ``y(k)`` is computed from past inputs; the
    controller reads ``y_m(k) = quantize(clip(y(k) + noise(k), y_range), adc_step)`` and
    returns the applied ``u(k)`` (saturated, and rounded to the controller's
    ``u_step`` if set). The controller is reset (zero past) before the run.

    Parameters
    ----------
    a, b : np.ndarray
        Plant polynomials in ``q^-1`` (``a`` monic).
    nk : int
        Plant delay in samples (``nk >= 1``).
    controller : RstController
    r : np.ndarray, shape (N,)
        Reference.
    d : np.ndarray, shape (N,), optional
        Load disturbance added to the plant input.
    noise : np.ndarray, shape (N,), optional
        Measurement noise added before the ADC.
    adc_step : float, optional
        Quantization step of the measurement.
    y_range : tuple of float, default (-inf, inf)
        Range of the measurement (e.g. ``(0, 5)`` for a 0-5 V ADC input).

    Returns
    -------
    dict
        ``y`` (true output), ``y_meas`` (what the controller read) and ``u``
        (applied input), each of shape (N,).
    """
    if nk < 1:
        raise ValueError("nk must be >= 1.")
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    r = np.asarray(r, dtype=float)
    n = r.size
    d = np.zeros(n) if d is None else np.asarray(d, dtype=float)
    noise = np.zeros(n) if noise is None else np.asarray(noise, dtype=float)
    y, ym, u = np.zeros(n), np.zeros(n), np.zeros(n)
    controller.reset()
    for k in range(n):
        acc = 0.0
        for i in range(1, a.size):
            if k - i >= 0:
                acc -= a[i] * y[k - i]
        for i in range(b.size):
            if k - nk - i >= 0:
                acc += b[i] * (u[k - nk - i] + d[k - nk - i])
        y[k] = acc
        ym[k] = float(quantize(min(max(y[k] + noise[k], y_range[0]), y_range[1]), adc_step))
        u[k] = controller.step(r[k], ym[k])
    return {"y": y, "y_meas": ym, "u": u}


def rst_characteristic_polynomial(a: np.ndarray, b: np.ndarray, nk: int, controller: RstController) -> np.ndarray:
    """Closed-loop polynomial ``A R + q^-nk B S`` in powers of ``q^-1``.

    The loop is stable when all roots of ``z^n P(z^-1)`` lie inside the unit
    circle; ``np.roots(P)`` returns exactly those roots (coefficients of ``P``
    read as descending powers of ``z``).

    Returns
    -------
    p : np.ndarray, shape (n + 1,)
    """
    ar = np.convolve(np.asarray(a, dtype=float), controller.r_poly)
    bs = np.convolve(np.r_[np.zeros(nk), np.asarray(b, dtype=float)], controller.s_poly)
    n = max(ar.size, bs.size)
    return np.r_[ar, np.zeros(n - ar.size)] + np.r_[bs, np.zeros(n - bs.size)]


def rst_sensitivity_peaks(
    a: np.ndarray, b: np.ndarray, nk: int, controller: RstController, n_grid: int = 20000
) -> tuple[float, float]:
    """Peaks ``M_s = max |1/(1 + L)|`` and ``M_t = max |L/(1 + L)|``, ``L = q^-nk B S / (A R)``.

    Evaluated on ``z = e^{j w Ts}``, ``0 < w <= pi/Ts``. Meaningful only for a
    stable closed loop (check :func:`rst_characteristic_polynomial`).

    Returns
    -------
    ms, mt : float
    """
    w = np.linspace(1e-6, np.pi, n_grid)
    zi = np.exp(-1j * w)

    def ev(p: np.ndarray) -> np.ndarray:
        return np.polyval(np.asarray(p, dtype=float)[::-1], zi)

    loop = zi**nk * ev(b) * ev(controller.s_poly) / (ev(a) * ev(controller.r_poly))
    return float(np.max(np.abs(1.0 / (1.0 + loop)))), float(np.max(np.abs(loop / (1.0 + loop))))

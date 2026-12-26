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
  and measurement noise, i.e. what the embedded loop will see;
* :func:`simulate_plant_loop`, the same loop around any plant object with
  ``output()`` and ``advance(u, duration)`` (e.g. a nonlinear model stepped in
  continuous time between samples), and :class:`DifferenceEquationPlant`;
* :class:`InfusionPump`, the conversion between a weight-normalized dose and
  the rate a syringe pump accepts, with its limits and resolution.

Used by the application projects in ``projects/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "DifferenceEquationPlant",
    "InfusionPump",
    "RstController",
    "quantize",
    "rst_characteristic_polynomial",
    "rst_sensitivity_peaks",
    "simulate_plant_loop",
    "simulate_rst_loop",
]


def _c_round_half_even(name: str) -> list[str]:
    """C99 lines defining ``float <name>_round_half_even(float)``, the C form of ``np.round``.

    ``roundf`` rounds halves away from zero, ``np.round`` rounds them to the
    nearest even integer; a quantization step that divides the signal exactly
    (a pump resolution, a DAC count) makes exact halves common, so the
    generated code needs the same rule as :func:`quantize`. Only ``floorf`` is
    used, which every C library ships.
    """
    return [
        "/* Nearest integer, halves to even: the rule numpy.round and quantize() use. */",
        f"static float {name}_round_half_even(float x) {{",
        "    float f = floorf(x);",
        "    float d = x - f;",
        "    if (d < 0.5f) return f;",
        "    if (d > 0.5f) return f + 1.0f;",
        "    return (f - 2.0f * floorf(0.5f * f) == 0.0f) ? f : f + 1.0f;",
        "}",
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
    ao_poly : np.ndarray, shape (no + 1,), optional
        Anti-windup observer polynomial ``A_o`` (stable, ``ao_poly[0] != 0``).
        Default ``[1]``.

    Notes
    -----
    Anti-windup (Astrom and Wittenmark): the controller computes

    ``A_o v(k) = T r(k) - S y(k) + (A_o - R) u(k)``,  ``u(k) = sat(v(k))``,

    with ``u`` the input actually applied. Without saturation ``u = v`` and
    this is ``R u = T r - S y`` for any ``A_o``. With ``A_o = 1`` the past
    inputs in ``R u`` are simply the applied ones; for ``R = 1 - q^-1``
    (velocity PID, I-PD) that is integrator clamping. When ``R`` also holds
    filter poles, take ``A_o`` equal to that filter: the filter then keeps
    running on the measurement while the actuator is saturated, instead of
    being reset by the clipped input (with ``A_o = 1``, measurement noise is
    rectified by the clipping and the controller drifts away from the limit).
    """

    r_poly: np.ndarray
    s_poly: np.ndarray
    t_poly: np.ndarray
    u_min: float = -np.inf
    u_max: float = np.inf
    ts: float = 1.0
    u_step: float | None = None
    ao_poly: np.ndarray | None = None
    _u_past: np.ndarray = field(init=False, repr=False)
    _y_past: np.ndarray = field(init=False, repr=False)
    _r_past: np.ndarray = field(init=False, repr=False)
    _v_past: np.ndarray = field(init=False, repr=False)
    _ao_minus_r: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        r = np.atleast_1d(np.asarray(self.r_poly, dtype=float))
        if r.size == 0 or r[0] == 0.0:
            raise ValueError("r_poly[0] must be nonzero.")
        self.r_poly = r / r[0]
        self.s_poly = np.atleast_1d(np.asarray(self.s_poly, dtype=float)) / r[0]
        self.t_poly = np.atleast_1d(np.asarray(self.t_poly, dtype=float)) / r[0]
        ao = np.array([1.0]) if self.ao_poly is None else np.atleast_1d(np.asarray(self.ao_poly, dtype=float))
        if ao.size == 0 or ao[0] == 0.0:
            raise ValueError("ao_poly[0] must be nonzero.")
        self.ao_poly = ao / ao[0]
        n = max(self.r_poly.size, self.ao_poly.size)
        self._ao_minus_r = np.r_[self.ao_poly, np.zeros(n - self.ao_poly.size)] - np.r_[self.r_poly, np.zeros(n - self.r_poly.size)]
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
        self._u_past = np.full(max(self._ao_minus_r.size - 1, 0), float(u0))
        self._v_past = np.full(max(self.ao_poly.size - 1, 0), float(u0))
        self._y_past = np.full(max(self.s_poly.size - 1, 0), float(y0))
        self._r_past = np.full(max(self.t_poly.size - 1, 0), float(r0))

    def step(self, r: float, y: float) -> float:
        """One sample: read ``r(k)``, ``y(k)``; return the saturated ``u(k)``."""
        acc = self.t_poly[0] * r - self.s_poly[0] * y
        acc += float(self.t_poly[1:] @ self._r_past) - float(self.s_poly[1:] @ self._y_past)
        acc += float(self._ao_minus_r[1:] @ self._u_past) - float(self.ao_poly[1:] @ self._v_past)
        v = acc
        u = min(max(v, self.u_min), self.u_max)
        if self.u_step:
            u = float(quantize(u, self.u_step))
        if self._u_past.size:
            self._u_past = np.r_[u, self._u_past[:-1]]
        if self._v_past.size:
            self._v_past = np.r_[v, self._v_past[:-1]]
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

        nr, ns, nt = self._ao_minus_r.size - 1, self.s_poly.size - 1, self.t_poly.size - 1
        no = self.ao_poly.size - 1
        lo = "-INFINITY" if np.isinf(self.u_min) else f"{self.u_min:.9e}f"
        hi = "INFINITY" if np.isinf(self.u_max) else f"{self.u_max:.9e}f"
        lines = [
            f"/* RST controller '{name}': Ao v = T r - S y + (Ao - R) u, u = sat(v), Ts = {self.ts:g} s."
            " Generated by control_algorithms.embedded. */",
            "#include <math.h>",
            "",
            *(_c_round_half_even(name) + [""] if self.u_step else []),
            f"#define {name.upper()}_NR {nr}",
            f"#define {name.upper()}_NS {ns}",
            f"#define {name.upper()}_NT {nt}",
            f"#define {name.upper()}_NO {no}",
            f"static const float {name}_AMR[{nr + 1}] = {arr(self._ao_minus_r)};  /* Ao - R */",
            f"static const float {name}_AO[{no + 1}] = {arr(self.ao_poly)};",
            f"static const float {name}_S[{ns + 1}] = {arr(self.s_poly)};",
            f"static const float {name}_T[{nt + 1}] = {arr(self.t_poly)};",
            f"static const float {name}_UMIN = {lo};",
            f"static const float {name}_UMAX = {hi};",
            f"static float {name}_u[{max(nr, 1)}], {name}_v[{max(no, 1)}], {name}_y[{max(ns, 1)}], {name}_r[{max(nt, 1)}];",
            "",
            f"void {name}_reset(void) {{",
            "    int i;",
            f"    for (i = 0; i < {max(nr, 1)}; i++) {name}_u[i] = 0.0f;",
            f"    for (i = 0; i < {max(no, 1)}; i++) {name}_v[i] = 0.0f;",
            f"    for (i = 0; i < {max(ns, 1)}; i++) {name}_y[i] = 0.0f;",
            f"    for (i = 0; i < {max(nt, 1)}; i++) {name}_r[i] = 0.0f;",
            "}",
            "",
            f"float {name}_step(float r, float y) {{",
            "    int i;",
            "    float v;",
            f"    float acc = {name}_T[0] * r - {name}_S[0] * y;",
            f"    for (i = 1; i <= {name.upper()}_NT; i++) acc += {name}_T[i] * {name}_r[i - 1];",
            f"    for (i = 1; i <= {name.upper()}_NS; i++) acc -= {name}_S[i] * {name}_y[i - 1];",
            f"    for (i = 1; i <= {name.upper()}_NR; i++) acc += {name}_AMR[i] * {name}_u[i - 1];",
            f"    for (i = 1; i <= {name.upper()}_NO; i++) acc -= {name}_AO[i] * {name}_v[i - 1];",
            "    v = acc;",
            f"    if (acc < {name}_UMIN) acc = {name}_UMIN;",
            f"    if (acc > {name}_UMAX) acc = {name}_UMAX;",
            *(
                [f"    acc = {name}_round_half_even(acc / {self.u_step:.9e}f) * {self.u_step:.9e}f;"]
                if self.u_step
                else []
            ),
            f"    for (i = {name.upper()}_NR - 1; i > 0; i--) {name}_u[i] = {name}_u[i - 1];",
            f"    for (i = {name.upper()}_NS - 1; i > 0; i--) {name}_y[i] = {name}_y[i - 1];",
            f"    for (i = {name.upper()}_NO - 1; i > 0; i--) {name}_v[i] = {name}_v[i - 1];",
            f"    for (i = {name.upper()}_NT - 1; i > 0; i--) {name}_r[i] = {name}_r[i - 1];",
            f"    if ({name.upper()}_NR > 0) {name}_u[0] = acc;",
            f"    if ({name.upper()}_NO > 0) {name}_v[0] = v;",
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


class DifferenceEquationPlant:
    """``A y(k) = B u(k - nk)`` as a stateful plant with ``output()`` and ``advance(u)``.

    ``advance`` applies ``u(k)`` and moves to sample ``k + 1`` (``duration`` is
    ignored: one call is one sample). Zero initial conditions.
    """

    def __init__(self, a: np.ndarray, b: np.ndarray, nk: int = 1) -> None:
        if nk < 1:
            raise ValueError("nk must be >= 1.")
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.nk = nk
        self._y = np.zeros(self.a.size - 1)
        self._u = np.zeros(self.b.size + nk - 1)
        self._y_now = 0.0

    def output(self) -> float:
        return self._y_now

    def advance(self, u: float, duration: float = 0.0) -> None:
        self._u = np.r_[float(u), self._u[:-1]] if self._u.size else self._u
        if self._y.size:
            self._y = np.r_[self._y_now, self._y[:-1]]
        y = -float(self.a[1:] @ self._y) + float(self.b @ self._u[self.nk - 1 : self.nk - 1 + self.b.size])
        self._y_now = y


def simulate_plant_loop(
    plant: object,
    controller: RstController,
    r: np.ndarray,
    ts: float,
    d: np.ndarray | None = None,
    noise: np.ndarray | None = None,
    adc_step: float | None = None,
    y_range: tuple[float, float] = (-np.inf, np.inf),
    u0: float = 0.0,
) -> dict[str, np.ndarray]:
    """Sampled loop around a plant object (``output() -> y``, ``advance(u, duration)``).

    Per sample: read ``y(k) = plant.output()``, measure it like
    :func:`simulate_rst_loop`, compute ``u(k)``, then ``plant.advance(u(k) + d(k), ts)``.
    The controller starts in steady state at the first measurement
    (``reset(u0, y_m(0), y_m(0))``): no error is assumed before ``k = 0``.

    Parameters
    ----------
    plant : object
        Provides ``output()`` and ``advance(u, duration)``; it is not reset here.
    controller : RstController
    r : np.ndarray, shape (N,)
    ts : float
        Sampling period passed to ``advance``.
    d, noise, adc_step, y_range
        As in :func:`simulate_rst_loop` (``d`` is added to the applied input).
    u0 : float, default 0
        Input before ``k = 0``.

    Returns
    -------
    dict
        ``y``, ``y_meas`` and ``u`` (applied), each of shape (N,).
    """
    r = np.asarray(r, dtype=float)
    n = r.size
    d = np.zeros(n) if d is None else np.asarray(d, dtype=float)
    noise = np.zeros(n) if noise is None else np.asarray(noise, dtype=float)
    y, ym, u = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(n):
        y[k] = plant.output()  # type: ignore[attr-defined]
        ym[k] = float(quantize(min(max(y[k] + noise[k], y_range[0]), y_range[1]), adc_step))
        if k == 0:
            controller.reset(u0, ym[0], ym[0])
        u[k] = controller.step(r[k], ym[k])
        plant.advance(u[k] + d[k], ts)  # type: ignore[attr-defined]
    return {"y": y, "y_meas": ym, "u": u}


@dataclass
class InfusionPump:
    """Syringe pump commanded in ml/h, controller output in ug/kg/min.

    ``rate [ml/h] = dose [ug/kg/min] * weight [kg] * 60 / (1000 * concentration [mg/ml])``.

    Parameters
    ----------
    weight_kg : float
        Patient weight.
    concentration_mg_ml : float, default 10
        Drug concentration in the syringe (propofol 1 % = 10 mg/ml).
    max_rate_ml_h : float, default 1200
        Highest rate the pump accepts (an assumption; check the pump manual).
    resolution_ml_h : float, default 0.1
        Rate resolution of the pump command (an assumption).
    """

    weight_kg: float
    concentration_mg_ml: float = 10.0
    max_rate_ml_h: float = 1200.0
    resolution_ml_h: float = 0.1

    def __post_init__(self) -> None:
        if min(self.weight_kg, self.concentration_mg_ml, self.max_rate_ml_h) <= 0.0 or self.resolution_ml_h < 0.0:
            raise ValueError("weight, concentration and maximum rate must be positive.")

    @property
    def ml_h_per_dose(self) -> float:
        """ml/h delivered per ug/kg/min."""
        return self.weight_kg * 60.0 / (1000.0 * self.concentration_mg_ml)

    def dose_to_rate(self, dose: float) -> float:
        """Pump command [ml/h] for a dose [ug/kg/min]: clipped to ``[0, max]`` and rounded to the resolution."""
        rate = min(max(dose * self.ml_h_per_dose, 0.0), self.max_rate_ml_h)
        return float(quantize(rate, self.resolution_ml_h))

    def rate_to_dose(self, rate: float) -> float:
        """Dose [ug/kg/min] delivered by a rate [ml/h]."""
        return float(rate / self.ml_h_per_dose)

    @property
    def dose_limits(self) -> tuple[float, float]:
        """``(0, u_max)`` in ug/kg/min."""
        return 0.0, self.rate_to_dose(self.max_rate_ml_h)

    @property
    def dose_step(self) -> float:
        """Dose resolution [ug/kg/min] for this patient."""
        return self.rate_to_dose(self.resolution_ml_h)

    def to_c(self, name: str = "pump") -> str:
        """C99 function ``float <name>_rate_ml_h(float dose)`` implementing :meth:`dose_to_rate`."""
        res = self.resolution_ml_h
        lines = [
            f"/* Dose [ug/kg/min] -> syringe pump rate [ml/h]: weight {self.weight_kg:g} kg,"
            f" {self.concentration_mg_ml:g} mg/ml, max {self.max_rate_ml_h:g} ml/h, step {res:g} ml/h. */",
            "#include <math.h>",
            *(_c_round_half_even(name) if res else []),
            f"float {name}_rate_ml_h(float dose) {{",
            f"    float rate = dose * {self.ml_h_per_dose:.9e}f;",
            "    if (rate < 0.0f) rate = 0.0f;",
            f"    if (rate > {self.max_rate_ml_h:.9e}f) rate = {self.max_rate_ml_h:.9e}f;",
            *([f"    rate = {name}_round_half_even(rate / {res:.9e}f) * {res:.9e}f;"] if res else []),
            "    return rate;",
            "}",
        ]
        return "\n".join(lines) + "\n"

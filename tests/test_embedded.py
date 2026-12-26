"""Tests for control_algorithms.embedded (RST controller, saturation, loop simulation)."""

from __future__ import annotations

import numpy as np
import pytest

from control_algorithms import embedded, pid
from control_algorithms.plants import underdamped_second_order_plant
from control_algorithms.utils.signals import step_sequence

TOL = 1e-12


def _plant() -> tuple[np.ndarray, np.ndarray, float]:
    p = underdamped_second_order_plant().discretize(0.05)
    return np.asarray(p.a), np.asarray(p.b), p.ts


def _r_d(n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    r = step_sequence(n, [(0, 1.0), (150, 0.4)])
    d = np.zeros(n)
    d[220:] = -0.3
    return r, d


def test_velocity_pid_matches_library() -> None:
    a, b, ts = _plant()
    s = pid.pole_cancellation_pid(a, b, ts, 0.5)
    r, d = _r_d()
    y_ref, u_ref = pid.simulate_velocity_pid(a, b, s, r, d)
    out = embedded.simulate_rst_loop(a, b, 1, embedded.RstController.from_velocity_pid(s, ts), r, d)
    assert np.max(np.abs(out["y"] - y_ref)) < TOL
    assert np.max(np.abs(out["u"] - u_ref)) < TOL


def test_ipd_matches_library() -> None:
    a, b, ts = _plant()
    kp, ki, kd = 2.0, 3.0, 0.1
    r, d = _r_d()
    y_ref, u_ref = pid.simulate_velocity_ipd(a, b, kp, ki, kd, ts, r, d)
    out = embedded.simulate_rst_loop(a, b, 1, embedded.RstController.from_ipd(kp, ki, kd, ts), r, d)
    assert np.max(np.abs(out["y"] - y_ref)) < TOL
    assert np.max(np.abs(out["u"] - u_ref)) < TOL


@pytest.mark.parametrize("variant", ["exact", "static_b", "keep_zeros"])
def test_polynomial_matches_library(variant: str) -> None:
    a, b, ts = _plant()
    num, den = pid.dahlin_controller(a, b, 1, ts, 0.4, variant=variant)
    r, d = _r_d()
    y_ref, u_ref = pid.simulate_polynomial_controller(a, b, 1, num, den, r, d)
    ctrl = embedded.RstController.from_polynomial(num, den, ts)
    out = embedded.simulate_rst_loop(a, b, 1, ctrl, r, d)
    assert np.max(np.abs(out["y"] - y_ref)) < 1e-9
    assert np.max(np.abs(out["u"] - u_ref)) < 1e-9


def test_saturation_and_antiwindup() -> None:
    # Classic windup case: PI on a first-order plant, actuator limited to half of the free peak.
    a, b, s = np.array([1.0, -0.95]), np.array([0.05]), np.array([3.0, -2.8])
    r, u_max = np.ones(300), 1.5
    ctrl = embedded.RstController.from_velocity_pid(s, 0.05, u_min=0.0, u_max=u_max)
    out = embedded.simulate_rst_loop(a, b, 1, ctrl, r)
    assert np.all(out["u"] <= u_max + TOL) and np.all(out["u"] >= -TOL)
    assert abs(out["y"][-1] - 1.0) < 1e-9
    # Without anti-windup: the integrator keeps the unsaturated value and only the output is clipped.
    y_w, u_w = np.zeros(r.size), np.zeros(r.size)
    u_int, e_prev = 0.0, 0.0
    for k in range(r.size):
        y_w[k] = 0.95 * (y_w[k - 1] if k else 0.0) + 0.05 * (u_w[k - 1] if k else 0.0)
        e = r[k] - y_w[k]
        u_int += s[0] * e + s[1] * e_prev
        e_prev = e
        u_w[k] = min(max(u_int, 0.0), u_max)
    assert np.max(out["y"]) < 1.0 + 1e-9  # no overshoot with clamping
    assert np.max(y_w) > 1.1  # windup overshoot without it


def test_quantization() -> None:
    a, b, ts = _plant()
    s = pid.pole_cancellation_pid(a, b, ts, 0.5)
    ctrl = embedded.RstController.from_velocity_pid(s, ts, 0.0, 5.0, u_step=5.0 / 255)
    out = embedded.simulate_rst_loop(a, b, 1, ctrl, np.ones(200), adc_step=0.01)
    assert np.allclose(out["u"] / (5.0 / 255), np.round(out["u"] / (5.0 / 255)))
    assert np.allclose(out["y_meas"] / 0.01, np.round(out["y_meas"] / 0.01))


def test_normalizes_r0_and_rejects_bad_input() -> None:
    c = embedded.RstController(np.array([2.0, -2.0]), np.array([1.0]), np.array([1.0]))
    assert c.r_poly[0] == 1.0 and c.s_poly[0] == 0.5
    with pytest.raises(ValueError):
        embedded.RstController(np.array([0.0, 1.0]), np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        embedded.RstController(np.array([1.0]), np.array([1.0]), np.array([1.0]), u_min=1.0, u_max=0.0)
    with pytest.raises(ValueError):
        embedded.simulate_rst_loop(np.array([1.0, -0.5]), np.array([1.0]), 0, c, np.ones(5))


def test_c_code_contains_coefficients() -> None:
    ctrl = embedded.RstController.from_ipd(1.0, 2.0, 0.1, 0.05, 0.0, 5.0, u_step=5.0 / 255)
    src = ctrl.to_c("rc")
    assert "float rc_step(float r, float y)" in src and "void rc_reset(void)" in src
    assert f"{ctrl.s_poly[0]:.9e}f" in src and "rc_round_half_even(acc /" in src


def test_robustness_helpers_match_pid_module() -> None:
    a, b, ts = _plant()
    s = pid.pole_cancellation_pid(a, b, ts, 0.5)
    ctrl = embedded.RstController.from_velocity_pid(s, ts)
    ms, mt = embedded.rst_sensitivity_peaks(a, b, 1, ctrl)
    ms_ref, mt_ref = pid.sensitivity_peaks(a, b, s, ts)
    assert abs(ms - ms_ref) < 1e-6 and abs(mt - mt_ref) < 1e-6
    p = embedded.rst_characteristic_polynomial(a, b, 1, ctrl)
    p_ref = pid.closed_loop_polynomial(a, b, s)
    n = max(p.size, p_ref.size)
    assert np.allclose(np.r_[p, np.zeros(n - p.size)], np.r_[p_ref, np.zeros(n - p_ref.size)], atol=1e-12)
    assert np.all(np.abs(np.roots(p)) < 1.0)


def test_measurement_range() -> None:
    a, b = np.array([1.0, -0.5]), np.array([1.0])
    ctrl = embedded.RstController(np.array([1.0]), np.array([0.0]), np.array([1.0]))
    out = embedded.simulate_rst_loop(a, b, 1, ctrl, -np.ones(20), y_range=(0.0, 5.0))
    assert np.all(out["y"][1:] < 0.0) and np.all(out["y_meas"] == 0.0)


def test_plant_loop_matches_rst_loop() -> None:
    a, b, ts = _plant()
    s = pid.pole_cancellation_pid(a, b, ts, 0.5)
    r, d = _r_d()
    noise = np.random.default_rng(3).normal(0.0, 0.01, r.size)
    ctrl = embedded.RstController.from_velocity_pid(s, ts, -2.0, 3.0)
    ref = embedded.simulate_rst_loop(a, b, 1, ctrl, r, d, noise, adc_step=0.01)
    out = embedded.simulate_plant_loop(embedded.DifferenceEquationPlant(a, b, 1), ctrl, r, ts, d, noise, adc_step=0.01)
    for key in ("y", "y_meas", "u"):
        assert np.max(np.abs(out[key] - ref[key])) < TOL


def test_infusion_pump_conversion() -> None:
    pump = embedded.InfusionPump(weight_kg=25.0, concentration_mg_ml=10.0, max_rate_ml_h=1200.0, resolution_ml_h=0.1)
    # 200 ug/kg/min * 25 kg = 5 mg/min = 300 mg/h = 30 ml/h at 10 mg/ml.
    assert abs(pump.dose_to_rate(200.0) - 30.0) < 1e-9
    assert pump.dose_to_rate(-5.0) == 0.0
    assert pump.dose_to_rate(1e9) == 1200.0
    assert abs(pump.rate_to_dose(30.0) - 200.0) < 1e-9
    lo, hi = pump.dose_limits
    assert lo == 0.0 and abs(hi - 8000.0) < 1e-9
    assert abs(pump.dose_step - 0.1 / 0.15) < 1e-12
    assert "float pump_rate_ml_h(float dose)" in pump.to_c()
    with pytest.raises(ValueError):
        embedded.InfusionPump(weight_kg=0.0)


def _filtered_pid(ao: bool) -> embedded.RstController:
    f = np.convolve([1.0, -0.7], [1.0, -0.7])
    s = 0.09 * np.array([7.0, -13.5, 6.52])
    return embedded.RstController(np.convolve([1.0, -1.0], f), s, s.copy(), 0.0, np.inf, ao_poly=f if ao else None)


def test_observer_polynomial_is_inactive_without_saturation() -> None:
    a, b, _ = _plant()
    r, d = _r_d()
    outs = []
    for ao in (False, True):
        ctrl = _filtered_pid(ao)
        ctrl.u_min = -np.inf
        outs.append(embedded.simulate_rst_loop(a, b, 1, ctrl, r, d=d)["u"])
    assert np.max(np.abs(outs[0] - outs[1])) < 1e-9


def test_observer_polynomial_keeps_noisy_saturation() -> None:
    # Error held negative, noisy measurement: the input should stay at its lower limit.
    noise = np.random.default_rng(0).normal(0.0, 2.0, 400)
    u = {}
    for ao in (False, True):
        ctrl = _filtered_pid(ao)
        ctrl.reset(0.0, 80.0, 50.0)
        u[ao] = np.array([ctrl.step(50.0, 80.0 + n) for n in noise])
    # A_o = 1: the clipped filter state rectifies the noise and u drifts up; A_o = filter: it stays near 0.
    assert np.mean(u[True]) < 0.2 * np.mean(u[False])
    src = _filtered_pid(True).to_c("f")
    assert "f_AO[3]" in src and "f_v[" in src

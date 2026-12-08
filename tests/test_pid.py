"""Tests for control_algorithms.pid (replicating Section 6 of pid/pole_cancellation_pid.ipynb)."""

from __future__ import annotations

import warnings

import control as ct
import numpy as np
import pytest

from control_algorithms import pid
from control_algorithms.plants import integrating_servo_plant, underdamped_second_order_plant
from control_algorithms.utils.signals import step_sequence

TOL = 1e-10


def _stable() -> tuple[np.ndarray, np.ndarray, float]:
    p = underdamped_second_order_plant().discretize(0.05)
    return np.asarray(p.a), np.asarray(p.b), p.ts


def _servo() -> tuple[np.ndarray, np.ndarray, float]:
    p = integrating_servo_plant()
    return np.asarray(p.a), np.asarray(p.b), p.ts


CASES = [(_stable, 0.689), (_stable, 0.345), (_stable, 0.086), (_servo, 0.4)]


@pytest.mark.parametrize(("plant", "tau"), CASES)
def test_controller_zeros_cancel_plant_poles(plant, tau: float) -> None:
    a, b, ts = plant()
    s = pid.pole_cancellation_pid(a, b, ts, tau)
    assert np.max(np.abs(np.sort(np.roots(s).real) - np.sort(np.roots(a).real))) < TOL
    assert s[0] == pytest.approx((1 - np.exp(-ts / tau)) / b.sum(), abs=1e-14)


@pytest.mark.parametrize(("plant", "tau"), CASES)
def test_parallel_gains_round_trip(plant, tau: float) -> None:
    a, b, ts = plant()
    s = pid.pole_cancellation_pid(a, b, ts, tau)
    np.testing.assert_allclose(pid.parallel_to_velocity(*pid.velocity_to_parallel(s, ts), ts), s, atol=TOL)


def test_integrating_plant_loses_integral_action_and_keeps_load_offset() -> None:
    a, b, ts = _servo()
    s = pid.pole_cancellation_pid(a, b, ts, 0.4)
    assert abs(pid.velocity_to_parallel(s, ts)[1]) < 1e-12
    r = step_sequence(4000, [(0, 1.0)])
    y, _ = pid.simulate_velocity_pid(a, b, s, r, d=step_sequence(4000, [(100, 1.0)]))
    p2 = -(1.0 + a[1])
    assert abs(y[-1] - 1.0 - 1.0 / (s[0] * (1.0 - p2))) < TOL


def test_reduced_poles_near_target_and_step_tracking() -> None:
    a, b, ts = _stable()
    s = pid.pole_cancellation_pid(a, b, ts, 1.378)
    dominant = np.max(np.roots([1.0, s[0] * b[0] - 1.0, s[0] * b[1]]).real)
    assert abs(dominant - np.exp(-ts / 1.378)) < 1e-3
    y, u = pid.simulate_velocity_pid(a, b, s, step_sequence(400, [(1, 1.0)]))
    assert abs(y[-1] - 1.0) < 1e-6
    assert abs(u[-1] - a.sum() / b.sum()) < 1e-6


@pytest.mark.parametrize(("plant", "tau"), [(_stable, 0.689), (_stable, 0.086), (_servo, 0.4)])
def test_against_python_control(plant, tau: float) -> None:
    warnings.filterwarnings("ignore", category=UserWarning, module="control")
    a, b, ts = plant()
    s = pid.pole_cancellation_pid(a, b, ts, tau)
    G = ct.tf(list(b), list(a), ts)
    C = ct.tf(list(s), [1.0, -1.0, 0.0], ts)
    T = ct.feedback(C * G, 1)
    poles_np = np.sort_complex(np.roots(pid.closed_loop_polynomial(a, b, s)))
    assert np.max(np.abs(np.sort_complex(ct.poles(T)) - poles_np)) < 1e-8
    r = step_sequence(300, [(3, 1.0)])
    _, y_ct = ct.forced_response(T, T=np.arange(300) * ts, U=r)
    y_np, _ = pid.simulate_velocity_pid(a, b, s, r)
    assert np.max(np.abs(y_ct - y_np)) < 1e-8
    # start above w = 0, where 1 - exp(-j w ts) loses digits to cancellation
    w_cmp = np.linspace(1e-3 / ts, np.pi / ts, 20000)
    L_cmp = ct.frequency_response(C * G, w_cmp).complex.ravel()
    np.testing.assert_allclose(pid.loop_frequency_response(a, b, s, ts, w_cmp), L_cmp, rtol=1e-9)
    w = np.linspace(1e-6, np.pi / ts, 20000)
    L_ct = ct.frequency_response(C * G, w).complex.ravel()
    ms, mt = pid.sensitivity_peaks(a, b, s, ts)
    assert ms == pytest.approx(np.max(np.abs(1 / (1 + L_ct))), abs=1e-10)
    assert mt == pytest.approx(np.max(np.abs(L_ct / (1 + L_ct))), abs=1e-10)
    gm, pm = pid.stability_margins(a, b, s, ts)
    assert pm == pytest.approx(ct.stability_margins(C * G)[1], abs=1e-6)
    assert abs(np.max(np.abs(ct.poles(ct.feedback(gm * C * G, 1)))) - 1.0) < 1e-8
    assert gm >= ms / (ms - 1.0) - 1e-9
    assert pm >= np.degrees(2 * np.arcsin(1 / (2 * ms))) - 1e-6


def test_noise_polynomial_enters_plant_equation() -> None:
    a, b, ts = _stable()
    s = np.zeros(3)  # open loop
    e = np.random.default_rng(0).standard_normal(50)
    y, _ = pid.simulate_velocity_pid(a, b, s, np.zeros(50), c=[1.0, 0.5], e=e)
    from scipy.signal import lfilter

    np.testing.assert_allclose(y, lfilter([1.0, 0.5], a, e), atol=1e-12)


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        pid.pole_cancellation_pid([1.0, -0.5], [1.0, -1.0], 1.0, 1.0)
    with pytest.raises(ValueError):
        pid.pole_cancellation_pid([1.0, -0.5], [1.0], 1.0, 0.0)

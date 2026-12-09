"""Tests for control_algorithms.pid (Section 6 of pid/pole_cancellation_pid.ipynb and pid/imc_pid.ipynb)."""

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


# ---------------------------------------------------------------------------
# IMC-PID (pid/imc_pid.ipynb)
# ---------------------------------------------------------------------------
SOPDT = (0.8333, np.array([0.36066, 1.32678, 1.0]), 0.12745)   # K, D(s), theta of the Section 4 fit


@pytest.mark.parametrize("tau_c", [0.06, 0.12745, 0.76, 3.0])
def test_imc_pid_is_q_over_one_minus_gq(tau_c: float) -> None:
    k, den, theta = SOPDT
    kc, ti, td = pid.imc_pid(k, den, theta, tau_c)
    jw = 1j * np.logspace(-3, 3, 300)
    g_taylor = k * (1 - theta * jw) / np.polyval(den, jw)
    q = np.polyval(den, jw) / (k * (tau_c * jw + 1))
    c_pid = kc * (1 + 1 / (ti * jw) + td * jw)
    assert np.max(np.abs(q / (1 - g_taylor * q) - c_pid) / np.abs(c_pid)) < 1e-9
    np.testing.assert_allclose(np.array([kc * td, kc, kc / ti]) * k * (tau_c + theta), den, atol=TOL)


def test_imc_pid_textbook_rows() -> None:
    tau1, tau2, k, theta, tau_c = 2.0, 0.5, 1.5, 0.3, 0.6
    kc, ti, td = pid.imc_pid(k, np.polymul([tau1, 1], [tau2, 1]), theta, tau_c)
    np.testing.assert_allclose([kc, ti, td], [(tau1 + tau2) / (k * (tau_c + theta)), tau1 + tau2, tau1 * tau2 / (tau1 + tau2)])
    tau, zeta = 0.5, 0.3
    kc, ti, td = pid.imc_pid(k, [tau**2, 2 * zeta * tau, 1.0], theta, tau_c)
    np.testing.assert_allclose([kc, ti, td], [2 * zeta * tau / (k * (tau_c + theta)), 2 * zeta * tau, tau / (2 * zeta)])
    kc, ti, td = pid.imc_pid(k, [tau1, 1.0], theta, tau_c)                    # first order -> PI
    np.testing.assert_allclose([kc, ti, td], [tau1 / (k * (tau_c + theta)), tau1, 0.0])
    # scaling of numerator and denominator does not matter (static gain k)
    np.testing.assert_allclose(pid.imc_pid(4 * k, [4.0, 1.2, 4.0], theta, tau_c),
                               pid.imc_pid(k, [1.0, 0.3, 1.0], theta, tau_c))


def test_imc_pid_without_delay_gives_first_order_closed_loop() -> None:
    k, den, _ = SOPDT
    tau_c = 0.5
    kc, ti, td = pid.imc_pid(k, den, 0.0, tau_c)
    t_cl = ct.feedback(ct.tf([kc * td, kc, kc / ti], [1, 0]) * ct.tf([k], den), 1)
    jw = 1j * np.logspace(-3, 3, 200)
    assert np.max(np.abs(t_cl(jw) - 1 / (tau_c * jw + 1))) < 1e-9


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.0])
def test_imc_pid_digital_margins_approach_closed_form(ratio: float) -> None:
    from control_algorithms.plants import ContinuousTransferFunction

    k, den, theta = SOPDT
    tau_c = ratio * theta
    gm_9 = np.pi * (tau_c + theta) / (2 * theta)
    pm_9 = 90 - np.degrees(theta / (tau_c + theta))
    errors = []
    for ts in (0.02, 0.002):
        m = ContinuousTransferFunction([k], den, theta).discretize(ts)
        b = np.r_[np.zeros(m.nk - 1), m.b]
        s = pid.ideal_to_velocity(*pid.imc_pid(k, den, theta, tau_c), ts)
        gm, pm = pid.stability_margins(m.a, b, s, ts, n_grid=100000)
        errors.append((abs(gm - gm_9) / gm_9, abs(pm - pm_9) / pm_9))
    assert errors[1][0] < errors[0][0] and errors[1][1] < errors[0][1]
    assert errors[1][0] < 0.05 and errors[1][1] < 0.05


def test_ideal_to_velocity_matches_parallel_map() -> None:
    kc, ti, td, ts = 1.7931, 1.3268, 0.2718, 0.02
    s = pid.ideal_to_velocity(kc, ti, td, ts)
    np.testing.assert_allclose(s, [kc * (1 + ts / ti + td / ts), -kc * (1 + 2 * td / ts), kc * td / ts])
    np.testing.assert_allclose(pid.velocity_to_parallel(s, ts), (kc, kc / ti, kc * td))


def test_imc_pid_validation() -> None:
    k, den, theta = SOPDT
    with pytest.raises(ValueError):
        pid.imc_pid(k, [1.0, 1.0, 0.0], theta, 1.0)          # integrating
    with pytest.raises(ValueError):
        pid.imc_pid(k, [1.0, -1.0, 1.0], theta, 1.0)         # unstable
    with pytest.raises(ValueError):
        pid.imc_pid(k, [-1.0, 1.0, 1.0], theta, 1.0)         # real root in the right half plane
    with pytest.raises(ValueError):
        pid.imc_pid(k, den, theta, 0.0)
    with pytest.raises(ValueError):
        pid.imc_pid(k, den, -0.1, 1.0)
    with pytest.raises(ValueError):
        pid.imc_pid(0.0, den, theta, 1.0)
    with pytest.raises(ValueError):
        pid.imc_pid(k, [1.0, 2.0, 3.0, 1.0], theta, 1.0)


# ---------------------------------------------------------------------------
# Dahlin's controller (pid/dahlin_controller.ipynb)
# ---------------------------------------------------------------------------
def _delayed() -> tuple[np.ndarray, np.ndarray, int, float]:
    from control_algorithms.plants import ContinuousTransferFunction

    base = underdamped_second_order_plant()
    p = ContinuousTransferFunction(base.num, base.den, delay=0.2).discretize(0.05)
    return np.asarray(p.a), np.asarray(p.b), p.nk, p.ts


def _first_order_target(r: np.ndarray, nk: int, z_d: float, b: np.ndarray | None = None) -> np.ndarray:
    shape = np.array([1.0]) if b is None else b / b.sum()
    y = np.zeros(r.size)
    for k in range(1, r.size):
        y[k] = z_d * y[k - 1] + (1 - z_d) * sum(shape[i] * r[k - nk - i] for i in range(shape.size) if k - nk - i >= 0)
    return y


@pytest.mark.parametrize("tau", [0.2, 0.689, 2.0])
def test_dahlin_exact_and_keep_zeros_closed_loops(tau: float) -> None:
    a, b, nk, ts = _delayed()
    z_d = np.exp(-ts / tau)
    r = step_sequence(300, [(5, 1.0), (150, -0.5)])
    num, den = pid.dahlin_controller(a, b, nk, ts, tau)
    y, _ = pid.simulate_polynomial_controller(a, b, nk, num, den, r)
    np.testing.assert_allclose(y, _first_order_target(r, nk, z_d), atol=1e-10)
    num, den = pid.dahlin_controller(a, b, nk, ts, tau, variant="keep_zeros")
    y, _ = pid.simulate_polynomial_controller(a, b, nk, num, den, r)
    np.testing.assert_allclose(y, _first_order_target(r, nk, z_d, b), atol=1e-10)


def test_dahlin_characteristic_polynomial_and_ringing_ratio() -> None:
    a, b, nk, ts = _delayed()
    tau = 0.689
    z_d = np.exp(-ts / tau)
    num, den = pid.dahlin_controller(a, b, nk, ts, tau)
    cp = pid._poly_add(np.convolve(a, den), np.convolve(np.r_[np.zeros(nk), b], num))
    np.testing.assert_allclose(np.trim_zeros(cp, "b"), np.convolve(np.convolve(a, b), [1.0, -z_d]), atol=1e-15)
    _, u = pid.simulate_polynomial_controller(a, b, nk, num, den, np.ones(800))
    dev = u - a.sum() / b.sum()
    np.testing.assert_allclose(dev[501:700] / dev[500:699], -b[1] / b[0], atol=1e-6)


@pytest.mark.parametrize("variant", ["exact", "static_b", "keep_zeros"])
def test_dahlin_against_python_control(variant: str) -> None:
    a, b, nk, ts = _delayed()
    num, den = pid.dahlin_controller(a, b, nk, ts, 0.5, variant=variant)

    def tf_q(n: np.ndarray, d: np.ndarray, delay: int = 0) -> ct.TransferFunction:
        n = np.r_[np.zeros(delay), n]
        m = max(n.size, d.size)
        return ct.tf(np.pad(n, (0, m - n.size)), np.pad(d, (0, m - d.size)), ts)

    r = step_sequence(200, [(5, 1.0)])
    t_cl = ct.feedback(tf_q(num, den) * tf_q(b, a, nk), 1)
    y_ct = ct.forced_response(t_cl, T=np.arange(200) * ts, U=r).outputs
    y, _ = pid.simulate_polynomial_controller(a, b, nk, num, den, r)
    assert np.max(np.abs(y - y_ct)) < 1e-8


def test_dahlin_static_b_with_unit_delay_is_pole_cancellation_pid() -> None:
    a, b, ts = _stable()
    num, den = pid.dahlin_controller(a, b, 1, ts, 0.689, variant="static_b")
    np.testing.assert_allclose(den / den[0], [1.0, -1.0], atol=1e-15)
    np.testing.assert_allclose(num / den[0], pid.pole_cancellation_pid(a, b, ts, 0.689), atol=1e-12)


def test_dahlin_unstable_zero() -> None:
    a, b, ts = _servo()
    _, den = pid.dahlin_controller(a, b, 1, ts, 0.4)
    assert np.max(np.abs(np.roots(den))) > 2.0
    for variant in ("static_b", "keep_zeros"):
        num, den = pid.dahlin_controller(a, b, 1, ts, 0.4, variant=variant)
        assert np.max(np.abs(np.roots(np.trim_zeros(den, "b")))) <= 1.0 + 1e-12
        y, _ = pid.simulate_polynomial_controller(a, b, 1, num, den, np.ones(400))
        assert abs(y[-1] - 1.0) < 1e-3


def test_dahlin_validation() -> None:
    a, b, nk, ts = _delayed()
    with pytest.raises(ValueError):
        pid.dahlin_controller(a, b, 0, ts, 0.5)
    with pytest.raises(ValueError):
        pid.dahlin_controller(a, b, nk, ts, 0.0)
    with pytest.raises(ValueError):
        pid.dahlin_controller(a, [1.0, -1.0], nk, ts, 0.5)
    with pytest.raises(ValueError):
        pid.dahlin_controller(a, b, nk, ts, 0.5, variant="other")
    with pytest.raises(ValueError):
        pid.dahlin_controller(a, np.r_[0.0, b], 1, ts, 0.5)      # delay given as leading zeros


# ---------------------------------------------------------------------------
# LQR-optimal PID (pid/lqr_optimal_pid.ipynb)
# ---------------------------------------------------------------------------
DEN_U = np.array([1.0, 1.2, 4.0])                     # 4 / (s^2 + 1.2 s + 4)
POLES_U = np.array([-2.4 + 1.8j, -2.4 - 1.8j, -6.0])


def _error_ab() -> tuple[np.ndarray, np.ndarray]:
    return (np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -4.0, -1.2]]), np.array([[0.0], [0.0], [-4.0]]))


def test_pid_from_poles_places_the_poles() -> None:
    kp, ki, kd = pid.pid_from_poles(4.0, DEN_U, POLES_U)
    cl = np.roots([1.0, 1.2 + 4.0 * kd, 4.0 + 4.0 * kp, 4.0 * ki])
    np.testing.assert_allclose(np.sort_complex(cl), np.sort_complex(POLES_U), atol=1e-10)
    # scaling of the plant description does not matter
    np.testing.assert_allclose(pid.pid_from_poles(8.0, 2 * DEN_U, POLES_U), (kp, ki, kd), atol=1e-12)


@pytest.mark.parametrize("r", [10.0, 1.0, 0.01])
def test_lqr_pid_with_chang_letov_weights_returns_pole_placement(r: float) -> None:
    from scipy.linalg import solve_continuous_are

    q = pid.lqr_pid_weights(4.0, DEN_U, POLES_U, r)
    assert q[1] >= 0 and q[2] >= 0
    np.testing.assert_allclose(pid.lqr_pid(4.0, DEN_U, q, r), pid.pid_from_poles(4.0, DEN_U, POLES_U), rtol=1e-9)
    a_m, b_m = _error_ab()
    k_ref = (b_m.T @ solve_continuous_are(a_m, b_m, np.diag(q), np.array([[r]])) / r).ravel()
    np.testing.assert_allclose(pid.lqr_pid(4.0, DEN_U, q, r), (-k_ref[1], -k_ref[0], -k_ref[2]), rtol=1e-9)


def test_lqr_pid_return_difference_and_phase_margin() -> None:
    q = pid.lqr_pid_weights(4.0, DEN_U, POLES_U)
    for r in (10.0, 1.0, 0.1, 0.01):
        kp, ki, kd = pid.lqr_pid(4.0, DEN_U, q, r)
        s = 1j * np.logspace(-4, 4, 20001)
        loop = (kp + ki / s + kd * s) * 4.0 / (s**2 + 1.2 * s + 4.0)
        assert np.abs(1 + loop).min() >= 1 - 1e-9
        assert 180 + np.degrees(np.angle(loop[np.argmin(np.abs(np.abs(loop) - 1))])) >= 60.0


def test_pole_cancellation_pid_needs_a_cross_weight() -> None:
    plant_poles = np.roots(DEN_U)
    poles = np.r_[plant_poles, -5.0]
    q = pid.lqr_pid_weights(4.0, DEN_U, poles)
    assert q[1] < 0                                        # no diagonal Q (plant zeta < 0.707)
    q_m = np.array([[q[0], 0.0, -q[1] / 2], [0.0, 0.0, 0.0], [-q[1] / 2, 0.0, q[2]]])
    np.testing.assert_allclose(pid.lqr_pid(4.0, DEN_U, q_m), pid.pid_from_poles(4.0, DEN_U, poles), atol=1e-10)
    with pytest.raises(ValueError):
        pid.lqr_pid(4.0, DEN_U, q)                         # negative diagonal weight


def test_simulate_velocity_ipd_matches_pid_for_load_and_targets_reference() -> None:
    p = underdamped_second_order_plant().discretize(0.01)
    kp, ki, kd = pid.pid_from_poles(4.0, DEN_U, POLES_U)
    d = step_sequence(600, [(100, 0.5)])
    y_ipd, _ = pid.simulate_velocity_ipd(p.a, p.b, kp, ki, kd, 0.01, np.zeros(600), d=d)
    y_pid, _ = pid.simulate_velocity_pid(p.a, p.b, pid.parallel_to_velocity(kp, ki, kd, 0.01), np.zeros(600), d=d)
    np.testing.assert_allclose(y_ipd, y_pid, atol=1e-12)
    y, u = pid.simulate_velocity_ipd(p.a, p.b, kp, ki, kd, 0.01, np.ones(800))
    assert abs(y[-1] - 1.0) < 1e-3 and abs(u[0] - ki * 0.01) < 1e-15


def test_lqr_pid_validation() -> None:
    with pytest.raises(ValueError):
        pid.lqr_pid(4.0, [1.0, 1.2], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        pid.lqr_pid(4.0, DEN_U, [1.0, 1.0, 1.0], r=0.0)
    with pytest.raises(ValueError):
        pid.lqr_pid_weights(4.0, DEN_U, [-1.0, -2.0])

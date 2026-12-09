"""Tests for control_algorithms.rst (Section 6 of rst/rst_pole_placement.ipynb)."""

from __future__ import annotations

import control as ct
import numpy as np
import pytest

from control_algorithms import rst
from control_algorithms.pid import pole_cancellation_pid
from control_algorithms.plants import ContinuousTransferFunction, integrating_servo_plant, underdamped_second_order_plant
from control_algorithms.utils.signals import step_sequence

TOL = 1e-10


def _pair(zeta: float, wn: float, ts: float) -> np.ndarray:
    s = -zeta * wn + 1j * wn * np.sqrt(1 - zeta**2)
    return np.real(np.poly([np.exp(s * ts), np.exp(np.conj(s) * ts)]))


def _double(p: float, ts: float) -> np.ndarray:
    return np.real(np.poly([np.exp(-p * ts)] * 2))


def _underdamped() -> tuple[np.ndarray, np.ndarray, int, float]:
    p = underdamped_second_order_plant().discretize(0.05)
    return np.asarray(p.a), np.asarray(p.b), p.nk, p.ts


def _servo() -> tuple[np.ndarray, np.ndarray, int, float]:
    p = integrating_servo_plant()
    return np.asarray(p.a), np.asarray(p.b), p.nk, p.ts


def _delayed() -> tuple[np.ndarray, np.ndarray, int, float]:
    base = underdamped_second_order_plant()
    p = ContinuousTransferFunction(base.num, base.den, delay=0.15).discretize(0.05)
    return np.asarray(p.a), np.asarray(p.b), p.nk, p.ts


def _poly_add(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    n = max(p.size, q.size)
    return np.pad(p, (0, n - p.size)) + np.pad(q, (0, n - q.size))


def _reference_model(r: np.ndarray, b: np.ndarray, nk: int, pc: np.ndarray) -> np.ndarray:
    g = pc.sum() / b.sum()
    y = np.zeros(r.size)
    for k in range(r.size):
        y[k] = -sum(pc[i] * y[k - i] for i in range(1, pc.size) if k - i >= 0) + g * sum(
            b[i] * r[k - nk - i] for i in range(b.size) if k - nk - i >= 0
        )
    return y


def _cases() -> list[tuple[str, tuple[np.ndarray, np.ndarray, int, float], np.ndarray, np.ndarray, bool]]:
    u = _underdamped()
    s = _servo()
    d = _delayed()
    return [
        ("underdamped", u, _pair(0.8, 3.0, u[3]), _double(6.0, u[3]), True),
        ("underdamped_po_a", u, _pair(0.8, 3.0, u[3]), u[0], True),
        ("underdamped_no_integrator", u, _pair(0.8, 3.0, u[3]), np.array([1.0, -np.exp(-6.0 * u[3])]), False),
        ("servo", s, _pair(0.8, 10.0, s[3]), _double(20.0, s[3]), True),
        ("delayed", d, _pair(0.8, 2.0, d[3]), _double(5.0, d[3]), True),
    ]


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
def test_diophantine_identity(case) -> None:
    _, (a, b, nk, _), pc, po, integral = case
    r_poly, s_poly, _ = rst.rst_pole_placement(a, b, nk, pc, po, integral=integral)
    cp = _poly_add(np.convolve(a, r_poly), np.convolve(np.r_[np.zeros(nk), b], s_poly))
    assert np.max(np.abs(_poly_add(cp, -np.convolve(pc, po)))) < TOL
    if integral:
        assert abs(r_poly.sum()) < TOL


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
def test_reference_response_is_independent_of_observer(case) -> None:
    _, (a, b, nk, _), pc, po, integral = case
    r_poly, s_poly, t_poly = rst.rst_pole_placement(a, b, nk, pc, po, integral=integral)
    ref = step_sequence(300, [(5, 1.0), (150, -0.5)])
    y, _ = rst.simulate_rst(a, b, nk, r_poly, s_poly, t_poly, ref)
    assert np.max(np.abs(y - _reference_model(ref, b, nk, pc))) < TOL


def test_load_offset_with_and_without_integrator() -> None:
    a, b, nk, ts = _underdamped()
    pc = _pair(0.8, 3.0, ts)
    ref = step_sequence(400, [(10, 1.0)])
    d = step_sequence(400, [(100, 0.3)])
    r_i, s_i, t_i = rst.rst_pole_placement(a, b, nk, pc, _double(6.0, ts))
    y_i, _ = rst.simulate_rst(a, b, nk, r_i, s_i, t_i, ref, d=d)
    assert abs(y_i[-1] - 1.0) < 1e-6
    po1 = np.array([1.0, -np.exp(-6.0 * ts)])
    r_p, s_p, t_p = rst.rst_pole_placement(a, b, nk, pc, po1, integral=False)
    y_p, _ = rst.simulate_rst(a, b, nk, r_p, s_p, t_p, ref, d=d)
    expected = b.sum() * r_p.sum() * 0.3 / np.convolve(pc, po1).sum()
    assert abs((y_p[-1] - 1.0) - expected) < 1e-6
    assert abs(expected) > 0.1


def test_against_python_control() -> None:
    a, b, nk, ts = _underdamped()
    pc, po = _pair(0.8, 3.0, ts), _double(6.0, ts)
    r_poly, s_poly, t_poly = rst.rst_pole_placement(a, b, nk, pc, po)

    def tf_q(num: np.ndarray, den: np.ndarray, delay: int = 0) -> ct.TransferFunction:
        num = np.r_[np.zeros(delay), np.asarray(num, float)]
        n = max(num.size, den.size)
        return ct.tf(np.pad(num, (0, n - num.size)), np.pad(np.asarray(den, float), (0, n - den.size)), ts)

    g = tf_q(b, a, nk)
    y_d = ct.feedback(g, tf_q(s_poly, r_poly))
    y_r = tf_q(t_poly, r_poly) * y_d
    ref = step_sequence(200, [(10, 1.0)])
    d = step_sequence(200, [(100, 0.3)])
    t = np.arange(200) * ts
    y_ct = ct.forced_response(y_r, T=t, U=ref).outputs + ct.forced_response(y_d, T=t, U=d).outputs
    y_np, _ = rst.simulate_rst(a, b, nk, r_poly, s_poly, t_poly, ref, d=d)
    assert np.max(np.abs(y_ct - y_np)) < 1e-8


def test_margin_bounds_from_modulus_margin() -> None:
    a, b, nk, ts = _underdamped()
    pc = _pair(0.8, 3.0, ts)
    w = np.linspace(1e-4, np.pi / ts, 40000)
    for po in (np.array([1.0]), _double(6.0, ts), a):
        r_poly, s_poly, _ = rst.rst_pole_placement(a, b, nk, pc, po)
        s_yp, _ = rst.rst_sensitivities(a, b, nk, r_poly, s_poly, ts, w)
        ms = np.max(np.abs(s_yp))
        num = np.r_[np.zeros(nk), np.convolve(b, s_poly)]
        den = np.convolve(a, r_poly)
        n = max(num.size, den.size)
        loop = ct.tf(np.pad(num, (0, n - num.size)), np.pad(den, (0, n - den.size)), ts)
        gm, pm = ct.stability_margins(loop)[:2]
        assert gm >= ms / (ms - 1) - 1e-6
        assert pm >= np.degrees(2 * np.arcsin(1 / (2 * ms))) - 1e-6


def test_pole_cancellation_pid_is_a_special_case() -> None:
    a, b, nk, ts = _underdamped()
    z_d = np.exp(-ts / 0.689)
    r_poly, s_poly, t_poly = rst.rst_pole_placement(a, np.array([b.sum()]), nk, np.array([1.0, -z_d]), a)
    assert np.max(np.abs(r_poly - np.array([1.0, -1.0]))) < 1e-12
    assert np.max(np.abs(s_poly - pole_cancellation_pid(a, b, ts, 0.689))) < 1e-12
    assert np.max(np.abs(t_poly - s_poly)) < 1e-12


def test_sylvester_matrix_shape_and_structure() -> None:
    m = rst.sylvester_matrix(np.array([1.0, 2.0, 3.0]), np.array([0.0, 4.0, 5.0]))
    expected = np.array([[1.0, 0.0, 0.0, 0.0], [2.0, 1.0, 4.0, 0.0], [3.0, 2.0, 5.0, 4.0], [0.0, 3.0, 0.0, 5.0]])
    assert np.array_equal(m, expected)


def test_input_validation() -> None:
    a, b, nk, ts = _underdamped()
    pc, po = _pair(0.8, 3.0, ts), _double(6.0, ts)
    with pytest.raises(ValueError, match="minimal-degree"):
        rst.rst_pole_placement(a, b, nk, pc, np.convolve(po, po))
    with pytest.raises(ValueError, match="common factor"):
        a_s = _servo()[0]  # roots 1 and 0.4662: a plant zero at 0.4662 cancels a pole
        rst.rst_pole_placement(a_s, np.array([1.0, -0.4662]), nk, pc, po)
    with pytest.raises(ValueError, match="nk"):
        rst.rst_pole_placement(a, b, 0, pc, po)
    with pytest.raises(ValueError, match="b\\[0\\]"):
        rst.rst_pole_placement(a, np.r_[0.0, b], nk, pc, po)
    with pytest.raises(ValueError, match="monic"):
        rst.rst_pole_placement(a, b, nk, 2 * pc, po)

"""Tests for control_algorithms.plants.PropofolPatient."""

from __future__ import annotations

import numpy as np
import pytest

from control_algorithms.plants import PropofolPatient
from control_algorithms.utils.simulate import c2d_zoh_tf, simulate_difference_equation, split_delay


def _patient(**kw: float) -> PropofolPatient:
    p = dict(e0=91.0, td_s=30.0, k_per_min=0.15, e50=250.0, gamma=1.7)
    p.update(kw)
    return PropofolPatient(**p)


def test_awake_and_steady_state() -> None:
    pat = _patient()
    assert pat.output() == pytest.approx(91.0)
    pat.advance(pat.u50, 3 * 3600.0)
    assert pat.output() == pytest.approx(50.0, abs=1e-6)
    assert pat.gain_at_50 == pytest.approx((91.0 - 50.0) / pat.u50)


def test_delay_is_respected() -> None:
    pat = _patient(td_s=30.0)
    pat.advance(500.0, 30.0)
    assert pat.output() == pytest.approx(91.0, abs=1e-12)
    pat.advance(500.0, 5.0)
    assert pat.output() < 91.0


def test_small_signal_matches_linear_model() -> None:
    # Around a working point the nonlinear model follows its tangent linearization;
    # check the linear blocks with gamma = 1 and a tiny dose (Hill ~ linear near zero).
    pat = _patient(gamma=1.0, e50=1e6, e0=91.0)
    u = np.r_[np.zeros(5), np.ones(400)]
    y = []
    for uk in u:
        y.append(91.0 - pat.output())
        pat.advance(uk, 1.0)
    lin = pat.linear_model()
    # tangent gain at zero for gamma = 1 is E0/E50; scale the secant-gain model accordingly
    b_full, a = c2d_zoh_tf(lin.num * (91.0 / 1e6) / pat.gain_at_50, lin.den, 1.0, delay=lin.delay)
    b, nk = split_delay(b_full)
    y_lin = simulate_difference_equation(a, b, u, nk)
    assert np.max(np.abs(np.array(y) - y_lin)) < 2e-3 * np.max(np.abs(y_lin))


def test_rejects_integrating_model() -> None:
    with pytest.raises(ValueError):
        _patient(k_per_min=0.0)

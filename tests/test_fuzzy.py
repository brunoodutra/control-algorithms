"""Tests of the fuzzy control module."""

from __future__ import annotations

import numpy as np
import pytest

from control_algorithms.fuzzy import FuzzyGainScheduler, MamdaniController, additive_rules, triangular_partition

GRID = np.linspace(-1.0, 1.0, 7)


def test_partition_adds_up_to_one() -> None:
    x = np.linspace(-2.0, 2.0, 101)
    mu = triangular_partition(x, np.array([-1.0, -0.2, 0.5, 1.0]))
    assert mu.shape == (101, 4) and np.allclose(mu.sum(axis=1), 1.0) and mu.min() >= 0.0
    assert np.allclose(triangular_partition(0.5, np.array([-1.0, -0.2, 0.5, 1.0])), [0, 0, 1, 0])


def test_rules_are_antisymmetric() -> None:
    rules = additive_rules(7)
    assert np.array_equal(rules + rules[::-1, ::-1], np.full((7, 7), 6))


def test_singleton_controller_is_a_linear_pd_where_no_rule_saturates() -> None:
    pd = MamdaniController(0.6 * GRID, 0.2 * GRID, 5.0 * GRID, additive_rules(7), "singleton")
    for e, de in ((0.05, 0.01), (-0.2, 0.04), (0.3, -0.1), (0.0, 0.19)):
        assert pd(e, de) == pytest.approx(5.0 / 0.6 * e + 5.0 / 0.2 * de, abs=1e-12)
    assert pd(10.0, 10.0) == pytest.approx(5.0)


def test_centroid() -> None:
    controller = MamdaniController(GRID, GRID, 5.0 * GRID, additive_rules(7), points=6001)
    assert controller(0.0, 0.0) == pytest.approx(0.0, abs=1e-12)
    assert controller(1.0, 1.0) == pytest.approx(5.0, abs=1e-9)
    for e, de in ((0.13, 0.4), (-0.5, 0.21)):
        assert controller(e, de) == pytest.approx(-controller(-e, -de), abs=1e-12)
    # e = 1/6, de = 0: two rules at 0.5 give two equal triangles, symmetric around their midpoint.
    assert controller(1.0 / 6.0, 0.0) == pytest.approx(5.0 / 6.0, abs=1e-6)


def test_scheduler_interpolates() -> None:
    schedule = FuzzyGainScheduler([1.0, 2.0, 4.0], [[1.0, 10.0], [3.0, 20.0], [5.0, 0.0]])
    assert np.allclose(schedule(1.5), [2.0, 15.0]) and np.allclose(schedule(9.0), [5.0, 0.0])


def test_invalid_arguments() -> None:
    rules = additive_rules(7)
    for call in (
        lambda: triangular_partition(0.0, [1.0, 0.0]),
        lambda: additive_rules(4),
        lambda: MamdaniController(GRID, GRID[:5], GRID, rules),
        lambda: MamdaniController(GRID, GRID, GRID[:4], rules),
        lambda: MamdaniController(GRID, GRID, GRID, rules, "other"),
        lambda: FuzzyGainScheduler([1.0, 2.0], [[1.0]]),
    ):
        with pytest.raises(ValueError):
            call()

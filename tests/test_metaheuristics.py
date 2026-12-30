"""Tests of control_algorithms.metaheuristics and of the MPC tuning cost."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

from control_algorithms import metaheuristics as mh
from control_algorithms.lqr import incremental_model
from control_algorithms.mpc import MpcTuningCost, StateSpaceMpc
from control_algorithms.plants import inverted_pendulum_cart_friction, quanser_2dof, servo_motor_raj

SEARCHES = [mh.random_search, mh.particle_swarm, mh.cuckoo_search, mh.differential_evolution]
BOX = np.array([[-5.0, 5.0], [-5.0, 5.0], [-5.0, 5.0]])
CENTER = np.array([1.0, -2.0, 0.5])


def sphere(x: np.ndarray) -> np.ndarray:
    return np.sum((x - CENTER) ** 2, axis=1)


@pytest.mark.parametrize("search", SEARCHES)
def test_result_is_consistent_and_respects_budget_and_box(search: mh.Cost) -> None:
    seen = []

    def cost(x: np.ndarray) -> np.ndarray:
        seen.append(x.copy())
        return sphere(x)

    result = search(cost, BOX, 333, np.random.default_rng(3))
    points = np.concatenate(seen)
    values = sphere(points)
    assert result.evaluations == len(points) == result.history.size <= 333
    assert np.all(points >= BOX[:, 0]) and np.all(points <= BOX[:, 1])
    np.testing.assert_array_equal(result.history, np.minimum.accumulate(values))
    np.testing.assert_array_equal(result.x, points[np.argmin(values)])
    assert result.cost == values.min()
    again = search(sphere, BOX, 333, np.random.default_rng(3))
    np.testing.assert_array_equal(result.x, again.x)


@pytest.mark.parametrize("search,tol", [(mh.particle_swarm, 1e-6), (mh.differential_evolution, 1e-6), (mh.cuckoo_search, 0.3)])
def test_searches_find_the_minimum_of_a_sphere(search: mh.Cost, tol: float) -> None:
    errors = [np.max(np.abs(search(sphere, BOX, 4000, np.random.default_rng(s)).x - CENTER)) for s in range(5)]
    assert max(errors) < tol


@pytest.mark.parametrize("search", SEARCHES[1:])
def test_minimum_on_the_border(search: mh.Cost) -> None:
    result = search(lambda x: np.sum(x, axis=1), BOX, 4000, np.random.default_rng(0))
    np.testing.assert_allclose(result.x, BOX[:, 0], atol=1e-2)


@pytest.mark.parametrize("search", SEARCHES)
def test_costs_that_are_not_finite_never_win(search: mh.Cost) -> None:
    def cost(x: np.ndarray) -> np.ndarray:
        return np.where(x[:, 0] > 0, sphere(x), np.where(x[:, 1] > 0, np.nan, -np.inf))

    result = search(cost, BOX, 400, np.random.default_rng(1))
    assert result.x[0] > 0 and np.isfinite(result.cost)


@pytest.mark.parametrize("search", SEARCHES)
def test_invalid_arguments(search: mh.Cost) -> None:
    rng = np.random.default_rng(0)
    for bounds in (BOX[:, ::-1], BOX[:, 0], np.array([[0.0, np.inf]])):
        with pytest.raises(ValueError):
            search(sphere, bounds, 100, rng)
    with pytest.raises(ValueError, match="budget"):
        search(sphere, BOX, 10, rng)
    with pytest.raises(ValueError, match="one value per row"):
        search(lambda x: x, BOX, 100, rng)
    with pytest.raises(ValueError, match="population"):
        search(sphere, BOX, 100, rng, population=0)


def test_differential_evolution_uses_distinct_donors() -> None:
    # with crossover 1 and F = 0 each trial is the donor x_a, which is never the target
    seen = []

    def cost(x: np.ndarray) -> np.ndarray:
        seen.append(x)
        return -np.arange(len(x), dtype=float) if len(seen) == 1 else np.full(len(x), 1e9)

    mh.differential_evolution(cost, BOX, 400, np.random.default_rng(0), population=4, scale=0.0, crossover=1.0)
    first = seen[0]
    for trial in seen[1:]:
        assert all(np.any(np.all(row == first, axis=1)) for row in trial)
        assert not np.any(np.all(trial == first, axis=1))


def test_levy_steps_have_the_tail_of_a_stable_law() -> None:
    s = np.abs(mh.levy_steps((2_000_000,), np.random.default_rng(0)))
    ratio = np.mean(s > 20.0) / np.mean(s > 80.0)
    assert ratio == pytest.approx(4.0 ** 1.5, rel=0.1)
    with pytest.raises(ValueError):
        mh.levy_steps((3,), np.random.default_rng(0), beta=2.0)


def _servo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = servo_motor_raj().to_state_space()
    return p.A, p.B, p.C


def test_tuning_vector_is_rounded_and_repaired() -> None:
    cost = MpcTuningCost([_servo()], 0.05)
    n_p, n_c, q, r = cost.tuning([7.6, 12.2, -1.0])
    assert (n_p, n_c) == (8, 8) and q[0, 0] == 1.0 and r[0, 0] == pytest.approx(0.1)
    direct = StateSpaceMpc.design(*_servo(), 8, 8, 1.0, 0.1)
    np.testing.assert_allclose(cost.controller([7.6, 12.2, -1.0]).k_gain, direct.k_gain)
    with pytest.raises(ValueError):
        cost.tuning([5, 2])


def test_cost_uses_the_gain_of_the_controller() -> None:
    p, rng = quanser_2dof(), np.random.default_rng(0)
    cost = MpcTuningCost([(p.A, p.B, p.C)], 0.05, steps=100)
    x = np.column_stack([rng.uniform(2, 40, 20), rng.uniform(1, 12, 20), rng.uniform(-3, 1, (20, 3))])
    direct = cost.from_gains(np.stack([cost.controller(row).k_gain for row in x]))
    np.testing.assert_allclose(cost(x), direct, rtol=1e-8)
    np.testing.assert_allclose(cost(x[::-1])[::-1], direct, rtol=1e-8)


@pytest.mark.parametrize("plant", ["servo", "helicopter"])
def test_indices_match_a_simulation_of_the_controller(plant: str) -> None:
    a, b, c = _servo() if plant == "servo" else (quanser_2dof().A, quanser_2dof().B, quanser_2dof().C)
    m, p = b.shape[1], c.shape[0]
    cost = MpcTuningCost([(a, b, c)], 0.05, steps=250)
    x = np.concatenate([[25, 4], np.full(m, -1.0), np.full(p - 1, 0.3)])
    index = cost.indices(cost.controller(x).k_gain[None])
    settling, overshoot, variation = [], [], []
    for channel in range(p):
        controller, state, reference = cost.controller(x), np.zeros(a.shape[0]), np.eye(p)[channel]
        y, u = np.zeros((250, p)), np.zeros((250, m))
        for k in range(250):
            u[k] = controller.step(state, reference)
            state = a @ state + b @ u[k]
            y[k] = c @ state
        outside = np.nonzero(np.any(np.abs(y - reference) > 0.02, axis=1))[0]
        settling.append((outside[-1] + 2) * 0.05)
        overshoot.append(100 * max(0.0, np.max(y[:, channel] - 1)))
        variation.append(np.sum(np.abs(np.diff(u, axis=0, prepend=0))))
    assert index["settling"][0] == pytest.approx(max(settling))
    assert index["overshoot"][0] == pytest.approx(max(overshoot))
    assert index["variation"][0] == pytest.approx(max(variation))


def test_sensitivity_matches_the_nyquist_distance() -> None:
    control = pytest.importorskip("control")
    a, b, c = _servo()
    cost = MpcTuningCost([(a, b, c)], 0.05)
    k = cost.controller([20, 5, -1.0]).k_gain
    a_aug, b_aug = incremental_model(a, b, c)
    peak = control.system_norm(control.feedback(1, control.ss(a_aug, b_aug, k, 0, 0.05)), p="inf")
    assert cost.indices(k[None])["sensitivity"][0] == pytest.approx(peak, rel=2e-3)


def test_unstable_loops_cost_more_than_any_stable_one() -> None:
    cost = MpcTuningCost([_servo()], 0.05)
    values = cost(np.array([[3, 1, 0.0], [20, 5, 0.0]]))
    assert 1000.0 < values[0] < 1100.0 and values[1] < 10.0


def test_the_worst_plant_counts() -> None:
    plants = [inverted_pendulum_cart_friction(l=l)[1] for l in (0.7, 0.6, 0.8)]
    plants = [(p.A, p.B, p.C[:1]) for p in plants]
    x = np.array([[40, 5, -1.0]])
    family = MpcTuningCost(plants, 0.05, overshoot=5.0, sensitivity=2.0)
    gain = family.controller(x[0]).k_gain[None]
    single = [MpcTuningCost([p], 0.05, overshoot=5.0, sensitivity=2.0).from_gains(gain)[0] for p in plants]
    assert family(x)[0] == pytest.approx(max(single))


def test_swarm_finds_the_lqr_weight_hidden_in_a_quadratic_cost() -> None:
    a, b, c = _servo()
    a_aug, b_aug = incremental_model(a, b, c)
    q, rho = np.diag([0.0, 0.0, 1.0]), 0.5
    xi = np.array([0.0, 0.0, -1.0])
    best = xi @ solve_discrete_are(a_aug, b_aug, q, np.array([[rho]])) @ xi

    def cost(rows: np.ndarray) -> np.ndarray:
        out = []
        for x in rows:
            k = StateSpaceMpc.design(a, b, c, max(2, round(x[0])), min(round(x[1]), max(2, round(x[0]))), 1.0, 10 ** x[2]).k_gain
            closed = a_aug - b_aug @ k
            stable = np.max(np.abs(np.linalg.eigvals(closed))) < 1
            out.append(xi @ solve_discrete_lyapunov(closed.T, q + rho * k.T @ k) @ xi if stable else 1e6)
        return np.array(out)

    result = mh.particle_swarm(cost, np.array([[2.0, 60.0], [1.0, 20.0], [-3.0, 3.0]]), 400, np.random.default_rng(0))
    assert best <= result.cost < best * 1.001

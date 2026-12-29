"""Tests of the state-space MPC (checks of the notebooks in notebooks/mpc)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are
from scipy.optimize import nnls

from control_algorithms import plants
from control_algorithms.lqr import IncrementalLqr, discrete_lqr, finite_horizon_lqr, incremental_model
from control_algorithms.mpc import (
    ConstrainedMpc,
    OutputFeedbackMpc,
    StateSpaceMpc,
    UnrestrictedHorizonController,
    hildreth_qp,
    prediction_matrices,
)


def _random_plant(n: int, m: int, p: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    a *= 0.9 / np.max(np.abs(np.linalg.eigvals(a)))
    return a, rng.standard_normal((n, m)), rng.standard_normal((p, n))


def _plant(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if name == "drone":
        plant = plants.drone_altitude()
        return plant.A, plant.B, plant.C
    if name == "quanser":
        plant = plants.quanser_2dof()
        return plant.A, plant.B, plant.C
    return _random_plant(4, 3, 2, 3) if name == "wide" else _random_plant(4, 1, 2, 4)


ALL = ["drone", "quanser", "wide", "tall"]


@pytest.mark.parametrize("name", ALL)
def test_prediction_matches_the_original_plant(name: str) -> None:
    a, b, c = _plant(name)
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    n_p, n_c = 9, 4
    rng = np.random.default_rng(0)
    u_prev, du = rng.standard_normal(m), rng.standard_normal((n_c, m))
    x_prev = rng.standard_normal(n)
    d = rng.standard_normal(m)                                      # constant load, unknown to the model
    x = a @ x_prev + b @ (u_prev + d)
    a_aug, b_aug = incremental_model(a, b, c)
    f, phi = prediction_matrices(a_aug, b_aug, np.hstack([np.zeros((p, n)), np.eye(p)]), n_p, n_c)
    predicted = f @ np.concatenate([x - x_prev, c @ x]) + phi @ du.ravel()
    u, simulated = u_prev.copy(), []
    for i in range(n_p):
        if i < n_c:
            u = u + du[i]
        x = a @ x + b @ (u + d)
        simulated.append(c @ x)
    np.testing.assert_allclose(predicted, np.concatenate(simulated), atol=1e-10)


@pytest.mark.parametrize("name", ALL)
def test_gains_match_stacked_least_squares(name: str) -> None:
    a, b, c = _plant(name)
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    q, r = np.diag(np.arange(1.0, p + 1)), np.diag(0.3 * np.arange(1.0, m + 1))
    mpc = StateSpaceMpc.design(a, b, c, 12, 3, q, r)
    rng = np.random.default_rng(1)
    xi, ref = rng.standard_normal(n + p), rng.standard_normal(12 * p)
    w_y, w_u = np.kron(np.eye(12), np.sqrt(q)), np.kron(np.eye(3), np.sqrt(r))
    moves = np.linalg.lstsq(
        np.vstack([w_y @ mpc.phi, w_u]), np.concatenate([w_y @ (ref - mpc.f @ xi), np.zeros(3 * m)]), rcond=None
    )[0]
    np.testing.assert_allclose(mpc.k_ref @ ref - mpc.k_gain @ xi, moves[:m], atol=1e-10)


@pytest.mark.parametrize("name", ALL)
@pytest.mark.parametrize(("n_p", "n_c"), [(1, 1), (6, 6), (15, 4)])
def test_gain_is_a_finite_horizon_lqr(name: str, n_p: int, n_c: int) -> None:
    a, b, c = _plant(name)
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    a_aug, b_aug = incremental_model(a, b, c)
    q_aug = np.diag([0.0] * n + [1.0] * p)
    p_final = sum(
        np.linalg.matrix_power(a_aug, i).T @ q_aug @ np.linalg.matrix_power(a_aug, i) for i in range(n_p - n_c + 1)
    )
    gains, _ = finite_horizon_lqr(a_aug, b_aug, q_aug, 0.2 * np.eye(m), p_final, n_c)
    mpc = StateSpaceMpc.design(a, b, c, n_p, n_c, np.eye(p), 0.2 * np.eye(m))
    np.testing.assert_allclose(mpc.k_gain, gains[0], rtol=1e-8, atol=1e-10)


def test_long_horizons_give_the_stationary_lqr() -> None:
    a, b, c = _plant("drone")
    a_aug, b_aug = incremental_model(a, b, c)
    k_lqr, _, _ = discrete_lqr(a_aug, b_aug, np.diag([0.0, 0.0, 1.0]), np.array([[0.1]]))
    mpc = StateSpaceMpc.design(a, b, c, 80, 80, 1.0, 0.1)
    np.testing.assert_allclose(mpc.k_gain, k_lqr, atol=1e-7)


def test_reference_gain_blocks_sum_to_the_output_gain() -> None:
    a, b, c = _plant("wide")
    mpc = StateSpaceMpc.design(a, b, c, 10, 3, np.eye(2), np.eye(3))
    np.testing.assert_allclose(mpc.k_ref.reshape(3, 10, 2).sum(axis=1), mpc.k_gain[:, 4:], atol=1e-12)


def test_held_reference_runs_as_the_incremental_state_feedback() -> None:
    a, b, c = _plant("quanser")
    mpc = StateSpaceMpc.design(a, b, c, 30, 4, np.eye(2), 0.01 * np.eye(2), -3.0, 3.0)
    law = IncrementalLqr(c, mpc.k_gain[:, :4], mpc.k_gain[:, 4:], -3.0, 3.0)
    x, load = np.zeros(4), np.array([0.4, -0.3])
    r = np.array([0.5, -0.2])
    for k in range(600):
        u = mpc.step(x, r)
        np.testing.assert_allclose(u, law.step(x, r), atol=1e-10)
        x = a @ x + b @ (u + load * (k > 100))
    assert np.max(np.abs(mpc.poles)) < 1.0
    np.testing.assert_allclose(c @ x, r, atol=1e-6)


def test_preview_formats_and_effect() -> None:
    a, b, c = _plant("drone")
    mpc = StateSpaceMpc.design(a, b, c, 5, 2, 1.0, 0.1)
    x = np.array([0.1, -0.2])
    future = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    outputs = []
    for r in (future, future[:, None], 0.0, np.zeros(5), [0.0]):
        mpc.reset()
        outputs.append(mpc.step(x, r).item())
    assert outputs[0] == outputs[1]
    assert outputs[2] == outputs[3] == outputs[4]
    assert abs(outputs[0] - outputs[2] - mpc.k_ref[0, 2:].sum()) < 1e-12


def test_two_outputs_do_not_accept_an_ambiguous_reference() -> None:
    a, b, c = _plant("quanser")
    mpc = StateSpaceMpc.design(a, b, c, 5, 2, np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="r must have shape"):
        mpc.step(np.zeros(4), np.zeros(5))
    with pytest.raises(ValueError, match="r must have shape"):
        mpc.step(np.zeros(4), np.zeros((2, 5)))


def test_short_horizon_can_be_unstable() -> None:
    a, b, c = _plant("drone")
    assert np.max(np.abs(StateSpaceMpc.design(a, b, c, 2, 1, 1.0, 0.1).poles)) > 1.0
    assert np.max(np.abs(StateSpaceMpc.design(a, b, c, 20, 3, 1.0, 0.1).poles)) < 0.8


def test_invalid_designs() -> None:
    a, b, c = _plant("drone")
    for n_p, n_c in ((3, 4), (3, 0)):
        with pytest.raises(ValueError, match="horizons"):
            StateSpaceMpc.design(a, b, c, n_p, n_c, 1.0, 1.0)
    with pytest.raises(ValueError, match="q must have shape"):
        StateSpaceMpc.design(a, b, c, 5, 2, np.eye(2), 1.0)
    # dead time of three samples: the output first moves four samples ahead
    a_d = np.array([[0.8, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=float)
    b_d, c_d = np.array([[0.0], [0], [0], [1]]), np.array([[1.0, 0, 0, 0]])
    with pytest.raises(ValueError, match="no effect"):
        StateSpaceMpc.design(a_d, b_d, c_d, 3, 1, 1.0, 0.1)
    assert np.any(StateSpaceMpc.design(a_d, b_d, c_d, 4, 1, 1.0, 0.1).k_gain != 0)


# --- limits inside the optimization (checks of notebooks/mpc/constrained_mpc_hildreth.ipynb) ---


def _qp_by_nnls(h: np.ndarray, f: np.ndarray, m: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Quadratic program as a least-distance problem, solved by non-negative least squares."""
    low = np.linalg.cholesky(h)
    g = -np.linalg.solve(low, m.T).T
    rhs = -(gamma + m @ np.linalg.solve(h, f))
    e = np.vstack([g.T, rhs])
    target = np.zeros(h.shape[0] + 1)
    target[-1] = 1.0
    residual = e @ nnls(e, target, maxiter=10000)[0] - target
    return np.linalg.solve(low.T, -residual[:-1] / residual[-1] - np.linalg.solve(low, f))


def _random_qp(seed: int, n: int = 5, q: int = 12) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    root = rng.standard_normal((n, n))
    return root @ root.T + np.eye(n), 5.0 * rng.standard_normal(n), rng.standard_normal((q, n)), rng.uniform(0.1, 1.0, q)


@pytest.mark.parametrize("seed", range(10))
def test_hildreth_matches_nnls_and_the_optimality_conditions(seed: int) -> None:
    h, f, m, gamma = _random_qp(seed)
    sol = hildreth_qp(h, f, m, gamma, max_sweeps=20000, tol=1e-11)
    assert sol.converged and sol.sweeps > 0
    np.testing.assert_allclose(sol.x, _qp_by_nnls(h, f, m, gamma), atol=1e-7)
    np.testing.assert_allclose(h @ sol.x + f + m.T @ sol.multipliers, 0.0, atol=1e-9)
    assert np.max(m @ sol.x - gamma) < 1e-9 and np.min(sol.multipliers) >= 0.0


def test_soft_rows_match_explicit_slack_variables() -> None:
    h, f, m, gamma = _random_qp(3)
    q, w = gamma.size, 7.0
    soft = hildreth_qp(h, f, m, gamma, slack_weight=w, tol=1e-11)
    big = np.block([[h, np.zeros((5, q))], [np.zeros((q, 5)), w * np.eye(q)]])
    explicit = _qp_by_nnls(big, np.concatenate([f, np.zeros(q)]), np.hstack([m, -np.eye(q)]), gamma)
    assert soft.converged
    np.testing.assert_allclose(soft.x, explicit[:5], atol=1e-7)
    np.testing.assert_allclose(soft.multipliers / w, np.maximum(explicit[5:], 0.0), atol=1e-7)


def test_inactive_and_impossible_constraints() -> None:
    h, f = np.eye(2), np.array([-1.0, 0.0])
    free = hildreth_qp(h, f, np.eye(2), np.array([2.0, 2.0]))
    assert free.converged and free.sweeps == 0
    np.testing.assert_allclose(free.x, [1.0, 0.0])
    impossible = hildreth_qp(h, f, np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([-1.0, -1.0]), max_sweeps=50)
    assert not impossible.converged


@pytest.mark.parametrize(
    "h, m, w",
    [(-np.eye(2), np.eye(2), np.inf), (np.eye(2), np.zeros((2, 2)), np.inf), (np.eye(2), np.eye(2), 0.0)],
)
def test_hildreth_rejects_invalid_problems(h: np.ndarray, m: np.ndarray, w: float) -> None:
    with pytest.raises(ValueError):
        hildreth_qp(h, np.ones(2), m, np.ones(2), slack_weight=w)


@pytest.mark.parametrize("limits", [{}, {"du_max": 1e3, "u_min": -1e3, "y_max": 1e3}])
@pytest.mark.parametrize("name", ALL)
def test_inactive_limits_reproduce_the_unconstrained_mpc(name: str, limits: dict[str, float]) -> None:
    a, b, c = _plant(name)
    n, p = a.shape[0], c.shape[0]
    free, limited = StateSpaceMpc.design(a, b, c, 10, 3, 1.0 * np.eye(p), 0.5 * np.eye(b.shape[1])), ConstrainedMpc(
        a, b, c, 10, 3, 1.0 * np.eye(p), 0.5 * np.eye(b.shape[1]), **limits
    )
    x, r = np.zeros(n), np.ones(p)
    for _ in range(20):
        u = limited.step(x, r)
        np.testing.assert_allclose(u, free.step(x, r), atol=1e-9)
        x = a @ x + b @ u


@pytest.mark.parametrize("name", ["quanser", "wide"])
def test_mimo_step_solves_the_stated_problem_and_respects_the_limits(name: str) -> None:
    a, b, c = _plant(name)
    n, m, p = a.shape[0], b.shape[1], c.shape[0]
    n_p, n_c = 8, 3
    du_max, u_max, y_max = np.linspace(0.1, 0.2, m), np.linspace(0.3, 0.5, m), np.full(p, 0.4)
    # The move weight keeps H well conditioned: with 0.01 the method needs more than 20000 sweeps.
    q, r_w, w = np.diag(np.arange(1.0, p + 1)), 0.5 * np.eye(m), 50.0
    mpc = ConstrainedMpc(a, b, c, n_p, n_c, q, r_w, -du_max, du_max, -u_max, u_max, -np.inf, y_max, w, 20000, 1e-10)
    base = mpc.unconstrained
    tri = np.kron(np.tril(np.ones((n_c, n_c))), np.eye(m))
    x, x_prev, u_prev, active = np.zeros(n), np.zeros(n), np.zeros(m), 0
    for _ in range(12):
        free = base.f @ np.concatenate([x - x_prev, c @ x])
        f = -base.phi.T @ np.kron(np.eye(n_p), q) @ (np.ones(p * n_p) - free)
        eye = np.eye(m * n_c)
        rows = np.vstack([eye, -eye, tri, -tri, base.phi])
        gamma = np.concatenate(
            [np.tile(du_max, 2 * n_c), np.tile(u_max - u_prev, n_c), np.tile(u_max + u_prev, n_c), 0.4 - free]
        )
        slack = np.zeros((rows.shape[0], p * n_p))
        slack[-p * n_p :] = -np.eye(p * n_p)
        big = np.block(
            [[base.hessian, np.zeros((m * n_c, p * n_p))], [np.zeros((p * n_p, m * n_c)), w * np.eye(p * n_p)]]
        )
        expected = _qp_by_nnls(big, np.concatenate([f, np.zeros(p * n_p)]), np.hstack([rows, slack]), gamma)[:m]
        u = mpc.step(x, np.ones(p))
        assert mpc.solution is not None and mpc.solution.converged
        np.testing.assert_allclose(u - u_prev, expected, atol=1e-6)
        assert np.all(np.abs(u - u_prev) <= du_max + 1e-12) and np.all(np.abs(u) <= u_max + 1e-12)
        active += mpc.solution.sweeps > 0
        x_prev, u_prev, x = x, u, a @ x + b @ u
    assert active > 0


def test_limits_hold_even_when_the_optimization_is_unfinished() -> None:
    a, b, c = _plant("drone")
    mpc = ConstrainedMpc(a, b, c, 20, 8, 1.0, 0.1, -0.2, 0.2, -1.2, 1.2, y_max=0.5, slack_weight=np.inf, max_sweeps=2)
    x, u_prev, unfinished = np.zeros(2), 0.0, 0
    for _ in range(40):
        u = mpc.step(x, 1.0)
        assert mpc.solution is not None
        unfinished += not mpc.solution.converged
        assert abs(u[0] - u_prev) <= 0.2 + 1e-12 and abs(u[0]) <= 1.2
        x, u_prev = a @ x + b @ u, u[0]
    assert unfinished > 0


def test_limiting_only_the_first_move_of_one_input_is_clipping() -> None:
    a, b, c = _plant("drone")
    base = StateSpaceMpc.design(a, b, c, 20, 8, 1.0, 0.1)
    first = np.vstack([np.eye(8)[:1], -np.eye(8)[:1]])
    rng = np.random.default_rng(2)
    for _ in range(50):
        f = rng.standard_normal(8)
        moves = hildreth_qp(base.hessian, f, first, np.full(2, 0.1)).x
        assert abs(moves[0] - np.clip(-np.linalg.solve(base.hessian, f)[0], -0.1, 0.1)) < 1e-9


@pytest.mark.parametrize(
    "limits", [{"du_min": 0.1}, {"du_max": -0.1}, {"u_min": 1.0, "u_max": 0.0}, {"y_min": 1.0, "y_max": 0.0}, {"slack_weight": 0.0}]
)
def test_constrained_mpc_rejects_invalid_limits(limits: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ConstrainedMpc(*_plant("drone"), 10, 3, 1.0, 0.1, **limits)


def test_input_range_that_excludes_zero() -> None:
    a, b, c = _plant("drone")
    mpc = ConstrainedMpc(a, b, c, 20, 8, 1.0, 0.1, -0.2, 0.2, u_min=1.0, u_max=5.0)
    for u0 in (1.0, 2.0):
        mpc.reset(u0=u0)
        x, u_prev = np.zeros(2), u0
        for _ in range(100):
            u = mpc.step(x, 3.0)
            assert 1.0 <= u[0] <= 5.0 and abs(u[0] - u_prev) <= 0.2 + 1e-12
            x, u_prev = a @ x + b @ u, u[0]
        assert abs((c @ x).item() - 3.0) < 1e-3


def test_constrained_mpc_rejects_an_initial_input_outside_the_limits() -> None:
    mpc = ConstrainedMpc(*_plant("drone"), 10, 3, 1.0, 0.1, u_max=1.0)
    with pytest.raises(ValueError):
        mpc.reset(u0=2.0)


# --- output feedback (checks of notebooks/mpc/mpc_kalman_mimo.ipynb) ---

SQUARE_OR_WIDE = ["drone", "quanser", "wide"]


def _limited(name: str) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ConstrainedMpc]:
    a, b, c = _plant(name)
    m, p = b.shape[1], c.shape[0]
    return (a, b, c), ConstrainedMpc(a, b, c, 20, 4, np.eye(p), 0.1 * np.eye(m), -0.1, 0.1, -5.0, 5.0)


@pytest.mark.parametrize("name", SQUARE_OR_WIDE)
def test_exact_start_without_noise_equals_state_feedback(name: str) -> None:
    (a, b, c), controller = _limited(name)
    _, reference = _limited(name)
    loop = OutputFeedbackMpc(a, b, controller, 1.0, 0.01)
    x, r, active = np.zeros(a.shape[0]), np.full(c.shape[0], 0.5), 0
    for _ in range(30):
        u = loop.step(c @ x, r)
        np.testing.assert_allclose(u, reference.step(x, r), atol=1e-8)
        assert controller.solution is not None
        active += controller.solution.sweeps > 0
        x = a @ x + b @ u
    assert active > 0


@pytest.mark.parametrize("name", SQUARE_OR_WIDE)
def test_no_offset_with_load_and_wrong_plant_gain(name: str) -> None:
    (a, b, c), controller = _limited(name)
    m, p = b.shape[1], c.shape[0]
    loop = OutputFeedbackMpc(a, b, controller, 1.0, 0.01)
    true_b = b * np.linspace(1.2, 0.8, m)
    x, r = np.zeros(a.shape[0]), np.linspace(0.2, 0.3, p)
    for _ in range(1500):
        x = a @ x + true_b @ (loop.step(c @ x, r) + 0.2)
    np.testing.assert_allclose(c @ x, r, atol=1e-6)


@pytest.mark.parametrize("name", SQUARE_OR_WIDE)
def test_filter_gain_and_poles(name: str) -> None:
    (a, b, c), controller = _limited(name)
    m, p = b.shape[1], c.shape[0]
    n = a.shape[0]
    q, r = np.diag(np.arange(1.0, m + 1)), 0.1 * np.eye(p)
    loop = OutputFeedbackMpc(a, b, controller, q, r)
    a_aug, b_aug = incremental_model(a, b, c)
    c_aug = np.hstack([np.zeros((p, n)), np.eye(p)])
    cov = solve_discrete_are(a_aug.T, c_aug.T, b_aug @ q @ b_aug.T, r)
    gain = np.linalg.solve(c_aug @ cov @ c_aug.T + r, c_aug @ cov).T
    np.testing.assert_allclose(loop.kalman_gain, gain, atol=1e-6)
    assert np.max(np.abs(loop.observer_poles)) < 1.0


def test_reset_starts_at_rest_on_the_reference() -> None:
    (a, b, c), controller = _limited("quanser")
    loop = OutputFeedbackMpc(a, b, controller, 1.0, 0.01)
    x = np.array([0.3, 0.2, 0.0, 0.0])                              # any angle is an equilibrium of this plant
    loop.reset(y0=c @ x)
    np.testing.assert_allclose(loop.step(c @ x, c @ x), 0.0, atol=1e-10)


def test_unconstrained_controller_is_accepted_and_bad_covariances_rejected() -> None:
    a, b, c = _plant("quanser")
    free = StateSpaceMpc.design(a, b, c, 20, 4, np.eye(2), 0.1 * np.eye(2))
    loop = OutputFeedbackMpc(a, b, free, 1.0, 0.01)
    assert loop.step(np.zeros(2), np.ones(2)).shape == (2,)
    for q, r in ((0.0, 1.0), (1.0, -1.0), (np.ones((2, 2)), 1.0)):
        with pytest.raises(ValueError):
            OutputFeedbackMpc(a, b, free, q, r)


def test_more_outputs_than_inputs_is_rejected() -> None:
    (a, b, _), controller = _limited("tall")
    with pytest.raises(ValueError, match="more outputs"):
        OutputFeedbackMpc(a, b, controller, 1.0, 0.01)


@pytest.mark.parametrize("u_min", [-5.0, 0.5])
def test_a_reused_controller_starts_again(u_min: float) -> None:
    a, b, c = _plant("drone")

    def controller() -> ConstrainedMpc:
        return ConstrainedMpc(a, b, c, 20, 4, 1.0, 0.1, -0.1, 0.1, u_min, 5.0)

    used, fresh = controller(), OutputFeedbackMpc(a, b, controller(), 1.0, 0.01)
    first = OutputFeedbackMpc(a, b, used, 2.0, 0.01)
    for _ in range(10):
        first.step(0.1, 1.0)
    again = OutputFeedbackMpc(a, b, used, 1.0, 0.01)
    for _ in range(5):
        np.testing.assert_allclose(again.step(0.1, 1.0), fresh.step(0.1, 1.0), atol=1e-12)


# --- unrestricted horizon (checks of notebooks/mpc/uhpc.ipynb) ---

UHPC_A, UHPC_B, UHPC_C = np.array([1.0, -1.7, 0.75]), np.array([0.03, 0.02]), np.array([1.0, -0.7, 0.1])


def _uhpc_run(controller: object, nk: int, n_sim: int = 150, load: float = 0.0, noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Loop with the plant as a difference equation; works for the class and for its RST form."""
    e = noise * np.random.default_rng(0).standard_normal(n_sim)
    y, u = np.zeros(n_sim), np.zeros(n_sim)
    for k in range(n_sim):
        y[k] = -sum(UHPC_A[i] * y[k - i] for i in (1, 2) if k >= i) + e[k]
        y[k] += sum(UHPC_B[i] * (u[k - nk - i] + load * (k - nk - i > 60)) for i in (0, 1) if k >= nk + i)
        rst = not isinstance(controller, UnrestrictedHorizonController)
        u[k] = controller.step(1.0, y[k]) if rst else controller.step(y[k], 1.0)  # type: ignore[attr-defined]
    return y, u


@pytest.mark.parametrize("nk, horizon", [(1, 1), (1, 6), (3, 3), (3, 8), (4, 30)])
def test_uhpc_rst_form_and_closed_loop_poles(nk: int, horizon: int) -> None:
    uhpc = UnrestrictedHorizonController(UHPC_A, UHPC_B, UHPC_C, nk, horizon, 0.05)
    ar = np.convolve(UHPC_A, uhpc.r_poly)
    bs = np.convolve(np.append(np.zeros(nk), UHPC_B), uhpc.s_poly)
    size = max(ar.size, bs.size)
    loop = np.append(ar, np.zeros(size - ar.size)) + np.append(bs, np.zeros(size - bs.size))
    expected = np.convolve(np.poly(uhpc.poles), UHPC_C)
    expected = np.append(expected, np.zeros(max(size - expected.size, 0)))
    np.testing.assert_allclose(np.append(loop, np.zeros(expected.size - size)), expected, atol=1e-9)
    if np.max(np.abs(uhpc.poles)) < 1.0:
        y, u = _uhpc_run(uhpc, nk, load=0.3, noise=0.01)
        y_rst, u_rst = _uhpc_run(uhpc.rst(), nk, load=0.3, noise=0.01)
        np.testing.assert_allclose(u, u_rst, atol=1e-9)
        np.testing.assert_allclose(y, y_rst, atol=1e-9)


def test_uhpc_clipping_agrees_with_the_rst_form_and_leaves_no_offset() -> None:
    limits = (0.0, 1.05)
    uhpc = UnrestrictedHorizonController(UHPC_A, UHPC_B, UHPC_C, 3, 6, 0.05, *limits)
    y, u = _uhpc_run(uhpc, 3, 400, load=0.3)
    _, u_rst = _uhpc_run(uhpc.rst(), 3, 400, load=0.3)
    np.testing.assert_allclose(u, u_rst, atol=1e-9)
    assert np.max(u) == limits[1] and abs(y[-1] - 1.0) < 1e-6


def test_uhpc_is_mpc_with_one_move_and_one_point() -> None:
    a, b, c = _plant("drone")
    den = np.poly(a)
    num = np.array([(c @ b).item(), (c @ a @ b).item() + den[1] * (c @ b).item()])
    n_p, weight = 6, 0.2
    uhpc = UnrestrictedHorizonController(den, num, np.array([1.0]), 1, n_p, weight)
    a_aug, b_aug = incremental_model(a, b, c)
    f, phi = prediction_matrices(a_aug, b_aug, np.array([[0.0, 0.0, 1.0]]), n_p, 1)
    gain = phi[-1:] * f[-1:] / (phi[-1:] ** 2 + weight * uhpc.h)
    poles = np.linalg.eigvals(a_aug - b_aug @ gain)
    np.testing.assert_allclose(np.poly(uhpc.poles), np.poly(poles), atol=1e-9)


def test_uhpc_long_horizon_keeps_the_plant_poles() -> None:
    weight, static_gain = 0.5, np.sum(UHPC_B) / np.sum(UHPC_A)
    uhpc = UnrestrictedHorizonController(UHPC_A, UHPC_B, UHPC_C, 2, 400, weight)
    expected = np.append(np.roots(UHPC_A), weight / (weight + static_gain))
    np.testing.assert_allclose(np.poly(uhpc.poles), np.poly(expected), atol=1e-9)


def test_uhpc_at_the_delay_is_minimum_variance() -> None:
    uhpc = UnrestrictedHorizonController(UHPC_A, UHPC_B, UHPC_C, 1, 1, 0.0)
    e = np.random.default_rng(3).standard_normal(300)
    d = np.zeros(300)                                               # C e / (A (1 - q^-1))
    a_int = np.convolve(UHPC_A, [1.0, -1.0])
    for k in range(300):
        d[k] = sum(UHPC_C[i] * e[k - i] for i in range(3) if k >= i) - sum(a_int[i] * d[k - i] for i in range(1, 4) if k >= i)
    y, u, x = np.zeros(300), np.zeros(300), np.zeros(300)
    for k in range(300):
        x[k] = -sum(UHPC_A[i] * x[k - i] for i in (1, 2) if k >= i) + sum(UHPC_B[i] * u[k - 1 - i] for i in (0, 1) if k >= 1 + i)
        y[k] = x[k] + d[k]
        u[k] = uhpc.step(y[k], 0.0)
    np.testing.assert_allclose(y[50:], e[50:], atol=1e-6)


def test_uhpc_reset_starts_at_rest() -> None:
    uhpc = UnrestrictedHorizonController(UHPC_A, UHPC_B, UHPC_C, 3, 8, 0.05)
    uhpc.reset(u0=0.7, y0=2.0)
    for _ in range(5):
        assert abs(uhpc.step(2.0, 2.0) - 0.7) < 1e-9


@pytest.mark.parametrize(
    "change",
    [{"horizon": 1}, {"nk": 0}, {"c": np.array([1.0, -1.2])}, {"a": np.array([2.0, 1.0])}, {"u_min": 1.0, "u_max": 0.0}],
)
def test_uhpc_rejects_invalid_designs(change: dict[str, object]) -> None:
    arguments: dict[str, object] = {"a": UHPC_A, "b": UHPC_B, "c": UHPC_C, "nk": 2, "horizon": 5, "weight": 0.1}
    with pytest.raises(ValueError):
        UnrestrictedHorizonController(**(arguments | change))  # type: ignore[arg-type]


def test_uhpc_rejects_a_weight_that_cancels_the_step_response() -> None:
    h = UnrestrictedHorizonController(UHPC_A, UHPC_B, UHPC_C, 2, 5, 0.1).h
    with pytest.raises(ValueError, match="zero"):
        UnrestrictedHorizonController(UHPC_A, UHPC_B, UHPC_C, 2, 5, -h)


def test_uhpc_input_range_that_excludes_zero() -> None:
    uhpc = UnrestrictedHorizonController(UHPC_A, UHPC_B, UHPC_C, 3, 6, 0.05, 0.4, 2.0)
    y, u = _uhpc_run(uhpc, 3, 300, load=0.2, noise=0.01)
    _, u_rst = _uhpc_run(uhpc.rst(), 3, 300, load=0.2, noise=0.01)
    np.testing.assert_allclose(u, u_rst, atol=1e-9)
    assert np.min(u) >= 0.4 and np.max(u) <= 2.0
    with pytest.raises(ValueError):
        uhpc.reset(u0=0.0)

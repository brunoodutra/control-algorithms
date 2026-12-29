"""Tests of the state-space MPC (checks of notebooks/mpc/state_space_mpc.ipynb)."""

from __future__ import annotations

import numpy as np
import pytest

from control_algorithms import plants
from control_algorithms.lqr import IncrementalLqr, discrete_lqr, finite_horizon_lqr, incremental_model
from control_algorithms.mpc import StateSpaceMpc, prediction_matrices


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

"""Checks for plants, signals, simulation and plotting helpers (phase 0)."""

from __future__ import annotations

from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")

import control
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure
from scipy import signal

import control_algorithms
from control_algorithms import plants as P
from control_algorithms.utils import plotting, signals
from control_algorithms.utils import simulate as S


def _markov(A: np.ndarray, B: np.ndarray, C: np.ndarray, D: np.ndarray, n: int) -> np.ndarray:
    """Impulse-response (Markov) parameters, shape (n, ny, nu)."""
    out = [D]
    Ak_B = B
    for _ in range(1, n):
        out.append(C @ Ak_B)
        Ak_B = A @ Ak_B
    return np.array(out)


def _tf_impulse(b_full: np.ndarray, a: np.ndarray, n: int) -> np.ndarray:
    imp = np.zeros(n)
    imp[0] = 1.0
    return signal.lfilter(b_full, a, imp)


# ---------------------------------------------------------------------------
# Package
# ---------------------------------------------------------------------------
def test_version() -> None:
    assert control_algorithms.__version__ == "0.1.0"


# ---------------------------------------------------------------------------
# Plants: shapes and coefficients
# ---------------------------------------------------------------------------
def test_raj_and_rajg_coefficients() -> None:
    raj = P.servo_motor_raj()
    assert raj.ts == 0.05 and raj.nk == 1
    np.testing.assert_array_equal(raj.a, [1.0, -1.707860804688576, 0.708454867576883])
    np.testing.assert_array_equal(raj.b, [-0.002359481853184, 0.024182470989629])
    rajg = P.servo_motor_rajg()
    np.testing.assert_array_equal(rajg.c, [1.0, -0.7344, 0.3763])
    np.testing.assert_array_equal(rajg.b, [-0.005315876258733, 0.027276618662169])
    with pytest.raises(ValueError):
        raj.a[0] = 2.0  # read-only arrays


@pytest.mark.parametrize("factory", [P.servo_motor_raj, P.servo_motor_rajg, P.armax_pulse_test_plant])
def test_tf_plant_state_space_matches_transfer_function(
    factory: Callable[[], P.TransferFunctionPlant],
) -> None:
    plant = factory()
    ss = plant.to_state_space()
    assert ss.A.shape == (2, 2) and ss.B.shape == (2, 1) and ss.C.shape == (1, 2)
    np.testing.assert_allclose(np.sort_complex(np.linalg.eigvals(ss.A)), np.sort_complex(np.roots(plant.a)), atol=1e-12)
    h = _markov(ss.A, ss.B, ss.C, ss.D, 40)[:, 0, 0]
    np.testing.assert_allclose(h, _tf_impulse(plant.b_full, plant.a, 40), atol=1e-13)
    num, den = S.ss_to_tf(ss.A, ss.B, ss.C, ss.D)
    np.testing.assert_allclose(den, plant.a, atol=1e-12)
    np.testing.assert_allclose(num, plant.b_full, atol=1e-12)


def test_armax_pulse_plant() -> None:
    p = P.armax_pulse_test_plant()
    assert p.ts == 0.01
    np.testing.assert_array_equal(p.a, [1.0, -1.532625442703579, 0.532678866672802])
    np.testing.assert_array_equal(p.b, [0.001483489659956, 0.038737494593873])
    np.testing.assert_array_equal(p.c, [1.0, -0.2497, 0.0151])
    u = signals.step_sequence(60, [(20, 5.0), (30, 0.0)])
    assert u[19] == 0 and u[20] == 5 and u[29] == 5 and u[30] == 0
    y = p.simulate(u)
    # explicit loop: ys(k) = -a1 ys(k-1) - a2 ys(k-2) + b0 u(k-1) + b1 u(k-2)
    ys = np.zeros(60)
    for k in range(2, 60):
        ys[k] = -p.a[1] * ys[k - 1] - p.a[2] * ys[k - 2] + p.b[0] * u[k - 1] + p.b[1] * u[k - 2]
    np.testing.assert_allclose(y, ys, atol=1e-14)


def test_drone_altitude() -> None:
    p = P.drone_altitude()
    assert (p.n_states, p.n_inputs, p.n_outputs, p.ts) == (2, 1, 1, 0.04)
    assert p.A[1, 0] == -0.9142 and p.B[1, 0] == 0.8680


@pytest.mark.parametrize("variant", [1, 2, 3])
def test_electronic_board_shapes(variant: int) -> None:
    p = P.electronic_board_mimo(variant)
    assert p.A.shape == (4, 4) and p.B.shape == (4, 2) and p.C.shape == (2, 4) and p.D.shape == (2, 2)
    assert p.ts == 0.3


def test_electronic_board_values() -> None:
    assert P.electronic_board_mimo(1).A[3, 3] == 0.9753
    assert P.electronic_board_mimo(2).A[0, 0] == 1.133200860586127
    assert P.electronic_board_mimo(3).D[1, 1] == 0.002024281585146
    with pytest.raises(ValueError):
        P.electronic_board_mimo(4)


def test_coupled_loops_and_quanser() -> None:
    lp = P.coupled_loops_2dof()
    assert lp.A.shape == (4, 4) and lp.D[0, 1] == 1.9010 and lp.ts == 0.05
    qc = P.quanser_2dof_continuous()
    assert qc.A[2, 2] == -9.2751 and qc.B[3, 1] == 0.7913
    qd = P.quanser_2dof()
    ad, bd, *_ = signal.cont2discrete((qc.A, qc.B, qc.C, qc.D), 0.05, method="zoh")
    np.testing.assert_allclose(qd.A, ad, atol=1e-12)
    np.testing.assert_allclose(qd.B, bd, atol=1e-12)
    alt = P.quanser_2dof_discrete_alternative()
    assert alt.A[0, 0] == 1.5667 and alt.C[1, 3] == -0.3316


def test_ball_and_beam() -> None:
    cont, disc = P.ball_and_beam(0.05)
    H = -0.005 * -9.8 / (9.99e-6 / 0.8**2 + 0.005)
    assert H > 0
    assert cont.A[1, 2] == pytest.approx(H, rel=1e-15)
    sysd = control.c2d(control.ss(cont.A, cont.B, cont.C, cont.D), 0.05, method="zoh")
    np.testing.assert_allclose(disc.A, sysd.A, atol=1e-12)
    np.testing.assert_allclose(disc.B, sysd.B, atol=1e-12)


def test_inverted_pendulum_upright_linearization() -> None:
    cont, disc = P.inverted_pendulum_cart()
    assert cont.A[3, 2] == pytest.approx(0.6 * 9.8 / (0.5 * 0.7), abs=1e-12)
    assert cont.B[3, 0] == pytest.approx(-1.0 / (0.5 * 0.7), abs=1e-12)
    assert cont.A[1, 2] == pytest.approx(-0.1 * 9.8 / 0.5)
    ad, bd, *_ = signal.cont2discrete((cont.A, cont.B, cont.C, cont.D), 0.05, method="zoh")
    np.testing.assert_allclose(disc.A, ad, atol=1e-12)
    np.testing.assert_allclose(disc.B, bd, atol=1e-12)
    c2, _ = P.inverted_pendulum_cart_friction()
    assert c2.A[3, 2] == pytest.approx(9.8 * 0.6 / (0.7 * 0.5))
    assert c2.B[3, 0] == pytest.approx(-1 / (0.7 * 0.5))
    assert c2.A[3, 1] == pytest.approx(1.0 / (0.7 * 0.5))
    assert np.max(np.linalg.eigvals(c2.A).real) > 0  # upright equilibrium is unstable
    c0, _ = P.inverted_pendulum_cart_friction(d=0.0)
    np.testing.assert_allclose(c0.A, cont.A, atol=1e-12)
    np.testing.assert_allclose(c0.B, cont.B, atol=1e-12)


def test_cstr_simulation_matches_euler_loop() -> None:
    u = P.cstr_narx_input()
    assert u.shape == (1200,)
    assert u[299] == 1 and u[300] == 2 and u[899] == 4 and u[900] == 0 and u[1099] == 0 and u[1100] == -1
    y, x = P.simulate_cstr(u)
    assert y.shape == (1200,) and x.shape == (1200, 2) and y[0] == 0
    Da, G, Bh, Beta, Ts = 0.072, 0.072, 8.0, 0.3, 0.1
    x1 = np.zeros(1200)
    x2 = np.zeros(1200)
    for k in range(1, 1200):
        pe = np.exp(x2[k - 1] / (1 + x2[k - 1] / G))
        x1[k] = x1[k - 1] + Ts * (-x1[k - 1] + Da * (1 - x1[k - 1]) * pe)
        x2[k] = x2[k - 1] - Ts * x2[k - 1] * (1 + Beta) + Ts * (Bh * Da * (1 - x1[k - 1]) * pe + Beta * u[k - 1])
    np.testing.assert_array_equal(y, x2)
    np.testing.assert_array_equal(x[:, 0], x1)


def test_fopdt_test_plants() -> None:
    g = P.fopdt_test_plant()
    np.testing.assert_allclose(g.num, [15.0, 37.5])
    np.testing.assert_allclose(np.sort(np.roots(g.den)), [-5, -3, -3, -1], atol=1e-6)
    assert g.dc_gain == pytest.approx(15 * 2.5 / (1 * 9 * 5))
    for v in ["second_order_lag_delay", "underdamped_delay", "third_order_lag_delay", "third_order_lag"]:
        assert P.fopdt_test_plant(v).den[0] != 0
    assert P.fopdt_test_plant("underdamped_delay").delay == 1.0
    with pytest.raises(ValueError):
        P.fopdt_test_plant("nope")


def test_step_response_continuous_matches_scipy() -> None:
    g = P.fopdt_test_plant()
    t = np.linspace(0, 10, 501)
    y = S.step_response_continuous(g.num, g.den, t)
    _, y_ref = signal.step((g.num, g.den), T=t)
    np.testing.assert_allclose(y, y_ref, atol=1e-8)
    # Delay = pure time shift.
    yd = S.step_response_continuous(g.num, g.den, t, delay=1.0)
    np.testing.assert_allclose(yd[t >= 1.0], np.interp(t[t >= 1.0] - 1.0, t, y), atol=1e-10)
    assert np.all(yd[t < 1.0] == 0)


# ---------------------------------------------------------------------------
# Wood-Berry and Shell (delayed transfer matrices)
# ---------------------------------------------------------------------------
def test_wood_berry_elements_against_control() -> None:
    wb = P.wood_berry_column()
    assert wb.shape == (2, 2)
    np.testing.assert_allclose(wb.dc_gain, [[12.8, -18.9], [6.6, -19.4]])
    ts = 1.0
    disc = wb.discretize(ts)
    delays = [[1, 3], [7, 3]]
    for i in range(2):
        for j in range(2):
            g = wb.elements[i][j]
            ref = control.c2d(control.tf(g.num, g.den), ts, method="zoh")
            num_ref = np.ravel(ref.num[0][0])
            den_ref = np.ravel(ref.den[0][0])
            p = disc[i][j]
            # ZOH of a strictly proper TF adds one sample; the dead time adds delays[i][j].
            assert p.nk == delays[i][j] + 1
            np.testing.assert_allclose(p.a, den_ref / den_ref[0], atol=1e-12)
            np.testing.assert_allclose(p.b, num_ref / den_ref[0], atol=1e-12)
    dist = wb.discretize_disturbance(ts)
    assert dist[0][0].nk == 9 and dist[1][0].nk == 4


@pytest.mark.parametrize(
    ("factory", "ts", "n"),
    [(P.wood_berry_column, 1.0, 60), (P.shell_heavy_oil_fractionator, 4.0, 160)],
)
def test_delayed_matrix_state_space_impulse(
    factory: Callable[[], P.DelayedTransferMatrix], ts: float, n: int
) -> None:
    tm = factory()
    disc = tm.discretize(ts)
    ny, nu = tm.shape
    for minimal in (False, True):
        ss = tm.to_state_space(ts, minimal=minimal)
        H = _markov(ss.A, ss.B, ss.C, ss.D, n)
        for i in range(ny):
            for j in range(nu):
                np.testing.assert_allclose(H[:, i, j], _tf_impulse(disc[i][j].b_full, disc[i][j].a, n), atol=1e-10)
    ss = tm.to_state_space(ts, minimal=True)
    nx = ss.n_states
    ctrb = np.hstack([np.linalg.matrix_power(ss.A, k) @ ss.B for k in range(nx)])
    obsv = np.vstack([ss.C @ np.linalg.matrix_power(ss.A, k) for k in range(nx)])
    assert np.linalg.matrix_rank(ctrb) == nx
    assert np.linalg.matrix_rank(obsv) == nx
    # Simulation against element-wise lfilter.
    rng = np.random.default_rng(0)
    u = rng.standard_normal((n, nu))
    y, _ = S.simulate_state_space(ss.A, ss.B, ss.C, ss.D, u)
    for i in range(ny):
        y_ref = sum(signal.lfilter(disc[i][j].b_full, disc[i][j].a, u[:, j]) for j in range(nu))
        np.testing.assert_allclose(y[:, i], y_ref, atol=1e-9)


def test_shell_g23_element() -> None:
    sh = P.shell_heavy_oil_fractionator()
    assert sh.shape == (2, 3)
    g23 = sh.elements[1][2]
    assert (g23.num[0], g23.den[0], g23.delay) == (6.90, 40.0, 45.0)
    disc = sh.discretize(3.0)
    assert disc[1][2].nk == 15 + 1
    ref = control.c2d(control.tf([5.72], [60.0, 1.0]), 3.0, method="zoh")
    np.testing.assert_allclose(disc[1][1].b, np.ravel(ref.num[0][0]) / np.ravel(ref.den[0][0])[0], atol=1e-12)


# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------
def test_difference_equation_equals_lfilter() -> None:
    rng = np.random.default_rng(1)
    a = np.array([1.0, -1.5, 0.7])
    b = np.array([0.5, 0.3])
    c = np.array([1.0, -0.2, 0.05])
    u = rng.standard_normal(200)
    e = rng.standard_normal(200)
    for nk in (0, 1, 3):
        y = S.simulate_difference_equation(a, b, u, nk=nk, c=c, e=e)
        y_ref = signal.lfilter(np.concatenate([np.zeros(nk), b]), a, u) + signal.lfilter(c, a, e)
        np.testing.assert_allclose(y, y_ref, atol=1e-12)


def test_miso_difference_equation() -> None:
    rng = np.random.default_rng(2)
    a = np.array([1.0, -0.9, 0.2])
    b = [np.array([1.0, 0.5]), np.array([-0.3])]
    nk = [1, 2]
    u = rng.standard_normal((150, 2))
    y = S.simulate_miso_difference_equation(a, b, u, nk)
    y_ref = signal.lfilter([0, 1.0, 0.5], a, u[:, 0]) + signal.lfilter([0, 0, -0.3], a, u[:, 1])
    np.testing.assert_allclose(y, y_ref, atol=1e-12)


def test_state_space_equals_dlsim() -> None:
    p = P.electronic_board_mimo(1)
    rng = np.random.default_rng(3)
    u = rng.standard_normal((100, 2))
    x0 = rng.standard_normal(4)
    y, x = S.simulate_state_space(p.A, p.B, p.C, p.D, u, x0)
    _, y_ref, x_ref = signal.dlsim((p.A, p.B, p.C, p.D, p.ts), u, x0=x0)
    np.testing.assert_allclose(y, y_ref, atol=1e-12)
    np.testing.assert_allclose(x, x_ref, atol=1e-12)


def test_c2d_zoh_equals_cont2discrete() -> None:
    cont, _ = P.inverted_pendulum_cart()
    for ts in (0.01, 0.05, 0.3):
        ad, bd = S.c2d_zoh(cont.A, cont.B, ts)
        ad_ref, bd_ref, *_ = signal.cont2discrete((cont.A, cont.B, cont.C, cont.D), ts, method="zoh")
        np.testing.assert_allclose(ad, ad_ref, atol=1e-12)
        np.testing.assert_allclose(bd, bd_ref, atol=1e-12)


def test_c2d_zoh_tf_equals_cont2discrete() -> None:
    g = P.fopdt_test_plant()
    b_full, a = S.c2d_zoh_tf(g.num, g.den, 0.1)
    num_ref, den_ref, _ = signal.cont2discrete((g.num, g.den), 0.1, method="zoh")
    np.testing.assert_allclose(a, den_ref, atol=1e-12)
    np.testing.assert_allclose(b_full, np.ravel(num_ref), atol=1e-12)


def test_c2d_zoh_integer_delay_is_shift() -> None:
    num, den, ts = [2.0], [1.0, 2 * 0.2 * 3, 9.0], 0.25
    num_ref, den_ref, _ = signal.cont2discrete((num, den), ts, method="zoh")
    for d in (1, 4):
        b_full, a = S.c2d_zoh_tf(num, den, ts, delay=d * ts)
        np.testing.assert_allclose(b_full, np.concatenate([np.zeros(d), np.ravel(num_ref)]), atol=1e-12)
        np.testing.assert_allclose(a, np.concatenate([den_ref, np.zeros(d)]), atol=1e-12)
    # State-space version, MIMO plant with a 2-sample input delay.
    qc = P.quanser_2dof_continuous()
    Ad, Bd, Cd, Dd = S.c2d_zoh_delay(qc.A, qc.B, qc.C, qc.D, 0.05, 2 * 0.05)
    assert Ad.shape == (8, 8)
    ad, bd, *_ = signal.cont2discrete((qc.A, qc.B, qc.C, qc.D), 0.05, method="zoh")
    rng = np.random.default_rng(4)
    u = rng.standard_normal((50, 2))
    y_aug, _ = S.simulate_state_space(Ad, Bd, Cd, Dd, u)
    u_shift = np.vstack([np.zeros((2, 2)), u[:-2]])
    _, y_ref, _ = signal.dlsim((ad, bd, qc.C, qc.D, 0.05), u_shift)
    np.testing.assert_allclose(y_aug, y_ref, atol=1e-12)


def test_c2d_zoh_fractional_delay_first_order() -> None:
    # G(s) = K e^{-theta s}/(tau s + 1), theta = d Ts + r (modified z-transform).
    K, tau, ts, d, r = 2.0, 1.5, 0.5, 2, 0.2
    b_full, a = S.c2d_zoh_tf([K], [tau, 1.0], ts, delay=d * ts + r)
    alpha = np.exp(-ts / tau)
    b1 = K * (1 - np.exp(-(ts - r) / tau))
    b2 = K * (np.exp(-(ts - r) / tau) - alpha)
    expected_b = np.concatenate([np.zeros(d + 1), [b1, b2]])
    b_trim, nk = S.split_delay(b_full)
    assert nk == d + 1
    np.testing.assert_allclose(b_trim, [b1, b2], atol=1e-12)
    np.testing.assert_allclose(b_full[: len(expected_b)], expected_b, atol=1e-12)
    np.testing.assert_allclose(a[:2], [1.0, -alpha], atol=1e-12)
    np.testing.assert_allclose(a[2:], 0.0, atol=1e-12)


def test_d2c_round_trip() -> None:
    raj = P.servo_motor_raj()
    num, den = S.d2c_zoh_tf(raj.b_full, raj.a, raj.ts)
    b_back, a_back = S.c2d_zoh_tf(num, den, raj.ts)
    np.testing.assert_allclose(a_back, raj.a, atol=1e-10)
    np.testing.assert_allclose(b_back, raj.b_full, atol=1e-10)
    drone = P.drone_altitude()
    A, B = S.d2c_zoh(drone.A, drone.B, drone.ts)
    Ad, Bd = S.c2d_zoh(A, B, drone.ts)
    np.testing.assert_allclose(Ad, drone.A, atol=1e-12)
    np.testing.assert_allclose(Bd, drone.B, atol=1e-12)
    # Against python-control's d2c-free path: c2d of the recovered model.
    sysd = control.c2d(control.ss(A, B, drone.C, drone.D), drone.ts, method="zoh")
    np.testing.assert_allclose(sysd.A, drone.A, atol=1e-10)


def test_minimal_realization_removes_cancellation() -> None:
    # (z - 0.5) / ((z - 0.5)(z - 0.8)) -> first order.
    a = np.polymul([1, -0.5], [1, -0.8])
    A, B, C, D = S.tf_to_ss([0, 1, -0.5], a)
    Ar, Br, Cr, Dr = S.minimal_realization(A, B, C, D)
    assert Ar.shape == (1, 1)
    assert Ar[0, 0] == pytest.approx(0.8)
    np.testing.assert_allclose(_markov(Ar, Br, Cr, Dr, 20)[:, 0, 0], _tf_impulse([0, 1], [1, -0.8], 20), atol=1e-12)


def test_tf_to_ss_matches_scipy_tf2ss() -> None:
    g = P.fopdt_test_plant()
    A, B, C, D = S.tf_to_ss(g.num, g.den)
    Ar, Br, Cr, Dr = signal.tf2ss(g.num, g.den)
    np.testing.assert_allclose(A, Ar, atol=1e-12)
    np.testing.assert_allclose(B, Br, atol=1e-12)
    np.testing.assert_allclose(C, Cr, atol=1e-12)
    np.testing.assert_allclose(D, Dr, atol=1e-12)


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_bits", sorted(signals.PRBS_TAPS))
def test_prbs_maximal_length(n_bits: int) -> None:
    period = 2**n_bits - 1
    u = signals.prbs(2 * period, np.random.default_rng(5), n_bits=n_bits)
    np.testing.assert_array_equal(u[:period], u[period:])
    # No shorter period: number of ones is 2^(n-1), zeros 2^(n-1)-1.
    assert np.sum(u[:period] == 1.0) == 2 ** (n_bits - 1)
    seq = u[:period]
    for p in range(1, period):
        if period % p == 0:
            assert not np.array_equal(np.roll(seq, p), seq)


def test_prbs_levels_hold_and_reproducibility() -> None:
    u1 = signals.prbs(1000, np.random.default_rng(7), n_bits=9, hold=3, low=0.0, high=1.8)
    u2 = signals.prbs(1000, np.random.default_rng(7), n_bits=9, hold=3, low=0.0, high=1.8)
    u3 = signals.prbs(1000, np.random.default_rng(8), n_bits=9, hold=3, low=0.0, high=1.8)
    assert u1.shape == (1000,)
    assert set(np.unique(u1)) == {0.0, 1.8}
    np.testing.assert_array_equal(u1, u2)
    assert not np.array_equal(u1, u3)
    blocks = u1[: 999].reshape(-1, 3)
    assert np.all(blocks == blocks[:, :1])


def test_prbs_with_hold_rest_period() -> None:
    u = signals.prbs_with_hold(1000, np.random.default_rng(0))
    assert np.all(u[:50] == 0.0)
    assert set(np.unique(u[50:])) == {0.0, 1.8}


def test_random_binary_matches_rule() -> None:
    rng_a = np.random.default_rng(11)
    u = signals.random_binary(300, rng_a)
    draws = np.random.default_rng(11).random(300)
    np.testing.assert_array_equal(u, np.where(draws > 0.2, 2.0, 0.5))
    assert set(np.unique(u)) == {0.5, 2.0}


def test_square_wave_counter_convention() -> None:
    u = signals.square_wave(1000)
    assert np.all(u[:50] == 0)
    assert np.all(u[50:110] == 2.5) and u[110] == -2.5
    assert np.all(u[110:171] == -2.5) and u[171] == 2.5


def test_noise_generators() -> None:
    e = signals.white_noise(20000, np.random.default_rng(1), variance=0.25)
    assert e.shape == (20000,) and np.var(e) == pytest.approx(0.25, rel=0.05)
    e2 = signals.white_noise(100, np.random.default_rng(1), variance=[1.0, 4.0])
    assert e2.shape == (100, 2)
    wc, ts = 100.0, 0.1
    v = signals.colored_noise(500, np.random.default_rng(3), [1, -1], [1, -np.exp(-wc * ts)], variance=1e-3)
    e_ref = signals.white_noise(500, np.random.default_rng(3), 1e-3)
    np.testing.assert_allclose(v, signal.lfilter([1, -1], [1, -np.exp(-wc * ts)], e_ref), atol=1e-15)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def test_plotting_functions_return_figures() -> None:
    rng = np.random.default_rng(0)
    y = rng.standard_normal((50, 2))
    figs = [
        plotting.plot_output_comparison(y, [y + 0.1], ts=0.1, labels=["model"], u=rng.standard_normal(50)),
        plotting.plot_input(rng.standard_normal((50, 2)), ts=0.1),
        plotting.plot_residuals(rng.standard_normal(200), max_lag=20),
        plotting.plot_parameter_trajectories(rng.standard_normal((50, 3)), true_values=np.zeros(3)),
        plotting.plot_singular_values(np.array([5.0, 2.0, 1e-3]), order=2),
        plotting.plot_pole_zero([np.array([0.5 + 0.2j, 0.5 - 0.2j])], [np.array([-0.3])], labels=["G"]),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        plt.close(fig)
    r = plotting.autocorrelation(rng.standard_normal(100), 10)
    assert r.shape == (11,) and r[0] == pytest.approx(1.0)


def test_diagram_primitives_anchor_geometry() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from control_algorithms.utils.diagrams import connect, new_canvas, node

    fig, ax = new_canvas(6.0, 3.0)
    a = node(ax, (1.5, 1.5), "A", w=2.0, h=1.0)
    b = node(ax, (4.5, 1.5), "B", kind="decision", w=2.0, h=1.0)
    connect(ax, a, b, label="x", via=[(3.0, 1.5)])
    assert a.anchor("right") == (2.5, 1.5)
    assert b.anchor("top") == (4.5, 2.0)
    assert len(ax.patches) == 3          # two shapes + one arrow head
    plt.close(fig)

"""Unit tests for shared benchmark plants and simulation/signal/plotting utilities."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from control_algorithms.plants import (
    ball_and_beam,
    coupled_2dof_loops,
    drone_altitude,
    electronic_circuit_mimo,
    inverted_pendulum,
    quanser_2dof_helicopter,
    servo_motor_raj,
    servo_motor_rajg,
    shell_heavy_oil_fractionator,
    simulate_nonlinear_cstr,
    wood_berry_column,
)
from control_algorithms.utils import (
    c2d_fopdt_zoh,
    c2d_zoh,
    colored_noise,
    nrmse_fit,
    plot_io_comparison,
    plot_parameter_convergence,
    plot_poles_zeros,
    plot_residuals,
    prbs,
    r2_score,
    simulate_armax,
    simulate_ss_discrete,
    step_sequence,
    white_noise,
)

matplotlib.use("Agg")


def test_prbs_periodicity_and_levels() -> None:
    seq = prbs(n_samples=600, amplitude=2.5, offset=0.5, n_bits=6, hold=1, warmup=10)
    assert seq.shape == (600,)
    assert np.allclose(seq[:10], 0.0)
    active = seq[10:]
    assert set(np.unique(active)).issubset({-2.0, 3.0})
    period = (1 << 6) - 1
    assert np.allclose(active[:period], active[period : 2 * period])


def test_step_and_noise_generators() -> None:
    steps = step_sequence(100, levels=[1.0, -0.5, 2.0], switch_indices=[10, 40, 80])
    assert steps[0] == 0.0 and steps[15] == 1.0 and steps[50] == -0.5 and steps[95] == 2.0

    w = white_noise(500, std=0.2, n_channels=2, seed=7)
    assert w.shape == (500, 2)

    v, e = colored_noise(300, c_poly=[1.0, -0.5, 0.25], d_poly=[1.0, -0.8], std=0.1, seed=12)
    v_ref = signal.lfilter([1.0, -0.5, 0.25], [1.0, -0.8], e)
    assert np.allclose(v, v_ref, atol=1e-12)


def test_simulate_armax_matches_scipy_lfilter() -> None:
    plant = servo_motor_rajg()
    u = prbs(250, amplitude=1.0, n_bits=8, hold=2)
    _, e = colored_noise(250, c_poly=[1.0], std=0.02, seed=99)

    y_sim = simulate_armax(plant.a, plant.b, u, c=plant.c, e=e, nk=plant.nk)
    b_full = np.concatenate([np.zeros(plant.nk), plant.b])
    y_ref = signal.lfilter(b_full, plant.a, u) + signal.lfilter(plant.c, plant.a, e)
    assert np.allclose(y_sim, y_ref, atol=1e-12)

    ss_plant = plant.to_state_space()
    y_ss, _ = simulate_ss_discrete(ss_plant.a, ss_plant.b, ss_plant.c, ss_plant.d, u)
    assert np.allclose(y_ss, signal.lfilter(b_full, plant.a, u), atol=1e-12)


def test_c2d_zoh_and_fopdt_match_scipy_cont2discrete() -> None:
    ac = np.array([[0.0, 1.0], [-4.0, -1.2]])
    bc = np.array([[0.0], [2.0]])
    cc = np.array([[1.0, 0.0]])
    dc = np.array([[0.0]])
    ad, bd, cd, dd = c2d_zoh(ac, bc, cc, dc, ts=0.05)
    ad_ref, bd_ref, cd_ref, dd_ref, _ = signal.cont2discrete((ac, bc, cc, dc), 0.05, method="zoh")
    assert np.allclose(ad, ad_ref, atol=1e-12)
    assert np.allclose(bd, bd_ref, atol=1e-12)
    assert np.allclose(cd, cd_ref, atol=1e-12)
    assert np.allclose(dd, dd_ref, atol=1e-12)

    # Delayed FOPDT channel (integer + fractional delay)
    ad_f, bd_f, cd_f, dd_f = c2d_fopdt_zoh(gain=2.5, tau=4.0, delay=1.3, ts=0.5)
    u_step = np.ones(40)
    y_f, _ = simulate_ss_discrete(ad_f, bd_f, cd_f, dd_f, u_step)
    # Before t = 1.3s -> k = 0, 1, 2 (t = 0.0, 0.5, 1.0s), output must remain 0; at k = 3 (t = 1.5s), > 0
    assert np.allclose(y_f[:3], 0.0)
    assert np.isclose(y_f[3], 2.5 * (1.0 - np.exp(-(1.5 - 1.3) / 4.0)), atol=1e-12)


def test_all_benchmark_plants_instantiate_and_simulate() -> None:
    raj = servo_motor_raj()
    assert raj.ts == 0.05

    for variant in (1, 2, 3):
        mimo = electronic_circuit_mimo(variant=variant)
        assert (mimo.n_states, mimo.n_inputs, mimo.n_outputs) == (4, 2, 2)
        y_mimo, x_mimo = simulate_ss_discrete(mimo.a, mimo.b, mimo.c, mimo.d, np.ones((20, 2)))
        assert y_mimo.shape == (20, 2) and x_mimo.shape == (20, 4)

    for plant_fn in (
        coupled_2dof_loops,
        drone_altitude,
        quanser_2dof_helicopter,
        ball_and_beam,
        inverted_pendulum,
        wood_berry_column,
        shell_heavy_oil_fractionator,
    ):
        p = plant_fn()
        u_test = np.ones((15, p.n_inputs))
        y_out, x_out = simulate_ss_discrete(p.a, p.b, p.c, p.d, u_test, squeeze_siso=False)
        assert y_out.shape == (15, p.n_outputs)
        assert x_out.shape == (15, p.n_states)

    y_cstr, x_cstr = simulate_nonlinear_cstr(np.ones(50))
    assert y_cstr.shape == (50,) and x_cstr.shape == (50, 2)


def test_metrics_and_plotting_helpers() -> None:
    t = np.linspace(0.0, 4.9, 50)
    y_true = np.sin(t)
    y_pred = y_true + 0.01 * np.cos(t)
    assert r2_score(y_true, y_pred) > 0.999
    assert nrmse_fit(y_true, y_pred) > 95.0

    fig1, _ = plot_io_comparison(t, y_true, y_pred, u=np.ones_like(t))
    fig2, _ = plot_parameter_convergence(t, np.column_stack([y_true, y_pred]), theta_true=[0.0, 0.0], trace_p=np.exp(-t))
    fig3, _ = plot_residuals(t, y_true - y_pred)
    fig4, _ = plot_poles_zeros(np.array([0.8 + 0.2j, 0.8 - 0.2j]), np.array([-0.3]))
    for fig in (fig1, fig2, fig3, fig4):
        plt.close(fig)
